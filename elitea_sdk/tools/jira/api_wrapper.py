import json
from io import BytesIO
import logging
import re
import sys
import requests
import time
import traceback
from datetime import datetime, timezone
from json import JSONDecodeError
from traceback import format_exc
from typing import List, Optional, Any, Callable, Dict, Generator, Literal
import os

from atlassian import Jira
from langchain_core.documents import Document
from langchain_core.tools import ToolException
from pydantic import Field, PrivateAttr, model_validator, create_model, SecretStr
from requests.exceptions import HTTPError

from .. import index_change_check
from ..exceptions import ToolkitConfigurationError
from ..llm.img_utils import ImageDescriptionCache
from ...runtime.langchain.document_loaders.utils import perform_llm_prediction_for_image_bytes
from ..non_code_indexer_toolkit import NonCodeIndexerToolkit
from ...runtime.utils.auth_refresh import install_session_refresh, platform_token_fetcher
from ..utils import is_cookie_token, parse_cookie_string, get_file_bytes_from_artifact, detect_mime_type, normalize_base_url
from ..utils.available_tools_decorator import extend_with_parent_available_tools
from ..utils.content_parser import file_extension_by_chunker, process_content_by_type
from ..utils.serialization import serialize_tool_result
from ...configurations.utils import _resolve_api_version
from ...runtime.langchain.document_loaders.constants import code_extensions
from ...runtime.utils.utils import IndexerKeywords
from ..utils.tool_groups import tool_group, with_tool_groups
from ..utils.source_info import encode_ref, join_location, web_base, web_host, web_url

logger = logging.getLogger(__name__)

# The index run, the listing of the change check and the run scope share these values,
# so a check reads the same issues as the run it is compared with.
_ALL_ISSUES_JQL = 'created >= "1970-01-01" ORDER BY updated DESC'
_DEFAULT_MAX_TOTAL_ISSUES = 1000
# Seconds to wait before each repeat of a result page that Jira refused for the request rate.
_RATE_LIMIT_WAITS = (2, 4, 8)


def _max_total_issues(configuration: Dict[str, Any]) -> Optional[int]:
    """The issue cap of an index configuration: the default when missing, no cap when saved as null."""
    return configuration.get('max_total_issues', _DEFAULT_MAX_TOTAL_ISSUES)


def _issue_marker(updated: Any) -> str:
    """The change marker of an issue: its update time in UTC, or the value as text when it is not a time.

    Two answers can write one instant with different offsets, so comparing the text alone
    would report an issue that did not change.
    """
    value = str(updated or "")
    try:
        try:
            moment = datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%f%z")
        except ValueError:
            moment = datetime.fromisoformat(value)
        return moment.astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError):
        return value


def _listed_issue(issue: Dict[str, Any]) -> index_change_check.ListedItem:
    """One issue of a search answer. No path on either side, so the report names it by its key."""
    return index_change_check.ListedItem(
        key=str(issue['id']), name=str(issue.get('key') or ''), path='',
        marker=_issue_marker((issue.get('fields') or {}).get('updated')))


def _without_order(jql: str) -> str:
    """The query without its ORDER BY part, which cannot stand inside parentheses."""
    # Quoted text is matched first, so the words inside a value stay.
    for match in re.finditer(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|(\border\s+by\b)', jql, re.IGNORECASE):
        if match.group(1):
            return jql[:match.start()].strip()
    return jql.strip()


def _get_result_page(client: Jira, url: str, params: Dict[str, Any]) -> Any:
    """One JQL result page, asked for again after a 429 answer.

    The client already waits and repeats when the answer names a Retry-After time. These
    repeats cover an answer without that header. The last 429 reaches the caller.
    """
    for wait in _RATE_LIMIT_WAITS:
        try:
            return client.get(url, params=params)
        except HTTPError as e:
            if getattr(e.response, "status_code", None) != 429:
                raise
            time.sleep(wait)
    return client.get(url, params=params)


class JiraClient(Jira):
    """
    Jira client with fail-fast credential validation.

    Validates credentials at initialization by calling /myself endpoint.
    This ensures invalid credentials fail fast at client construction.

    Jira's API can be confusing when credentials are invalid:
    - search will return 200 OK with empty results for unauthenticated requests.
    - get issue returns 404 for unauthenticated access
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._validate_credentials()

    def _validate_credentials(self):
        """
        Validate credentials by calling /myself endpoint.

        This is called at client initialization to ensure credentials are valid
        before any operations. Jira's search and other endpoints may return
        200 OK with empty results for invalid credentials (anonymous access),
        so we validate proactively.

        Raises:
            ToolException: If credentials are invalid or validation fails
        """
        api_version = str(getattr(self, 'api_version', '2') or '2')
        try:
            response = self.session.get(
                f"{self.url}/rest/api/{api_version}/myself",
                headers={'Accept': 'application/json'},
                timeout=10
            )
            if response.status_code == 401:
                raise ToolException(
                    "Authentication failed: Invalid username or API key."
                )
            elif response.status_code == 403:
                raise ToolException(
                    "Authentication failed: Access forbidden."
                )
            elif response.status_code == 404:
                # Validating against a version this deployment does not serve
                # would be indistinguishable from a bad URL, so name the cause.
                raise ToolException(
                    f"Jira REST API v{api_version} not found at {self.url}. "
                    "Check the Hosting setting on the linked credential — "
                    "Cloud uses v3, Server uses v2."
                )
            elif response.status_code >= 400:
                raise ToolException(
                    f"Authentication failed: Unable to connect to Jira (HTTP {response.status_code})."
                )
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Authentication failed: {str(e)}"
            ) from e

NoInput = create_model(
    "NoInput"
)

JiraInput = create_model(
    "JiraInput",
    method=(str, Field(description="The HTTP method to use for the request (GET, POST, PUT, DELETE, etc.)."
                                   " Required parameter.")),
    relative_url=(str, Field(description="""Required parameter: The relative URI for Jira REST API.
 URI must start with a forward slash and use either '/rest/api/2/...' or '/rest/api/3/...'.
 Do not include query parameters in the URL, they must be provided separately in 'params'.
 For search/read operations, you MUST always get "key", "summary", "status", "assignee", "issuetype"
 and set maxResult, until users ask explicitly for more fields.
 """)),
    params=(Optional[str], Field(
        default="",
        description="""
         Optional JSON of parameters to be sent in request body or query params. MUST be string with valid JSON.
         For search/read operations, you MUST always get "key", "summary", "status", "assignee", "issuetype" and
         set maxResult, until users ask explicitly for more fields.
         """
    )))

JiraSearch = create_model(
    "JiraSearchModel",
    jql=(str, Field(description="Jira Query Language (JQL) query string")),
    limit=(Optional[int], Field(
        default=None,
        description=(
            "Maximum number of issues to return. Overrides the toolkit's default `limit`. "
            "Pagination is handled internally — set this above 100 to retrieve more than one page."
        ),
    )))

def _jira_deployment_mode(cloud: Optional[bool], api_version: Optional[str]) -> str:
    """Map (cloud, api_version) to one of 'server_dc_v2', 'cloud_v2', 'cloud_v3'."""
    if cloud and str(api_version) == '3':
        return 'cloud_v3'
    if cloud:
        return 'cloud_v2'
    return 'server_dc_v2'


_ISSUE_JSON_COMMON_RULES = (
    "*IMPORTANT*: Return a raw JSON object as text. Do NOT wrap the whole payload in quotes "
    "(no double-encoding) and do NOT use markdown code fences (```). The payload must start "
    "with '{' and end with '}', and must contain a top-level 'fields' object with all JSON "
    "keys double-quoted.\n"
    "Escape-heavy content warning: if the content contains many backslashes/quotes, JSON or "
    "regex snippets, Windows paths, or literal '\\n' examples, prefer a plain-text 'description' "
    "(in server_dc_v2/cloud_v2 modes) rather than embedding that content inside ADF or "
    "over-escaping a JSON string.\n"
    "Omit 'update' entirely unless the user explicitly asked for issue linking or another Jira "
    "update operation - malformed 'update' blocks are a common cause of create failures. If used, "
    "it must follow Jira's exact API structure, e.g. {\"update\": {\"labels\": [{\"add\": \"x\"}]}}."
)

_DESCRIPTION_MODE_GUIDANCE = {
    'server_dc_v2': (
        "Deployment mode: Server/Data Center (API v2). 'description' should default to a plain "
        "string; plain text is preferred. Wiki markup may be used when formatting is needed. "
        "Literal '\\n' newline characters inside the string are valid.\n"
        "Example: {\"fields\": {\"project\": {\"key\": \"PROJ\"}, \"summary\": \"Issue title\", "
        "\"description\": \"Summary:\\nDetails go here.\\n\\nSteps:\\n1. First\\n2. Second\", "
        "\"issuetype\": {\"name\": \"Task\"}}}"
    ),
    'cloud_v2': (
        "Deployment mode: Cloud (API v2). 'description' should default to a plain string; plain "
        "text is preferred for LLM-generated content. Literal '\\n' newline characters inside the "
        "string are valid.\n"
        "Example: {\"fields\": {\"project\": {\"key\": \"PROJ\"}, \"summary\": \"Issue title\", "
        "\"description\": \"Summary:\\nDetails go here.\", \"issuetype\": {\"name\": \"Task\"}}}"
    ),
    'cloud_v3': (
        "Deployment mode: Cloud (API v3). When rich-text formatting is required, 'description' "
        "should be generated as Atlassian Document Format (ADF); otherwise a plain string is fine. "
        "Do NOT use '\\n' or '\\\\n' inside ADF 'text' nodes to represent formatting - use "
        "structural nodes such as 'hardBreak' and separate 'paragraph' blocks instead.\n"
        "Valid example: {\"fields\": {\"project\": {\"key\": \"PROJ\"}, \"summary\": \"Issue title\", "
        "\"description\": {\"type\": \"doc\", \"version\": 1, \"content\": [{\"type\": \"paragraph\", "
        "\"content\": [{\"type\": \"text\", \"text\": \"Summary:\"}, {\"type\": \"hardBreak\"}, "
        "{\"type\": \"text\", \"text\": \"Details go here.\"}]}]}, \"issuetype\": {\"name\": \"Task\"}}}\n"
        "Anti-pattern (do NOT do this): {\"type\": \"text\", \"text\": \"Summary:\\\\nDetails go here.\"} "
        "- the '\\\\n' here does not render as a line break in ADF."
    ),
}


def _issue_json_field_description(mode: str, for_update: bool) -> str:
    mode_guidance = _DESCRIPTION_MODE_GUIDANCE.get(mode, _DESCRIPTION_MODE_GUIDANCE['server_dc_v2'])
    if for_update:
        intro = (
            "JSON string to update a Jira issue. Must contain 'key' (issue key) and at least one of "
            "'fields' or 'update' objects."
        )
    else:
        intro = (
            "Pure JSON string to create a Jira issue. Must contain a 'fields' object with at minimum: "
            "'project' (key), 'summary', 'issuetype' (name), and optionally 'description', 'priority', etc."
        )
    return f"{intro}\n{mode_guidance}\n{_ISSUE_JSON_COMMON_RULES}"


JiraCreateIssue = create_model(
    "JiraCreateIssueModel",
    issue_json=(str, Field(
        description=_issue_json_field_description('server_dc_v2', for_update=False))))


JiraUpdateIssue = create_model(
    "JiraUpdateIssueModel",
    issue_json=(str, Field(
        description=_issue_json_field_description('server_dc_v2', for_update=True))))

AddCommentInput = create_model(
    "AddCommentInputModel",
    issue_key=(str, Field(description="The issue key of the Jira issue to which the comment is to be added, e.g. 'TEST-123'.")),
    comment=(str, Field(description="The comment to be added to the Jira issue, e.g. 'This is a test comment.'"))
)

ModifyLabels = create_model(
    "AddCommentInputModel",
    issue_key=(str, Field(description="The issue key of the Jira issue to which the comment is to be added, e.g. 'TEST-123'.")),
    add_labels=(Optional[list[str]], Field(description="List of labels required to be added", default=None)),
    remove_labels=(Optional[list[str]], Field(description="List of labels required to be removed", default=None))
)

SetIssueStatus = create_model(
    "SetIssueStatusModel",
    issue_key=(str, Field(
        description="""The issue key of the Jira issue to which the comment is to be added, e.g. "TEST-123".""")),
    status_name=(str, Field(description="""Jira issue status name, e.g. "Close", "In progress".""")),
    mandatory_fields_json=(str, Field(description="""JSON of body containing mandatory fields required to be updated to change an issue's status.
     If there are mandatory fields for the transition, these can be set using a dict in 'fields'.
     For updating screen properties that cannot be set/updated via the fields properties,
     they can set using a dict through 'update'.
     """))
)

GetSpecificFieldInfo = create_model(
    "GetSpecificFieldInfoModel",
    jira_issue_key=(str, Field(description="Jira issue key specific information will be exctracted from in following format, TEST-1234")),
    field_name=(str, Field(description="Field name data from which will be taken. It should be either 'description', 'summary', 'priority' etc or custom field name in following format 'customfield_10300'"))
)

GetFieldWithImageDescriptions = create_model(
    "GetFieldWithImageDescriptionsModel",
    jira_issue_key=(str, Field(description="Jira issue key from which field with images will be extracted, e.g. TEST-1234")),
    field_name=(str, Field(description="Field name containing images to be processed. Common values are 'description', 'comment', or custom fields like 'customfield_10300'")),
    prompt=(Optional[str], Field(description="Custom prompt to use for image description generation. If not provided, a default prompt will be used", default=None)),
    context_radius=(Optional[int], Field(description="Number of characters to include before and after each image for context. Default is 500", default=500)),
    process_images=(Optional[bool], Field(description="Whether to process images with LLM and replace references with descriptions. Set to False to return raw field content without image processing. Default is True", default=True))
)

GetCommentsWithImageDescriptions = create_model(
    "GetCommentsWithImageDescriptionsModel",
    jira_issue_key=(str, Field(description="Jira issue key from which comments with images will be extracted, e.g. TEST-1234")),
    prompt=(Optional[str], Field(description="Custom prompt to use for image description generation. If not provided, a default prompt will be used", default=None)),
    context_radius=(Optional[int], Field(description="Number of characters to include before and after each image for context. Default is 500", default=500)),
    process_images=(Optional[bool], Field(description="Whether to process images with LLM and replace references with descriptions. Set to False to return raw comments without image processing. Default is True", default=True))
)

GetRemoteLinks = create_model(
    "GetRemoteLinksModel",
    jira_issue_key=(str, Field(description="Jira issue key from which remote links will be extracted, e.g. TEST-1234"))
)

GetIssueAttachments = create_model(
    "GetIssueAttachments",
    jira_issue_key=(str, Field(description="Jira issue key from which remote links will be extracted, e.g. TEST-1234")),
    attachment_pattern=(Optional[str], Field(description="Regex pattern to filter attachment filenames. If not provided,"
                                                         " all attachments will be processed", default=None))
)

ListCommentsInput = create_model(
    "ListCommentsInputModel",
    issue_key=(str, Field(description="The issue key of the Jira issue from which comments will be extracted, e.g. 'TEST-123'."))
)
LinkIssues = create_model(
    "LinkIssuesModel",
    inward_issue_key=(str, Field(description="""The JIRA issue id  of inward issue.
                                    Example:
                                    To link test to another issue ( test 'test' story, story 'is tested by test').
                                    Use the appropriate issue link type (e.g., "Test", "Relates", "Blocks").
                                    If we use "Test" linktype, the test is inward issue, the story/other issue is outward issue.""")),
    outward_issue_key=(str, Field(description="""The JIRA issue id  of outward issue.
                                    Example:
                                    To link test to another issue ( test 'test' story, story 'is tested by test').
                                    Use the appropriate issue link type (e.g., "Test", "Relates", "Blocks").
                                    If we use "Test" linktype, the test is inward issue, the story/other issue is outward issue.""")),
    linktype=(str, Field(description="""Use the appropriate issue link type (e.g., "Test", "Relates", "Blocks").
                                    Example:
                                    To link test to another issue ( test 'test' story, story 'is tested by test').
                                    Use the appropriate issue link type (e.g., "Test", "Relates", "Blocks").
                                    If we use "Test" linktype, the test is inward issue, the story/other issue is outward issue."""))
)

AddFileToIssueDescription = create_model(
    "AddFileToIssueDescriptionModel",
    issue_key=(str, Field(description="Jira issue key where file will be added, e.g. 'PROJ-123'. The file will be uploaded as attachment and referenced in the description.")),
    filepath=(str, Field(description="File path in format /{bucket}/{filename} containing the file to attach. Artifact can be any file type (image, PDF, video, document, etc.). Get this from the file/image generation tool's response.")),
    filename=(Optional[str], Field(description="Filename for the attachment, e.g. 'diagram.png', 'report.pdf'. If not provided, uses the original filename from artifact. Should include file extension.", default=None)),
    position=(Optional[Literal["append", "prepend"]], Field(default="append", description="Where to place the file reference in description: 'append' (end) or 'prepend' (beginning)."))
)

UpdateCommentWithFile = create_model(
    "UpdateCommentWithFileModel",
    issue_key=(str, Field(description="Jira issue key, e.g. 'PROJ-123'.")),
    comment_id=(str, Field(description="ID of the existing comment to update. Get from list_comments tool.")),
    filepath=(str, Field(description="File path in format /{bucket}/{filename} containing the file. Get this from the file/image generation tool's response.")),
    filename=(Optional[str], Field(description="Filename for the attachment, e.g. 'screenshot.png', 'report.pdf'. If not provided, uses the original filename from artifact.", default=None)),
    position=(Optional[Literal["append", "prepend"]], Field(default="append", description="Where to place file: 'append' (end) or 'prepend' (beginning) of existing comment."))
)

SUPPORTED_ATTACHMENT_MIME_TYPES = (
    "text/csv",
    "text/plain",
    "text/html",
    "application/json"
    # Add new supported types
)

# Cloud: /rest/api/{2,3}/attachment/content/{id}
# Server/DC: /secure/attachment/{id}/{filename} or /secure/thumbnail/{id}/...
# Module-level — Pydantic v2 turns leading-underscore class attrs into
# PrivateAttr descriptors, which would shadow the compiled regex.
_ATTACHMENT_HREF_RE = re.compile(
    r'/rest/api/[23]/attachment/content/(\d+)'
    r'|/secure/attachment/(\d+)/'
    r'|/secure/thumbnail/(\d+)/'
)
# Helper class for improved attachment lookup
class AttachmentResolver:
    """
    Helper class to efficiently find and resolve attachment references in Jira content.
    Centralizes attachment lookup logic to avoid code duplication between methods.
    """

    def __init__(self, jira_client, issue_key):
        self.jira_client = jira_client
        self.issue_key = issue_key
        self.by_id = {}
        self.by_filename = {}
        self.by_normalized_name = {}
        self.load_attachments()

    def load_attachments(self):
        """Load all attachments for the issue and index them by ID and filename"""
        # Get attachment IDs from the API
        try:
            attachment_ids = self.jira_client.get_attachments_ids_from_issue(issue=self.issue_key)
            logger.info(f"Found {len(attachment_ids)} attachment IDs for issue {self.issue_key}")

            # Get full metadata for all attachments
            for attachment_info in attachment_ids:
                attachment_id = attachment_info.get('attachment_id')
                if attachment_id:
                    # Get detailed attachment metadata
                    try:
                        attachment = self.jira_client.get_attachment(attachment_id)
                        if attachment:
                            self._index_attachment(attachment, attachment_id)
                    except Exception as e:
                        logger.warning(f"Error getting attachment {attachment_id}: {e}")
        except Exception as e:
            logger.warning(f"Error getting attachments from ID list: {e}")

        # Also get attachments directly from fields for completeness (useful for Jira Server)
        try:
            attachments_list = self.jira_client.issue(self.issue_key, fields="attachment").get('fields', {}).get('attachment', [])
            logger.info(f"Found {len(attachments_list)} attachments from issue fields for {self.issue_key}")

            for attachment in attachments_list:
                if attachment:
                    attachment_id = attachment.get('id')
                    if attachment_id:
                        self._index_attachment(attachment, attachment_id)
        except Exception as e:
            logger.warning(f"Error getting attachments from issue fields: {e}")

        # Log statistics
        logger.info(f"Indexed {len(self.by_id)} attachments by ID")
        logger.info(f"Indexed {len(self.by_filename)} attachments by filename")

    def _index_attachment(self, attachment, attachment_id=None):
        """Index an attachment by its ID and filename variations"""
        # Always use the ID from the attachment if available
        attachment_id = attachment.get('id', attachment_id)

        if attachment_id:
            self.by_id[attachment_id] = attachment

        filename = attachment.get('filename')
        if filename:
            # Store by full filename
            self.by_filename[filename] = attachment
            self.by_normalized_name[filename.lower()] = attachment

            # Also store by filename without extension for JIRA Server references
            name_without_ext = os.path.splitext(filename)[0]
            self.by_filename[name_without_ext] = attachment
            self.by_normalized_name[name_without_ext.lower()] = attachment

            # For thumbnail references, also store with common formats
            thumbnail_formats = [
                f"{filename}|thumbnail",
                f"{name_without_ext}|thumbnail"
            ]
            for thumbnail_format in thumbnail_formats:
                self.by_filename[thumbnail_format] = attachment
                self.by_normalized_name[thumbnail_format.lower()] = attachment

    def find_attachment(self, reference):
        """
        Find an attachment using multiple strategies based on the reference format.

        Args:
            reference: String reference to an attachment (ID, filename, or path)

        Returns:
            The attachment object if found, None otherwise
        """
        # Try direct ID match first (most efficient)
        if reference.isdigit() and reference in self.by_id:
            logger.info(f"Found attachment by direct ID match: {reference}")
            return self.by_id[reference]

        # If it's an attachment:ID format, extract the ID
        if reference.startswith("attachment"):
            try:
                attachment_id = reference.split(':')[1].strip()
                if attachment_id in self.by_id:
                    logger.info(f"Found attachment by parsed ID: {attachment_id}")
                    return self.by_id[attachment_id]
            except (IndexError, ValueError):
                pass

        # Clean the reference for filename matching
        clean_ref = reference

        # Remove path if present
        if '/' in clean_ref:
            clean_ref = clean_ref.split('/')[-1]

        # Remove formatting parameters
        if '|' in clean_ref:
            clean_ref = clean_ref.split('|')[0]

        # Try exact filename match
        if clean_ref in self.by_filename:
            logger.info(f"Found attachment by exact filename match: {clean_ref}")
            return self.by_filename[clean_ref]

        # Try case-insensitive match as filenames might have different casing
        for attach_filename, attach_data in self.by_filename.items():
            if attach_filename.lower() == clean_ref.lower():
                logger.info(f"Found case-insensitive attachment match: {attach_filename} for {clean_ref}")
                return attach_data

        # If still not found, try partial match with filenames that end with our target
        for attach_filename, attach_data in self.by_filename.items():
            if attach_filename.endswith(clean_ref):
                logger.info(f"Found partial match: {attach_filename} contains {clean_ref}")
                return attach_data

        logger.warning(f"Attachment {reference} not found")
        return None

def clean_json_string(json_string):
    """
    Extract JSON object from a string, removing extra characters before '{' and after '}'.

    Args:
    json_string (str): Input string containing a JSON object.

    Returns:
    str: Cleaned JSON string or original string if no JSON object found.
    """
    pattern = r'^[^{]*({.*})[^}]*$'
    match = re.search(pattern, json_string, re.DOTALL)
    if match:
        return match.group(1)
    return json_string

_FENCE_PATTERN = re.compile(r'^```(?:json)?\s*(.*?)\s*```$', re.DOTALL)

# Fields Jira Cloud v3 stores as Atlassian Document Format and Jira v2 stores as plain text.
_ADF_TEXT_FIELDS = ("description", "environment")


def text_to_adf(text: str) -> Dict[str, Any]:
    """Convert plain text to Atlassian Document Format."""
    if not text:
        return {"type": "doc", "version": 1, "content": []}
    content = []
    for paragraph in text.split('\n\n'):
        if not paragraph.strip():
            continue
        nodes: List[Dict[str, Any]] = []
        for line in paragraph.split('\n'):
            if nodes:
                nodes.append({"type": "hardBreak"})
            nodes.append({"type": "text", "text": line})
        content.append({"type": "paragraph", "content": nodes})
    return {"type": "doc", "version": 1, "content": content}


def adf_to_text(adf: Any) -> str:
    """Flatten an Atlassian Document Format document to plain text."""
    if isinstance(adf, str):
        return adf
    if not isinstance(adf, dict):
        return ''

    def inline(nodes) -> str:
        parts = []
        for node in nodes or []:
            if not isinstance(node, dict):
                continue
            node_type = node.get('type')
            if node_type == 'text':
                parts.append(node.get('text', ''))
            elif node_type == 'hardBreak':
                parts.append('\n')
            elif node.get('content'):
                parts.append(inline(node['content']))
        return ''.join(parts)

    blocks = []
    for node in adf.get('content', []) or []:
        if not isinstance(node, dict):
            continue
        node_type = node.get('type')
        if node_type in ('bulletList', 'orderedList'):
            for index, item in enumerate(node.get('content', []) or [], start=1):
                prefix = '* ' if node_type == 'bulletList' else f'{index}. '
                blocks.append(prefix + inline(item.get('content', [])))
        else:
            blocks.append(inline(node.get('content', [])))
    return '\n\n'.join(block for block in blocks if block)


def normalize_rich_text_fields(fields: Any, api_version: Any) -> Any:
    """Coerce rich-text field values to the representation the target Jira API accepts.

    Cloud v3 rejects plain strings for these fields, while v2 rejects ADF objects with
    "Operation value must be a string", so the payload has to be reshaped per version.
    """
    if not isinstance(fields, dict):
        return fields
    is_v3 = str(api_version) == '3'
    normalized = dict(fields)
    for name in _ADF_TEXT_FIELDS:
        if name not in normalized:
            continue
        value = normalized[name]
        if is_v3 and isinstance(value, str):
            normalized[name] = text_to_adf(value)
        elif not is_v3 and isinstance(value, dict):
            normalized[name] = adf_to_text(value)
    return normalized


def _http_error_detail(error: HTTPError) -> str:
    """Extract Jira's own error text from an HTTPError without leaking a stack trace."""
    response = getattr(error, 'response', None)
    if response is None:
        return str(error)
    messages = []
    try:
        payload = response.json()
        if isinstance(payload, dict):
            messages.extend(payload.get('errorMessages') or [])
            errors = payload.get('errors')
            if isinstance(errors, dict):
                messages.extend(f"{field}: {message}" for field, message in errors.items())
    except ValueError:
        pass
    detail = '; '.join(str(message) for message in messages) or (response.text or '').strip() or str(error)
    return f"HTTP {response.status_code}: {detail}"


def normalize_rich_text_operations(update: Any, api_version: Any) -> Any:
    """Apply `normalize_rich_text_fields` to values inside Jira update-operation blocks."""
    if not isinstance(update, dict):
        return update
    normalized = dict(update)
    for name in _ADF_TEXT_FIELDS:
        operations = normalized.get(name)
        if not isinstance(operations, list):
            continue
        normalized[name] = [
            {key: normalize_rich_text_fields({name: value}, api_version)[name]
             for key, value in operation.items()}
            if isinstance(operation, dict) else operation
            for operation in operations
        ]
    return normalized


def normalize_and_parse_issue_json(issue_json: str) -> Dict[str, Any]:
    """
    Parse an LLM-generated issue payload into a dict, recovering from the most
    common malformed shapes: markdown-fenced JSON, prose wrapped around the
    JSON object, and one extra layer of JSON string-encoding.
    """
    if not isinstance(issue_json, str):
        raise ToolException("issue_json must be a JSON string, e.g. '{\"fields\": {...}}'.")

    text = issue_json.strip()
    fence_match = _FENCE_PATTERN.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        parsed = json.loads(text)
    except JSONDecodeError:
        cleaned = clean_json_string(text)
        try:
            parsed = json.loads(cleaned)
        except JSONDecodeError as e:
            raise ToolException(
                f"issue_json is not valid JSON ({e}). Return a raw JSON object as text: it must "
                "start with '{' and end with '}', must not be wrapped in quotes, and must not be "
                "wrapped in markdown code fences (```)."
            )

    if isinstance(parsed, str):
        inner = clean_json_string(parsed.strip())
        try:
            parsed = json.loads(inner)
        except JSONDecodeError as e:
            raise ToolException(
                f"issue_json appears to be a double-encoded JSON string ({e}). Return the raw "
                "JSON object directly, not a JSON string that itself contains JSON."
            )

    if not isinstance(parsed, dict):
        raise ToolException(
            f"issue_json must decode to a JSON object containing a top-level 'fields' object, "
            f"got {type(parsed).__name__} instead."
        )

    return parsed


def _error_summary(error: Exception) -> str:
    """One readable line for a failed Jira call; the traceback goes to the log, not the user."""
    return str(error).strip() or type(error).__name__


def parse_payload_params(params: Optional[str]) -> Dict[str, Any]:
    if params:
        try:
            return json.loads(clean_json_string(params))
        except JSONDecodeError as e:
            logger.error(f"Jira tool: Error parsing payload params: {traceback.format_exc()}")
            raise ToolException(f"JIRA tool exception. Passed params are not valid JSON: {e}") from e
    return {}


def get_issue_field(issue, field, default=None):
    field_value = issue.get("fields", {}).get(field, default)
    return field_value if field_value else default


def get_additional_fields(issue, additional_fields):
    additional_data = {}
    for field in additional_fields:
        if field not in additional_data:
            additional_data[field] = get_issue_field(issue, field)
    return additional_data


def process_issue(jira_base_url, issue, payload_params: Dict[str, Any] = None):
    issue_key = issue.get('key')
    jira_link = f"{jira_base_url.rstrip('/')}/browse/{issue_key}"

    parsed_issue = {
        "key": issue_key,
        "url": jira_link,
        "summary": get_issue_field(issue, "summary", ""),
        "assignee": get_issue_field(issue, "assignee", {}).get("displayName", "None"),
        "status": get_issue_field(issue, "status", {}).get("name", ""),
        "issuetype": get_issue_field(issue, "issuetype", {}).get("name", "")
    }

    process_payload(issue, payload_params, parsed_issue)
    return parsed_issue


def process_payload(issue, payload_params, parsed_issue):
    fields_list = extract_fields_list(payload_params)

    if fields_list:
        update_parsed_issue_with_additional_data(issue, fields_list, parsed_issue)


def extract_fields_list(payload_params):
    if payload_params and 'fields' in payload_params:
        fields = payload_params['fields']
        if isinstance(fields, str) and fields.strip():
            return fields.split(",")
        elif isinstance(fields, list) and fields:
            return fields
    return []


def update_parsed_issue_with_additional_data(issue, fields_list, parsed_issue):
    additional_data = get_additional_fields(issue, fields_list)
    for field, value in additional_data.items():
        if field not in parsed_issue and value:
            parsed_issue[field] = value


def process_search_response(jira_url, response, payload_params: Dict[str, Any] = None):
    if response.status_code != 200:
        return response.text

    processed_issues = []
    json_response = response.json()

    for issue in json_response.get('issues', []):
        processed_issues.append(process_issue(jira_url, issue, payload_params))

    return serialize_tool_result(processed_issues)



class JiraApiWrapper(NonCodeIndexerToolkit):
    index_source_type = "jira"
    index_item_labels = ('issue', 'issues')
    base_url: str
    api_version: Optional[str] = "auto"
    api_key: Optional[SecretStr] = None,
    username: Optional[str] = None
    token: Optional[SecretStr] = None
    cloud: Optional[bool] = True
    limit: Optional[int] = 5
    labels: Optional[List[str]] = []
    additional_fields: list[str] | str | None = []
    verify_ssl: Optional[bool] = True
    custom_headers: Optional[Dict[str, str]] = {}
    # Sign in with Atlassian (#7920): where the API lives (Cloud: api.atlassian.com) and the login to renew
    oauth_api_base: Optional[str] = None
    configuration_uuid: Optional[str] = None
    _client: Jira = PrivateAttr()
    _image_cache: ImageDescriptionCache = PrivateAttr(default_factory=ImageDescriptionCache)
    issue_search_pattern: str = r'/rest/api/\d+/search'

    @model_validator(mode='before')
    @classmethod
    def validate_toolkit(cls, values):
        try:
            from atlassian import Jira  # noqa: F401
        except ImportError:
            raise ImportError(
                "`atlassian` package not found, please run "
                "`pip install atlassian-python-api`"
            )

        # Just validate and normalize values - client creation moved to model_post_init
        if 'base_url' in values:
            values['base_url'] = normalize_base_url(values['base_url'])
        additional_fields = values.get('additional_fields')
        if isinstance(additional_fields, str):
            values['additional_fields'] = [i.strip() for i in additional_fields.split(',')]

        # Resolve cloud from 'hosting' field when toolkit-level cloud is not explicitly set
        # (the 'hosting' field comes from the credential configuration)
        if values.get('cloud') is None and 'hosting' in values:
            from ...configurations.utils import _hosting_to_cloud
            values['cloud'] = _hosting_to_cloud(values.get('hosting'), values.get('base_url'))

        # Resolve 'auto' api_version to concrete '2' or '3'
        values['api_version'] = _resolve_api_version(
            values.get('api_version', 'auto'),
            values.get('cloud'),
            values.get('base_url'),
        )

        return super().validate_toolkit(values)

    def model_post_init(self, __context) -> None:
        """Initialize the Jira client using the shared ClientRegistry."""
        # Skip client initialization if this is a schema discovery call (model_construct)
        # Use getattr for safe access since model_construct() may not set all attributes
        base_url = getattr(self, 'base_url', None)
        if not base_url or not isinstance(base_url, str) or not base_url.startswith('http'):
            return

        from ..client_registry import ClientKey, get_client_registry

        # Extract auth values (handle SecretStr) - safely check type first
        token = None
        api_key = None
        if self.token and hasattr(self.token, 'get_secret_value'):
            token = self.token.get_secret_value()
        if self.api_key and hasattr(self.api_key, 'get_secret_value'):
            api_key = self.api_key.get_secret_value()

        # Build auth config for registry lookup (used for cache key)
        auth_config = {
            'token': token,
            'api_key': api_key,
            'username': self.username,
            'cloud': self.cloud,
            'api_version': self.api_version,
            'verify_ssl': self.verify_ssl,
            'oauth_api_base': self.oauth_api_base,
        }
        api_url = self.oauth_api_base or self.base_url

        # Custom headers are part of the cache key and are applied once, inside the
        # factory, so a shared client is never mutated after it was handed out.
        custom_headers = self.custom_headers or {}

        # Factory function to create Jira client (only called if not cached)
        def create_jira_client():
            if token and is_cookie_token(token):
                session = requests.Session()
                session.cookies.update(parse_cookie_string(token))
                client = JiraClient(url=self.base_url, session=session, cloud=self.cloud,
                           verify_ssl=self.verify_ssl, api_version=self.api_version)
            elif token and self.oauth_api_base:
                session = requests.Session()
                session.headers['Authorization'] = f'Bearer {token}'
                # Before the client's /myself probe, so an expired access token is renewed there too
                install_session_refresh(session, api_url, platform_token_fetcher(self.elitea, self.configuration_uuid))
                client = JiraClient(url=api_url, session=session, cloud=self.cloud,
                           verify_ssl=self.verify_ssl, api_version=self.api_version)
            elif token:
                client = JiraClient(url=self.base_url, token=token, cloud=self.cloud,
                           verify_ssl=self.verify_ssl, api_version=self.api_version)
            else:
                client = JiraClient(url=self.base_url, username=self.username, password=api_key,
                           cloud=self.cloud, verify_ssl=self.verify_ssl, api_version=self.api_version)
            if custom_headers:
                logger.info(f"Jira tool: applying {len(custom_headers)} custom headers")
                for header, value in custom_headers.items():
                    client._update_header(header, value)
            return client

        # The OAuth session binds this run's refresher, so it must not be shared across runs
        if self.oauth_api_base:
            self._client = create_jira_client()
            return
        registry = get_client_registry()
        self._client = registry.get_client(
            service_type='jira',
            base_url=api_url,
            auth_config=auth_config,
            factory=create_jira_client,
            key=ClientKey.from_legacy(
                'jira', api_url, auth_config, extra={'custom_headers': custom_headers}
            ),
        )

    def _site_url(self) -> str:
        # Browse links use the site, never the api.atlassian.com OAuth base
        return (getattr(self, 'base_url', None) or self._get_client().url).rstrip('/')

    def _get_client(self) -> Jira:
        if not hasattr(self, '_client') or self._client is None:
            base_url = getattr(self, 'base_url', 'not set')
            raise ToolkitConfigurationError(
                user_message="Jira client is not properly initialized. Please check your Jira configuration and ensure all settings are correct.",
                cause=RuntimeError(f"Jira client not initialized - base_url: '{base_url}', has _client: {hasattr(self, '_client')}, _client is None: {getattr(self, '_client', None) is None}")
            )
        return self._client

    def _parse_issues(self, issues: Dict, limit: Optional[int] = None) -> List[dict]:
        parsed: List[dict] = []
        issues_list = issues.get("issues") if isinstance(issues, dict) else None
        if not isinstance(issues_list, list):
            return parsed

        # Per-call `limit` overrides the toolkit-level `self.limit`. `0` means "no cap".
        effective_limit = limit if limit is not None else self.limit

        for issue in issues_list:
            if effective_limit and len(parsed) >= effective_limit:
                break

            issue_fields = issue.get("fields") or {}
            key = issue.get("key", "")
            issue_id = issue.get("id", "")

            summary = issue_fields.get("summary") or ""
            description = issue_fields.get("description") or ""
            created_raw = issue_fields.get("created") or ""
            created = created_raw[:10] if created_raw else ""
            updated = issue_fields.get("updated") or ""
            duedate = issue_fields.get("duedate")

            priority_info = issue_fields.get("priority") or {}
            priority = priority_info.get("name") or "None"

            status_info = issue_fields.get("status") or {}
            status = status_info.get("name") or "Unknown"

            project_info = issue_fields.get("project") or {}
            project_id = project_info.get("id") or ""

            issue_url = f"{self._site_url()}/browse/{key}" if key else self._site_url()

            assignee_info = issue_fields.get("assignee") or {}
            assignee = assignee_info.get("displayName") or "None"

            rel_issues = {}
            for related_issue in issue_fields.get("issuelinks") or []:
                rel_type = None
                rel_key = None
                if related_issue.get("inwardIssue"):
                    rel_type = related_issue.get("type", {}).get("inward")
                    rel_key = related_issue["inwardIssue"].get("key")
                    # rel_summary = related_issue["inwardIssue"]["fields"]["summary"]
                elif related_issue.get("outwardIssue"):
                    rel_type = related_issue.get("type", {}).get("outward")
                    rel_key = related_issue["outwardIssue"].get("key")
                    # rel_summary = related_issue["outwardIssue"]["fields"]["summary"]

                if rel_type and rel_key:
                    rel_issues = {
                        "type": rel_type,
                        "key": rel_key,
                        "url": f"{self._site_url()}/browse/{rel_key}",
                    }

            parsed_issue = {
                "key": key,
                "id": issue_id,
                "projectId": project_id,
                "summary": summary,
                "description": description,
                "created": created,
                "assignee": assignee,
                "priority": priority,
                "status": status,
                "updated": updated,
                "duedate": duedate,
                "url": issue_url,
                "related_issues": rel_issues,
            }

            for field in (self.additional_fields or []):
                field_value = issue_fields.get(field)
                parsed_issue[field] = field_value

            parsed.append(parsed_issue)

        return parsed

    @staticmethod
    def _parse_projects(projects: List[dict]) -> List[dict]:
        parsed = []
        for project in projects:
            id_ = project["id"]
            key = project["key"]
            name = project["name"]
            type_ = project["projectTypeKey"]
            style = ""
            parsed.append(
                {"id": id_, "key": key, "name": name, "type": type_, "style": style}
            )
        return parsed


    @staticmethod
    def create_issue_validate(params: Dict[str, Any]):
        if params.get("fields") is None:
            raise ToolException("""
            Jira fields are provided in a wrong way.
            For example, to create a low priority task called "test issue" with description "test description", you would pass in the following STRING dictionary:
            {"fields": {"project": {"key": "project_key"}, "summary": "test issue", "description": "test description", "issuetype": {"name": "Task"}, "priority": {"name": "Major"}}}
            """)
        if params["fields"].get("project") is None:
            raise ToolException("Jira project key is required to create an issue. Ask user to provide it.")

    @staticmethod
    def set_issue_status_validate(issue_key: str, status_name: str):
        if issue_key is None:
            raise ToolException("Jira project key is required to create an issue. Ask user to provide it.")
        if status_name is None:
            raise ToolException(f"Target status name is missing for {issue_key}")

    @staticmethod
    def update_issue_validate(params: Dict[str, Any]):
        if params.get("key") is None:
            raise ToolException("Jira issue key is required to update an issue. Ask user to provide it.")
        if params.get("fields") is None and params.get("update") is None:
            raise ToolException("""
        Jira fields are provided in a wrong way. It should have at least any of nodes `fields` or `update`
        For example, to update a task with key XXX-123 with new summary, description and custom field, you would pass in the following STRING dictionary:
        {"key": "issue key", "fields": {"summary": "updated issue", "description": "updated description", "customfield_xxx": "updated custom field"}}
        """)


    @tool_group('read')
    def search_using_jql(self, jql: str, limit: Optional[int] = None) -> List[dict]:
        """ Search for Jira issues using JQL.

        Paginates internally so `limit` can exceed Jira's 100-per-request server cap.
        If `limit` is not provided, falls back to the toolkit-level `self.limit`.

        Returns:
            A list of matching issues. Empty list when nothing matches.
        """
        client = self._get_client()
        effective_limit = limit if limit is not None else self.limit

        aggregated: List[dict] = []
        for batch in self._jql_get_tickets(client, jql, fields="*all", limit=effective_limit):
            aggregated.extend(batch)
            if effective_limit and len(aggregated) >= effective_limit:
                break

        return self._parse_issues({"issues": aggregated}, limit=effective_limit)

    @tool_group('write')
    def link_issues(self, inward_issue_key: str, outward_issue_key: str, linktype:str ):
        """ Link issues functionality for Jira issues. To link test to another issue ( test 'test' story, story 'is tested by test').
        Use the appropriate issue link type (e.g., "Test", "Relates", "Blocks").
        If we use "Test" linktype, the test is inward issue, the story/other issue is outward issue.."""
        client = self._get_client()
        comment = f"Issue {inward_issue_key} was linked to {outward_issue_key}."
        comment_body = {"content": [{"content": [{"text": comment,"type": "text"}],"type": "paragraph"}],"type": "doc","version": 1} if self.api_version == "3" else comment
        link_data = {
            "type": {"name": f"{linktype}"},
            "inwardIssue": {"key": f"{inward_issue_key}"},
            "outwardIssue": {"key": f"{outward_issue_key}"},
            "comment": {
                "body": comment_body
            }
        }
        client.create_issue_link(link_data)
        return {'message': 'Link created.', 'link': link_data}

    @tool_group('read')
    def get_specific_field_info(self, jira_issue_key: str, field_name: str):
        """ Get the specific field information from Jira by jira issue key and field name """
        client = self._get_client()
        jira_issue = client.issue(jira_issue_key, fields=field_name)
        field_info = jira_issue.get('fields', {}).get(field_name)
        if not field_info:
            existing_fields = [key for key, value in client.issue(jira_issue_key).get("fields").items() if value is not None]
            existing_fields_str = ', '.join(existing_fields)
            raise ToolException(f"Unable to find field '{field_name}'. All available fields are '{existing_fields_str}'")
        return field_info

    @tool_group('read')
    def get_remote_links(self, jira_issue_key: str) -> List[dict]:
        """ Get the remote links from the specified jira issue key"""
        client = self._get_client()
        return client.get_issue_remotelinks(jira_issue_key)

    def _add_default_labels(self, issue_key: str):
        """ Add default labels to the issue if they are not already present."""
        if self.labels:
            logger.info(f'Add pre-defined labels to the issue: {self.labels}')
            self.modify_labels(issue_key=issue_key, add_labels=self.labels)

    @tool_group('write')
    def create_issue(self, issue_json: str):
        """ Create an issue in Jira."""
        client = self._get_client()
        try:
            params = normalize_and_parse_issue_json(issue_json)
            self.create_issue_validate(params)
            # used in case linkage via `update` is required
            update = dict(params["update"]) if (params.get("update")) is not None else None
            issue = client.create_issue(fields=dict(params["fields"]), update=update)
            issue_url = f"{self._site_url()}/browse/{issue['key']}"
            logger.info(f"issue is created: {issue}")
            self._add_default_labels(issue_key=issue['key'])
            return {
                'message': f"Issue {issue['key']} is created successfully. You can view it at {issue_url}.",
                'issue': issue,
            }
        except ToolException as e:
            raise ToolException(e)
        except Exception as e:
            logger.error(f"Error creating Jira issue: {format_exc()}")
            raise ToolException(f"Error creating Jira issue: {_error_summary(e)}") from e

    @tool_group('write')
    def set_issue_status(self, issue_key: str, status_name: str, mandatory_fields_json: str):
        """Set new status for the issue in Jira. Used to move ticket through the defined workflow."""
        client = self._get_client()
        try:
            self.set_issue_status_validate(issue_key, status_name)
            fields = normalize_and_parse_issue_json(mandatory_fields_json)
            # prepare field block
            fields_data = dict(fields["fields"]) if (fields.get("fields")) is not None else None
            # prepare update block
            update = dict(fields["update"]) if (fields.get("update")) is not None else None
            # the client posts a null transition id for an unknown status, so fail early with a clear message
            transitions = client.get_issue_transitions(issue_key)
            if not any(status_name.lower() == str(t.get("to", "")).lower() for t in transitions):
                available = ", ".join(sorted({str(t.get("to")) for t in transitions})) or "none"
                raise ToolException(
                    f"Status '{status_name}' is not available for issue {issue_key}. "
                    f"Available target statuses: {available}.")
            client.set_issue_status(issue_key=issue_key, status_name=status_name, fields=fields_data,
                                          update=update)
            logger.info(f"issue is updated: {issue_key} with status {status_name}")
            issue_url = f"{self._site_url()}/browse/{issue_key}"
            self._add_default_labels(issue_key=issue_key)
            return f"Done. Status for issue {issue_key} was updated successfully. You can view it at {issue_url}."
        except ToolException as e:
            raise ToolException(e)
        except Exception as e:
            logger.error(f"Error setting Jira issue status: {format_exc()}")
            raise ToolException(f"Error setting status for Jira issue {issue_key}: {_error_summary(e)}") from e

    def _update_issue(self, client: Jira, issue_json: str):
        """ Update an issue in Jira.
            IMPORTANT: default labels won't be changed
        """
        params: Dict[str, Any] = {}
        try:
            params = normalize_and_parse_issue_json(issue_json)
            self.update_issue_validate(params)
            key = params["key"]
            update_body = {}
            if params.get("fields"):
                update_body["fields"] = normalize_rich_text_fields(dict(params["fields"]), self.api_version)
            if params.get("update"):
                update_body["update"] = normalize_rich_text_operations(dict(params["update"]), self.api_version)
            # PUT via the version-aware resource URL: `client.update_issue` hardcodes /rest/api/2,
            # which rejects the ADF values Cloud v3 requires for description.
            issue = client.put(f"{client.resource_url('issue')}/{key}", data=update_body)
            issue_url = f"{self._site_url()}/browse/{key}"
            output = f"Done. Issue {key} has been updated successfully. You can view it at {issue_url}. Details: {str(issue)}"
            logger.info(output)
            return output
        except ToolException as e:
            raise ToolException(e)
        except HTTPError as e:
            logger.error(f"Error updating Jira issue {params.get('key')}: {format_exc()}")
            return f"Error updating Jira issue: Jira rejected the update. {_http_error_detail(e)}"
        except Exception as e:
            logger.error(f"Error updating Jira issue: {format_exc()}")
            return f"Error updating Jira issue: {type(e).__name__}: {e}"

    @tool_group('write')
    def update_issue(self, issue_json: str):
        """ Update an issue in Jira."""
        client = self._get_client()
        try:
            params = normalize_and_parse_issue_json(issue_json)
        except ToolException as e:
            return e
        key = params.get("key")
        if key is None:
            return ToolException("Jira issue key is required to update an issue. Ask user to provide it.")
        result = self._update_issue(client, issue_json)
        self._add_default_labels(issue_key=key)
        return result

    @tool_group('write')
    def modify_labels(self, issue_key: str, add_labels: list[str] = None, remove_labels: list[str] = None):
        """Updates labels of an issue in Jira."""
        client = self._get_client()
        if add_labels is None and remove_labels is None:
            raise ToolException("You must provide at least 1 label to be added or removed")
        update_issue_json = {"key": issue_key, "update": {"labels": []}}
        # Add labels to the update_issue_json
        if add_labels:
            for label in add_labels:
                update_issue_json["update"]["labels"].append({"add": label})

        # Remove labels from the update_issue_json
        if remove_labels:
            for label in remove_labels:
                update_issue_json["update"]["labels"].append({"remove": label})
        return self._update_issue(client, json.dumps(update_issue_json))

    @tool_group('read')
    def list_comments(self, issue_key: str):
        """ Extract the comments related to specified Jira issue """
        client = self._get_client()
        try:
            comments = client.issue_get_comments(issue_key)
            comments_list = []
            for comment in comments['comments']:
                comments_list.append(
                    {"author": comment['author']['displayName'], "comment": comment['body'], "id": comment['id'],
                     "url": comment['self']})
            logger.info(f"Found {len(comments_list)} comments for issue '{issue_key}'")
            return serialize_tool_result(comments_list)
        except Exception as e:
            logger.error(f"Unable to extract any comments from the issue: {format_exc()}")
            return f"Error during the attempt to extract available comments for issue {issue_key}: {_error_summary(e)}"

    @tool_group('write')
    def add_comments(self, issue_key: str, comment: str):
        """ Add a comment to a Jira issue."""
        client = self._get_client()
        try:
            if self.api_version == '3':
                comment = {"content": [{"content": [{"text": comment,"type": "text"}],"type": "paragraph"}],"type": "doc","version": 1}
            response = client.issue_add_comment(issue_key, comment)
            comment_id = response.get('id', 'unknown') if response else 'unknown'
            issue_url = f"{self._site_url()}/browse/{issue_key}"
            output = f"Done. Comment {comment_id} is added for issue {issue_key}. You can view it at {issue_url}"
            logger.info(output)
            self._add_default_labels(issue_key=issue_key)
            return output
        except Exception as e:
            logger.error(f"Error adding comment to Jira issue: {format_exc()}")
            raise ToolException(f"Error adding comment to Jira issue {issue_key}: {_error_summary(e)}") from e

    def _text_to_adf(self, text: str) -> Dict[str, Any]:
        """Convert plain text to Atlassian Document Format."""
        return text_to_adf(text)

    def _adf_to_text(self, adf: Any) -> str:
        """Convert Atlassian Document Format to plain text."""
        return adf_to_text(adf)

    def _get_file_markup(self, filename: str, mime_type: str) -> str:
        """Generate Jira markup for file based on MIME type."""
        # Images and videos display inline with ! markup
        if mime_type.startswith('image/') or mime_type.startswith('video/'):
            return f"!{filename}!"
        # Other files use attachment link markup
        else:
            return f"[^{filename}]"

    def _upload_file_from_artifact(self, client: Jira, issue_key: str, filepath: str, filename: str = None) -> Dict[str, Any]:
        """Upload file from artifact storage to Jira issue."""
        # Get raw file bytes from artifact storage using shared utility
        try:
            file_bytes, artifact_filename = get_file_bytes_from_artifact(self.elitea, filepath)
        except Exception as e:
            raise ToolException(f"Failed to retrieve artifact '{filepath}': {str(e)}")

        # Use provided filename or fallback to artifact filename
        filename = filename or artifact_filename

        if not file_bytes:
            raise ToolException(f"Artifact '{filepath}' not found or empty")

        # Detect MIME type using shared utility
        mime_type = detect_mime_type(file_bytes, filename)

        # Upload to Jira as attachment
        file_io = BytesIO(file_bytes)
        file_io.name = filename

        try:
            attachment_response = client.add_attachment_object(
                issue_key=issue_key,
                attachment=file_io
            )
        except Exception as e:
            raise ToolException(f"Failed to upload attachment to {issue_key}: {str(e)}")
        
        if not attachment_response or len(attachment_response) == 0:
            raise ToolException(f"Failed to upload attachment to {issue_key}")
        
        # Extract attachment info
        attachment_info = attachment_response[0] if isinstance(attachment_response, list) else attachment_response
        uploaded_filename = attachment_info.get('filename', filename)
        attachment_id = attachment_info.get('id')
        content_url = attachment_info.get('content', '')
        
        return {
            'filename': uploaded_filename,
            'mime_type': mime_type,
            'size': len(file_bytes),
            'attachment_id': attachment_id,
            'content_url': content_url
        }

    @tool_group('write')
    def add_file_to_issue_description(
        self,
        issue_key: str,
        filepath: str,
        filename: Optional[str] = None,
        position: Literal["append", "prepend"] = "append"
    ) -> str:
        """Upload file from artifact and add to issue description. Images/videos inline, others as links."""
        client = self._get_client()
        try:
            # Upload file to Jira
            upload_info = self._upload_file_from_artifact(client, issue_key, filepath, filename)
            uploaded_filename = upload_info['filename']
            mime_type = upload_info['mime_type']
            attachment_id = upload_info.get('attachment_id')
            content_url = upload_info.get('content_url', '')

            # Get current issue description
            issue = client.issue(issue_key)
            current_description_raw = issue.get('fields', {}).get('description', '') or ''
            
            # Handle v2 vs v3 differently
            if self.api_version == '3':
                # For v3: ADF with clickable link to attachment
                if isinstance(current_description_raw, dict):
                    current_adf = current_description_raw
                else:
                    current_adf = self._text_to_adf(current_description_raw or '')
                
                # Create paragraph with clickable link
                new_node = {
                    "type": "paragraph",
                    "content": [
                        {"type": "text", "text": "See attached file: "},
                        {
                            "type": "text",
                            "text": uploaded_filename,
                            "marks": [
                                {
                                    "type": "link",
                                    "attrs": {"href": content_url}
                                }
                            ]
                        }
                    ]
                }
                
                # Add to ADF content
                content = current_adf.get('content', [])
                if position == "prepend":
                    content.insert(0, new_node)
                else:
                    content.append(new_node)
                
                current_adf['content'] = content
                new_description = current_adf
            else:
                # For v2: Use wiki markup (works perfectly!)
                if isinstance(current_description_raw, dict):
                    current_description = self._adf_to_text(current_description_raw)
                else:
                    current_description = current_description_raw or ''
                
                # Create wiki markup for the attachment
                file_markup = self._get_file_markup(uploaded_filename, mime_type)
                
                # Add the file markup
                if position == "prepend":
                    new_description = f"{file_markup}\n\n{current_description}"
                else:
                    separator = "\n\n" if current_description else ""
                    new_description = f"{current_description}{separator}{file_markup}"
            
            # Update the description field
            client.update_issue_field(
                key=issue_key,
                fields={'description': new_description}
            )

            # Return success message
            issue_url = f"{self._site_url()}/browse/{issue_key}"
            file_type = "image" if mime_type.startswith('image/') else "video" if mime_type.startswith('video/') else "file"
            return (
                f"File '{uploaded_filename}' uploaded and added to {issue_key} description as {file_type}. "
                f"View at: {issue_url}"
            )
            
        except ToolException:
            raise
        except Exception as e:
            stacktrace = format_exc()
            logger.error(f"Error adding file to issue description: {stacktrace}")
            raise ToolException(f"Failed to add file to issue description: {str(e)}")

    @tool_group('write')
    def update_comment_with_file(
        self,
        issue_key: str,
        comment_id: str,
        filepath: str,
        filename: Optional[str] = None,
        position: Literal["append", "prepend"] = "append"
    ) -> str:
        """Upload file and add to existing comment. Images/videos inline, others as links."""
        client = self._get_client()
        try:
            # Upload file to Jira
            upload_info = self._upload_file_from_artifact(client, issue_key, filepath, filename)
            uploaded_filename = upload_info['filename']
            mime_type = upload_info['mime_type']
            content_url = upload_info.get('content_url', '')
            
            # Get existing comment
            comment = client.issue_get_comment(issue_key, comment_id)
            existing_body_raw = comment.get('body', '')
            
            # Handle v2 vs v3 differently
            if self.api_version == '3':
                # For v3: ADF with clickable link to attachment
                if isinstance(existing_body_raw, dict):
                    existing_adf = existing_body_raw
                else:
                    existing_adf = self._text_to_adf(existing_body_raw or '')
                
                # Create paragraph with clickable link
                new_node = {
                    "type": "paragraph",
                    "content": [
                        {"type": "text", "text": "See attached file: "},
                        {
                            "type": "text",
                            "text": uploaded_filename,
                            "marks": [
                                {
                                    "type": "link",
                                    "attrs": {"href": content_url}
                                }
                            ]
                        }
                    ]
                }
                
                # Add to ADF content
                content = existing_adf.get('content', [])
                if position == "prepend":
                    content.insert(0, new_node)
                else:
                    content.append(new_node)
                
                existing_adf['content'] = content
                new_body = existing_adf
            else:
                # For v2: Use wiki markup (works perfectly!)
                if isinstance(existing_body_raw, dict):
                    existing_body = self._adf_to_text(existing_body_raw)
                else:
                    existing_body = existing_body_raw or ''
                
                # Create wiki markup for the attachment
                file_markup = self._get_file_markup(uploaded_filename, mime_type)
                
                # Add the file markup
                if position == "prepend":
                    new_body = f"{file_markup}\n\n{existing_body}"
                else:
                    separator = "\n\n" if existing_body else ""
                    new_body = f"{existing_body}{separator}{file_markup}"
            
            # Update comment
            client.issue_edit_comment(issue_key, comment_id, new_body)

            issue_url = f"{self._site_url()}/browse/{issue_key}"
            file_type = "image" if mime_type.startswith('image/') else "video" if mime_type.startswith('video/') else "file"
            return (
                f"File '{uploaded_filename}' uploaded and added to {issue_key} comment {comment_id} as {file_type}. "
                f"View at: {issue_url}"
            )
            
        except ToolException:
            raise
        except Exception as e:
            stacktrace = format_exc()
            logger.error(f"Error updating comment with file: {stacktrace}")
            raise ToolException(f"Failed to update comment with file: {str(e)}")

    @tool_group('read')
    def list_projects(self) -> List[dict]:
        """ List all projects in Jira. """
        client = self._get_client()
        try:
            projects = client.projects()
            return self._parse_projects(projects)
        except Exception as e:
            logger.error(f"Error listing Jira projects: {format_exc()}")
            raise ToolException(f"Error listing Jira projects: {_error_summary(e)}") from e

    @tool_group('read')
    def get_attachments_content(self, jira_issue_key: str, attachment_pattern: Optional[str] = None):
        """ Extract the content of all attachments related to a specified Jira issue key.
         NOTE: only parsable attachments will be considered
         Args:
            jira_issue_key: The key of the Jira issue, e.g. "TEST-123
            attachment_pattern: Optional regex pattern to filter attachments by filename.
            If provided, only attachments with filenames matching this pattern will be processed.
         Returns:
            A string containing the content of all relevant attachments, separated by double newlines.
         """

        client = self._get_client()
        attachment_data = []
        attachments = client.get_attachments_ids_from_issue(issue=jira_issue_key)
        for attachment in attachments:
            if attachment_pattern and not re.search(attachment_pattern, attachment['filename']):
                logger.info(f"Skipping attachment {attachment['filename']} as it does not match pattern {attachment_pattern}")
                continue
            logger.info(f"Processing attachment {attachment['filename']} with ID {attachment['attachment_id']}")
            attachment_content = self._get_attachment_bytes(
                attachment['attachment_id'], attachment['filename']
            )
            if attachment_content is None:
                logger.error(
                    f"Failed to download attachment {attachment['filename']} for issue {jira_issue_key}; skipping.")
                continue
            content = self._read_whole_attachment(attachment_content, attachment['filename'])
            attachment_data.append("filename: " + attachment['filename'] + "\ncontent: " + content)

        return "\n\n".join(attachment_data)

    def _read_whole_attachment(self, content: bytes, filename: str) -> str:
        """Read an attachment as text without the splitting that indexing needs."""
        extension = f".{filename.rpartition('.')[2].lower()}"
        if extension in (*code_extensions, ".md"):
            filename, extension = f"{filename}.txt", ".txt"
        unsplit = {"max_tokens": sys.maxsize}
        documents = process_content_by_type(
            content, filename, llm=self.llm, fallback_extensions=[".txt", ".png"],
            chunking_config={extension: unsplit, ".txt": unsplit},
        )
        return "\n".join(document.page_content for document in documents)

    @tool_group('execute')
    def execute_generic_rq(self, method: str, relative_url: str, params: Optional[str] = "", *args):
        """Executes a generic JIRA tool request."""
        client = self._get_client()
        payload_params = parse_payload_params(params)
        if method == "GET":
            response = client.request(
                method=method,
                path=relative_url,
                params=payload_params,
                advanced_mode=True
            )
            client.raise_for_status(response)
            if re.match(self.issue_search_pattern, relative_url):
                response_text = process_search_response(self._site_url(), response, payload_params)
            else:
                response_text = response.text
        else:
            response = client.request(
                method=method,
                path=relative_url,
                data=payload_params,
                advanced_mode=True
            )
            client.raise_for_status(response)
            response_text = response.text
        response_string = f"HTTP: {method} {relative_url} -> {response.status_code} {response.reason} {response_text}"
        logger.debug(response_string)
        return response_string

    # Helper functions for image processing
    @staticmethod
    def _collect_context_for_image(content: str, image_marker: str, context_radius: int = 500) -> str:
        """
        Collect text surrounding an image reference to provide context.

        Args:
            content: The full content containing image markers
            image_marker: The specific image marker to find context around
            context_radius: Number of characters to include before and after the marker

        Returns:
            String containing text before and after the image marker
        """
        try:
            # Find the position of the image marker in the content
            pos = content.find(image_marker)
            if pos == -1:
                return ""

            # Calculate start position (don't go below 0)
            start = max(0, pos - context_radius)

            # Calculate end position (don't exceed content length)
            end = min(len(content), pos + len(image_marker) + context_radius)

            # Extract context
            context = content[start:end]

            # Add ellipsis if we truncated
            if start > 0:
                context = "..." + context
            if end < len(content):
                context = context + "..."

            return context
        except Exception as e:
            logger.warning(f"Error collecting context for image {image_marker}: {e}")
            return ""

    @staticmethod
    def _get_default_image_analysis_prompt() -> str:
        """
        Returns the default prompt for image analysis when none is provided.

        Returns:
            String containing structured prompt for image analysis
        """
        return """
        ## Image Analysis Task:
        Analyze this image and describe it in detail, focusing on structural elements and UI components rather than specific content details.
        Consider image type and context:
        ## Image Type: Diagrams (e.g., Sequence Diagram, Context Diagram, Component Diagram)
        **Prompt**:
        "Analyze the given diagram to identify and describe the connections and relationships between components. Provide a detailed flow of interactions, highlighting key elements and their roles within the system architecture. Provide result in functional specification format ready to be used by BA's, Developers and QA's."
        ## Image Type: Application Screenshots
        **Prompt**:
        "Examine the application screenshot to construct a functional specification. Detail the user experience by identifying and describing all UX components, their functions, and the overall flow of the screen."
        ## Image Type: Free Form Screenshots (e.g., Text Documents, Excel Sheets)
        **Prompt**:
        "Extract and interpret the text from the screenshot. Establish and describe the relationships between the text and any visible components, providing a comprehensive understanding of the content and context."
        ## Image Type: Mockup Screenshots
        **Prompt**:
        "Delve into the UX specifics of the mockup screenshot. Offer a detailed description of each component, focusing on design elements, user interactions, and the overall user experience."

        Focus on:
        1. UI components and their arrangement (buttons, forms, navigation elements, etc.)
        2. Visual structure and layout patterns
        3. Functional elements if it's a screenshot or diagram
        4. General purpose and type of the interface or diagram shown
        5. Overall context and functionality represented

        ### Instructions and Important guidelines:
        - Prioritize describing the PURPOSE and FUNCTION of interface elements over their specific content
        - For media content (like movie/video thumbnails), mention the presence of media elements but DON'T focus on specific titles
        - For text fields, describe their purpose (e.g., "username field", "search box") rather than the exact text entered
        - For diagrams, focus on the type of relationship shown rather than specific entity names
        - Provide a comprehensive description that focuses on HOW the interface works rather than the specific content displayed
        - Ensure clarity and precision in the analysis for each image type.
        - Avoid introducing information does not present in the image.
        - Maintain a structured and logical flow in the output to enhance understanding and usability.
        - Avoid presenting the entire prompt for user.
        """

    def _process_image_with_llm(self, image_data, image_name: str = "", context_text: str = "", custom_prompt: str = None):
        """
        Process an image with LLM including surrounding context

        Args:
            image_data: Binary image data
            image_name: Name of the image for reference
            context_text: Surrounding text context
            custom_prompt: Optional custom prompt for the LLM

        Returns:
            Generated description from the LLM
        """
        try:
            from PIL import Image, UnidentifiedImageError
            from ...runtime.langchain.tools.utils import encode_image_bytes_for_llm

            # Get the LLM instance
            llm = self.llm
            if not llm:
                raise ToolException(
                    "LLM is required for image processing but is not configured in this toolkit instance."
                )

            # Validate the input image (raise on unidentifiable bytes) so we
            # return a caller-friendly error instead of failing inside the LLM
            # payload builder.
            try:
                bio = BytesIO(image_data)
                bio.seek(0)
                image = Image.open(bio)
                image.load()
            except UnidentifiedImageError:
                logger.warning(f"PIL cannot identify the image format for {image_name}")
                return f"[Could not identify image format for {image_name}]"
            except Exception as img_error:
                logger.warning(f"Error loading image {image_name}: {str(img_error)}")
                return f"[Error loading image {image_name}: {str(img_error)}]"

            try:
                byte_array, image_format = encode_image_bytes_for_llm(image_data)
            except Exception as conv_error:
                logger.warning(f"Error converting image {image_name}: {str(conv_error)}")
                return f"[Error converting image {image_name}: {str(conv_error)}]"

            # Use default or custom prompt, augmented with any context.
            prompt = custom_prompt if custom_prompt else self._get_default_image_analysis_prompt()
            if image_name or context_text:
                prompt += "\n\n## Additional Context Information:\n"
                if image_name:
                    prompt += f"- Image Name/Reference: {image_name}\n"
                if context_text:
                    prompt += f"- Surrounding Content: {context_text}\n"
                prompt += "\nPlease incorporate this contextual information in your description when relevant."

            return perform_llm_prediction_for_image_bytes(
                byte_array, llm, prompt,
                image_format=image_format,
                cache=self._image_cache,
                image_name=image_name,
            )
        except Exception as e:
            logger.error(f"Error processing image with LLM: {str(e)}")
            return f"[Image processing error: {str(e)}]"

    def _download_attachment(self, attachment_url):
        """
        Download an attachment from a URL using the already authenticated Jira client

        Args:
            attachment_url: URL to the attachment

        Returns:
            Binary content of the attachment or None if failed
        """
        try:
            # Extract the path from the URL - the client is already configured with base URL
            # and authentication, so we just need the path part
            relative_path = attachment_url
            for prefix in filter(None, (self.oauth_api_base, self.base_url)):
                if attachment_url.startswith(prefix):
                    relative_path = attachment_url[len(prefix):]
                    break

            # Remove leading slash if present
            if relative_path.startswith('/'):
                relative_path = relative_path[1:]

            logger.info(f"Downloading attachment using relative path: {relative_path}")

            # Use the existing authenticated client to get the attachment
            response = self._client.request(
                method="GET",
                path=relative_path,
                advanced_mode=True,
                headers={"User-Agent": "Mozilla/5.0 (compatible; JiraAPI/1.0; Python)"}
            )

            # Check if we got a successful response
            if response.status_code == 200:
                content = response.content
                content_type = response.headers.get('Content-Type', '')
                logger.info(f"Attachment content type: {content_type}")

                # Check for HTML content which likely indicates an error or login page
                if 'text/html' in content_type.lower():
                    logger.warning(f"Received HTML instead of attachment data. Authentication issue likely.")
                    return None

                # Basic validation of image data
                if len(content) < 100:
                    logger.warning(f"Downloaded content suspiciously small ({len(content)} bytes)")
                    return None

                return content
            else:
                logger.error(f"Failed to download attachment: HTTP {response.status_code} - {response.reason}")
                return None

        except Exception as e:
            logger.error(f"Error downloading attachment: {str(e)}")
            return None

    def _download_attachment_v3(self, attachment_id: str, filename: str | None = None) -> Optional[bytes]:
        """Download Jira attachment using metadata content URL (required for REST v3 / Cloud)."""
        try:
            metadata = self._client.get_attachment(attachment_id)
        except Exception as e:
            logger.error(f"Failed to retrieve metadata for attachment {attachment_id}: {str(e)}")
            return None

        download_url = metadata.get('content') or metadata.get('_links', {}).get('content')

        if not download_url:
            logger.warning(
                f"Attachment {attachment_id} ({filename}) metadata does not include a content URL; falling back.")
            return None

        logger.info(f"Downloading attachment {attachment_id} via metadata content URL (v3).")
        content = self._download_attachment(download_url)

        if content is None:
            logger.error(
                f"Failed to download attachment {attachment_id} ({filename}) from v3 content URL: {download_url}")

        return content

    def _get_attachment_bytes(self, attachment_id: str, filename: str) -> Optional[bytes]:
        """Fetch attachment bytes using the endpoint appropriate for this deployment.

        Cloud / REST v3 require a signed URL from the attachment metadata.
        Server / DC expose the binary at /secure/attachment/{id}/{filename};
        their /rest/api/2/attachment/content/{id} returns 404, so calling it
        unconditionally produced spurious ERROR logs on every attachment.
        """
        client = self._get_client()
        api_version = str(getattr(client, "api_version", "2"))
        is_cloud = bool(self.cloud) or api_version in {"3", "latest"}

        if is_cloud:
            content = self._download_attachment_v3(attachment_id, filename)
            if content is not None:
                return content
            try:
                return client.get_attachment_content(attachment_id)
            except Exception as e:
                logger.error(
                    f"Failed to download attachment {filename} (id={attachment_id}) via Cloud endpoints: {e}")
                return None

        try:
            return client.get(
                path=f"secure/attachment/{attachment_id}/{filename}",
                not_json_response=True,
            )
        except Exception as e:
            logger.error(
                f"Failed to download attachment {filename} (id={attachment_id}) via Server/DC endpoint: {e}")
            return None

    @staticmethod
    def _attachment_id_from_href(href: str) -> Optional[str]:
        if not href:
            return None
        m = _ATTACHMENT_HREF_RE.search(href)
        if m:
            return m.group(1) or m.group(2) or m.group(3)
        return None

    def _extract_image_data(self, field_data):
        """
        Convert ADF (Atlassian Document Format) — or a list of nodes, or a plain
        string — into readable text with image references rendered as wiki-style
        `!ref!` markup that `_extend_data`'s regex (and AttachmentResolver) can
        consume.

        Two image-reference sources are recognised:
          * `media`/`mediaSingle`/`mediaGroup`/`mediaInline` nodes — the canonical
            inline-image case. Emits `!{alt}|alt="{alt}"!`, falling back to the
            media node's `id` when alt is empty (the resolver supports lookup
            by attachment id).
          * Text nodes carrying a `link` mark whose href points to an attachment
            URL (`/rest/api/3/attachment/content/{id}` on Cloud,
            `/secure/attachment/{id}/...` on Server/DC). The visible link text
            is preserved AND a `!{id}!` token is appended so the indexer regex
            picks it up.

        Plain-string inputs (Server/DC wiki markup) pass through unchanged.

        The walker visits every ADF node type used in real Jira issues so that
        text from headings, lists, tables, blockquotes, marked-up runs, etc.
        survives intact — the previous implementation only kept the first child
        of each paragraph and dropped headings/lists/marked text entirely.
        """
        # Strings: passthrough (Server/DC wiki markup or already-stringified text).
        if isinstance(field_data, str):
            return field_data

        # Lists of nodes — concatenate without padding.
        if isinstance(field_data, list):
            return ''.join(self._extract_image_data(n) for n in field_data)

        if not isinstance(field_data, dict):
            return ''

        # Legacy attachment-payload shape: {filename: '...', content: <bytes>}.
        # Only fires when content is NOT a list of ADF nodes.
        if (
            'filename' in field_data
            and 'content' in field_data
            and not isinstance(field_data.get('content'), list)
        ):
            return f"!{field_data['filename']}|alt={field_data['filename']}!"

        node_type = field_data.get('type')

        # Top-level ADF document.
        if node_type == 'doc':
            text = self._extract_image_data(field_data.get('content', []))
            return text.rstrip('\n')

        if node_type == 'text':
            text = field_data.get('text', '') or ''
            for mark in field_data.get('marks') or []:
                if mark.get('type') == 'link':
                    href = (mark.get('attrs') or {}).get('href', '')
                    aid = self._attachment_id_from_href(href)
                    if aid:
                        # Preserve link text AND emit a regex-matchable ref so
                        # AttachmentResolver.by_id can look it up.
                        return f"{text} !{aid}!"
            return text

        if node_type == 'paragraph':
            return self._extract_image_data(field_data.get('content', [])) + '\n\n'

        if node_type == 'heading':
            level = (field_data.get('attrs') or {}).get('level', 1)
            try:
                level = max(1, min(6, int(level)))
            except (TypeError, ValueError):
                level = 1
            inner = self._extract_image_data(field_data.get('content', []))
            return ('#' * level) + ' ' + inner + '\n\n'

        if node_type == 'bulletList':
            items = []
            for item in field_data.get('content', []):
                inner = self._extract_image_data(item.get('content', [])).strip()
                if inner:
                    items.append('- ' + inner.replace('\n', '\n  '))
            return ('\n'.join(items) + '\n\n') if items else ''

        if node_type == 'orderedList':
            items = []
            for idx, item in enumerate(field_data.get('content', []), start=1):
                inner = self._extract_image_data(item.get('content', [])).strip()
                if inner:
                    items.append(f'{idx}. ' + inner.replace('\n', '\n   '))
            return ('\n'.join(items) + '\n\n') if items else ''

        if node_type == 'listItem':
            return self._extract_image_data(field_data.get('content', []))

        if node_type == 'blockquote':
            inner = self._extract_image_data(field_data.get('content', [])).rstrip('\n')
            if not inner:
                return ''
            quoted = '\n'.join('> ' + line if line else '>' for line in inner.split('\n'))
            return quoted + '\n\n'

        if node_type == 'codeBlock':
            inner = self._extract_image_data(field_data.get('content', []))
            return '```\n' + inner.rstrip('\n') + '\n```\n\n'

        if node_type == 'rule':
            return '\n---\n\n'

        if node_type == 'hardBreak':
            return '\n'

        if node_type == 'mention':
            attrs = field_data.get('attrs') or {}
            return '@' + (attrs.get('text') or attrs.get('displayName') or attrs.get('id') or '')

        if node_type == 'emoji':
            attrs = field_data.get('attrs') or {}
            return attrs.get('shortName') or attrs.get('text') or ''

        if node_type == 'inlineCard':
            attrs = field_data.get('attrs') or {}
            return attrs.get('url') or ''

        if node_type in ('mediaSingle', 'mediaGroup'):
            return self._extract_image_data(field_data.get('content', []))

        if node_type in ('media', 'mediaInline'):
            attrs = field_data.get('attrs') or {}
            if attrs.get('type') in ('file', 'link', None):
                alt = attrs.get('alt') or ''
                ref = alt or attrs.get('id') or ''
                if ref:
                    return f'!{ref}|alt="{alt}"!'
            return ''

        if node_type == 'table':
            return self._extract_image_data(field_data.get('content', [])) + '\n'

        if node_type == 'tableRow':
            cells = []
            for cell in field_data.get('content', []):
                cells.append(self._extract_image_data(cell.get('content', [])).strip().replace('\n', ' '))
            return '| ' + ' | '.join(cells) + ' |\n'

        if node_type in ('tableCell', 'tableHeader'):
            return self._extract_image_data(field_data.get('content', []))

        # Unknown node: walk children if present so we don't silently drop content.
        if isinstance(field_data.get('content'), list):
            return self._extract_image_data(field_data['content'])

        return ''

    @tool_group('read')
    def get_field_with_image_descriptions(self, jira_issue_key: str, field_name: str, prompt: Optional[str] = None,
                                          context_radius: int = 500, process_images: bool = True):
        """
        Get a field from Jira issue and augment any images in it with textual descriptions that include
        image names and contextual information from surrounding text.

        This method will:
        1. Extract the specified field content from Jira
        2. Detect images in the content
        3. Retrieve and process each image with an LLM, providing surrounding context (if process_images=True)
        4. Replace image references with the generated text descriptions (if process_images=True)

        Args:
            jira_issue_key: The Jira issue key to retrieve field from (e.g., 'TEST-1234')
            field_name: The field containing images (e.g., 'description')
            prompt: Custom prompt for the LLM when analyzing images. If None, a default prompt will be used.
            context_radius: Number of characters to include before and after each image for context. Default is 500.
            process_images: Whether to process images with LLM. Set to False to return raw field content
                            without image processing. Default is True.

        Returns:
            The field content with image references replaced with contextual descriptions,
            or raw field content when process_images=False
        """
        client = self._get_client()
        try:
            # Get the specified field from the Jira issue
            jira_issue = client.issue(jira_issue_key, fields=field_name)
            field_content = jira_issue.get('fields', {}).get(field_name)

            if not field_content:
                existing_fields = [key for key, value in client.issue(jira_issue_key).get("fields").items() if
                                value is not None]
                existing_fields_str = ', '.join(existing_fields)
                return f"Unable to find field '{field_name}' or it's empty. Available fields are: {existing_fields_str}"

            # Handle multiple images or non-string content
            field_content = self._extract_image_data(field_content)

            if not process_images:
                logger.info(f"Image processing skipped for field '{field_name}' of issue '{jira_issue_key}' (process_images=False)")
                return f"Field '{field_name}' from issue '{jira_issue_key}':\n\n{field_content}"

            if not self.llm:
                raise ToolException(
                    "LLM is required for image processing but is not configured in this toolkit instance. "
                    "Please configure an LLM in the toolkit settings or set process_images=False to skip image processing."
                )

            # Regular expression to find image references in Jira markup
            image_pattern = r'!([^!|]+)(?:\|[^!]*)?!'

            # Create an AttachmentResolver to efficiently handle attachment lookups
            attachment_resolver = AttachmentResolver(client, jira_issue_key)

            def process_image_match(match):
                """Process each image reference and get its contextual description"""
                image_ref = match.group(1)
                full_match = match.group(0) # The complete image reference with markers

                logger.info(f"Processing image reference: {image_ref} (full match: {full_match})")

                try:
                    # Use the AttachmentResolver to find the attachment
                    attachment = attachment_resolver.find_attachment(image_ref)

                    if not attachment:
                        logger.warning(f"Could not find attachment for reference: {image_ref}")
                        return f"[Image: {image_ref} - attachment not found]"

                    # Get the content URL and download the image
                    content_url = attachment.get('content')
                    if not content_url:
                        logger.error(f"No content URL found in attachment: {attachment}")
                        return f"[Image: {image_ref} - no content URL]"

                    image_name = attachment.get('filename', image_ref)

                    # Collect surrounding content
                    context_text = self._collect_context_for_image(field_content, full_match, context_radius)

                    # Download the image data
                    logger.info(f"Downloading image from URL: {content_url}")
                    image_data = self._download_attachment(content_url)

                    if not image_data:
                        logger.error(f"Failed to download image from URL: {content_url}")
                        return f"[Image: {image_ref} - download failed]"

                    # Process with LLM (will use cache if available)
                    description = self._process_image_with_llm(image_data, image_name, context_text, prompt)
                    return f"[Image {image_name} Description: {description}]"

                except Exception as img_e:
                    logger.error(f"Error processing image {image_ref}: {str(img_e)}")
                    return f"[Image: {image_ref} - Error: {str(img_e)}]"

            # Replace each image reference with its description
            augmented_content = re.sub(image_pattern, process_image_match, field_content)

            return f"Field '{field_name}' from issue '{jira_issue_key}' with image descriptions:\n\n{augmented_content}"

        except Exception as e:
            from traceback import format_exc
            stacktrace = format_exc()
            logger.error(f"Error processing field with images: {stacktrace}")
            return f"Error processing field with images: {str(e)}"

    def process_image_match(self, match, body, attachment_resolver, context_radius=500, prompt=None):
        """Process each image reference and get its contextual description"""
        image_ref = match.group(1)
        full_match = match.group(0)  # The complete image reference with markers

        logger.info(f"Processing image reference: {image_ref} (full match: {full_match})")

        try:
            # Use the AttachmentResolver to find the attachment
            attachment = attachment_resolver.find_attachment(image_ref)

            if not attachment:
                logger.warning(f"Could not find attachment for reference: {image_ref}")
                if image_ref.startswith("http://") or image_ref.startswith("https://"):
                    content_url = image_ref
                    image_name = image_ref.split("/")[-1]  # Extract the name from the URL
                    response = requests.get(content_url, timeout=10)
                    response.raise_for_status()
                    image_data = response.content
                else:
                    logger.error(f"Invalid image reference: {image_ref}")
                    return f"[Image: {image_ref} - attachment not found]"
            else:
                # Get the content URL and download the image
                content_url = attachment.get('content')
                if not content_url:
                    logger.error(f"No content URL found in attachment: {attachment}")
                    return f"[Image: {image_ref} - no content URL]"

                image_name = attachment.get('filename', image_ref)

                # Download the image data
                logger.info(f"Downloading image from URL: {content_url}")
                image_data = self._download_attachment(content_url)

                if not image_data:
                    logger.error(f"Failed to download image from URL: {content_url}")
                    return f"[Image: {image_ref} - download failed]"

            # Collect surrounding content
            context_text = self._collect_context_for_image(body, full_match, context_radius)

            # Process with LLM (will use cache if available)
            description = self._process_image_with_llm(image_data, image_name, context_text, prompt)
            return f"[Image {image_name} Description: {description}]"

        except Exception as e:
            logger.error(f"Error retrieving attachment {image_ref}: {str(e)}")
            return f"[Image: {image_ref} - Error: {str(e)}]"

    def get_processed_comments_list_with_image_description(self, client: Jira, jira_issue_key: str, prompt: Optional[str] = None, context_radius: int = 500, process_images: bool = True):
        # Retrieve all comments for the issue
        comments = client.issue_get_comments(jira_issue_key)

        if not comments or not comments.get('comments'):
             return []

        processed_comments = []

        # Create an AttachmentResolver to efficiently handle attachment lookups
        attachment_resolver = AttachmentResolver(client, jira_issue_key)

        # Regular expression to find image references in Jira markup
        image_pattern = r'!([^!|]+)(?:\|[^!]*)?!'

        # Process each comment
        for comment in comments['comments']:
            comment_body = comment.get('body', '')
            if not comment_body:
                continue

            comment_author = comment.get('author', {}).get('displayName', 'Unknown')
            comment_created = comment.get('created', 'Unknown date')
            comment_body = self._extract_image_data(comment_body)

            if process_images:
                # Process the comment body by replacing image references with descriptions
                processed_body = re.sub(image_pattern,
                                        lambda match: self.process_image_match(match, comment_body, attachment_resolver, context_radius, prompt),
                                        comment_body)
            else:
                processed_body = comment_body

            # Add the processed comment to our results
            processed_comments.append({
                "author": comment_author,
                "created": comment_created,
                "id": comment.get('id'),
                "original_content": comment_body,
                "processed_content": processed_body
            })
        
        return processed_comments

    @tool_group('read')
    def get_comments_with_image_descriptions(self, jira_issue_key: str, prompt: Optional[str] = None, context_radius: int = 500, process_images: bool = True):
        """
        Get all comments from Jira issue and augment any images in them with textual descriptions.

        This method will:
        1. Extract all comments from the specified Jira issue
        2. Detect images in each comment
        3. Retrieve and process each image with an LLM, providing surrounding context (if process_images=True)
        4. Replace image references with the generated text descriptions (if process_images=True)

        Args:
            jira_issue_key: The Jira issue key to retrieve comments from (e.g., 'TEST-1234')
            prompt: Custom prompt for the LLM when analyzing images. If None, a default prompt will be used.
            context_radius: Number of characters to include before and after each image for context. Default is 500.
            process_images: Whether to process images with LLM. Set to False to return raw comments without
                            image processing. Default is True.

        Returns:
            The comments with image references replaced with contextual descriptions,
            or raw comments when process_images=False
        """
        client = self._get_client()
        try:
            if process_images and not self.llm:
                raise ToolException(
                    "LLM is required for image processing but is not configured in this toolkit instance. "
                    "Please configure an LLM in the toolkit settings or set process_images=False to skip image processing."
                )
            processed_comments = self.get_processed_comments_list_with_image_description(client=client,
                                                                                         jira_issue_key=jira_issue_key,
                                                                                         prompt=prompt,
                                                                                         context_radius=context_radius,
                                                                                         process_images=process_images)
            if not processed_comments:
                return f"No comments found for issue '{jira_issue_key}'"
            # Format the output
            result = f"Comments from issue '{jira_issue_key}' with image descriptions:\n\n"
            for idx, comment in enumerate(processed_comments, 1):
                result += f"Comment #{idx} by {comment['author']} on {comment['created']}:\n"
                result += f"{comment['processed_content']}\n\n"

            return result

        except Exception as e:
            stacktrace = format_exc()
            logger.error(f"Error processing comments with images: {stacktrace}")
            return f"Error processing comments with images: {str(e)}"

    def _chunk_source_location(self, metadata: Dict[str, Any]) -> Optional[str]:
        return metadata.get('issue_key')

    def _chunk_source_url(self, metadata: Dict[str, Any]) -> Optional[str]:
        issue_key = metadata.get('issue_key')
        return web_url(web_base(self.base_url), "browse", encode_ref(issue_key)) if issue_key else None

    # A full run that read every issue of its query may remove the issues that left it.
    loader_attests_completion = True

    def _indexed_item(self, key: str, entry: Dict[str, Any],
                      listing: index_change_check.SourceListing) -> index_change_check.ListedItem:
        metadata = entry.get('metadata') or {}
        # No path on either side, so the report names an issue by its key.
        return index_change_check.ListedItem(
            key=key, name=str(metadata.get('issue_key') or ''), path='', marker=self._stored_marker(metadata))

    def _stored_marker(self, metadata: Dict[str, Any]) -> str:
        return _issue_marker(metadata.get('updated_on'))

    def _run_scope_keys(self, index_configuration: Dict[str, Any]) -> Dict[str, Any]:
        return {'jql': str(index_configuration.get('jql') or '').strip() or None,
                'max_total_issues': _max_total_issues(index_configuration)}

    def _is_base_row(self, doc_key: str, entry: Dict[str, Any], dependent_keys: set) -> bool:
        """True for a row that stands for a source item. An entry that shows an issue row does,
        also when an older index lists its number as the bare comment id of another issue.
        """
        if (entry.get('metadata') or {}).get('type') == 'jira_issue':
            dependent_keys = set()
        return super()._is_base_row(doc_key, entry, dependent_keys)

    def _issues_still_matching(self, jql: Optional[str],
                               issue_ids: set) -> Optional[List[index_change_check.ListedItem]]:
        """The issues among `issue_ids` that match the saved query now, or None when Jira does not
        confirm it. A walk over the result pages can skip an issue that is edited during the walk
        and still reach the last page, so a missing issue alone is no proof that it left the query.
        """
        ids = sorted(issue_id for issue_id in issue_ids if issue_id.isdecimal())
        if not ids:
            return []
        client = self._get_client()
        saved = _without_order(jql or _ALL_ISSUES_JQL)
        # Server and Data Center can reject a query that names a deleted id while validation is on.
        validate_query = None if self.api_version == '3' else 'false'
        found: List[index_change_check.ListedItem] = []
        gaps: List[str] = []
        try:
            # 100 ids fit one result page.
            for start in range(0, len(ids), 100):
                query = f"id in ({','.join(ids[start:start + 100])})"
                if saved:
                    query += f" AND ({saved})"
                for batch in self._jql_get_tickets(client, query, fields='updated', validate_query=validate_query,
                                                   on_listing_gap=gaps.append):
                    found.extend(_listed_issue(issue) for issue in batch)
        except (requests.RequestException, ValueError, KeyError):
            return None
        return None if gaps else found

    def _add_scope_blocker(self, listing: index_change_check.SourceListing, configuration: Dict[str, Any],
                           metadata: Dict[str, Any]):
        """Add the scope blocker, then confirm the indexed issues that a complete listing lacks.

        This is the one step of the check that gets both the listing and the index name before
        the two are compared. An issue that still matches joins the listing. Without an answer
        the listing is incomplete, so the report names no removed issue.
        """
        super()._add_scope_blocker(listing, configuration, metadata)
        if not listing.complete:
            return
        indexed_data = self._get_indexed_data(metadata.get('collection'))
        dependent_keys = self._dependent_keys(indexed_data)
        listed = {item.key for item in listing.items}
        unlisted = {key for key, entry in indexed_data.items()
                    if key not in listed and self._is_base_row(key, entry, dependent_keys)}
        matching = self._issues_still_matching(configuration.get('jql'), unlisted)
        if matching is None:
            listing.complete = False
            listing.gaps.append("Jira did not confirm which unlisted issues left the query")
        else:
            listing.items.extend(matching)

    def _list_source_items(self, index_configuration: Dict[str, Any]) -> index_change_check.SourceListing:
        """The issues of the saved JQL query, read with their update time only."""
        client = self._get_client()
        items: List[index_change_check.ListedItem] = []
        gaps: List[str] = []
        try:
            for batch in self._jql_get_tickets(
                    client, index_configuration.get('jql') or _ALL_ISSUES_JQL, fields='updated',
                    limit=_max_total_issues(index_configuration), on_listing_gap=gaps.append):
                items.extend(_listed_issue(issue) for issue in batch)
        except (requests.RequestException, ValueError, KeyError) as e:
            if getattr(getattr(e, 'response', None), 'status_code', None) != 429:
                raise ToolException(f"Unable to list Jira issues: {e}") from e
            # The issues read so far stay in the report, which then says it is incomplete.
            gaps.append(f"Jira answered 429 (rate limit) after {len(_RATE_LIMIT_WAITS)} retries")
        return index_change_check.SourceListing(
            items=items, complete=not gaps, gaps=gaps, id_family="jira issue id", attest_blockers=list(gaps))

    def _run_may_remove_orphans(self, gaps: List[str], listed: int, failed: int) -> bool:
        """True when this run read every issue of its query, so the clean-up may remove the other issues."""
        run = getattr(self, '_index_run', None)
        if run is None or gaps or failed:
            return False
        if listed == 0 and self._has_previous_index_run():
            # An empty result can come from a lost permission, so the run keeps the rows.
            return False
        return not run.meta_existed or run.run_scope == run.last_run_scope

    def _collect_orphan_candidates(self, indexed_data: Dict[str, Dict[str, Any]],
                                   seen_keys: set) -> tuple:
        """The rows an attested run removes for the issues that left its query: the issue rows, and
        the comment and attachment rows of those issues. The count is the number of issues.

        An attested run first asks Jira which unseen issues still match, and keeps their rows.
        When Jira does not confirm them, the run is no longer attested: it removes none of the
        candidate rows, and the run result warns about the kept issues.
        """
        run = getattr(self, '_index_run', None)
        dependents_by_parent = self._dependents_by_parent(indexed_data)
        alive = set(seen_keys)
        if run is not None and run.loader_attested:
            dependent_keys = self._dependent_keys(indexed_data)
            issue_ids = {key for key, entry in indexed_data.items()
                         if self._is_base_row(key, entry, dependent_keys)} | set(dependents_by_parent)
            matching = self._issues_still_matching((run.run_scope or {}).get('jql'), issue_ids - alive)
            if matching is None:
                logger.warning("Jira index run removes no issue: Jira did not confirm which issues left the query")
                run.loader_attested = False
            else:
                alive.update(item.key for item in matching)
        kept = set(alive)
        if run is not None:
            # An older index stores a comment under its bare id, which can equal an issue id; one
            # entry then holds both rows. A Clean index writes the comment again only for an issue
            # it read, so the entry stays while another issue that lists it is alive.
            for holder in (alive - seen_keys if run.clean_index else alive):
                dependents = (indexed_data.get(holder) or {}).get(IndexerKeywords.DEPENDENT_DOCS.value) or []
                kept.update(str(dependent) for dependent in dependents)
        orphan_ids, orphan_issue_count = super()._collect_orphan_candidates(indexed_data, kept)
        # The base list leaves out rows with a parent, so they would stay searchable after
        # their issue is gone, and the change check does not look at them.
        for parent, dependents in dependents_by_parent.items():
            if parent in alive:
                continue
            for key in dependents:
                if key not in kept:
                    orphan_ids.extend(str(row_id) for row_id in indexed_data[key]['all_chunks'])
        return orphan_ids, orphan_issue_count

    def _append_retained_orphan_warning(self, report: Dict[str, Any]):
        """Warn about the kept issues in Jira terms.

        The Jira loader does attest completion, so the base text ("the loader cannot confirm
        source deletions") would be wrong here. The run keeps rows when Jira did not confirm
        which issues left the query, and a later run can remove them.
        """
        run = getattr(self, '_index_run', None)
        if run is None or not run.orphan_candidate_ids or run.loader_attested:
            return
        count = run.orphan_candidate_doc_count
        noun = self.index_item_labels[0] if count == 1 else self.index_item_labels[1]
        report.setdefault("warnings", []).append(
            f"Kept {count} previously indexed {noun} that this run did not return: "
            "Jira did not confirm which issues left the query, so they stay searchable. "
            "Run the index again to remove the issues that left the query."
        )

    def _base_loader(self, **kwargs) -> Generator[Document, None, None]:
        """
        Base loader for Jira issues, used to load issues as documents.
        Uses the existing Jira client instance to fetch and process issues.
        After the last issue it reports completion when `_run_may_remove_orphans` allows it.
        It logs a listing gap or a failed issue. The run result counts failed issues and names a sample.
        """
        client = self._get_client()

        # Extract parameters from kwargs
        jql = kwargs.get('jql')
        self._record_index_source(location=join_location(web_host(self.base_url), f"JQL: {jql}" if jql else None),
                                  url=web_base(self.base_url))
        fields_to_extract = kwargs.get('fields_to_extract')
        fields_to_index = kwargs.get('fields_to_index')
        max_total_issues = _max_total_issues(kwargs)
        gaps: List[str] = []
        listed = 0
        failed = 0

        # set values for skipped attachment extension
        self._skipped_attachment_extensions = kwargs.get('skip_attachment_extensions', [])
        self._include_attachments = kwargs.get('include_attachments', False)
        self._included_fields = fields_to_extract.copy() if fields_to_extract else []
        self._include_comments = kwargs.get('include_comments', False)
        self._process_images = kwargs.get('process_images', False)
        self._chunking_tool = kwargs.get('chunking_tool', None)

        try:
            # Prepare fields to extract
            DEFAULT_FIELDS = ['status', 'summary', 'reporter', 'description', 'created', 'updated', 'assignee', 'project', 'issuetype']
            fields = DEFAULT_FIELDS.copy()

            if fields_to_extract:
                fields.extend(fields_to_extract)

            if self._include_attachments:
                fields.append('attachment')

            # Use provided JQL query or default to all issues
            if not jql:
                jql_query = _ALL_ISSUES_JQL
            else:
                jql_query = jql

            # Remove duplicates and prepare fields
            final_fields = ','.join({field.lower() for field in fields})

            # Fetch issues using the existing Jira client
            issue_generator = self._jql_get_tickets(
                client,
                jql_query,
                fields=final_fields,
                limit=max_total_issues,
                on_listing_gap=gaps.append
            )

            # Process each batch of issues
            for issues_batch in issue_generator:
                listed += len(issues_batch)
                for issue in issues_batch:
                    try:
                        issue_doc = self._process_issue_for_indexing(
                            issue,
                            fields_to_index
                        )
                        if issue_doc:
                            yield issue_doc
                        else:
                            failed += 1
                            self._track_skipped_document(issue.get('key', 'unknown'), reason="error")
                    except Exception as e:
                        failed += 1
                        issue_key = issue.get('key', 'unknown')
                        logger.error(f"Failed to process issue {issue_key}: {str(e)}")
                        self._track_skipped_document(issue_key, reason="error")

        except Exception as e:
            logger.error(f"Error loading Jira issues: {str(e)}")
            raise ToolException(f"Unable to load Jira issues: {str(e)}")

        # A gap text can hold a configured value, so the log lines are fixed.
        if gaps:
            logger.warning("Jira index run cannot remove unseen issues: the listing is incomplete")
        if failed:
            logger.warning("Jira index run cannot remove unseen issues: some issues failed to process")
        if self._run_may_remove_orphans(gaps, listed, failed):
            self._attest_loader_completion()

    def _extend_data(self, documents: Generator[Document, None, None]):
        image_pattern = r'!([^!|]+)(?:\|[^!]*)?!'
        # Resolve attachments and run vision-LLM image description only when the caller
        # opted in via process_images, an LLM is configured, and the description actually
        # contains image markup. Skipping this avoids 3+ Jira REST calls and per-image LLM
        # calls per issue on the indexing hot path.
        process_images = bool(getattr(self, '_process_images', False)) and self.llm is not None
        for doc in documents:
            content = doc.page_content
            if process_images and re.search(image_pattern, content):
                attachment_resolver = AttachmentResolver(self._client, doc.metadata['issue_key'])
                content = re.sub(image_pattern,
                                 lambda match: self.process_image_match(match,
                                                                        doc.page_content,
                                                                        attachment_resolver),
                                 doc.page_content)
            doc.metadata[IndexerKeywords.CONTENT_IN_BYTES.value] = content.encode('utf-8')
            doc.metadata[IndexerKeywords.CONTENT_FILE_NAME.value] = f"base_doc{file_extension_by_chunker(self._chunking_tool)}"
            yield doc

    def _dependents_diverged(self, document: Document, idx_data) -> bool:
        # Jira mixes two dep types in dependent_docs: attachments (attach_*) and
        # comments (comment_*, or the bare id in an older index). Comments track the
        # parent issue's updated timestamp (a new comment bumps issue.fields.updated),
        # so parent updated_on already covers them. Attachments do not bump updated_on
        # on every Jira instance, so diff those specifically against the attach_*
        # subset of the stored set.
        # Reads the pre-populated `_attachments_data` (set in _process_issue_for_indexing
        # from the JQL batch that already requested the 'attachment' field) — no extra
        # REST call.
        if not getattr(self, '_include_attachments', False):
            return False
        if '_attachments_data' not in document.metadata:
            return False
        stored_attach = {
            s for s in (idx_data.get(IndexerKeywords.DEPENDENT_DOCS.value, []) or [])
            if isinstance(s, str) and s.startswith('attach_')
        }
        attachments = document.metadata['_attachments_data']
        current = set()
        for attachment in attachments:
            filename = attachment.get('filename', '') or ''
            ext = f".{filename.split('.')[-1].lower()}" if '.' in filename else ''
            if ext in self._skipped_attachment_extensions:
                continue
            att_id = attachment.get('id')
            if att_id is not None:
                current.add(f"attach_{att_id}")
        return current != stored_attach

    def _process_document(self, base_document: Document) -> Generator[Document, None, None]:
        """
        Process a base document to extract and index Jira issues extra fields: comments, attachments, etc..
        """
        client = self._get_client()
        issue_key = base_document.metadata.get('issue_key')
        # get attachments content
        if self._include_attachments:
            attachments = base_document.metadata.pop('_attachments_data', None)
            if attachments is None:
                # Fallback: doc was constructed outside _base_loader.
                issue = client.issue(issue_key, fields="attachment")
                attachments = issue.get('fields', {}).get('attachment', [])
            for attachment in attachments:
                # get extension
                ext = f".{attachment['filename'].split('.')[-1].lower()}"
                if ext in self._skipped_attachment_extensions:
                    # Track skipped attachment due to extension filter
                    self._track_skipped_attachment(attachment['filename'], reason="filtered")
                    continue

                attachment_id = f"attach_{attachment['id']}"
                base_document.metadata.setdefault(IndexerKeywords.DEPENDENT_DOCS.value, []).append(attachment_id)
                attachment_content = self._get_attachment_bytes(attachment['id'], attachment['filename'])
                if attachment_content is None:
                    self._track_skipped_attachment(attachment['filename'], reason="error")
                    continue

                yield Document(page_content='',
                               metadata={
                                       IndexerKeywords.CONTENT_IN_BYTES.value: attachment_content,
                                       IndexerKeywords.CONTENT_FILE_NAME.value: attachment['filename'],
                                       'id': attachment_id,
                                       'issue_key': issue_key,
                                       'source': f"{self._site_url()}/browse/{issue_key}",
                                       'filename': attachment['filename'],
                                       'created': attachment.get('created'),
                                       'mimeType': attachment.get('mimeType'),
                                       'author': (attachment.get('author') or {}).get('name'),
                                       IndexerKeywords.PARENT.value: base_document.metadata.get('id', None),
                                       'type': 'attachment',
                                   })
        if self._include_comments:
            # Skip vision-LLM image description in comments unless explicitly enabled and an LLM is configured.
            comments_process_images = bool(getattr(self, '_process_images', False)) and self.llm is not None
            comments = self.get_processed_comments_list_with_image_description(
                client, issue_key, process_images=comments_process_images
            )
            if comments:
                for comment in comments:
                    yield Document(page_content='',
                                   metadata={
                                       IndexerKeywords.CONTENT_IN_BYTES.value: comment.get('processed_content').encode('utf-8'),
                                       IndexerKeywords.CONTENT_FILE_NAME.value: "comment.md",
                                       # Stored rows share one id space, and Jira can give a comment
                                       # the same number as an issue.
                                       'id': f"comment_{comment.get('id')}",
                                       'issue_key': issue_key,
                                       'source': f"{self._site_url()}/browse/{issue_key}",
                                       'created': comment.get('created'),
                                       'author': comment.get('author'),
                                       IndexerKeywords.PARENT.value: base_document.metadata.get('id', None),
                                       'type': 'comment',
                                   })

    def _jql_get_tickets(self, client: Jira, jql, fields="*all", start=0, limit=None, expand=None, validate_query=None,
                         on_listing_gap: Optional[Callable[[str], None]] = None):
        """
        Generator that yields batches of Jira issues based on JQL query.

        Jira caps `maxResults` per request (typically 100), so this method paginates
        until either `limit` issues have been yielded or no more issues are available.
        Uses `nextPageToken` pagination for the v3 `search/jql` endpoint and `startAt`
        pagination for the legacy v2 `search` endpoint.

        `on_listing_gap` is called once, after the last batch, with the reason when the pages
        do not prove that they hold every issue of the query. It is not called when a request
        raises.
        """
        from atlassian.errors import ApiError

        # Per-request page size — Jira's server caps maxResults regardless of what we ask
        # (typically at 100), so requesting the total `limit` yields only one page.
        page_size = 100
        if limit is not None:
            page_size = min(page_size, int(limit))

        params = {"maxResults": page_size}
        if fields is not None:
            if isinstance(fields, (list, tuple, set)):
                fields = ",".join(fields)
            params["fields"] = fields
        if jql is not None:
            params["jql"] = jql
        if expand is not None:
            params["expand"] = expand
        if validate_query is not None:
            params["validateQuery"] = validate_query

        use_token_pagination = self.api_version == '3'
        url = client.resource_url("search/jql" if use_token_pagination else "search")

        fetched = 0
        next_page_token: Optional[str] = None
        current_start = int(start)
        response: Any = None
        issue_ids = set()
        totals = set()
        repeated = False
        cut = False

        while True:
            if use_token_pagination:
                if next_page_token is not None:
                    params["nextPageToken"] = next_page_token
                else:
                    params.pop("nextPageToken", None)
            else:
                params["startAt"] = current_start

            try:
                response = _get_result_page(client, url, params)
                if not response:
                    break
            except ApiError as e:
                error_message = f"Jira API error: {str(e)}"
                raise ValueError(f"Failed to fetch issues from Jira: {error_message}")

            if not isinstance(response, dict):
                raise ValueError("Failed to fetch issues from Jira: the answer is not a JSON object")
            if not use_token_pagination:
                totals.add(response.get("total"))
            issues = response.get("issues") or []
            if not issues:
                break

            # Honor the total `limit` even if Jira returned more on the final page
            if limit is not None and fetched + len(issues) > limit:
                issues = issues[: limit - fetched]
                cut = True

            for issue_id in (issue.get("id") for issue in issues):
                if issue_id is not None:
                    repeated = repeated or issue_id in issue_ids
                    issue_ids.add(issue_id)

            yield issues
            fetched += len(issues)

            if limit is not None and fetched >= limit:
                break

            if use_token_pagination:
                next_page_token = response.get("nextPageToken")
                if response.get("isLast") or not next_page_token:
                    break
            else:
                current_start += len(issues)
                # No more pages: server returned fewer than the page we asked for
                if len(issues) < page_size:
                    break

        if on_listing_gap is None:
            return
        reason = self._listing_gap(response, use_token_pagination, repeated, totals, len(issue_ids))
        # A result that reaches the limit is whole only when the same answer proves the end.
        if limit is not None and fetched >= limit and (cut or reason):
            reason = f"the limit of {limit} issues (max_total_issues) was reached"
        if reason:
            on_listing_gap(reason)

    @staticmethod
    def _listing_gap(last_answer: Any, use_token_pagination: bool, repeated: bool, totals: set,
                     distinct: int) -> Optional[str]:
        """Why the result pages do not prove that they hold every issue, or None when they do."""
        if not last_answer:
            return "Jira gave no answer for a result page"
        if repeated:
            return "Jira returned the same issue on two result pages"
        if use_token_pagination:
            return None if last_answer.get("isLast") is True else "the Jira search stopped without a last-page mark"
        if None in totals:
            return "a Jira answer does not give the total number of issues"
        if len(totals) > 1:
            return "the total number of issues changed while the pages were read"
        total = next(iter(totals))
        # lean: an issue that leaves a read page while another joins a later page keeps the total,
        # so one skipped issue goes unseen; upgrade this end check if that shows in practice.
        return None if distinct == total else f"Jira returned {distinct} of {total} issues"

    def _process_issue_for_indexing(self, issue: dict, fields_to_index=None) -> Document:
        """
        Process a single Jira issue into a Document for indexing.
        Copied and adapted from EliteAJiraLoader logic.
        """
        try:
            # Build content starting with summary
            content = f"# Summary\n{issue['fields']['summary']}\n\n"

            # Add description if present. On Jira Cloud the field is ADF (a JSON dict);
            # convert it to wiki-style markup so `_extend_data`'s `!ref!` regex can find
            # image references. Server/DC returns a string and falls through unchanged.
            description = issue['fields'].get('description', '')
            if description:
                if isinstance(description, (dict, list)):
                    description = self._extract_image_data(description)
                content += f"# Description\n{description}\n\n"
            else:
                # If no description, still create document but with minimal content
                logger.debug(f"Issue {issue.get('key', 'unknown')} has no description")

            # Add additional fields to index
            if fields_to_index:
                for field in fields_to_index:
                    if field in issue['fields'] and issue['fields'][field]:
                        field_value = issue['fields'][field]
                        # Convert complex objects to string representation
                        if isinstance(field_value, dict):
                            field_value = str(field_value)
                        elif isinstance(field_value, list):
                            field_value = ', '.join(str(item) for item in field_value)
                        content += f"# {field}\n{field_value}\n\n"

            # Create metadata
            metadata = {
                "id": issue["id"],
                "issue_key": issue["key"],
                "source": f"{self._site_url()}/browse/{issue['key']}",
                "author": issue["fields"].get("reporter", {}).get("emailAddress") if issue["fields"].get("reporter") else None,
                "status": issue["fields"].get("status", {}).get("name") if issue["fields"].get("status") else None,
                "updated_on": issue["fields"].get("updated"),
                "created_on": issue["fields"].get("created"),
                "project": issue["fields"].get("project", {}).get("key") if issue["fields"].get("project") else None,
                "issuetype": issue["fields"].get("issuetype", {}).get("name") if issue["fields"].get("issuetype") else None,
                "type": "jira_issue",
            }

            # Preserve the attachment list already fetched in the JQL batch so
            # _dependents_diverged and _process_document don't each re-fetch the
            # issue for its attachment field.
            if getattr(self, '_include_attachments', False):
                metadata["_attachments_data"] = issue.get("fields", {}).get("attachment", []) or []

            return Document(page_content=content, metadata=metadata)

        except Exception as e:
            logger.error(f"Error processing issue {issue.get('key', 'unknown')}: {str(e)}")
            return None

    def _index_tool_params(self, **kwargs) -> dict[str, tuple[type, Field]]:
        return {
            'jql': (Optional[str], Field(
                description="JQL query to filter issues. If not provided, all accessible issues will be indexed. Examples: 'project=PROJ', 'parentEpic=EPIC-123', 'status=Open'",
                default=None)),
            'fields_to_extract': (Optional[List[str]],
                                  Field(description="Additional fields to extract from issues", default=None)),
            'fields_to_index': (Optional[List[str]],
                                Field(description="Additional fields to include in indexed content", default=None)),
            'include_attachments': (Optional[bool],
                                    Field(description="Whether to include attachment content in indexing",
                                          default=False)),
            'include_comments': (Optional[bool], Field(
                description="Whether to fetch and index comments for each issue. Default is False to keep large-dataset indexing fast — set to True when comment text needs to be searchable. When False, comment fetching (and any per-comment image work) is skipped entirely.",
                default=False)),
            'process_images': (Optional[bool], Field(
                description="Whether to use a vision LLM to describe images referenced in issue descriptions and comments. Requires an LLM that supports vision. Default is False — image markup stays as-is in indexed text. Enable only when image descriptions are essential and the per-image LLM cost is acceptable.",
                default=False)),
            'max_total_issues': (Optional[int], Field(description="Maximum number of issues to index",
                                                      default=_DEFAULT_MAX_TOTAL_ISSUES)),
            'skip_attachment_extensions': (Optional[List[str]], Field(
                description='List of file extensions to skip when processing attachments: i.e. [".png", ".jpg"]',
                default=[])),
            'chunking_tool': (Literal['markdown', ''], Field(description="Name of chunking tool for base document", default='markdown')),
        }

    # def index_data(self,
    #                jql: Optional[str] = None,
    #                fields_to_extract: Optional[List[str]] = None,
    #                fields_to_index: Optional[List[str]] = None,
    #                include_attachments: Optional[bool] = False,
    #                max_total_issues: Optional[int] = 1000,
    #                skip_attachment_extensions: Optional[List[str]] = None,
    #                collection_suffix: str = "",
    #                progress_step: Optional[int] = None,
    #                clean_index: Optional[bool] = False):
    #     """
    #     Index Jira issues into the vector store.
    #
    #     Args:
    #         jql: JQL query to filter issues. If not provided, all accessible issues will be indexed
    #         fields_to_extract: Additional fields to extract from issues
    #         fields_to_index: Additional fields to include in indexed content
    #         include_attachments: Whether to include attachment content in indexing
    #         max_total_issues: Maximum number of issues to index
    #         skip_attachment_extensions: Comma-separated list of file extensions to skip when processing attachments
    #         collection_suffix: Optional suffix for collection name (max 7 characters)
    #         progress_step: Optional step size for progress reporting during indexing
    #         clean_index: Optional flag to enforce clean existing index before indexing new data
    #
    #     Returns:
    #         Result message from the vector store indexing operation
    #     """
    #     try:
    #         # Validate that at least one filter is provided
    #         if not any([jql]):
    #             raise ToolException("Must provide at least one of: jql to filter issues for indexing")
    #
    #         # set extensions to skip for post-processing
    #         self._skipped_attachment_extensions = skip_attachment_extensions if skip_attachment_extensions else []
    #
    #         # Get embeddings
    #         from ...runtime.langchain.interfaces.llm_processor import get_embeddings
    #         embedding = get_embeddings(self.embedding_model, self.embedding_model_params)
    #
    #         # Initialize vector store
    #         vs = self._init_vector_store(collection_suffix, embeddings=embedding)
    #
    #         # Prepare parameters for the loader
    #         loader_params = {
    #             'jql': jql,
    #             'fields_to_extract': fields_to_extract,
    #             'fields_to_index': fields_to_index,
    #             'include_attachments': include_attachments,
    #             'max_total_issues': max_total_issues,
    #             'skip_attachment_extensions': skip_attachment_extensions,
    #         }
    #
    #         # Load documents using _base_loader
    #         docs = self._base_loader(**loader_params)
    #
    #         if not docs:
    #             return "No Jira issues found matching the specified criteria."
    #
    #         docs = list(docs)  # Convert generator to list for logging and indexing
    #         logger.info(f"Loaded {len(docs)} Jira issues for indexing")
    #
    #         # Index the documents
    #         result = vs.index_documents(docs, progress_step=progress_step, clean_index=clean_index)
    #
    #         return f"Successfully indexed {len(docs)} Jira issues. {result}"
    #
    #     except Exception as e:
    #         logger.error(f"Error indexing Jira issues: {str(e)}")
    #         raise ToolException(f"Error indexing Jira issues: {str(e)}")

    @with_tool_groups
    @extend_with_parent_available_tools
    def get_available_tools(self):
        mode = _jira_deployment_mode(getattr(self, 'cloud', None), getattr(self, 'api_version', '2'))
        create_issue_schema = create_model(
            "JiraCreateIssueModel",
            issue_json=(str, Field(description=_issue_json_field_description(mode, for_update=False))))
        update_issue_schema = create_model(
            "JiraUpdateIssueModel",
            issue_json=(str, Field(description=_issue_json_field_description(mode, for_update=True))))
        return [
            {
                "name": "search_using_jql",
                "description": self.search_using_jql.__doc__,
                "args_schema": JiraSearch,
                "ref": self.search_using_jql,
            },
            {
                "name": "create_issue",
                "description": self.create_issue.__doc__,
                "args_schema": create_issue_schema,
                "ref": self.create_issue,
            },
            {
                "name": "update_issue",
                "description": self.update_issue.__doc__,
                "args_schema": update_issue_schema,
                "ref": self.update_issue,
            },
            {
                "name": "modify_labels",
                "description": self.modify_labels.__doc__,
                "args_schema": ModifyLabels,
                "ref": self.modify_labels,
            },
            {
                "name": "list_comments",
                "description": self.list_comments.__doc__,
                "args_schema": ListCommentsInput,
                "ref": self.list_comments,
            },
            {
                "name": "add_comments",
                "description": self.add_comments.__doc__,
                "args_schema": AddCommentInput,
                "ref": self.add_comments,
            },
            {
                "name": "list_projects",
                "description": self.list_projects.__doc__,
                "args_schema": NoInput,
                "ref": self.list_projects,
            },
            {
                "name": "set_issue_status",
                "description": self.set_issue_status.__doc__,
                "args_schema": SetIssueStatus,
                "ref": self.set_issue_status,
            },
            {
                "name": "get_specific_field_info",
                "description": self.get_specific_field_info.__doc__,
                "args_schema": GetSpecificFieldInfo,
                "ref": self.get_specific_field_info,
            },
            {
                "name": "get_field_with_image_descriptions",
                "description": self.get_field_with_image_descriptions.__doc__,
                "args_schema": GetFieldWithImageDescriptions,
                "ref": self.get_field_with_image_descriptions,
            },
            {
                "name": "get_comments_with_image_descriptions",
                "description": self.get_comments_with_image_descriptions.__doc__,
                "args_schema": GetCommentsWithImageDescriptions,
                "ref": self.get_comments_with_image_descriptions,
            },
            {
                "name": "get_remote_links",
                "description": self.get_remote_links.__doc__,
                "args_schema": GetRemoteLinks,
                "ref": self.get_remote_links,
            },
            {
                "name": "link_issues",
                "description": self.link_issues.__doc__,
                "args_schema": LinkIssues,
                "ref": self.link_issues,
            },
            {
                "name": "get_attachments_content",
                "description": self.get_attachments_content.__doc__,
                "args_schema": GetIssueAttachments,
                "ref": self.get_attachments_content,
            },
            {
                "name": "add_file_to_issue_description",
                "description": self.add_file_to_issue_description.__doc__,
                "args_schema": AddFileToIssueDescription,
                "ref": self.add_file_to_issue_description,
            },
            {
                "name": "update_comment_with_file",
                "description": self.update_comment_with_file.__doc__,
                "args_schema": UpdateCommentWithFile,
                "ref": self.update_comment_with_file,
            },
            {
                "name": "execute_generic_rq",
                "ref": self.execute_generic_rq,
                "description": f"{self.execute_generic_rq.__doc__}\nAPI version: {self.api_version}",
                "args_schema": JiraInput,
            }
        ]