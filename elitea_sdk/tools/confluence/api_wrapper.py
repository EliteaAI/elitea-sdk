import base64
import hashlib
import json
import logging
import re
import subprocess
import tempfile
import time
import traceback
import unicodedata
from contextvars import ContextVar
from datetime import datetime, timezone
from io import BytesIO
from json import JSONDecodeError
from pathlib import Path
from traceback import format_exc
from typing import Optional, List, Any, Dict, Callable, Generator, Iterable, Iterator, Literal, NamedTuple

import requests
from atlassian.errors import ApiError
from langchain_community.document_loaders.confluence import ContentFormat
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.runnables.config import ContextThreadPoolExecutor
from langchain_core.tools import ToolException
from markdownify import markdownify
from pydantic import Field, PrivateAttr, model_validator, create_model, SecretStr
from requests import HTTPError
from tenacity import retry, stop_after_attempt, wait_exponential, before_sleep_log

from elitea_sdk.tools.non_code_indexer_toolkit import NonCodeIndexerToolkit
from elitea_sdk.tools.utils.available_tools_decorator import extend_with_parent_available_tools
from .. import index_change_check
from ..llm.img_utils import ImageDescriptionCache
from ..utils import is_cookie_token, parse_cookie_string
from ...runtime.utils.auth_refresh import install_session_refresh, platform_token_fetcher
from ...runtime.langchain.document_loaders.utils import perform_llm_prediction_for_image_bytes
from ...runtime.langchain.utils import extract_text_from_completion
from ...configurations.utils import _resolve_confluence_api_version
from ...runtime.utils.utils import IndexerKeywords
from ..utils.tool_groups import tool_group, with_tool_groups
from ..utils.source_info import reuse_url, web_base, web_host

logger = logging.getLogger(__name__)

# Macros that render attachments wholesale, without naming files in their
# parameters — the body then carries nothing to match against, so visibility
# filtering must stand down for the whole page.
ATTACHMENT_LISTING_MACROS = frozenset({'attachments', 'gallery', 'space-attachments', 'recently-updated'})

# Macro parameters that name an attached file (viewpdf/multimedia/view-file use
# 'name'). Restricting the harvest to these keeps an unrelated string parameter
# (a jira jqlQuery, a toc title) from accidentally matching an attachment title.
FILENAME_MACRO_PARAMS = frozenset({'name', 'filename', 'file'})

PAGE_SOURCE_KEY = '_page_source'

BLANK_PAGE_KEY = '_blank_page'

# The change check reads this many pages in one listing call
LISTING_PAGE_SIZE = 100
# Page calls that run at the same time: attachments and restrictions in the change check, and the
# reads of unlisted pages in an index run and in the change check
LISTING_WORKERS = 4
# The loader, the listed page ids, the listing gaps and the verdicts of the running change check. The
# verdicts (page id to `_page_has_left` answer) stay None until the stored rows are read. A ContextVar,
# so that checks that run in parallel on one toolkit do not read each other's listing.
_CHECK_LISTING: ContextVar = ContextVar('confluence_check_listing', default=None)

ATTACHMENT_DOWNLOAD_ATTEMPTS = 3
ATTACHMENT_DOWNLOAD_INITIAL_BACKOFF = 0.5
TRANSIENT_DOWNLOAD_STATUSES = frozenset({408, 429, 502, 503, 504})
TRANSIENT_DOWNLOAD_EXCEPTIONS = (requests.ConnectionError, requests.Timeout, ConnectionError, TimeoutError)


def _has_visible_text(text: str) -> bool:
    return any(not character.isspace() and unicodedata.category(character) != 'Cf' for character in text)


def _page_marker(when: Any, attachment_ids: Iterable = ()) -> str:
    """The change marker of a page: the time of its version, plus a digest of its attachment ids.

    Confluence Server and Cloud write one instant with different time zones, so a time with a zone is
    compared in UTC. A value without a zone, or one that is no time, is compared as written.
    """
    marker = str(when or '')
    try:
        zoned = marker[:-1] + '+00:00' if marker.endswith('Z') else marker
        instant = datetime.fromisoformat(zoned)
        if instant.tzinfo:
            marker = instant.astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError):
        pass  # no time, or a time that has no UTC date: the value is compared as written
    ids = sorted(str(attachment_id) for attachment_id in attachment_ids)
    if not ids:
        return marker
    digest = hashlib.sha256(json.dumps(ids, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    return f"{marker}|{digest}"


def _dependent_ids(value: Any) -> set:
    """The ids of `dependent_docs`: a ';' joined string on a document and in stored metadata."""
    if isinstance(value, str):
        value = value.split(';')
    return {str(item).strip() for item in value or [] if str(item).strip()}


def _extract_legacy_doc(file_content: bytes) -> str:
    """Extract legacy Word content with the same antiword backend used by textract.

    Calling the executable directly preserves .doc support without installing
    textract-py3, whose unused xlrd<2 dependency conflicts with Unstructured's
    required xlrd>=2 dependency.
    """
    with tempfile.TemporaryDirectory() as directory:
        file_path = Path(directory) / 'attachment.doc'
        file_path.write_bytes(file_content)
        result = subprocess.run(
            ['antiword', str(file_path)],
            check=True,
            capture_output=True,
        )
    return result.stdout.decode('utf-8')


class _AttachmentSelection(NamedTuple):
    selected: list
    total: int
    visible: int
    has_more: bool
    truncated: bool


_EMPTY_SPACE_PLACEHOLDERS = frozenset({"null", "none", "nil", "undefined", "n/a"})

createPage = create_model(
    "createPage",
    space=(Optional[str], Field(
        description="Key of the Confluence space to create the page in. Leave empty to use the toolkit's space; "
                    "required only when the toolkit has no space configured.",
        default=None)),
    title=(str, Field(description="Title of the page")),
    body=(str, Field(description="Body of the page")),
    status=(Optional[Literal["current", "draft"]],
            Field(description="Page publishing option: 'current' for publish page, 'draft' to create draft.",
                  default='current')),
    parent_id=(Optional[str], Field(description="Page parent id (optional)", default=None)),
    representation=(Optional[str],
                    Field(description="Content representation format: storage for html, wiki for markdown",
                          default='storage')),
    label=(Optional[str], Field(description="Page label (optional)", default=None)),
)

createPages = create_model(
    "createPages",
    space=(Optional[str], Field(
        description="Key of the Confluence space to create the pages in. Leave empty to use the toolkit's space; "
                    "required only when the toolkit has no space configured.",
        default=None)),
    pages_info=(str, Field(
        description="""JSON string containing information about page name and its content per syntax: [{"page1_name": "page1_content"}, {"page2_name": "page2_content"}]""")),
    parent_id=(Optional[str], Field(description="Page parent id (optional)", default=None)),
    status=(Optional[Literal["current", "draft"]],
            Field(description="Page publishing option: 'current' for publish page, 'draft' to create draft.",
                  default='current')),
)

deletePage = create_model(
    "deletePage",
    page_id=(Optional[str], Field(description="Page id", default=None)),
    page_title=(Optional[str], Field(description="Page title", default=None)),
    space=(Optional[str], Field(
        description="Key of the Confluence space to look the page title up in. Leave empty to use the toolkit's "
                    "space; required for title-based deletion only when the toolkit has no space configured.",
        default=None)),
)

updatePageById = create_model(
    "updatePageById",
    page_id=(str, Field(description="Page id")),
    representation=(Optional[str],
                    Field(description="Content representation format: storage for html, wiki for markdown",
                          default='storage')),
    new_title=(Optional[str], Field(description="New page title", default=None)),
    new_body=(Optional[str], Field(description="New page content", default=None)),
    new_labels=(Optional[list], Field(description="Page labels", default=None)),
)

updatePageByTitle = create_model(
    "updatePageByTitle",
    page_title=(str, Field(description="Page title")),
    representation=(Optional[str],
                    Field(description="Content representation format: storage for html, wiki for markdown",
                          default='storage')),
    new_title=(Optional[str], Field(description="New page title", default=None)),
    new_body=(Optional[str], Field(description="New page content", default=None)),
    new_labels=(Optional[list], Field(description="Page labels", default=None)),
    space=(Optional[str], Field(
        description="Key of the Confluence space to look the page title up in. Leave empty to use the toolkit's "
                    "space; required only when the toolkit has no space configured.",
        default=None)),
)

updatePages = create_model(
    "updatePages",
    page_ids=(Optional[list], Field(description="List of ids of pages to be updated", default=None)),
    new_contents=(Optional[list], Field(
        description="List of new contents for each page. If content the same for all the pages then it should be a list with a single entry",
        default=None)),
    new_labels=(Optional[list], Field(description="Page labels", default=None)),
)

updateLabels = create_model(
    "updateLabels",
    page_ids=(Optional[list], Field(description="List of ids of pages to be updated", default=None)),
    new_labels=(Optional[list], Field(description="Page labels", default=None)),
)

getPageTree = create_model(
    "getPageTree",
    page_id=(str, Field(description="Page id")),
)

getPageIdByTitleInput = create_model(
    "getPageIdByTitleInput",
    title=(str, Field(description="Page title")),
    type=(Optional[Literal["page", "blogpost"]], Field(description="Confluence content type: page or blogpost. Defaults to page", default="page")),
    space=(Optional[str], Field(
        description="Optional Confluence space key to narrow this operation. Leave empty to use the toolkit's space, or all accessible spaces when the toolkit has none.",
        default=None)),

)

pageExists = create_model(
    "pageExists",
    title=(str, Field(description="Title of the page")),
    space=(Optional[str], Field(
        description="Optional Confluence space key to narrow this operation. Leave empty to use the toolkit's space, or all accessible spaces when the toolkit has none.",
        default=None)),
)

getPagesWithLabel = create_model(
    "getPagesWithLabel",
    label=(str, Field(description="Label of the pages")),
    space=(Optional[str], Field(
        description="Optional Confluence space key to narrow this operation. Leave empty to use the toolkit's space, or all accessible spaces when the toolkit has none.",
        default=None)),
)

searchPages = create_model(
    "searchPages",
    query=(str, Field(description="Query text to search pages", min_length=1)),
    skip_images=(Optional[bool], Field(description="Whether we need to skip existing images or not", default=False)),
    space=(Optional[str], Field(
        description="Optional Confluence space key to narrow this operation. Leave empty to use the toolkit's space, or all accessible spaces when the toolkit has none.",
        default=None)),
)

siteSearch = create_model(
    "siteSearch",
    query=(str, Field(description="Query text to execute site search in Confluence")),
    space=(Optional[str], Field(
        description="Optional Confluence space key to narrow this operation. Leave empty to use the toolkit's space, or all accessible spaces when the toolkit has none.",
        default=None)),
)

pageId = create_model(
    "pageId",
    page_id=(str, Field(description="Id of page to be read")),
    skip_images=(Optional[bool], Field(description="Whether we need to skip existing images or not", default=False)),
    content_format=(Optional[Literal['view', 'storage', 'export_view', 'editor', 'anonymous', 'styled_view', 'atlas_doc_format']], Field(
        description=(
            "Override the toolkit-level content_format for this call. Controls the Confluence `expand` "
            "body format used to fetch and render the page. "
            "Use 'storage' for pages relying on structured macros that render empty in 'view'. "
            "'styled_view' returns export-styled HTML. "
            "'atlas_doc_format' (Cloud-only) returns the page as ADF JSON — useful for downstream "
            "structured processing; not suitable for Server/Data Center. "
            "Defaults to the toolkit setting."
        ),
        default=None)),
)

сonfluenceInput = create_model(
    "сonfluenceInput",
    method=(str, Field(
        description="The HTTP method to use for the request (GET, POST, PUT, DELETE, etc.). Required parameter.")),
    relative_url=(str, Field(
        description="Required parameter: The relative URI for Confluence API. URI must start with a forward slash and '/rest/...'. Do not include query parameters in the URL, they must be provided separately in 'params'.")),
    params=(Optional[str], Field(default="",
                                 description="Optional JSON of parameters to be sent in request body or query params. MUST be string with valid JSON. For search/read operations, you MUST always get minimum fields and set max results, until users ask explicitly for more fields. For search/read operations you must generate CQL query string and pass it as params."))
)

GetPageWithImageDescriptions = create_model(
    "GetPageWithImageDescriptionsModel",
    page_id=(str, Field(description="Confluence page ID from which content with images will be extracted")),
    prompt=(Optional[str], Field(
        description="Custom prompt to use for image description generation. If not provided, a default prompt will be used",
        default=None)),
    context_radius=(Optional[int], Field(
        description="Number of characters to include before and after each image for context. Default is 500",
        default=500))
)

GetPageAttachmentsInput = create_model(
    "GetPageAttachmentsInput",
    page_id=(str, Field(description="Confluence page ID from which attachments will be retrieved")),
    max_content_length=(int, Field(default=10000, description="Maximum number of characters to return for attachment content. Content will be truncated if longer. Default is 10000.")),
    custom_prompt=(Optional[str], Field(default=None, description="Custom prompt to use for LLM-based analysis of attachments (images, pdfs, etc). If not provided, a default prompt will be used.")),
    allowed_extensions=(Optional[List[str]], Field(default=None, description="List of file extensions to include (e.g. `['pdf', 'docx']`). If None, all extensions are included.", examples=[["pdf", "docx"]])),
    name_pattern=(Optional[str], Field(default=None, description="Regex pattern to filter attachment names (e.g. `'^report_.*\\.pdf$'`). If None, all names are included.", examples=["^report_.*\\.pdf$"])),
    max_attachments=(int, Field(default=50, description="Maximum number of visible attachments to process and return. A notice entry is appended when more exist. Default is 50.")),
)

AddFileToPage = create_model(
    "AddFileToPage",
    page_id=(str, Field(description="Confluence page ID to add file to")),
    filepath=(str, Field(description="File path in format /{bucket}/{filename} from artifact storage")),
    filename=(Optional[str], Field(description="Filename to use for the upload. If not provided, uses the original filename from artifact.", default=None)),
    caption=(Optional[str], Field(description="Visible caption displayed below image attachments. Not applicable for other file types.", default=None)),
    position=(Optional[Literal["append", "prepend"]], Field(description="Position to add file reference: 'append' or 'prepend'", default="append")),
)


def parse_payload_params(params: Optional[str]) -> Dict[str, Any]:
    if params:
        try:
            return json.loads(params)
        except JSONDecodeError:
            stacktrace = traceback.format_exc()
            raise ToolException(f"Confluence tool exception. Passed params are not valid JSON. {stacktrace}")
    return {}


class _AtlasDocFormat:
    """Shim that duck-types langchain ContentFormat for Confluence ADF.

    Confluence Cloud returns Atlas Document Format as a JSON string under
    body.atlas_doc_format.value. langchain's ContentFormat enum doesn't include
    it, so we expose the same `value` / `name` / `get_content` surface here.
    """
    value = "body.atlas_doc_format"
    name = "ATLAS_DOC_FORMAT"

    @staticmethod
    def get_content(page: dict) -> str:
        return page["body"]["atlas_doc_format"]["value"]


class _StyledView:
    """Shim that duck-types langchain ContentFormat for Confluence styled_view (HTML with inline CSS)."""
    value = "body.styled_view"
    name = "STYLED_VIEW"

    @staticmethod
    def get_content(page: dict) -> str:
        return page["body"]["styled_view"]["value"]


REMOVED_ENDPOINT = ("Atlassian removed this Confluence REST API v1 endpoint from this site (HTTP 410). "
                    "The credential and its permissions are not the reason.")


def _explain_removed_endpoints(client, api_version: str) -> None:
    """Say what a 410 of a Cloud site means and what the user can do. The error type and its response stay the same."""
    raise_for_status = client.raise_for_status
    advice = ("This action of the toolkit does not support API v2 yet." if api_version == '2' else
              "In the toolkit settings, set API Version to Auto or 2: pages are then created through v2. "
              "The other actions of the toolkit do not support v2 yet.")

    def explain(response):
        if response.status_code == 410 and '/rest/api/' in (response.url or ''):
            raise HTTPError(f"{REMOVED_ENDPOINT} {advice}", response=response)
        return raise_for_status(response)

    client.raise_for_status = explain


class ConfluenceAPIWrapper(NonCodeIndexerToolkit):
    index_source_type = "confluence"
    index_item_labels = ('page', 'pages')
    # Changed from PrivateAttr to Optional field with exclude=True
    client: Optional[Any] = Field(default=None, exclude=True)
    base_url: str
    api_key: Optional[SecretStr] = None,
    username: Optional[str] = None
    token: Optional[SecretStr] = None
    cloud: Optional[bool] = True
    api_version: Optional[str] = "auto"
    limit: Optional[int] = 5
    labels: Optional[List[str]] = []
    space: Optional[str] = None
    max_pages: Optional[int] = 10
    content_format: Optional[ContentFormat] = ContentFormat.VIEW
    include_attachments: Optional[bool] = False
    include_comments: Optional[bool] = False
    include_restricted_content: Optional[bool] = False
    number_of_retries: Optional[int] = 3
    min_retry_seconds: Optional[int] = 2
    max_retry_seconds: Optional[int] = 10
    keep_markdown_format: Optional[bool] = True
    ocr_languages: Optional[str] = None
    keep_newlines: Optional[bool] = True
    # Sign in with Atlassian (#7921): where the API lives (Cloud: api.atlassian.com) and the login to renew
    oauth_api_base: Optional[str] = None
    configuration_uuid: Optional[str] = None
    _errors: Optional[list[str]] = None
    _image_cache: ImageDescriptionCache = PrivateAttr(default_factory=ImageDescriptionCache)
    # The index run and its loader, for the steps that follow the load
    _run_loader: Optional[tuple] = PrivateAttr(default=None)

    # An index run that reads its whole listing may remove the rows of pages that are gone
    loader_attests_completion = True

    @model_validator(mode='before')
    @classmethod
    def validate_toolkit(cls, values):
        try:
            from atlassian import Confluence  # noqa: F401
        except ImportError:
            raise ImportError(
                "`atlassian` package not found, please run "
                "`pip install atlassian-python-api`"
            )
        if not values.get('base_url'):
            raise ValueError("Base URL is required for Confluence API Wrapper.")
        url = values['base_url']
        if not (values.get('token') or (values.get('api_key') and values.get('username'))):
            raise ValueError("Either 'token' or both 'api_key' and 'username' must be provided for authentication.")

        # Resolve cloud from 'hosting' field when toolkit-level cloud is not explicitly set
        # (the 'hosting' field comes from the credential configuration, merged into the payload)
        if values.get('cloud') is None and 'hosting' in values:
            from ...configurations.utils import _hosting_to_cloud
            values['cloud'] = _hosting_to_cloud(values.get('hosting'), values.get('base_url') or url)

        # Normalize base_url: For Atlassian Cloud, strip /wiki suffix to prevent duplication
        # The _build_page_url method will add /wiki as needed
        cloud = values.get('cloud', True)
        if cloud and url.rstrip('/').endswith('/wiki'):
            # Remove /wiki suffix for Atlassian Cloud instances
            # This prevents URL duplication like /wiki/wiki/spaces/...
            url = url.rstrip('/')[:-5]  # Remove '/wiki'
            values['base_url'] = url
            logger.info(f"Normalized Confluence base_url by removing /wiki suffix: {url}")

        # Resolve 'auto' api_version to concrete '1' or '2'
        # (Confluence offers REST API v1 and v2; there is no public v3)
        values['api_version'] = _resolve_confluence_api_version(
            values.get('api_version', 'auto'),
            cloud,
            url,
        )

        api_key = values.get('api_key')
        username = values.get('username')
        token = values.get('token')
        oauth_api = values.get('oauth_api_base')
        if token and oauth_api:
            session = requests.Session()
            session.headers['Authorization'] = f'Bearer {token}'
            install_session_refresh(session, oauth_api,
                                    platform_token_fetcher(values.get('elitea'), values.get('configuration_uuid')))
            client_instance = Confluence(url=oauth_api, session=session, cloud=cloud)
        elif token and is_cookie_token(token):
            session = requests.Session()
            session.cookies.update(parse_cookie_string(token))
            client_instance = Confluence(url=url, session=session, cloud=cloud)
        elif token:
            client_instance = Confluence(url=url, token=token, cloud=cloud)
        else:
            client_instance = Confluence(url=url, username=username, password=api_key, cloud=cloud)

        custom_headers = values.get('custom_headers') or {}
        logger.info(f"Confluence tool: custom headers length: {len(custom_headers)}")
        for header, value in custom_headers.items():
            client_instance._update_header(header, value)

        _explain_removed_endpoints(client_instance, values['api_version'])
        values['client'] = client_instance
        values['space'] = cls._normalize_space(values.get('space'))
        return super().validate_toolkit(values)

    @staticmethod
    def _normalize_space(space: Optional[str]) -> Optional[str]:
        """Treat None, empty, whitespace-only and placeholder space keys alike as "no space" and strip wrapping quotes."""
        if space is None:
            return None
        space = str(space).strip()
        if len(space) >= 2 and space[0] == space[-1] and space[0] in "'`\"":
            space = space[1:-1].strip()
        # LLM-filled arguments often spell "no value" as a string
        if space.casefold() in _EMPTY_SPACE_PLACEHOLDERS:
            return None
        return space or None

    @staticmethod
    def _same_space(first: Optional[str], second: Optional[str]) -> bool:
        return bool(first) and bool(second) and first.casefold() == second.casefold()

    def _resolve_space(self, space: Optional[str] = None, required: bool = False) -> Optional[str]:
        """Return the space an operation is scoped to.

        A toolkit-level space always wins; a runtime space may only repeat it. Without a toolkit space
        the runtime space is used as-is, and None means "all spaces the credentials can access".
        """
        requested = self._normalize_space(space)
        if self.space:
            if requested and not self._same_space(requested, self.space):
                raise ToolException(
                    f"This toolkit is restricted to Confluence space '{self.space}'; "
                    f"space '{requested}' is outside its scope."
                )
            return self.space
        if required and not requested:
            raise ToolException(
                "A Confluence space key is required for this operation because the toolkit has no space "
                "configured. Provide the 'space' parameter."
            )
        return requested

    def _space_scope_error(self, page_id: str, page_space: Optional[str]) -> ToolException:
        found = f"space '{page_space}'" if page_space else "an unknown space"
        return ToolException(
            f"Page '{page_id}' belongs to {found}, but this toolkit is restricted to "
            f"Confluence space '{self.space}'."
        )

    def _check_page_space(self, page_id: str, page: Optional[dict]) -> None:
        """Reject a fetched page (expanded with 'space') that lies outside the toolkit space."""
        if not self.space:
            return
        page_space = ((page or {}).get('space') or {}).get('key')
        if not self._same_space(page_space, self.space):
            raise self._space_scope_error(page_id, page_space)

    def _assert_page_in_space(self, page_id: str) -> None:
        """Page-id based tools must not reach pages outside the toolkit space."""
        if not self.space or not page_id:
            return
        self._check_page_space(page_id, self.client.get_page_by_id(page_id, expand='space'))

    def _space_cql(self, space: Optional[str]) -> str:
        """CQL type/space clause for search tools."""
        if not space:
            return 'type=page'
        return f'type=page and space="{self._escape_cql_query(space)}"'

    @tool_group('write')
    def create_page(self, title: str, body: str, status: str = 'current', space: str = None, parent_id: str = None,
                    representation: str = 'storage', label: str = None):
        """ Creates a page in the Confluence space. Represents content in html (storage) or wiki (wiki) formats
            Page could be either published status='current' or make a draft with status='draft'
        """
        # normal user flow: put pages in the Space Home, not in the root of the Space
        user_space = self._resolve_space(space, required=True)
        space_v2 = self._find_space_v2(user_space) if self._uses_v2() else None
        if self._title_is_taken(user_space, title, space_v2):
            return f"Page with title {title} already exists, please use other title."

        logger.info(f"Page will be created within the space {user_space}")

        # Handle parent_id properly - only fetch homepage if parent_id is not provided
        if parent_id:
            parent_id_filled = parent_id
        else:
            parent_id_filled = self._space_homepage_id(user_space, space_v2)

        # The upstream atlassian-python-api Confluence.create_page is still v1-only
        # (POST /rest/api/content/), so dispatch to our v2 helper when api_version=='2'.
        if self._uses_v2():
            created_page = self._create_page_v2(
                space=user_space, title=title, body=body, status=status,
                parent_id=parent_id_filled, representation=representation, space_id=space_v2.get('id'),
            )
        else:
            created_page = self.client.create_page(
                space=user_space, title=title, body=body, status=status,
                parent_id=parent_id_filled, representation=representation,
            )

        webui_path = created_page['_links']['edit'] if status == 'draft' else created_page['_links']['webui']
        page_details = {
            'title': created_page['title'],
            'id': created_page['id'],
            'space key': created_page['space']['key'],
            'author': created_page['version']['by']['displayName'],
            'link': self._build_page_url(webui_path)
        }

        logger.info(f"Page created: {page_details['link']}")

        if label:
            self.client.set_page_label(page_id=created_page['id'], label=label)
            logger.info(f"Label '{label}' added to the page '{title}'.")
            page_details['label'] = label

        self._add_default_labels(page_id=created_page['id'])

        parent_display = f"parent page '{parent_id_filled}'" if parent_id_filled else "space root level"
        return {
            'message': f"The page '{title}' was created under {parent_display}: '{page_details['link']}'.",
            'page': page_details,
        }

    @tool_group('write')
    def create_pages(self, pages_info: str, status: str = 'current', space: str = None, parent_id: str = None):
        """ Creates a batch of pages in the Confluence space."""
        created_pages = []
        user_space = self._resolve_space(space, required=True)
        logger.info(f"Pages will be created within the space {user_space}")

        # duplicate action to avoid extra api calls in downstream function
        # Handle parent_id properly - only fetch homepage if parent_id is not provided
        if parent_id:
            parent_id_filled = parent_id
        else:
            parent_id_filled = self._space_homepage_id(
                user_space, self._find_space_v2(user_space) if self._uses_v2() else None)
        for page_item in json.loads(pages_info):
            for title, body in page_item.items():
                created_page = self.create_page(title=title, body=body, status=status, parent_id=parent_id_filled,
                                                space=user_space)
                created_pages.append(created_page)
        return created_pages

    def _create_page_v2(self, space: str, title: str, body: str, parent_id: Optional[str],
                        representation: str, status: str, space_id: Optional[str] = None) -> dict:
        """Create a page via Confluence Cloud REST API v2 (POST /api/v2/pages).

        v2 differs from v1 in several ways:
        - Endpoint: ``/api/v2/pages`` (not ``/rest/api/content``)
        - Requires numeric ``spaceId`` (not space key)
        - Body uses ``{"representation": ..., "value": ...}`` directly
        - Allowed body representations: ``storage``, ``atlas_doc_format``, ``wiki``
        - Response schema is flatter and lacks ``space.key``/``_links.webui``;
          we adapt it to match v1's shape so downstream callers keep working.
        """
        space_id = space_id or self._resolve_space_id_v2(space)
        if not space_id:
            raise ToolException(
                f"Could not resolve spaceId for space key '{space}' via v2 API. "
                "Confirm the space exists and the credentials have access."
            )

        v2_representation = self._normalize_v2_representation(representation)
        payload = {
            "spaceId": str(space_id),
            "status": status,
            "title": title,
            "body": {
                "representation": v2_representation,
                "value": body,
            },
        }
        if parent_id:
            payload["parentId"] = str(parent_id)

        response = self.client.post("api/v2/pages", data=payload)
        return self._adapt_v2_page_response(response, space_key=space, representation=v2_representation)

    def _uses_v2(self) -> bool:
        return str(getattr(self, 'api_version', '1') or '1') == '2'

    def _title_is_taken(self, space: str, title: str, space_v2: Optional[dict]) -> bool:
        if space_v2 is None:
            return self.client.get_page_by_title(space=space, title=title) is not None
        if not space_v2.get('id'):
            return False   # an unknown space: _create_page_v2 reports it
        found = self.client.get('api/v2/pages', params={
            'space-id': space_v2['id'], 'title': title, 'status': 'current', 'limit': 1})
        return bool((found or {}).get('results'))

    def _space_homepage_id(self, space: str, space_v2: Optional[dict]) -> Optional[str]:
        """The page new pages go under by default, or None: then they are created at the space root."""
        try:
            homepage_id = (space_v2.get('homepageId') if space_v2 is not None
                           else self.client.get_space(space).get('homepage', {}).get('id'))
        except Exception as e:
            logger.warning(f"Could not retrieve space homepage: {e}. Creating at space root level")
            return None
        if not homepage_id:
            logger.info(f"Space {space} has no homepage, creating at space root level")
        return homepage_id

    def _find_space_v2(self, space_key: str) -> dict:
        """``id`` and ``homepageId`` of a space by its key (v2, with v1 fallback); empty when it is not found."""
        try:
            result = self.client.get("api/v2/spaces", params={"keys": space_key, "limit": 1})
            results = (result or {}).get("results") or []
            if results:
                return {'id': results[0].get('id'), 'homepageId': results[0].get('homepageId')}
        except Exception as e:
            logger.warning("v2 space lookup failed for key '%s': %s; falling back to v1", space_key, e)
        try:
            v1_space = self.client.get_space(space_key) or {}
            return {'id': v1_space.get('id'), 'homepageId': (v1_space.get('homepage') or {}).get('id')}
        except Exception as e:
            logger.error("v1 space lookup also failed for key '%s': %s", space_key, e)
            return {}

    def _resolve_space_id_v2(self, space_key: str) -> Optional[str]:
        return self._find_space_v2(space_key).get('id')

    @staticmethod
    def _normalize_v2_representation(representation: Optional[str]) -> str:
        """Map legacy/aliased representations to v2-accepted values."""
        if not representation:
            return "storage"
        normalized = representation.strip().lower()
        # 'view' / 'export_view' / 'editor' are read-only formats — fall back to storage on write.
        if normalized in ("storage", "atlas_doc_format", "wiki"):
            return normalized
        if normalized == "adf":
            return "atlas_doc_format"
        return "storage"

    def _adapt_v2_page_response(self, response: dict, space_key: str, representation: str) -> dict:
        """Reshape a v2 page-create response so it looks like a v1 response.

        Downstream code in ``create_page`` expects keys such as
        ``_links.webui``, ``_links.edit``, ``space.key`` and
        ``version.by.displayName``. The v2 response uses different keys.
        """
        if not isinstance(response, dict):
            return response

        page_id = response.get("id")
        webui = (response.get("_links") or {}).get("webui") or (
            f"/spaces/{space_key}/pages/{page_id}" if page_id else ""
        )
        edit = (response.get("_links") or {}).get("editui") or (
            f"/pages/edit-v2.action?pageId={page_id}" if page_id else webui
        )
        author_name = (
            (response.get("version") or {}).get("authorId")
            or response.get("authorId")
            or ""
        )
        return {
            "id": page_id,
            "title": response.get("title"),
            "status": response.get("status"),
            "space": {"key": space_key, "id": response.get("spaceId")},
            "version": {
                "number": (response.get("version") or {}).get("number", 1),
                "by": {"displayName": author_name},
            },
            "body": {representation: {"value": (response.get("body") or {}).get(representation, {}).get("value", "")}},
            "_links": {
                "webui": webui,
                "edit": edit,
                "base": (response.get("_links") or {}).get("base", ""),
            },
            "_v2_raw": response,
        }

    @tool_group('delete')
    def delete_page(self, page_id: str = None, page_title: str = None, space: str = None):
        """ Deletes a page by its defined page_id or page_title """
        if not page_id and not page_title:
            raise ValueError("Either page_id or page_title is required to delete the page")
        if page_id:
            self._assert_page_in_space(page_id)
            resolved_page_id = page_id
        else:
            resolved_page_id = (self.client.get_page_by_title(
                space=self._resolve_space(space, required=True), title=page_title) or {}).get('id')
        if resolved_page_id:
            self.client.remove_page(resolved_page_id)
            message = f"Page with ID '{resolved_page_id}' has been successfully deleted."
        else:
            message = f"Page instance could not be resolved with id '{page_id}' and/or title '{page_title}'"
        return message

    @tool_group('write')
    def update_page_by_id(self, page_id: str, representation: str = 'storage', new_title: str = None,
                          new_body: str = None, new_labels: list = None):
        """ Updates an existing Confluence page (using id or title) by replacing its content, title, labels """
        current_page = self.client.get_page_by_id(page_id, expand='version,body.view,space')
        if not current_page:
            return f"Page with ID {page_id} not found."
        self._check_page_space(page_id, current_page)

        page_space = (current_page.get('space') or {}).get('key') or self.space
        if new_title and current_page['title'] != new_title and self.client.get_page_by_title(space=page_space,
                                                                                              title=new_title):
            return f"Page with title {new_title} already exists."

        current_version = current_page['version']['number']
        title_to_use = new_title if new_title else current_page['title']
        body_to_use = new_body if new_body else current_page['body']['view']['value']
        representation_to_use = representation if representation else current_page['body']['view']['representation']

        updated_page = self.client.update_page(page_id=page_id, title=title_to_use, body=body_to_use,
                                               representation=representation_to_use)
        webui_link = self._build_page_url(updated_page['_links']['webui'])
        logger.info(f"Page updated: {webui_link}")

        next_version = updated_page['version']['number']
        diff_link = f"{updated_page['_links']['base']}/pages/diffpagesbyversion.action?pageId={page_id}&selectedPageVersions={current_version}&selectedPageVersions={next_version}"
        logger.info(f"Link to diff: {diff_link}")

        update_details = {
            'title': updated_page['title'],
            'id': updated_page['id'],
            'space key': updated_page['space']['key'],
            'author': updated_page['version']['by']['displayName'],
            'link': webui_link,
            'version': next_version,
            'diff': diff_link
        }

        if new_labels is not None:
            current_labels = self.client.get_page_labels(page_id)
            for label in current_labels['results']:
                self.client.remove_page_label(page_id, label['name'])
            for label in new_labels:
                self.client.set_page_label(page_id, label)
            logger.info(f"Labels updated for the page '{title_to_use}'.")
            update_details['labels'] = new_labels

        self._add_default_labels(page_id=page_id)

        return {
            'message': f"The page '{page_id}' was updated successfully: '{webui_link}'.",
            'page': update_details,
        }

    @tool_group('write')
    def update_page_by_title(self, page_title: str, representation: str = 'storage', new_title: str = None,
                             new_body: str = None, new_labels: list = None, space: str = None):
        """ Updates an existing Confluence page (using id or title) by replacing its content, title, labels """
        current_page = self.client.get_page_by_title(space=self._resolve_space(space, required=True),
                                                     title=page_title)
        if not current_page:
            return f"Page with title {page_title} not found."

        return self.update_page_by_id(page_id=current_page['id'], representation=representation, new_title=new_title,
                                      new_body=new_body, new_labels=new_labels)

    @tool_group('write')
    def update_pages(self, page_ids: list = None, new_contents: list = None, new_labels: list = None):
        """ Update a batch of pages in the Confluence space. """
        statuses = []
        if len(page_ids) != len(new_contents) and len(new_contents) != 1:
            raise ValueError(
                "New content should be provided for all the pages or it should contain only 1 new body for bulk update")
        if page_ids:
            for index, page_id in enumerate(page_ids):
                status = self.update_page_by_id(page_id=page_id,
                                                new_body=new_contents[index if len(new_contents) != 1 else 0],
                                                new_labels=new_labels)
                statuses.append(status)
            return statuses
        else:
            return "Either list of page_ids or parent_id (to update descendants) should be provided."

    def _add_default_labels(self, page_id: str):
        """ Add default labels to the pages that has been created or modified by agent."""

        if self.labels:
            logger.info(f'Add pre-defined labels to the issue: {self.labels}')
            for label in self.labels:
                self.client.set_page_label(page_id, label)

    @tool_group('write')
    def update_labels(self, page_ids: list = None, new_labels: list = None):
        """ Update a batch of pages in the Confluence space. """
        statuses = []
        if page_ids:
            for index, page_id in enumerate(page_ids):
                status = self.update_page_by_id(page_id=page_id, new_labels=new_labels)
                statuses.append(status)
            return statuses
        else:
            return "Either list of page_ids should be provided."

    @tool_group('read')
    def get_page_tree(self, page_id: str) -> List[dict]:
        """ Gets page tree for the Confluence space, each page with id, title and parent_id """
        # descendants always live in the root page's space
        self._assert_page_in_space(page_id)
        return self.get_all_descendants(page_id)

    def get_all_descendants(self, page_id: str):
        """ Recursively gets all descendant pages of a given page. """
        descendants = []
        limit = 100
        start = 0

        while True:
            children = self.client.get_page_child_by_type(page_id, type='page', start=start, limit=limit)
            if not children:
                break
            for child in children:
                child_info = {'id': child['id'], 'title': child['title'], 'parent_id': page_id}
                descendants.append(child_info)
                descendants.extend(self.get_all_descendants(child['id']))
            start += limit

        return descendants

    def page_exists(self, title: str, space: str = None):
        """ Checks if a page exists in the Confluence space."""
        status = self.client.page_exists(space=self._resolve_space(space), title=title)
        return status

    @tool_group('read')
    def get_pages_with_label(self, label: str, space: str = None):
        """ Gets pages with specific label in the Confluence space (or in all accessible spaces when none is set)."""
        return self._get_labeled_page(label, self._resolve_space(space))

    @tool_group('read')
    def list_pages_with_label(self, label: str, space: str = None):
        """ Lists the pages with specific label in the Confluence space (or in all accessible spaces when none is set)."""
        return [{'id': page['page_id'], 'title': page['page_title']}
                for page in self._get_labeled_page(label, self._resolve_space(space))]

    def _get_pages_by_label(self, label: str, space: Optional[str], start: int) -> list:
        if not space:
            return self.client.get_all_pages_by_label(label, start=start, limit=self.limit)
        # get_all_pages_by_label cannot filter by space, so query the label within the space directly
        cql = f'type=page AND label="{self._escape_cql_query(label)}" AND space="{self._escape_cql_query(space)}"'
        results = self.client.cql(cql, start=start, limit=self.limit).get("results", [])
        return [result['content'] for result in results if result.get('content')]

    def _get_labeled_page(self, label: str, space: Optional[str] = None):
        """Gets pages with specific label in the Confluence space.

        Uses pagination with deduplication to handle cases where:
        - The API returns exactly 'limit' pages (avoids infinite loop)
        - Duplicate page IDs appear across pagination boundaries
        - The actual page count equals or is less than max_pages
        """

        start = 0
        pages_info: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        # Calculate maximum iterations to prevent infinite loops
        # Add 1 to handle edge cases where division doesn't account for partial pages
        max_iterations = (self.max_pages + self.limit - 1) // self.limit + 1
        iteration = 0

        # Use a while-loop driven by unique pages collected and
        # presence of additional results instead of a fixed number
        # of iterations based purely on max_pages/limit.
        while len(pages_info) < (self.max_pages or 0) and iteration < max_iterations:
            pages = self._get_pages_by_label(label, space, start)
            if not pages:
                break

            # Collect only ids we haven't processed yet to avoid
            # calling get_page_by_id multiple times for the same
            # Confluence page.
            new_ids: List[str] = []
            for p in pages:
                page_id = p["id"] if isinstance(p, dict) else getattr(p, "id", None)
                if page_id is None:
                    continue
                if page_id in seen_ids:
                    continue
                seen_ids.add(page_id)
                new_ids.append(page_id)

            # Break if no new unique pages were found - prevents infinite loop
            # when API returns duplicate pages or all pages have been processed
            if not new_ids:
                break

            if new_ids:
                for page in self.get_pages_by_id(new_ids, skip_out_of_space=True):
                    meta = getattr(page, "metadata", {}) or {}
                    page_id = meta.get("id")
                    page_title = meta.get("title")
                    page_url = meta.get("source")
                    content = getattr(page, "page_content", None)

                    if page_id is None:
                        continue

                    pages_info.append(
                        {
                            "page_id": page_id,
                            "page_title": page_title,
                            "page_url": page_url,
                            "content": content,
                        }
                    )

                    # Respect max_pages on unique pages collected.
                    if len(pages_info) >= (self.max_pages or 0):
                        break

            # Break if we've collected enough pages after processing new_ids
            if len(pages_info) >= (self.max_pages or 0):
                break

            # Advance the offset by the requested page size.
            start += self.limit
            iteration += 1

        # Slice as an extra safety net in case of any race conditions
        # around the max_pages guard in the loop above.
        return pages_info[: (self.max_pages or len(pages_info))]

    def is_public_page(self, page: dict) -> bool:
        """Check if a page is publicly accessible."""
        restrictions = self.client.get_all_restrictions_for_content(page["id"])

        return (
                (page["status"] == "current"
                # allow user to see archived content if needed
                 or page["status"] == "archived")
                and not restrictions["read"]["restrictions"]["user"]["results"]
                and not restrictions["read"]["restrictions"]["group"]["results"]
        )

    def get_pages_by_id(self, page_ids: List[str], skip_images: bool = False, content_format: Optional[Any] = None,
                        skip_out_of_space: bool = False):
        """ Gets pages by id in the Confluence space.

        Pages outside the toolkit space raise, or are dropped when skip_out_of_space is set (search results).
        """
        effective_format = content_format or self.content_format
        for page_id in page_ids:
            get_page = retry(
                reraise=True,
                stop=stop_after_attempt(
                    self.number_of_retries  # type: ignore[arg-type]
                ),
                wait=wait_exponential(
                    multiplier=1,  # type: ignore[arg-type]
                    min=self.min_retry_seconds,  # type: ignore[arg-type]
                    max=self.max_retry_seconds,  # type: ignore[arg-type]
                ),
                before_sleep=before_sleep_log(logger, logging.WARNING),
            )(self.client.get_page_by_id)
            try:
                page = get_page(
                    page_id=page_id, expand=f"{effective_format.value},version,space"
                )
            except (ApiError, HTTPError) as e:
                logger.error(f"Error fetching page with ID {page_id}: {e}")
                page_content_temp = f"Confluence API Error: cannot fetch the page with ID {page_id}: {e}"
                # store errors
                if self._errors is None:
                    self._errors = []
                self._errors.append(page_content_temp)
                return Document(page_content=page_content_temp,
                                metadata={})
            try:
                self._check_page_space(page_id, page)
            except ToolException:
                if skip_out_of_space:
                    logger.warning(f"Skipping page {page_id}: outside toolkit space '{self.space}'")
                    continue
                raise
            # TODO: update on toolkit advanced settings level as a separate feature
            # if not self.include_restricted_content and not self.is_public_page(page):
            #     continue
            yield self.process_page(page, skip_images, content_format=effective_format)

    def _log_errors(self):
        """ Log errors encountered during toolkit execution. """
        if self._errors:
            logger.info(f"Errors encountered during toolkit execution: {self._errors}")

    def _resolve_content_format(self, content_format: Optional[str]):
        """Map a string content_format override to a ContentFormat-compatible object, or None to fall back to toolkit default.

        Returns either a langchain `ContentFormat` enum value or one of the duck-typed shims
        (`_AtlasDocFormat`, `_StyledView`) for formats not present in the langchain enum.
        """
        if not content_format:
            return None
        mapping = {
            'view': ContentFormat.VIEW,
            'storage': ContentFormat.STORAGE,
            'export_view': ContentFormat.EXPORT_VIEW,
            'editor': ContentFormat.EDITOR,
            'anonymous': ContentFormat.ANONYMOUS_EXPORT_VIEW,
            'styled_view': _StyledView,
            'atlas_doc_format': _AtlasDocFormat,
        }
        return mapping.get(content_format.lower())

    @tool_group('read')
    def read_page_by_id(self, page_id: str, skip_images: bool = False,
                        content_format: Optional[Literal['view', 'storage', 'export_view', 'editor', 'anonymous', 'styled_view', 'atlas_doc_format']] = None):
        """Reads a page by its id in the Confluence space. If id is not available, but there is a title - use get_page_id first.

        Optional `content_format` overrides the toolkit-level setting for this single call:
          * 'view' (default) — server-rendered HTML, may render empty for some structured macros.
          * 'storage' — XHTML with macro markup preserved; use for pages with macros like rw-ui-tabs-macro.
          * 'export_view' — export-style HTML.
          * 'editor' — editor-time XHTML.
          * 'anonymous' — anonymous export view.
          * 'styled_view' — export-styled HTML with inline CSS.
          * 'atlas_doc_format' — ADF JSON document (Confluence Cloud only; returned verbatim).
        """
        format_override = self._resolve_content_format(content_format)
        result = list(self.get_pages_by_id([page_id], skip_images, content_format=format_override))
        if not result:
            return f"Pages not found. Errors: {self._errors}" if self._errors \
                else "Pages not found or you do not have access to them."
        return result[0].page_content
        # return self._strip_base64_images(result[0].page_content) if skip_images else result[0].page_content

    @tool_group('read')
    def get_page_id_by_title(self, title: str, type: str = "page", space: str = None):
        """
        Provide page id from search result by title.
        :param title: title
        :param type: type of content: page or blogpost. Defaults to page
        :param space: optional space key; without one the first match across accessible spaces is returned
        """

        result = self.client.get_page_id(space=self._resolve_space(space), title=title, type=type)
        return result if result else "Page not found. Check the title or space."

    def _strip_base64_images(self, content):
        base64_md_pattern = r'data:image/(png|jpeg|gif);base64,[a-zA-Z0-9+/=]+'
        return re.sub(base64_md_pattern, "[Image Removed]", content)

    def _process_search(self, cql, skip_images: bool = False):
        start = 0
        pages_info = []
        seen_ids: set = set()  # Track seen page IDs to avoid duplicates
        for _ in range((self.max_pages + self.limit - 1) // self.limit):
            pages = self.client.cql(cql, start=start, limit=self.limit).get("results", [])
            if not pages:
                break
            # Deduplicate page IDs before processing
            page_ids = []
            for page in pages:
                page_id = page['content']['id']
                if page_id not in seen_ids:
                    seen_ids.add(page_id)
                    page_ids.append(page_id)
            # Break if no new unique pages were found - prevents processing
            # when all returned pages are duplicates
            if not page_ids:
                break
            for page in self.get_pages_by_id(page_ids, skip_images, skip_out_of_space=True):
                page_info = {
                    'content': page.page_content,
                    'page_id': page.metadata['id'],
                    'page_title': page.metadata['title'],
                    'page_url': page.metadata['source']
                }
                pages_info.append(page_info)
            start += self.limit
        return pages_info if pages_info else f"Unable to find anything using query {cql}. Check space or query."

    @tool_group('read')
    def search_pages(self, query: str, skip_images: bool = False, space: str = None):
        """Search pages in Confluence by query text in title or page content."""

        if not query:
            raise ToolException("Search query text is empty. Query parameter is required for Confluence search.")

        cql = f'({self._space_cql(self._resolve_space(space))}) and (title~"{query}" or text~"{query}")'
        return self._process_search(cql, skip_images)

    @tool_group('read')
    def search_by_title(self, query: str, skip_images: bool = False, space: str = None):
        """Search pages in Confluence by query text in title."""

        query = self._escape_cql_query(query)
        cql = f'({self._space_cql(self._resolve_space(space))}) and (title~"{query}")'
        return self._process_search(cql, skip_images)

    def _escape_cql_query(self, query: str) -> str:
        """Escape CQL string delimiters in a query value.

        Only backslashes and double quotes need escaping because they are
        CQL string delimiters.  Lucene special characters (``*``, ``?``,
        ``~``, ``[]``, etc.) are intentionally left unescaped so that
        they can be used as wildcards / operators by the caller.  If a
        literal special character is needed the caller should escape it
        before passing the query.
        """
        return query.replace('\\', '\\\\').replace('"', '\\"')

    @tool_group('read')
    def site_search(self, query: str, space: str = None):
        """Search for pages in Confluence using site search by query text."""
        content = []
        query = self._escape_cql_query(query)
        cql = f'({self._space_cql(self._resolve_space(space))}) and (siteSearch~"{query}")'
        pages = self.client.cql(cql, start=0, limit=10).get("results", [])
        if not pages:
            return f"Unable to find anything using query {query}"
        # extract id, title, url and preview text
        for page in pages:
            page_data = {
                'page_id': page['content']['id'],
                'page_title': page['content']['title'],
                'page_url': page['content']['_links']['self']
            }
            page_data['preview'] = page['excerpt'] if page['excerpt'] else ""
            content.append(page_data)
        return content

    def process_page(self, page: dict, skip_images: bool = False, content_format: Optional[Any] = None) -> Document:
        if self.keep_markdown_format:
            try:
                from markdownify import markdownify
            except ImportError:
                raise ImportError(
                    "`markdownify` package not found, please run "
                    "`pip install markdownify`"
                )
        if self.include_comments or not self.keep_markdown_format:
            try:
                from bs4 import BeautifulSoup
            except ImportError:
                raise ImportError(
                    "`beautifulsoup4` package not found, please run "
                    "`pip install beautifulsoup4`"
                )
        if self.include_attachments:
            attachment_texts = self.process_attachment(page["id"], self.ocr_languages)
        else:
            attachment_texts = []

        effective_format = content_format or self.content_format
        content = effective_format.get_content(page)
        if effective_format is _AtlasDocFormat:
            # ADF is a JSON document, not HTML. Returning it verbatim preserves
            # structure for downstream parsing; markdownify/BeautifulSoup would mangle it.
            text = content + "".join(attachment_texts)
        elif self.keep_markdown_format:
            # Use markdownify to keep the page Markdown style
            text = markdownify(content, heading_style="ATX") + "".join(attachment_texts)
        else:
            if self.keep_newlines:
                text = BeautifulSoup(
                    content.replace("</p>", "\n</p>").replace("<br />", "\n"), "lxml"
                ).get_text(" ") + "".join(attachment_texts)
            else:
                text = BeautifulSoup(content, "lxml").get_text(
                    " ", strip=True
                ) + "".join(attachment_texts)

        if self.include_comments:
            comments = self.client.get_page_comments(
                page["id"], expand="body.view.value", depth="all"
            )["results"]
            comment_texts = [
                BeautifulSoup(comment["body"]["view"]["value"], "lxml").get_text(
                    " ", strip=True
                )
                for comment in comments
            ]
            text = text + "".join(comment_texts)

        metadata = {
            "title": page["title"],
            "id": page["id"],
            "source": self._build_page_url(page["_links"]["webui"]),
        }

        if "version" in page and "when" in page["version"]:
            metadata["when"] = page["version"]["when"]

        return Document(
            page_content=self._strip_base64_images(text) if skip_images else text,
            metadata=metadata,
        )

    # todo: refactor this method since file processing is not working (self.process_pdf, self.process_image, etc. are not defined)
    def process_attachment(
            self,
            page_id: str,
            ocr_languages: Optional[str] = None,
    ) -> List[str]:
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            raise ImportError(
                "`Pillow` package not found, " "please run `pip install Pillow`"
            )

        # depending on setup you may also need to set the correct path for
        # poppler and tesseract
        attachments = self.client.get_attachments_from_content(page_id)["results"]
        texts = []
        for attachment in attachments:
            media_type = attachment["metadata"]["mediaType"]
            absolute_url = self.base_url + attachment["_links"]["download"]
            title = attachment["title"]
            try:
                if media_type == "application/pdf":
                    text = title + self.process_pdf(absolute_url, ocr_languages)
                elif (
                        media_type == "image/png"
                        or media_type == "image/jpg"
                        or media_type == "image/jpeg"
                ):
                    text = title + self.process_image(absolute_url, ocr_languages)
                elif (
                        media_type == "application/vnd.openxmlformats-officedocument"
                                      ".wordprocessingml.document"
                ):
                    text = title + self.process_doc(absolute_url)
                elif media_type == "application/vnd.ms-excel":
                    text = title + self.process_xls(absolute_url)
                elif media_type == "image/svg+xml":
                    text = title + self.process_svg(absolute_url, ocr_languages)
                else:
                    continue
                texts.append(text)
            except requests.HTTPError as e:
                if e.response.status_code == 404:
                    print(f"Attachment not found at {absolute_url}")  # noqa: T201
                    continue
                else:
                    raise

        return texts

    @tool_group('execute')
    def execute_generic_confluence(self, method: str, relative_url: str, params: Optional[str] = "") -> str:
        """Generic Confluence Tool for Official Atlassian Confluence REST API to call, searching, creating, updating pages, etc."""
        if self.space:
            raise ToolException(
                f"execute_generic_confluence is unavailable because this toolkit is restricted to Confluence space "
                f"'{self.space}' and raw REST calls cannot be limited to one space. Use the dedicated Confluence "
                f"tools instead, or clear the toolkit's Space Key."
            )
        payload_params = parse_payload_params(params)
        if method == "GET":
            response = self.client.request(
                method=method,
                path=relative_url,
                params=payload_params,
                advanced_mode=True
            )
            response_text = self.process_search_response(relative_url, response)
        else:
            response = self.client.request(
                method=method,
                path=relative_url,
                data=payload_params,
                advanced_mode=True
            )
            response_text = response.text
        response_string = f"HTTP: {method}{relative_url} -> {response.status_code}{response.reason}{response_text}"
        if response.status_code == 410 and '/rest/api/' in relative_url:
            response_string += f"\n{REMOVED_ENDPOINT} Use the same resource under /api/v2."
            if not self._uses_v2():
                response_string += " In the toolkit settings, set API Version to Auto or 2."
        logger.debug(response_string)
        return response_string

    def process_search_response(self, relative_url: str, response) -> str:
        page_search_pattern = r'/rest/api/content/\d+'
        if re.match(page_search_pattern, relative_url):
            body = markdownify(response.text, heading_style="ATX")
            return body
        return response.text

    def paginate_request(self, retrieval_method: Callable, **kwargs: Any) -> List:
        """Paginate the various methods to retrieve groups of pages.

        Unfortunately, due to page size, sometimes the Confluence API
        doesn't match the limit value. If `limit` is >100 confluence
        seems to cap the response to 100. Also, due to the Atlassian Python
        package, we don't get the "next" values from the "_links" key because
        they only return the value from the result key. So here, the pagination
        starts from 0 and goes until the max_pages, getting the `limit` number
        of pages with each request. We have to manually check if there
        are more docs based on the length of the returned list of pages, rather than
        just checking for the presence of a `next` key in the response like this page
        would have you do:
        https://developer.atlassian.com/server/confluence/pagination-in-the-rest-api/

        :param retrieval_method: Function used to retrieve docs
        :type retrieval_method: callable
        :return: List of documents
        :rtype: List
        """

        max_pages = kwargs.pop("max_pages")
        docs: List[dict] = []
        next_url: str = ""
        while len(docs) < max_pages:
            get_pages = retry(
                reraise=True,
                stop=stop_after_attempt(
                    self.number_of_retries  # type: ignore[arg-type]
                ),
                wait=wait_exponential(
                    multiplier=1,
                    min=self.min_retry_seconds,  # type: ignore[arg-type]
                    max=self.max_retry_seconds,  # type: ignore[arg-type]
                ),
                before_sleep=before_sleep_log(logger, logging.WARNING),
            )(retrieval_method)
            if self.cql:  # cursor pagination for CQL
                batch, next_url = get_pages(**kwargs, next_url=next_url)
                if not next_url:
                    docs.extend(batch)
                    break
            else:
                batch = get_pages(**kwargs, start=len(docs))
                if not batch:
                    break
            docs.extend(batch)
        return docs[:max_pages]

    def _index_loader(self, params: Dict[str, Any]):
        """The loader of one index configuration, for the index run and the change check.

        It sets nothing on the toolkit, so a check leaves no run state behind.
        """
        from .loader import EliteAConfluenceLoader

        # The index space narrows the toolkit scope and can never widen it
        index_space = self._resolve_space(params.get('space_key'))
        if not (index_space or params.get('page_ids') or params.get('label') or params.get('cql')):
            raise ToolException(
                "Specify at least one of Space Key, Page IDs, Label or CQL to index Confluence content."
            )
        mapping = {
            'view': ContentFormat.VIEW,
            'storage': ContentFormat.STORAGE,
            'export_view': ContentFormat.EXPORT_VIEW,
            'editor': ContentFormat.EDITOR,
            'anonymous': ContentFormat.ANONYMOUS_EXPORT_VIEW
        }
        loader_params = {
            **params,
            'url': self.base_url,
            'space_key': index_space,
            'min_retry_seconds': self.min_retry_seconds,
            'max_retry_seconds': self.max_retry_seconds,
            'number_of_retries': self.number_of_retries,
            'content_format': mapping.get((params.get('content_format') or 'view').lower(), ContentFormat.VIEW),
            'include_attachments': False,
        }
        bins_with_llm = loader_params.pop('bins_with_llm', False)
        loader = EliteAConfluenceLoader(self.client, self.llm, bins_with_llm, **loader_params)
        loader.base_url = self._site_api_url()  # page sources link to the site, not the OAuth gateway
        return loader

    def _site_api_url(self) -> str:
        """The site URL the client would use without Sign in (Cloud: <site>/wiki)."""
        if not self.oauth_api_base:
            return self.client.url
        site = self.base_url.rstrip('/')
        return f"{site}/wiki" if self.cloud and not site.endswith('/wiki') else site

    def _run_may_remove_orphans(self, reached_page_cap: bool, listed: int) -> bool:
        """True when this run read its whole listing, so the clean-up may look for pages that are gone."""
        run = getattr(self, '_index_run', None)
        if run is None or reached_page_cap:
            return False
        if listed == 0 and self._has_previous_index_run():
            # An empty listing of an index that held pages can come from lost access to them.
            return False
        return not run.meta_existed or run.run_scope == run.last_run_scope

    def _page_has_left(self, loader, page_id: str) -> Optional[bool]:
        """True when Confluence confirms that a run with the filters of `loader` no longer covers the page.

        A 404 on a read by id confirms it. So does an answer that shows the page archived while archived
        content is off, restricted while restricted content is off, or outside the saved filters. A trashed
        page has left unless the space is the one filter and archived and restricted content are both on.
        False means that no answer shows the page as left. A failed call confirms nothing: unless another
        answer shows that the page left, the method raises or returns None.
        """
        from .loader import LISTING_EXPAND

        expand = f'{LISTING_EXPAND},space' + (',metadata.labels' if loader.label else '')
        # A read that names no status misses an archived page that a run with archived content covers
        found = loader.read_unless_gone(page_id, expand,
                                        status='any' if loader.include_archived_content else None)
        if not found:
            return True
        page = found[0]
        if page.get('status') == 'archived' and not loader.include_archived_content:
            return True
        # Only the space listing holds trashed pages, and a run without restricted content drops them
        if page.get('status') == 'trashed' and not (
                loader.include_archived_content and loader.include_restricted_content and loader.space_key):
            return True
        unchecked = 0
        if not loader.include_restricted_content:
            # The restriction check also fails a page that is not current, so only its readers are asked about
            public, unchecked = self._readable_pages(loader, [{**page, 'status': 'current'}])
            if not (public or unchecked):
                return True
        if not loader.filters_cover(page):
            return True
        return None if unchecked else False

    def _collect_orphan_candidates(self, indexed_data: Dict[str, Dict[str, Any]], seen_keys: set) -> tuple:
        """The rows to remove for the unlisted pages, and the count of those pages that had a page row.

        A page can drop out of a listing and still be covered, so only a page that `_page_has_left`
        confirms is removed, together with its attachment rows. A page with attachment rows and no page
        row is asked about the same way. The loader keeps the count of the pages that could not be
        confirmed, for the run report. A run that did not read its whole listing removes nothing: the
        base result then only feeds the warning about kept pages.
        """
        if not self._index_run.loader_attested:
            return super()._collect_orphan_candidates(indexed_data, seen_keys)
        dependent_keys = self._dependent_keys(indexed_data)
        attachments = self._dependents_by_parent(indexed_data)
        unlisted = [key for key, entry in indexed_data.items()
                    if key not in seen_keys and self._is_base_row(key, entry, dependent_keys)]
        unlisted += [key for key in attachments if key not in indexed_data and key not in seen_keys]
        loader = self._run_loader[1]
        answers = self._in_listing_workers(lambda page_id: self._page_has_left(loader, page_id), unlisted)
        loader.unconfirmed_pages = answers.count(None)
        gone = {page_id for page_id, answer in zip(unlisted, answers) if answer}
        pages = [key for key in indexed_data if key in gone]
        # A moved attachment keeps its id, so one that a remaining page lists is not removed
        still_listed = self._dependent_keys(
            {key: entry for key, entry in indexed_data.items() if key not in gone})
        dependents = [key for page_id in gone for key in attachments.get(page_id, ()) if key not in still_listed]
        row_ids = [str(row_id) for key in dict.fromkeys(pages + dependents)
                   for row_id in indexed_data[key]['all_chunks']]
        return row_ids, len(pages)

    def _append_retained_orphan_warning(self, report: Dict[str, Any]):
        """Adds the base warning about kept pages, and the count of pages that could not be confirmed.

        A run that read its whole listing gets no base warning, but it still keeps each unlisted page
        that it could not confirm as left.
        """
        super()._append_retained_orphan_warning(report)
        # Only an attested run asks about its unlisted pages, and its loader is the one of this run
        if self._index_run.loader_attested and self._run_loader[1].unconfirmed_pages:
            report.setdefault('warnings', []).append(
                "Pages that could not be confirmed as removed, because a Confluence call failed or its "
                f"answer was incomplete: {self._run_loader[1].unconfirmed_pages}. The index keeps them.")

    def index_meta_update(self, index_name: str, state: str, result: int, *args, **kwargs):
        """Writes the index meta row. The report of the run first names each saved page id it skipped."""
        report = kwargs.get('report')
        run, loader = self._run_loader or (None, None)
        # The loader of an earlier run on this toolkit says nothing about this one
        if report is not None and run is not None and run is getattr(self, '_index_run', None):
            if loader.skipped_page_ids:
                skipped = ', '.join(dict.fromkeys(map(str, loader.skipped_page_ids)))
                report.setdefault('warnings', []).append(
                    f"Skipped saved page IDs that Confluence answers with 404 (not found): {skipped}.")
        return super().index_meta_update(index_name, state, result, *args, **kwargs)

    def _run_scope_keys(self, index_configuration: Dict[str, Any]) -> Dict[str, Any]:
        page_ids = index_configuration.get('page_ids') or []
        max_pages = index_configuration.get('max_pages')
        scope = {
            'space': self.space or self._normalize_space(index_configuration.get('space_key')),
            'page_ids': sorted(str(page_id) for page_id in page_ids),
            'label': index_configuration.get('label'),
            'cql': str(index_configuration.get('cql') or '').strip(),
            'include_restricted_content': index_configuration.get('include_restricted_content'),
            'include_archived_content': index_configuration.get('include_archived_content'),
            # The loader reads this many pages when the configuration names no cap
            'max_pages': 1000 if max_pages is None else max_pages,
        }
        # An unset value and an empty one cover the same pages
        return {key: value or None for key, value in scope.items()}

    def _list_source_items(self, index_configuration: Dict[str, Any]) -> index_change_check.SourceListing:
        """The pages the saved filters cover now, read without their bodies."""
        from .loader import error_response

        loader = self._index_loader(index_configuration)
        try:
            pages, failed, capped = loader.list_pages(LISTING_PAGE_SIZE)
        except (HTTPError, ApiError) as error:
            response = error_response(error)
            status = getattr(response, 'status_code', None)
            refusal = ToolException(f"Confluence refused the page listing (HTTP {status}). "
                                    "Check the toolkit credentials and their permissions.")
            refusal.status_code, refusal.body = status, getattr(response, 'text', '')
            raise refusal from error
        blockers = [f"the listing reached the limit of {loader.max_pages} pages (max_pages)"] if capped else []
        gaps = [f"the {name} listing failed, so its pages are missing" for name in failed] + blockers
        if not loader.include_restricted_content:
            pages, unchecked = self._readable_pages(loader, pages)
            if unchecked:
                gaps.append(f"the restriction check failed for {unchecked} page(s), so they are not listed")
        attachment_ids = {}
        if index_configuration.get('include_attachments'):
            attachment_ids = self._listed_attachment_ids(loader, pages, index_configuration)
            unchecked = len(pages) - len(attachment_ids)
            if unchecked:
                gaps.append(f"the attachment check failed for {unchecked} page(s), so their version alone is compared")
        items = [index_change_check.ListedItem(
            key=str(page['id']), name=str(page.get('title') or 'Untitled'), path='',
            marker=_page_marker((page.get('version') or {}).get('when'), attachment_ids.get(str(page['id']), ())),
        ) for page in pages]
        # An empty or partial listing already reports no removed page, so no unlisted page is asked about
        _CHECK_LISTING.set((loader, {item.key for item in items}, gaps, None) if items and not gaps else None)
        return index_change_check.SourceListing(
            items=items, complete=not gaps, gaps=gaps, id_family='confluence content id', attest_blockers=blockers,
            unchecked_note="Some indexed pages are not in the listing and are not confirmed as gone, "
                           "so they are not counted as removed.",
            # Only these pages have their stored attachment ids compared, so both sides hold the same parts
            digests=dict.fromkeys(attachment_ids))

    def _get_indexed_data(self, index_name: str):
        """The stored rows. A change check also asks here about every page its listing lacks.

        The pages are asked about together, a few at a time, like the unlisted pages of an index run,
        so that a narrowed scope does not cost one round trip after the other.
        """
        indexed_data = super()._get_indexed_data(index_name)
        state = _CHECK_LISTING.get()
        if state is None or state[3] is not None:
            return indexed_data
        loader, listed, gaps, _ = state
        dependent_keys = self._dependent_keys(indexed_data)
        unlisted = {}
        for key, entry in indexed_data.items():
            page_id = (entry.get('metadata') or {}).get('id')
            if page_id is not None and str(page_id) not in listed and self._is_base_row(key, entry, dependent_keys):
                unlisted[str(page_id)] = None
        unlisted = list(unlisted)
        answers = self._in_listing_workers(lambda page_id: self._page_has_left(loader, page_id), unlisted)
        _CHECK_LISTING.set((loader, listed, gaps, dict(zip(unlisted, answers))))
        return indexed_data

    def _is_unchecked_row(self, entry: Dict[str, Any], index_configuration: Optional[Dict[str, Any]] = None) -> bool:
        """True for a page that the listing lacks and that is not confirmed to have left the filters.

        An index run keeps such a page, so the change check does not count it as removed. The answer
        comes from the verdicts that `_get_indexed_data` collected; a page without one counts as not
        confirmed. A page that could not be confirmed either way also adds a gap to the listing, so the
        check reports an incomplete result. A newer base class passes `index_configuration`; this check
        does not need it.
        """
        loader, listed, gaps, verdicts = _CHECK_LISTING.get() or (None, None, None, None)
        if loader is None:
            return False
        page_id = str(entry['metadata']['id'])
        if page_id in listed:
            return False
        left = (verdicts or {}).get(page_id)
        gap = ("Some pages that the listing lacks could not be confirmed as removed, "
               "because a Confluence call failed or its answer was incomplete.")
        # The listing holds this same list and is compared after the last row is asked about
        if left is None and gap not in gaps:
            gaps.append(gap)
        return not left

    @staticmethod
    def _in_listing_workers(call: Callable, items: list) -> list:
        """`call` on every item, a few at a time and in order. A failed call gives None."""
        def attempt(item):
            try:
                return call(item)
            except Exception:
                return None

        with ContextThreadPoolExecutor(max_workers=LISTING_WORKERS) as executor:
            results = list(executor.map(attempt, items))
        if None in results:
            logger.warning("Some Confluence page calls failed")
        return results

    def _readable_pages(self, loader, pages: list) -> tuple:
        """The pages an index run without restricted content keeps, and the count that could not be checked."""
        verdicts = [self._listed_page_is_public(page) for page in pages]
        unknown = [position for position, verdict in enumerate(verdicts) if verdict is None]
        asked = self._in_listing_workers(loader.with_retries(loader.is_public_page),
                                         [pages[position] for position in unknown])
        for position, verdict in zip(unknown, asked):
            verdicts[position] = verdict
        return [page for page, verdict in zip(pages, verdicts) if verdict], verdicts.count(None)

    @staticmethod
    def _listed_page_is_public(page: dict) -> Optional[bool]:
        """`is_public_page` of the loader on a listed page, or None when its restrictions are not expanded."""
        try:
            read = page['restrictions']['read']['restrictions']
            readers = [read['user']['results'], read['group']['results']]
        except (KeyError, TypeError):
            return None
        if not all(isinstance(found, list) for found in readers):
            return None
        return page.get('status') == 'current' and not any(readers)

    def _listed_attachment_ids(self, loader, pages: list, index_configuration: Dict[str, Any]) -> dict:
        """The in-scope attachment ids by page id, for the pages whose attachment call succeeded."""
        include_extensions = index_configuration.get('include_extensions') or []
        skip_extensions = index_configuration.get('skip_extensions') or []
        read_attachments = loader.with_retries(self._page_attachments)

        def read_ids(page):
            return self._attachment_ids_in_scope(read_attachments(page['id']), include_extensions, skip_extensions)

        found = self._in_listing_workers(read_ids, pages)
        return {str(page['id']): ids for page, ids in zip(pages, found) if ids is not None}

    def _indexed_item(self, key: str, entry: Dict[str, Any],
                      listing: index_change_check.SourceListing) -> index_change_check.ListedItem:
        metadata = entry.get('metadata') or {}
        return index_change_check.ListedItem(
            key=key, name=str(metadata.get('title') or ''), path='',
            marker=self._stored_marker(metadata, with_attachments=key in listing.digests))

    def _stored_marker(self, metadata: Dict[str, Any], with_attachments: bool = False) -> str:
        """`with_attachments` is off for a page whose attachments the listing did not read."""
        dependents = metadata.get(IndexerKeywords.DEPENDENT_DOCS.value) if with_attachments else None
        return _page_marker(metadata.get('updated_on'), _dependent_ids(dependents))

    def _document_marker(self, document: Document) -> str:
        return self._stored_marker(document.metadata, with_attachments=True)

    def _base_loader(self, **kwargs) -> Generator[Document, None, None]:
        """
        Loads content from Confluence based on parameters.
        Returns:
            Generator: A generator that yields content of pages that match specified criteria
        """
        self._index_include_attachments = kwargs.get('include_attachments', False)
        self._include_extensions = kwargs.get('include_extensions', [])
        self._skip_extensions = kwargs.get('skip_extensions', [])
        self._chunking_tool = kwargs.get('chunking_tool')
        loader = self._index_loader(kwargs)
        self._run_loader = (getattr(self, '_index_run', None), loader)
        index_space = self._resolve_space(kwargs.get('space_key'))
        self._record_index_source(location=self._index_scope(index_space, kwargs), url=web_base(self.base_url))

        listed = 0
        for document in self._loaded_pages(loader):
            listed += 1
            if 'updated_on' not in document.metadata and 'when' in document.metadata:
                document.metadata['updated_on'] = document.metadata['when']
            if not _has_visible_text(document.page_content):
                document.page_content = ''
                document.metadata[BLANK_PAGE_KEY] = True
            # Pre-populate the attachment list so _dependents_diverged and
            # _process_document share a single REST call per page instead of
            # each fetching independently.
            if self._index_include_attachments:
                page_id = document.metadata.get('id')
                if page_id:
                    try:
                        document.metadata['_attachments_data'] = self._page_attachments(page_id)
                    except Exception as e:
                        logger.warning(
                            f"Failed to fetch attachments for page {page_id}: {e}."
                        )
            yield document
        # Reached only after the whole listing: a run that fails or stops early attests nothing
        if self._run_may_remove_orphans(loader.reached_page_cap, listed):
            self._attest_loader_completion()

    def _loaded_pages(self, loader) -> Iterator[Document]:
        """The documents of the loader. The saved page ids it skipped are counted in the run report."""
        try:
            yield from loader._lazy_load(kwargs={})
        finally:
            # A run that fails later still names the skipped ids in its report
            for page_id in loader.skipped_page_ids:
                # The run goes on without the id, so the report counts it as skipped and not as failed
                self._track_skipped_document(f"page ID {page_id} (answered 404)", reason="filtered")

    def _page_attachments(self, page_id: str) -> list:
        return (self.client.get_attachments_from_content(page_id) or {}).get('results') or []

    @staticmethod
    def _keep_attachment_as_dependent(document: Document, attachment_id: str):
        key = IndexerKeywords.DEPENDENT_DOCS.value
        existing = document.metadata.get(key)
        document.metadata[key] = f"{existing};{attachment_id}" if existing else attachment_id

    def _download_attachment(self, attachment_path: str):
        for attempt in range(1, ATTACHMENT_DOWNLOAD_ATTEMPTS + 1):
            last_attempt = attempt == ATTACHMENT_DOWNLOAD_ATTEMPTS
            try:
                resp = self.client.request(method="GET", path=attachment_path, advanced_mode=True)
            except TRANSIENT_DOWNLOAD_EXCEPTIONS as e:
                if last_attempt:
                    raise
                failure = str(e)
            else:
                if last_attempt or resp.status_code not in TRANSIENT_DOWNLOAD_STATUSES:
                    return resp
                failure = f"HTTP status code {resp.status_code}"
            delay = ATTACHMENT_DOWNLOAD_INITIAL_BACKOFF * 2 ** (attempt - 1)
            logger.info(f"Attachment download attempt {attempt}/{ATTACHMENT_DOWNLOAD_ATTEMPTS} failed for "
                        f"'{attachment_path}': {failure}. Retrying in {delay:.1f}s.")
            time.sleep(delay)

    def _extend_data(self, documents: Generator[Document, None, None]):
        for document in documents:
            if document.metadata.get(BLANK_PAGE_KEY):
                document.page_content = ''
            if self._chunking_tool and document.page_content.strip():
                document.metadata[IndexerKeywords.CONTENT_IN_BYTES.value] = document.page_content.encode('utf-8')
                document.metadata[PAGE_SOURCE_KEY] = document.metadata.get('source')
            yield document

    def _remove_metadata_keys(self) -> List[str]:
        return super()._remove_metadata_keys() + [BLANK_PAGE_KEY]

    def _index_scope(self, index_space: Optional[str], index_kwargs: dict) -> str:
        selectors = [
            f"space {index_space}" if index_space else None,
            "page ids" if index_kwargs.get('page_ids') else None,
            f"label {index_kwargs['label']}" if index_kwargs.get('label') else None,
            "CQL" if index_kwargs.get('cql') else None,
        ]
        return " / ".join(part for part in (web_host(self.base_url), ", ".join(filter(None, selectors))) if part)

    def _chunk_source_location(self, metadata: Dict[str, Any]) -> Optional[str]:
        if metadata.get('download_url'):
            return " / ".join(str(part) for part in (metadata.get('parent_id'), metadata.get('name')) if part) or None
        return metadata.get('title')

    def _chunk_source_url(self, metadata: Dict[str, Any]) -> Optional[str]:
        if metadata.get('download_url'):
            return reuse_url(metadata['download_url'], self.base_url)
        return reuse_url(metadata.get('source'), self.base_url, kept_query=('pageId',))

    def _clean_metadata(self, documents: Generator[Document, None, None]):
        return super()._clean_metadata(self._with_page_source(documents))

    @staticmethod
    def _with_page_source(documents: Generator[Document, None, None]) -> Generator[Document, None, None]:
        for document in documents:
            page_source = document.metadata.pop(PAGE_SOURCE_KEY, None)
            if page_source:
                document.metadata['source'] = page_source
            yield document

    def _attachment_passes_extension_filters(self, title: str, include_extensions: Optional[list] = None,
                                             skip_extensions: Optional[list] = None) -> bool:
        """A filter that is not passed is the one of the running index run."""
        if include_extensions is None:
            include_extensions = getattr(self, '_include_extensions', None)
        if skip_extensions is None:
            skip_extensions = getattr(self, '_skip_extensions', None)

        def matches(patterns):
            return any(re.match(re.escape(pattern).replace(r'\*', '.*') + '$', title, re.IGNORECASE)
                       for pattern in patterns or [])

        if matches(skip_extensions):
            return False
        return not include_extensions or matches(include_extensions)

    def _attachment_ids_in_scope(self, attachments: list, include_extensions: Optional[list] = None,
                                 skip_extensions: Optional[list] = None) -> set:
        """The ids of the attachments that become dependents of their page."""
        return {a['id'] for a in attachments if a.get('id') and self._attachment_passes_extension_filters(
            a.get('title', ''), include_extensions, skip_extensions)}

    def _dependents_diverged(self, document: Document, idx_data) -> bool:
        # Attachments are the only dependents Confluence emits, and only when
        # include_attachments is on for this run — strict set-equality on the
        # whole stored dependent_docs is safe. Reads the list pre-populated by
        # _base_loader; returns False if unavailable (e.g., transient fetch
        # failure) to avoid stampeding a reindex on missing data.
        if not getattr(self, '_index_include_attachments', False):
            return False
        if '_attachments_data' not in document.metadata:
            return False
        stored = set(idx_data.get(IndexerKeywords.DEPENDENT_DOCS.value, []) or [])
        return self._attachment_ids_in_scope(document.metadata['_attachments_data']) != stored

    def _process_document(self, document: Document) -> Generator[Document, None, None]:
        attachments_yielded = False
        try:
            if self._index_include_attachments:
                page_id = document.metadata.get('id')
                attachment_results = document.metadata.pop('_attachments_data', None)
                if attachment_results is None:
                    # Fallback: attachment prefetch failed in _base_loader (logged there)
                    # or this document was constructed outside the loader.
                    fetched = self.client.get_attachments_from_content(page_id) or {}
                    attachment_results = fetched.get('results') or []
                if not attachment_results:
                    return f"No attachments found for page ID {page_id}."
                attachments = {'results': attachment_results}

                # Get attachment history for created/updated info
                history_map = {}
                for attachment in attachments['results']:
                    try:
                        hist = self.client.history(attachment['id'])
                        history_map[attachment['id']] = hist
                    except Exception as e:
                        logger.warning(f"Failed to fetch history for attachment {attachment.get('title', '')}: {str(e)}")
                        history_map[attachment['id']] = None

                for attachment in attachments['results']:
                    title = attachment.get('title', '')
                    file_ext = title.lower().split('.')[-1] if '.' in title else ''

                    if not self._attachment_passes_extension_filters(title):
                        self._track_skipped_attachment(title, reason="filtered")
                        continue

                    media_type = attachment.get('metadata', {}).get('mediaType', '')
                    # Core metadata extraction with history
                    hist = history_map.get(attachment['id']) or {}
                    created_by = hist.get('createdBy', {}).get('displayName', '') if hist else attachment.get('creator', {}).get('displayName', '')
                    created_date = hist.get('createdDate', '') if hist else attachment.get('created', '')
                    last_updated = hist.get('lastUpdated', {}).get('when', '') if hist else ''

                    attachment_path = attachment['_links']['download'] if attachment.get(
                            '_links', {}).get('download') else ''
                    download_url = self._site_api_url().rstrip('/') + attachment_path
                    metadata = {
                        'id': attachment['id'],
                        'name': title,
                        'size': attachment.get('extensions', {}).get('fileSize', None),
                        'creator': created_by,
                        'created': created_date,
                        'updated': last_updated,
                        'media_type': media_type,
                        'labels': [label['name'] for label in
                                   attachment.get('metadata', {}).get('labels', {}).get('results', [])],
                        'download_url': download_url
                    }
                    if not document.page_content.strip():
                        document.page_content = document.metadata.get('title', '')
                    try:
                        resp = self._download_attachment(attachment_path)
                    except Exception as e:
                        logger.warning(f"Failed to download attachment {download_url}: {e}")
                        self._track_skipped_attachment(title, reason="error")
                        self._keep_attachment_as_dependent(document, attachment['id'])
                        continue
                    if resp.status_code != 200:
                        logger.warning(f"Failed to download attachment {download_url}: HTTP status code {resp.status_code}")
                        self._track_skipped_attachment(title, reason="error")
                        self._keep_attachment_as_dependent(document, attachment['id'])
                        continue

                    yield Document(page_content="", metadata={
                        **metadata,
                        IndexerKeywords.CONTENT_FILE_NAME.value: title or f".{file_ext}",
                        IndexerKeywords.CONTENT_IN_BYTES.value: resp.content
                    })
                    attachments_yielded = True
        except Exception as e:
            if not attachments_yielded:
                self._track_document_left_empty_by_error(document)
            yield from ()

    def _download_image(self, image_url):
        """
        Download an image from a URL using the already authenticated Confluence client

        Args:
            image_url: URL to download the image from

        Returns:
            Binary image data or None if download fails
        """
        try:
            # Handle blob URLs by extracting the content ID and attachment name
            if 'blob:' in image_url or 'media-blob-url=true' in image_url:
                logger.info(f"Detected blob URL: {image_url}")
                # Extract content ID from the URL if possible
                content_id_match = re.search(r'contentId-(\d+)', image_url)
                attachment_name_match = re.search(r'name=([^&]+)', image_url)

                if content_id_match and attachment_name_match:
                    content_id = content_id_match.group(1)
                    attachment_name = attachment_name_match.group(1)
                    # URL decode the attachment name if needed
                    import urllib.parse
                    attachment_name = urllib.parse.unquote(attachment_name)

                    logger.info(f"Extracted content ID: {content_id}, attachment name: {attachment_name}")

                    # Find the attachment in the page
                    try:
                        attachments = self.client.get_attachments_from_content(content_id)['results']
                        attachment = None

                        # Find the attachment that matches the filename
                        for att in attachments:
                            if att['title'] == attachment_name:
                                attachment = att
                                break

                        if attachment:
                            # Get the download URL and retry with that
                            download_url = self.base_url.rstrip('/') + attachment['_links']['download']
                            logger.info(f"Found attachment, using download URL: {download_url}")
                            # Recursive call with the direct download URL
                            return self._download_image(download_url)
                    except Exception as e:
                        logger.warning(f"Error resolving blob URL attachment: {str(e)}")

            # Clean up the URL by removing query parameters if causing issues
            parsed_url = image_url
            if '?' in image_url and ('version=' in image_url or 'modificationDate=' in image_url):
                # Keep only the path part for Confluence server URLs
                parsed_url = image_url.split('?')[0]
                logger.info(f"Removed query parameters from URL: {parsed_url}")

            # Extract the path from the URL - the client is already configured with base URL
            # and authentication, so we just need the path part
            relative_path = None
            if parsed_url.startswith(self.base_url):
                relative_path = parsed_url[len(self.base_url):]
            else:
                # Handle case where URL uses different base URL format
                # Try common Confluence URL patterns
                for pattern in ['/download/attachments/', '/download/thumbnails/']:
                    if pattern in parsed_url:
                        path_idx = parsed_url.find(pattern)
                        if path_idx != -1:
                            relative_path = parsed_url[path_idx:]
                            break

                # If still no match, try to use the URL as is
                if not relative_path:
                    if parsed_url.startswith('http'):
                        # For fully qualified URLs that don't match our base URL,
                        # try a direct request as fallback
                        logger.info(f"Using direct request for external URL: {parsed_url}")
                        response = requests.get(
                            parsed_url,
                            headers={"User-Agent": "Mozilla/5.0 (compatible; ConfluenceAPI/1.0; Python)"},
                            cookies=self.client.session.cookies.get_dict(),
                            verify=True,
                            allow_redirects=True,
                            timeout=30
                        )

                        if response.status_code == 200:
                            content_type = response.headers.get('Content-Type', '')
                            if 'text/html' in content_type.lower():
                                logger.warning(f"Received HTML content instead of image from direct request")
                                return None
                            return response.content
                        else:
                            logger.error(f"Direct request failed: {response.status_code}")
                            return None
                    else:
                        relative_path = parsed_url

            # Remove leading slash if present
            if relative_path and relative_path.startswith('/'):
                relative_path = relative_path[1:]

            logger.info(f"Downloading image using relative path: {relative_path}")

            # Use the existing authenticated client to get the image
            response = self.client.request(
                method="GET",
                path=relative_path,
                advanced_mode=True,
                headers={"User-Agent": "Mozilla/5.0 (compatible; ConfluenceAPI/1.0; Python)"}
            )

            # Check if we got a successful response
            if response.status_code == 200:
                content = response.content
                content_type = response.headers.get('Content-Type', '')
                logger.info(f"Downloaded image successfully. Content type: {content_type}")

                # Check for HTML content which likely indicates an error or login page
                if 'text/html' in content_type.lower():
                    logger.warning(f"Received HTML content instead of image. Authentication issue likely.")
                    return None

                # Basic validation of image data - ensure we actually got image data
                if len(content) < 100:
                    logger.warning(
                        f"Downloaded content suspiciously small ({len(content)} bytes), might not be a valid image")
                    return None

                return content
            else:
                logger.error(f"Failed to download image: HTTP {response.status_code} - {response.reason}")
                return None

        except Exception as e:
            logger.error(f"Error downloading image from {image_url}: {str(e)}")
            return None

    def _get_default_image_analysis_prompt(self) -> str:
        """
        Get a default prompt for image analysis

        Returns:
            Default prompt string
        """
        return """
        ## Image Analysis Task:
        Analyze this image in detail, paying special attention to contextual information provided about it.
        Focus on:
        1. Visual elements and their arrangement
        2. Any text visible in the image
        3. UI components if it's a screenshot
        4. Diagrams, charts, or technical illustrations
        5. The overall context and purpose of the image

        ## Instructions:
        - Begin your description by referencing the image name provided
        - Provide a comprehensive description that could substitute for the image
        - Incorporate the surrounding content in your analysis to provide contextual relevance
        - Explain how this image relates to the content being discussed
        - Format your response clearly with appropriate paragraph breaks
        - Make it short
        """

    def _collect_context_for_image(self, content: str, image_marker: str, context_radius: int = 500) -> str:
        """
        Collect text context around an image reference

        Args:
            content: The full content text
            image_marker: The image reference marker
            context_radius: Number of characters to include before and after each image for context

        Returns:
            Context text
        """
        try:
            start_idx = max(0, content.find(image_marker) - context_radius)
            end_idx = min(len(content), content.find(image_marker) + len(image_marker) + context_radius)

            # Extract the surrounding text
            context = content[start_idx:end_idx]

            # Clean up the context by removing excessive whitespace
            context = re.sub(r'\s+', ' ', context).strip()

            return context
        except Exception as e:
            logger.error(f"Error collecting context for image: {str(e)}")
            return ""

    def _process_image_with_llm(self, image_data, image_name: str = "", context_text: str = "",
                                custom_prompt: str = None):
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
            # Get the LLM instance
            llm = self.llm
            if not llm:
                return "[LLM not available for image processing]"

            # Build prompt (with any contextual augmentation) — used by both text-only
            # and image branches below.
            prompt = custom_prompt if custom_prompt else self._get_default_image_analysis_prompt()
            if image_name or context_text:
                prompt += "\n\n## Additional Context Information:\n"
                if image_name:
                    prompt += f"- Image Name/Reference: {image_name}\n"
                if context_text:
                    prompt += f"- Surrounding Content: {context_text}\n"
                prompt += "\nPlease incorporate this contextual information in your description when relevant."

            # Text-only analysis when there is no image payload. The shared helper is
            # image-oriented and the byte-hash cache no-ops on empty input, so run
            # this path directly.
            if not image_data:
                result = llm.invoke([
                    HumanMessage(content=[{"type": "text", "text": prompt}])
                ])
                return extract_text_from_completion(result)

            from PIL import Image, UnidentifiedImageError
            from ...runtime.langchain.tools.utils import encode_image_bytes_for_llm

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

            return perform_llm_prediction_for_image_bytes(
                byte_array, llm, prompt,
                image_format=image_format,
                cache=self._image_cache,
                image_name=image_name,
            )
        except Exception as e:
            logger.error(f"Error processing image with LLM: {str(e)}")
            return f"[Image processing error: {str(e)}]"

    @tool_group('read')
    def get_page_with_image_descriptions(self, page_id: str, prompt: Optional[str] = None, context_radius: int = 500):
        """
        Get a Confluence page and augment any images in it with textual descriptions that include
        image names and contextual information from surrounding text.

        This method will:
        1. Extract the specified page content from Confluence
        2. Detect images in the content (both attachments and embedded/linked images)
        3. Retrieve and process each image with an LLM, providing surrounding context
        4. Replace image references with the generated text descriptions

        Args:
            page_id: The Confluence page ID to retrieve
            prompt: Custom prompt for the LLM when analyzing images. If None, a default prompt will be used.
            context_radius: Number of characters to include before and after each image for context. Default is 500.

        Returns:
            The page content with image references replaced with contextual descriptions
        """
        try:
            # Get the page content
            page = self.client.get_page_by_id(page_id, expand="body.storage,space")
            if not page:
                return f"Page with ID {page_id} not found."
            self._check_page_space(page_id, page)

            page_title = page['title']
            page_content = page['body']['storage']['value']

            # Regular expressions to find different types of image references in Confluence markup:

            # 1. Attachment-based images - <ac:image><ri:attachment ri:filename="image.png" /></ac:image>
            attachment_image_pattern = r'<ac:image[^>]*>(?:.*?)<ri:attachment ri:filename="([^"]+)"[^>]*/>(?:.*?)</ac:image>'

            # 2. URL-based images - <ac:image><ri:url ri:value="http://example.com/image.png" /></ac:image>
            url_image_pattern = r'<ac:image[^>]*>(?:.*?)<ri:url ri:value="([^"]+)"[^>]*/>(?:.*?)</ac:image>'

            # 3. Base64 embedded images - <ac:image><ac:resource>...<ac:media-type>image/png</ac:media-type><ac:data>(base64 data)</ac:data></ac:resource></ac:image>
            base64_image_pattern = r'<ac:image[^>]*>(?:.*?)<ac:resource>(?:.*?)<ac:media-type>([^<]+)</ac:media-type>(?:.*?)<ac:data>([^<]+)</ac:data>(?:.*?)</ac:resource>(?:.*?)</ac:image>'

            # Process attachment-based images
            def process_attachment_image(match):
                """Process attachment-based image references and get contextual descriptions"""
                image_filename = match.group(1)
                full_match = match.group(0)  # The complete image reference

                logger.info(f"Processing attachment image reference: {image_filename}")

                try:
                    # Get the image attachment from the page
                    attachments = self.client.get_attachments_from_content(page_id)['results']
                    attachment = None

                    # Find the attachment that matches the filename
                    for att in attachments:
                        if att['title'] == image_filename:
                            attachment = att
                            break

                    if not attachment:
                        logger.warning(f"Could not find attachment for image: {image_filename}")
                        return f"[Image: {image_filename} - attachment not found]"

                    # Get the download URL and download the image
                    download_url = self.base_url.rstrip('/') + attachment['_links']['download']
                    logger.info(f"Downloading image from URL: {download_url}")
                    image_data = self._download_image(download_url)

                    if not image_data:
                        logger.error(f"Failed to download image from URL: {download_url}")
                        return f"[Image: {image_filename} - download failed]"

                    # Collect surrounding context
                    context_text = self._collect_context_for_image(page_content, full_match, context_radius)

                    # Process with LLM (will use cache if available)
                    description = self._process_image_with_llm(image_data, image_filename, context_text, prompt)
                    return f"[Image {image_filename} Description: {description}]"

                except Exception as e:
                    logger.error(f"Error processing attachment image {image_filename}: {str(e)}")
                    return f"[Image: {image_filename} - Error: {str(e)}]"

            # Process URL-based images
            def process_url_image(match):
                """Process URL-based image references and get contextual descriptions"""
                image_url = match.group(1)
                full_match = match.group(0)  # The complete image reference

                logger.info(f"Processing URL image reference: {image_url}")

                try:
                    # Extract image name from URL for better reference
                    image_name = image_url.split('/')[-1]

                    # Download the image
                    logger.info(f"Downloading image from URL: {image_url}")
                    image_data = self._download_image(image_url)

                    if not image_data:
                        logger.error(f"Failed to download image from URL: {image_url}")
                        return f"[Image: {image_name} - download failed]"

                    # Collect surrounding context
                    context_text = self._collect_context_for_image(page_content, full_match, context_radius)

                    # Process with LLM (will use cache if available)
                    description = self._process_image_with_llm(image_data, image_name, context_text, prompt)
                    return f"[Image {image_name} Description: {description}]"

                except Exception as e:
                    logger.error(f"Error processing URL image {image_url}: {str(e)}")
                    return f"[Image: {image_url} - Error: {str(e)}]"

            # Process base64 embedded images
            def process_base64_image(match):
                """Process base64 embedded image references and get contextual descriptions"""
                media_type = match.group(1)
                base64_data = match.group(2)
                full_match = match.group(0)  # The complete image reference

                logger.info(f"Processing base64 embedded image of type: {media_type}")

                try:
                    # Generate a name for the image based on media type
                    image_format = media_type.split('/')[-1]
                    image_name = f"embedded-image.{image_format}"

                    # Decode base64 data
                    try:
                        image_data = base64.b64decode(base64_data)
                    except Exception as e:
                        logger.error(f"Failed to decode base64 image data: {str(e)}")
                        return f"[Image: embedded {media_type} - decode failed]"

                    # Collect surrounding context
                    context_text = self._collect_context_for_image(page_content, full_match, context_radius)

                    # Process with LLM (will use cache if available)
                    description = self._process_image_with_llm(image_data, image_name, context_text, prompt)
                    return f"[Image {image_name} Description: {description}]"

                except Exception as e:
                    logger.error(f"Error processing base64 image: {str(e)}")
                    return f"[Image: embedded {media_type} - Error: {str(e)}]"

            # Replace each type of image reference with its description
            processed_content = page_content

            # 1. Process attachment-based images
            processed_content = re.sub(attachment_image_pattern, process_attachment_image, processed_content)

            # 2. Process URL-based images
            processed_content = re.sub(url_image_pattern, process_url_image, processed_content)

            # 3. Process base64 embedded images
            processed_content = re.sub(base64_image_pattern, process_base64_image, processed_content)

            # Convert HTML to markdown for easier readability
            try:
                augmented_markdown = markdownify(processed_content, heading_style="ATX")
                return f"Page '{page_title}' (ID: {page_id}) with image descriptions:\n\n{augmented_markdown}"
            except Exception as e:
                logger.warning(f"Failed to convert to markdown: {str(e)}. Returning HTML content.")
                # If markdownify fails, return the processed HTML
                return f"Page '{page_title}' (ID: {page_id}) with image descriptions:\n\n{processed_content}"

        except Exception as e:
            stacktrace = traceback.format_exc()
            logger.error(f"Error processing page with images: {stacktrace}")
            return f"Error processing page with images: {str(e)}"
    
    def _get_body_file_references(self, page_id: str) -> Optional[tuple]:
        """(file ids, filenames) referenced by the page body, or None when the
        body can't vouch for what it displays.

        Deleting a file from the page in the Confluence editor removes its body
        reference but keeps the attachment itself (status stays 'current'), so the
        attachment listing alone can't tell removed files apart. The body is the
        only source of truth. Editor file insertions become media nodes whose
        attrs.id is the attachment's immutable fileId (rename-proof, hence
        atlas_doc_format rather than the storage format); legacy macros like
        viewpdf/multimedia survive as extension nodes naming the file only in
        their macro parameters, so those filenames are harvested as well.
        """
        # Deliberately `is False`: known Server/DC has no v2 endpoint, but an
        # unresolved None still attempts inspection — a real DC 404 fails open.
        if self.cloud is False:
            return None
        try:
            response = self.client.get(f"api/v2/pages/{page_id}",
                                       params={'body-format': 'atlas_doc_format'}, advanced_mode=True)
            if response.status_code == 404:
                # Pages and blogposts share one id space, so a pages 404 is the
                # only failure the blogposts endpoint can recover from.
                response = self.client.get(f"api/v2/blogposts/{page_id}",
                                           params={'body-format': 'atlas_doc_format'}, advanced_mode=True)
            response.raise_for_status()
            document = json.loads(_AtlasDocFormat.get_content(response.json()))
        except Exception as e:
            logger.warning(f"Cannot inspect body of content {page_id} for embedded files: {e}")
            return None
        if not isinstance(document, dict) or not document.get('content'):
            # A body with no content at all can't assert its attachments are unreferenced.
            return None

        file_ids, filenames = set(), set()
        nodes = [document]
        while nodes:
            node = nodes.pop()
            if not isinstance(node, dict):
                continue
            attrs = node.get('attrs') or {}
            if attrs.get('extensionKey') in ATTACHMENT_LISTING_MACROS:
                return None
            if str(node.get('type', '')).startswith('media') and attrs.get('id'):
                file_ids.add(attrs['id'])
            macro_params = (attrs.get('parameters') or {}).get('macroParams') or {}
            filenames.update(param['value'] for name, param in macro_params.items()
                             if name in FILENAME_MACRO_PARAMS
                             and isinstance(param, dict) and isinstance(param.get('value'), str))
            nodes.extend(node.get('content') or [])
        return file_ids, filenames

    @staticmethod
    def _visible_on_page(attachment: dict, body_references: Optional[tuple]) -> bool:
        if body_references is None:
            return True
        file_id = (attachment.get('extensions') or {}).get('fileId')
        # Attachments without a fileId (Server/DC responses) can't be matched — keep them.
        if not file_id:
            return True
        file_ids, filenames = body_references
        return file_id in file_ids or attachment.get('title', '') in filenames

    def _collect_visible_attachments(self, page_id, first_listing, body_references,
                                     matches_request, limit) -> _AttachmentSelection:
        """Walk the paginated listing, keeping visible attachments that match the request.

        The client fetches a single listing page of 50; filtering only that
        slice would silently understate the result, so further pages are
        pulled. Each page is filtered as it arrives and the walk stops at the
        limit, bounding the listing requests together with the per-attachment
        processing that follows. When the body couldn't be inspected every
        attachment counts as visible, so pagination is skipped to keep the
        single-page ceiling — notably on Server/DC, which always fails open.
        """
        selected = []
        total = visible = 0
        has_more = truncated = False
        pending = first_listing.get('results') or []
        next_link = (first_listing.get('_links') or {}).get('next') if body_references is not None else None
        visited_links = set()
        while True:
            for entry in pending:
                total += 1
                if not self._visible_on_page(entry, body_references):
                    continue
                visible += 1
                if not matches_request(entry):
                    continue
                if len(selected) >= limit:
                    has_more = True
                    break
                selected.append(entry)
            if has_more or not next_link or next_link in visited_links:
                break
            visited_links.add(next_link)
            try:
                listing_page = self.client.get(next_link) or {}
            except Exception as e:
                logger.warning(f"Attachment listing pagination failed for page {page_id}: {e}; "
                               f"continuing with the {len(selected)} already selected")
                truncated = True
                break
            pending = listing_page.get('results') or []
            next_link = (listing_page.get('_links') or {}).get('next')
        return _AttachmentSelection(selected, total, visible, has_more, truncated)

    @tool_group('read')
    def get_page_attachments(self, page_id: str, max_content_length: int = 10000, custom_prompt: str = None, allowed_extensions: Optional[List[str]] = None, name_pattern: Optional[str] = None, max_attachments: int = 50):
        """
        Retrieve attachments visible on a Confluence page, including core metadata (with creator, created, updated), comments,
        file content, and LLM-based analysis for supported types. Files removed from the page content are excluded;
        visibility is judged against the published page body, so files embedded only in an unpublished draft
        are not yet listed. At most max_attachments matching the filters are processed.
        Returns a list of dicts, each with keys: metadata, comments, content, llm_analysis; when results were
        limited or the listing was incomplete, the list ends with an entry whose only key is 'notice'.
        """
        try:
            self._assert_page_in_space(page_id)
            attachments = self.client.get_attachments_from_content(page_id)
            if not attachments or not attachments.get('results'):
                return f"No attachments found for page ID {page_id}."

            body_references = self._get_body_file_references(page_id)

            def matches_request(entry):
                title = entry.get('title', '')
                extension = title.lower().split('.')[-1] if '.' in title else ''
                if allowed_extensions and extension not in allowed_extensions:
                    return False
                return not name_pattern or bool(re.match(name_pattern, title))

            selection = self._collect_visible_attachments(
                page_id, attachments, body_references, matches_request, max_attachments)

            if not selection.visible:
                message = (f"No attachments are visible on page {page_id}: {selection.total} attachment(s) "
                           f"exist but are not referenced in the page body.")
                if selection.truncated:
                    message += " The attachment listing was truncated; further attachments were not checked."
                return message

            attachments['results'] = selection.selected
            notices = []
            if selection.has_more:
                notices.append(f"Showing the first {max_attachments} matching visible attachments; more exist — "
                               f"narrow with allowed_extensions/name_pattern or raise max_attachments.")
            if selection.truncated:
                notices.append("The attachment listing could not be fully fetched; results may be incomplete.")

            # Get attachment history for created/updated info
            history_map = {}
            for attachment in attachments['results']:
                try:
                    hist = self.client.history(attachment['id'])
                    history_map[attachment['id']] = hist
                except Exception as e:
                    logger.warning(f"Failed to fetch history for attachment {attachment.get('title', '')}: {str(e)}")
                    history_map[attachment['id']] = None

            results = []
            for attachment in attachments['results']:
                title = attachment.get('title', '')
                file_ext = title.lower().split('.')[-1] if '.' in title else ''

                media_type = attachment.get('metadata', {}).get('mediaType', '')
                # Core metadata extraction with history
                hist = history_map.get(attachment['id']) or {}
                created_by = hist.get('createdBy', {}).get('displayName', '') if hist else attachment.get('creator', {}).get('displayName', '')
                created_date = hist.get('createdDate', '') if hist else attachment.get('created', '')
                last_updated = hist.get('lastUpdated', {}).get('when', '') if hist else ''
                metadata = {
                    'name': title,
                    'size': attachment.get('extensions', {}).get('fileSize', None),
                    'creator': created_by,
                    'created': created_date,
                    'updated': last_updated,
                    'media_type': media_type,
                    'labels': [label['name'] for label in attachment.get('metadata', {}).get('labels', {}).get('results', [])],
                    'download_url': self.base_url.rstrip('/') + attachment['_links']['download'] if attachment.get('_links', {}).get('download') else None
                }

                # Fetch comments for the attachment
                comments = []
                try:
                    comments_response = self.client.get_comments_for_attachment(attachment['id'])
                    if comments_response and 'results' in comments_response:
                        for comment in comments_response['results']:
                            comments.append({
                                'id': comment.get('id'),
                                'author': comment.get('creator', {}).get('displayName', ''),
                                'created': comment.get('created', ''),
                                'body': comment.get('body', {}).get('storage', {}).get('value', '')
                            })
                except Exception as e:
                    logger.warning(f"Failed to fetch comments for attachment {title}: {str(e)}")

                content = None
                llm_analysis = None
                download_url = self.base_url.rstrip('/') + attachment['_links']['download']

                # --- Begin: Raw content for xml, json, markdown, txt ---
                is_text_type = (
                    media_type in [
                        'application/xml', 'text/xml',
                        'application/json', 'text/json',
                        'text/markdown', 'text/x-markdown',
                        'text/plain', 'text/csv',
                        'text/html', 'image/svg+xml',
                        'application/vnd.ms-excel',
                        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                        'application/msword',
                        'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                        'application/vnd.ms-excel.sheet.macroEnabled.12',
                        'application/csv', 'application/x-csv',
                        'text/x-csv',
                        'application/doc',  'application/docx',
                        'application/xls', 'application/xlsx',
                        'application/svg', 'application/html',
                        'application/octet-stream'
                    ]
                    or file_ext in [
                        'xml', 'json', 'md', 'markdown', 'txt',
                        'csv', 'xls', 'xlsx', 'svg', 'html', 'htm', 'doc', 'docx'
                    ]
                )
                if is_text_type:
                    try:
                        resp = self.client.request(method="GET", path=download_url[len(self.base_url):], advanced_mode=True)
                        if resp.status_code == 200:
                            # Try utf-8, fallback to latin1
                            try:
                                content = resp.content.decode('utf-8')
                            except UnicodeDecodeError:
                                content = resp.content.decode('latin1')
                        else:
                            content = f"[Failed to download: HTTP {resp.status_code}]"
                    except Exception as e:
                        content = f"[Error downloading content: {str(e)}]"

                    # For some types, try to extract text if possible
                    if file_ext in ['doc', 'docx']:
                        try:
                            import io
                            if file_ext == 'docx':
                                try:
                                    from docx import Document as DocxDocument
                                    docx_file = io.BytesIO(resp.content)
                                    doc = DocxDocument(docx_file)
                                    paragraphs = [p.text for p in doc.paragraphs]
                                    content = '\n'.join(paragraphs)
                                except Exception as e:
                                    content = f"[Error extracting docx: {str(e)}]"
                            elif file_ext == 'doc':
                                try:
                                    content = _extract_legacy_doc(resp.content)
                                except Exception as e:
                                    content = f"[Error extracting doc: {str(e)}]"
                        except ImportError:
                            content = "[python-docx not installed for docx extraction]"
                    elif file_ext in ['csv']:
                        try:
                            import io
                            import csv
                            csv_file = io.StringIO(content)
                            reader = csv.reader(csv_file)
                            content = '\n'.join([', '.join(row) for row in reader])
                        except Exception as e:
                            content = f"[Error extracting csv: {str(e)}]"
                    elif file_ext in ['xls', 'xlsx']:
                        try:
                            import io
                            import pandas as pd
                            excel_file = io.BytesIO(resp.content)
                            df = pd.read_excel(excel_file, sheet_name=None)
                            content = ''
                            for sheet, data in df.items():
                                content += f"\n--- Sheet: {sheet} ---\n"
                                content += data.to_csv(index=False)
                        except Exception as e:
                            content = f"[Error extracting xls/xlsx: {str(e)}]"
                    elif file_ext in ['svg'] or media_type == 'image/svg+xml':
                        # SVG is XML, so just return as text
                        pass
                    elif file_ext in ['html', 'htm'] or media_type in ['text/html', 'application/html']:
                        try:
                            from bs4 import BeautifulSoup
                            soup = BeautifulSoup(content, 'html.parser')
                            content = soup.get_text(separator=' ', strip=True)
                        except Exception as e:
                            content = f"[Error extracting html: {str(e)}]"

                    # Truncate content if longer than max_content_length
                    if content and isinstance(content, str) and len(content) > max_content_length:
                        content = content[:max_content_length] + f"\n...[truncated, showing first {max_content_length} characters]"

                    # No LLM analysis for these types
                    results.append({
                        'metadata': metadata,
                        'comments': comments,
                        'content': content,
                        'llm_analysis': llm_analysis
                    })
                    continue
                # --- End: Raw content for xml, json, markdown, txt ---

                # Download content for supported types
                if media_type.startswith('image/') or media_type == 'application/pdf' or media_type.startswith('application/vnd.jgraph.mxfile'):
                    if media_type == 'application/pdf':
                        try:
                            from pdf2image import convert_from_bytes
                        except ImportError:
                            logger.warning("pdf2image is not installed. Please install it to process PDF attachments.")
                            llm_analysis = '[pdf2image not installed]'
                            image_data = None
                        else:
                            image_data = self._download_image(download_url)
                            if image_data:
                                try:
                                    pdf_images = convert_from_bytes(image_data)
                                    llm_analysis = []
                                    for idx, img in enumerate(pdf_images):
                                        from io import BytesIO
                                        img_buffer = BytesIO()
                                        img.save(img_buffer, format='PNG')
                                        img_buffer.seek(0)
                                        page_context = f"Attachment: {title} (type: {media_type}, page {idx+1})"
                                        page_analysis = self._process_image_with_llm(img_buffer.getvalue(), f"{title} (page {idx+1})", page_context, custom_prompt)
                                        llm_analysis.append(page_analysis)
                                    llm_analysis = '\n'.join(llm_analysis)
                                except Exception as e:
                                    logger.error(f"Failed to process PDF pages: {str(e)}")
                                    llm_analysis = f"[Error processing PDF: {str(e)}]"
                            else:
                                content = None
                                llm_analysis = None
                    elif media_type.startswith('application/vnd.jgraph.mxfile'):
                        # Handle drawio (mxfile): base64 decode & decompress, then run LLM
                        image_data = self._download_image(download_url)
                        if image_data:
                            try:
                                import xml.etree.ElementTree as ET
                                import base64
                                import zlib
                                xml_str = image_data.decode("utf-8")
                                root = ET.fromstring(xml_str)
                                diagram_node = root.find("diagram")
                                if diagram_node is not None and diagram_node.text:
                                    diagram_base64 = diagram_node.text
                                else:
                                    diagram_base64 = None

                                compressed = base64.b64decode(diagram_base64)
                                xml_bytes = zlib.decompress(compressed, -15)
                                xml_string = xml_bytes.decode('utf-8')

                                # Use LLM to analyze the diagram XML string as text
                                context_text = f"Attachment: {title} (type: {media_type})\nDrawio XML Content: {xml_string[:2000]}"  # Limit context for LLM
                                llm_analysis = self._process_image_with_llm(b"", title, context_text, custom_prompt)  # Pass empty image, just analyze text
                            except Exception as e:
                                logger.error(f"Failed to convert drawio to image: {str(e)}")
                                llm_analysis = f"[Error processing drawio: {str(e)}]"
                        else:
                            content = None
                            llm_analysis = None
                    else:
                        image_data = self._download_image(download_url)
                        if image_data:
                            context_text = f"Attachment: {title} (type: {media_type})"
                            llm_analysis = self._process_image_with_llm(image_data, title, context_text, custom_prompt)

                if llm_analysis and isinstance(llm_analysis, str) and len(llm_analysis) > max_content_length:
                    llm_analysis = llm_analysis[:max_content_length] + f"\n...[truncated, showing first {max_content_length} characters]"

                results.append({
                    'metadata': metadata,
                    'comments': comments,
                    'content': content,
                    'llm_analysis': llm_analysis
                })
            results.extend({'notice': notice} for notice in notices)
            return results
        except Exception as e:
            logger.error(f"Error retrieving attachments for page {page_id}: {str(e)}")
            return f"Error retrieving attachments: {str(e)}"

    def _upload_file_from_artifact(self, page_id: str, filepath: str, filename: str = None) -> Dict[str, Any]:
        """Download file from artifact storage and upload to Confluence page."""
        try:
            # Download file from artifact storage using filepath
            if not self.elitea:
                raise ToolException("EliteA client is not initialized. Cannot download artifact.")

            artifact_client = self.elitea.artifact('__temp__')
            file_bytes, artifact_filename = artifact_client.get_raw_content_by_filepath(filepath)
            
            # Use provided filename or fallback to artifact filename
            filename = filename or artifact_filename

            if not file_bytes:
                raise ToolException(f"Failed to download artifact from {filepath}")

            # Detect MIME type
            try:
                import filetype
                kind = filetype.guess(file_bytes)
                mime_type = kind.mime if kind else 'application/octet-stream'
            except Exception:
                # Fallback to basic detection from extension
                mime_type = 'application/octet-stream'
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    mime_type = 'image/jpeg' if filename.lower().endswith(('.jpg', '.jpeg')) else 'image/png'
                elif filename.lower().endswith('.gif'):
                    mime_type = 'image/gif'
                elif filename.lower().endswith('.pdf'):
                    mime_type = 'application/pdf'
            
            # Upload to Confluence as attachment
            file_io = BytesIO(file_bytes)
            file_io.name = filename
            
            try:
                # Use attach_content for BytesIO upload
                attachment_response = self.client.attach_content(
                    content=file_io,
                    name=filename,
                    content_type=mime_type,
                    page_id=page_id
                )
            except (HTTPError, ApiError) as e:
                error_details = self._extract_http_error_details(e)
                raise ToolException(
                    f"Failed to upload attachment '{filename}' to page {page_id}: {error_details}"
                )
            except Exception as e:
                raise ToolException(f"Failed to upload attachment '{filename}' to page {page_id}: {str(e)}")
            
            # Extract attachment info from response
            # The attach_content response contains all necessary attachment metadata
            uploaded_filename = attachment_response.get('title', filename)
            download_link = attachment_response.get('_links', {}).get('download', '')
            download_url = self.base_url.rstrip('/') + download_link if download_link else ''
            
            return {
                'filename': uploaded_filename,
                'mime_type': mime_type,
                'size': len(file_bytes),
                'download_url': download_url
            }
        except ToolException:
            raise
        except Exception as e:
            stacktrace = format_exc()
            logger.error(f"Error uploading file from artifact: {stacktrace}")
            raise ToolException(f"Failed to upload file from artifact: {str(e)}")

    def _extract_http_error_details(self, error: Exception) -> str:
        """Extract detailed error info from HTTP/API exceptions."""
        parts = [str(error)]
        response = getattr(error, 'response', None)
        if response is None:
            # ApiError stores the original exception in .reason
            reason = getattr(error, 'reason', None)
            if reason is not None:
                response = getattr(reason, 'response', None)
        if response is not None:
            status = getattr(response, 'status_code', None)
            reason_text = getattr(response, 'reason', '')
            if status:
                parts.append(f"HTTP {status} {reason_text}".strip())
            try:
                body = response.text
                if body:
                    parts.append(f"Response: {body[:1000]}")
            except Exception:
                pass
        return " | ".join(parts)

    def _build_page_url(self, webui_path: str) -> str:
        """Build correct page URL for both cloud and self-hosted Confluence instances.

        Handles cases where base_url may already contain /wiki path to prevent duplication.
        Examples:
        - base_url: https://example.atlassian.net, webui_path: /spaces/... -> https://example.atlassian.net/wiki/spaces/...
        - base_url: https://example.atlassian.net/wiki, webui_path: /spaces/... -> https://example.atlassian.net/wiki/spaces/...
        - base_url: https://example.com/confluence, webui_path: /spaces/... -> https://example.com/confluence/spaces/...
        """
        # Normalize base URL to prevent /wiki duplication
        normalized_base_url = self.base_url.rstrip('/')

        # For Atlassian Cloud instances, ensure /wiki prefix is present exactly once
        if self.cloud:
            # Check if base_url already ends with /wiki
            if normalized_base_url.endswith('/wiki'):
                # Base URL already has /wiki, don't add it again
                # Just ensure webui_path doesn't start with /wiki/ to avoid triple wiki
                if webui_path.startswith('/wiki/'):
                    webui_path = webui_path[5:]  # Remove /wiki prefix from path
            else:
                # Base URL doesn't have /wiki, add it to the webui_path if not present
                if not webui_path.startswith('/wiki/'):
                    webui_path = '/wiki' + webui_path

        return normalized_base_url + webui_path

    def _get_confluence_image_markup(self, filename: str, caption: Optional[str] = None) -> str:
        """Generate Confluence storage format for inline image with optional visible caption."""
        caption_markup = f'<ac:caption><p>{caption}</p></ac:caption>' if caption else ''
        return f'<ac:image><ri:attachment ri:filename="{filename}"/>{caption_markup}</ac:image>'

    def _get_confluence_file_link(self, filename: str) -> str:
        """Generate Confluence storage format for file attachment link."""
        return f'<ac:link><ri:attachment ri:filename="{filename}"/></ac:link>'

    @tool_group('write')
    def add_file_to_page(
        self,
        page_id: str,
        filepath: str,
        filename: Optional[str] = None,
        caption: Optional[str] = None,
        position: Literal["append", "prepend"] = "append"
    ) -> str:
        """Upload file from artifact and add to Confluence page content. Images display inline with optional visible caption, other files as attachment links."""
        try:
            self._assert_page_in_space(page_id)
            # Upload file to Confluence
            upload_info = self._upload_file_from_artifact(page_id, filepath, filename)
            uploaded_filename = upload_info['filename']
            mime_type = upload_info['mime_type']
            
            # Create appropriate markup based on file type
            if mime_type.startswith('image/') or mime_type.startswith('video/'):
                file_markup = self._get_confluence_image_markup(uploaded_filename, caption)
            else:
                file_markup = self._get_confluence_file_link(uploaded_filename)
            
            # Retry page update to handle version conflicts (StaleStateException)
            # caused by the attachment upload modifying the page's HIBERNATEVERSION
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    # Re-fetch page content on each attempt to get the latest version
                    page = self.client.get_page_by_id(page_id, expand='body.storage,version')
                    current_body = page.get('body', {}).get('storage', {}).get('value', '')

                    # Add the file markup to page content
                    if position == "prepend":
                        new_body = f"{file_markup}<p></p>{current_body}"
                    else:
                        new_body = f"{current_body}<p></p>{file_markup}"

                    # Update the page
                    self.client.update_page(
                        page_id=page_id,
                        title=page['title'],
                        body=new_body,
                        parent_id=None,
                        type='page',
                        representation='storage',
                        minor_edit=False,
                        version_comment=f"Added file: {uploaded_filename}",
                        full_width=False
                    )
                    break  # Success
                except HTTPError as e:
                    status = getattr(e.response, 'status_code', None)
                    if status == 409 and attempt < max_retries - 1:
                        logger.warning(
                            "Confluence version conflict on page %s (attempt %d/%d), retrying",
                            page_id, attempt + 1, max_retries
                        )
                        continue
                    raise
            
            # Return success message
            page_url = self._build_page_url(page['_links']['webui'])
            file_type = "image" if mime_type.startswith('image/') else "video" if mime_type.startswith('video/') else "file"
            return (
                f"File '{uploaded_filename}' uploaded and added to page {page_id} as {file_type}. "
                f"View at: {page_url}"
            )
            
        except ToolException:
            raise
        except (HTTPError, ApiError) as e:
            error_details = self._extract_http_error_details(e)
            logger.error(f"Error adding file to page: {format_exc()}")
            raise ToolException(f"Failed to add file to page {page_id}: {error_details}")
        except Exception as e:
            logger.error(f"Error adding file to page: {format_exc()}")
            raise ToolException(f"Failed to add file to page {page_id}: {str(e)}")

    def _index_tool_params(self):
        """Return the parameters for indexing data."""
        return {
            "chunking_tool": (Literal['text', ''], Field(description="Name of chunking tool", default='text')),
            "content_format": (Literal['view', 'storage', 'export_view', 'editor', 'anonymous'],
                            Field(description="The format of the content to be retrieved.", default='view')),
            "space_key": (Optional[str], Field(
                description="Optional. Limit this index to a Confluence space using its space key. Leave empty to "
                            "use the toolkit's scope. If the toolkit has no space restriction, all spaces accessible "
                            "to the configured Confluence account are eligible. This filter is combined with Page "
                            "IDs, Label, and CQL and cannot override a toolkit-level restriction.",
                default=None)),
            "page_ids": (Optional[List[str]], Field(description="List of page IDs to retrieve.", default=None)),
            "label": (Optional[str], Field(description="Label to filter pages.", default=None)),
            "cql": (Optional[str], Field(description="CQL query to filter pages.", default=None)),
            "limit": (Optional[int], Field(description="Limit the number of results.", default=10, gt=0)),
            "max_pages": (Optional[int], Field(description="Maximum number of pages to retrieve.", default=1000, gt=0)),
            "include_restricted_content": (Optional[bool], Field(description="Include restricted content.", default=False)),
            "include_archived_content": (Optional[bool], Field(description="Include archived content.", default=False)),
            "include_attachments": (Optional[bool], Field(description="Include attachments.", default=False)),
            'include_extensions': (Optional[List[str]], Field(
                description='List of file extensions to include when processing attachments: i.e. `["*.png", "*.jpg"]`. '
                            "If empty, all files will be processed (except skip_extensions).",
                default=[])),
            'skip_extensions': (Optional[List[str]], Field(
                description='List of file extensions to skip when processing attachments: i.e. `["*.png", "*.jpg"]`',
                default=[])),
            "include_comments": (Optional[bool], Field(description="Include comments.", default=False)),
            "include_labels": (Optional[bool], Field(description="Include labels.", default=False)),
            "ocr_languages": (Optional[str], Field(description="OCR languages for processing attachments.", default='eng')),
            "keep_markdown_format": (Optional[bool], Field(description="Keep the markdown format.", default=True)),
            "keep_newlines": (Optional[bool], Field(description="Keep newlines in the content.", default=True)),
            "bins_with_llm": (Optional[bool], Field(description="Use LLM for processing binary files.", default=False)),
        }

    def _build_generic_tool_description(self) -> str:
        """Return the description for execute_generic_confluence with the active API version.

        The LLM uses this description to compose ``relative_url`` paths, so the
        endpoint base must be accurate for whichever API version the toolkit is
        configured for.
        """
        api_version = str(getattr(self, 'api_version', '1') or '1')
        if api_version == '2':
            endpoint_base = '/api/v2'
            example_path = '/api/v2/pages'
            version_note = (
                "Confluence Cloud REST API v2. Request bodies use "
                "{\"representation\": ..., \"value\": ...} for page content "
                "and require numeric spaceId/parentId (not space key)."
            )
        else:
            endpoint_base = '/rest/api'
            example_path = '/rest/api/content'
            version_note = (
                "Confluence REST API v1 (legacy). Use space.key in request "
                "bodies and the body wrapper {\"<representation>\": "
                "{\"value\": ...}}."
            )

        base_doc = (self.execute_generic_confluence.__doc__ or '').strip()
        if self.space:
            base_doc += (f"\nUnavailable: the toolkit is restricted to space '{self.space}'; "
                         f"use the dedicated Confluence tools.")
        return (
            f"{base_doc}\n\n"
            f"Active API version: v{api_version} (base path: {endpoint_base}).\n"
            f"{version_note}\n"
            f"`relative_url` MUST start with this base path (e.g. {example_path})."
        )

    @with_tool_groups
    @extend_with_parent_available_tools
    def get_available_tools(self):
        return [
            {
                "name": "create_page",
                "ref": self.create_page,
                "description": self.create_page.__doc__,
                "args_schema": createPage,
            },
            {
                "name": "create_pages",
                "ref": self.create_pages,
                "description": self.create_pages.__doc__,
                "args_schema": createPages,
            },
            {
                "name": "delete_page",
                "ref": self.delete_page,
                "description": self.delete_page.__doc__,
                "args_schema": deletePage,
            },
            {
                "name": "update_page_by_id",
                "ref": self.update_page_by_id,
                "description": self.update_page_by_id.__doc__,
                "args_schema": updatePageById,
            },
            {
                "name": "update_page_by_title",
                "ref": self.update_page_by_title,
                "description": self.update_page_by_title.__doc__,
                "args_schema": updatePageByTitle,
            },
            {
                "name": "update_pages",
                "ref": self.update_pages,
                "description": self.update_pages.__doc__,
                "args_schema": updatePages,
            },
            {
                "name": "update_labels",
                "ref": self.update_labels,
                "description": self.update_labels.__doc__,
                "args_schema": updateLabels,
            },
            {
                "name": "get_page_tree",
                "ref": self.get_page_tree,
                "description": self.get_page_tree.__doc__,
                "args_schema": getPageTree,
            },
            # {
            #     "name": "page_exists",
            #     "ref": self.page_exists,
            #     "description": self.page_exists.__doc__,
            #     "args_schema": pageExists,
            # },
            {
                "name": "get_pages_with_label",
                "ref": self.get_pages_with_label,
                "description": self.get_pages_with_label.__doc__,
                "args_schema": getPagesWithLabel,
            },
            {
                "name": "list_pages_with_label",
                "ref": self.list_pages_with_label,
                "description": self.list_pages_with_label.__doc__,
                "args_schema": getPagesWithLabel,
            },
            {
                "name": "read_page_by_id",
                "ref": self.read_page_by_id,
                "description": self.read_page_by_id.__doc__,
                "args_schema": pageId,
            },
            {
                "name": "search_pages",
                "ref": self.search_pages,
                "description": self.search_pages.__doc__,
                "args_schema": searchPages,
            },
            {
                "name": "search_by_title",
                "ref": self.search_by_title,
                "description": self.search_by_title.__doc__,
                "args_schema": searchPages,
            },
            {
                "name": "site_search",
                "ref": self.site_search,
                "description": self.site_search.__doc__,
                "args_schema": siteSearch,
            },
            {
                "name": "get_page_with_image_descriptions",
                "ref": self.get_page_with_image_descriptions,
                "description": self.get_page_with_image_descriptions.__doc__,
                "args_schema": GetPageWithImageDescriptions,
            },
            {
                "name": "execute_generic_confluence",
                "description": self._build_generic_tool_description(),
                "args_schema": сonfluenceInput,
                "ref": self.execute_generic_confluence,
            },
            {
                "name": "get_page_id_by_title",
                "ref": self.get_page_id_by_title,
                "description": self.get_page_id_by_title.__doc__,
                "args_schema": getPageIdByTitleInput,
            },
            {
                "name": "get_page_attachments",
                "ref": self.get_page_attachments,
                "description": self.get_page_attachments.__doc__,
                "args_schema": GetPageAttachmentsInput,
            },
            {
                "name": "add_file_to_page",
                "ref": self.add_file_to_page,
                "description": self.add_file_to_page.__doc__,
                "args_schema": AddFileToPage,
            }
        ]
