"""SharePoint toolkit facade.

Authentication precedence (evaluated in order):
1. ``token`` **+** ``scopes``  → :class:`~graph_wrapper.SharepointGraphWrapper`
   (delegated Graph API access — user-context token obtained via Azure AD OAuth)
2. ``client_id`` + ``client_secret``  → :class:`~rest_wrapper.SharepointRestWrapper`
   (app-credentials / ACS flow via office365-rest-python-client)
3. ``token`` only  → :class:`~rest_wrapper.SharepointRestWrapper`
   (plain bearer token, no Graph scopes, existing behaviour preserved)
"""
import hashlib
import io
import logging
import os
import posixpath
import re
import threading
import time
from functools import partial
from urllib.parse import quote, unquote, urlparse
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Literal, Optional, Generator, List, Any

from langchain_core.documents import Document
from langchain_core.tools import ToolException
from pydantic import Field, PrivateAttr, create_model, model_validator, SecretStr

from . import document_links, library_links
from .base_wrapper import BaseSharepointWrapper
from .file_filters import matches_extension_filter, normalize_extension_filters
from .graph_wrapper import _GRAPH_BASE, SharepointGraphWrapper
from ...runtime.credential_slots import GovernedCredentialError
from ...runtime.utils.auth_refresh import platform_token_fetcher
from ...runtime.utils.mcp_oauth import McpAuthorizationRequired
from .rest_wrapper import SharepointRestWrapper
from .models import OnenotePageItems
from .site_navigation import SiteNavigation, read_navigation
from .relations import (
    REASON_NOT_FOUND, REFERENCED_BY_KEY, RELATED_DOCS_KEY, Catalog, CatalogEntry, build_relations, candidates_of,
    decode_map, describe_link, encode_map, merge_links, related_of, stored_edges, stored_form,
)
from .related_sections import DEFAULT_SECTION_NAMES, section_links
from .site_pages import (
    DEFAULT_PAGE_LIMIT,
    MAX_PAGE_LIMIT,
    SITE_PAGE_LINK_SOURCE,
    SITE_PAGE_SOURCE,
    SitePagesResult,
    SitePagesSettingError,
    join_linked_from,
    list_site_pages,
    read_settings,
    walk_site_pages,
)
from .site_profiles import (
    PROFILE_KEYS,
    SITE_PROFILE_AUTO,
    STATE_FALLBACK,
    STATE_OFF,
    STATE_OK,
    STATE_PARTIAL,
    TAG_KEY,
    UNASSIGNED,
    ProfileRead,
    SiteProfile,
    Tally,
    build_tree,
    classify,
    file_keys,
    match_profile,
    page_address,
    read_site_profile,
)
from .library_metadata import (
    CATEGORY_MAPPING_HINT, LIBRARY_LISTING_LIMIT, STATUS_AMBIGUOUS, STATUS_OK, JoinCounts, LibraryIndex,
    LibraryMetadataError, LibrarySettings, apply_library_metadata, build_index, category_values,
    has_categories, report_label,
)
from .site_page_tools import SitePageReader, build_page_tool_error
from .list_attachments import READ_WITH, AttachmentReader
from ..non_code_indexer_toolkit import NonCodeIndexerToolkit
from ..utils.file_metadata import RESULT_STATUS_KEY, bound_read_result, describe_requested_range
from .read_guidance import build_excel_over_limit_response
from ...runtime.langchain.document_loaders.EliteAExcelLoader import ExcelReadLimitExceeded
from ...runtime.utils.utils import IndexerKeywords
from ...runtime.utils.trace_limits import estimate_chars
from ...runtime.langchain.constants import DEFAULT_MAX_OUTPUT_CHARS
from ..base_indexer_toolkit import DEPENDENT_DOC_META_KEY, stored_metadata_form
from ..vector_adapters.VectorStoreAdapter import VectorStoreAdapter
from .. import index_change_check
from ..utils.tool_groups import tool_group, with_tool_groups
from ..utils.source_info import join_location, reuse_url, web_base

logger = logging.getLogger(__name__)

# Settings that decide which files an index run covers. A run that covers other files than the
# run before it must not remove rows, because the rows of the earlier scope look absent.
INDEX_SCOPE_KEYS = ('path', 'form_name', 'include_extensions', 'skip_extensions',
                    'library_lists', 'metadata_fields', 'categories', 'limit_files', 'include_onenote')
DEFAULT_LIMIT_FILES = 10000


@dataclass
class _SiteRead:
    """What a run with site pages read before its first file."""

    navigation: SiteNavigation
    walk: SitePagesResult
    # sections of the documents the navigation links to, by drive item id
    document_sections: Dict[str, tuple]


@dataclass
class _ProfileRun:
    """The portal profile of one run on a profile site: its state, what it read and what it tagged."""

    profile: SiteProfile
    state: str = STATE_OFF
    read: Optional[ProfileRead] = None
    tally: Tally = field(default_factory=Tally)
    # casefolded file name -> file name, of every file the run knows: a country version needs its global file
    known_names: Dict[str, str] = field(default_factory=dict)
    # The walk missed a page (or the whole page list): some documents lack their linking pages in this run,
    # so a fallback run compares none of them
    walk_incomplete: bool = False

    def know(self, listings: Iterable[Dict[str, Any]]) -> None:
        for entry in listings:
            name = entry.get('Name')
            if isinstance(name, str):
                self.known_names.setdefault(name.casefold(), name)


def _section_metadata(section: tuple, linked_from) -> Dict[str, str]:
    return {'section_path': section[0], 'section': section[1], 'linked_from': join_linked_from(linked_from)}


MAX_RELATED_SECTION_NAMES = 10
MAX_RELATED_SECTION_NAME_CHARS = 80
# The relation step owns these chunk keys: with site pages on, a library list value stored under
# one of them moves to its `list_` name, as the section keys do.
RELATION_KEYS = (RELATED_DOCS_KEY, REFERENCED_BY_KEY)


def read_related_sections(value: Any) -> tuple:
    """The PDF section names of an index run: the default pair for None, else the checked list.

    A name is trimmed; a repeat that differs only in case is dropped. A value that is no list of
    names, more than 10 names, or a name of 0 or over 80 characters raises before anything is read.
    """
    if value is None:
        return tuple(DEFAULT_SECTION_NAMES)
    if (not isinstance(value, (list, tuple)) or not all(isinstance(name, str) for name in value)
            or len(value) > MAX_RELATED_SECTION_NAMES):
        raise SitePagesSettingError(
            f"related_sections must be a list of at most {MAX_RELATED_SECTION_NAMES} section names.")
    names: Dict[str, str] = {}
    for raw in value:
        name = raw.strip()
        if not 1 <= len(name) <= MAX_RELATED_SECTION_NAME_CHARS:
            raise SitePagesSettingError(
                f"Each related_sections name must have 1 to {MAX_RELATED_SECTION_NAME_CHARS} characters.")
        names.setdefault(name.casefold(), name)
    return tuple(names.values())


def _related_sections_signature(names: tuple) -> str:
    """A short value that changes with the set of names; the order and the case do not count."""
    return hashlib.sha256("\n".join(sorted(name.casefold() for name in names)).encode("utf-8")).hexdigest()[:12]


def _is_default_sections(names: tuple) -> bool:
    return _related_sections_signature(names) == _related_sections_signature(DEFAULT_SECTION_NAMES)


def _is_pdf_file(metadata: Dict[str, Any]) -> bool:
    return (metadata.get('source_type') != SITE_PAGE_SOURCE
            and str(metadata.get('Name') or '').lower().endswith('.pdf'))


@dataclass
class _RelationRun:
    """What one index run with site pages knows about the links between its documents.

    The wrapper holds one per run and the loader replaces it, so no link of one run reaches the next.
    """

    names: tuple
    signature: str
    # False when the sign-in cannot read pages: the run records no map, so the last one stays, and stamps nothing
    active: bool = False
    entries: Dict[str, CatalogEntry] = field(default_factory=dict)
    list_values: Dict[str, list] = field(default_factory=dict)
    pdf_ids: set = field(default_factory=set)
    # PDFs downloaded in this run: the links of their section, written by the worker threads
    pdf_links: Dict[str, list] = field(default_factory=dict)
    pdf_unreadable: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    page_edges: set = field(default_factory=set)
    # (page name, URL, text) of the page links that point at no file or page of the site
    unresolved: list = field(default_factory=list)
    index_name: Optional[str] = None
    # The links and PDF links the last good run recorded; read once, when the first unchanged PDF, the join
    # or the stamp step needs them
    previous_pdf_links: Optional[Dict[str, list]] = None
    previous_edges: Dict[str, list] = field(default_factory=dict)
    # Page ids: the pages this run read, split by whether the walk followed every link of the page.
    # A page read in full is the authority for its own links; a partial page keeps its stored ones
    full_page_ids: set = field(default_factory=set)
    partial_page_ids: set = field(default_factory=set)
    # The PDF links of the join (this run's reads, else the last map's), kept for the map the stamp step records
    joined_pdf_links: Dict[str, list] = field(default_factory=dict)
    related: Optional[Dict[str, list]] = None
    referenced: Optional[Dict[str, list]] = None
    encoded: Optional[Dict[str, Any]] = None


# ------------------------------------------------------------------ #
#  Read-safety: block executable / binary files (read_document only)  #
# ------------------------------------------------------------------ #
# read_document can target any file on the drive. Executable and
# compiled-binary files are never parseable as documents and carry
# needless risk, so they are refused up-front (before download) with the
# standard unsupported-file-type message. This is a deny-list of true
# binaries only — it intentionally does NOT include script/code
# extensions (e.g. .sh, .bat, .ps1) that are legitimately readable as
# text/code today. Scoped to this tool; no shared pipeline changes.
_UNSUPPORTED_FILE_TYPE_MESSAGE = (
    "Not supported type of files entered. "
    "Supported types are TXT, DOCX, PDF, PPTX, XLSX and XLS only."
)
BLOCKED_BINARY_EXTENSIONS = frozenset({
    # Windows executables / libraries
    ".exe", ".dll", ".com", ".scr", ".cpl", ".sys", ".drv", ".msi", ".msix",
    # Unix / macOS executables, libraries, installers, disk images
    ".bin", ".so", ".dylib", ".o", ".a", ".lib", ".obj", ".elf", ".out",
    ".app", ".dmg", ".pkg", ".deb", ".rpm", ".apk", ".run",
    # Compiled bytecode
    ".class", ".pyc", ".pyo",
})


def _reject_if_executable(path: str) -> None:
    """Raise ToolException when *path* points at an executable/binary file.

    Guards read_document/read_file before any network download so blocked
    files never reach the backend.
    """
    ext = os.path.splitext(path or "")[1].lower()
    if ext in BLOCKED_BINARY_EXTENSIONS:
        raise ToolException(_UNSUPPORTED_FILE_TYPE_MESSAGE)


# ------------------------------------------------------------------ #
#  Pydantic tool-input schemas (unchanged)                            #
# ------------------------------------------------------------------ #

NoInput = create_model("NoInput")

ReadList = create_model(
    "ReadList",
    list_title=(str, Field(description="Name of a Sharepoint list to be read.")),
    limit=(Optional[int], Field(
        description="Limit (maximum number) of list items to be returned",
        default=1000, gt=0))
)

GetListItemAttachments = create_model(
    "GetListItemAttachments",
    list_title=(str, Field(description="Name of the SharePoint list, as for read_list.")),
    item_id=(Optional[int], Field(default=None, ge=1,
        description="Id of one list item. Omit it to list the attachments of every item in the list.")),
    limit=(Optional[int], Field(default=200, ge=1, le=200,
        description="The most items with attachments returned when item_id is omitted.")),
    after_item_id=(Optional[int], Field(default=None, ge=1,
        description="Continue a listing after this item id: pass next_after_id of the previous answer.")),
)

ReadListItemAttachment = create_model(
    "ReadListItemAttachment",
    list_title=(str, Field(description="Name of the SharePoint list, as for read_list.")),
    item_id=(int, Field(ge=1, description="Id of the list item that holds the attachment.")),
    file_name=(str, Field(description="Name of the attachment, as get_list_item_attachments returns it.")),
    is_capture_image=(Optional[bool], Field(default=False,
        description="Determines is pictures in the attachment should be recognized.")),
    start_line=(Optional[int], Field(default=None, ge=1,
        description="Starting line number (1-indexed, inclusive) for a partial read")),
    end_line=(Optional[int], Field(default=None, ge=1,
        description="Ending line number (1-indexed, inclusive) for a partial read")),
)

ListLibraryCategories = create_model(
    "ListLibraryCategories",
    library_lists=(List[str], Field(
        description="Names of the library lists (usually the document libraries) to read.")),
    metadata_fields=(Optional[List[str]], Field(
        description="Optional field mapping, as for index_data, e.g. `[\"*\", \"area=category\"]`.",
        default=[])),
)

GetRelatedDocuments = create_model(
    "GetRelatedDocuments",
    index_name=(str, Field(description="Name of an index built with Include site pages on.")),
    document=(str, Field(
        description="The document to start from: its item id, its URL (as stored with the document) "
                    "or its file name.")),
    depth=(int, Field(
        description="1 returns the documents linked directly, 2 also the documents linked from those.",
        default=1)),
)

GetFiles = create_model(
    "GetFiles",
    folder_name=(Optional[str], Field(
        description="Subfolder path to get list of files. When used alone, the document "
                    "library is resolved from the first path segment. When used together "
                    "with form_name, this is treated as a subfolder path relative to the "
                    "library identified by form_name (i.e. form_name pins the library, "
                    "folder_name navigates within it).", default=None)),
    form_name=(Optional[str], Field(
        description="Form (Document Library) name to filter files. "
                    "If specified, only files from this form will be returned. "
                    "Example: 'siblingdir' or 'SharedDocuments'.", default=None)),
    limit_files=(Optional[int], Field(
        description="Limit (maximum number) of files to be returned."
                    "Can be called with synonyms, such as First, Top, etc., "
                    "or can be reflected just by a number for example 'Top 10 files'. "
                    "Use default value if not specified in a query WITH NO EXTRA "
                    "CONFIRMATION FROM A USER", default=100, gt=0)),
    include_extensions=(Optional[List[str]], Field(
        description="If provided, only files whose name matches one of these extension, "
                    "filename, or glob-style patterns are returned. Accepts forms like "
                    "'pdf', '.pdf', '*.pdf', or 'report.pdf'; matched case-insensitively. "
                    "Example: ['pdf', '*.docx'] or ['report.pdf'].",
        default=None)),
    skip_extensions=(Optional[List[str]], Field(
        description="If provided, files whose name matches any of these extension, "
                    "filename, or glob-style patterns are excluded. Accepts forms like "
                    "'png', '.jpg', '*.tmp', or 'testdata.csv'; matched case-insensitively. "
                    "Example: ['png', '*.jpg'] or ['testdata.csv'].",
        default=None)),
    library_lists=(list[str] | None, Field(
        description="Names of the library lists (usually the document libraries) whose list "
                    "columns are added to each returned file, e.g. ['Shared Documents']. "
                    "Without it, files carry no list columns. Blank names are an error.",
        default=None)),
    metadata_fields=(list[str] | None, Field(
        description="Optional field mapping, as for index_data, e.g. `[\"_Category=category\"]`. "
                    "Empty: every simple list column is added under its readable snake_case name. "
                    "Needs library_lists: setting it alone is an error.",
        default=[])),
)

GetDocumentLinks = create_model(
    "GetDocumentLinks",
    paths=(List[str], Field(description="1 to 20 file paths: the Path values of get_files_list",
                            min_length=1, max_length=20)),
)

GetLibraryLinks = create_model(
    "GetLibraryLinks",
    folder_name=(Optional[str], Field(
        default=None, description="As for get_files_list: take .url files from this folder only")),
    form_name=(Optional[str], Field(
        default=None, description="As for get_files_list: take .url files from this document library only")),
)

ReadDocument = create_model(
    "ReadDocument",
    path=(str, Field(
        description=(
            "Path of the document to read. Accepts either a full server-relative "
            "path including the document-library name "
            "(e.g. '/sites/SiteName/.../file.docx' or "
            "'/teams/TeamName/.../file.docx'), or a path relative to a "
            "library (e.g. 'folder/file.docx'). The document-library segment is "
            "resolved automatically to the correct drive. If a relative path is "
            "given, the file is looked up under 'Shared Documents' and other "
            "(including private) libraries."
        ))),
    is_capture_image=(Optional[bool], Field(
        description="Determines is pictures in the document should be recognized.",
        default=False)),
    page_number=(Optional[int], Field(
        description="Specifies which page to read. "
                    "If it is None, then full document will be read.",
        default=None)),
    sheet_name=(Optional[str], Field(
        description="Specifies which sheet to read. "
                    "If it is None, then full document will be read.",
        default=None)),
    start_line=(Optional[int], Field(default=None, ge=1,
        description="Starting line number (1-indexed, inclusive) for a partial read")),
    end_line=(Optional[int], Field(default=None, ge=1,
        description="Ending line number (1-indexed, inclusive) for a partial read")),
)

ReadFromSharingLink = create_model(
    "ReadFromSharingLink",
    sharing_url=(str, Field(
        description="SharePoint or OneDrive sharing link URL. "
                    "Accepts personal OneDrive links (company-my.sharepoint.com/:x:/...) "
                    "and SharePoint site sharing links (company.sharepoint.com/:x:/s/...). "
                    "The link must be shared as 'Anyone with the link' or with your account.")),
    is_capture_image=(Optional[bool], Field(
        description="Determines is pictures in the document should be recognized.",
        default=False)
    ),
    start_line=(Optional[int], Field(default=None, ge=1,
        description="Starting line number (1-indexed, inclusive) for a partial read. "
                    "Omit to read from the beginning.")),
    end_line=(Optional[int], Field(default=None, ge=1,
        description="Ending line number (1-indexed, inclusive) for a partial read. "
                    "Omit to read to the end.")),
)

ReadFromUrl = create_model(
    "ReadFromUrl",
    url=(str, Field(
        description="Full URL of a single SharePoint or OneDrive file, as copied from the "
                    "browser address bar or shared with you. Accepts direct file URLs "
                    "(company.sharepoint.com/sites/Site/Shared Documents/report.pdf), "
                    "library viewer URLs (.../Forms/AllItems.aspx?id=...), Office for the web "
                    "URLs (.../_layouts/15/Doc.aspx?sourcedoc={...}) and sharing links "
                    "(company.sharepoint.com/:x:/s/...).")),
    is_capture_image=(Optional[bool], Field(
        description="Determines is pictures in the document should be recognized.",
        default=False)
    ),
    start_line=(Optional[int], Field(default=None, ge=1,
        description="Starting line number (1-indexed, inclusive) for a partial read. "
                    "Omit to read from the beginning.")),
    end_line=(Optional[int], Field(default=None, ge=1,
        description="Ending line number (1-indexed, inclusive) for a partial read. "
                    "Omit to read to the end.")),
)

UploadFile = create_model(
    "UploadFile",
    folder_path=(str, Field(
        description=(
            "Server-relative folder path for upload, including the document-library name. "
            "Accepted formats:\n"
            "  - Site default library: '/sites/MySite/Shared Documents/folder'\n"
            "  - Team default library: '/teams/MyTeam/Shared Documents/folder'\n"
            "  - Site non-default library: '/sites/MySite/EliteA_test/folder'\n"
            "  - Team non-default library: '/teams/MyTeam/PrivateDocs/folder'\n"
            "The document-library segment (e.g. 'Shared Documents', 'EliteA_test') is "
            "resolved automatically to the correct drive."
        )
    )),
    filepath=(Optional[str], Field(
        description="File path in format /{bucket}/{filename} from artifact storage. "
                    "Either filepath or filedata must be provided.", default=None)),
    filedata=(Optional[str], Field(
        description="String content to upload as a file. "
                    "Either filepath or filedata must be provided.", default=None)),
    filename=(Optional[str], Field(
        description="Target filename. Required when using filedata, optional when "
                    "using filepath (uses original filename if not specified).",
        default=None)),
    replace=(Optional[bool], Field(
        description="If True, overwrite existing file. "
                    "If False, raise error if file already exists.",
        default=True))
)

MoveFile = create_model(
    "MoveFile",
    source_path=(str, Field(description="Server-relative path of the file, e.g. '/sites/MySite/Shared Documents/a/report.docx'.")),
    target_folder_path=(str, Field(description="Server-relative destination folder in the same library, e.g. '/sites/MySite/Shared Documents/archive'.")),
    new_name=(Optional[str], Field(default=None, description="Optional new file name (rename while moving).")),
    replace=(Optional[bool], Field(default=False, description="Overwrite a same-named file in the target. Default: fail on conflict.")),
)

GraphRequest = create_model(
    "GraphRequest",
    method=(str, Field(description="HTTP method: GET, POST, PATCH, PUT or DELETE.")),
    path=(str, Field(description=(
        "Microsoft Graph v1.0 path on this toolkit's site, e.g. '/drives/{drive_id}/items/{item_id}' or "
        "'/sites/{site_id}/lists'. "
        "'{site_id}' and '{drive_id}' are filled in for the toolkit site. "
        "Example move: PATCH '/drives/{drive_id}/items/<item-id>' with body "
        "{\"parentReference\": {\"id\": \"<target-folder-id>\"}}."))),
    params=(Optional[dict], Field(default=None, description="Query parameters, e.g. {'$select': 'id,name'}.")),
    body=(Optional[dict], Field(default=None, description="JSON request body for POST/PATCH/PUT.")),
)

GetSitePages = create_model(
    "GetSitePages",
    news_only=(Optional[bool], Field(default=False,
        description="Only news: news posts and news links (reposts).")),
    title_contains=(Optional[str], Field(default=None, max_length=255,
        description="Only pages whose title or file name contains this text (case-insensitive).")),
    include_drafts=(Optional[bool], Field(default=False,
        description="Also list pages never published. Needs a delegated sign-in that can see them.")),
    limit=(Optional[int], Field(default=25, ge=1, le=200, description="The most pages returned.")),
)

ReadSitePage = create_model(
    "ReadSitePage",
    page=(str, Field(description=(
        "The page to read: its id (from get_site_pages), its file name (e.g. 'Handbook.aspx') or its URL "
        "(full or server-relative) on this toolkit's site."))),
    start_line=(Optional[int], Field(default=None, ge=1,
        description="Starting line number (1-indexed, inclusive) for a partial read")),
    end_line=(Optional[int], Field(default=None, ge=1,
        description="Ending line number (1-indexed, inclusive) for a partial read")),
)

AddAttachmentToListItem = create_model(
    "AddAttachmentToListItem",
    list_title=(str, Field(description="Name of the SharePoint list")),
    item_id=(int, Field(
        description="Internal item ID (not the display ID) to attach file to")),
    filepath=(Optional[str], Field(
        description="File path in format /{bucket}/{filename} from artifact storage. "
                    "Either filepath or filedata must be provided.", default=None)),
    filedata=(Optional[str], Field(
        description="String content to attach as a file. "
                    "Either filepath or filedata must be provided.", default=None)),
    filename=(Optional[str], Field(
        description="Attachment filename. Required when using filedata, optional when "
                    "using filepath (uses original filename if not specified).",
        default=None)),
    replace=(Optional[bool], Field(
        description="If True, delete existing attachment with same name before adding. "
                    "If False, raise error if attachment already exists.",
        default=True))
)

GetListColumns = create_model(
    "GetListColumns",
    list_title=(str, Field(
        description="Title of the SharePoint list to get column metadata for"))
)

CreateListItem = create_model(
    "CreateListItem",
    list_title=(str, Field(
        description="Title of the SharePoint list to create an item in")),
    fields=(dict, Field(
        description="Dictionary of field name -> value pairs. "
                    "Use get_list_columns() first to discover available fields, "
                    "required fields, and valid choice values. "
                    "Title field is typically required. "
                    "For choice fields, value must match one of the allowed choices exactly. "
                    "For dateTime fields, use ISO 8601 format (e.g., '2026-02-01T00:00:00Z')."))
)


# ------------------------------------------------------------------ #
#  OneNote input schemas                                              #
# ------------------------------------------------------------------ #

OnenoteGetNotebooksInput = create_model(
    "OnenoteGetNotebooksInput",
    select=(Optional[List[str]], Field(
        default=None,
        description=(
            "Optional list of fields to include in the response, e.g. ['id', 'displayName']. "
            "Omit (or pass null) to use the default field set. "
            "Pass an empty list [] to omit $select entirely and receive all fields."
        ),
    )),
)

OnenoteGetSectionsInput = create_model(
    "OnenoteGetSectionsInput",
    notebook_id=(str, Field(description="The ID of the notebook to list sections from.")),
    select=(Optional[List[str]], Field(
        default=None,
        description=(
            "Optional list of fields to include in the response, e.g. ['id', 'displayName']. "
            "Omit (or pass null) to use the default field set. "
            "Pass an empty list [] to omit $select entirely and receive all fields."
        ),
    )),
)

OnenoteGetPagesInput = create_model(
    "OnenoteGetPagesInput",
    section_id=(str, Field(description="The ID of the section to list pages from.")),
    limit=(Optional[int], Field(default=100, gt=0, description="Maximum number of pages to return.")),
    select=(Optional[List[str]], Field(
        default=None,
        description=(
            "Optional list of fields to include in the response, e.g. ['id', 'title', 'webUrl']. "
            "Omit (or pass null) to use the default field set. "
            "Pass an empty list [] to omit $select entirely and receive all fields. "
            "Do NOT include 'contentUrl' — it is not selectable and causes a 400 error."
        ),
    )),
)

OnenoteGetPageContentInput = create_model(
    "OnenoteGetPageContentInput",
    page_id=(str, Field(description="The ID of the OneNote page to retrieve raw HTML content for.")),
)

OnenoteReadPageInput = create_model(
    "OnenoteReadPageInput",
    page_id=(str, Field(description="The ID of the OneNote page to read.")),
    capture_images=(Optional[bool], Field(
        default=True,
        description=(
            "If True and an LLM is configured, download embedded images from the page "
            "and include an AI-generated description of each image inline. "
            "Set to False to replace images with a short [image: <alt>] placeholder."
        ),
    )),
    include_attachments=(Optional[bool], Field(
        default=True,
        description=(
            "If True, include attachment entries in the output (download URL + optional content). "
            "For onenote_read_page this also appends an 'Attachments' section at the end."
        ),
    )),
    read_attachment_content=(Optional[bool], Field(
        default=False,
        description=(
            "If True, download each attached file and parse its content inline "
            "(e.g. PDF text, DOCX text, image descriptions). "
            "Has no effect when include_attachments=False. "
            "Image-type attachments additionally require an LLM to be configured."
        ),
    )),
)

OnenoteReadPageItemsInput = create_model(
    "OnenoteReadPageItemsInput",
    page_id=(str, Field(description="The ID of the OneNote page to read.")),
    capture_images=(Optional[bool], Field(
        default=True,
        description=(
            "If True and an LLM is configured, download embedded images and include "
            "AI-generated descriptions in the returned items. "
            "Set to False to use a [image: <alt>] placeholder instead."
        ),
    )),
    include_attachments=(Optional[bool], Field(
        default=True,
        description=(
            "If True, include attachment items in the returned list with their download URLs."
        ),
    )),
    read_attachment_content=(Optional[bool], Field(
        default=False,
        description=(
            "If True, download and parse each attachment's content inline. "
            "Has no effect when include_attachments=False."
        ),
    )),
)

OnenoteCreateNotebookInput = create_model(
    "OnenoteCreateNotebookInput",
    display_name=(str, Field(description="Display name for the new notebook.")),
)

OnenoteCreateSectionInput = create_model(
    "OnenoteCreateSectionInput",
    notebook_id=(str, Field(description="The ID of the notebook to create the section in.")),
    display_name=(str, Field(description="Display name for the new section.")),
)

OnenoteCreatePageInput = create_model(
    "OnenoteCreatePageInput",
    section_id=(str, Field(description="The ID of the section to create the page in.")),
    html_content=(str, Field(
        description=(
            "Full HTML document for the page. Must include a <title> tag. "
            "Example: '<!DOCTYPE html><html><head><title>My Page</title></head>"
            "<body><p>Hello World</p></body></html>'"
        )
    )),
)

OnenoteUpdatePageInput = create_model(
    "OnenoteUpdatePageInput",
    page_id=(str, Field(description="The ID of the OneNote page to update.")),
    patch_commands=(List[dict], Field(
        description=(
            "List of OneNote PATCH command objects. Each must have: "
            "'target' (e.g. 'body', or a CSS selector such as '#div-id'), "
            "'action' ('append', 'prepend', 'replace', 'insert', or 'delete'), "
            "'content' (HTML string — not needed for 'delete'), "
            "'position' (optional: 'after' or 'before', used with 'insert'). "
            'Example: [{"target": "body", "action": "append", '
            '"content": "<p>New paragraph</p>"}]'
        )
    )),
)

OnenoteReplacePageContentInput = create_model(
    "OnenoteReplacePageContentInput",
    page_id=(str, Field(description="The ID of the OneNote page whose body will be replaced.")),
    html_content=(str, Field(
        description="New HTML content to set as the entire page body. Plain HTML fragment (no <html>/<head> wrapper needed)."
    )),
)

OnenoteDeletePageInput = create_model(
    "OnenoteDeletePageInput",
    page_id=(str, Field(description="The ID of the OneNote page to delete.")),
)


OnenoteListAttachmentsInput = create_model(
    "OnenoteListAttachmentsInput",
    page_id=(str, Field(description="The ID of the OneNote page whose file attachments should be listed.")),
)

OnenoteReadAttachmentInput = create_model(
    "OnenoteReadAttachmentInput",
    page_id=(str, Field(description="The ID of the OneNote page containing the attachment.")),
    attachment_name=(str, Field(
        description=(
            "Filename of the attachment to read, exactly as returned by "
            "onenote_list_attachments (e.g. 'report.pdf'). Case-sensitive."
        )
    )),
    capture_images=(Optional[bool], Field(
        default=True,
        description=(
            "When True and an LLM is configured, run image attachments through the "
            "vision pipeline to produce a description. Set to False to return a "
            "[image: …] placeholder instead."
        ),
    )),
)


# ------------------------------------------------------------------ #
#  Main wrapper — factory + NonCodeIndexerToolkit integration         #
# ------------------------------------------------------------------ #

MAX_LINK_PATHS = 20
# One get_document_links call stops here, so that the caller still gets the files that were read
LINKS_TIME_BUDGET = 300


class _DownloadStopped(Exception):
    """A download that was given up; its argument is the file error to report."""


class _DownloadBuffer(io.BytesIO):
    """Takes a download while it is within the file size limit and the time of the call."""

    def __init__(self, deadline: float):
        super().__init__()
        self._deadline = deadline

    def write(self, data) -> int:
        if self.tell() + len(data) > document_links.MAX_FILE_BYTES:
            raise _DownloadStopped('too_large')
        if time.monotonic() >= self._deadline:
            raise _DownloadStopped('too_slow')
        return super().write(data)


def _wait_limit(deadline: float) -> float:
    """Seconds one connect or read may wait: at most the time left, and never the zero requests refuses."""
    return max(min(60, deadline - time.monotonic()), 1)


class _LinkReads:
    """What one link tool call asks Graph for once, however many files it reads."""

    def __init__(self):
        self.fallback = None  # the Graph wrapper of the app credential, for files the REST service refuses
        self.no_fallback = False
        self.drive_ids = None  # the document libraries of the site


def _stream_from_graph(graph: SharepointGraphWrapper, path: str, sink: _DownloadBuffer, deadline: float,
                       reads: _LinkReads) -> None:
    # A '..' segment would move the request to another item than the path names
    if '..' in unquote(path).split('/'):
        raise _DownloadStopped('denied')
    match = re.match(r'/?drives/([^/]+)/root:/(.*)', path)
    if match:
        drive_id, relative = match.groups()
        # The sign-in can reach more than this site, so only the libraries of the site are read
        if reads.drive_ids is None:
            reads.drive_ids = graph._site_drive_ids()
        if drive_id not in reads.drive_ids:
            raise _DownloadStopped('denied')
        # A listed path can give the folder percent-encoded, as Graph reports it; the file name is as it is
        folder, slash, name = relative.rpartition('/')
        relative = unquote(folder) + slash + name
    else:
        matches = graph._resolve_drive_and_folder(path)
        # As read_document: a bare path present in several libraries means the default one
        default = graph._resolve_drive_id() if len(matches) > 1 else None
        drive_id, relative = next((found for found in matches if found[0] == default), matches[0])
    url = f"{_GRAPH_BASE}/drives/{drive_id}/root:/{quote(relative.strip('/'), safe='/')}:/content"
    with graph._get_raw(url, stream=True, allow_redirects=True, timeout=_wait_limit(deadline)) as response:
        response.raise_for_status()
        if int(response.headers.get('Content-Length') or 0) > document_links.MAX_FILE_BYTES:
            raise _DownloadStopped('too_large')
        for chunk in response.iter_content(chunk_size=64 * 1024):
            sink.write(chunk)


def _stream_from_rest(client, path: str, sink: _DownloadBuffer, deadline: float) -> None:
    def limit_wait(request):
        request.timeout = _wait_limit(deadline)

    pending = client.pending_request()
    pending.beforeExecute += limit_wait
    try:
        client.web.get_file_by_server_relative_path(path).download_session(sink).execute_query()
    finally:
        pending.beforeExecute -= limit_wait


def _host_token_fetcher(client, configuration_uuid, site_url):
    """Platform fetcher of a SharePoint REST token for the site's own host; None off sharepoint.com (#7918)."""
    host = (urlparse(str(site_url or "")).hostname or "").lower()
    if not re.fullmatch(r"[a-z0-9-]{1,63}\.sharepoint\.com", host):
        return None
    return platform_token_fetcher(client, configuration_uuid, sharepoint_host=host)


class SharepointApiWrapper(NonCodeIndexerToolkit):
    """Factory wrapper that selects the correct SharePoint backend at init time.

    Authentication precedence:
    1. ``token`` **+** ``scopes``  → :class:`SharepointGraphWrapper`
       (delegated Graph API — user-context access)
    2. ``client_id`` + ``client_secret``  → :class:`SharepointRestWrapper`
       (app credentials via office365-rest-python-client)
    3. ``token`` only  → :class:`SharepointRestWrapper`
       (REST token without Graph scopes — legacy behaviour)
    """
    index_source_type = "sharepoint"

    # The loader attests a complete listing only under the gates of _run_may_remove_orphans.
    loader_attests_completion = True

    index_item_labels = ('file', 'files')

    site_url: str
    client_id: Optional[str] = None
    client_secret: Optional[SecretStr] = None
    token: Optional[SecretStr] = None
    scopes: Optional[List[str]] = Field(
        default=None,
        description="OAuth scopes for delegated Graph API access. "
                    "When provided together with *token*, activates the "
                    "Graph API backend (SharepointGraphWrapper).")
    # Ask for offline_access at sign-in unless switched off (#7415)
    auto_refresh_token: Optional[bool] = None
    oauth_discovery_endpoint: Optional[str] = None
    configuration_uuid: Optional[str] = None
    configuration_project_id: Optional[int] = None
    toolkit_id: Optional[int] = None
    toolkit_name: Optional[str] = None
    elitea: Any = None
    # Credential setting: the SharePoint token it asks for needs consent of its own
    read_site_navigation: Optional[bool] = None
    _backend: BaseSharepointWrapper = PrivateAttr()
    # What the loader read for the current run with site pages: the HTML of each page by its id, and
    # whether the navigation could not be read. The flag stays None when the run reads no pages.
    _site_pages_html: Dict[str, str] = PrivateAttr(default_factory=dict)
    _navigation_unreadable: Optional[bool] = PrivateAttr(default=None)
    # The links between the documents of the current run; None for a run without site pages
    _relation_run: Optional[_RelationRun] = PrivateAttr(default=None)
    # The portal profile of the current run; None for another site and for a sign-in that is not Graph
    _profile_run: Optional[_ProfileRun] = PrivateAttr(default=None)
    # The site page reader, built on first use so its Graph client caches ids and tokens for the toolkit
    _page_reader: Optional[SitePageReader] = PrivateAttr(default=None)

    @model_validator(mode='after')
    def build_backend(self):
        # The backend is per instance: it holds this toolkit's credentials.
        site_url = self.site_url
        client_id = self.client_id
        raw_secret = self.client_secret
        raw_token = self.token
        scopes = self.scopes

        # Unwrap SecretStr → plain text for internal use
        token_plain = (raw_token.get_secret_value()
                       if hasattr(raw_token, 'get_secret_value') else raw_token)
        secret_plain = (raw_secret.get_secret_value()
                        if hasattr(raw_secret, 'get_secret_value') else raw_secret)

        if token_plain and scopes:
            # ── Delegated Graph API path ──────────────────────────────
            logging.info(
                "SharePoint: using Graph API wrapper (delegated access, token + scopes).")
            self._backend = SharepointGraphWrapper(
                site_url=site_url,
                token=token_plain,
                scopes=scopes,
                # #7918: tokens are renewed by the platform; the refresh token never reaches the run
                token_fetcher=platform_token_fetcher(self.elitea, self.configuration_uuid),
                host_token_fetcher=_host_token_fetcher(self.elitea, self.configuration_uuid, site_url),
                client_id=client_id,
                oauth_discovery_endpoint=self.oauth_discovery_endpoint,
                configuration_uuid=self.configuration_uuid,
                configuration_project_id=self.configuration_project_id,
                toolkit_id=self.toolkit_id,
                toolkit_name=self.toolkit_name,
                auto_refresh_token=self.auto_refresh_token,
            )
        elif client_id and secret_plain:
            # ── App-credential REST path ──────────────────────────────
            try:
                from office365.runtime.auth.client_credential import ClientCredential
                from office365.sharepoint.client_context import ClientContext
            except ImportError:
                raise ImportError(
                    "`office365` package not found, please run "
                    "`pip install office365-rest-python-client`")
            credentials = ClientCredential(client_id, secret_plain)
            office_client = ClientContext(site_url).with_credentials(credentials)
            logging.info(
                "SharePoint: using REST wrapper (app credentials).")
            self._backend = SharepointRestWrapper(
                client=office_client,
                site_url=site_url,
                client_id=client_id,
                client_secret=secret_plain,
            )
        elif token_plain:
            # ── REST wrapper with plain bearer token (no Graph scopes) ─
            try:
                from office365.runtime.auth.token_response import TokenResponse
                from office365.sharepoint.client_context import ClientContext
            except ImportError:
                raise ImportError(
                    "`office365` package not found, please run "
                    "`pip install office365-rest-python-client`")
            # The library takes a TokenResponse or a dict; any other object is read as a dict and fails
            office_client = ClientContext(site_url).with_access_token(
                lambda: TokenResponse(access_token=token_plain, token_type='Bearer'))
            logging.info(
                "SharePoint: using REST wrapper (bearer token, no Graph scopes).")
            self._backend = SharepointRestWrapper(
                client=office_client,
                site_url=site_url,
                client_id=client_id,
                client_secret=secret_plain,
            )
        else:
            raise ToolException(
                "Authentication error: provide either "
                "(token + scopes) for delegated Graph API access, "
                "(client_id + client_secret) for app-credentials access, or "
                "a token alone for REST bearer-token access.")

        logging.info("Successfully authenticated to SharePoint.")
        return self

    # ------------------------------------------------------------------ #
    #  Backend injection helper                                            #
    # ------------------------------------------------------------------ #

    def _sync_backend_context(self) -> None:
        """Push current elitea / llm references into the backend instance."""
        self._backend.elitea = self.elitea
        self._backend.llm = getattr(self, 'llm', None)

    # ------------------------------------------------------------------ #
    #  Lists — delegates to backend                                       #
    # ------------------------------------------------------------------ #

    @tool_group('read')
    def read_list(self, list_title: str, limit: int = 1000):
        """ Reads a specified List in sharepoint site. Number of list items is limited by limit (default is 1000).
        Items with Attachments=true have files: list them with get_list_item_attachments (omit item_id for the whole
        list). """
        self._sync_backend_context()
        return self._backend.read_list(list_title, limit)

    @tool_group('read')
    def get_lists(self):
        """Returns all SharePoint lists available on the site with their titles, IDs, and descriptions."""
        self._sync_backend_context()
        return self._backend.get_lists()

    @tool_group('read')
    def get_list_columns(self, list_title: str):
        """Get all columns (fields) in a SharePoint list with their metadata.

        Returns array of column objects with:
        - name: Internal field name
        - displayName: User-friendly name
        - columnType: text, number, boolean, dateTime, choice
        - required: Whether field is mandatory
        - choice: For choice fields, includes array of valid values

        Lookup columns are excluded from results.
        Use this tool before create_list_item() to discover available fields and validate inputs.
        """
        self._sync_backend_context()
        return self._backend.get_list_columns(list_title)

    @tool_group('write')
    def create_list_item(self, list_title: str, fields: dict):
        """Create a new item in a SharePoint list.

        Args:
            list_title: The title of the SharePoint list
            fields: Dictionary of field name -> value pairs

        Returns:
            Dictionary with created item metadata including:
            - id: Item ID
            - fields: All field values including system fields
            - webUrl: URL to view the item (Graph API only)

        Note: Use get_list_columns() first to discover available fields,
        required fields, and valid choice values. Title field is typically required.

        Example:
            create_list_item(
                list_title="Tasks",
                fields={
                    "Title": "New Task",
                    "Status": "In Progress",
                    "Priority": "High"
                }
            )
        """
        self._sync_backend_context()
        return self._backend.create_list_item(list_title, fields)

    # ------------------------------------------------------------------ #
    #  Files — delegates to backend                                       #
    # ------------------------------------------------------------------ #

    @tool_group('read')
    def get_files_list(self, folder_name: Optional[str] = None,
                       limit_files: int = 100,
                       form_name: Optional[str] = None,
                       include_extensions: Optional[List[str]] = None,
                       skip_extensions: Optional[List[str]] = None,
                       on_file_skipped: Callable[[str], None] | None = None,
                       on_listing_gap: Callable[[str], None] | None = None,
                       library_lists: list[str] | None = None,
                       metadata_fields: list[str] | None = None):
        """
        Lists all files including files from subfolders.
        If folder name is specified, lists files under that folder path; otherwise lists
        all files under the root catalog (Shared Documents).
        Number of files is limited by limit_files (default is 100).

        If form_name is specified, only files from specified form will be returned.
        If include_extensions is specified, only files whose name matches one of
        the extension, filename, or glob-style patterns are returned.
        If skip_extensions is specified, matching files are excluded. Patterns
        accept forms like 'pdf', '.pdf', '*.pdf', or 'report.pdf' and are matched
        case-insensitively.

        If library_lists is specified (names of library lists, usually the document
        libraries), each file also gets the columns of its list item (for example
        category, metadata_status, library_list), read once for the whole listing.
        metadata_fields maps columns the same way as for index_data, e.g.
        `["_Category=category"]` stores the _Category column as category. Empty
        metadata_fields adds every simple list column under its snake_case name.
        Blank library_lists names, or metadata_fields without library_lists, raise
        an error. The extension filters run first; files with no list item are
        still returned. On a portal site with a profile, a file whose list item
        holds the address of its portal page also gets portal_page_url.
        Note:
            * URL anatomy: https://epam.sharepoint.com/sites/{some_site}/{form_name}/Forms/AllItems.aspx
            * Example of folders syntax: `{form_name} / Hello / inner-folder` - 1st folder is commonly form_name
        """
        self._sync_backend_context()
        profile = self._site_profile_of()
        # Validate and read the lists before the listing so a bad setting fails fast.
        library = self._library_join_context(library_lists, metadata_fields,
                                             link_column=profile.link_column if profile else "")
        # index_data lets blank settings switch the join off; a listing call that asked for
        # columns must not silently return rows without them.
        if library is None and (metadata_fields or library_lists not in (None, [])):
            raise LibraryMetadataError(
                "Pass the names of the library lists to read (library_lists); "
                "metadata_fields and blank list names need at least one.")
        files = self._backend.get_files_list(
            folder_name, limit_files, form_name, include_extensions, skip_extensions,
            on_file_skipped=on_file_skipped, on_listing_gap=on_listing_gap)
        if library is None:
            return files
        # Copy each row: the backend's own dicts stay untouched.
        joined = []
        for file in files:
            row = dict(file)
            self._apply_library_metadata(row, *library)
            # Added here and not by the join, so it is no part of `library_digest`
            if profile is not None:
                entry, _how = library[1].match(file)
                address = page_address(profile, entry.page_url) if entry is not None else ""
                if address:
                    row["portal_page_url"] = address
            joined.append(row)
        logger.info("[SP-library] join: %s", library[2].as_dict())
        return joined

    @tool_group('read')
    def get_document_links(self, paths: List[str]) -> Dict[str, Any]:
        """Get the web links of PDF, Word, PowerPoint and Excel files: hyperlinks, typed addresses and formula links.
        Returns 'documents', one per path with its 'links' and an 'error' code or null, and 'unread': the paths
        there was no time for, to be sent again."""
        if (not isinstance(paths, list) or not 0 < len(paths) <= MAX_LINK_PATHS
                or not all(isinstance(path, str) for path in paths)):
            raise ToolException(f"Pass 1 to {MAX_LINK_PATHS} file paths.")
        deadline = time.monotonic() + LINKS_TIME_BUDGET
        download = partial(self._download_for_links, _LinkReads())
        documents, unread = [], []
        for index, path in enumerate(paths):
            result = None
            if not index or time.monotonic() < deadline:
                result = self._links_of_file(path, deadline, download)
            # Only the first file had the whole budget: a later one that ran out is read again, not reported as slow
            if result is None or index and result['error'] == 'too_slow':
                unread = paths[index:]
                break
            documents.append({'path': path, **result})
        return {'documents': documents, 'unread': unread}

    def _links_of_file(self, path: str, deadline: float,
                       download: Callable[[str, float], bytes]) -> Dict[str, Any]:
        no_links = {'links': [], 'truncated': False}
        if posixpath.splitext(path)[1].lower() not in document_links.READABLE_EXTENSIONS:
            return {**no_links, 'error': 'unsupported'}
        try:
            content = download(path, deadline)
        except _DownloadStopped as stop:
            return {**no_links, 'error': str(stop)}
        except (McpAuthorizationRequired, GovernedCredentialError):
            raise
        except Exception as exc:
            status = getattr(getattr(exc, 'response', None), 'status_code', None)
            if status == 401:
                # A sign-in problem belongs to the whole call, so the run can ask for a new sign-in
                raise
            logger.warning("A file could not be downloaded to read its links (%s)", type(exc).__name__)
            code = {403: 'denied', 404: 'not_found'}.get(status)
            return {**no_links, 'error': code or ('too_slow' if time.monotonic() >= deadline else 'failed')}
        return document_links.read_document_links(path, content, deadline)

    def _download_for_links(self, reads: _LinkReads, path: str, deadline: float) -> bytes:
        backend, sink = self._backend, _DownloadBuffer(deadline)
        if not isinstance(backend, SharepointGraphWrapper):
            try:
                _stream_from_rest(backend._client, path, sink, deadline)
                return sink.getvalue()
            except _DownloadStopped:
                raise
            except Exception as exc:
                # The same fallback as read_document: Graph with the app credential, where there is one
                if not backend._client_secret:
                    raise
                if reads.fallback is None and not reads.no_fallback:
                    try:
                        token, _ = backend._graph_helper().generate_token_and_site_id(backend.site_url)
                        reads.fallback = SharepointGraphWrapper(backend.site_url, token, [])
                    except Exception:
                        reads.no_fallback = True
                if reads.no_fallback:
                    raise exc from None
            backend, sink = reads.fallback, _DownloadBuffer(deadline)
        _stream_from_graph(backend, path, sink, deadline, reads)
        return sink.getvalue()

    @tool_group('read')
    def get_library_links(self, folder_name: Optional[str] = None,
                          form_name: Optional[str] = None) -> Dict[str, Any]:
        """Get the web links the site holds outside its documents: items of Links lists, .url files and site pages.
        folder_name and form_name narrow the .url files only, as for get_files_list. Returns 'links', 'errors': the
        parts not read in full after a failure or a time cut, and 'truncated': the parts that have more than was
        returned."""
        self._sync_backend_context()
        download = partial(self._download_for_links, _LinkReads())
        return library_links.read_library_links(
            self._backend, download, folder_name, form_name, DEFAULT_LIMIT_FILES)

    @tool_group('read')
    def read_file(self, path: str,
                  is_capture_image: bool = False,
                  page_number: Optional[int] = None,
                  sheet_name: Optional[str] = None,
                  excel_by_sheets: bool = False,
                  start_line: Optional[int] = None,
                  end_line: Optional[int] = None):
        """ Reads file located at the specified server-relative path. """
        _reject_if_executable(path)
        self._sync_backend_context()

        try:
            result = self._backend.read_file(
                path, is_capture_image, page_number, sheet_name, excel_by_sheets)
        except ExcelReadLimitExceeded as e:
            # Pre-parse estimate already computed; build read_document-specific
            # guidance rather than the parser's own extra_params-based message.
            return build_excel_over_limit_response(
                e.estimate, filename=path, sheet_name=sheet_name,
                requested=describe_requested_range(start_line, end_line))
        return bound_read_result(
            result, path, start_line=start_line, end_line=end_line)

    def _site_page_reader(self) -> SitePageReader:
        if self._page_reader is None:
            try:
                client = self._backend.library_list_client()
            except LibraryMetadataError:
                raise ToolException("Site pages are read on a site with a path (e.g. /sites/name), "
                                    "not on the tenant's root site.")
            except ToolException:
                raise ToolException("Site pages need a Microsoft Graph sign-in (OAuth or App-only).")
            self._page_reader = SitePageReader(client, self.site_url,
                                               app_only=isinstance(self._backend, SharepointRestWrapper))
        return self._page_reader

    @tool_group('read')
    def get_site_pages(self, news_only: bool = False, title_contains: Optional[str] = None,
                       include_drafts: bool = False, limit: int = 25):
        """List the site's pages and news (articles, announcements, handbooks, news posts and news links), newest first.

        Each entry has its id, title, URL, type (page, news, news link), state (published or draft), dates,
        author and the page's own description, which often says what the page is about. Use read_site_page
        with the id to read a page in full. `more` is true when more pages match than were returned.
        """
        reader = self._site_page_reader()
        try:
            return reader.list_pages(bool(news_only), title_contains, bool(include_drafts), limit or 25)
        except LibraryMetadataError as exc:
            raise build_page_tool_error(exc, reader.app_only)

    @tool_group('read')
    def read_site_page(self, page: str, start_line: Optional[int] = None, end_line: Optional[int] = None):
        """Read one site page or news post in full, as markdown in reading order.

        Returns the text with headings, lists, links and tables; images with their alt text and URL;
        collapsible sections with their labels; and the content of web parts such as Hero and Quick links.
        Web parts that pick their items when the page is viewed (News, Events, Highlighted content, lists)
        are named at the end without their items: list news with get_site_pages(news_only=True), and read
        events or lists with get_lists and read_list. With App-only access, any published page of the site
        is readable, whatever the chatting person's own access. Page text is written by site editors.
        """
        reader = self._site_page_reader()
        try:
            name, markdown = reader.read_page(page)
        except LibraryMetadataError as exc:
            raise build_page_tool_error(exc, reader.app_only, reading_page=True)
        return bound_read_result(markdown, name, start_line=start_line, end_line=end_line)

    def _attachment_reader(self) -> AttachmentReader:
        return AttachmentReader(self.site_url, self._backend.get_sharepoint_token,
                                self._no_attachment_token_message())

    def _no_attachment_token_message(self) -> str:
        if self.continues_with_saved_login:
            return ("Reading attachments needs SharePoint API access. Save the sign-in with Login on the toolkit "
                    "page (a sign-in through the chat alone is not enough), and the app registration needs the "
                    "delegated SharePoint permission AllSites.Read with consent. Credentials that act with your "
                    "Microsoft sign-in are not supported. If this worked before, the saved login may have expired: "
                    "sign in again.")
        if self.client_id and self.client_secret:
            return ("List item attachments need SharePoint's own API, which accepts App-only sign-in only with a "
                    "certificate. Add a certificate to the credential, or use a delegated sign-in.")
        return "This credential gives no SharePoint API token."

    @tool_group('read')
    def get_list_item_attachments(self, list_title: str, item_id: Optional[int] = None, limit: int = 200,
                                  after_item_id: Optional[int] = None):
        """List the files attached to list items: one item's (item_id), or every item's that has any.

        Each entry has the item id and title, and each attachment its name and URL. When `more` is true, pass
        `next_after_id` as after_item_id to continue. Read a file with read_list_item_attachment. Attachments are
        read with the credential's saved login and need the SharePoint permission AllSites.Read.
        """
        reader = self._attachment_reader()
        if item_id:
            result = reader.list_item(list_title, item_id)
        else:
            result = reader.list_items(list_title, limit or 200, after_item_id)
        return {**result, "read_with": READ_WITH}

    @tool_group('read')
    def read_list_item_attachment(self, list_title: str, item_id: int, file_name: str,
                                  is_capture_image: bool = False, start_line: Optional[int] = None,
                                  end_line: Optional[int] = None):
        """Read one file attached to a list item: PDF, Office files, text and images, like read_document.

        Get the file names from get_list_item_attachments. Attachments are read with the credential's saved login
        and need the SharePoint permission AllSites.Read.
        """
        self._sync_backend_context()
        self._backend._validate_sharing_link_file(file_name, None)
        reader = self._attachment_reader()
        name, resp = reader.open_attachment(list_title, item_id, file_name)
        try:
            temp_path = self._backend.save_response_to_tempfile(resp, name)
        finally:
            resp.close()
        wrapper_chars = estimate_chars({"file_name": name, "content": "", "read_with": READ_WITH})
        result = self._backend.parse_downloaded_file(
            temp_path, name, is_capture_image, start_line, end_line, "read_list_item_attachment",
            max_output_chars=DEFAULT_MAX_OUTPUT_CHARS - wrapper_chars)
        if isinstance(result, dict) and RESULT_STATUS_KEY in result:
            return {**result, "read_with": READ_WITH}
        return {"file_name": name, "content": result, "read_with": READ_WITH}

    @property
    def continues_with_saved_login(self) -> bool:
        """True when a rejected sign-in is renewed by the platform from the credential's saved login."""
        return getattr(getattr(self, '_backend', None), 'renews_from_saved_login', False) is True

    @tool_group('write')
    def move_file(self, source_path: str, target_folder_path: str, new_name: Optional[str] = None,
                  replace: bool = False):
        """Move (and optionally rename) a file to another folder of the same SharePoint document library.

        Requires a credential with a Microsoft sign-in (OAuth); it does not work with app credentials.
        """
        self._sync_backend_context()
        return self._backend.move_file(source_path, target_folder_path, new_name, replace)

    @tool_group('execute')
    def graph_request(self, method: str, path: str, params: Optional[dict] = None,
                      body: Optional[dict] = None):
        """Call a Microsoft Graph v1.0 endpoint of this SharePoint site (move/rename/copy/delete files, lists, etc.).

        Other sites, OneDrive, mail and user data are refused: paths start with '/sites/{site_id}' or '/drives/{drive_id}'.

        Requires a credential with a Microsoft sign-in (OAuth); it does not work with app credentials.
        Limited to what the credential's OAuth scopes allow, and can delete data. Prefer dedicated tools
        when one exists. On failure the error contains Graph's message.
        """
        self._sync_backend_context()
        return self._backend.graph_request(method, path, params, body)

    @tool_group('write')
    def upload_file(self, folder_path: str, filepath: Optional[str] = None,
                    filedata: Optional[str] = None, filename: Optional[str] = None,
                    replace: bool = True):
        """Upload file to SharePoint document library.

        Supports both artifact-based and direct content uploads. Files ≤4MB use simple PUT,
        larger files use chunked upload sessions (5MB chunks).

        Args:
            folder_path: Server-relative folder path (e.g., '/sites/MySite/Shared Documents/folder')
            filepath: File path in format /{bucket}/{filename} from artifact storage (mutually exclusive with filedata)
            filedata: String content to upload as a file (mutually exclusive with filepath)
            filename: Target filename. Required with filedata, optional with filepath
            replace: If True, overwrite existing file. If False, raise error on conflict

        Returns:
            dict with {id, webUrl, path, size, mime_type} or string with upload confirmation
        """
        self._sync_backend_context()
        return self._backend.upload_file(folder_path, filepath, filedata, filename, replace)

    def add_attachment_to_list_item(self, list_title: str, item_id: int,
                                    filepath: Optional[str] = None,
                                    filedata: Optional[str] = None,
                                    filename: Optional[str] = None,
                                    replace: bool = True):
        """Add attachment to SharePoint list item.

        Supports both artifact-based and direct content uploads.

        Args:
            list_title: Name of the SharePoint list
            item_id: Internal item ID (not the display ID)
            filepath: File path in format /{bucket}/{filename} from artifact storage (mutually exclusive with filedata)
            filedata: String content to attach as a file (mutually exclusive with filepath)
            filename: Attachment filename. Required with filedata, optional with filepath
            replace: If True, delete existing attachment with same name. If False, raise error on conflict

        Returns:
            dict with {id, name, size} or string with attachment confirmation
        """
        self._sync_backend_context()
        return self._backend.add_attachment_to_list_item(
            list_title, item_id, filepath, filedata, filename, replace)

    @tool_group('read')
    def read_file_from_sharing_link(self, sharing_url: str, is_capture_image: bool = False,
                                    start_line: Optional[int] = None,
                                    end_line: Optional[int] = None):
        """Read a file from a SharePoint/OneDrive sharing link.

        Use this tool when you have a sharing link URL to a file (typically from
        ADO tickets, Jira issues, or shared via email/chat).

        Supported URL formats:
        - Personal OneDrive: https://company-my.sharepoint.com/:x:/p/user/...
        - SharePoint sites: https://company.sharepoint.com/:x:/s/site/...

        The link must be shared as 'Anyone with the link' (public) or explicitly
        shared with your account. Cross-tenant 'specific people' links may require
        opening in browser first to complete Microsoft's sharing validation.

        Args:
            sharing_url: Complete sharing link URL
            is_capture_image: When True and an LLM is configured, embedded images
                are recognized and transcribed via the vision pipeline.
            start_line: Starting line number (1-indexed, inclusive) for a partial read
            end_line: Ending line number (1-indexed, inclusive) for a partial read

        Returns:
            Parsed text content of the shared file. When the content exceeds the
            read limit, a content_too_large response is returned instead, carrying
            the total line count and a start_line/end_line range to retry with.
        """
        self._sync_backend_context()
        return self._backend.read_file_from_sharing_link(
            sharing_url=sharing_url,
            is_capture_image=is_capture_image,
            start_line=start_line,
            end_line=end_line,
        )

    @tool_group('read')
    def read_file_from_url(self, url: str, is_capture_image: bool = False,
                           start_line: Optional[int] = None,
                           end_line: Optional[int] = None):
        """Read a SharePoint/OneDrive file directly from its URL.

        Use this whenever the user gives a link to a file: a URL copied from the
        browser address bar (direct file URL, AllItems.aspx?id=...,
        Doc.aspx?sourcedoc=..., onedrive.aspx?id=...) or a sharing link
        (/:x:/s/...). The file is opened straight from the URL, so do not call
        get_files_list to find it first.

        Returns the parsed file content, or a content_too_large response with the
        total line count and a start_line/end_line range to retry with.
        """
        self._sync_backend_context()
        return self._backend.read_file_from_url(
            url=url,
            is_capture_image=is_capture_image,
            start_line=start_line,
            end_line=end_line,
        )

    # ------------------------------------------------------------------ #
    #  OneNote — delegates to backend                                     #
    # ------------------------------------------------------------------ #

    @tool_group('read')
    def onenote_get_notebooks(self, select: Optional[List[str]] = None) -> list:
        """List all OneNote notebooks in this SharePoint site.

        Returns a list of notebook objects. By default each object contains:
        id, displayName, createdDateTime, lastModifiedDateTime, isDefault,
        isShared, and webUrl (via links.oneNoteWebUrl).
        Pass select=[] to receive all available fields.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_get_notebooks(select=select)

    @tool_group('read')
    def onenote_get_sections(self, notebook_id: str, select: Optional[List[str]] = None) -> list:
        """List all sections in a specific OneNote notebook on this site.

        Returns a list of section objects. By default each object contains:
        id, displayName, createdDateTime, lastModifiedDateTime,
        pagesUrl, and isDefault.
        Pass select=[] to receive all available fields.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_get_sections(notebook_id, select=select)

    @tool_group('read')
    def onenote_get_pages(self, section_id: str, limit: int = 100, select: Optional[List[str]] = None) -> list:
        """List pages in a OneNote section on this site.

        Returns a list of page metadata objects. By default each object contains:
        id, title, createdDateTime, lastModifiedDateTime, and webUrl.
        Does NOT return page HTML content — use onenote_get_page_content() for that.
        Pass select=[] to receive all available fields.
        Note: 'contentUrl' cannot be used in select — it causes a 400 error.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_get_pages(section_id, limit, select=select)

    @tool_group('read')
    def onenote_get_page_content(self, page_id: str) -> str:
        """Retrieve the raw HTML content of a OneNote page on this site.

        Returns the OneNote XHTML string as stored by the service.
        For human-readable parsed content including image descriptions
        and attachment listings, use onenote_read_page() instead.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_get_page_content(page_id)

    @tool_group('read')
    def onenote_read_page(
        self,
        page_id: str,
        capture_images: bool = True,
        include_attachments: bool = True,
        read_attachment_content: bool = False,
    ) -> str:
        """Read and parse a OneNote page into human-readable plain text.

        Handles all three content types found in OneNote pages:
        - Text / HTML — stripped to plain text with paragraph structure preserved.
        - Embedded images — downloaded from Graph API and, when an LLM is
          configured and capture_images=True, described via the vision pipeline.
          Falls back to [image: <alt-text>] when no LLM is available.
        - File attachments — listed inline as [attachment: <filename>] and
          collected into an "Attachments" section with Graph API download URLs
          when include_attachments=True. When read_attachment_content=True,
          each attachment is also downloaded and its content parsed inline
          (e.g. PDF text, DOCX text, image descriptions).

        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_read_page(
            page_id, capture_images, include_attachments, read_attachment_content
        )

    @tool_group('write')
    def onenote_create_notebook(self, display_name: str) -> dict:
        """Create a new OneNote notebook in this SharePoint site.

        Returns the created notebook object containing:
        id, displayName, createdDateTime, and webUrl.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_create_notebook(display_name)

    @tool_group('write')
    def onenote_create_section(self, notebook_id: str, display_name: str) -> dict:
        """Create a new section in a OneNote notebook on this site.

        Returns the created section object containing:
        id, displayName, createdDateTime, and pagesUrl.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_create_section(notebook_id, display_name)

    @tool_group('write')
    def onenote_create_page(self, section_id: str, html_content: str) -> dict:
        """Create a new OneNote page in a section on this site from raw HTML.

        The html_content must be a valid HTML document with a <title> tag.
        Example:
            '<!DOCTYPE html><html><head><title>My Page</title></head>
             <body><p>Content here</p></body></html>'

        Returns the created page object: id, title, createdDateTime, webUrl, contentUrl.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_create_page(section_id, html_content)

    @tool_group('write')
    def onenote_update_page(self, page_id: str, patch_commands: list) -> str:
        """Update a OneNote page using Graph API PATCH commands.

        Each patch_command object must have:
        - target: CSS selector or 'body', 'title', or an element id
        - action: 'append', 'prepend', 'replace', 'insert', or 'delete'
        - content: HTML string (not required for 'delete' action)
        - position: optional — 'after' or 'before' (used with 'insert')

        Returns a success confirmation string.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_update_page(page_id, patch_commands)

    @tool_group('write')
    def onenote_replace_page_content(self, page_id: str, html_content: str) -> str:
        """Replace the entire body of a OneNote page with new HTML content.

        Convenience wrapper that generates a single PATCH command to replace the
        full page body. html_content should be a plain HTML fragment
        (no <html>/<head> wrapper needed).

        Returns a success confirmation string.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_replace_page_content(page_id, html_content)

    @tool_group('delete')
    def onenote_delete_page(self, page_id: str) -> str:
        """Permanently delete a OneNote page on this site.

        This action is irreversible.
        Returns a success confirmation string.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_delete_page(page_id)


    @tool_group('read')
    def onenote_list_attachments(self, page_id: str) -> list:
        """List all file attachments on a OneNote page.

        Parses the page HTML and returns every user-uploaded file attachment
        (``<object data-attachment>`` elements). Embedded images are excluded.

        Returns a list of dicts, each containing:
        - **name**: The original attachment filename (e.g. "report.pdf").
        - **resource_id**: The Graph API resource ID — use this as a stable
          identifier when calling onenote_read_attachment.
        - **download_url**: The canonical Graph API URL to download the file.

        Use this tool to discover which attachments exist on a page before
        calling onenote_read_attachment to read a specific one.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_list_attachments(page_id)

    @tool_group('read')
    def onenote_read_attachment(
        self,
        page_id: str,
        attachment_name: str,
        capture_images: bool = True,
    ) -> str:
        """Download and parse a single file attachment from a OneNote page.

        Looks up the attachment by name (as returned by onenote_list_attachments),
        downloads the file from the Graph API, and returns its parsed text content.

        Supported types include PDF, DOCX, XLSX, PPTX, plain text, and common
        image formats. For image attachments, an AI-generated description is
        returned when capture_images=True and an LLM is configured; otherwise
        a short [image: …] placeholder is used.

        Call onenote_list_attachments first to get the exact attachment names
        and confirm which attachments are present on the page.
        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_read_attachment(page_id, attachment_name, capture_images)

    @tool_group('read')
    def onenote_read_page_items(
        self,
        page_id: str,
        capture_images: bool = True,
        include_attachments: bool = True,
        read_attachment_content: bool = False,
    ) -> OnenotePageItems:
        """Read and parse a OneNote page into a structured collection of typed items.

        Returns an OnenotePageItems collection (iterable, indexable) containing:

        - OnenoteTextItem       — plain text block  (.content)
        - OnenoteImageItem      — embedded image    (.description, .src, .alt)
        - OnenoteAttachmentItem — file attachment   (.name, .download_url, .content)

        str(result) renders a human-readable plain-text summary suitable for
        passing directly to an LLM.

        Requires Graph API delegated access (token + scopes).
        """
        self._sync_backend_context()
        return self._backend.onenote_read_page_items(
            page_id, capture_images, include_attachments, read_attachment_content
        )

    # ------------------------------------------------------------------ #
    #  Indexer support                                                     #
    # ------------------------------------------------------------------ #

    def _index_tool_params(self):
        return {
            'limit_files': (Optional[int], Field(
                description="Limit (maximum number) of files to be returned. "
                            "Can be called with synonyms, such as First, Top, etc., "
                            "or can be reflected just by a number for example 'Top 10 files'. "
                            "Use default value if not specified in a query WITH NO EXTRA "
                            "CONFIRMATION FROM A USER. Sharepoint ONLY.",
                default=1000, ge=0)),
            'include_extensions': (Optional[List[str]], Field(
                description="List of file extensions to include when processing. "
                            "Applies to both SharePoint document-library files and "
                            "OneNote page attachments (when include_attachments is enabled). "
                            'i.e. `["*.png", "*.jpg"]`. '
                            "If empty, all files will be processed (except skip_extensions).",
                default=[])),
            'skip_extensions': (Optional[List[str]], Field(
                description="List of file extensions to skip when processing. "
                            "Applies to both SharePoint document-library files and "
                            "OneNote page attachments (when include_attachments is enabled). "
                            'i.e. `["*.exe", "*.zip"]`',
                default=[])),
            # Document-library mode (#7352): per index, so one toolkit can serve several sources
            'library_lists': (Optional[List[str]], Field(
                description="SharePoint lists (usually the document libraries themselves) whose items describe "
                            "the indexed files. When set, each file gets its list fields as metadata.",
                default=[])),
            'metadata_fields': (Optional[List[str]], Field(
                description="List fields to copy when library_lists is set. Empty: all simple fields under "
                            "readable snake_case names. Name a field as list_library_categories shows it; "
                            "Field=name chooses the metadata name and * keeps all other fields, e.g. "
                            '`["*", "area=category"]`. A field whose default name is taken by a mapping keeps '
                            "its value as <name>_original.",
                default=[])),
            'categories': (Optional[List[str]], Field(
                description="Index only files whose category (the list field stored as category) is one of "
                            "these values. list_library_categories returns the values used on the site.",
                default=[])),
            'path': (Optional[str], Field(
                description="Folder path. "
                            "Accepts either a full server-relative path "
                            "(e.g., '/sites/SiteName/...' or '/teams/TeamName/...') or a relative path. "
                            "If a relative path is provided, the search will be "
                            "performed recursively under 'Shared Documents' and "
                            "other private libraries. "
                            "When used together with form_name, this is treated as a "
                            "subfolder path relative to the library identified by form_name.",
                default=None)),
            'form_name': (Optional[str], Field(
                description="Document Library name to scope indexing to. "
                            "If specified, only files from this library will be indexed. "
                            "When used together with path, form_name pins the library and "
                            "path is treated as a subfolder within it. "
                            "Example: 'private_docs' or 'Shared Documents'.",
                default=None)),
            'include_onenote': (Optional[bool], Field(
                description="If True, also index OneNote pages from this SharePoint site "
                            "in addition to document library files. "
                            "Requires Graph API delegated access (token + scopes).",
                default=False)),
            'onenote_filter': (Optional[dict], Field(
                description=(
                    "Optional dict that controls which OneNote content is indexed "
                    "and how it is processed. All keys are optional — omit the whole param "
                    "or pass null to index everything with defaults.\n\n"
                    "Keys:\n"
                    "  notebooks (list)         — scope filter; omit to index all notebooks.\n"
                    "    Each entry: {id, sections: [{id, pages: [<page-id>, ...]}]}\n"
                    "    Omit 'sections' to include all sections in a notebook.\n"
                    "    Omit 'pages' to include all pages in a section.\n"
                    "  capture_images (bool)    — default True. LLM describes embedded images.\n"
                    "  include_attachments (bool) — default False. Index page file-attachments.\n\n"
                    "Attachment extension filtering reuses the top-level 'include_extensions'\n"
                    "and 'skip_extensions' params — no need to repeat them here.\n\n"
                    "Examples:\n"
                    "  Index one section with attachments:\n"
                    '  {"notebooks":[{"id":"nb1","sections":[{"id":"sec1"}]}],'
                    '"capture_images":True,"include_attachments":True}\n'
                    "  Index specific pages only:\n"
                    '  {"notebooks":[{"id":"nb1","sections":[{"id":"sec1",'
                    '"pages":["page-id-1","page-id-2"]}]}]}'
                ),
                default=None)),
            "include_site_pages": (Optional[bool], Field(
                description="Also index the site pages and the documents they link to. Every indexed file "
                            "and site page gets the metadata section_path, section and linked_from. Needs "
                            "delegated Microsoft Graph access.",
                default=False)),
            "site_pages_start": (Optional[str], Field(
                description="Used with include_site_pages. A page URL or server-relative .aspx path indexes "
                            "that page and the pages it leads to. A folder path indexes the pages under it. "
                            "Leave empty for all pages.",
                default=None)),
            "site_pages_limit": (Optional[int], Field(
                description="Used with include_site_pages. The largest number of pages one run reads.",
                default=DEFAULT_PAGE_LIMIT, ge=1, le=MAX_PAGE_LIMIT)),
            "related_sections": (Optional[List[str]], Field(
                description="Used with include_site_pages. Names of the PDF sections whose links relate a "
                            "document to others (at most 10 names of 1 to 80 characters). Each indexed "
                            "document gets related_docs and referenced_by. Leave unset for \"Related "
                            "artifacts\" and \"Related documents\"; an empty list reads no PDF section.",
                default=None)),
            "site_profile": (Optional[Literal['auto', 'off']], Field(
                description="A known portal gets its own metadata. auto (default) turns it on for the "
                            "portal site: every document gets area, sub_area, document_type and "
                            "country_variant, and the site pages are read. off keeps the generic metadata.",
                default=SITE_PROFILE_AUTO)),
        }

    def _chunk_source_location(self, metadata: Dict[str, Any]) -> Optional[str]:
        return metadata.get('Path')

    def _chunk_source_url(self, metadata: Dict[str, Any]) -> Optional[str]:
        return reuse_url(metadata.get('Link'), self.site_url, kept_query=('sourcedoc', 'file', 'action'))

    def _site_profile_of(self) -> Optional[SiteProfile]:
        """The profile of this toolkit's site; None for another site and for a sign-in that is not Graph.

        A sign-in that is not Graph cannot read pages, so a profile there would only add a warning, a scope
        and a change-check blocker to every run.
        """
        # getattr: a toolkit built without its validator (a scope test) has no backend yet
        backend = getattr(self, '_backend', None)
        return match_profile(self.site_url) if isinstance(backend, SharepointGraphWrapper) else None

    def _with_site_profile(self, configuration, strict: bool = False):
        """The settings of a run, with site pages on for the whole site when the portal profile is on.

        Only the loader is strict: a bad saved `site_profile` is treated as `off` everywhere else, so the
        scope and the change check of a saved index never raise.
        """
        profile = self._site_profile_of()
        if profile is None and not strict:
            return configuration
        try:
            mode = read_site_profile((configuration or {}).get('site_profile'))
        except SitePagesSettingError:
            if strict:
                raise
            return configuration
        if profile is None or mode != SITE_PROFILE_AUTO:
            return configuration
        # A whole-site walk: the profile reads the area graph from every page of the site
        return {**(configuration or {}), 'include_site_pages': True, 'site_pages_start': None,
                'site_profile': profile.name}

    def _base_loader(self, **kwargs) -> Generator[Document, None, None]:
        kwargs = self._with_site_profile(kwargs, strict=True)
        profile = self._site_profile_of()
        self._profile_run = _ProfileRun(profile) if profile is not None else None
        # A fresh object for every run, checked before any read: the links of an earlier run never carry over
        self._relation_run = None
        if kwargs.get('include_site_pages'):
            names = read_related_sections(kwargs.get('related_sections'))
            self._relation_run = _RelationRun(names=names, signature=_related_sections_signature(names),
                                              index_name=kwargs.get('index_name'))
        self._sync_backend_context()
        site = web_base(self.site_url)
        self._record_index_source(
            location=join_location(site and site.split("://", 1)[1], kwargs.get('form_name'), kwargs.get('path')),
            url=site,
        )

        # Normalise onenote_filter (already a dict or None) and inject top-level
        # extension filters so include_extensions / skip_extensions apply uniformly
        # to both SharePoint files and OneNote attachments.
        raw_filter = kwargs.get('onenote_filter') or {}
        self._onenote_cfg: dict = {
            "notebooks": raw_filter.get("notebooks", []),
            "capture_images": raw_filter.get("capture_images", True),
            "include_attachments": raw_filter.get("include_attachments", False),
            "include_extensions": kwargs.get('include_extensions', []),
            "skip_extensions": kwargs.get('skip_extensions', []),
        }

        limit_files = kwargs.get('limit_files', 10000)

        # Read before the first file is yielded: the files carry the sections and linking pages
        self._site_pages_html, self._navigation_unreadable = {}, None
        site_read = self._read_site_pages(kwargs) if kwargs.get('include_site_pages') else None
        if site_read is not None:
            self._start_relations(site_read)

        library = None
        listed_ids = set()
        # (gaps, listed, list_limit) of a whole listing: the files ended before the file limit,
        # or the run lists pages alone
        full_listing = None
        if limit_files > 0:
            all_files, library, list_limit, gaps = self._list_files_for_index(kwargs, track_skipped=True)
            if self._profile_run is not None:
                self._profile_run.know(all_files)

            kept = 0
            for file in all_files:
                if kept >= limit_files:
                    break
                metadata = self._file_metadata(file)
                # Files after the file limit stay out of this set, so a page link can still load one
                listed_ids.add(metadata.get('id'))
                if library is not None and not self._apply_library_metadata(metadata, *library):
                    continue
                kept += 1
                if site_read is not None:
                    self._add_section(metadata, site_read)
                    self._note_relation_document(metadata)
                yield Document(page_content="", metadata=metadata)
            if library is not None:
                logging.info("[SP-library] join: %s", library[2].as_dict())
            if kept < limit_files:
                full_listing = (gaps, len(all_files), list_limit)
        elif site_read is not None:
            # No file is listed, yet the linked files still need the library fields and the categories filter
            library = self._library_join_context(
                kwargs.get('library_lists'), kwargs.get('metadata_fields'), kwargs.get('categories'))
            # The walk reports its own page limit and gaps, so the file listing guards have nothing to stop
            pages = len(site_read.walk.pages)
            full_listing = ([], pages, pages + 1)

        if site_read is not None:
            yield from self._site_page_documents(kwargs, site_read, library, listed_ids)

        pages_complete = site_read is None or site_read.walk.complete
        if full_listing and self._run_may_remove_orphans(kwargs, *full_listing, pages_complete=pages_complete):
            self._attest_loader_completion()

        # ── OneNote pages ─────────────────────────────────────────────
        if kwargs.get('include_onenote'):
            yield from self._onenote_base_loader(self._onenote_cfg)

    @staticmethod
    def _file_metadata(file: dict[str, Any]) -> dict[str, str]:
        return {("updated_on" if k == "Modified" else k): str(v) for k, v in file.items()}

    def _list_files_for_index(self, kwargs: dict[str, Any], track_skipped: bool):
        """The files an index run covers: (files, library join context, listing cap, listing gaps).

        The indexing loader and the change check both list through here, so they see the same files.
        The check passes ``track_skipped=False`` because it must not touch the indexing statistics.
        """
        limit_files = kwargs.get('limit_files', 10000)
        library = self._library_join_context(
            kwargs.get('library_lists'), kwargs.get('metadata_fields'), kwargs.get('categories'))
        # The categories filter drops files after listing: list up to the library bound and keep
        # limit_files of the files that pass, so selected files beyond the first limit_files listed
        # are not lost.
        list_limit = (max(limit_files, LIBRARY_LISTING_LIMIT)
                      if library is not None and library[0].categories else limit_files)
        self._log_tool_event(
            message="Starting SharePoint files extraction", tool_name="loader")
        gaps: list[str] = []
        try:
            all_files = self.get_files_list(
                kwargs.get('path'), list_limit,
                form_name=kwargs.get('form_name') or None,
                include_extensions=kwargs.get('include_extensions') or None,
                skip_extensions=kwargs.get('skip_extensions') or None,
                on_file_skipped=(lambda name: self._track_skipped_document(name, reason="filtered"))
                if track_skipped else None,
                on_listing_gap=gaps.append)
            self._log_tool_event(
                message="List of the files has been extracted", tool_name="loader")
        except Exception as e:  # noqa: BLE001 - the three backends raise different errors; the caller needs one ToolException
            raise ToolException(f"Unable to extract files: {e}")
        if list_limit > limit_files and len(all_files) >= list_limit:
            raise LibraryMetadataError(
                f"The categories filter looks at most {list_limit} files and the library has more. "
                "Narrow the scope with Path or Form Name.")
        return all_files, library, list_limit, gaps

    # ------------------------------------------------------------------ #
    #  Change check and orphan removal                                     #
    # ------------------------------------------------------------------ #

    def _run_scope_keys(self, index_configuration):
        scope = {}
        for key in INDEX_SCOPE_KEYS:
            value = (index_configuration or {}).get(key)
            if key == 'limit_files' and value is None:
                # The loader treats a missing limit as the default, so both forms compare equal.
                value = DEFAULT_LIMIT_FILES
            if isinstance(value, (list, tuple, set)):
                # The order of the metadata fields decides which mapping wins, so it is part of the scope.
                items = [str(item) for item in value]
                value = items if key == 'metadata_fields' and not isinstance(value, set) else sorted(items)
            # `0 in (..., False)` is true, so a plain membership test would turn limit_files 0 into None.
            unset = value is None or value is False or (isinstance(value, (str, list, dict)) and not value)
            scope[key] = None if unset else value
        configuration = self._with_site_profile(index_configuration) or {}
        # Added only with the option on, so the stored scope of every other index stays comparable
        if configuration.get('include_site_pages'):
            start = configuration.get('site_pages_start')
            limit = configuration.get('site_pages_limit')
            scope['include_site_pages'] = True
            profile = self._site_profile_of()
            if profile is not None and configuration.get('site_profile') == profile.name:
                scope['site_profile'] = profile.name
            scope['site_pages_start'] = (start.strip() or None) if isinstance(start, str) else start
            scope['site_pages_limit'] = DEFAULT_PAGE_LIMIT if limit is None else limit
            try:
                names = read_related_sections(configuration.get('related_sections'))
            except SitePagesSettingError:
                names = None  # the run refuses these settings before it reads anything
            # Only a non-default value, so the first run after an upgrade keeps an equal scope
            if names is not None and not _is_default_sections(names):
                scope['related_sections'] = sorted(name.casefold() for name in names)
        return scope

    def _run_may_remove_orphans(self, kwargs: dict[str, Any], gaps: list[str], listed: int, list_limit: int,
                                pages_complete: bool = True) -> bool:
        """True when this run proves which items are gone, so the clean-up may remove rows."""
        run = getattr(self, '_index_run', None)
        if run is None or gaps or kwargs.get('include_onenote') or listed >= list_limit or not pages_complete:
            return False
        if listed == 0 and self._has_previous_index_run():
            # An empty listing of an index that held files can come from a renamed or removed
            # library. Clean index is the way to empty such an index on purpose.
            return False
        return not run.meta_existed or run.run_scope == run.last_run_scope

    def _collect_orphan_candidates(self, indexed_data, seen_keys):
        """The base clean-up list; a pages-only run offers only site page and linked document rows."""
        scope = self._index_run.run_scope or {}
        if scope.get('include_site_pages') and not (scope.get('limit_files') or 0) > 0:
            # Such a run lists no library file, so it cannot tell which of the other rows are gone
            seen_keys = seen_keys | {
                key for key, entry in indexed_data.items()
                if (entry.get('metadata') or {}).get('source_type') not in (SITE_PAGE_SOURCE, SITE_PAGE_LINK_SOURCE)}
        return super()._collect_orphan_candidates(indexed_data, seen_keys)

    def _stored_marker(self, metadata, listed_digest=None):
        marker = str(metadata.get('updated_on') or '')
        digest = metadata.get('library_digest')
        if digest is None:
            # A row indexed before the digest existed: take the listing's value, so only
            # an edit made after the next index run shows as a change.
            digest = listed_digest
        return f"{marker}|{digest}" if digest else marker

    def _indexed_item(self, key, entry, listing):
        metadata = entry.get('metadata') or {}
        return index_change_check.ListedItem(
            key=key, name=str(metadata.get('Name') or ''), path=str(metadata.get('Path') or ''),
            marker=self._stored_marker(metadata, listing.digests.get(key)))

    @staticmethod
    def _lists_no_files(index_configuration) -> bool:
        """True for the saved settings of a pages-only run: site pages on and no library file listed."""
        configuration = index_configuration or {}
        limit = configuration.get('limit_files')
        return bool(configuration.get('include_site_pages')) and (
            DEFAULT_LIMIT_FILES if limit is None else limit) <= 0

    def _pages_are_checked(self, index_configuration) -> bool:
        """True when the check lists the site pages itself: Graph access and a folder start or none.

        A start page makes the walk follow links, so which pages it reaches depends on page content.
        """
        configuration = index_configuration or {}
        if not configuration.get('include_site_pages') or not isinstance(self._backend, SharepointGraphWrapper):
            return False
        try:
            settings = read_settings(
                self.site_url, configuration.get('site_pages_start'), configuration.get('site_pages_limit'))
        except SitePagesSettingError:
            return False
        return not settings.starts_at_page

    def _is_unchecked_row(self, entry, index_configuration=None) -> bool:
        """OneNote and linked-file rows, site page rows the check does not list, and every row when the
        saved settings list no library file.

        A pages-only index lists no file, so the check cannot say which library rows are gone.
        """
        index_configuration = self._with_site_profile(index_configuration)
        kind = (entry.get('metadata') or {}).get('source_type')
        if kind == SITE_PAGE_SOURCE and self._pages_are_checked(index_configuration):
            return False
        return kind in ('onenote', SITE_PAGE_SOURCE, SITE_PAGE_LINK_SOURCE) or self._lists_no_files(index_configuration)

    def _describe_unchecked_rows(self, listing, index_configuration, rows) -> None:
        index_configuration = self._with_site_profile(index_configuration)
        kinds = {(row.get('metadata') or {}).get('source_type') for row in rows}
        onenote_on = index_configuration.get('include_onenote')
        if index_configuration.get('include_site_pages'):
            if not onenote_on and 'onenote' not in kinds:
                listing.unchecked_reason = f"{listing.unchecked_note}, so changes there are not reported."
                if self._pages_are_checked(index_configuration):
                    listing.unchecked_reason += " A changed page or file may hold changed links."
            if self._lists_no_files(index_configuration) and kinds - {'onenote', SITE_PAGE_SOURCE, SITE_PAGE_LINK_SOURCE}:
                listing.unchecked_note = f"{listing.unchecked_note}, and so are the library files"
                listing.unchecked_reason += (
                    " This index lists no library file (its file limit is 0), so changes to library files "
                    "are not reported.")
            return
        if not kinds & {SITE_PAGE_SOURCE, SITE_PAGE_LINK_SOURCE}:
            return
        left = "OneNote pages and site pages" if onenote_on or 'onenote' in kinds else "Site pages"
        listing.unchecked_note = f"{left} are not checked"
        if onenote_on:
            # A run with OneNote on removes no rows, so no removal is announced
            listing.unchecked_reason = (
                f"{listing.unchecked_note}, so changes there are not reported. Site pages are left in the "
                "index although Include site pages is off.")
        else:
            listing.unchecked_reason = (
                f"{left} are in the index but are now off, so they are not checked and the next complete "
                "full run can delete them.")

    def _list_source_items(self, index_configuration):
        self._sync_backend_context()
        kwargs = dict(self._with_site_profile(index_configuration))
        limit_files = kwargs.get('limit_files', 10000)
        items = []
        gaps = []
        digests = {}
        if limit_files > 0:
            files, library, _, gaps = self._list_files_for_index(kwargs, track_skipped=False)
            for file in files:
                metadata = self._file_metadata(file)
                if library is not None and not apply_library_metadata(metadata, library[1], library[0], JoinCounts()):
                    continue
                key = metadata.get('id')
                if not key:
                    continue
                if len(items) >= limit_files:
                    gaps.append("the file limit was reached before the listing ended")
                    break
                digests[key] = metadata.get('library_digest')
                items.append(index_change_check.ListedItem(
                    key=key, name=metadata.get('Name', ''), path=metadata.get('Path', ''),
                    marker=self._stored_marker(metadata)))
        pages_checked = self._pages_are_checked(kwargs)
        if pages_checked:
            # One list request, no page content: the run indexes these first pages of the list
            listed_pages = list_site_pages(
                self._backend.library_list_client, self.site_url,
                read_settings(self.site_url, kwargs.get('site_pages_start'), kwargs.get('site_pages_limit')))
            gaps.extend(listed_pages.gaps)
            items.extend(index_change_check.ListedItem(
                key=page.page_id, name=page.path.rsplit('/', 1)[-1], path=page.path,
                marker=str(page.modified or '')) for page in listed_pages.pages)
        blockers = list(gaps)
        if kwargs.get('include_onenote'):
            blockers.append("OneNote pages are included in the index and are not checked")
        if kwargs.get('include_site_pages'):
            if pages_checked:
                # Linked files are reached only by reading page content, so no listing shows them
                blockers.append("Files linked from site pages are included in the index and are not checked")
                unchecked = ("OneNote pages and files linked from site pages" if kwargs.get('include_onenote')
                             else "Files linked from site pages")
            else:
                blockers.append("Site pages are included in the index and are not checked")
                unchecked = "OneNote pages and site pages" if kwargs.get('include_onenote') else "Site pages"
            note = f"{unchecked} are not checked"
            reason = f"{note}, so changes there are not reported."
            if pages_checked:
                reason += " A changed page or file may hold changed links."
            if not kwargs.get('include_onenote'):
                reason += " OneNote pages left in the index can be deleted by the next complete full run."
        else:
            note = "OneNote pages are not checked"
            reason = (f"{note}, so changes there are not reported."
                      if kwargs.get('include_onenote') else
                      "OneNote pages are in the index but OneNote is now off, so the next complete "
                      "full run can delete them.")
        return index_change_check.SourceListing(
            items=items, complete=not gaps, gaps=gaps, id_family=type(self._backend).__name__,
            attest_blockers=blockers, digests=digests,
            unchecked_note=note, unchecked_reason=reason)

    # ------------------------------------------------------------------ #
    #  Site pages                                                          #
    # ------------------------------------------------------------------ #

    def _read_site_pages(self, kwargs: dict[str, Any]) -> Optional[_SiteRead]:
        """The navigation and the page walk of this run, or None when the sign-in cannot read pages."""
        stats = self.get_indexing_stats() or self._init_indexing_stats()
        backend = self._backend
        if not isinstance(backend, SharepointGraphWrapper):
            stats.add_source_warning("Include site pages needs delegated Microsoft Graph access")
            return None
        settings = read_settings(self.site_url, kwargs.get('site_pages_start'), kwargs.get('site_pages_limit'))
        self._log_tool_event(message="Reading the site pages", tool_name="loader")
        navigation = read_navigation(self.site_url, bool(self.read_site_navigation), backend.get_sharepoint_token,
                                     renew=backend.get_sharepoint_token)
        walk = walk_site_pages(backend.library_list_client, self.site_url, backend.find_linked_file, settings)
        sections, unchecked = navigation.document_sections(backend.find_linked_file)
        if unchecked:
            # Not a gap: a navigation link gives a section and adds no item, so removal stays possible
            walk.note(f"{unchecked} navigation link(s) could not be checked: Microsoft Graph did not answer")
        for warning in (navigation.warning, *walk.warnings):
            if warning:
                stats.add_source_warning(warning)
        self._navigation_unreadable = not navigation.readable
        self._site_pages_html = {page.page_id: page.html for page in walk.pages}
        if self._profile_run is not None and kwargs.get('site_profile') == self._profile_run.profile.name:
            self._read_portal_profile(walk, stats)
        return _SiteRead(navigation, walk, sections)

    def _read_portal_profile(self, walk: SitePagesResult, stats) -> None:
        """Classify the walk: the run's profile state, its warnings and the area names of the report."""
        run = self._profile_run
        run.know(document.listing for document in walk.documents.values())
        run.walk_incomplete = not walk.complete
        run.read = classify(run.profile, walk, self._area_column_reader(run.profile))
        run.state = run.read.state
        for warning in run.read.warnings:
            stats.add_source_warning(warning)
        stats.profile_areas.update(run.read.area_names)
        stats.profile_sub_areas.update(f"{area} / {sub_area}" for area, sub_area in run.read.sub_area_pairs)

    def _area_column_reader(self, profile: SiteProfile):
        """A function that reads the area and link columns of the profile's list, for the last rule of `classify`.

        It builds its own index, so a user's `library_lists` join is not needed and stays as it is. The
        column is stored under an explicit key: the default rename needs exactly one column that ends in
        "area", and the section step moves such a value to a `list_` name.
        """
        def read() -> LibraryIndex:
            self._log_tool_event(message="Reading the area column of the library list", tool_name="loader")
            settings = LibrarySettings.from_settings([profile.tag_list], [f"{profile.tag_column}={TAG_KEY}"])
            return build_index(self._backend.library_list_client(), settings, profile.link_column)
        return read

    @staticmethod
    def _report_name(metadata: dict[str, Any]) -> str:
        name = report_label(metadata)
        # Office files share one viewer path, which would count them as one. Two libraries can hold
        # the same folder and name, so the item id tells such files apart
        if '/_layouts/' in name:
            name = f"{metadata['Path'].split('/root:', 1)[-1]} ({metadata['id']})"
        return name

    def _profile_file_fields(self, metadata: dict[str, Any], run: _ProfileRun) -> Dict[str, str]:
        """The keys the portal profile gives a file: from its name and folder, and from its area pages or the area column of its list item."""
        fields = file_keys(metadata.get('Path'), metadata.get('Name'), run.known_names)
        if run.read is not None and run.read.tags_areas:
            item_id = metadata.get('id')
            stats = self.get_indexing_stats() or self._init_indexing_stats()
            # Only the tag-column rule has an index: it gives this file its areas from its list item
            run.read.tag_file(item_id, metadata)
            fields.update(run.read.file_tags(item_id))
            if run.read.file_pairs.get(item_id):
                run.tally.add(item_id, run.read.file_pairs[item_id])
                stats.profile_documents.add(self._report_name(metadata))
            else:
                run.tally.add_unassigned(item_id)
                stats.profile_unassigned.add(self._report_name(metadata))
        return fields

    def _add_section(self, metadata: dict[str, Any], site_read: _SiteRead) -> None:
        """Give a file its section and linking pages; the section of a navigation link to the file wins.

        On a profile site the file also gets the profile keys, and an area overrides its section. A library
        list value stored under one of these names moves to its `list_` name.
        """
        item_id = metadata.get('id')
        document = site_read.walk.documents.get(item_id)
        pages = list(document.linked_from) if document else []
        section = site_read.document_sections.get(item_id) or site_read.navigation.first_section(pages)
        site_fields = _section_metadata(section, pages)
        run = self._profile_run
        profile_on = run is not None and run.state != STATE_OFF
        for key in (*site_fields, *RELATION_KEYS, *(PROFILE_KEYS if profile_on else ())):
            if key in metadata:
                metadata[f"list_{key}"] = metadata.pop(key)
        metadata.update(site_fields)
        if profile_on:
            metadata.update(self._profile_file_fields(metadata, run))
        if document:
            stats = self.get_indexing_stats() or self._init_indexing_stats()
            stats.documents_from_site_pages.add(self._report_name(metadata))

    def _site_page_documents(self, kwargs: dict[str, Any], site_read: _SiteRead, library,
                             listed_ids: set) -> Generator[Document, None, None]:
        """The pages the walk read, then the linked files the file loop did not look at.

        The linked files pass the extension filters by the rules of the file listing, then the library
        join and its categories filter when the run has library lists.
        """
        stats = self.get_indexing_stats() or self._init_indexing_stats()
        for page in site_read.walk.pages:
            stats.site_pages_read.add(page.path)
            metadata = {
                'source_type': SITE_PAGE_SOURCE, 'id': page.page_id, 'title': page.title,
                'Name': page.path.rsplit('/', 1)[-1], 'Path': page.path, 'Link': page.url,
                'updated_on': page.modified,
                **_section_metadata(site_read.navigation.first_section([page.url]), page.linked_from)}
            run = self._profile_run
            if run is not None and run.read is not None and run.read.tags_areas:
                metadata.update(run.read.page_tags(page.page_id))
            self._note_relation_document(metadata)
            yield Document(page_content="", metadata=metadata)
        include = normalize_extension_filters(kwargs.get('include_extensions'))
        skip = normalize_extension_filters(kwargs.get('skip_extensions'))
        for item_id, document in site_read.walk.documents.items():
            if item_id in listed_ids:
                continue
            metadata = {**self._file_metadata(document.listing), 'source_type': SITE_PAGE_LINK_SOURCE}
            name = metadata['Name']
            if matches_extension_filter(name, skip) or (include and not matches_extension_filter(name, include)):
                self._track_skipped_document(name, reason="filtered")
                continue
            if library is not None and not self._apply_library_metadata(metadata, *library):
                continue
            self._add_section(metadata, site_read)
            self._note_relation_document(metadata)
            yield Document(page_content="", metadata=metadata)

    # ------------------------------------------------------------------ #
    #  Relations between documents                                         #
    # ------------------------------------------------------------------ #

    def _start_relations(self, site_read: _SiteRead) -> None:
        """Take the page links of the walk: from a page to the pages and files it links to."""
        run = self._relation_run
        if run is None:
            return
        run.active = True
        pages = {page.url: page for page in site_read.walk.pages}
        run.partial_page_ids = {pages[url].page_id for url in site_read.walk.partial_pages if url in pages}
        run.full_page_ids = {page.page_id for page in pages.values()} - run.partial_page_ids
        for page in pages.values():
            run.page_edges.update((pages[url].page_id, page.page_id) for url in page.linked_from if url in pages)
        for item_id, document in site_read.walk.documents.items():
            run.page_edges.update((pages[url].page_id, item_id) for url in document.linked_from if url in pages)
        for link in site_read.walk.unresolved_links:
            source = pages.get(link.source_url)
            run.unresolved.append((source.path.rsplit('/', 1)[-1] if source else link.source_url,
                                   link.url, link.text))

    def _note_relation_document(self, metadata: Dict[str, Any]) -> None:
        """Put a document of this run in the catalog its links are matched against."""
        run = self._relation_run
        entry = CatalogEntry.from_metadata(metadata) if run is not None and run.active else None
        if entry is None:
            return
        run.entries[entry.item_id] = entry
        candidates = candidates_of(metadata.get('related_documents'))
        if candidates:
            run.list_values[entry.item_id] = candidates
        if run.names and _is_pdf_file(metadata):
            run.pdf_ids.add(entry.item_id)

    def _read_pdf_sections(self, document: Document, content: bytes) -> None:
        """Keep the links of the related section of a PDF that this run downloaded, and their count on its row."""
        run = self._relation_run
        item_id = document.metadata.get('id')
        if run is None or not run.active or item_id not in run.pdf_ids:
            return
        try:
            links = section_links(content, run.names)
        except Exception as e:  # noqa: BLE001 - pymupdf raises several types, and one PDF must not stop the run
            logger.warning("The related section of a PDF could not be read: %s", type(e).__name__)
            with run.lock:
                run.pdf_unreadable += 1
            return
        # The mark and the links are set only after a good read, so a PDF that failed is read again by
        # the next run and keeps the links of the last good one
        document.metadata['related_sections_read'] = run.signature
        # The map keeps no entry for a PDF with no link; this count tells that PDF from one the map cut
        document.metadata['related_sections_links'] = len(links)
        with run.lock:
            run.pdf_links[item_id] = links

    def _save_index_generator(self, *args, **kwargs):
        result = super()._save_index_generator(*args, **kwargs)
        run = self._relation_run
        if run is None:
            return result
        try:
            self._join_relations(run, kwargs.get('index_name'))
        except Exception as e:  # noqa: BLE001 - a failed join leaves the corpus as indexed and the old map in place
            logger.warning("The links between documents could not be computed: %s", type(e).__name__)
            run.related = run.referenced = run.encoded = None
            stats = self.get_indexing_stats() or self._init_indexing_stats()
            stats.add_source_warning("Links between documents could not be computed, so the relation "
                                     "metadata keeps its last values")
        return result

    def _join_relations(self, run: _RelationRun, index_name: Optional[str]) -> None:
        """Match the links of the run to its documents, then build the map and the two stored lists."""
        stats = self.get_indexing_stats() or self._init_indexing_stats()
        run.index_name = index_name
        if not run.active:
            # No map is recorded and no row is stamped: the last map stays, with the PDF links that
            # unchanged PDFs rely on
            return
        profile_read = self._profile_run.read if self._profile_run is not None else None
        catalog = Catalog.build(run.entries.values(), profile_read.page_urls if profile_read is not None else None)
        edges = {edge for edge in run.page_edges if edge[0] in run.entries and edge[1] in run.entries}

        def follow(source_id: str, url: str, text: str) -> None:
            found = catalog.match(url, text)
            if found.item_id:
                edges.add((source_id, found.item_id))
                return
            name = run.entries[source_id].name or source_id
            stats.related_links_unmatched.add(f"{name}: {describe_link(url, text)} ({found.reason})")

        for source_id, candidates in run.list_values.items():
            for url, text in candidates:
                follow(source_id, url, text)
        pdf_links: Dict[str, list] = {}
        for source_id in sorted(run.pdf_ids):
            links = run.pdf_links.get(source_id)
            if links is None:
                # Not downloaded in this run: its links are those the last good run read
                links = self._previous_pdf_links(run).get(source_id, [])
            pdf_links[source_id] = links
            for url, text in links:
                follow(source_id, url, text)
        for page_name, url, text in run.unresolved:
            stats.related_links_unmatched.add(
                f"{page_name}: {describe_link(url, text)} ({REASON_NOT_FOUND})")
        if run.pdf_unreadable:
            stats.add_source_warning(f"The related section of {run.pdf_unreadable} PDF(s) could not be read")
        run.joined_pdf_links = pdf_links
        run.related, run.referenced = build_relations(edges)
        run.encoded, warnings = encode_map(run.related, pdf_links)
        for warning in warnings:
            stats.add_source_warning(warning)

    def _previous_map(self, run: _RelationRun) -> tuple:
        """(edges, PDF section links) the last good run recorded, by document id; empty when no map is stored.

        Read once for the run: the unchanged-row check, the join and the stamp step ask, some from several threads.
        """
        with run.lock:
            if run.previous_pdf_links is None:
                meta = self.get_index_meta(run.index_name) if run.index_name else None
                stored = self._stored_run_fact((meta or {}).get('metadata') or {}, 'relation_map')
                decoded = decode_map(stored)
                run.previous_edges = decoded.edges if decoded else {}
                run.previous_pdf_links = decoded.pdf_links if decoded else {}
            return run.previous_edges, run.previous_pdf_links

    def _previous_pdf_links(self, run: _RelationRun) -> Dict[str, list]:
        """The PDF section links the last good run recorded, by document id; none when no map is stored."""
        return self._previous_map(run)[1]

    def _relation_map_to_record(self) -> Optional[Dict[str, Any]]:
        run = self._relation_run
        return run.encoded if run is not None else None

    def _restamp_unchanged_rows(self):
        super()._restamp_unchanged_rows()
        run = self._relation_run
        if run is None or run.related is None or not run.index_name:
            return
        stats = self.get_indexing_stats() or self._init_indexing_stats()
        try:
            short = self._stamp_relations(run)
        except Exception as e:  # noqa: BLE001 - the corpus is published; the next run writes what is missing
            logger.error("The links between documents could not be written to the index: %s", type(e).__name__)
            stats.add_source_warning("Links between documents could not be written to the index; "
                                     "the next index run writes them")
            return
        if short:
            stats.add_source_warning("Links between documents could not be written to some rows of the index; "
                                     "the next index run writes them")

    def _stamp_relations(self, run: _RelationRun) -> int:
        """Write `related_docs` and `referenced_by` onto the rows whose stored values differ; the rows left short.

        The links of the run first meet the links the rows hold: the ones the run could not judge stay
        (`merge_links`), and the map the run records is the merged one. Every row of the index gets the
        merged pair, the rows of documents this run did not read too. The stamp merges keys, so a document
        that lost its last link gets an empty string. The row that stands for each document is written
        after the other chunks of its group, and a group whose other chunks fell short leaves it as it
        was, so the next run writes the group again. When the rows cannot be read or merged the run
        records no map, so the last one stays.
        """
        try:
            indexed = self._get_indexed_data(run.index_name)
            self._merge_stored_links(run, indexed)
        except Exception:
            run.encoded = None
            raise
        # The change check reads the row that stands for the document (`entry['id']`) only. That row is
        # written last, after every other chunk of its group, so a batch that failed leaves it with the old
        # values and the next run writes the group again
        groups: Dict[tuple, tuple] = {}
        for key, entry in indexed.items():
            stored = entry.get('metadata') or {}
            wanted = (stored_form(run.related.get(key, ())), stored_form(run.referenced.get(key, ())))
            if wanted != tuple(str(stored.get(name) or '') for name in RELATION_KEYS):
                chunks = [str(row) for row in entry.get('all_chunks') or []]
                lead = str(entry['id']) if entry.get('id') is not None else (chunks[0] if chunks else None)
                if lead is None:
                    continue
                rest, leads = groups.setdefault(wanted, ([], []))
                rest.extend(row for row in chunks if row != lead)
                leads.append(lead)
        # An adapter that keeps the base stamp writes nothing by design, so a short count there is no
        # failure and the next run would not write the links either
        has_stamp = type(self.vector_adapter).stamp_source_target is not VectorStoreAdapter.stamp_source_target
        short = 0
        for values, (rest, leads) in groups.items():
            metadata = dict(zip(RELATION_KEYS, values))
            # The adapter catches every batch error and returns the rows it wrote, so zero is a failed
            # stamp too
            written = self.vector_adapter.stamp_source_target(self, rest, metadata) if rest else 0
            if has_stamp and written < len(rest):
                short += 1
                continue
            written = self.vector_adapter.stamp_source_target(self, leads, metadata)
            if has_stamp and written < len(leads):
                short += 1
        return short

    def _merge_stored_links(self, run: _RelationRun, indexed: Dict[str, Any]) -> None:
        """Keep the stored links this run could not judge, then build the pairs and the map the run records."""
        rows = {key: entry.get('metadata') or {} for key, entry in indexed.items()}
        stored, _ = stored_edges(rows, self._previous_map(run)[0])
        merged = merge_links(
            ((source, target) for source, targets in run.related.items() for target in targets),
            ((source, target) for source, targets in stored.items() for target in targets),
            set(run.entries), run.full_page_ids, run.partial_page_ids, set(rows))
        related, referenced = build_relations(merged)
        encoded, warnings = encode_map(related, run.joined_pdf_links)
        run.related, run.referenced, run.encoded = related, referenced, encoded
        stats = self.get_indexing_stats() or self._init_indexing_stats()
        for warning in warnings:
            stats.add_source_warning(warning)

    @tool_group('read')
    def get_related_documents(self, index_name: str, document: str, depth: int = 1):
        """Lists the documents linked to or from a document of an index built with Include site pages.

        Starts from one indexed document (its item id, its stored URL or its file name) and follows the
        links recorded by the last index run: depth 1 gives the documents it links to and the documents
        that link to it, depth 2 also the ones linked to those. Each result has its name, URL, section,
        depth and direction (related or referenced_by). At most 100 documents come back.
        """
        if isinstance(depth, bool) or depth not in (1, 2):
            raise SitePagesSettingError("depth must be 1 or 2.")
        if not isinstance(index_name, str) or not index_name.strip() or not isinstance(document, str) \
                or not document.strip():
            raise SitePagesSettingError("get_related_documents requires a non-empty index_name and document.")
        meta = self.get_index_meta(index_name)
        if not meta:
            raise SitePagesSettingError(f"Index '{index_name}' not found. {self._available_indexes_note()}")
        metadata = meta.get('metadata') or {}
        scope = self._stored_last_run_scope(metadata) or {}
        decoded = decode_map(self._stored_run_fact(metadata, 'relation_map'))
        if not scope.get('include_site_pages') or decoded is None:
            raise SitePagesSettingError(
                f"Index '{index_name}' holds no document relations. Index it with Include site pages on.")
        indexed = self._get_indexed_data(index_name)
        rows = {key: entry.get('metadata') or {} for key, entry in indexed.items()}
        catalog = Catalog.build(entry for entry in (CatalogEntry.from_metadata(row) for row in rows.values())
                                if entry is not None)
        text = document.strip()
        start = text if text in rows else catalog.match(text, text).item_id
        if start is None:
            raise SitePagesSettingError(f"The document '{text[:120]}' is not in index '{index_name}' "
                                        "(or its name matches several documents; use its item id).")
        # The rows hold every link of a document and the map at most MAX_MAP_EDGES, so the map is read only
        # for a row without the key, and a cut map can hide links only there
        edges, used_map = stored_edges(rows, decoded.edges)
        # An id with no row is not an answer, so it must not count toward the cap of the walk
        edges = {source: [target for target in targets if target in rows]
                 for source, targets in edges.items() if source in rows}
        found, truncated = related_of(edges, start, depth)
        truncated = truncated or bool(decoded.capped and used_map)
        related = [{"id": item_id, "name": rows[item_id].get('Name', ''), "url": rows[item_id].get('Link', ''),
                    "section_path": rows[item_id].get('section_path', ''), "depth": level, "direction": direction}
                   for item_id, level, direction in found]
        return {"document": {"id": start, "name": rows.get(start, {}).get('Name', '')},
                "depth": depth, "related": related, "truncated": truncated}

    # ------------------------------------------------------------------ #
    #  OneNote helpers                                                     #
    # ------------------------------------------------------------------ #

    def _library_join_context(self, library_lists=None, metadata_fields=None, categories=None, link_column=""):
        """(settings, index, counts) when the index_data call sets library_lists, else None.
        The lists are read once per run. The index keeps the address in `link_column` of each item."""
        settings = LibrarySettings.from_settings(library_lists, metadata_fields, categories)
        if not settings.enabled:
            return None
        self._log_tool_event(message="Reading the library lists", tool_name="loader")
        index = build_index(self._backend.library_list_client(), settings, link_column)
        counts = JoinCounts(list_items=len(index.entries), unresolved_fields=len(index.unresolved_fields))
        if index.unresolved_fields:
            logging.warning("[SP-library] %d metadata field setting(s) match no field of the lists",
                            len(index.unresolved_fields))
        if settings.categories and not has_categories(index):
            raise LibraryMetadataError(
                "The categories filter needs a list field stored as `category`, and none of the library lists "
                f"has one. {CATEGORY_MAPPING_HINT}")
        self._log_tool_event(
            message=f"Library lists read: {len(index.entries)} items", tool_name="loader")
        return settings, index, counts

    def _apply_library_metadata(self, metadata: dict, settings: LibrarySettings,
                                index: LibraryIndex, counts: JoinCounts) -> bool:
        name = report_label(metadata)
        if not apply_library_metadata(metadata, index, settings, counts):
            self._track_skipped_document(name, reason="filtered")
            return False
        status = metadata.get('metadata_status')
        if status != STATUS_OK:
            stats = self.get_indexing_stats() or self._init_indexing_stats()
            target = (stats.documents_metadata_ambiguous if status == STATUS_AMBIGUOUS
                      else stats.documents_without_metadata)
            target.add(name)
        return True

    @tool_group('read')
    def list_library_categories(self, library_lists: List[str], metadata_fields: Optional[List[str]] = None):
        """Lists the category values used in the library lists, with the number of items in each.

        Reads the items of the given library lists and returns the distinct values of the field
        stored as `category`, most used first. Use these values for index_data's categories
        parameter. Also returns the metadata field names each list provides, so index_data's
        metadata_fields parameter can map them (e.g. `["*", "area=category"]`).
        """
        self._sync_backend_context()
        settings = LibrarySettings.from_settings(library_lists, metadata_fields)
        if not settings.enabled:
            raise ToolException("Pass the names of the library lists to read (library_lists).")
        index = build_index(self._backend.library_list_client(), settings)
        fields = sorted({key for entry in index.entries for key in entry.metadata})
        result = {
            "lists": list(settings.lists),
            "items": len(index.entries),
            "metadata_fields": fields,
            "categories": category_values(index),
        }
        if index.unresolved_fields:
            result["unresolved_metadata_fields"] = sorted(index.unresolved_fields)
        if 'category' not in fields:
            result["note"] = f"No field is stored as `category`. {CATEGORY_MAPPING_HINT}"
        return result

    def _onenote_base_loader(
        self,
        cfg: dict,
    ) -> Generator[Document, None, None]:
        """Enumerate OneNote pages according to *cfg* and yield Document stubs.

        Each stub carries page metadata but no content; content is fetched
        lazily in ``_extend_data()`` via the ``source_type == 'onenote'`` marker.

        *cfg* is the dict produced by :meth:`_parse_onenote_filter`.
        """
        self._log_tool_event(
            message="Starting OneNote pages enumeration", tool_name="loader")
        try:
            # ── Build the list of (notebook_id, section_id, allowed_page_ids) ─
            # allowed_page_ids == None means "all pages in this section"
            work_items: list = []   # list of (section_id, allowed_page_ids | None)

            nb_filter: list = cfg.get("notebooks", [])

            if nb_filter:
                for nb_entry in nb_filter:
                    nb_id: str = nb_entry.get("id", "")
                    if not nb_id:
                        continue
                    sec_filter: list = nb_entry.get("sections", [])
                    if sec_filter:
                        for sec_entry in sec_filter:
                            sec_id: str = sec_entry.get("id", "")
                            if not sec_id:
                                continue
                            page_ids = sec_entry.get("pages") or None  # None = all
                            work_items.append((sec_id, page_ids))
                    else:
                        # All sections in this notebook
                        try:
                            for sec in self._backend.onenote_get_sections(nb_id):
                                work_items.append((sec["id"], None))
                        except Exception as exc:
                            logging.warning(
                                "Failed to get sections for notebook '%s': %s", nb_id, exc)
            else:
                # No filter — all notebooks on the site
                try:
                    notebooks = self._backend.onenote_get_notebooks()
                except Exception as exc:
                    raise ToolException(
                        f"Failed to list OneNote notebooks: {exc}") from exc
                for nb in notebooks:
                    nb_id = nb.get("id", "")
                    if not nb_id:
                        continue
                    try:
                        for sec in self._backend.onenote_get_sections(nb_id):
                            work_items.append((sec["id"], None))
                    except Exception as exc:
                        logging.warning(
                            "Failed to get sections for notebook '%s': %s", nb_id, exc)

            total = len(work_items)
            self._log_tool_event(
                message=f"Found {total} OneNote section(s) to enumerate",
                tool_name="loader",
            )

            for idx, (sec_id, allowed_page_ids) in enumerate(work_items, 1):
                self._log_tool_event(
                    message=f"Loading OneNote pages from section {idx}/{total}: {sec_id}",
                    tool_name="loader",
                )
                try:
                    pages = self._backend.onenote_get_pages(sec_id, limit=1000)
                except Exception as exc:
                    logging.warning(
                        "Failed to get pages for section '%s': %s", sec_id, exc)
                    continue

                for page in pages:
                    page_id = page.get("id", "")
                    if allowed_page_ids is not None and page_id not in allowed_page_ids:
                        continue
                    metadata = {
                        "source_type": "onenote",
                        "id": page_id,
                        "title": page.get("title", ""),
                        "webUrl": page.get("webUrl", ""),
                        "contentUrl": page.get("contentUrl", ""),
                        "updated_on": page.get("lastModifiedDateTime", ""),
                        "created_on": page.get("createdDateTime", ""),
                        "section_id": sec_id,
                    }
                    # Pre-populate the attachment list so _dependents_diverged
                    # and _process_document share a single Graph call per page
                    # instead of each fetching independently.
                    if cfg.get("include_attachments", False) and hasattr(
                        self._backend, "onenote_list_attachments"
                    ):
                        try:
                            metadata["_attachments_data"] = (
                                self._backend.onenote_list_attachments(page_id) or []
                            )
                        except Exception as exc:
                            logging.warning(
                                "Failed to list attachments for OneNote page '%s': %s",
                                page_id, exc,
                            )
                    yield Document(page_content="", metadata=metadata)
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to enumerate OneNote pages: {e}"
            ) from e

    def _extend_data(self, documents: Generator[Document, None, None]):
        self._sync_backend_context()
        for document in documents:
            # ── OneNote page ──────────────────────────────────────────
            if document.metadata.get("source_type") == "onenote":
                page_id = document.metadata.get("id", "")
                try:
                    cfg = getattr(self, '_onenote_cfg', {})
                    capture_images = cfg.get('capture_images', True)
                    if capture_images:
                        # Use the internal method directly so raw_bytes and the
                        # original 'type' field are preserved for the indexing
                        # pipeline.  The public onenote_read_page_items() strips
                        # those fields before returning to LLM tool callers.
                        items = self._backend._onenote_parse_page_items(
                            page_id=page_id,
                            capture_images=True,
                            include_attachments=False,
                            read_attachment_content=False,
                        )

                        for idx, item in enumerate(items):
                            raw_bytes: bytes = item.get('raw_bytes')
                            if raw_bytes and item.get('type') == 'image':
                                description: str = item.get('description', '')
                                filename: str = item.get('filename') or f"image_{idx}.jpg"
                                img_id = f"img_{page_id}_{idx}"
                                document.metadata.setdefault(
                                    IndexerKeywords.DEPENDENT_DOCS.value, []
                                ).append(img_id)

                                content_bytes = description.encode('utf-8') if (
                                            capture_images and description) else raw_bytes
                                content_filename = filename.rsplit('.', 1)[0] + '.txt' if (
                                            capture_images and description) else filename

                                yield Document(
                                    page_content=description,
                                    metadata={
                                        IndexerKeywords.CONTENT_IN_BYTES.value: content_bytes,
                                        IndexerKeywords.CONTENT_FILE_NAME.value: content_filename,
                                        'id': img_id,
                                        'source_type': 'onenote_image',
                                        'page_id': page_id,
                                        'page_title': document.metadata.get('title', ''),
                                        'source': document.metadata.get('webUrl', ''),
                                        'filename': filename,
                                        'alt': item.get('alt', ''),
                                        'updated_on': document.metadata.get('updated_on', ''),
                                        IndexerKeywords.PARENT.value: page_id,
                                        DEPENDENT_DOC_META_KEY: True,
                                    },
                                )

                    page_text = self._backend.onenote_get_page_content(page_id)
                    document.metadata[IndexerKeywords.CONTENT_IN_BYTES.value] = (
                        page_text.encode("utf-8")
                    )
                    document.metadata[IndexerKeywords.CONTENT_FILE_NAME.value] = (
                        f"{page_id}.html"
                    )
                except Exception as e:
                    logging.error("Failed while parsing OneNote page '%s': %s", page_id, e)
                    self._track_download_failure(document)
                yield document

            # ── Site page ─────────────────────────────────────────────
            elif document.metadata.get("source_type") == SITE_PAGE_SOURCE:
                page_id = document.metadata.get("id", "")
                try:
                    content = self._site_pages_html[page_id].encode("utf-8")
                except (KeyError, UnicodeError) as e:
                    logging.error("Failed while reading a site page: %s", type(e).__name__)
                    self._track_download_failure(document)
                else:
                    document.metadata[IndexerKeywords.CONTENT_IN_BYTES.value] = content
                    document.metadata[IndexerKeywords.CONTENT_FILE_NAME.value] = f"{page_id}.html"
                yield document

            # ── SharePoint file ───────────────────────────────────────
            else:
                file_path = document.metadata.get('Path') or document.metadata.get('file_path')
                if file_path:
                    try:
                        # Pass the full path — load_file_content_in_bytes will
                        # extract the drive ID from a Graph-style path
                        # (e.g. "/drives/{id}/root:/folder/file.txt") or fall
                        # back to the default drive for server-relative paths.
                        content_bytes = self._backend.load_file_content_in_bytes(file_path)
                        document.metadata[IndexerKeywords.CONTENT_IN_BYTES.value] = content_bytes
                        self._read_pdf_sections(document, content_bytes)
                        file_name = document.metadata.get('Name', file_path)
                        _, ext = os.path.splitext(file_name)
                        if ext:
                            document.metadata[IndexerKeywords.CONTENT_FILE_NAME.value] = file_name
                    except Exception as e:
                        logging.error("Failed while loading file content '%s': %s", file_path, e)
                        self._track_download_failure(document)
                yield document

    @staticmethod
    def _onenote_attachment_passes_filters(
        att_name: str,
        include_patterns: list,
        skip_patterns: list,
    ) -> bool:
        """Return True when the attachment name satisfies the OneNote
        include/skip glob filters (`*` wildcard, case-insensitive)."""
        if include_patterns and not any(
            re.match(re.escape(pattern).replace(r'\*', '.*') + '$', att_name, re.IGNORECASE)
            for pattern in include_patterns
        ):
            return False
        if skip_patterns and any(
            re.match(re.escape(pattern).replace(r'\*', '.*') + '$', att_name, re.IGNORECASE)
            for pattern in skip_patterns
        ):
            return False
        return True

    def _site_metadata_diverged(self, document: Document, idx_data) -> bool:
        """True when an unchanged item must be stored again for its site metadata.

        The linked-file source type is compared in every run, the sections and linking pages only in a
        run with site pages. A PDF of such a run is stored again when its section links were read with
        other section names, or never, or when the stored map holds no links for it although its row
        counts some (the map keeps the links of the first PDFs only). The relation lists themselves never
        count: the stamp writes them.

        On a profile site the profile keys count too, by the state of the run: `ok` compares them, `partial`
        does for a document with an area (one it leaves Unassigned is never stored again), `fallback` compares
        only the linking pages (none when the walk was incomplete), and `off` stores a row
        again that still holds the profile's country_variant.
        """
        current = document.metadata
        stored = idx_data.get('metadata') or {}
        # A file that moved into or out of the file listing needs its new source type, or the change
        # check keeps reporting it
        if ((stored.get('source_type') == SITE_PAGE_LINK_SOURCE)
                != (current.get('source_type') == SITE_PAGE_LINK_SOURCE)):
            return True
        run = self._relation_run
        if (run is not None and run.names and current.get('id') in run.pdf_ids
                and str(stored.get('related_sections_read') or '') != run.signature):
            # Its section links were read with other names, or never: download it again
            return True
        if (run is not None and run.names and current.get('id') in run.pdf_ids
                and current.get('id') not in self._previous_pdf_links(run)
                and str(stored.get('related_sections_links')) != '0'):
            # The stored map dropped this PDF at its cap: without its links the join would erase its edges.
            # A PDF the last read found no link in has no map entry by design and stays as it is
            return True
        profile = self._profile_run
        if (profile is not None and profile.state == STATE_OFF
                and stored.get('country_variant') and not current.get('country_variant')):
            # The profile was turned off: only the profile writes country_variant, and the area keys must go
            return True
        if self._navigation_unreadable is None or 'section_path' not in current:
            return False
        state = profile.state if profile is not None else None
        if state == STATE_FALLBACK and profile.walk_incomplete:
            # A page that could not be read leaves its files without that linking page in this run, so a
            # compare would store each tagged file again without its area keys
            return False
        tagged = state in (STATE_OK, STATE_PARTIAL) and current.get('area') != UNASSIGNED
        # A fallback keeps the tags of the last good run, and so does a partial run for a document it leaves
        # Unassigned: that document may sit on the area page it could not read, so even its linking pages
        # (which lack that page) must not store it again
        keys = [] if state == STATE_PARTIAL and not tagged else ['linked_from']
        if state != STATE_FALLBACK and (tagged or state != STATE_PARTIAL):
            if state in (STATE_OK, STATE_PARTIAL):
                keys += PROFILE_KEYS
            # An unreadable navigation must not replace the sections an earlier run stored
            if tagged or not self._navigation_unreadable or 'section_path' not in stored:
                keys += ['section_path', 'section']
        current = stored_metadata_form(current)
        return any(str(stored.get(key) or '') != str(current.get(key) or '') for key in keys)

    def _run_facts_to_record(self) -> Optional[Dict[str, Any]]:
        """The area tree of a run on a profile site; None for any other site, so the stored tree stays."""
        run = self._profile_run
        if run is None:
            return None
        return {'site_profile_tree': build_tree(
            run.profile, run.state, run.read.reason if run.read else '', run.read, run.tally)}

    def _dependents_diverged(self, document: Document, idx_data) -> bool:
        if self._site_metadata_diverged(document, idx_data):
            return True
        # OneNote pages mix two dep types in dependent_docs: attachments
        # (attach_*, emitted from _process_document) and inline images
        # (img_page_id_idx, emitted from _extend_data). Images are derived from
        # the page content and are re-emitted whenever the parent's updated_on
        # changes — so diff only the attach_* subset here.
        if document.metadata.get('source_type') != 'onenote':
            return False
        cfg: dict = getattr(self, '_onenote_cfg', {}) or {}
        if not cfg.get('include_attachments', False):
            return False
        if '_attachments_data' not in document.metadata:
            return False
        stored_attach = {
            s for s in (idx_data.get(IndexerKeywords.DEPENDENT_DOCS.value, []) or [])
            if isinstance(s, str) and s.startswith('attach_')
        }
        attachments = document.metadata.get('_attachments_data') or []
        skip_patterns: list = cfg.get('skip_extensions', []) or []
        include_patterns: list = cfg.get('include_extensions', []) or []
        current = set()
        for attachment in attachments:
            att_name: str = attachment.get('name', '') or ''
            download_url: str = attachment.get('download_url', '') or ''
            resource_id: str = attachment.get('resource_id') or att_name
            if not att_name or not download_url:
                continue
            if not self._onenote_attachment_passes_filters(
                att_name, include_patterns, skip_patterns
            ):
                continue
            current.add(f"attach_{resource_id}")
        return current != stored_attach

    def _process_document(self, base_document: Document) -> Generator[Document, None, None]:
        """Yield dependent documents for a OneNote page:
        - One Document per file attachment (when include_attachments=True)

        Image documents are now yielded directly from _extend_data to avoid
        storing raw bytes in page document metadata.
        Requires Graph API delegated access (token + scopes).
        """
        if base_document.metadata.get('source_type') != 'onenote':
            return

        page_id = base_document.metadata.get('id', '')
        page_web_url = base_document.metadata.get('webUrl', '')
        page_updated_on = base_document.metadata.get('updated_on', '')
        page_title = base_document.metadata.get('title', '')
        cfg: dict = getattr(self, '_onenote_cfg', {})

        # ── File attachments → one Document each ──────────────────────
        if not cfg.get('include_attachments', False):
            return

        if not hasattr(self._backend, 'onenote_list_attachments'):
            raise ToolException(
                "OneNote attachment indexing requires Graph API delegated access "
                "(token + scopes). REST-only backends do not support onenote_list_attachments."
            )

        skip_patterns: list = cfg.get('skip_extensions', [])
        include_patterns: list = cfg.get('include_extensions', [])

        # Prefer the attachment list already fetched in _onenote_base_loader;
        # fall back to a fresh Graph call for callers that bypass the loader.
        if '_attachments_data' in base_document.metadata:
            attachments = base_document.metadata.pop('_attachments_data') or []
        else:
            try:
                attachments = self._backend.onenote_list_attachments(page_id)
            except Exception as e:
                logging.error(
                    "Failed to list attachments for OneNote page '%s': %s", page_id, e
                )
                return

        for attachment in attachments:
            att_name: str = attachment.get('name', '')
            download_url: str = attachment.get('download_url', '')
            resource_id: str = attachment.get('resource_id') or att_name

            if not att_name or not download_url:
                continue

            if not self._onenote_attachment_passes_filters(
                att_name, include_patterns, skip_patterns
            ):
                logging.debug(
                    "Skipping OneNote attachment '%s' (filtered by include/skip patterns)",
                    att_name,
                )
                continue

            attachment_id = f"attach_{resource_id}"
            base_document.metadata.setdefault(
                IndexerKeywords.DEPENDENT_DOCS.value, []
            ).append(attachment_id)

            try:
                content_bytes = self._backend._onenote_download_attachment_bytes(
                    download_url, att_name
                )
            except Exception as e:
                logging.error(
                    "Failed to download OneNote attachment '%s' on page '%s': %s",
                    att_name, page_id, e,
                )
                continue

            yield Document(
                page_content='',
                metadata={
                    IndexerKeywords.CONTENT_IN_BYTES.value: content_bytes,
                    IndexerKeywords.CONTENT_FILE_NAME.value: att_name,
                    'id': attachment_id,
                    'source_type': 'onenote_attachment',
                    'page_id': page_id,
                    'page_title': page_title,
                    'source': page_web_url,
                    'filename': att_name,
                    'updated_on': page_updated_on,
                    IndexerKeywords.PARENT.value: page_id,
                    'type': 'attachment',
                },
            )

    # ------------------------------------------------------------------ #
    #  Tool registry                                                       #
    # ------------------------------------------------------------------ #

    @with_tool_groups
    def get_available_tools(self):
        return super().get_available_tools() + [
            {
                "name": "read_list",
                "description": self.read_list.__doc__,
                "args_schema": ReadList,
                "ref": self.read_list,
            },
            {
                "name": "get_list_item_attachments",
                "description": self.get_list_item_attachments.__doc__,
                "args_schema": GetListItemAttachments,
                "ref": self.get_list_item_attachments,
            },
            {
                "name": "read_list_item_attachment",
                "description": self.read_list_item_attachment.__doc__,
                "args_schema": ReadListItemAttachment,
                "ref": self.read_list_item_attachment,
            },
            {
                "name": "get_lists",
                "description": self.get_lists.__doc__,
                "args_schema": NoInput,
                "ref": self.get_lists,
            },
            {
                "name": "get_list_columns",
                "description": self.get_list_columns.__doc__,
                "args_schema": GetListColumns,
                "ref": self.get_list_columns,
            },
            {
                "name": "create_list_item",
                "description": self.create_list_item.__doc__,
                "args_schema": CreateListItem,
                "ref": self.create_list_item,
            },
            {
                "name": "list_library_categories",
                "description": self.list_library_categories.__doc__,
                "args_schema": ListLibraryCategories,
                "ref": self.list_library_categories,
            },
            {
                "name": "get_related_documents",
                "description": self.get_related_documents.__doc__,
                "args_schema": GetRelatedDocuments,
                "ref": self.get_related_documents,
            },
            {
                "name": "get_files_list",
                "description": self.get_files_list.__doc__,
                "args_schema": GetFiles,
                "ref": self.get_files_list,
            },
            {
                "name": "get_document_links",
                "description": self.get_document_links.__doc__,
                "args_schema": GetDocumentLinks,
                "ref": self.get_document_links,
            },
            {
                "name": "get_library_links",
                "description": self.get_library_links.__doc__,
                "args_schema": GetLibraryLinks,
                "ref": self.get_library_links,
            },
            {
                "name": "read_document",
                "description": self.read_file.__doc__,
                "args_schema": ReadDocument,
                "ref": self.read_file,
            },
            {
                "name": "upload_file",
                "description": self.upload_file.__doc__,
                "args_schema": UploadFile,
                "ref": self.upload_file,
            },
            {
                "name": "move_file",
                "description": self.move_file.__doc__,
                "args_schema": MoveFile,
                "ref": self.move_file,
            },
            {
                "name": "get_site_pages",
                "description": self.get_site_pages.__doc__,
                "args_schema": GetSitePages,
                "ref": self.get_site_pages,
            },
            {
                "name": "read_site_page",
                "description": self.read_site_page.__doc__,
                "args_schema": ReadSitePage,
                "ref": self.read_site_page,
            },
            {
                "name": "graph_request",
                "description": self.graph_request.__doc__,
                "args_schema": GraphRequest,
                "ref": self.graph_request,
            },
            {
                "name": "read_file_from_sharing_link",
                "description": self.read_file_from_sharing_link.__doc__,
                "args_schema": ReadFromSharingLink,
                "ref": self.read_file_from_sharing_link,
            },
            {
                "name": "read_file_from_url",
                "description": self.read_file_from_url.__doc__,
                "args_schema": ReadFromUrl,
                "ref": self.read_file_from_url,
            },
            # NOTE: add_attachment_to_list_item is intentionally excluded from available tools.
            # Microsoft Graph API has no endpoint for SharePoint list item attachments (v1.0 or beta),
            # and the SharePoint REST API path requires app-only ACS tokens which are frequently blocked
            # by tenant-level policy (DisableCustomAppAuthentication=True). The implementation is
            # preserved in case future Graph API support is added or tenant restrictions are lifted.
            # {
            #     "name": "add_attachment_to_list_item",
            #     "description": self.add_attachment_to_list_item.__doc__,
            #     "args_schema": AddAttachmentToListItem,
            #     "ref": self.add_attachment_to_list_item,
            # },
            # ── OneNote ───────────────────────────────────────────────
            {
                "name": "onenote_get_notebooks",
                "description": self.onenote_get_notebooks.__doc__,
                "args_schema": OnenoteGetNotebooksInput,
                "ref": self.onenote_get_notebooks,
            },
            {
                "name": "onenote_get_sections",
                "description": self.onenote_get_sections.__doc__,
                "args_schema": OnenoteGetSectionsInput,
                "ref": self.onenote_get_sections,
            },
            {
                "name": "onenote_get_pages",
                "description": self.onenote_get_pages.__doc__,
                "args_schema": OnenoteGetPagesInput,
                "ref": self.onenote_get_pages,
            },
            {
                "name": "onenote_get_page_content",
                "description": self.onenote_get_page_content.__doc__,
                "args_schema": OnenoteGetPageContentInput,
                "ref": self.onenote_get_page_content,
            },
            {
                "name": "onenote_read_page",
                "description": self.onenote_read_page.__doc__,
                "args_schema": OnenoteReadPageInput,
                "ref": self.onenote_read_page,
            },
            {
                "name": "onenote_read_page_items",
                "description": self.onenote_read_page_items.__doc__,
                "args_schema": OnenoteReadPageItemsInput,
                "ref": self.onenote_read_page_items,
            },
            {
                "name": "onenote_create_notebook",
                "description": self.onenote_create_notebook.__doc__,
                "args_schema": OnenoteCreateNotebookInput,
                "ref": self.onenote_create_notebook,
            },
            {
                "name": "onenote_create_section",
                "description": self.onenote_create_section.__doc__,
                "args_schema": OnenoteCreateSectionInput,
                "ref": self.onenote_create_section,
            },
            {
                "name": "onenote_create_page",
                "description": self.onenote_create_page.__doc__,
                "args_schema": OnenoteCreatePageInput,
                "ref": self.onenote_create_page,
            },
            {
                "name": "onenote_update_page",
                "description": self.onenote_update_page.__doc__,
                "args_schema": OnenoteUpdatePageInput,
                "ref": self.onenote_update_page,
            },
            {
                "name": "onenote_replace_page_content",
                "description": self.onenote_replace_page_content.__doc__,
                "args_schema": OnenoteReplacePageContentInput,
                "ref": self.onenote_replace_page_content,
            },
            {
                "name": "onenote_delete_page",
                "description": self.onenote_delete_page.__doc__,
                "args_schema": OnenoteDeletePageInput,
                "ref": self.onenote_delete_page,
            },
            {
                "name": "onenote_list_attachments",
                "description": self.onenote_list_attachments.__doc__,
                "args_schema": OnenoteListAttachmentsInput,
                "ref": self.onenote_list_attachments,
            },
            {
                "name": "onenote_read_attachment",
                "description": self.onenote_read_attachment.__doc__,
                "args_schema": OnenoteReadAttachmentInput,
                "ref": self.onenote_read_attachment,
            },
        ]


class SharepointIndexReader(SharepointApiWrapper):
    """The wrapper of the index read tools when no sign-in is available.

    It builds no SharePoint client, so a tool that reads the source has nothing to call. The toolkit factory picks it
    only for a selection of index read tools; no setting can turn it on.
    """

    @model_validator(mode='after')
    def build_backend(self):
        # The same name as the parent validator, so the parent one is replaced and builds no client.
        return self
