"""SharePoint Microsoft Graph API wrapper — **delegated access only**.

This wrapper is instantiated exclusively when an OAuth *token* **and** *scopes*
are provided (i.e. a delegated user-context token obtained via the Azure AD
OAuth flow).  It communicates directly with
``https://graph.microsoft.com/v1.0`` using plain ``requests`` calls — the
*office365-rest-python-client* library is **not** used here.

OAuth scopes (delegated): the SharePoint credential's list (``SHAREPOINT_SCOPE_DESCRIPTIONS`` in
``elitea_sdk/configurations/sharepoint.py``); by default the read-only ``Sites.Read.All``,
``Files.Read.All`` and ``Notes.Read.All``. Writes need the ReadWrite variants, and so do sharing
links (``/shares`` has no read-only permission).
"""
from __future__ import annotations

import base64
import logging
import math
import os
import re
import time
from typing import Any, Callable, Dict, Generator, Optional, List, Tuple, Union
from urllib.parse import quote, unquote, urlparse, parse_qs

import requests
from langchain_core.tools import ToolException

from ...runtime.utils.mcp_oauth import McpAuthorizationRequired
from ...runtime.utils.auth_refresh import renewed

from .base_wrapper import BaseSharepointWrapper
from .browser_url import NOT_A_FILE_URL_MESSAGE, SharepointFileUrl, parse_sharepoint_file_url
from .graph_retry import send_with_retry
from .models import OnenotePageItems, OnenoteTextItem, OnenoteImageItem, OnenoteAttachmentItem
from ..utils.content_parser import parse_file_content, parse_content_from_bytes
from ..utils.file_metadata import bound_read_result, describe_requested_range
from .read_guidance import build_excel_over_limit_response
from ...runtime.langchain.document_loaders.image_cache import ImageDescriptionCache
from ...runtime.langchain.document_loaders.EliteAExcelLoader import ExcelReadLimitExceeded
from ..utils.http_utils import (
    stream_download_to_tempfile,
    FileSizeLimitExceeded,
    EmptyFileError,
    DownloadError,
)

_GRAPH_BASE = "https://graph.microsoft.com/v1.0"
_GRAPH_HOST = "graph.microsoft.com"


def _is_graph_url(url) -> bool:
    """Is ``url`` an https URL of Microsoft Graph itself (the exact host, the default port)? Page content decides image
    URLs, so a host that merely contains the Graph name never receives the bearer."""
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(str(url))
        return parts.scheme == "https" and parts.hostname == _GRAPH_HOST and parts.port in (None, 443)
    except ValueError:
        return False
_SMALL_FILE_THRESHOLD = 4 * 1024 * 1024   # 4 MB — simple PUT
_CHUNK_SIZE = 5 * 1024 * 1024             # 5 MB chunks for resumable upload


def _format_oversize_message(file_name, max_bytes, is_image, *, actual_bytes=None):
    mb = 1024 * 1024
    limit_mb = max_bytes / mb
    scope = "images" if is_image else "files"
    if actual_bytes is None:
        size_clause = "it exceeds"
    else:
        actual_mb = math.ceil(actual_bytes / mb * 100) / 100
        size_clause = f"{actual_mb:.2f} MB exceeds"
    return (
        f"File '{file_name}' is too large: {size_clause} the "
        f"{limit_mb:.0f} MB limit for shared {scope}. "
        f"Try compressing it or sharing a smaller export."
    )


class SharepointGraphWrapper(BaseSharepointWrapper):
    """Graph-API-backed SharePoint wrapper for **delegated (user) access**.

    Args:
        site_url: Full SharePoint site URL, e.g.
                  ``https://contoso.sharepoint.com/sites/MySite`` or
                  ``https://contoso.sharepoint.com/teams/MyTeam``.
        token: Plain-text OAuth bearer token (delegated, user-context).
        scopes: List of OAuth scopes that were granted for this token.
                Stored for informational purposes; not used at runtime.
        elitea: Optional EliteA client for artifact resolution.
        llm: Optional LLM instance forwarded to the content parser.
    """

    def __init__(self, site_url: str, token: str, scopes: List[str],
                 elitea=None, llm=None,
                 token_fetcher=None,
                 host_token_fetcher=None,
                 client_id: Optional[str] = None,
                 oauth_discovery_endpoint: Optional[str] = None,
                 configuration_uuid: Optional[str] = None,
                 configuration_project_id: Optional[int] = None,
                 toolkit_id: Optional[int] = None,
                 toolkit_name: Optional[str] = None,
                 auto_refresh_token: Optional[bool] = None):
        self.site_url = site_url.rstrip('/')
        self._token = token
        self._scopes = scopes
        self.elitea = elitea
        self.llm = llm
        # #7916/#7918: tokens are renewed by the platform; the refresh token never reaches the run
        self._token_fetcher = token_fetcher
        self._host_token_fetcher = host_token_fetcher
        self._client_id = client_id
        self._oauth_discovery_endpoint = oauth_discovery_endpoint
        self._configuration_uuid = configuration_uuid
        self._configuration_project_id = configuration_project_id
        self._toolkit_id = toolkit_id
        self._auto_refresh_token = auto_refresh_token
        self._toolkit_name = toolkit_name
        # Lazily resolved and cached
        self.__site_id: Optional[str] = None
        self.__drive_id: Optional[str] = None
        self.__drives_cache: Optional[List[dict]] = None
        # Per-wrapper LRU cache for image → LLM-description dedup. Same bytes
        # (e.g. a logo repeated across pages or a screenshot embedded in many
        # attachments) reuse the prior description within this wrapper instance.
        self._image_cache = ImageDescriptionCache()

    # ------------------------------------------------------------------ #
    #  Low-level HTTP helpers                                              #
    # ------------------------------------------------------------------ #

    def _auth_headers(self, content_type: str = "application/json") -> dict:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
            "Content-Type": content_type,
        }

    def _raise_authorization_required(self, resp: "requests.Response") -> None:
        """Turn a rejected delegated token into the standard durable auth signal."""
        if not self._oauth_discovery_endpoint:
            resp.raise_for_status()
            return

        from ...configurations.sharepoint import SharepointConfiguration

        api_message = SharepointConfiguration._extract_api_error_message(resp)

        auth_error = SharepointConfiguration._build_mcp_authorization_required(
            message=(
                f"SharePoint delegated access token is invalid or expired: {api_message}. "
                "Please re-authorize to continue."
            ),
            site_url=self.site_url,
            oauth_discovery_endpoint=self._oauth_discovery_endpoint,
            scopes=self._scopes,
            status=resp.status_code,
            configuration_uuid=self._configuration_uuid,
            configuration_project_id=self._configuration_project_id,
            toolkit_id=self._toolkit_id,
            toolkit_name=self._toolkit_name,
            client_id=self._client_id,
            auto_refresh_token=self._auto_refresh_token,
        )
        # The LLM tool runner knows the exact leaf tool from BaseAction metadata.
        # Let it supply that name instead of presenting the SharePoint site URL.
        auth_error.tool_name = None
        raise auth_error

    def _raise_with_body(self, resp: "requests.Response") -> None:
        """Call raise_for_status() and include the Graph API response body in the
        exception message so callers can log the actual error code."""
        if resp.ok:
            return
        if resp.status_code == 401:
            self._raise_authorization_required(resp)
        try:
            body = resp.json()
        except Exception:
            body = resp.text
        logging.error("Graph API HTTP %s for %s: %s", resp.status_code, resp.url, body)
        resp.raise_for_status()

    def _try_refresh_token(self) -> bool:
        """Ask the platform for a Graph token other than the rejected one; True when the wrapper has it."""
        fresh = renewed(self._token, self._token_fetcher)
        if fresh is None:
            return False
        self._token = fresh
        return True

    def get_sharepoint_token(self, rejected: Optional[str] = None) -> Optional[str]:
        """A SharePoint REST token of the site's host (``AllSites.Read``) from the platform, or None."""
        if self._host_token_fetcher is None:
            return None
        try:
            return self._host_token_fetcher(rejected)
        except Exception:  # pylint: disable=W0718
            return None

    def _get(self, url: str, params: dict | None = None, retry_throttled: bool = False) -> dict:
        # Only listings retry a throttled answer: a retry of other reads would slow a failing call for nothing.
        def send() -> requests.Response:
            return requests.get(url, headers=self._auth_headers(), params=params, timeout=60)

        if retry_throttled:
            resp = send_with_retry(send)
        else:
            resp = send()
        if resp.status_code == 401 and self._try_refresh_token():
            resp = send_with_retry(send) if retry_throttled else send()
        self._raise_with_body(resp)
        return resp.json()

    def _get_raw(self, url: str, **kwargs) -> requests.Response:
        """GET with automatic 401 retry after token refresh. Returns the raw Response.

        Used for binary/HTML downloads and probe calls where the caller handles
        the response body directly (not JSON). Auth header is always injected from
        the current ``self._token`` so it stays fresh after a token refresh.
        """
        headers = dict(kwargs.pop('headers', None) or {})
        headers['Authorization'] = f"Bearer {self._token}"
        resp = requests.get(url, headers=headers, **kwargs)
        if resp.status_code == 401 and self._try_refresh_token():
            headers['Authorization'] = f"Bearer {self._token}"
            resp = requests.get(url, headers=headers, **kwargs)
        if resp.status_code == 401:
            self._raise_authorization_required(resp)
        return resp

    def _post(self, url: str, payload: dict) -> dict:
        resp = requests.post(url, headers=self._auth_headers(), json=payload, timeout=60)
        if resp.status_code == 401 and self._try_refresh_token():
            resp = requests.post(url, headers=self._auth_headers(), json=payload, timeout=60)
        self._raise_with_body(resp)
        return resp.json()

    def _delete(self, url: str) -> None:
        resp = requests.delete(url, headers=self._auth_headers(), timeout=30)
        if resp.status_code == 401 and self._try_refresh_token():
            resp = requests.delete(url, headers=self._auth_headers(), timeout=30)
        self._raise_with_body(resp)

    _GRAPH_METHODS = ("GET", "POST", "PATCH", "PUT", "DELETE")
    _GRAPH_MAX_CHARS = 20000
    _GRAPH_ERROR_CHARS = 1500
    _GRAPH_PATH_ERROR = ("path must be relative to https://graph.microsoft.com/v1.0 and start with '/', "
                         "e.g. '/drives/{drive_id}/root/children'")

    def graph_request(self, method: str, path: str, params: Optional[dict] = None,
                      body: Optional[dict] = None):
        """Call any Microsoft Graph v1.0 endpoint with this credential's token.

        ``path`` is relative to /v1.0; ``{site_id}`` and ``{drive_id}`` are filled from the toolkit site.
        """
        method = (method or "").upper()
        if method not in self._GRAPH_METHODS:
            raise ToolException(f"method must be one of {', '.join(self._GRAPH_METHODS)}")
        # Only a '..' path segment is traversal; a name like 'v1..2.txt' is fine
        if (not path.startswith("/") or path.startswith("//") or "://" in path
                or re.search(r"(^|/)\.\.(/|$)", path)):
            raise ToolException(self._GRAPH_PATH_ERROR)
        if "{site_id}" in path:
            path = path.replace("{site_id}", self._resolve_site_id())
        if "{drive_id}" in path:
            path = path.replace("{drive_id}", self._resolve_drive_id())
        url = f"{_GRAPH_BASE}{path}"

        def send():
            return requests.request(method, url, headers=self._auth_headers(), params=params or None,
                                    json=body if body is not None else None, timeout=60)
        resp = send()
        if resp.status_code == 401 and self._try_refresh_token():
            resp = send()
        if not resp.ok:
            if resp.status_code == 401:
                self._raise_with_body(resp)   # sign-in required: the platform's login prompt
            # Graph's own message ('invalidRequest: ...') is what lets the agent fix its path or body
            logging.error("Graph API HTTP %s for %s: %s", resp.status_code, resp.url, resp.text[:self._GRAPH_ERROR_CHARS])
            raise ToolException(f"Graph {method} {path} failed with HTTP {resp.status_code}: "
                                f"{resp.text[:self._GRAPH_ERROR_CHARS]}")
        if not resp.content:
            return {"status": resp.status_code}
        if len(resp.text) > self._GRAPH_MAX_CHARS:
            return {"status": resp.status_code, "truncated": True,
                    "text": resp.text[:self._GRAPH_MAX_CHARS],
                    "hint": "Response cut at 20000 characters; narrow it with params such as "
                            "{'$top': 20, '$select': 'id,name'}."}
        try:
            return resp.json()
        except ValueError:
            return {"status": resp.status_code, "text": resp.text}

    def _resolve_item(self, path: str) -> Tuple[str, dict]:
        """(drive_id, driveItem) for a server-relative file or folder path; raises ToolException if absent."""
        for did, remainder in self._resolve_drive_and_folder(path):
            url = f"{_GRAPH_BASE}/drives/{did}/root"
            if remainder:
                url += f":/{quote(remainder, safe='/')}"
            resp = self._get_raw(url, headers=self._auth_headers(), timeout=60)
            if resp.ok:
                return did, resp.json()
        raise ToolException(f"Path not found: '{path}'")

    def move_file(self, source_path: str, target_folder_path: str, new_name: Optional[str] = None,
                  replace: bool = False):
        """Move (and optionally rename) a file to another folder of the same document library.

        Args:
            source_path: Server-relative file path, e.g. '/sites/MySite/Shared Documents/a/report.docx'
            target_folder_path: Server-relative destination folder, same format as upload_file folder_path
            new_name: Optional new file name
            replace: If True, overwrite a file with the same name in the target; otherwise fail on conflict

        Returns:
            dict with {id, name, webUrl, path}
        """
        src_drive, item = self._resolve_item(source_path)
        if 'file' not in item:
            raise ToolException(f"'{source_path}' is not a file")
        dst_drive, folder = self._resolve_item(target_folder_path)
        if 'folder' not in folder:
            raise ToolException(f"'{target_folder_path}' is not a folder")
        if src_drive != dst_drive:
            raise ToolException(
                "Source and target are in different document libraries; move works within one library only.")
        body = {"parentReference": {"id": folder['id']}}
        if new_name:
            body["name"] = new_name
        conflict = "replace" if replace else "fail"
        result = self.graph_request(
            "PATCH", f"/drives/{src_drive}/items/{item['id']}",
            params={"@microsoft.graph.conflictBehavior": conflict}, body=body)
        return {
            'id': result.get('id'),
            'name': result.get('name'),
            'webUrl': result.get('webUrl'),
            'path': result.get('parentReference', {}).get('path', '') + '/' + result.get('name', ''),
        }

    def library_list_client(self):
        """Graph list reads for library mode with this delegated token (refreshed on a 401)."""
        from .library_metadata import GraphListClient
        return GraphListClient(
            self.site_url,
            get_token=lambda: self._token,
            refresh=self._try_refresh_token,
            on_unauthorized=self._raise_authorization_required,
        )

    # ------------------------------------------------------------------ #
    #  Site / Drive resolution (lazily cached)                            #
    # ------------------------------------------------------------------ #

    def _resolve_site_id(self) -> str:
        """Resolve and cache the Graph *site-id* for :attr:`site_url`."""
        if self.__site_id:
            return self.__site_id
        match = re.match(r'https?://([^/]+)(/.+)?', self.site_url)
        if not match:
            raise ToolException(f"Invalid site_url: {self.site_url}")
        hostname = match.group(1)
        site_path = (match.group(2) or '').strip('/')
        url = f"{_GRAPH_BASE}/sites/{hostname}:/{site_path}"
        _t = time.perf_counter()
        data = self._get(url)
        logging.debug("[SP-Graph][_resolve_site_id] %.3fs → %s", time.perf_counter() - _t, data.get('id', '?'))
        self.__site_id = data['id']
        return self.__site_id

    def _resolve_drive_id(self) -> str:
        """Return the id of the site's default document library drive."""
        if self.__drive_id:
            return self.__drive_id
        _t = time.perf_counter()
        data = self._get(f"{_GRAPH_BASE}/sites/{self._resolve_site_id()}/drive")
        logging.debug("[SP-Graph][_resolve_drive_id] %.3fs → %s", time.perf_counter() - _t, data.get('id', '?'))
        self.__drive_id = data['id']
        return self.__drive_id

    def _list_drives(self) -> List[dict]:
        """Return all document-library drives for the site (cached).

        Each entry is a Graph drive object with at least ``id``, ``name``,
        and ``webUrl`` fields.
        """
        if self.__drives_cache is not None:
            return self.__drives_cache
        _t = time.perf_counter()
        data = self._get(
            f"{_GRAPH_BASE}/sites/{self._resolve_site_id()}/drives",
            params={"$select": "id,name,webUrl"},
            retry_throttled=True,
        )
        self.__drives_cache = data.get('value', [])
        logging.debug(
            "[SP-Graph][_list_drives] %.3fs → %d drives: %s",
            time.perf_counter() - _t,
            len(self.__drives_cache),
            [d.get('name', '?') for d in self.__drives_cache])
        return self.__drives_cache

    def _resolve_drive_and_folder(self, folder_path: str, probe: bool = True) -> List[Tuple[str, str]]:
        """Resolve a server-relative *folder_path* to a list of ``(drive_id, drive_relative_folder)`` pairs.

        The method enumerates all document-library drives on the site and
        matches the first path segment (after the site prefix) against each
        drive's URL.  This correctly handles:

        * Default ``Shared Documents`` library::

            '/sites/MySite/Shared Documents/upload'
            → [(default_drive_id, 'upload')]

        * Non-default document libraries::

            '/sites/MySite/EliteA_test/subfolder'
            → [(elitea_test_drive_id, 'subfolder')]

            '/sites/MySite/EliteA_test'
            → [(elitea_test_drive_id, '')]

        * Bare subfolder name not matching any library (e.g. ``"test"``)::

            All drives are probed; every drive that contains the folder is
            returned so that results from multiple libraries are included.

            'test'  (exists in both EliteA_test and private_docs)
            → [(elitea_test_drive_id, 'test'), (private_docs_drive_id, 'test')]

        Falls back to the default drive (keeping the full cleaned path) when
        no drive matches and no probe succeeds, so existing callers that already
        pass a drive-relative path continue to work.

        With ``probe`` False only the library matches are returned: a path under no
        library gives an empty list, with no probe request and no default drive.
        """
        # Derive the site-relative path portion of the site URL
        # e.g. "https://tenant.sharepoint.com/sites/MySite" → "sites/MySite"
        #      "https://tenant.sharepoint.com/teams/MyTeam" → "teams/MyTeam"
        site_path = re.sub(r'^https?://[^/]+', '', self.site_url).strip('/')

        # Clean the incoming folder_path (strip leading slash, decode percent-encoding)
        folder_clean = unquote(folder_path).strip('/')

        # Strip the site prefix so we are left with:
        # "Shared Documents/upload" or "EliteA_test/subfolder"
        if folder_clean.lower().startswith(site_path.lower()):
            folder_clean = folder_clean[len(site_path):].lstrip('/')

        # Walk all drives and find every drive whose library name is a prefix match
        matched: List[Tuple[str, str]] = []

        for drive in self._list_drives():
            drive_weburl = unquote(drive.get('webUrl', ''))
            drive_full_path = re.sub(r'^https?://[^/]+', '', drive_weburl).strip('/')

            # Strip site prefix to get the library name segment
            if not drive_full_path.lower().startswith(site_path.lower()):
                continue
            drive_lib = drive_full_path[len(site_path):].lstrip('/')
            if not drive_lib:
                continue

            # Check if folder_clean starts with this library name (case-insensitive)
            folder_lower = folder_clean.lower()
            lib_lower = drive_lib.lower()
            if folder_lower == lib_lower or folder_lower.startswith(lib_lower + '/'):
                remainder = folder_clean[len(drive_lib):].lstrip('/')
                did = drive.get('id', '')
                if did:
                    matched.append((did, remainder))

        if matched:
            logging.debug(
                "_resolve_drive_and_folder: folder_path=%r → %d drive(s) matched",
                folder_path, len(matched),
            )
            return matched

        if not probe:
            return []

        # Fallback: no drive's library name matched the first path segment.
        # This happens when folder_clean is a bare subfolder name (e.g. "test")
        # that exists inside one or more non-default libraries.
        # Probe ALL drives to find every one that contains the folder.
        logging.debug(
            "[SP-Graph][_resolve_drive_and_folder] No direct match for %r — "
            "probing %d drives one by one (this makes 1 HTTP request per drive).",
            folder_path, len(self._list_drives()))
        encoded = quote(folder_clean, safe='/')
        probed: List[Tuple[str, str]] = []
        for drive in self._list_drives():
            did = drive.get('id', '')
            if not did:
                continue
            probe_url = f"{_GRAPH_BASE}/drives/{did}/root:/{encoded}"
            _t_probe = time.perf_counter()
            resp = self._get_raw(
                probe_url,
                params={"$select": "id,folder"},
                timeout=15,
            )
            logging.debug(
                "[SP-Graph][_resolve_drive_and_folder] probe drive %s (%s) → "
                "status=%d  %.3fs",
                drive.get('name', '?'), did, resp.status_code,
                time.perf_counter() - _t_probe)
            if resp.status_code == 200:
                item = resp.json()
                if 'folder' in item or 'id' in item:
                    logging.debug(
                        "_resolve_drive_and_folder: folder_path=%r found in drive_id=%s (probe)",
                        folder_path, did,
                    )
                    probed.append((did, folder_clean))

        if probed:
            return probed

        # Last resort: default drive, pass the path as-is (preserves old behaviour)
        logging.warning(
            "_resolve_drive_and_folder: no drive matched folder_path=%r; "
            "falling back to default drive with relative path=%r",
            folder_path, folder_clean,
        )
        return [(self._resolve_drive_id(), folder_clean)]

    def _resolve_list_id(self, list_title: str) -> str:
        """Resolve list display-name → Graph list id (case-insensitive)."""
        data = self._get(
            f"{_GRAPH_BASE}/sites/{self._resolve_site_id()}/lists",
            params={"$select": "id,displayName,name"})
        for lst in data.get('value', []):
            display = lst.get('displayName', lst.get('name', ''))
            if display.lower() == list_title.lower():
                return lst['id']
        raise ToolException(f"List '{list_title}' not found on site.")

    # ------------------------------------------------------------------ #
    #  Lists                                                               #
    # ------------------------------------------------------------------ #

    def read_list(self, list_title: str, limit: int = 1000):
        """Reads a specified List in sharepoint site. Number of list items is limited by limit (default is 1000)."""
        try:
            list_id = self._resolve_list_id(list_title)
            url = (f"{_GRAPH_BASE}/sites/{self._resolve_site_id()}/lists/"
                   f"{list_id}/items")
            params = {"$top": min(limit, 999), "$expand": "fields"}
            items: list = []
            next_link: Optional[str] = None
            while True:
                data = self._get(
                    next_link or url,
                    params=params if not next_link else None)
                for item in data.get('value', []):
                    items.append(item.get('fields', {}))
                    if len(items) >= limit:
                        return items
                next_link = data.get('@odata.nextLink')
                if not next_link:
                    break
            logging.info("%d items loaded from Graph API.", len(items))
            return items
        except ToolException:
            raise
        except Exception as e:
            logging.error("Graph read_list failed: %s", e)
            raise ToolException(f"Cannot read list '{list_title}': {e}")

    # Graph API template names to exclude from get_lists results
    # documentLibrary = Document Libraries, webPageLibrary = Site Pages
    EXCLUDED_LIST_TEMPLATES = {'documentLibrary', 'webPageLibrary'}

    def get_lists(self):
        """Returns all SharePoint lists available on the site with their titles, IDs, and descriptions.

        Note: Document Libraries and Site Pages are excluded from results.
        Use get_files() to access document library contents.
        """
        try:
            data = self._get(
                f"{_GRAPH_BASE}/sites/{self._resolve_site_id()}/lists",
                params={"$select": "id,displayName,description,list,createdDateTime"})
            result = []
            for lst in data.get('value', []):
                list_info = lst.get('list', {})
                if list_info.get('hidden', False):
                    continue
                # Skip non-list templates (Document Libraries, Site Pages, etc.)
                if list_info.get('template', '') in self.EXCLUDED_LIST_TEMPLATES:
                    continue
                result.append({
                    'Title': lst.get('displayName', ''),
                    'Id': lst.get('id', ''),
                    'Description': lst.get('description', ''),
                    'ItemCount': list_info.get('itemCount', 0),
                    'BaseTemplate': list_info.get('template', ''),
                })
            return result
        except ToolException:
            raise
        except Exception as e:
            logging.error("Graph get_lists failed: %s", e)
            raise ToolException(f"Cannot retrieve lists: {e}")

    @staticmethod
    def _detect_column_type(col: dict) -> str:
        """Infer a simplified column type string from a Graph API column descriptor."""
        if 'number' in col or 'currency' in col:
            return 'number'
        if 'boolean' in col:
            return 'boolean'
        if 'dateTime' in col:
            return 'dateTime'
        if 'choice' in col:
            return 'choice'
        return 'text'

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
        try:
            list_id = self._resolve_list_id(list_title)
            data = self._get(
                f"{_GRAPH_BASE}/sites/{self._resolve_site_id()}/lists/{list_id}/columns")
            result = []
            for col in data.get('value', []):
                if col.get('hidden', False) or col.get('readOnly', False):
                    continue
                if 'lookup' in col:
                    continue
                col_type = self._detect_column_type(col)
                column_info = {
                    'name': col.get('name', ''),
                    'displayName': col.get('displayName', col.get('name', '')),
                    'columnType': col_type,
                    'required': col.get('required', False),
                }
                if col_type == 'choice':
                    choices = col.get('choice', {}).get('choices', [])
                    if choices:
                        column_info['choice'] = {'choices': choices}
                result.append(column_info)
            return result
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"Get list columns failed: {e}") from e

    def create_list_item(self, list_title: str, fields: dict):
        """Create a new item in a SharePoint list."""
        if not list_title:
            raise ToolException("list_title is required")
        if not fields or not isinstance(fields, dict):
            raise ToolException("fields must be a non-empty dictionary")
        try:
            list_id = self._resolve_list_id(list_title)
            url = (f"{_GRAPH_BASE}/sites/{self._resolve_site_id()}/lists/"
                   f"{list_id}/items")
            data = self._post(url, {"fields": fields})
            return {
                'id': data.get('id', ''),
                'fields': data.get('fields', {}),
                'webUrl': data.get('webUrl', ''),
            }
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"Create list item failed: {e}") from e

    # ------------------------------------------------------------------ #
    #  Files — private helpers                                            #
    # ------------------------------------------------------------------ #

    def _validate_and_resolve_file_source(
        self,
        filepath: Optional[str],
        filedata: Optional[str],
        filename: Optional[str],
    ) -> tuple:
        """Validate file source args and return (file_bytes, actual_filename).

        Shared by upload_file() and add_attachment_to_list_item().
        Imports are done lazily to avoid circular dependencies.
        """
        from ..utils import get_file_bytes_from_artifact

        if not filepath and not filedata:
            raise ToolException("Either filepath or filedata must be provided")
        if filepath and filedata:
            raise ToolException("Cannot specify both filepath and filedata")
        if filedata and not filename:
            raise ToolException("filename is required when using filedata")

        if filepath:
            file_bytes, artifact_filename = get_file_bytes_from_artifact(self.elitea, filepath)
            return file_bytes, filename or artifact_filename
        return filedata.encode('utf-8'), filename

    def _upload_small_file(
        self, drive_id: str, safe_item_path: str, conflict: str,
        file_bytes: bytes, mime_type: str,
    ) -> dict:
        """PUT a small file (≤4 MB) directly to the drive item endpoint."""
        url = (
            f"{_GRAPH_BASE}/drives/{drive_id}/root:/{safe_item_path}:/content"
            f"?@microsoft.graph.conflictBehavior={conflict}"
        )
        resp = requests.put(
            url,
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": mime_type},
            data=file_bytes,
            timeout=120,
        )
        if resp.status_code == 401 and self._try_refresh_token():
            resp = requests.put(
                url,
                headers={"Authorization": f"Bearer {self._token}", "Content-Type": mime_type},
                data=file_bytes,
                timeout=120,
            )
        self._raise_with_body(resp)
        return resp.json()

    def _upload_large_file(
        self, drive_id: str, safe_item_path: str, conflict: str, file_bytes: bytes,
    ) -> dict:
        """Upload a large file (>4 MB) via a resumable upload session (5 MB chunks)."""
        session_url = (
            f"{_GRAPH_BASE}/drives/{drive_id}/root:/{safe_item_path}:/createUploadSession"
        )
        session = self._post(session_url, {"item": {"@microsoft.graph.conflictBehavior": conflict}})
        upload_url = session.get('uploadUrl')
        if not upload_url:
            raise RuntimeError("No uploadUrl returned in upload session response")

        total = len(file_bytes)
        offset = 0
        result: dict = {}
        while offset < total:
            chunk = file_bytes[offset: offset + _CHUNK_SIZE]
            end = offset + len(chunk) - 1
            chunk_headers = {
                "Authorization": f"Bearer {self._token}",
                "Content-Length": str(len(chunk)),
                "Content-Range": f"bytes {offset}-{end}/{total}",
                "Content-Type": "application/octet-stream",
            }
            chunk_resp = requests.put(upload_url, headers=chunk_headers, data=chunk, timeout=120)
            if chunk_resp.status_code == 401 and self._try_refresh_token():
                chunk_headers["Authorization"] = f"Bearer {self._token}"
                chunk_resp = requests.put(upload_url, headers=chunk_headers, data=chunk, timeout=120)
            self._raise_with_body(chunk_resp)
            if chunk_resp.status_code in (200, 201):
                result = chunk_resp.json()
            offset += len(chunk)
        return result

    # ------------------------------------------------------------------ #
    #  Files                                                               #
    # ------------------------------------------------------------------ #

    def get_files_list(self, folder_name: Optional[str] = None,
                       limit_files: int = 100,
                       form_name: Optional[str] = None,
                       include_extensions: Optional[List[str]] = None,
                       skip_extensions: Optional[List[str]] = None,
                       on_file_skipped: Callable[[str], None] | None = None,
                       on_listing_gap: Callable[[str], None] | None = None):
        """
        Lists all files including files from subfolders across **all document
        libraries** on the site.

        When ``folder_name`` is supplied alone the method resolves the correct
        drive automatically (e.g. ``private_docs/some/sub``) and lists only
        within that subtree.  When no ``folder_name`` is given, every
        document-library drive on the site is enumerated so that files from
        libraries other than ``Shared Documents`` (e.g. ``private_docs``) are
        included.

        When **both** ``form_name`` and ``folder_name`` are supplied,
        ``form_name`` pins the document library and ``folder_name`` is treated
        as a subfolder path *relative to that library's root* (not as a library
        resolver).

        Number of files is limited by limit_files (default is 100).

        If form_name is specified alone, only files from the specified form will be returned.
        If include_extensions is specified, only files whose name matches one of
        the extension, filename, or glob-style patterns are returned.
        If skip_extensions is specified, matching files are excluded. Patterns
        accept forms like 'pdf', '.pdf', '*.pdf', or 'report.pdf' and are matched
        case-insensitively.
        Note:
            * URL anatomy: https://epam.sharepoint.com/sites/{some_site}/{form_name}/Forms/AllItems.aspx
            * Example of folders syntax: `{form_name} / Hello / inner-folder` - 1st folder is commonly form_name
        """
        from .file_filters import (
            matches_extension_filter,
            skip_reporter,
            normalize_extension_filters,
        )
        from urllib.parse import unquote as _unquote
        try:
            _t_start = time.perf_counter()
            logging.debug(
                "[SP-Graph][get_files_list] START — folder_name=%r form_name=%r "
                "limit_files=%d include_extensions=%r skip_extensions=%r",
                folder_name, form_name, limit_files, include_extensions, skip_extensions)

            norm_include = normalize_extension_filters(include_extensions)
            norm_skip = normalize_extension_filters(skip_extensions)
            _report_skipped = skip_reporter(on_file_skipped)

            params = {
                "$top": 999,
                "$select": ("id,name,file,folder,webUrl,createdDateTime,"
                             "lastModifiedDateTime,parentReference,size"),
            }

            result: list = []

            # Build the initial BFS queue as (drive_id, url) tuples so that
            # sub-folder expansions always stay within the correct drive.
            #
            # • form_name + folder_name → pin the drive by form_name, then
            #   navigate into folder_name as a subfolder within that library.
            # • folder_name only → use _resolve_drive_and_folder to pick the
            #   right drive (handles non-default libraries like "private_docs").
            # • no folder_name → seed from EVERY drive on the site so files
            #   outside "Shared Documents" are found too.
            typed_queue: List[Tuple[str, str]] = []
            if folder_name and form_name:
                # Pin the drive by form_name, treat folder_name as a relative subfolder
                matched_drive = next(
                    (d for d in self._list_drives()
                     if _unquote(d.get('webUrl', '').rstrip('/').split('/')[-1]).lower()
                     == form_name.lower()),
                    None
                )
                if not matched_drive:
                    raise ToolException(
                        f"Document library '{form_name}' not found. "
                        "Please check the form name and read permissions.")
                drive_id = matched_drive['id']
                encoded = quote(folder_name.strip('/'), safe='/')
                typed_queue.append(
                    (drive_id,
                     f"{_GRAPH_BASE}/drives/{drive_id}/root:/{encoded}:/children"))
            elif folder_name:
                for drive_id, relative in self._resolve_drive_and_folder(folder_name):
                    if relative:
                        encoded = quote(relative.strip('/'), safe='/')
                        typed_queue.append(
                            (drive_id,
                             f"{_GRAPH_BASE}/drives/{drive_id}/root:/{encoded}:/children"))
                    else:
                        typed_queue.append(
                            (drive_id, f"{_GRAPH_BASE}/drives/{drive_id}/root/children"))
            else:
                for drive in self._list_drives():
                    did = drive.get('id', '')
                    if not did:
                        continue
                    # When form_name is given, skip drives whose name doesn't
                    # match upfront — mirrors the REST wrapper's per-library
                    # skipping and avoids crawling irrelevant drives entirely.
                    if form_name:
                        drive_web_url = drive.get('webUrl', '')
                        drive_lib = _unquote(drive_web_url.rstrip('/').split('/')[-1])
                        if form_name.lower() != drive_lib.lower():
                            continue
                    typed_queue.append(
                        (did, f"{_GRAPH_BASE}/drives/{did}/root/children"))
                if form_name and not typed_queue and on_listing_gap:
                    # A renamed or removed library lists nothing; that is not proof that
                    # the library holds no files.
                    on_listing_gap("no document library matched the form name")

            while typed_queue and len(result) < limit_files:
                drive_id, url = typed_queue.pop(0)
                next_link: Optional[str] = url
                _page_num = 0
                while next_link and len(result) < limit_files:
                    _t_req = time.perf_counter()
                    data = self._get(
                        next_link,
                        params=params if next_link == url else None,
                        retry_throttled=True)
                    _page_num += 1
                    logging.debug(
                        "[SP-Graph][get_files_list] page %d fetched in %.3fs — "
                        "items_in_page=%d result_so_far=%d drive_id=%s",
                        _page_num, time.perf_counter() - _t_req,
                        len(data.get('value', [])), len(result), drive_id)
                    for item in data.get('value', []):
                        if 'folder' in item:
                            # Enqueue subfolder for processing (same drive)
                            item_id = item.get('id', '')
                            if item_id:
                                typed_queue.append(
                                    (drive_id,
                                     f"{_GRAPH_BASE}/drives/{drive_id}/items/{item_id}/children"))
                            elif on_listing_gap:
                                # Without its id the folder cannot be walked, so its files are missing.
                                on_listing_gap("a folder came back without an id")
                            continue
                        if 'file' not in item:
                            continue
                        file_name = item.get('name', '')
                        if norm_skip and matches_extension_filter(file_name, norm_skip):
                            _report_skipped(file_name)
                            continue
                        if norm_include and not matches_extension_filter(file_name, norm_include):
                            _report_skipped(file_name)
                            continue
                        parent_path = item.get('parentReference', {}).get('path', '')
                        result.append({
                            'Name': file_name,
                            'Path': f"{parent_path}/{file_name}",
                            'Created': item.get('createdDateTime', ''),
                            'Modified': item.get('lastModifiedDateTime', ''),
                            'Link': item.get('webUrl', ''),
                            'id': item.get('id', ''),
                        })
                        if len(result) >= limit_files:
                            break
                    next_link = data.get('@odata.nextLink')

            if on_listing_gap and len(result) >= limit_files:
                # The listing stopped at the cap, so the files after it were never seen.
                on_listing_gap("the file limit was reached before the listing ended")

            _t_total = time.perf_counter() - _t_start
            _result_size = len(str(result))
            logging.info(
                "[SP-Graph][get_files_list] DONE — files_returned=%d "
                "response_size_chars=%d total_time=%.3fs",
                len(result), _result_size, _t_total)
            if _result_size > 50_000:
                logging.warning(
                    "[SP-Graph][get_files_list] Response is large (%d chars). "
                    "Consider reducing limit_files (current=%d) or applying "
                    "include_extensions / skip_extensions filters.",
                    _result_size, limit_files)

            return result
        except ToolException:
            raise
        except Exception as e:
            logging.error("Graph get_files_list failed: %s", e)
            raise ToolException(
                f"Can not get files. Please, double check folder name and "
                f"read permissions: {e}")

    def read_file(self, path: str, is_capture_image: bool = False,
                  page_number: Optional[int] = None, sheet_name: Optional[str] = None,
                  excel_by_sheets: bool = False):
        """Reads file located at the specified server-relative path."""
        try:
            file_bytes = self.load_file_content_in_bytes(path)
            file_name = path.split('/')[-1]
            try:
                result = parse_file_content(
                    file_name=file_name,
                    file_content=file_bytes,
                    is_capture_image=is_capture_image,
                    page_number=page_number,
                    sheet_name=sheet_name,
                    excel_by_sheets=excel_by_sheets,
                    llm=self.llm,
                    image_cache=self._image_cache,
                )
            except ToolException as e:
                logging.error(
                    "Graph read_file could not parse '%s': %s", file_name, e)
                raise ToolException(
                    f"Could not read '{file_name}'. The file type may be "
                    f"unsupported or the file may be unreadable. Supported formats "
                    f"include documents (PDF, DOCX, XLSX, PPTX), text files (TXT, "
                    f"MD, CSV, JSON, HTML, XML), images (PNG, JPG, JPEG, GIF, WEBP, "
                    f"BMP, SVG), and common code files. Archives (ZIP, RAR), media "
                    f"(MP4, MP3), and executables are not supported."
                )
            return result
        except ToolException:
            raise
        except ExcelReadLimitExceeded:
            # Carries a pre-computed estimate the facade uses to build guidance;
            # must not be flattened into the generic message below.
            raise
        except Exception as e:
            # Log full detail server-side, but keep the user/LLM-facing message
            # free of raw exception text (which may carry internal URLs/ids),
            # consistent with the sanitized error in load_file_content_in_bytes.
            logging.error("Graph read_file failed (%s): %s", path, e)
            raise ToolException(
                f"Could not read document at path '{path}'. "
                "Please check the file name and path.")

    def load_file_content_in_bytes(self, path: str) -> bytes:
        # Try to extract drive_id directly from the path when it is in
        # Graph API format: "/drives/{drive_id}/root:/{relative_path}"
        # This is the format returned by parentReference.path in get_files_list.
        drive_match = re.match(r'/?drives/([^/]+)/root:/(.*)', path)
        if drive_match:
            drive_id = drive_match.group(1)
            relative = drive_match.group(2).strip('/')
        else:
            # Resolve the path the same way upload_file/index_data do, via
            # _resolve_drive_and_folder (matches on drive webUrl). The previous
            # strip-by-drive-name approach never stripped the human-facing
            # "Shared Documents" segment, producing a 404 (issue #5323). The
            # resolver is documented for folders but is safe for a file path:
            # the prefix-match leg is pure string slicing and the probe leg
            # accepts files via the 'id' key (see _resolve_drive_and_folder).
            matches = self._resolve_drive_and_folder(path)
            if len(matches) > 1:
                # Ambiguous bare path present in several libraries.
                # Prefer the default library rather than silently
                # reading whichever drive enumerated first.
                default_drive_id = self._resolve_drive_id()
                chosen = next(
                    (m for m in matches if m[0] == default_drive_id), matches[0])
                logging.warning(
                    "load_file_content_in_bytes: ambiguous bare path %r matched "
                    "%d drives; reading from drive_id=%s. Pass a library-prefixed "
                    "path (e.g. '/sites/Site/Shared Documents/...') to disambiguate.",
                    path, len(matches), chosen[0],
                )
                drive_id, relative = chosen
            else:
                drive_id, relative = matches[0]

        if not relative:
            # The path resolved to a document-library / folder root with no file
            # component (e.g. '/sites/Site/Shared Documents'). Fail with a clear
            # message instead of issuing a malformed '.../root:/:/content' GET.
            raise ToolException(
                f"Path '{path}' does not point to a file (it resolves to a "
                "document-library or folder root). Include the file name.")

        encoded = quote(relative, safe='/')
        url = f"{_GRAPH_BASE}/drives/{drive_id}/root:/{encoded}:/content"
        resp = self._get_raw(url, timeout=120, allow_redirects=True)
        if not resp.ok:
            logging.error(
                "Graph content GET failed: HTTP %s for %s",
                resp.status_code, url,
            )
            raise ToolException(
                f"Could not read document at path '{path}' "
                f"(HTTP {resp.status_code})."
            )
        return resp.content

    def upload_file(self, folder_path: str, filepath: Optional[str] = None,
                    filedata: Optional[str] = None, filename: Optional[str] = None,
                    replace: bool = True):
        """Upload file to SharePoint document library.

        Supports both artifact-based and direct content uploads. Files ≤4 MB use simple
        PUT, larger files use chunked upload sessions (5 MB chunks).

        Args:
            folder_path: Server-relative folder path including the document-library name.
                         Supported formats:

                         * Full server-relative path (default library):
                           ``'/sites/MySite/Shared Documents/subfolder'``
                         * Full server-relative path (non-default library):
                           ``'/sites/MySite/EliteA_test/subfolder'``
                         * Library root (upload directly into the library):
                           ``'/sites/MySite/EliteA_test'``

                         The document-library segment is automatically resolved to the
                         correct drive — you do **not** need to know the drive ID.
            filepath: File path in format /{bucket}/{filename} from artifact storage
                      (mutually exclusive with filedata)
            filedata: String content to upload as a file
                      (mutually exclusive with filepath)
            filename: Target filename. Required with filedata, optional with filepath
            replace: If True, overwrite existing file. If False, raise error on conflict

        Returns:
            dict with {id, webUrl, path, size, mime_type}
        """
        from ..utils import detect_mime_type

        file_bytes, actual_filename = self._validate_and_resolve_file_source(
            filepath, filedata, filename
        )
        mime_type = detect_mime_type(file_bytes, actual_filename)

        # Resolve the correct drive and the path relative to that drive's root.
        # This fixes two issues:
        #   1. "Shared Documents" was being passed as a subfolder of the default
        #      drive instead of being stripped (→ nested Shared Documents folder).
        #   2. Non-default libraries (e.g. "EliteA_test") were silently routed to
        #      the default drive instead of their own drive.
        # _resolve_drive_and_folder returns a list; for upload we always use the first match.
        drive_id, rel_folder = self._resolve_drive_and_folder(folder_path)[0]
        item_path = f"{rel_folder}/{actual_filename}".strip('/')
        safe_item_path = quote(item_path, safe='/')
        conflict = "replace" if replace else "fail"

        try:
            if len(file_bytes) <= _SMALL_FILE_THRESHOLD:
                result = self._upload_small_file(drive_id, safe_item_path, conflict, file_bytes, mime_type)
            else:
                result = self._upload_large_file(drive_id, safe_item_path, conflict, file_bytes)

            logging.info("Uploaded '%s' to '%s' via Graph API (drive=%s, rel=%r)",
                         actual_filename, folder_path, drive_id, rel_folder)
            return {
                'id': result.get('id', ''),
                'webUrl': result.get('webUrl', ''),
                'path': (result.get('parentReference', {}).get('path', '')
                         + '/' + result.get('name', actual_filename)),
                'size': result.get('size', len(file_bytes)),
                'mime_type': result.get('file', {}).get('mimeType', mime_type),
            }
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"Upload failed: {e}") from None

    def add_attachment_to_list_item(self, list_title: str, item_id: int,
                                    filepath: Optional[str] = None,
                                    filedata: Optional[str] = None,
                                    filename: Optional[str] = None,
                                    replace: bool = True):
        """Add attachment to SharePoint list item."""
        file_bytes, actual_filename = self._validate_and_resolve_file_source(
            filepath, filedata, filename
        )
        try:
            site_id = self._resolve_site_id()
            list_id = self._resolve_list_id(list_title)
            att_url = (f"{_GRAPH_BASE}/sites/{site_id}/lists/{list_id}/"
                       f"items/{item_id}/attachments")

            existing_data = self._get(att_url)
            existing = next(
                (a for a in existing_data.get('value', [])
                 if a.get('name', '').lower() == actual_filename.lower()),
                None,
            )
            if existing:
                if not replace:
                    raise ToolException(
                        f"Attachment '{actual_filename}' already exists on list item "
                        f"{item_id}. Set replace=True to overwrite.")
                self._delete(f"{att_url}/{existing.get('id', actual_filename)}")

            data = self._post(att_url, {
                "name": actual_filename,
                "contentBytes": base64.b64encode(file_bytes).decode('ascii'),
            })
            logging.info(
                "Attachment '%s' added to list '%s' item %d via Graph API",
                actual_filename, list_title, item_id)
            return {
                'id': data.get('id', actual_filename),
                'name': data.get('name', actual_filename),
                'size': len(file_bytes),
            }
        except ToolException:
            raise
        except Exception as e:
            logging.error("Graph add_attachment_to_list_item failed: %s", e)
            raise ToolException(f"Attachment failed: {e}")

    # ------------------------------------------------------------------ #
    #  OneNote  (site-scoped: /sites/{site_id}/onenote)                  #
    # ------------------------------------------------------------------ #

    @property
    def _onenote_prefix(self) -> str:
        return f"{_GRAPH_BASE}/sites/{self._resolve_site_id()}/onenote"

    # Default $select fields for each OneNote resource type.
    # Override by passing select=["field1","field2"] to the respective method.
    _NOTEBOOK_SELECT_DEFAULT = (
        "id,displayName,createdDateTime,lastModifiedDateTime,links,isDefault,isShared"
    )
    _SECTION_SELECT_DEFAULT = (
        "id,displayName,createdDateTime,lastModifiedDateTime,pagesUrl,isDefault"
    )
    # NOTE: contentUrl is intentionally excluded — the Graph API returns 400
    # when it is included in $select for the pages endpoint.
    _PAGE_SELECT_DEFAULT = (
        "id,title,createdDateTime,lastModifiedDateTime"
    )

    def _build_onenote_select_params(
        self, select: Optional[List[str]], default: str, extra: Optional[dict] = None
    ) -> dict:
        """Build a Graph API params dict with an appropriate $select value.

        Args:
            select: Caller-supplied field list. ``None`` → use *default*.
                    Empty list → omit $select entirely.
            default: The comma-separated default field string for this resource type.
            extra: Any additional params to merge in (e.g. ``{"$top": 100}``).
        """
        params: dict = dict(extra or {})
        if select is None:
            params["$select"] = default
        elif select:
            # For pages, silently drop the known-bad field so callers never
            # need to remember this Graph API quirk.
            fields = [f for f in select if f != "contentUrl"]
            if fields:
                params["$select"] = ",".join(fields)
        return params

    def onenote_get_notebooks(self, select: Optional[List[str]] = None) -> list:
        """List all OneNote notebooks in this SharePoint site.

        Returns a list of notebook objects. By default each object contains:
        id, displayName, createdDateTime, lastModifiedDateTime, isDefault,
        isShared, and webUrl (via links.oneNoteWebUrl).

        Args:
            select: Optional list of fields to return instead of the defaults,
                    e.g. ["id", "displayName"]. Pass an empty list to omit
                    $select entirely and let Graph return all fields.
        """
        try:
            params = self._build_onenote_select_params(select, self._NOTEBOOK_SELECT_DEFAULT)
            data = self._get(f"{self._onenote_prefix}/notebooks", params=params)
            return data.get("value", [])
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"Failed to list OneNote notebooks: {e}") from e

    def onenote_get_sections(
        self, notebook_id: str, select: Optional[List[str]] = None
    ) -> list:
        """List all sections in a specific OneNote notebook on this site.

        Returns a list of section objects. By default each object contains:
        id, displayName, createdDateTime, lastModifiedDateTime,
        pagesUrl, and isDefault.

        Args:
            notebook_id: The ID of the notebook to list sections from.
            select: Optional list of fields to return instead of the defaults.
                    Pass an empty list to omit $select entirely.
        """
        if not notebook_id:
            raise ToolException("notebook_id is required")
        try:
            params = self._build_onenote_select_params(select, self._SECTION_SELECT_DEFAULT)
            data = self._get(
                f"{self._onenote_prefix}/notebooks/{notebook_id}/sections",
                params=params,
            )
            return data.get("value", [])
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to list sections for notebook '{notebook_id}': {e}"
            ) from e

    def onenote_get_pages(
        self,
        section_id: str,
        limit: int = 100,
        select: Optional[List[str]] = None,
    ) -> list:
        """List pages in a OneNote section on this site.

        Returns a list of page metadata objects. By default each object contains:
        id, title, createdDateTime, lastModifiedDateTime, and webUrl.
        Does NOT return page HTML content — use onenote_get_page_content() for that.

        Note: ``contentUrl`` cannot be used in ``$select`` — the Graph API returns
        HTTP 400. To fetch page content use onenote_get_page_content(page_id).

        Args:
            section_id: The ID of the section to list pages from.
            limit: Maximum number of pages to return (max 100 per request).
            select: Optional list of fields to return instead of the defaults.
                    Pass an empty list to omit $select entirely.
                    Do NOT include 'contentUrl' — it is not selectable.
        """
        if not section_id:
            raise ToolException("section_id is required")
        try:
            params = self._build_onenote_select_params(
                select, self._PAGE_SELECT_DEFAULT, extra={"$top": min(limit, 100)}
            )
            data = self._get(
                f"{self._onenote_prefix}/sections/{section_id}/pages",
                params=params,
            )
            return data.get("value", [])
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to list pages for section '{section_id}': {e}"
            ) from e

    def _onenote_fetch_page_html(self, page_id: str) -> str:
        """Fetch raw OneNote page HTML from Graph API (internal helper)."""
        if not page_id:
            raise ToolException("page_id is required")
        try:
            resp = self._get_raw(
                f"{self._onenote_prefix}/pages/{page_id}/content",
                timeout=60,
            )
            self._raise_with_body(resp)
            return resp.content.decode("utf-8")
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to get content for OneNote page '{page_id}': {e}"
            ) from e

    def onenote_get_page_content(self, page_id: str) -> str:
        """Retrieve the raw HTML content of a OneNote page on this site.

        Returns the OneNote XHTML string as stored by the service.
        For human-readable parsed content — including image descriptions
        and attachment listings — use onenote_read_page() instead.
        """
        return self._onenote_fetch_page_html(page_id)

    # ------------------------------------------------------------------ #
    #  Attachment helpers                                                  #
    # ------------------------------------------------------------------ #

    def _onenote_resolve_resource_url(self, src: str) -> str:
        """Rewrite a raw OneNote resource URL to the canonical Graph API form.

        OneNote embeds resource URLs that may look like::

            https://graph.microsoft.com/.../resources/<id>/$value
            https://graph.microsoft.com/.../resources/<id>/content
            https://graph.microsoft.com/.../resources/<id>

        All forms are normalised to::

            {_GRAPH_BASE}/sites/{site_id}/onenote/resources/{resource_id}/content
        """
        resource_match = (
            re.search(r'resources/([^/]+)/\$value', src)
            or re.search(r'resources/([^/]+)/content', src)
            or re.search(r'resources/([^/?]+)', src)
        )
        if resource_match:
            resource_id = resource_match.group(1)
            return (
                f"{_GRAPH_BASE}/sites/{self._resolve_site_id()}"
                f"/onenote/resources/{resource_id}/content"
            )
        return src

    def onenote_list_attachments(self, page_id: str) -> list:
        """List all file attachments on a OneNote page.

        Parses the page HTML and extracts every ``<object data-attachment="…">``
        element.  Embedded images (``<img>``) are intentionally excluded — only
        user-uploaded file attachments are returned.

        Returns a list of dicts, each containing:

        - **name** (str): The original attachment filename
          (from ``data-attachment``).
        - **resource_id** (str | None): The Graph API resource ID parsed from
          the ``data`` attribute URL.  Use this as a stable identifier for
          :meth:`onenote_read_attachment`.
        - **download_url** (str): The canonical Graph API download URL for this
          attachment (``…/onenote/resources/{resource_id}/content``).

        Args:
            page_id: The ID of the OneNote page to inspect.
        """
        from html.parser import HTMLParser

        if not page_id:
            raise ToolException("page_id is required")

        html = self._onenote_fetch_page_html(page_id)

        class _AttachmentParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.attachments: list = []

            def handle_starttag(self, tag, attrs):
                if tag == "object":
                    d = dict(attrs)
                    fname = d.get("data-attachment", "")
                    src = d.get("data", "")
                    if fname:
                        self.attachments.append((fname, src))

        parser = _AttachmentParser()
        parser.feed(html)

        results = []
        for fname, src in parser.attachments:
            canonical_url = self._onenote_resolve_resource_url(src) if src else ""
            resource_match = re.search(r'resources/([^/?]+)', src) if src else None
            resource_id = resource_match.group(1) if resource_match else None
            results.append({
                "name": fname,
                "resource_id": resource_id,
                "download_url": canonical_url,
            })
        return results

    def onenote_read_attachment(
        self,
        page_id: str,
        attachment_name: str,
        capture_images: bool = True,
    ) -> str:
        """Download and parse a single file attachment from a OneNote page.

        Looks up the attachment by *attachment_name* (case-sensitive, matches
        the ``data-attachment`` attribute from the page HTML) using
        :meth:`onenote_list_attachments`, downloads its bytes from the Graph
        API, and passes them through the shared content parser
        (``parse_content_from_bytes``).

        Supports every file type registered in the SDK loader map — including
        PDF, DOCX, XLSX, XLS, PPTX, PPT, DOC, XML, JSONL, ODP, images, plain
        text, and more.  For image attachments an AI-generated description is
        returned when ``capture_images=True`` and an LLM is configured.

        Args:
            page_id: The ID of the OneNote page containing the attachment.
            attachment_name: The filename of the attachment to read, exactly as
                returned by :meth:`onenote_list_attachments` (e.g.
                ``"report.pdf"``).
            capture_images: When True and an LLM is configured, run image
                attachments through the vision pipeline.

        Returns:
            Parsed text content of the attachment as a string.
        """
        from ..utils.content_parser import parse_content_from_bytes

        if not page_id:
            raise ToolException("page_id is required")
        if not attachment_name:
            raise ToolException("attachment_name is required")

        attachments = self.onenote_list_attachments(page_id)
        match = next((a for a in attachments if a["name"] == attachment_name), None)
        if match is None:
            available = [a["name"] for a in attachments]
            raise ToolException(
                f"Attachment '{attachment_name}' not found on page '{page_id}'. "
                f"Available attachments: {available}"
            )

        download_url = match["download_url"]
        if not download_url:
            raise ToolException(
                f"Attachment '{attachment_name}' has no resolvable download URL."
            )

        try:
            att_resp = self._get_raw(download_url, timeout=60, allow_redirects=True)
            if att_resp.status_code in (400, 404):
                raise ToolException(
                    f"Graph API returned {att_resp.status_code} when downloading "
                    f"attachment '{attachment_name}' from page '{page_id}'."
                )
            att_resp.raise_for_status()

            return parse_content_from_bytes(
                file_bytes=att_resp.content,
                filename=attachment_name,
                content_type=att_resp.headers.get("Content-Type", ""),
                is_capture_image=capture_images,
                llm=self.llm,
                image_cache=self._image_cache,
            )

        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to read attachment '{attachment_name}' "
                f"from page '{page_id}': {e}"
            ) from e

    def _onenote_download_attachment_bytes(self, download_url: str, attachment_name: str) -> bytes:
        """Download raw bytes for a OneNote attachment from its canonical Graph API URL.

        Unlike :meth:`onenote_read_attachment`, this method returns the raw bytes
        without any parsing so the indexing pipeline can pass them through
        ``CONTENT_IN_BYTES`` / ``process_document_by_type`` itself.

        Args:
            download_url: The canonical Graph API content URL (from onenote_list_attachments).
            attachment_name: Used only for error messages.

        Returns:
            Raw bytes of the attachment content.
        """
        try:
            resp = self._get_raw(download_url, timeout=60, allow_redirects=True)
            if resp.status_code in (400, 404):
                raise ToolException(
                    f"Graph API returned {resp.status_code} when downloading "
                    f"attachment '{attachment_name}'."
                )
            self._raise_with_body(resp)
            return resp.content
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to download attachment bytes for '{attachment_name}': {e}"
            ) from e

    # ------------------------------------------------------------------ #
    #  onenote_read_page — private helpers                                #
    # ------------------------------------------------------------------ #

    _MIME_TO_EXT = {
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
        "image/gif": ".gif",
        "image/webp": ".webp",
        "image/bmp": ".bmp",
        "image/tiff": ".tiff",
        "image/svg+xml": ".svg",
    }

    @classmethod
    def _sniff_image_extension(cls, content_type: str, img_bytes: bytes) -> str:
        """Return a file extension for an image given its Content-Type and raw bytes.

        Falls back to magic-byte sniffing when the MIME type is not a recognised
        image type (e.g. ``application/octet-stream``), and to ``.jpg`` as a
        final safe fallback.
        """
        ext = cls._MIME_TO_EXT.get(content_type)
        if ext:
            return ext
        magic = img_bytes[:4] if len(img_bytes) >= 4 else img_bytes
        if magic[:2] == b'\xff\xd8':
            return ".jpg"
        if magic[:4] == b'\x89PNG':
            return ".png"
        if magic[:4] == b'GIF8':
            return ".gif"
        if magic[:4] == b'RIFF':
            return ".webp"
        return ".jpg"

    def _fetch_onenote_image(self, src: str, alt: str, capture_images: bool) -> tuple:
        """Download a OneNote embedded image and return ``(description, raw_bytes, filename)``.

        - ``description`` – human-readable text (LLM vision result, or fallback placeholder).
        - ``raw_bytes``   – raw image bytes, or ``None`` if the image could not be fetched.
        - ``filename``    – e.g. ``"image0_<resource_id>.png"`` derived from the resource URL.

        This is the canonical image-processing helper. Both the read-page formatter
        and the indexing pipeline call this so the image is only downloaded once.
        """

        description = f"[image: {alt or 'no description'}]"
        if not src or not _is_graph_url(src):
            return description, None, None

        canonical_src = self._onenote_resolve_resource_url(src)
        if not _is_graph_url(canonical_src):   # the bearer goes to Graph and nowhere else (C-1009 #6756)
            return description, None, None
        # Derive a stable filename from the resource URL
        resource_match = re.search(r'resources/([^/?]+)', canonical_src)
        resource_id = resource_match.group(1) if resource_match else "unknown"

        if not capture_images:
            return description, None, f"image_{resource_id}.jpg"

        try:
            img_resp = self._get_raw(canonical_src, timeout=30, allow_redirects=True)
            if img_resp.status_code in (400, 404):
                logging.warning(
                    "OneNote image URL returned %d, skipping: %s",
                    img_resp.status_code, canonical_src,
                )
                return description, None, f"image_{resource_id}.jpg"
            img_resp.raise_for_status()
            img_bytes = img_resp.content
            ct = img_resp.headers.get("Content-Type", "image/jpeg").split(";")[0].strip().lower()
            ext = self._sniff_image_extension(ct, img_bytes)
            filename = f"image_{resource_id}{ext}"
            if self.llm:
                result = parse_file_content(
                    file_name=filename,
                    file_content=img_bytes,
                    is_capture_image=True,
                    llm=self.llm,
                    image_cache=self._image_cache,
                )
                if isinstance(result, str) and result.strip():
                    description = f"[image description: {result.strip()}]"
            return description, img_bytes, filename
        except McpAuthorizationRequired:
            raise
        except Exception as img_exc:
            logging.warning("Could not process OneNote image '%s': %s", src, img_exc)
            return description, None, f"image_{resource_id}.jpg"

    def _process_onenote_image(self, src: str, alt: str, capture_images: bool) -> str:
        """Return the text description for an embedded OneNote image (backward-compat wrapper)."""
        description, _, _ = self._fetch_onenote_image(src, alt, capture_images)
        return description

    def _resolve_page_attachment_data(
        self,
        attachments: list,
        page_id: str,
        capture_images: bool,
        include_attachments: bool,
        read_attachment_content: bool,
    ) -> tuple:
        """Pre-resolve canonical URLs and optionally parse content for all attachments.

        Returns:
            (attachment_download_urls, attachment_contents) — both are dicts keyed
            by the attachment placeholder string used inside ``parser.chunks``.
        """
        download_urls: dict = {}
        contents: dict = {}

        for fname, src, placeholder in attachments:
            download_urls[placeholder] = self._onenote_resolve_resource_url(src) if src else ""

        if read_attachment_content and include_attachments:
            for fname, src, placeholder in attachments:
                try:
                    parsed = self.onenote_read_attachment(
                        page_id=page_id,
                        attachment_name=fname,
                        capture_images=capture_images,
                    )
                    contents[placeholder] = (
                        parsed if parsed and not parsed.startswith("[attachment") else None
                    )
                except McpAuthorizationRequired:
                    raise
                except Exception as att_exc:
                    logging.warning(
                        "Could not process OneNote attachment '%s': %s", fname, att_exc
                    )
                    contents[placeholder] = None

        return download_urls, contents

    def _build_attachments_footer(
        self,
        attachments: list,
        download_urls: dict,
        contents: dict,
        read_attachment_content: bool,
    ) -> str:
        """Build the trailing '--- Attachments ---' footer block."""
        lines = ["\n\n--- Attachments ---"]
        for fname, src, placeholder in attachments:
            url = download_urls.get(placeholder) or "(no download URL)"
            lines.append(f"  {fname}  ->  {url}")
            parsed = contents.get(placeholder)
            if read_attachment_content and parsed:
                indented = "\n".join(f"    {line}" for line in parsed.splitlines())
                lines.append(f"    Content:\n{indented}")
        return "\n".join(lines)

    def _onenote_parse_page_items(
        self,
        page_id: str,
        capture_images: bool = True,
        include_attachments: bool = True,
        read_attachment_content: bool = False,
    ) -> list:
        """Parse a OneNote page and return a structured list of typed items.

        Each item is a dict with a ``type`` key:

        - ``{"type": "text", "content": "<plain text>"}``
        - ``{"type": "image", "description": "<LLM description or alt text>",
             "src": "<Graph API resource URL>", "alt": "<original alt attr>"}``
        - ``{"type": "attachment", "name": "<filename>",
             "download_url": "<Graph API URL>",
             "content": "<parsed text or None>"}``

        Args:
            page_id: The ID of the OneNote page to parse.
            capture_images: Run embedded images through the LLM vision pipeline.
            include_attachments: Resolve and include attachment download URLs.
            read_attachment_content: Also download and parse each attachment's content.

        Returns:
            List of typed item dicts in document order.
        """
        from html.parser import HTMLParser

        if not page_id:
            raise ToolException("page_id is required")

        html = self._onenote_fetch_page_html(page_id)

        # ── Step 1: parse XHTML into raw chunks ──────────────────────
        class _Parser(HTMLParser):
            _SKIP = {"script", "style", "head"}
            _BLOCK = {
                "p", "div", "h1", "h2", "h3", "h4", "h5", "h6",
                "li", "br", "tr", "td", "th",
            }

            def __init__(self):
                super().__init__()
                self.chunks: list = []
                self.images: list = []       # (placeholder, src, alt)
                self.attachments: list = []  # (filename, src, placeholder)
                self._skip_depth = 0

            def handle_starttag(self, tag, attrs):
                d = dict(attrs)
                if tag in self._SKIP:
                    self._skip_depth += 1
                    return
                if self._skip_depth:
                    return
                if tag == "img":
                    src = d.get("src", "")
                    alt = d.get("alt", "")
                    ph = f"\x00IMG{len(self.images)}\x00"
                    self.images.append((ph, src, alt))
                    self.chunks.append(ph)
                elif tag == "object":
                    fname = d.get("data-attachment", "")
                    src = d.get("data", "")
                    if fname:
                        ph = f"\x00ATT{len(self.attachments)}\x00"
                        self.attachments.append((fname, src, ph))
                        self.chunks.append(ph)
                elif tag in self._BLOCK:
                    self.chunks.append("\n")

            def handle_endtag(self, tag):
                if tag in self._SKIP:
                    self._skip_depth = max(0, self._skip_depth - 1)
                elif tag in self._BLOCK and not self._skip_depth:
                    self.chunks.append("\n")

            def handle_data(self, data):
                if not self._skip_depth:
                    self.chunks.append(data)

        parser = _Parser()
        parser.feed(html)

        # ── Step 2: resolve image placeholders → descriptions + raw bytes ──
        image_data: dict = {}
        for ph, src, alt in parser.images:
            description, raw_bytes, filename = self._fetch_onenote_image(src, alt, capture_images)
            image_data[ph] = {
                "description": description,
                "src": self._onenote_resolve_resource_url(src) if src else "",
                "alt": alt,
                "raw_bytes": raw_bytes,     # bytes or None — used by indexing pipeline
                "filename": filename,       # e.g. "image_<resource_id>.png"
            }

        # ── Step 3: resolve attachment placeholders → URLs + content ──
        download_urls, att_contents = self._resolve_page_attachment_data(
            parser.attachments, page_id, capture_images,
            include_attachments, read_attachment_content,
        )

        # ── Step 4: walk chunks and build typed item list ─────────────
        items: list = []
        text_buf: list = []

        def _flush_text():
            if text_buf:
                text = re.sub(r"\n{3,}", "\n\n", "".join(text_buf)).strip()
                if text:
                    items.append({"type": "text", "content": text})
                text_buf.clear()

        img_phs = {ph for ph, _, _ in parser.images}
        att_phs = {ph for _, _, ph in parser.attachments}

        for chunk in parser.chunks:
            if chunk in img_phs:
                _flush_text()
                info = image_data[chunk]
                items.append({
                    "type": "image",
                    "description": info["description"],
                    "src": info["src"],
                    "alt": info["alt"],
                    "raw_bytes": info["raw_bytes"],
                    "filename": info["filename"],
                })
            elif chunk in att_phs:
                _flush_text()
                # Look up the attachment tuple by placeholder
                att_tuple = next(
                    (t for t in parser.attachments if t[2] == chunk), None
                )
                if att_tuple:
                    fname, _src, ph = att_tuple
                    url = download_urls.get(ph, "")
                    content = att_contents.get(ph) if read_attachment_content else None
                    items.append({
                        "type": "attachment",
                        "name": fname,
                        "download_url": url,
                        "content": content,
                    })
            else:
                text_buf.append(chunk)

        _flush_text()
        return items

    def onenote_read_page(
            self,
            page_id: str,
            capture_images: bool = True,
            include_attachments: bool = True,
            read_attachment_content: bool = False,
    ) -> str:
        """Read and parse a OneNote page into a beautified plain-text string.

        Each content item (text block, image, attachment) is separated by a
        ``-----`` divider. Text is stripped of HTML; images become their LLM
        description (or ``[image: <alt>]`` without LLM); attachments are shown
        as ``[attachment: <name>]`` followed by their download URL and, when
        ``read_attachment_content=True``, their parsed content.

        Args:
            page_id: The ID of the OneNote page to read.
            capture_images: Pass embedded images through the LLM vision pipeline.
            include_attachments: Include attachment entries in the output.
            read_attachment_content: Also parse and inline each attachment's content.

        Returns:
            Beautified plain-text string with ``-----`` separators between items.
        """
        if not page_id:
            raise ToolException("page_id is required")
        try:
            items = self._onenote_parse_page_items(
                page_id=page_id,
                capture_images=capture_images,
                include_attachments=include_attachments,
                read_attachment_content=read_attachment_content,
            )

            parts: list = []
            for item in items:
                t = item["type"]
                if t == "text":
                    parts.append(item["content"])
                elif t == "image":
                    parts.append(item["description"])
                elif t == "attachment":
                    block = f"[attachment: {item['name']}]\n  {item['download_url']}"
                    if item.get("content"):
                        indented = "\n".join(
                            f"  {line}" for line in item["content"].splitlines()
                        )
                        block += f"\n  Content:\n{indented}"
                    parts.append(block)

            return "\n-----\n".join(p for p in parts if p)

        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to read OneNote page '{page_id}': {e}"
            ) from e

    def onenote_read_page_items(
            self,
            page_id: str,
            capture_images: bool = True,
            include_attachments: bool = True,
            read_attachment_content: bool = False,
    ) -> OnenotePageItems:
        """Read and parse a OneNote page into a structured collection of typed items.

        Returns an :class:`~models.OnenotePageItems` instance — an ordered,
        iterable collection of typed item objects:

        - :class:`~models.OnenoteTextItem`       — plain text block
        - :class:`~models.OnenoteImageItem`       — embedded image (LLM description + src URL)
        - :class:`~models.OnenoteAttachmentItem`  — file attachment (name + download URL)

        ``str(result)`` renders a human-readable plain-text summary separated
        by ``-----`` dividers, suitable for passing directly to an LLM.

        Args:
            page_id: The ID of the OneNote page to read.
            capture_images: Pass embedded images through the LLM vision pipeline.
            include_attachments: Resolve attachment download URLs and include them.
            read_attachment_content: Also download and parse each attachment inline.

        Returns:
            :class:`~models.OnenotePageItems` collection in document order.
        """
        if not page_id:
            raise ToolException("page_id is required")
        try:
            raw_items = self._onenote_parse_page_items(
                page_id=page_id,
                capture_images=capture_images,
                include_attachments=include_attachments,
                read_attachment_content=read_attachment_content,
            )
            # Convert internal dicts → typed dataclass instances.
            # raw_bytes is intentionally dropped here — it is an internal-only
            # field for the indexing pipeline (_extend_data calls
            # _onenote_parse_page_items directly to preserve it).
            typed_items = []
            for item in raw_items:
                item_type = item.get("type")
                if item_type == "text":
                    typed_items.append(OnenoteTextItem(
                        content=item.get("content", ""),
                    ))
                elif item_type == "image":
                    typed_items.append(OnenoteImageItem(
                        description=item.get("description", ""),
                        src=item.get("src", ""),
                        alt=item.get("alt", ""),
                    ))
                elif item_type == "attachment":
                    typed_items.append(OnenoteAttachmentItem(
                        name=item.get("name", ""),
                        download_url=item.get("download_url", ""),
                        content=item.get("content"),
                    ))
                # unknown future types are silently skipped
            return OnenotePageItems(items=typed_items)
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to read OneNote page items for '{page_id}': {e}"
            ) from e

    def onenote_create_notebook(self, display_name: str) -> dict:
        """Create a new OneNote notebook in this SharePoint site.

        Returns the created notebook object containing:
        id, displayName, createdDateTime, and webUrl.
        """
        if not display_name or not display_name.strip():
            raise ToolException("display_name is required and cannot be empty")
        try:
            result = self._post(
                f"{self._onenote_prefix}/notebooks",
                {"displayName": display_name.strip()},
            )
            return {
                "id": result.get("id"),
                "displayName": result.get("displayName"),
                "createdDateTime": result.get("createdDateTime"),
                "webUrl": (
                    result.get("links", {})
                    .get("oneNoteWebUrl", {})
                    .get("href")
                ),
            }
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to create OneNote notebook '{display_name}': {e}"
            ) from e

    def onenote_create_section(self, notebook_id: str, display_name: str) -> dict:
        """Create a new section in a OneNote notebook on this site.

        Returns the created section object containing:
        id, displayName, createdDateTime, and pagesUrl.
        """
        if not notebook_id:
            raise ToolException("notebook_id is required")
        if not display_name or not display_name.strip():
            raise ToolException("display_name is required and cannot be empty")
        try:
            result = self._post(
                f"{self._onenote_prefix}/notebooks/{notebook_id}/sections",
                {"displayName": display_name.strip()},
            )
            return {
                "id": result.get("id"),
                "displayName": result.get("displayName"),
                "createdDateTime": result.get("createdDateTime"),
                "pagesUrl": result.get("pagesUrl"),
            }
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to create section '{display_name}' in notebook "
                f"'{notebook_id}': {e}"
            ) from e

    def onenote_create_page(self, section_id: str, html_content: str) -> dict:
        """Create a new OneNote page in a section on this site from raw HTML.

        The html_content must be a valid HTML document containing a <title> tag.
        Example:
            '<!DOCTYPE html><html><head><title>My Page</title></head>
             <body><p>Content here</p></body></html>'

        Returns the created page object containing:
        id, title, createdDateTime, webUrl, and contentUrl.
        """
        if not section_id:
            raise ToolException("section_id is required")
        if not html_content or not html_content.strip():
            raise ToolException("html_content is required and cannot be empty")
        try:
            url = f"{self._onenote_prefix}/sections/{section_id}/pages"
            onenote_headers = {
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "text/html",
            }
            resp = requests.post(url, headers=onenote_headers, data=html_content.encode("utf-8"), timeout=60)
            if resp.status_code == 401 and self._try_refresh_token():
                onenote_headers["Authorization"] = f"Bearer {self._token}"
                resp = requests.post(url, headers=onenote_headers, data=html_content.encode("utf-8"), timeout=60)
            self._raise_with_body(resp)
            result = resp.json()
            return {
                "id": result.get("id"),
                "title": result.get("title"),
                "createdDateTime": result.get("createdDateTime"),
                "webUrl": result.get("webUrl"),
                "contentUrl": result.get("contentUrl"),
            }
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to create OneNote page in section '{section_id}': {e}"
            ) from e

    def onenote_update_page(self, page_id: str, patch_commands: list) -> str:
        """Update a OneNote page using Graph API PATCH commands.

        Each patch_command object must have:
        - target: CSS selector or 'body', 'title', or an element id
        - action: 'append', 'prepend', 'replace', 'insert', or 'delete'
        - content: HTML string (not required for 'delete' action)
        - position: optional — 'after' or 'before' (used with 'insert')

        Returns a success confirmation string.
        """
        if not page_id:
            raise ToolException("page_id is required")
        if not patch_commands:
            raise ToolException("patch_commands must be a non-empty list")
        try:
            url = f"{self._onenote_prefix}/pages/{page_id}/content"
            resp = requests.patch(url, headers=self._auth_headers("application/json"), json=patch_commands, timeout=60)
            if resp.status_code == 401 and self._try_refresh_token():
                resp = requests.patch(url, headers=self._auth_headers("application/json"), json=patch_commands, timeout=60)
            self._raise_with_body(resp)
            return (
                f"OneNote page '{page_id}' updated successfully with "
                f"{len(patch_commands)} patch command(s)."
            )
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to update OneNote page '{page_id}': {e}"
            ) from e

    def onenote_replace_page_content(self, page_id: str, html_content: str) -> str:
        """Replace the entire body of a OneNote page with new HTML content.

        Convenience wrapper around onenote_update_page() that generates a single
        PATCH command to replace the full page body.
        html_content should be a plain HTML fragment (no <html>/<head> wrapper).

        Returns a success confirmation string.
        """
        if not page_id:
            raise ToolException("page_id is required")
        if not html_content:
            raise ToolException("html_content is required")
        return self.onenote_update_page(
            page_id,
            [{"target": "body", "action": "replace", "content": html_content}],
        )

    def onenote_delete_page(self, page_id: str) -> str:
        """Permanently delete a OneNote page on this site.

        This action is irreversible.
        Returns a success confirmation string.
        """
        if not page_id:
            raise ToolException("page_id is required")
        try:
            self._delete(f"{self._onenote_prefix}/pages/{page_id}")
            return f"OneNote page '{page_id}' deleted successfully."
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(
                f"Failed to delete OneNote page '{page_id}': {e}"
            ) from e

    # ------------------------------------------------------------------ #
    #  Sharing Links                                                      #
    # ------------------------------------------------------------------ #

    _SHARING_LINK_MAX_SIZE = 20 * 1024 * 1024
    # Mirrors the chat-attachment image cap enforced by the backend. Kept in
    # sync manually: there is no shared constant importable from the SDK, so
    # update this if the platform chat-attachment limit changes.
    _SHARING_LINK_MAX_IMAGE_SIZE = 3 * 1024 * 1024

    @staticmethod
    def _get_file_extension(file_name: str) -> str:
        """Return the lowercased extension (with leading dot), or '' if none."""
        return ('.' + file_name.rsplit('.', 1)[-1].lower()) if '.' in file_name else ''

    def _max_size_for_file(self, file_name: str) -> int:
        """Return the max allowed size in bytes for a file based on its type.

        Size-gating for sharing links is introduced by this change, so the
        classification follows the platform's existing attachment policy rather
        than any prior behavior of this tool:

        - Raster images get the tight 3 MB cap. For them, file size closely
          approximates the base64 payload sent to the vision model, so a
          byte-size limit is an effective guard.
        - SVG is excluded from that cap and keeps the default 20 MB limit. This
          mirrors how the chat-attachment layer classifies SVG (with documents,
          not images) for size-gating.
        - All other supported files also use the default 20 MB limit.
        """
        from elitea_sdk.runtime.langchain.document_loaders.constants import loaders_map

        ext = self._get_file_extension(file_name)
        mime_type = (loaders_map.get(ext) or {}).get('mime_type', '')
        if mime_type.startswith('image/') and ext != '.svg':
            return self._SHARING_LINK_MAX_IMAGE_SIZE
        return self._SHARING_LINK_MAX_SIZE

    def _stream_download_to_tempfile(
        self,
        url: str,
        file_name: str,
        timeout: int = 120,
        headers: Optional[dict] = None,
        cookies: Optional[dict] = None,
        max_size: Optional[int] = None,
    ) -> str:
        """Stream download a file to a temporary file with size limit enforcement.

        Downloads in chunks to minimize memory usage. Aborts early if size limit
        is exceeded during download.

        Args:
            url: Download URL
            file_name: Original file name (used for temp file extension)
            timeout: Request timeout in seconds
            headers: Optional request headers
            cookies: Optional request cookies
            max_size: Max allowed size in bytes. Defaults to the per-type limit
                derived from ``file_name`` (images 3 MB, everything else 20 MB).

        Returns:
            Path to temporary file containing downloaded content

        Raises:
            ToolException: If download exceeds size limit or fails
        """
        if max_size is None:
            max_size = self._max_size_for_file(file_name)
        try:
            return stream_download_to_tempfile(
                url=url,
                file_name=file_name,
                max_size=max_size,
                timeout=timeout,
                headers=headers,
                cookies=cookies,
            )
        except FileSizeLimitExceeded as e:
            raise ToolException(
                _format_oversize_message(
                    e.file_name, e.max_size,
                    is_image=(max_size == self._SHARING_LINK_MAX_IMAGE_SIZE),
                )
            ) from e
        except EmptyFileError as e:
            raise ToolException(f"Downloaded file '{e.file_name}' is empty.") from e
        except DownloadError as e:
            raise ToolException(f"Failed to download file '{e.file_name}': {e.cause}") from e

    def _validate_sharing_link_file(self, file_name: str, file_size: Optional[int]) -> None:
        """Validate file type and size before downloading from sharing link.

        Args:
            file_name: Name of the file from Graph API metadata
            file_size: Size of the file in bytes (may be None if unavailable)

        Raises:
            ToolException: If file type is unsupported or file is too large
        """
        from elitea_sdk.runtime.langchain.document_loaders.constants import loaders_map

        max_size = self._max_size_for_file(file_name)
        if file_size is not None and file_size > max_size:
            raise ToolException(
                _format_oversize_message(
                    file_name, max_size,
                    is_image=(max_size == self._SHARING_LINK_MAX_IMAGE_SIZE),
                    actual_bytes=file_size,
                )
            )

        # Check file extension against loaders_map
        ext = self._get_file_extension(file_name)

        if not ext:
            # Files without extensions cannot be reliably processed
            raise ToolException(
                f"File '{file_name}' has no extension. "
                f"Cannot determine file type for processing."
            )

        if ext not in loaders_map:
            raise ToolException(
                f"File type '{ext}' is not supported. "
                f"Supported formats include documents (PDF, DOCX, XLSX, PPTX), "
                f"text files (TXT, MD, CSV, JSON, HTML, XML), "
                f"images (PNG, JPG, JPEG, GIF, WEBP, BMP, SVG), "
                f"and common code files. Archives (ZIP, RAR), media (MP4, MP3), "
                f"and executables are not supported."
            )

        # Check for double-extension attack (e.g., malware.zip.pdf)
        # Split on all dots and check if any intermediate extension is dangerous
        dangerous_extensions = {'.zip', '.rar', '.7z', '.tar', '.gz', '.exe', '.msi',
                                '.bat', '.cmd', '.sh', '.mp4', '.avi', '.mov', '.mp3',
                                '.wav', '.dll', '.so', '.bin'}
        name_lower = file_name.lower()
        parts = name_lower.split('.')
        if len(parts) > 2:  # Has multiple extensions
            for part in parts[1:-1]:  # Check intermediate extensions (not first/last)
                intermediate_ext = '.' + part
                if intermediate_ext in dangerous_extensions:
                    raise ToolException(
                        f"File '{file_name}' has suspicious double extension. "
                        f"Files with intermediate extensions like '{intermediate_ext}' are not allowed."
                    )

    @staticmethod
    def _excel_over_limit(exc: ExcelReadLimitExceeded, file_name: str,
                          start_line: Optional[int], end_line: Optional[int],
                          tool_name: str) -> Dict[str, Any]:
        """Turn an over-limit workbook into guidance instead of a bare raise.

        A workbook big enough to trip the pre-parse estimate never reaches the
        output cap — it raises first — so without this catch the largest Excel
        files escape the sharing-link read guard entirely. Unlike read_document
        this tool takes no sheet_name, so there is no narrowing lever to offer.
        """
        return build_excel_over_limit_response(
            exc.estimate, filename=file_name,
            requested=describe_requested_range(start_line, end_line),
            tool_name=tool_name,
            supports_sheet_name=False,
        )

    def read_file_from_sharing_link(self, sharing_url: str, is_capture_image: bool = False,
                                    start_line: Optional[int] = None,
                                    end_line: Optional[int] = None
                                    ) -> Union[str, Dict[str, Any]]:
        """Read a file from a SharePoint/OneDrive sharing link.

        Supports:
        - Personal OneDrive: https://company-my.sharepoint.com/:x:/p/user/...
        - SharePoint sites: https://company.sharepoint.com/:x:/s/site/...

        File validation:
        - Maximum file size: 20 MB
        - Supported formats: documents (PDF, DOCX, XLSX, etc.), text files,
          images, and code files
        - Unsupported: archives (ZIP, RAR), videos (MP4), audio files, executables

        Args:
            sharing_url: Full HTTPS sharing link URL
            is_capture_image: When True and an LLM is configured, embedded images
                are recognized and transcribed via the vision pipeline.
            start_line: Starting line number (1-indexed, inclusive) for a partial read
            end_line: Ending line number (1-indexed, inclusive) for a partial read

        Returns:
            Parsed text content of the file, or content_too_large guidance when the
            parsed content exceeds the output cap

        Raises:
            ToolException: If URL is invalid, file type is unsupported, or file
                          exceeds size limit
        """
        return self._read_sharing_link(
            sharing_url, is_capture_image, start_line, end_line,
            tool_name="read_file_from_sharing_link")

    def _read_sharing_link(self, sharing_url: str, is_capture_image: bool,
                           start_line: Optional[int], end_line: Optional[int],
                           tool_name: str) -> Union[str, Dict[str, Any]]:
        if not sharing_url or not sharing_url.startswith('https://'):
            raise ToolException("Invalid sharing URL. Must be a full HTTPS URL.")

        # Encode URL for Graph /shares endpoint (base64url with u! prefix)
        share_id = self._encode_share_id(sharing_url)
        url = f"{_GRAPH_BASE}/shares/{share_id}/driveItem"
        headers = {**self._auth_headers(), "Prefer": "redeemSharingLinkIfNecessary"}

        resp = requests.get(url, headers=headers, timeout=60)
        if resp.status_code == 401 and self._try_refresh_token():
            headers = {**self._auth_headers(), "Prefer": "redeemSharingLinkIfNecessary"}
            resp = requests.get(url, headers=headers, timeout=60)

        if resp.status_code == 403:
            # Graph API can't access cross-tenant public links, try direct download
            # Note: _download_public_link validates file type/size via HEAD request before downloading
            file_name, temp_path = self._download_public_link(sharing_url)
            if temp_path:
                try:
                    result = parse_file_content(
                        file_path=temp_path, llm=self.llm,
                        is_capture_image=is_capture_image,
                        image_cache=self._image_cache,
                    )
                    return bound_read_result(
                        result, file_name, start_line=start_line, end_line=end_line)
                except ExcelReadLimitExceeded as e:
                    return self._excel_over_limit(
                        e, file_name, start_line, end_line, tool_name)
                finally:
                    # Always clean up temp file
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
            try:
                error_msg = resp.json().get('error', {}).get('message', '')
            except Exception:
                error_msg = ''
            raise ToolException(error_msg or "Access denied to sharing link")

        self._raise_with_body(resp)
        return self._read_drive_item(
            resp.json(), f"{_GRAPH_BASE}/shares/{share_id}/driveItem/content",
            is_capture_image, start_line, end_line, tool_name)

    def read_file_from_url(self, url: str, is_capture_image: bool = False,
                           start_line: Optional[int] = None,
                           end_line: Optional[int] = None
                           ) -> Union[str, Dict[str, Any]]:
        """Read the single file a SharePoint/OneDrive browser URL points at.

        The URL is resolved to its driveItem with targeted Graph lookups, so the
        containing folder is never enumerated. Sharing links are redeemed the
        same way :meth:`read_file_from_sharing_link` redeems them.
        """
        target = parse_sharepoint_file_url(url)
        if target.is_sharing_link:
            return self._read_sharing_link(
                url.strip(), is_capture_image, start_line, end_line,
                tool_name="read_file_from_url")

        item_url, item = self._locate_drive_item(target)
        if 'file' not in item:
            raise ToolException(NOT_A_FILE_URL_MESSAGE)
        return self._read_drive_item(
            item, f"{item_url}/content", is_capture_image, start_line, end_line,
            tool_name="read_file_from_url")

    def find_linked_file(self, url: str) -> Optional[dict]:
        """The driveItem of the file an https link points at, or None when the link is no file the sign-in
        can read. Raises when Graph does not answer, because the file may exist then.

        A path of this site, taken from the link or from its viewer parameters, is read from its drive,
        which needs no ``/shares`` permission. A sharing link goes to ``/shares``. Every other link, and
        a path the drives do not hold, is located as :meth:`read_file_from_url` locates it. A link with
        dot segments or a backslash in one of those paths is no file.
        """
        link, site = urlparse(url), urlparse(self.site_url)
        target: Optional[SharepointFileUrl] = None
        try:
            target = parse_sharepoint_file_url(url)
        except ToolException:
            pass  # a link of an unknown shape can still be a path a drive of this site holds
        paths =(unquote(link.path), *(target.server_relative_paths if target else ()))
        # The HTTP client collapses dot segments, which moves the read to another Graph resource
        if any("\\" in path or {".", ".."} & set(path.split("/")) for path in paths):
            return None
        if link.hostname == site.hostname:
            prefix = unquote(site.path).casefold() + "/"
            for path in dict.fromkeys(path.rstrip("/") for path in paths):
                if not path.casefold().startswith(prefix):
                    continue
                # quote() here, because the resolver decodes its argument and these paths are decoded
                for drive_id, relative in self._resolve_drive_and_folder(quote(path), probe=False):
                    if not relative:
                        continue
                    item = self._get_linked_item(
                        f"{_GRAPH_BASE}/drives/{drive_id}/root:/{quote(relative, safe='/')}")
                    if item is not None:
                        return item if "file" in item else None
        if target is None:
            return None
        if target.is_sharing_link:
            item = self._get_linked_item(f"{_GRAPH_BASE}/shares/{self._encode_share_id(url)}/driveItem")
        else:
            try:
                _, item = self._locate_drive_item(target, get=self._get_linked_item)
            except McpAuthorizationRequired:
                raise
            except ToolException:
                return None
            except requests.HTTPError as exc:
                # The drive list is read outside _get_linked_item, so its refusal arrives as an error
                if getattr(exc.response, "status_code", None) in (403, 404):
                    return None
                raise
        return item if item and "file" in item else None

    def _get_linked_item(self, url: str, forbidden_means_missing: bool = True) -> Optional[dict]:
        """Like :meth:`_get_json_or_none` for a link a page holds: a refused read is always a missing
        file, a throttled one is retried, and no other failure becomes a ``ToolException``."""
        resp = send_with_retry(lambda: self._get_raw(
            url, headers={"Accept": "application/json"}, timeout=60, allow_redirects=False))
        if resp.status_code in (400, 403, 404):
            return None
        if resp.status_code != 200:
            raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
        item = resp.json()
        return item if isinstance(item, dict) else None

    def _locate_drive_item(self, target: SharepointFileUrl,
                           get: Optional[Callable[..., Optional[dict]]] = None) -> Tuple[str, dict]:
        get = get or self._get_json_or_none
        if target.server_relative_paths:
            for path in target.server_relative_paths:
                file_url = f"https://{target.host}{quote(path)}"
                item_url = f"{_GRAPH_BASE}/shares/{self._encode_share_id(file_url)}/driveItem"
                item = get(item_url, forbidden_means_missing=True)
                if item is not None:
                    return item_url, item
        else:
            site = get(
                f"{_GRAPH_BASE}/sites/{target.host}:{quote(target.site_path)}"
                if target.site_path else f"{_GRAPH_BASE}/sites/{target.host}")
            if site is not None:
                for drive_url in self._candidate_drive_urls(site['id']):
                    item_url = f"{drive_url}/items/{target.unique_id}"
                    item = get(item_url)
                    if item is not None:
                        return item_url, item
        raise ToolException(
            "File not found or access denied: the URL does not resolve to a SharePoint "
            "file you can access. Check that the URL is complete, that the file still "
            "exists, and that your account can open it.")

    def _candidate_drive_urls(self, site_id: str) -> Generator[str, None, None]:
        yield f"{_GRAPH_BASE}/sites/{site_id}/drive"
        drives = self._get(
            f"{_GRAPH_BASE}/sites/{site_id}/drives", params={"$select": "id"})
        for drive in drives.get('value', []):
            yield f"{_GRAPH_BASE}/drives/{drive['id']}"

    def _get_json_or_none(self, url: str, forbidden_means_missing: bool = False
                          ) -> Optional[dict]:
        """Graph's /shares answers 403 both for an unresolvable path and for a file
        the user cannot open, so callers there pass forbidden_means_missing."""
        resp = self._get_raw(url, headers={"Accept": "application/json"}, timeout=60)
        if resp.status_code in (400, 404) or (forbidden_means_missing and resp.status_code == 403):
            return None
        if resp.status_code == 403:
            raise ToolException(
                "Access denied: your account does not have permission to read this "
                "SharePoint file.")
        self._raise_with_body(resp)
        return resp.json()

    @staticmethod
    def _encode_share_id(url: str) -> str:
        encoded = base64.b64encode(url.encode('utf-8')).decode('utf-8')
        return 'u!' + encoded.rstrip('=').replace('/', '_').replace('+', '-')

    def _read_drive_item(self, item: dict, content_url: str, is_capture_image: bool,
                         start_line: Optional[int], end_line: Optional[int],
                         tool_name: str) -> Union[str, Dict[str, Any]]:
        file_name = item.get('name', 'unknown')
        # Validate file type and size BEFORE downloading content
        self._validate_sharing_link_file(file_name, item.get('size'))

        download_url = item.get('@microsoft.graph.downloadUrl')
        if not download_url:
            download_url = content_url
            headers = self._auth_headers()
        else:
            headers = None

        temp_path = self._stream_download_to_tempfile(
            url=download_url,
            file_name=file_name,
            timeout=120,
            headers=headers,
        )

        try:
            result = parse_file_content(
                file_path=temp_path, llm=self.llm,
                is_capture_image=is_capture_image,
                image_cache=self._image_cache)
            return bound_read_result(
                result, file_name, start_line=start_line, end_line=end_line)
        except ExcelReadLimitExceeded as e:
            return self._excel_over_limit(e, file_name, start_line, end_line, tool_name)
        finally:
            # Always clean up temp file
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def _download_public_link(self, sharing_url: str) -> Tuple[str, Optional[str]]:
        """Download a file from a public sharing link directly.

        Fallback for cross-tenant public links that Graph API returns 403 for.
        Validates file size via Content-Length header BEFORE downloading content.
        Uses streaming download to minimize memory usage.

        Returns (filename, temp_file_path) on success, (filename, None) on failure.
        Caller is responsible for cleaning up the temp file.

        Raises:
            ToolException: If file exceeds size limit or has unsupported type
        """

        try:
            # Get FedAuth cookie from initial redirect
            resp = requests.get(sharing_url, allow_redirects=False, timeout=30)
            if resp.status_code not in (301, 302):
                return 'unknown', None

            fedauth = None
            for cookie in resp.cookies:
                if cookie.name == 'FedAuth':
                    fedauth = cookie.value
                    break
            if not fedauth:
                match = re.search(r'FedAuth=([^;]+)', resp.headers.get('Set-Cookie', ''))
                if match:
                    fedauth = match.group(1)
            if not fedauth:
                return 'unknown', None

            # Extract file path from redirect URL
            location = resp.headers.get('Location', '')
            if not location:
                return 'unknown', None

            parsed = urlparse(location)
            file_path = parse_qs(parsed.query).get('id', [None])[0]
            if not file_path:
                return 'unknown', None

            file_path = unquote(file_path)
            file_name = file_path.rsplit('/', 1)[-1] if '/' in file_path else 'unknown'

            # First, do a HEAD request to check Content-Length before downloading
            download_url = f"{parsed.scheme}://{parsed.netloc}{file_path}"
            head_resp = requests.head(download_url, cookies={'FedAuth': fedauth}, timeout=30)

            # Validate file type and size BEFORE downloading content
            content_length = head_resp.headers.get('Content-Length')
            file_size = int(content_length) if content_length else None
            self._validate_sharing_link_file(file_name, file_size)

            temp_path = self._stream_download_to_tempfile(
                url=download_url,
                file_name=file_name,
                timeout=120,
                cookies={'FedAuth': fedauth},
            )

            return file_name, temp_path
        except ToolException:
            raise  # Re-raise validation errors
        except Exception as e:
            logging.warning("Public link download failed: %s", e)
            return 'unknown', None
