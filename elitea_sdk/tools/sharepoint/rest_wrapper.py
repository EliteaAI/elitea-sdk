"""SharePoint REST / office365-rest-python-client wrapper.

Used when *client_id + client_secret* (app credentials) or a plain bearer
*token* (without Graph scopes) are provided.  Falls back automatically to the
:class:`authorization_helper.SharepointAuthorizationHelper` Graph API client
when the primary REST call fails.
"""
from __future__ import annotations

import logging
import time
from io import BytesIO
from typing import Callable, List, Optional

from langchain_core.tools import ToolException

from .base_wrapper import BaseSharepointWrapper
from .utils import decode_sharepoint_string
from ...runtime.langchain.document_loaders.image_cache import ImageDescriptionCache

# Ends the gap text of a start folder that a library does not have, so a caller that looks in every library can tell
# it from a folder that could not be read
FOLDER_NOT_IN_LIBRARY = ': the folder is not in this library'


class EmptyFallbackResult(ToolException):
    """REST refused a list read and Graph answered with nothing, which a place that holds nothing also gives."""


class SharepointRestWrapper(BaseSharepointWrapper):
    """Concrete SharePoint wrapper backed by *office365-rest-python-client*.

    Args:
        client: Already-authenticated ``office365.sharepoint.client_context.ClientContext``
                instance.
        site_url: Full SharePoint site URL.
        client_id: Azure AD / ACS application (client) ID — used when building
                   the Graph API fallback helper.
        client_secret: Raw (plain-text) client secret — used for the fallback.
        elitea: Optional EliteA client (needed by :meth:`upload_file` /
               :meth:`add_attachment_to_list_item` to resolve artifact paths).
        llm: Optional LLM instance forwarded to the content parser.
    """

    def __init__(self, client, site_url: str,
                 client_id: Optional[str] = None,
                 client_secret: Optional[str] = None,
                 elitea=None, llm=None):
        self._client = client
        self.site_url = site_url
        self._client_id = client_id
        self._client_secret = client_secret   # plain text already
        self.elitea = elitea
        self.llm = llm
        # Per-wrapper LRU cache for image → LLM-description dedup shared across
        # every parse_file_content call issued by this wrapper instance.
        self._image_cache = ImageDescriptionCache()

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _cause_of(self, rest_error: Exception, graph_error: Exception) -> Exception:
        """What the error of a failed Graph fallback is chained to: the Graph failure.

        With an app secret Graph signs in on its own, so the handled REST error is taken out from behind the Graph
        one: its 401 would pass for a rejected sign-in.
        """
        if self._client_secret:
            link = graph_error
            while link is not None:
                if link.__context__ is rest_error:
                    link.__context__ = None
                link = link.__cause__ or link.__context__
        return graph_error

    def _graph_helper(self):
        """Return a :class:`SharepointAuthorizationHelper` for fallback calls."""
        from urllib.parse import urlparse
        from .authorization_helper import SharepointAuthorizationHelper

        # Extract tenant from site_url (e.g., "tenant" from "https://tenant.sharepoint.com/...")
        tenant = ""
        if self.site_url:
            parsed = urlparse(self.site_url)
            if parsed.hostname:
                # Extract first segment: tenant.sharepoint.com → tenant
                tenant = parsed.hostname.split('.')[0]

        return SharepointAuthorizationHelper(
            client_id=self._client_id,
            client_secret=self._client_secret,
            tenant=tenant,
            scope="",
            token_json="",
        )

    def library_list_client(self):
        """Graph list reads for library mode with an app-only Graph token from the app credentials."""
        if not (self._client_id and self._client_secret):
            return super().library_list_client()
        from .library_metadata import GraphListClient, LibraryMetadataError
        token_holder: dict = {}

        def get_token() -> str:
            if 'token' not in token_holder:
                try:
                    token_holder['token'], _ = self._graph_helper().generate_token_and_site_id(self.site_url)
                except Exception as exc:   # the helper's message may carry the token endpoint, not secrets
                    logging.warning("[SP-library] app-only Graph token failed: %s", type(exc).__name__)
                    raise LibraryMetadataError(
                        "Could not get a Microsoft Graph token with the app credentials. Check the client id, "
                        "the secret and that the app has the Graph Sites.Read.All application permission.")
            return token_holder['token']

        def refresh() -> bool:   # app-only tokens are re-issued, not refreshed: drop the cached one once
            return token_holder.pop('token', None) is not None

        return GraphListClient(self.site_url, get_token=get_token, refresh=refresh)

    def _rest_bfs_files(self, root_folder_url: str, limit_files: int,
                        on_listing_gap: Callable[[str], None] | None = None) -> list:
        """Enumerate files using parallel BFS with non-recursive per-folder REST calls.

        A folder that cannot be read is skipped so the rest of the listing survives, but the
        files below it are then missing, so each skipped folder is reported as a listing gap.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import threading

        MAX_WORKERS = 16
        raw_files: list = []
        files_lock = threading.Lock()
        folders_visited = 0
        visited_lock = threading.Lock()
        _t_start = time.perf_counter()

        def fetch_folder(folder_url: str):
            folder_ref = self._client.web.get_folder_by_server_relative_path(folder_url)
            files = folder_ref.files.get().execute_query()
            subfolders = folder_ref.folders.get().execute_query()
            sub_urls = [
                sf.properties.get('ServerRelativeUrl', '')
                for sf in subfolders
                if sf.properties.get('ServerRelativeUrl', '').rstrip('/').split('/')[-1] != 'Forms'
            ]
            return list(files), [u for u in sub_urls if u]

        queue = [root_folder_url]
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            while queue:
                with files_lock:
                    if len(raw_files) >= limit_files:
                        break
                wave, queue = queue[:MAX_WORKERS], queue[MAX_WORKERS:]
                futures = {executor.submit(fetch_folder, url): url for url in wave}
                for future in as_completed(futures):
                    with visited_lock:
                        folders_visited += 1
                    try:
                        files, sub_urls = future.result()
                        with files_lock:
                            raw_files.extend(files)
                            current_count = len(raw_files)
                        if current_count < limit_files:
                            queue.extend(sub_urls)
                    except Exception as e:
                        logging.warning(
                            "[SP-REST][BFS] skipping %r — %s: %s",
                            futures[future], type(e).__name__, e)
                        if on_listing_gap:
                            gap = "a folder could not be read"
                            status = getattr(getattr(e, 'response', None), 'status_code', None)
                            # A start folder with no "/" is the library itself, not a folder in it
                            if status == 404 and futures[future] == root_folder_url and '/' in root_folder_url:
                                gap += FOLDER_NOT_IN_LIBRARY
                            on_listing_gap(gap)

        _total = time.perf_counter() - _t_start
        logging.info(
            "[SP-REST][BFS] folders_visited=%d files_found=%d total_time=%.3fs",
            folders_visited, len(raw_files), _total)
        return raw_files[:limit_files]

    # ------------------------------------------------------------------ #
    #  Lists                                                               #
    # ------------------------------------------------------------------ #

    def read_list(self, list_title: str, limit: int = 1000):
        """Reads a specified List in sharepoint site. Number of list items is limited by limit (default is 1000)."""
        try:
            target_list = self._client.web.lists.get_by_title(list_title)
            self._client.load(target_list)
            self._client.execute_query()
            items = target_list.items.top(limit).get().execute_query()
            logging.info("%d items loaded from SharePoint REST API.", len(items))
            return [item.properties for item in items]
        except Exception as base_e:
            logging.warning(
                "Primary SharePoint REST list read failed: %s. Trying Graph API fallback.", base_e)
            try:
                graph_items = self._graph_helper().get_list_items(
                    self.site_url, list_title, limit)
                if graph_items:
                    logging.info("%d items loaded via Graph API fallback.", len(graph_items))
                    return graph_items
                raise EmptyFallbackResult(
                    "List appears empty or inaccessible via both REST and Graph APIs.") from None
            except ToolException:
                raise
            except Exception as graph_e:
                logging.error("Graph API fallback failed: %s", graph_e)
                raise ToolException(
                    f"Cannot read list '{list_title}'. "
                    f"Check list name and permissions: {base_e} | {graph_e}") from self._cause_of(base_e, graph_e)

    # BaseTemplate values to exclude from get_lists results
    # 101 = Document Library, 119 = Site Pages
    EXCLUDED_LIST_TEMPLATES = {101, 119}

    def get_lists(self):
        """Returns all SharePoint lists available on the site with their titles, IDs, and descriptions.

        Note: Document Libraries (BaseTemplate=101) and Site Pages (BaseTemplate=119) are excluded.
        Use get_files() to access document library contents.
        """
        try:
            lists = self._client.web.lists.get().execute_query()
            result = []
            for lst in lists:
                if lst.properties.get('Hidden', False):
                    continue
                # Skip non-list templates (Document Libraries, Site Pages, etc.)
                if lst.properties.get('BaseTemplate', 0) in self.EXCLUDED_LIST_TEMPLATES:
                    continue
                result.append({
                    'Title': lst.properties.get('Title', ''),
                    'Id': lst.properties.get('Id', ''),
                    'Description': lst.properties.get('Description', ''),
                    'ItemCount': lst.properties.get('ItemCount', 0),
                    'BaseTemplate': lst.properties.get('BaseTemplate', 0),
                })
            return result
        except Exception as base_e:
            logging.warning(
                "Primary SharePoint REST lists fetch failed: %s. Trying Graph API fallback.", base_e)
            try:
                graph_lists = self._graph_helper().get_lists(self.site_url)
                if graph_lists:
                    return graph_lists
                raise EmptyFallbackResult(
                    "No lists found or inaccessible via both REST and Graph APIs.") from None
            except ToolException:
                raise
            except Exception as graph_e:
                logging.error("Graph API fallback failed: %s", graph_e)
                raise ToolException(
                    f"Cannot retrieve lists. Check permissions: {base_e} | {graph_e}") from self._cause_of(base_e, graph_e)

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
            lists = self._client.web.lists.get().execute_query()
            target_list = next(
                (l for l in lists
                 if l.properties.get('Title', '').lower() == list_title.lower()),
                None)
            if not target_list:
                raise RuntimeError(f"List '{list_title}' not found")

            fields = target_list.fields.get().execute_query()
            result = []
            for field in fields:
                props = field.properties
                if props.get('Hidden', False) or props.get('ReadOnlyField', False):
                    continue
                field_type = props.get('TypeAsString', '').lower()
                if 'lookup' in field_type:
                    continue

                column_info = {
                    'name': props.get('InternalName', props.get('Title', '')),
                    'displayName': props.get('Title', props.get('InternalName', '')),
                    'columnType': 'text',
                    'required': props.get('Required', False),
                }
                if field_type in ('text', 'note'):
                    column_info['columnType'] = 'text'
                elif field_type in ('number', 'currency'):
                    column_info['columnType'] = 'number'
                elif field_type == 'boolean':
                    column_info['columnType'] = 'boolean'
                elif field_type == 'datetime':
                    column_info['columnType'] = 'dateTime'
                elif field_type in ('choice', 'multichoice'):
                    column_info['columnType'] = 'choice'
                    choices = props.get('Choices', [])
                    if choices:
                        column_info['choice'] = {'choices': choices}

                result.append(column_info)
            return result
        except Exception as base_e:
            logging.warning(
                "REST API failed for get_list_columns: %s. Trying Graph API fallback.", base_e)
            try:
                return self._graph_helper().get_list_columns(self.site_url, list_title)
            except Exception as graph_e:
                raise ToolException(f"Get list columns failed: {graph_e}") from graph_e

    def create_list_item(self, list_title: str, fields: dict):
        """Create a new item in a SharePoint list."""
        if not list_title:
            raise ToolException("list_title is required")
        if not fields or not isinstance(fields, dict):
            raise ToolException("fields must be a non-empty dictionary")
        try:
            lists = self._client.web.lists.get().execute_query()
            target_list = next(
                (l for l in lists
                 if l.properties.get('Title', '').lower() == list_title.lower()),
                None)
            if not target_list:
                raise RuntimeError(f"List '{list_title}' not found")

            new_item = target_list.add_item(fields).execute_query()
            result = {
                'id': new_item.properties.get('Id', ''),
                'fields': new_item.properties,
            }
            logging.info("Created list item %s in list '%s'", result['id'], list_title)
            return result
        except Exception as base_e:
            logging.warning(
                "REST API failed for create_list_item: %s. Trying Graph API fallback.", base_e)
            try:
                graph_result = self._graph_helper().create_list_item(
                    self.site_url, list_title, fields)
                logging.info("Created list item via Graph API: %s", graph_result.get('id'))
                return graph_result
            except Exception as graph_e:
                raise ToolException(f"Create list item failed: {graph_e}") from graph_e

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
        Lists all files including files from subfolders.
        If folder name is specified, lists files under that folder; otherwise lists
        from the root catalog (Shared Documents).
        Number of files is limited by limit_files (default is 100).

        If form_name is specified alone, only files from the specified form will be returned.
        If both form_name and folder_name are specified, form_name pins the document library
        and folder_name is treated as a subfolder path relative to that library's root.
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

        def _report_gap(reason: str) -> None:
            if on_listing_gap:
                on_listing_gap(reason)

        try:
            _t_start = time.perf_counter()

            # Fast path: Graph API (avoids slow REST recursive call)
            if folder_name:
                try:
                    _t_graph = time.perf_counter()
                    graph_result = self._graph_helper().get_files_list(
                        self.site_url, folder_name, limit_files,
                        include_extensions=include_extensions,
                        skip_extensions=skip_extensions,
                        form_name=form_name,
                        on_file_skipped=on_file_skipped,
                        on_listing_gap=on_listing_gap)
                    logging.info(
                        "[SP-REST][get_files_list] Graph fast path — files=%d time=%.3fs",
                        len(graph_result), time.perf_counter() - _t_graph)
                    return graph_result
                except Exception as graph_fast_e:
                    logging.warning(
                        "[SP-REST][get_files_list] Graph fast path failed (%.3fs): %s — "
                        "falling back to REST BFS.",
                        time.perf_counter() - _t_start, graph_fast_e)
                    # The REST listing gives other item ids than Graph, so a later run could not match them.
                    _report_gap("the listing fell back from Graph to REST")

            # Slow path: REST parallel BFS
            all_libraries = (
                self._client.web.lists
                .filter("BaseTemplate eq 101 and Title ne 'Form Templates' "
                        "and Title ne 'Site Assets' and Title ne 'Style Library'")
                .get().execute_query()
            )

            result = []
            limit_files = limit_files or 100
            norm_include = normalize_extension_filters(include_extensions)
            norm_skip = normalize_extension_filters(skip_extensions)
            _report_skipped = skip_reporter(on_file_skipped)

            site_segments = [s for s in self.site_url.strip('/').split('/') if s][-2:]
            full_path_prefix = '/'.join(site_segments)

            lib_access_failures = 0
            lib_attempted = 0

            for lib in all_libraries:
                library_type = decode_sharepoint_string(lib.properties["EntityTypeName"])
                library_title = lib.properties.get("Title", "")
                if form_name and (
                    form_name.lower() != library_type.lower()
                    and form_name.lower() != library_title.lower()
                ):
                    continue

                target_folder_url = library_type
                if folder_name:
                    if form_name:
                        target_folder_url = f"{library_type}/{folder_name.strip('/')}"
                    else:
                        folder_path = folder_name.strip('/')
                        folder_path_lower = folder_path.lower()
                        full_path_prefix_lower = full_path_prefix.lower()
                        if folder_path_lower.startswith(full_path_prefix_lower):
                            root_folder = lib.root_folder.get().execute_query()
                            root_folder_url = root_folder.properties.get(
                                'ServerRelativeUrl', '').strip('/')
                            if folder_path_lower.startswith(root_folder_url.lower()):
                                target_folder_url = folder_path[len(full_path_prefix) + 1:]
                            else:
                                continue
                        else:
                            target_folder_url = f"{library_type}/{folder_name}"

                lib_attempted += 1
                try:
                    _t_lib = time.perf_counter()
                    files = self._rest_bfs_files(
                        target_folder_url, limit_files - len(result), on_listing_gap=on_listing_gap)
                    logging.info(
                        "[SP-REST][get_files_list] library '%s' — files=%d time=%.3fs",
                        library_type, len(files), time.perf_counter() - _t_lib)
                except Exception as lib_e:
                    logging.warning("Skipping library '%s' — %s", library_type, lib_e)
                    lib_access_failures += 1
                    _report_gap("a document library could not be listed")
                    continue

                for file in files:
                    if f"{library_type}/Forms" in file.properties['ServerRelativeUrl']:
                        continue
                    if len(result) >= limit_files:
                        break
                    file_name = file.properties['Name']
                    if norm_skip and matches_extension_filter(file_name, norm_skip):
                        _report_skipped(file_name)
                        continue
                    if norm_include and not matches_extension_filter(file_name, norm_include):
                        _report_skipped(file_name)
                        continue
                    # Convert datetime to ISO string for JSON serialization
                    created = file.properties['TimeCreated']
                    modified = file.properties['TimeLastModified']
                    result.append({
                        'Name': file_name,
                        'Path': file.properties['ServerRelativeUrl'],
                        'Created': created.isoformat() if hasattr(created, 'isoformat') else str(created),
                        'Modified': modified.isoformat() if hasattr(modified, 'isoformat') else str(modified),
                        'Link': file.properties['LinkingUrl'],
                        'id': file.properties['UniqueId'],
                    })

            if len(result) >= limit_files:
                _report_gap("the file limit was reached before the listing ended")

            if not result and lib_attempted > 0 and lib_access_failures == lib_attempted:
                logging.warning(
                    "[SP-REST][get_files_list] All %d REST libraries failed — "
                    "falling back to Graph API.", lib_access_failures)
                try:
                    _t_graph = time.perf_counter()
                    graph_result = self._graph_helper().get_files_list(
                        self.site_url, folder_name, limit_files,
                        include_extensions=include_extensions,
                        skip_extensions=skip_extensions,
                        form_name=form_name,
                        on_file_skipped=on_file_skipped,
                        on_listing_gap=on_listing_gap)
                    logging.info(
                        "[SP-REST][get_files_list] Graph fallback — files=%d time=%.3fs",
                        len(graph_result), time.perf_counter() - _t_graph)
                    return graph_result
                except Exception as graph_e:
                    logging.error("Graph API fallback also failed: %s", graph_e)
                    raise ToolException(
                        f"Can not get files via REST or Graph API. "
                        f"Please, double check folder name and read permissions: {graph_e}")

            _t_total = time.perf_counter() - _t_start
            logging.info(
                "[SP-REST][get_files_list] DONE — files=%d size=%d chars time=%.3fs",
                len(result), len(str(result)), _t_total)
            if len(str(result)) > 50_000:
                logging.warning(
                    "[SP-REST][get_files_list] Large response (%d chars) — "
                    "consider reducing limit_files or adding filename filters.",
                    len(str(result)))

            return result
        except ToolException:
            raise
        except Exception as e:
            logging.warning(
                "[SP-REST][get_files_list] Exception after %.3fs (%s) — "
                "trying Graph API fallback.", time.perf_counter() - _t_start, e)
            try:
                _t_graph = time.perf_counter()
                _report_gap("the listing fell back from REST to Graph")
                files = self._graph_helper().get_files_list(
                    self.site_url, folder_name, limit_files,
                    include_extensions=include_extensions,
                    skip_extensions=skip_extensions,
                    form_name=form_name,
                    on_file_skipped=on_file_skipped,
                    on_listing_gap=on_listing_gap)
                logging.info(
                    "[SP-REST][get_files_list] Graph fallback — files=%d time=%.3fs",
                    len(files), time.perf_counter() - _t_graph)
                return files
            except Exception as graph_e:
                logging.error("REST failed: %s | Graph failed: %s", e, graph_e)
                raise ToolException(
                    f"Can not get files. Please, double check folder name and "
                    f"read permissions: {e} and {graph_e}") from self._cause_of(e, graph_e)

    def read_file(self, path: str, is_capture_image: bool = False,
                  page_number: Optional[int] = None, sheet_name: Optional[str] = None,
                  excel_by_sheets: bool = False):
        """Reads file located at the specified server-relative path."""
        from ..utils.content_parser import parse_file_content
        try:
            file = self._client.web.get_file_by_server_relative_path(path)
            self._client.load(file).execute_query()
            file_content = file.read()
            file_name = file.name
            self._client.execute_query()
        except Exception as e:
            try:
                file_content = self._graph_helper().get_file_content(self.site_url, path)
                file_name = path.split('/')[-1]
            except Exception as graph_e:
                logging.error(
                    "Failed to load file via REST (%s): %s. Check file name and path.", path, e)
                logging.error(
                    "Failed to load file via Graph API (%s): %s.", path, graph_e)
                raise ToolException(
                    f"File not found. Please, check file name and path: {e} and {graph_e}")

        return parse_file_content(
            file_name=file_name,
            file_content=file_content,
            is_capture_image=is_capture_image,
            page_number=page_number,
            sheet_name=sheet_name,
            excel_by_sheets=excel_by_sheets,
            llm=self.llm,
            image_cache=self._image_cache,
        )

    def load_file_content_in_bytes(self, path: str) -> bytes:
        try:
            file = self._client.web.get_file_by_server_relative_path(path)
            self._client.load(file).execute_query()
            file_content = file.read()
            self._client.execute_query()
            return file_content
        except Exception:
            return self._graph_helper().get_file_content(self.site_url, path)

    def upload_file(self, folder_path: str, filepath: Optional[str] = None,
                    filedata: Optional[str] = None, filename: Optional[str] = None,
                    replace: bool = True):
        """Upload file to SharePoint document library.

        Supports both artifact-based and direct content uploads. Files ≤4 MB use simple
        PUT, larger files use chunked upload sessions (5 MB chunks).

        Args:
            folder_path: Server-relative folder path including the document-library name.
                         Accepted formats:

                         * Default library:     ``'/sites/MySite/Shared Documents/folder'``
                         * Non-default library: ``'/sites/MySite/EliteA_test/folder'``
                         * Library root:        ``'/sites/MySite/EliteA_test'``
            filepath: File path in format /{bucket}/{filename} from artifact storage
                      (mutually exclusive with filedata)
            filedata: String content to upload as a file
                      (mutually exclusive with filepath)
            filename: Target filename. Required with filedata, optional with filepath
            replace: If True, overwrite existing file. If False, raise error on conflict

        Returns:
            dict with {id, webUrl, path, size, mime_type}
        """
        from ..utils import get_file_bytes_from_artifact, detect_mime_type

        if not filepath and not filedata:
            raise ToolException("Either filepath or filedata must be provided")
        if filepath and filedata:
            raise ToolException("Cannot specify both filepath and filedata")
        if filedata and not filename:
            raise ToolException("filename is required when using filedata")

        if filepath:
            file_bytes, artifact_filename = get_file_bytes_from_artifact(self.elitea, filepath)
            actual_filename = filename or artifact_filename
        else:
            file_bytes = filedata.encode('utf-8')
            actual_filename = filename

        # Normalize: SharePoint REST returns 404 for paths with a trailing slash
        folder_path = folder_path.rstrip('/')

        # Primary: SharePoint REST API (office365 client)
        _rest_exc = None
        try:
            target_folder = self._client.web.get_folder_by_server_relative_path(folder_path)
            self._client.load(target_folder)
            self._client.execute_query()

            if not replace:
                try:
                    existing = target_folder.files.get_by_url(actual_filename)
                    self._client.load(existing)
                    self._client.execute_query()
                    raise ToolException(
                        f"File '{actual_filename}' already exists at '{folder_path}'. "
                        f"Set replace=True to overwrite.")
                except ToolException:
                    raise
                except Exception:
                    pass  # File does not exist, proceed

            file_stream = BytesIO(file_bytes)
            uploaded = target_folder.upload_file(actual_filename, file_stream).execute_query()
            logging.info("File '%s' uploaded via REST to '%s'", actual_filename, folder_path)
            return {
                'id': uploaded.unique_id if hasattr(uploaded, 'unique_id') else '',
                'webUrl': uploaded.properties.get('LinkingUrl', ''),
                'path': uploaded.properties.get('ServerRelativeUrl', folder_path + '/' + actual_filename),
                'size': len(file_bytes),
                'mime_type': 'application/octet-stream',
            }
        except ToolException:
            raise
        except Exception as rest_e:
            _rest_exc = rest_e
            logging.warning(
                "REST upload failed for '%s': %s — falling back to Graph API.",
                actual_filename, rest_e)

        # Fallback: Graph API
        try:
            result = self._graph_helper().upload_file_to_library(
                site_url=self.site_url,
                folder_path=folder_path,
                filename=actual_filename,
                file_bytes=file_bytes,
                replace=replace,
            )
            logging.info("File '%s' uploaded via Graph API to '%s'", actual_filename, folder_path)
            return result
        except Exception as graph_e:
            raise ToolException(
                f"Upload failed via both REST and Graph API. "
                f"REST error: {_rest_exc} | Graph error: {graph_e}") from None

    def add_attachment_to_list_item(self, list_title: str, item_id: int,
                                    filepath: Optional[str] = None,
                                    filedata: Optional[str] = None,
                                    filename: Optional[str] = None,
                                    replace: bool = True):
        """Add attachment to SharePoint list item."""
        from ..utils import get_file_bytes_from_artifact

        if not filepath and not filedata:
            raise ToolException("Either filepath or filedata must be provided")
        if filepath and filedata:
            raise ToolException("Cannot specify both filepath and filedata")
        if filedata and not filename:
            raise ToolException("filename is required when using filedata")

        if filepath:
            file_bytes, artifact_filename = get_file_bytes_from_artifact(self.elitea, filepath)
            actual_filename = filename or artifact_filename
        else:
            file_bytes = filedata.encode('utf-8')
            actual_filename = filename

        try:
            target_list = self._client.web.lists.get_by_title(list_title)
            self._client.load(target_list)
            self._client.execute_query()

            list_item = target_list.get_item_by_id(item_id)
            self._client.load(list_item)
            self._client.execute_query()

            attachments = list_item.attachment_files
            self._client.load(attachments)
            self._client.execute_query()

            existing = next(
                (a for a in attachments
                 if a.properties.get('FileName', '').lower() == actual_filename.lower()),
                None)
            if existing:
                if not replace:
                    raise ToolException(
                        f"Attachment '{actual_filename}' already exists on list item "
                        f"{item_id}. Set replace=True to overwrite.")
                existing.delete_object()
                self._client.execute_query()

            file_object = BytesIO(file_bytes)
            file_object.name = actual_filename
            attachment = list_item.attachment_files.upload(file_object).execute_query()
            result = {
                'id': attachment.properties.get('ServerRelativeUrl', ''),
                'name': actual_filename,
                'size': len(file_bytes),
            }
            logging.info(
                "Attachment '%s' added to list '%s' item %d",
                actual_filename, list_title, item_id)
            return result
        except ToolException:
            raise
        except Exception as base_e:
            logging.warning(
                "REST API failed for add_attachment_to_list_item: %s. "
                "Trying Graph API fallback.", base_e)
            try:
                result = self._graph_helper().add_attachment_to_list_item(
                    self.site_url, list_title, item_id,
                    actual_filename, file_bytes, replace)
                logging.info(
                    "Attachment '%s' added to list '%s' item %d via Graph API fallback",
                    actual_filename, list_title, item_id)
                return result
            except Exception as graph_e:
                logging.error("Graph API fallback also failed: %s", graph_e)
                raise ToolException(
                    f"Attachment failed via both REST and Graph API. "
                    f"REST error: {base_e} | Graph error: {graph_e}")
