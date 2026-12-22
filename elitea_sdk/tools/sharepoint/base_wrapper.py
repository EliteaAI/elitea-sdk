"""Abstract base interface for SharePoint API implementations.

Two concrete implementations exist:
- :class:`SharepointRestWrapper`  : office365-rest-python-client (app credentials or REST token)
- :class:`SharepointGraphWrapper` : Microsoft Graph API (delegated access — requires token + scopes)
"""
import math
import os
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Union

from langchain_core.tools import ToolException

from ..utils.content_parser import parse_file_content
from ..utils.file_metadata import bound_read_result, describe_requested_range
from ..utils.http_utils import (
    DownloadError, EmptyFileError, FileSizeLimitExceeded, stream_download_to_tempfile, write_response_to_tempfile,
)
from .read_guidance import build_excel_over_limit_response
from ...runtime.langchain.constants import DEFAULT_MAX_OUTPUT_CHARS
from ...runtime.langchain.document_loaders.EliteAExcelLoader import ExcelReadLimitExceeded


def _format_oversize_message(file_name, max_bytes, is_image, *, actual_bytes=None, source="shared"):
    mb = 1024 * 1024
    limit_mb = max_bytes / mb
    scope = "images" if is_image else "files"
    if actual_bytes is None:
        size_clause = "it exceeds"
    else:
        actual_mb = math.ceil(actual_bytes / mb * 100) / 100
        size_clause = f"{actual_mb:.2f} MB exceeds"
    advice = " Try compressing it or sharing a smaller export." if source == "shared" else ""
    return (
        f"File '{file_name}' is too large: {size_clause} the "
        f"{limit_mb:.0f} MB limit for {source} {scope}.{advice}"
    )


class BaseSharepointWrapper(ABC):
    """Abstract base defining the SharePoint operations contract.

    All concrete wrappers must implement every abstract method so that the
    factory in :class:`SharepointApiWrapper` can transparently swap backends.
    """

    renews_from_saved_login = False

    # ------------------------------------------------------------------ #
    #  Lists                                                               #
    # ------------------------------------------------------------------ #

    @abstractmethod
    def read_list(self, list_title: str, limit: int = 1000):
        """Return items (up to *limit*) from the named list.

        Returns:
            list[dict] on success, :class:`ToolException` on failure.
        """

    @abstractmethod
    def get_lists(self):
        """Return all non-hidden lists on the site.

        Returns:
            list[dict] on success, :class:`ToolException` on failure.
        """

    @abstractmethod
    def get_list_columns(self, list_title: str):
        """Return column metadata for the named list.

        Returns:
            list[dict] on success, raises :class:`ToolException` on failure.
        """

    @abstractmethod
    def create_list_item(self, list_title: str, fields: dict):
        """Create a new item in the named list.

        Returns:
            dict with {id, fields, ...} on success, raises :class:`ToolException` on failure.
        """

    # ------------------------------------------------------------------ #
    #  Files                                                               #
    # ------------------------------------------------------------------ #

    @abstractmethod
    def get_files_list(
        self,
        folder_name: Optional[str] = None,
        limit_files: int = 100,
        form_name: Optional[str] = None,
        include_extensions: Optional[List[str]] = None,
        skip_extensions: Optional[List[str]] = None,
        on_file_skipped: Optional[Callable[[str], None]] = None,
        on_listing_gap: Callable[[str], None] | None = None,
    ):
        """Return a list of file metadata dicts from document libraries,
        including files from subfolders.

        Args:
            folder_name: Optional sub-folder path to restrict listing.
            limit_files: Maximum number of files to return.
            form_name: Optional Document Library name filter.
            include_extensions: If provided, only files whose name matches one
                of these extension, filename, or glob-style patterns are returned.
                Accepts values such as ``'pdf'``, ``'.pdf'``, ``'*.pdf'``, or
                ``'report.pdf'``; matched case-insensitively.
            skip_extensions: If provided, files whose name matches any of these
                extension, filename, or glob-style patterns are excluded. Same
                format as *include_extensions*.
            on_file_skipped: Called with the name of every file excluded by the
                filters, so indexing can report what it left out.
            on_listing_gap: Called with a short reason each time part of the
                source may be missing from the result (a limit, a page or a
                library that could not be read, a switch to another listing path).

        Returns:
            list[dict] on success, :class:`ToolException` on failure.
        """

    @abstractmethod
    def read_file(
        self,
        path: str,
        is_capture_image: bool = False,
        page_number: Optional[int] = None,
        sheet_name: Optional[str] = None,
        excel_by_sheets: bool = False,
    ):
        """Return parsed textual / structured content of the file at *path*.

        Returns:
            str | dict on success, :class:`ToolException` on failure.
        """

    @abstractmethod
    def load_file_content_in_bytes(self, path: str) -> bytes:
        """Return raw bytes of the file at *path*.

        Raises:
            RuntimeError | Exception on failure (do not return ToolException here
            since it is used as an internal helper for the indexer).
        """

    @abstractmethod
    def upload_file(
        self,
        folder_path: str,
        filepath: Optional[str] = None,
        filedata: Optional[str] = None,
        filename: Optional[str] = None,
        replace: bool = True,
    ):
        """Upload a file to a document library folder.

        Returns:
            dict with {id, webUrl, path, size, mime_type} on success.
        Raises:
            :class:`ToolException` on failure.
        """

    @abstractmethod
    def add_attachment_to_list_item(
        self,
        list_title: str,
        item_id: int,
        filepath: Optional[str] = None,
        filedata: Optional[str] = None,
        filename: Optional[str] = None,
        replace: bool = True,
    ):
        """Attach a file to a list item.

        Returns:
            dict with {id, name, size} on success.
        Raises:
            :class:`ToolException` on failure.
        """

    # ------------------------------------------------------------------ #
    #  OneNote  (Graph API only — delegated access required)             #
    # ------------------------------------------------------------------ #

    _ONENOTE_NOT_SUPPORTED = (
        "OneNote operations require Graph API delegated access. "
        "Provide token + scopes to enable OneNote support."
    )

    def onenote_get_notebooks(self, select: Optional[List[str]] = None) -> list:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_get_sections(self, notebook_id: str, select: Optional[List[str]] = None) -> list:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_get_pages(self, section_id: str, limit: int = 100, select: Optional[List[str]] = None) -> list:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_get_page_content(self, page_id: str) -> str:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_list_attachments(self, page_id: str) -> list:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_read_attachment(
        self,
        page_id: str,
        attachment_name: str,
        capture_images: bool = True,
    ) -> str:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_read_page(
        self,
        page_id: str,
        capture_images: bool = True,
        include_attachments: bool = True,
        read_attachment_content: bool = False,
    ) -> str:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_create_notebook(self, display_name: str) -> dict:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_create_section(self, notebook_id: str, display_name: str) -> dict:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_create_page(self, section_id: str, html_content: str) -> dict:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_update_page(self, page_id: str, patch_commands: list) -> str:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_replace_page_content(self, page_id: str, html_content: str) -> str:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    def onenote_delete_page(self, page_id: str) -> str:
        raise ToolException(self._ONENOTE_NOT_SUPPORTED)

    # ------------------------------------------------------------------ #
    #  Sharing Links  (Graph API only — delegated access required)       #
    # ------------------------------------------------------------------ #

    _SHARING_LINK_NOT_SUPPORTED = (
        "Reading files from sharing links requires Graph API delegated access. "
        "Provide token + scopes to enable sharing link support."
    )

    def read_file_from_sharing_link(self, sharing_url: str, is_capture_image: bool = False,
                                    start_line: Optional[int] = None,
                                    end_line: Optional[int] = None
                                    ) -> Union[str, Dict[str, Any]]:
        """Read a file from a SharePoint/OneDrive sharing link.

        Args:
            sharing_url: Full sharing URL (e.g., https://company-my.sharepoint.com/:x:/...)
            is_capture_image: When True and an LLM is configured, embedded images are transcribed.
            start_line: Starting line number (1-indexed, inclusive) for a partial read
            end_line: Ending line number (1-indexed, inclusive) for a partial read

        Returns:
            Parsed text content of the file, or content_too_large guidance when it
            exceeds the output cap

        Raises:
            ToolException: If sharing links are not supported by this backend
        """
        raise ToolException(self._SHARING_LINK_NOT_SUPPORTED)


    _FILE_URL_NOT_SUPPORTED = (
        "Reading files by URL requires Graph API delegated access. "
        "Provide token + scopes to enable URL support, or use read_document "
        "with the file's server-relative path."
    )

    def read_file_from_url(self, url: str, is_capture_image: bool = False,
                           start_line: Optional[int] = None,
                           end_line: Optional[int] = None
                           ) -> Union[str, Dict[str, Any]]:
        raise ToolException(self._FILE_URL_NOT_SUPPORTED)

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
        with self._download_failures_as_messages(max_size):
            return stream_download_to_tempfile(
                url=url,
                file_name=file_name,
                max_size=max_size,
                timeout=timeout,
                headers=headers,
                cookies=cookies,
            )

    def save_response_to_tempfile(self, resp, file_name: str) -> str:
        """Write an open streamed response to a temporary file under the file type's size limit."""
        max_size = self._max_size_for_file(file_name)
        with self._download_failures_as_messages(max_size, source="attached"):
            return write_response_to_tempfile(resp, file_name, max_size)

    @contextmanager
    def _download_failures_as_messages(self, max_size: int, source: str = "shared"):
        try:
            yield
        except FileSizeLimitExceeded as e:
            raise ToolException(
                _format_oversize_message(
                    e.file_name, e.max_size,
                    is_image=(max_size == self._SHARING_LINK_MAX_IMAGE_SIZE),
                    source=source,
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

    def parse_downloaded_file(self, temp_path: str, file_name: str, is_capture_image: bool,
                              start_line: Optional[int], end_line: Optional[int],
                              tool_name: str, max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
                              ) -> Union[str, Dict[str, Any]]:
        """Parse a downloaded file into a bounded read result, then remove the file."""
        try:
            result = parse_file_content(
                file_path=temp_path, llm=self.llm,
                is_capture_image=is_capture_image,
                image_cache=self._image_cache)
            return bound_read_result(
                result, file_name, start_line=start_line, end_line=end_line, max_output_chars=max_output_chars)
        except ExcelReadLimitExceeded as e:
            return self._excel_over_limit(e, file_name, start_line, end_line, tool_name)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def get_sharepoint_token(self, rejected: Optional[str] = None) -> Optional[str]:
        """A SharePoint REST token of the site's host, or None when this credential can't get one."""
        return None

    # ------------------------------------------------------------------ #
    #  Document-library mode (#7352): Graph reads of library list items   #
    # ------------------------------------------------------------------ #

    _LIBRARY_MODE_NOT_SUPPORTED = (
        "Library mode reads the library lists through Microsoft Graph. Use a credential with a "
        "Microsoft sign-in (OAuth) or with app credentials (client id and secret)."
    )

    def library_list_client(self):
        """A :class:`library_metadata.GraphListClient` bound to this backend's credential."""
        raise ToolException(self._LIBRARY_MODE_NOT_SUPPORTED)

    _GRAPH_ONLY_MESSAGE = (
        "{tool} needs Microsoft Graph access: use a SharePoint credential with a Microsoft sign-in (OAuth, "
        "'Login' on the toolkit) that includes Files.ReadWrite.All or Sites.ReadWrite.All. "
        "This toolkit uses app credentials or a plain bearer token (REST), which does not support it."
    )

    def graph_request(self, method: str, path: str, params: Optional[dict] = None,
                      body: Optional[dict] = None):
        """Generic Microsoft Graph call (Graph backend only)."""
        raise ToolException(self._GRAPH_ONLY_MESSAGE.format(tool="graph_request"))

    def move_file(self, source_path: str, target_folder_path: str, new_name: Optional[str] = None,
                  replace: bool = False):
        """Move (and optionally rename) a file within one document library (Graph backend only)."""
        raise ToolException(self._GRAPH_ONLY_MESSAGE.format(tool="move_file"))
