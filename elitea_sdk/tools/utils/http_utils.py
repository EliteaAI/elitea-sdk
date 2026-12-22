"""HTTP utilities for file downloads with streaming support."""

import os
import tempfile
from typing import Optional

import requests


# Custom exceptions for streaming downloads
class StreamingDownloadError(Exception):
    """Base exception for streaming download errors."""
    pass


class FileSizeLimitExceeded(StreamingDownloadError):
    """Raised when downloaded file exceeds the size limit."""

    def __init__(self, file_name: str, actual_size: int, max_size: int):
        self.file_name = file_name
        self.actual_size = actual_size
        self.max_size = max_size
        self.actual_size_mb = actual_size / (1024 * 1024)
        self.max_size_mb = max_size / (1024 * 1024)
        super().__init__(
            f"File '{file_name}' exceeds size limit: "
            f"{self.actual_size_mb:.1f} MB > {self.max_size_mb:.0f} MB"
        )


class EmptyFileError(StreamingDownloadError):
    """Raised when downloaded file is empty."""

    def __init__(self, file_name: str):
        self.file_name = file_name
        super().__init__(f"Downloaded file '{file_name}' is empty")


class DownloadError(StreamingDownloadError):
    """Raised when download fails due to network or server error."""

    def __init__(self, file_name: str, cause: Exception):
        self.file_name = file_name
        self.cause = cause
        super().__init__(f"Failed to download '{file_name}': {cause}")


# Default chunk size for streaming downloads (8 KB)
DEFAULT_CHUNK_SIZE = 8 * 1024


def _declared_size(resp) -> Optional[int]:
    declared = (getattr(resp, "headers", None) or {}).get("Content-Length")
    return int(declared) if isinstance(declared, str) and declared.isdigit() else None


def write_response_to_tempfile(
    resp,
    file_name: str,
    max_size: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> str:
    """Write an open streamed response's body to a temporary file, enforcing ``max_size``.

    A declared ``Content-Length`` over the limit is refused before the body is read. The caller
    owns the response and the returned file.

    Raises:
        FileSizeLimitExceeded: If the body exceeds max_size (partial file is cleaned up)
        EmptyFileError: If the body has zero bytes
        DownloadError: If reading the body fails
    """
    declared = _declared_size(resp)
    if declared is not None and declared > max_size:
        raise FileSizeLimitExceeded(file_name=file_name, actual_size=declared, max_size=max_size)

    ext = ('.' + file_name.rsplit('.', 1)[-1].lower()) if '.' in file_name else ''
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', suffix=ext, delete=False) as tmp:
            temp_path = tmp.name
            total_size = 0
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    total_size += len(chunk)
                    if total_size > max_size:
                        raise FileSizeLimitExceeded(
                            file_name=file_name,
                            actual_size=total_size,
                            max_size=max_size,
                        )
                    tmp.write(chunk)

        if total_size == 0:
            raise EmptyFileError(file_name=file_name)

        return temp_path

    except Exception as e:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        if isinstance(e, StreamingDownloadError):
            raise
        raise DownloadError(file_name=file_name, cause=e) from e


def stream_download_to_tempfile(
    url: str,
    file_name: str,
    max_size: int,
    timeout: int = 120,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    headers: Optional[dict] = None,
    cookies: Optional[dict] = None,
) -> str:
    """Stream download a file to a temporary file with size limit enforcement.

    Downloads in chunks to minimize memory usage. Aborts early if size limit
    is exceeded during download, cleaning up the partial temp file.

    Args:
        url: Download URL
        file_name: Original file name (used for temp file extension and error messages)
        max_size: Maximum allowed file size in bytes
        timeout: Request timeout in seconds (default 120)
        chunk_size: Size of chunks to download (default 8 KB)
        headers: Optional request headers
        cookies: Optional request cookies

    Returns:
        Path to temporary file containing downloaded content.
        Caller is responsible for cleaning up the temp file.

    Raises:
        FileSizeLimitExceeded: If download exceeds max_size (partial file is cleaned up)
        EmptyFileError: If downloaded file has zero bytes
        DownloadError: If download fails due to network/server error
    """
    try:
        with requests.get(url, stream=True, timeout=timeout, headers=headers, cookies=cookies) as resp:
            resp.raise_for_status()
            return write_response_to_tempfile(resp, file_name, max_size, chunk_size)
    except StreamingDownloadError:
        raise
    except Exception as e:
        raise DownloadError(file_name=file_name, cause=e) from e
