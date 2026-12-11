"""Native tool that hands artifact files to the chat as clickable Canvas references (elitea_issues#7590).

The tool never returns file content. It returns a structured payload (file metadata plus a reference the UI can
open in the Chat Canvas), so the chat can render tiles and, in ``open`` mode, open the Canvas on its own.

Access control is the platform's: buckets come from the client's bucket listing and files from the S3 listing, both
of which the server filters to what the current user may see. A denied request is reported as an explicit
permission error and never as an empty result.
"""

import asyncio
import json
import logging
import posixpath
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

ARTIFACT_FILES_TOOL_NAME = "open_artifact_files"
ARTIFACT_FILES_PAYLOAD_TYPE = "artifact_file_refs"

DEFAULT_LIMIT = 4
# Fallback for the platform-wide maximum (admin configuration: artifact_files.max_files)
MAX_LIMIT = DEFAULT_LIMIT

# Markers the platform puts in a run's internal tools list (they are settings, not tools)
ARTIFACT_FILES_DISABLED_MARKER = "artifact_files_disabled"
ARTIFACT_FILES_MAX_MARKER_PREFIX = "artifact_files_max:"
# Bounds the work of one call: buckets scanned, and the files read per bucket (pages of LIST_PAGE_SIZE)
MAX_BUCKETS_SCANNED = 20
LIST_PAGE_SIZE = 1000
MAX_PAGES_PER_BUCKET = 5
MAX_FILES_PER_BUCKET = LIST_PAGE_SIZE * MAX_PAGES_PER_BUCKET

# The formats the Canvas can open, mirroring EliteaUI utils/filePreview.js (PREVIEWABLE_EXTENSIONS and the extensionless
# names of canPreviewFile). A guard test fails when the two lists drift. Anything else is download-only.
CANVAS_EXTENSIONS = frozenset({
    'adoc', 'apng', 'asciidoc', 'authors', 'avif', 'avro', 'avsc', 'babelrc', 'bash', 'bashrc', 'bmp', 'c',
    'cc', 'cfg', 'changelog', 'changes', 'circleci', 'cmake', 'cnf', 'conf', 'config', 'contributors',
    'copyright', 'cpp', 'cql', 'cs', 'csharp', 'css', 'csv', 'cxx', 'dart', 'diff', 'dockerfile',
    'dockerignore', 'docx', 'dot', 'editorconfig', 'env', 'eslintrc', 'feature', 'gherkin', 'gif', 'gitconfig',
    'github', 'gitignore', 'gitlab-ci', 'go', 'gradle', 'gv', 'gyp', 'h', 'helm', 'history', 'hpp', 'hql',
    'htm', 'html', 'ico', 'ini', 'java', 'javascript', 'jenkins', 'jenkinsfile', 'jpeg', 'jpg', 'js', 'json',
    'jsonl', 'jsx', 'k8s', 'kotlin', 'kt', 'kube', 'less', 'licence', 'license', 'log', 'logs', 'lua',
    'makefile', 'markdown', 'md', 'mdx', 'mermaid', 'mmd', 'mvn', 'n3', 'ndjson', 'notice', 'npmrc', 'org',
    'owl', 'patch', 'perl', 'php', 'pl', 'plantuml', 'png', 'pom', 'powershell', 'prettierrc', 'profile',
    'properties', 'proto', 'protobuf', 'ps1', 'psql', 'puml', 'py', 'python', 'r', 'rb', 'rc', 'rdf', 'rs',
    'rst', 'ruby', 'rust', 'sass', 'scala', 'scss', 'sh', 'sparql', 'spec', 'sql', 'svg', 'swift', 'test',
    'tex', 'text', 'thrift', 'tif', 'tiff', 'toml', 'travis', 'ts', 'tsv', 'tsx', 'ttl', 'txt', 'typescript',
    'vim', 'vimrc', 'wast', 'wat', 'webp', 'wiki', 'wsdl', 'xml', 'xsd', 'yaml', 'yarnrc', 'yml', 'zsh', 'zshrc'
})
CANVAS_FILENAMES = frozenset({
    'authors', 'babelrc', 'bashrc', 'changelog', 'changes', 'circleci', 'contributors', 'copyright',
    'dockerfile', 'dockerignore', 'editorconfig', 'eslintignore', 'eslintrc', 'gemfile', 'gitattributes',
    'gitignore', 'gitkeep', 'gitmodules', 'gruntfile', 'gulpfile', 'history', 'jenkinsfile', 'licence',
    'license', 'makefile', 'news', 'notice', 'npmignore', 'npmrc', 'prettierrc', 'procfile', 'profile',
    'rakefile', 'readme', 'screenrc', 'tmux', 'todo', 'travis', 'vagrantfile', 'vimrc', 'webpack', 'yarnrc',
    'zshrc'
})
# The Canvas previews files up to 2 MB; .docx is exempt (EliteaUI isFileSizePreviewableFlexible)
MAX_CANVAS_BYTES = 2 * 1024 * 1024
SIZE_EXEMPT_EXTENSIONS = frozenset({'docx'})

ARTIFACT_FILES_DESCRIPTION = (
    "Show artifact files to the user as clickable tiles in the chat, or open one in the Canvas viewer. "
    "ALWAYS use this tool when the user asks to list, show, find, link or open files in artifact buckets, "
    "even if another tool can also list files: it is the only way the user gets clickable files, and the "
    "user cannot click a plain text list. Use other file tools only to read file content or to change files. "
    "Use mode='list' to find files the user can open (newest first; optionally narrow by bucket, folder or a name "
    "fragment); the chat renders them as tiles, so do not repeat the file list in your answer. It shows only a few "
    "files per call on purpose; do not ask for more to list everything. Use mode='open' "
    "with a bucket and filename to open that file in the Canvas right away. "
    "Only files the user has access to are returned."
)


class ArtifactFilesInput(BaseModel):
    mode: Literal["list", "open"] = Field(
        default="list",
        description="'list' shows clickable file tiles; 'open' opens one file in the Canvas without a click.",
    )
    bucket_name: Optional[str] = Field(
        default=None,
        description="Bucket to use. Required for mode='open'. For 'list', omit to search every bucket the user can access.",
    )
    filename: Optional[str] = Field(
        default=None,
        description="Path of the file inside the bucket (e.g. 'reports/summary.html'). Required for mode='open'.",
    )
    folder: Optional[str] = Field(
        default=None,
        description="List only files under this folder/prefix of the bucket.",
    )
    name_contains: Optional[str] = Field(
        default=None,
        description="List only files whose path contains this text (case-insensitive).",
    )
    limit: int = Field(
        default=DEFAULT_LIMIT,
        description=f"How many file references to return. Default {DEFAULT_LIMIT}: leave it unchanged unless the user "
                    "names a number of files (for example 'show me 10'). Do not raise it to list everything and do not "
                    "copy a limit from earlier messages; the user is told how many more files matched and gets a link "
                    "to the rest. The platform caps it at a configured maximum.",
    )


def apply_artifact_files_markers(internal_tools: Optional[List[str]], is_pipeline: bool = False,
                               mode_flags: frozenset = frozenset(), is_nested: bool = False,
                               has_client: bool = True) -> Tuple[List[str], Optional[int]]:
    """Split a run's internal tools list into the real tools and the Artifact Files platform settings.

    The platform's admin configuration reaches the run as markers in the list (``artifact_files_disabled`` or
    ``artifact_files_max:<n>``); they are settings, never tools. Artifact Files is on by default for a top-level
    conversational run that has a platform client, off when disabled, and never for pipelines (unattended, no
    Canvas) or for an agent running as another agent's tool (``is_nested``): its tile payload never reaches the chat.
    Returns ``(tools, max_files)``; ``max_files`` is None when the platform sent none.
    """
    internal_tools = list(internal_tools or [])
    disabled = ARTIFACT_FILES_DISABLED_MARKER in internal_tools
    max_files: Optional[int] = None
    tools: List[str] = []
    for item in internal_tools:
        if isinstance(item, str) and item.startswith(ARTIFACT_FILES_MAX_MARKER_PREFIX):
            try:
                max_files = max(1, int(item[len(ARTIFACT_FILES_MAX_MARKER_PREFIX):]))
            except ValueError:
                logger.warning("Ignoring malformed Artifact Files marker %r", item)
        elif item != ARTIFACT_FILES_DISABLED_MARKER and item not in mode_flags:
            tools.append(item)
    if disabled:
        tools = [t for t in tools if t != 'artifact_files']
    elif not is_pipeline and not is_nested and has_client and 'artifact_files' not in tools:
        tools.append('artifact_files')
    return tools, max_files


def _extension(path: str) -> str:
    """Same rule as the UI (getFileExtension): the text after the last dot, so '.gitignore' is 'gitignore'."""
    name = posixpath.basename(path)
    dot = name.rfind('.')
    if dot == -1 or dot == len(name) - 1:
        return ''
    return name[dot + 1:].lower()


def _is_previewable(path: str) -> bool:
    name = posixpath.basename(path).lower()
    return _extension(path) in CANVAS_EXTENSIONS or name in CANVAS_FILENAMES


def canvas_types() -> Dict[str, Any]:
    """The definition of 'Canvas-compatible', returned with the file list so the model and the UI agree on it."""
    return {
        "extensions": sorted(CANVAS_EXTENSIONS),
        "filenames": sorted(CANVAS_FILENAMES),
        "max_bytes": MAX_CANVAS_BYTES,
        "size_exempt_extensions": sorted(SIZE_EXEMPT_EXTENSIONS),
    }


def _build_ref(bucket: str, key: str, size: Any, modified: Any) -> Dict[str, Any]:
    extension = _extension(key)
    try:
        size = max(0, int(size))  # a listing may send the size as a string ("5242880")
    except (TypeError, ValueError):
        size = 0
    previewable = _is_previewable(key)
    fits = size <= MAX_CANVAS_BYTES or extension in SIZE_EXEMPT_EXTENSIONS
    compatible = previewable and fits
    if compatible:
        reason = None
    elif not previewable:
        reason = f"'.{extension}' files cannot be previewed in the Canvas" if extension else "unsupported file type"
    else:
        reason = "File is larger than 2 MB, which is the most the Canvas can preview"
    return {
        "bucket": bucket,
        "path": key,
        "name": posixpath.basename(key),
        "extension": extension,
        "size": size,
        "modified": modified or "",
        "canvas_compatible": compatible,
        "download_only": not compatible,
        **({"unsupported_reason": reason} if reason else {}),
    }


def _error(message: str, code: str) -> str:
    return json.dumps({"type": ARTIFACT_FILES_PAYLOAD_TYPE, "error": message, "error_code": code}, ensure_ascii=False)


DENIED_CODES = frozenset({"AccessDenied", "HTTP_401", "HTTP_403"})
NOT_FOUND_CODES = frozenset({"NoSuchKey", "NoSuchBucket", "HTTP_404"})


def _is_denied(result: dict) -> bool:
    """A refused request. A HEAD answer carries no body, so the client reports it as its bare status (HTTP_403)."""
    return result.get("code") in DENIED_CODES


def _is_missing(result: dict) -> bool:
    return result.get("code") in NOT_FOUND_CODES


class ArtifactFilesTool(BaseTool):
    """List artifact files as clickable chat tiles, or open one in the Canvas."""

    name: str = ARTIFACT_FILES_TOOL_NAME
    description: str = ARTIFACT_FILES_DESCRIPTION
    args_schema: Type[BaseModel] = ArtifactFilesInput
    # The platform client the file listing goes through; its credentials decide what the user can see
    elitea_client: Any = None
    # Most tiles one call may return; set from the platform's admin configuration
    max_files: int = MAX_LIMIT

    def _list_bucket(self, bucket: str, folder: Optional[str]) -> Dict[str, Any]:
        """The bucket's files, read page by page up to MAX_FILES_PER_BUCKET.

        The listing is in key order, so the newest files can be anywhere in it: reading only the first page would
        rank and filter a subset. ``incomplete`` is True when the bucket holds more than was read.
        """
        contents: List[Dict[str, Any]] = []
        token: Optional[str] = None
        for _ in range(MAX_PAGES_PER_BUCKET):
            page = self.elitea_client.list_artifacts_s3(bucket, prefix=folder or None, delimiter=None,
                                                        max_keys=LIST_PAGE_SIZE, continuation_token=token)
            if "error" in page:
                if not contents:
                    return page
                return {"contents": contents, "incomplete": True}  # keep what was read, say it is partial
            contents.extend(page.get("contents") or [])
            token = page.get("nextContinuationToken")
            if not (page.get("isTruncated") and token):
                return {"contents": contents, "incomplete": False}
        return {"contents": contents, "incomplete": True}

    def _run_list(self, bucket_name: Optional[str], folder: Optional[str], name_contains: Optional[str],
                  limit: int) -> str:
        limit = max(1, min(int(limit or DEFAULT_LIMIT), self.max_files))
        incomplete = False
        if bucket_name:
            buckets = [bucket_name]
        else:
            listed = self.elitea_client.list_buckets()
            if "error" in listed:
                # Not "no files": the user is told the buckets could not be read
                if _is_denied(listed):
                    return _error("You do not have permission to list the buckets.", "permission_denied")
                return _error("The buckets could not be listed. Please try again later.", "list_failed")
            all_buckets = listed.get("buckets") or []
            buckets = all_buckets[:MAX_BUCKETS_SCANNED]
            incomplete = len(all_buckets) > MAX_BUCKETS_SCANNED
        needle = (name_contains or "").lower()

        matches: List[Dict[str, Any]] = []
        denied = False
        for bucket in buckets:
            result = self._list_bucket(bucket, folder)
            if "error" in result:
                if _is_denied(result):
                    denied = True
                    if bucket_name:
                        return _error(f"You do not have permission to access bucket '{bucket}'.", "permission_denied")
                elif bucket_name:
                    return _error(result["error"], result.get("code") or "list_failed")
                continue
            incomplete = incomplete or bool(result.get("incomplete"))
            for item in result.get("contents") or []:
                key = item.get("key") or ""
                if not key or key.endswith("/") or (needle and needle not in key.lower()):
                    continue
                matches.append(_build_ref(bucket, key, item.get("size"), item.get("lastModified")))

        if not matches and denied:
            return _error("You do not have permission to access the requested files.", "permission_denied")

        # Files the Canvas can open come first, newest first within each group
        matches.sort(key=lambda ref: ref["modified"], reverse=True)
        matches.sort(key=lambda ref: not ref["canvas_compatible"])
        shown = matches[:limit]
        return json.dumps({
            "type": ARTIFACT_FILES_PAYLOAD_TYPE,
            "mode": "list",
            "files": shown,
            "total": len(matches),
            "shown": len(shown),
            # More than shown, or more files than one call reads (then total counts only what was read)
            "truncated": len(matches) > len(shown) or incomplete,
            "listing_incomplete": incomplete,
            "canvas_types": canvas_types(),
        }, ensure_ascii=False)

    @staticmethod
    def _open_error(bucket: str, key: str, message: str, code: str) -> str:
        """An open that failed still returns the file's tile, with the error on it (denied, deleted, ...)."""
        ref = _build_ref(bucket, key, 0, "")
        ref.update({"canvas_compatible": False, "download_only": True, "error": message, "error_code": code})
        ref.pop("unsupported_reason", None)
        return json.dumps({
            "type": ARTIFACT_FILES_PAYLOAD_TYPE, "mode": "open", "files": [ref], "total": 1, "shown": 1,
            "truncated": False, "open_canvas": False, "error": message, "error_code": code,
        }, ensure_ascii=False)

    def _run_open(self, bucket_name: Optional[str], filename: Optional[str]) -> str:
        if not bucket_name or not filename:
            return _error("mode='open' needs both bucket_name and filename.", "invalid_arguments")
        key = filename.lstrip("/")
        meta = self.elitea_client.head_artifact_s3(bucket_name, key)
        if "error" in meta:
            if _is_denied(meta):
                return self._open_error(bucket_name, key,
                                        f"You do not have permission to open '{key}' in bucket '{bucket_name}'.",
                                        "permission_denied")
            if _is_missing(meta):
                return self._open_error(bucket_name, key,
                                        f"File '{key}' was not found in bucket '{bucket_name}'.", "not_found")
            return self._open_error(bucket_name, key, meta["error"], meta.get("code") or "open_failed")
        if not meta.get("exists"):
            return self._open_error(bucket_name, key,
                                    f"File '{key}' was not found in bucket '{bucket_name}'.", "not_found")
        ref = _build_ref(bucket_name, key, meta.get("size"), meta.get("lastModified"))
        if not ref["canvas_compatible"]:
            reason = ref.get("unsupported_reason")
            ref.update({"error": reason, "error_code": "unsupported_type"})
            return json.dumps({
                "type": ARTIFACT_FILES_PAYLOAD_TYPE, "mode": "open", "files": [ref], "total": 1, "shown": 1,
                "truncated": False, "open_canvas": False, "canvas_types": canvas_types(),
                "error": reason, "error_code": "unsupported_type",
            }, ensure_ascii=False)
        return json.dumps({
            "type": ARTIFACT_FILES_PAYLOAD_TYPE, "mode": "open", "files": [ref], "total": 1, "shown": 1,
            "truncated": False, "open_canvas": True,
        }, ensure_ascii=False)

    def _run(self, mode: str = "list", bucket_name: Optional[str] = None, filename: Optional[str] = None,
             folder: Optional[str] = None, name_contains: Optional[str] = None, limit: int = DEFAULT_LIMIT,
             run_manager: Any = None, **kwargs: Any) -> str:
        if self.elitea_client is None:
            return _error("Artifact access is not available in this run.", "unavailable")
        try:
            if mode == "open":
                return self._run_open(bucket_name, filename)
            return self._run_list(bucket_name, folder, name_contains, limit)
        except Exception as e:  # the model gets a readable error instead of a crashed step
            logger.exception("[ARTIFACT_FILES] %s failed", mode)
            # The details (URLs, parameters) stay in the log; the model and the user get a generic message
            return _error("Could not read artifact files. Please try again later.", "list_failed")

    async def _arun(self, *args: Any, **kwargs: Any) -> str:
        # The listing makes blocking HTTP calls: off the event loop so streaming and parallel tool calls keep going
        return await asyncio.to_thread(self._run, *args, **kwargs)
