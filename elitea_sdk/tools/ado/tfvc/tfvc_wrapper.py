import base64
import codecs
import logging
import re
from typing import Any, List, Optional
from urllib.parse import quote

from azure.devops.v7_0.tfvc.models import TfvcChangesetSearchCriteria, TfvcVersionDescriptor
from azure.devops.v7_0.tfvc.tfvc_client import TfvcClient
from langchain_core.tools import ToolException
from pydantic import Field, PrivateAttr, SecretStr, create_model, model_validator

from ..utils import AdoProjectScope, normalize_project, require_credentials, with_project_argument, wrapper_credentials
from ...elitea_base import BaseToolApiWrapper
from ...utils import normalize_base_url
from ...utils.text_operations import apply_line_slice, parse_old_new_markers, try_apply_edit
from ...utils.tool_groups import tool_group, with_tool_groups

logger = logging.getLogger(__name__)

# REST resources of /_apis/tfvc/changesets and /_apis/tfvc/changesets/{id}/changes. The client's TfvcChange model has no
# changeType, item or newContent, so it would send and return empty changes: these two are called without the model.
CHANGESETS_LOCATION_ID = "0bc8f0a4-6bfb-42a9-ba84-139da7b99c49"
CHANGESET_CHANGES_LOCATION_ID = "f32b86f2-15b9-4fe6-81b1-6f8938617ee5"
MAX_ITEMS = 500
MAX_CHANGES = 1000
COMMENT_SUFFIX = " (via Elitea)"
UTF8 = 65001
BINARY = -1
# Code pages Python knows under another name than cp<number>
CODE_PAGES = {UTF8: "utf-8", 1200: "utf-16-le", 1201: "utf-16-be", 12000: "utf-32-le", 12001: "utf-32-be",
              20127: "ascii", 28591: "latin-1"}
# UTF-32 first: its little-endian mark starts with the UTF-16 one
BYTE_ORDER_MARKS = ((codecs.BOM_UTF32_LE, "utf-32-le"), (codecs.BOM_UTF8, "utf-8"),
                    (codecs.BOM_UTF16_LE, "utf-16-le"), (codecs.BOM_UTF16_BE, "utf-16-be"))

PATH_HINT = "Server path such as '$/Project/Main/Program.cs', or a path relative to the toolkit's root path"
_OLD_NEW_HINT = ("Edits as one or more blocks, each marker on its own line:\n"
                 "OLD <<<<\nold text\n>>>> OLD\nNEW <<<<\nnew text\n>>>> NEW")
_COMMENT = (str, Field(description="Check-in comment", min_length=1))
_WORK_ITEMS = (Optional[List[int]], Field(default=None, description="IDs of work items to link to the changeset"))

ListItemsInput = create_model(
    "TfvcListItemsInput",
    path=(Optional[str], Field(default=None, description="Folder to list. The toolkit's root path when empty.")),
    recursive=(bool, Field(default=False, description="List everything below the folder, not only its direct content")),
)
ReadFileInput = create_model(
    "TfvcReadFileInput",
    path=(str, Field(description=PATH_HINT)),
    version=(Optional[int], Field(default=None, description="Changeset ID to read the file at. The latest version when empty.")),
    offset=(Optional[int], Field(default=None, ge=1, description="First line to return, starting from 1")),
    limit=(Optional[int], Field(default=None, ge=1, description="Number of lines to return")),
)
ListChangesetsInput = create_model(
    "TfvcListChangesetsInput",
    item_path=(Optional[str], Field(default=None, description="File or folder the changesets touch. The toolkit's root path when empty.")),
    author=(Optional[str], Field(default=None, description="Display name or account name of the author")),
    from_date=(Optional[str], Field(default=None, description="Only changesets created on or after this date, e.g. 2026-12-01")),
    to_date=(Optional[str], Field(default=None, description="Only changesets created on or before this date")),
    from_id=(Optional[int], Field(default=None, description="Only changesets with this ID or a higher one")),
    to_id=(Optional[int], Field(default=None, description="Only changesets with this ID or a lower one")),
    top=(int, Field(default=10, ge=1, le=100, description="Maximum number of changesets to return")),
)
GetChangesetInput = create_model(
    "TfvcGetChangesetInput",
    changeset_id=(int, Field(description="Changeset ID", ge=1)),
)
CreateFileInput = create_model(
    "TfvcCreateFileInput",
    path=(str, Field(description=PATH_HINT)),
    content=(str, Field(description="Content of the new file")),
    comment=_COMMENT,
    work_item_ids=_WORK_ITEMS,
)
UpdateFileInput = create_model(
    "TfvcUpdateFileInput",
    path=(str, Field(description=PATH_HINT)),
    update_query=(str, Field(description=_OLD_NEW_HINT)),
    comment=_COMMENT,
    work_item_ids=_WORK_ITEMS,
)


def server_path(path: str, root: str = "$") -> str:
    """`path` as a full server path; a relative one is taken under `root`."""
    path = str(path).strip().replace("\\", "/")
    if not (path == "$" or path.startswith("$/")):
        path = f"{root}/{path}"
    parts = [part for part in path.split("/") if part]
    # ';' would start a version, and the wildcards match other files than the one that was checked
    if any(part in (".", "..") for part in parts) or re.search(r"[*?;]", path):
        raise ToolException(f"Invalid path '{path}': '.', '..', '*', '?' and ';' are not allowed.")
    return "/".join(parts) if len(parts) > 1 else "$/"


def is_under(path: str, root: str) -> bool:
    # TFVC paths are case-insensitive
    path, root = path.casefold().rstrip("/"), root.casefold().rstrip("/")
    return path == root or path.startswith(f"{root}/")


def decode(raw: bytes, code_page: Optional[int]):
    """(text, codec, byte order mark) of a file, or None when it is not text."""
    if code_page == BINARY:
        return None
    mark, codec = next(((mark, codec) for mark, codec in BYTE_ORDER_MARKS if raw.startswith(mark)), (b"", None))
    codec = codec or CODE_PAGES.get(code_page or UTF8, f"cp{code_page}")
    try:
        text = raw[len(mark):].decode(codec)
    except (UnicodeDecodeError, LookupError):
        return None
    return None if "\0" in text else (text, codec, mark)


def is_missing(error: Exception) -> bool:
    text = str(error).lower()
    return any(part in text for part in ("not found", "could not be found", "does not exist", "404", "tf401174"))


class TfvcApiWrapper(AdoProjectScope, BaseToolApiWrapper):
    organization_url: str
    # Default project; each tool call may target another one
    project: Optional[str] = None
    root_path: Optional[str] = None
    token: Optional[SecretStr] = None
    # Sign in with Microsoft (#7922): the access token Main injected and the credential it renews through
    access_token: Optional[SecretStr] = None
    configuration_uuid: Optional[str] = None
    elitea: Any = None
    _client: Optional[TfvcClient] = PrivateAttr(default=None)

    @model_validator(mode='before')
    @classmethod
    def normalize(cls, values):
        return {**values, 'organization_url': normalize_base_url(values.get('organization_url'))}

    @model_validator(mode='after')
    def connect(self):
        require_credentials(self.token, self.access_token)
        self._client = TfvcClient(base_url=self.organization_url, creds=wrapper_credentials(self))
        return self

    def _root(self) -> str:
        return server_path(normalize_project(self.root_path) or f"$/{self._project()}")

    def _path(self, path: Optional[str]) -> str:
        """The full server path of an argument; refused outside the root path, before anything is read."""
        root = self._root()
        full = server_path(path, root) if path else root
        if not is_under(full, root):
            raise ToolException(f"Path '{full}' is outside the toolkit's root path '{root}'.")
        return full

    def _item(self, path: str, version: Optional[int] = None):
        """The file at `path`, or None when there is none."""
        try:
            item = self._client.get_item(path, version_descriptor=self._at(version))
        except Exception as e:
            if is_missing(e):
                return None
            raise ToolException(f"Could not read '{path}': {e}") from e
        if item.is_folder:
            raise ToolException(f"'{path}' is a folder. Use list_items.")
        return item

    @staticmethod
    def _at(version: Optional[int]):
        return TfvcVersionDescriptor(version=str(version), version_type="changeset") if version else None

    def _text(self, path: str, item, version: Optional[int] = None):
        """(text, codec, byte order mark, code page) of a file; None when it is binary."""
        code_page = getattr(item.content_metadata, "encoding", None) or item.encoding
        if code_page == BINARY:
            return None
        try:
            raw = b"".join(self._client.get_item_content(path, version_descriptor=self._at(version)))
        except Exception as e:
            raise ToolException(f"Could not read '{path}': {e}") from e
        decoded = decode(raw, code_page)
        return decoded and (*decoded, code_page or UTF8)

    @tool_group('read')
    def list_items(self, path: Optional[str] = None, recursive: bool = False) -> dict:
        """List the files and folders under a TFVC server path."""
        path = self._path(path)
        try:
            items = self._client.get_items(scope_path=path, recursion_level="Full" if recursive else "OneLevel")
        except Exception as e:
            if is_missing(e):
                raise ToolException(f"Folder not found: {path}") from e
            raise ToolException(f"Could not list '{path}': {e}") from e
        found = [{"path": item.path, "type": "folder" if item.is_folder else "file", "version": item.version}
                 for item in items if item.path.casefold() != path.casefold() or not item.is_folder]
        return {"path": path, "items": found[:MAX_ITEMS], "truncated": len(found) > MAX_ITEMS}

    @tool_group('read')
    def read_file(self, path: str, version: Optional[int] = None, offset: Optional[int] = None,
                  limit: Optional[int] = None) -> str:
        """Read a text file from TFVC, at the latest version or as it was in a changeset."""
        path = self._path(path)
        item = self._item(path, version)
        if item is None:
            raise ToolException(f"File not found: {path}" + (f" at changeset {version}" if version else ""))
        found = self._text(path, item, version)
        if found is None:
            return "Binary file, not shown"
        return apply_line_slice(found[0], offset=offset or (1 if limit else None), limit=limit)

    @tool_group('read')
    def list_changesets(self, item_path: Optional[str] = None, author: Optional[str] = None,
                        from_date: Optional[str] = None, to_date: Optional[str] = None,
                        from_id: Optional[int] = None, to_id: Optional[int] = None, top: int = 10) -> list:
        """List TFVC changesets that touch a file or folder, newest first. Use get_changeset for the changed files."""
        path = self._path(item_path)
        # The client puts these into the URL as they are: an '&' would add a parameter, such as another item path
        text = {"item_path": path, "author": author, "from_date": from_date, "to_date": to_date}
        criteria = TfvcChangesetSearchCriteria(
            from_id=from_id, to_id=to_id, **{key: quote(value, safe="") for key, value in text.items() if value})
        try:
            changesets = self._client.get_changesets(top=top, orderby="id desc", search_criteria=criteria)
        except Exception as e:
            raise ToolException(f"Could not list the changesets of '{path}': {e}") from e
        return [self._describe(changeset) for changeset in changesets]

    @tool_group('read')
    def get_changeset(self, changeset_id: int) -> dict:
        """Get one TFVC changeset: author, date, comment, linked work items and the changed files with their change types.

        TFVC has no pull requests; a changeset is its unit of change. Files outside the toolkit's root path are not shown.
        """
        root = self._root()
        try:
            changeset = self._client.get_changeset(changeset_id, include_work_items=True)
            changes = self._changes(changeset_id)
        except Exception as e:
            if is_missing(e):
                raise ToolException(f"Changeset {changeset_id} not found") from e
            raise ToolException(f"Could not read changeset {changeset_id}: {e}") from e
        shown = [change for change in changes if is_under(change["path"], root)]
        if changes and not shown:
            raise ToolException(f"Changeset {changeset_id} has no files under the toolkit's root path '{root}'.")
        return {
            **self._describe(changeset),
            "changes": shown,
            "changes_outside_root_path": len(changes) - len(shown),
            "changes_truncated": len(changes) >= MAX_CHANGES,
            "work_items": [{"id": item.id, "title": item.title} for item in changeset.work_items or []],
        }

    def _changes(self, changeset_id: int) -> list:
        changes = []
        while len(changes) < MAX_CHANGES:
            response = self._client._send(
                http_method='GET', location_id=CHANGESET_CHANGES_LOCATION_ID, version='7.0',
                route_values={'id': str(changeset_id)}, query_parameters={'$top': '100', '$skip': str(len(changes))})
            page = response.json().get("value") or []
            if not page:
                break
            changes += [{"path": change["item"]["path"], "change_type": change.get("changeType")} for change in page]
        return changes

    def _describe(self, changeset) -> dict:
        return {
            "changeset_id": changeset.changeset_id,
            "author": getattr(changeset.author, "display_name", None),
            "created_date": changeset.created_date.isoformat() if changeset.created_date else None,
            "comment": changeset.comment,
            "url": self._changeset_url(changeset.changeset_id),
        }

    def _changeset_url(self, changeset_id: int) -> str:
        project = quote(self._root().split("/")[1])
        return "/".join(filter(None, (self.organization_url, project, "_versionControl/changeset", str(changeset_id))))

    @tool_group('write')
    def create_file(self, path: str, content: str, comment: str, work_item_ids: Optional[List[int]] = None) -> dict:
        """Check in a new text file to TFVC as a new changeset."""
        path = self._path(path)
        if self._item(path) is not None:
            raise ToolException(f"File already exists: {path}. Use update_file.")
        return self._check_in("Created", path, "add", {}, content.encode("utf-8"), UTF8, comment, work_item_ids)

    @tool_group('write')
    def update_file(self, path: str, update_query: str, comment: str, work_item_ids: Optional[List[int]] = None) -> dict:
        """Edit a text file in TFVC with OLD/NEW blocks and check it in as a new changeset. The rest of the file is kept."""
        path = self._path(path)
        edits = parse_old_new_markers(update_query)
        if not edits:
            raise ToolException(f"No OLD/NEW blocks found in update_query. {_OLD_NEW_HINT}")
        # The version is read before the content, so a check-in in between makes ours stale instead of overwriting it
        item = self._item(path)
        if item is None:
            raise ToolException(f"File not found: {path}")
        found = self._text(path, item)
        if found is None:
            raise ToolException(f"'{path}' is a binary file and cannot be edited.")
        original, codec, mark, code_page = found
        # Models write LF; a file that uses only CRLF is edited as LF and gets its line endings back
        windows = "\r\n" in original and "\n" not in original.replace("\r\n", "")
        text = original.replace("\r\n", "\n") if windows else original
        for old, new in edits:
            text, problem = try_apply_edit(text, old, new, file_path=path)
            if problem:
                raise ToolException(problem)
        if windows:
            text = text.replace("\r\n", "\n").replace("\n", "\r\n")
        if text == original:
            raise ToolException(f"The edits do not change '{path}'. Nothing was checked in.")
        try:
            raw = mark + text.encode(codec)
        except UnicodeEncodeError as e:
            raise ToolException(
                f"The new text has characters that the encoding of '{path}' ({codec}) cannot store. Nothing was checked in.") from e
        try:
            return self._check_in("Updated", path, "edit", {"version": item.version}, raw, code_page, comment, work_item_ids)
        except ToolException:
            latest = self._item(path)
            if latest is None or latest.version != item.version:
                raise ToolException(f"'{path}' was changed by someone else since it was read. Nothing was checked in. "
                                    "Read the file again and repeat the edit.") from None
            raise

    def _check_in(self, done: str, path: str, change_type: str, item: dict, raw: bytes, code_page: int, comment: str,
                  work_item_ids: Optional[List[int]]) -> dict:
        body = {
            "comment": comment + COMMENT_SUFFIX,
            "changes": [{
                "changeType": change_type,
                "item": {"path": path, "contentMetadata": {"encoding": code_page}, **item},
                # Base64, so the server stores these bytes: the byte order mark and the encoding stay as they are
                "newContent": {"content": base64.b64encode(raw).decode("ascii"), "contentType": "base64Encoded"},
            }],
        }
        if work_item_ids:
            body["workItems"] = [{"id": work_item_id} for work_item_id in work_item_ids]
        try:
            response = self._client._send(
                http_method='POST', location_id=CHANGESETS_LOCATION_ID, version='7.0', content=body)
            changeset_id = response.json()["changesetId"]
        except Exception as e:
            logger.error("TFVC check-in of '%s' failed: %s", path, e)
            raise ToolException(f"Azure DevOps refused the check-in of '{path}': {e}") from e
        return {"message": f"{done} {path} in changeset {changeset_id}",
                "changeset": {"changeset_id": changeset_id, "url": self._changeset_url(changeset_id)}}

    @with_project_argument
    @with_tool_groups
    def get_available_tools(self):
        """Return a list of available tools."""
        return [
            {
                "name": "list_items",
                "description": self.list_items.__doc__,
                "args_schema": ListItemsInput,
                "ref": self.list_items,
            },
            {
                "name": "read_file",
                "description": self.read_file.__doc__,
                "args_schema": ReadFileInput,
                "ref": self.read_file,
            },
            {
                "name": "list_changesets",
                "description": self.list_changesets.__doc__,
                "args_schema": ListChangesetsInput,
                "ref": self.list_changesets,
            },
            {
                "name": "get_changeset",
                "description": self.get_changeset.__doc__,
                "args_schema": GetChangesetInput,
                "ref": self.get_changeset,
            },
            {
                "name": "create_file",
                "description": self.create_file.__doc__,
                "args_schema": CreateFileInput,
                "ref": self.create_file,
            },
            {
                "name": "update_file",
                "description": self.update_file.__doc__,
                "args_schema": UpdateFileInput,
                "ref": self.update_file,
            },
        ]
