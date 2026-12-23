"""Keeps the generic graph_request tool on the toolkit's own SharePoint site.

An allow list: Graph has many ways out of a site (/me, /shares, /sites/<id>/getByPath, a copy into another drive),
so anything not known to stay inside is refused.
"""
import re
from typing import Any, List, Optional, Set
from urllib.parse import unquote

from langchain_core.tools import ToolException

from ..ms_graph.rules import normalize_path

_SITE_PARTS = {"drive", "drives", "lists", "pages", "columns"}
_DRIVE_PARTS = {"root", "root:", "items", "list"}
_LIST_PARTS = {"items", "columns", "contenttypes"}
_PARENT_KEYS = {"id", "driveid", "path"}
_FOREIGN_BODY_KEYS = {"remoteitem", "@microsoft.graph.sourceurl"}
# Links that lead away from an item on the site: to a person, whose OneDrive is elsewhere, and to the subsites
_OUTWARD_LINKS = re.compile(r"createdbyuser|lastmodifiedbyuser|expand.*\bsites\b", re.IGNORECASE | re.DOTALL)

OUT_OF_SITE = (
    "graph_request works only on this toolkit's SharePoint site: use a path under '/sites/{site_id}' (drive, drives, "
    "lists, pages, columns) or '/drives/{drive_id}' (root, items, list). Refused: "
)


def check_site_scope(path: str, params: Optional[dict], body: Optional[dict], site_id: str, drive_ids: Set[str]) -> None:
    """Raise ToolException when the request could reach something outside the site and its document libraries."""
    if "\\" in unquote(path):
        raise ToolException(OUT_OF_SITE + path)
    drives = {drive_id.lower() for drive_id in drive_ids if drive_id}
    if not _is_site_path(normalize_path(path).strip("/").split("/"), site_id.lower(), drives):
        raise ToolException(OUT_OF_SITE + path)
    if _OUTWARD_LINKS.search(unquote(f"{path} {params or ''}")):
        raise ToolException(OUT_OF_SITE + "a link to a person or to the subsites")
    _check_body(body, drives)


def _is_site_path(parts: List[str], site_id: str, drives: Set[str]) -> bool:
    if parts[0] == "drives":
        return len(parts) > 1 and parts[1] in drives and _is_drive_path(parts[2:])
    if parts[0] != "sites" or len(parts) < 2 or parts[1] != site_id:
        return False
    rest = parts[2:]
    if not rest:
        return True
    if rest[0] not in _SITE_PARTS:
        return False
    if rest[0] == "drive":
        return _is_drive_path(rest[1:])
    if rest[0] == "drives" and len(rest) > 1:
        return rest[1] in drives and _is_drive_path(rest[2:])
    if rest[0] == "lists":
        return len(rest) < 3 or rest[2] in _LIST_PARTS
    return True


def _is_drive_path(rest: List[str]) -> bool:
    if not rest:
        return True
    if rest[0] == "list":
        return len(rest) < 2 or rest[1] in _LIST_PARTS
    return rest[0] in _DRIVE_PARTS


def _check_body(node: Any, drives: Set[str]) -> None:
    """A move or copy names its target in the body, so the target is checked there."""
    if isinstance(node, list):
        for item in node:
            _check_body(item, drives)
    if not isinstance(node, dict):
        return
    for key, value in node.items():
        name = str(key).lower()
        if name in _FOREIGN_BODY_KEYS:
            raise ToolException(f"{OUT_OF_SITE}'{key}' in the body")
        if name == "parentreference":
            _check_parent(value, drives)
        else:
            _check_body(value, drives)


def _check_parent(parent: Any, drives: Set[str]) -> None:
    fields = {str(key).lower(): value for key, value in parent.items()} if isinstance(parent, dict) else {}
    if not fields or not set(fields) <= _PARENT_KEYS:
        raise ToolException(OUT_OF_SITE + "parentReference in the body may hold only id, driveId and path")
    if "driveid" in fields and str(fields["driveid"]).lower() not in drives:
        raise ToolException(OUT_OF_SITE + "the body names a document library of another site")
    if "path" in fields:
        parts = normalize_path(str(fields["path"])).strip("/").split("/")
        if parts[0] != "drives" or not _is_site_path(parts, "", drives):
            raise ToolException(OUT_OF_SITE + "parentReference.path must start with '/drives/{drive_id}/root:'; "
                                              "or name the target folder by its id")
