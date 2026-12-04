"""Compatibility helpers for persisted toolkit identity names."""

from __future__ import annotations

import re
from typing import Any


_LEGACY_TOOLKIT_NAME_GAP = re.compile(r"[\s_]+")


def toolkit_identity_key(value: Any) -> str:
    """Collapse historical space/underscore drift in persisted toolkit names."""
    return _LEGACY_TOOLKIT_NAME_GAP.sub("", str(value or "").strip().lower())


def toolkit_names_match(left: Any, right: Any) -> bool:
    """Match current and legacy toolkit names without accepting empty aliases."""
    left_key = toolkit_identity_key(left)
    return bool(left_key) and left_key == toolkit_identity_key(right)


def is_local_mcp(meta: Any) -> bool:
    """Tell a toolkit served by a user's local MCP server from a built-in toolkit that shares its type name."""
    if not isinstance(meta, dict):
        return False
    if meta.get('local_mcp') is True:
        return True
    return meta.get('mcp') is True and meta.get('categories') in (['MCP'], ('MCP',))
