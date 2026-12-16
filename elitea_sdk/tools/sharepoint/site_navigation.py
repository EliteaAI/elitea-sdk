"""The sections a SharePoint site's navigation gives to its pages and documents.

Microsoft Graph does not give the navigation, so it is read from the SharePoint REST API with a
token of that API. A navigation that cannot be read puts every item in the fallback section.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urljoin

import requests

from .graph_retry import send_with_retry
from .site_pages import MAX_LINKED_DOCUMENTS, https_parts, tenant_hosts_of

logger = logging.getLogger(__name__)

FALLBACK_SECTION = "Other"
SECTION_SEPARATOR = " / "
MAX_NAVIGATION_BYTES = 4 * 1024 * 1024
REQUEST_TIMEOUT = (10, 60)

_STATUS_REASONS = {
    401: "SharePoint refused the sign-in (HTTP 401)",
    403: "SharePoint refused access to the navigation (HTTP 403)",
    404: "SharePoint did not find the navigation (HTTP 404)",
}

# (section_path, section)
Section = Tuple[str, str]
OTHER: Section = (FALLBACK_SECTION, FALLBACK_SECTION)


class _Unreadable(Exception):
    """Carries the fixed reason a warning shows; never a response body or a URL."""


def _key(url: str) -> Optional[Tuple[str, str, str]]:
    """One form for a navigation link and a page URL, without case: host, decoded path and the
    document the query names, or "".

    The query names a document with ``sourcedoc``, or with an ``id`` that is a server-relative path.
    Every other query is left out, so a page link that has one is still that page.
    """
    parts = https_parts(url)
    if parts is None:
        return None
    query = {name.lower(): values[0] for name, values in parse_qs(parts.query).items()}
    # a number in `id` is a list item of the page itself, not a document
    path_id = query.get("id", "")
    document = query.get("sourcedoc") or (path_id if path_id.startswith("/") else "")
    return parts.hostname, unquote(parts.path).rstrip("/").casefold(), document.casefold()


@dataclass
class SiteNavigation:
    # key of a linked URL -> its section; the first node in menu order wins
    sections: Dict[Tuple[str, str, str], Section] = field(default_factory=dict)
    # the linked URLs as written, for the documents among them
    links: List[str] = field(default_factory=list)
    warning: Optional[str] = None

    @property
    def readable(self) -> bool:
        return self.warning is None

    def first_section(self, urls) -> Section:
        """The section of the first of ``urls`` the navigation holds, else the fallback."""
        return next((self.sections[key] for key in map(_key, urls) if key in self.sections), OTHER)

    def document_sections(self, find_item: Callable[[str], Optional[dict]]) -> Tuple[Dict[str, Section], int]:
        """The sections of the documents the navigation links to, by drive item id.

        A link is taken for a document when its path is no ``.aspx`` page, or when its query names a
        document, as a viewer link does. The second value counts the links ``find_item`` could not
        answer for.
        """
        found: Dict[str, Section] = {}
        unchecked = 0
        documents = [url for url in self.links if _key(url)[2] or not _key(url)[1].endswith(".aspx")]
        for url in documents[:MAX_LINKED_DOCUMENTS]:
            try:
                item = find_item(url)
            except Exception as exc:
                logger.warning("[SP-navigation] a navigation link could not be checked: %s", type(exc).__name__)
                unchecked += 1
                continue
            if item and isinstance(item.get("id"), str):
                found.setdefault(item["id"], self.sections[_key(url)])
        return found, unchecked


def _nodes(value: Any) -> List[dict]:
    return [node for node in value if isinstance(node, dict)] if isinstance(value, list) else []


def _map_nodes(site_url: str, top: List[dict]) -> SiteNavigation:
    navigation = SiteNavigation()
    hosts = tenant_hosts_of(https_parts(site_url).hostname)
    # a stack, so that no menu depth can exhaust the recursion limit; reversed keeps menu order
    stack = [(node, ()) for node in reversed(top)]
    while stack:
        node, above = stack.pop()
        title = node.get("Title")
        titles = (*above, title.strip()) if isinstance(title, str) and title.strip() else above
        link = node.get("SimpleUrl")
        if titles and isinstance(link, str) and link.strip():
            try:
                # without the final slash the join drops the last segment of the site path
                url = urljoin(f"{site_url.rstrip('/')}/", link.strip())
            except ValueError:
                url = ""
            key = _key(url)
            if key and key[0] in hosts and key not in navigation.sections:
                navigation.sections[key] = (SECTION_SEPARATOR.join(titles), titles[-1])
                navigation.links.append(url)
        stack.extend((child, titles) for child in reversed(_nodes(node.get("Nodes"))))
    return navigation


def _read_body(resp: requests.Response) -> bytes:
    chunks, size = [], 0
    for chunk in resp.iter_content(chunk_size=64 * 1024):
        size += len(chunk)
        if size > MAX_NAVIGATION_BYTES:
            raise _Unreadable("the answer is too large")
        chunks.append(chunk)
    return b"".join(chunks)


def _fetch_nodes(site_url: str, get_token: Callable[[], Optional[str]],
                 renew: Optional[Callable[[str], Optional[str]]] = None) -> List[dict]:
    # Checked before the token is asked for: the URL decides which host receives it
    if https_parts(site_url) is None:
        raise _Unreadable("the site URL must be https, without user information or a port")
    token = get_token()
    if not token:
        raise _Unreadable("Microsoft gave no SharePoint token. A sign-in that stores no refresh token (a delegated "
                          "Entra sign-in, or Auto refresh token off) cannot read the navigation. Otherwise sign in "
                          "again, and check that the app registration has the delegated SharePoint permission "
                          "AllSites.Read with consent")
    url = f"{site_url.rstrip('/')}/_api/navigation/MenuState"

    def send(bearer):
        headers = {"Authorization": f"Bearer {bearer}", "Accept": "application/json;odata=nometadata"}
        return send_with_retry(lambda: requests.get(
            url, headers=headers, timeout=REQUEST_TIMEOUT, allow_redirects=False, stream=True))

    resp = send(token)
    if resp.status_code == 401 and renew is not None:
        fresh = renew(token)
        if fresh and fresh != token:
            resp.close()
            resp = send(fresh)
    try:
        if resp.status_code != 200:
            raise _Unreadable(_STATUS_REASONS.get(resp.status_code,
                                                  f"SharePoint answered HTTP {int(resp.status_code)}"))
        body = _read_body(resp)
    finally:
        resp.close()
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        raise _Unreadable("the answer is not JSON") from None
    if not isinstance(data, dict) or not isinstance(data.get("Nodes"), list):
        raise _Unreadable("the answer has an unexpected form")
    nodes = _nodes(data["Nodes"])
    if not nodes:
        raise _Unreadable("the navigation is empty")
    return nodes


def read_navigation(site_url: str, enabled: bool, get_token: Callable[[], Optional[str]],
                    renew: Optional[Callable[[str], Optional[str]]] = None) -> SiteNavigation:
    """Read the site navigation. Never raises: ``warning`` says why every section is the fallback.

    ``get_token`` gives a SharePoint API token of the site's host, or None.
    """
    if not enabled:
        return SiteNavigation(warning="Site navigation is not read: turn on Read site navigation in the "
                                      f"credential; sections are set to {FALLBACK_SECTION}")
    try:
        return _map_nodes(site_url, _fetch_nodes(site_url, get_token, renew))
    except _Unreadable as exc:
        reason = str(exc)
    except Exception as exc:  # the index run goes on without sections
        logger.warning("[SP-navigation] the site navigation could not be read: %s", type(exc).__name__)
        reason = "SharePoint did not answer"
    return SiteNavigation(warning=f"Site navigation could not be read: {reason}; "
                                  f"sections are set to {FALLBACK_SECTION}")
