"""Graph reads behind the `get_site_pages` and `read_site_page` tools.

Pages are listed from the Site Pages library's items rather than Graph's `/pages`, which leaves news links
(reposts) out. A page is read through `/pages/{id}` with its canvas layout; collapsible section labels come
from the item's `CanvasContent1` and are optional. Every call goes through one `GraphListClient`, so the
site id, the library id and an App-only token are fetched once per toolkit.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple
from urllib.parse import unquote, urlsplit

from langchain_core.tools import ToolException

from .library_metadata import (
    GRAPH_BASE, MAX_CATALOGUE_LISTS, PAGE_SIZE, GraphListClient, LibraryMetadataError, _checked_next_link, _segment,
)
from .site_page_model import parse_listed_page, parse_collapsible_labels, parse_page
from .site_page_render import render_news_link, render_page
from .site_pages import https_parts

MAX_LIST_REQUESTS = 10
LIST_PAGE_SIZE = 100
MAX_QUERY_CHARS = 255
# Seconds a person waits for throttled reads before the tool answers instead
MAX_THROTTLE_WAIT = 20.0
PAGES_LIBRARY_TEMPLATE = "webPageLibrary"
_GUID_RE = re.compile(r"^[0-9a-fA-F]{8}-([0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$")
_ITEM_FIELDS = "Title,FileLeafRef,PageLayoutType,PromotedState,_UIVersionString,Description,_OriginalSourceUrl"
_ITEM_SELECT = "id,webUrl,createdDateTime,lastModifiedDateTime,createdBy,sharepointIds"

PERMISSION_MESSAGE = ("Your sign-in can't read this site's pages. It needs access to the site and Microsoft Graph "
                      "Sites.Read.All (App-only: the application permission, granted by an admin).")
APP_ONLY_DRAFTS_NOTE = "App-only sees published pages only; drafts need a delegated sign-in."


def build_page_tool_error(exc: LibraryMetadataError, app_only: bool, reading_page: bool = False) -> ToolException:
    """The page tools' own wording of a Graph refusal; other failures keep their message."""
    status = getattr(exc, "status", None)
    if status == 403:
        hint = " The page may be unpublished: App-only reads published pages only." if app_only and reading_page else ""
        return ToolException(PERMISSION_MESSAGE + hint)
    if status == 404:
        return ToolException("No such site or page, or your sign-in can't open it.")
    if status == 400 and reading_page:
        return ToolException("SharePoint couldn't return this page's layout.")
    if status in (429, 503, 504):
        wait = getattr(exc, "retry_after", None)
        when = f" in {int(wait)} seconds" if wait else " shortly"
        return ToolException(f"SharePoint is throttling requests (HTTP {status}); try again{when}.")
    return exc


def _quote_odata_string(value: str) -> str:
    return value[:MAX_QUERY_CHARS].replace("'", "''")


class SitePageReader:
    """Lists and reads the pages of the toolkit's site, with the client and ids cached for the toolkit."""

    def __init__(self, client: GraphListClient, site_url: str, app_only: bool):
        self.client = client
        self.site_url = site_url.rstrip("/")
        self.app_only = app_only
        self._library_id: Optional[str] = None

    def _build_site_url(self) -> str:
        return f"{GRAPH_BASE}/sites/{_segment(self.client.site_id())}"

    def _find_pages_library_id(self) -> str:
        if self._library_id is None:
            url: Optional[str] = f"{self._build_site_url()}/lists"
            prefix = urlsplit(url).path
            # The Site Pages library is a system list: Graph returns it only when `system` is selected
            params: Optional[dict] = {"$select": "id,name,list,system", "$top": PAGE_SIZE}
            lists_seen = 0
            while url and lists_seen <= MAX_CATALOGUE_LISTS:
                data = self.client.get_json(url, params)
                params = None
                for entry in data.get("value") or []:
                    lists_seen += 1
                    if (isinstance(entry, dict) and entry.get("id")
                            and (entry.get("list") or {}).get("template") == PAGES_LIBRARY_TEMPLATE):
                        self._library_id = str(entry["id"])
                        return self._library_id
                url = _checked_next_link(data.get("@odata.nextLink"), prefix)
            raise LibraryMetadataError("This site has no Site Pages library.")
        return self._library_id

    def _build_items_url(self) -> str:
        return f"{self._build_site_url()}/lists/{_segment(self._find_pages_library_id())}/items"

    def list_pages(self, news_only: bool = False, title_contains: Optional[str] = None,
                   include_drafts: bool = False, limit: int = 25) -> dict:
        self.client.set_wait_budget(MAX_THROTTLE_WAIT)
        wanted = (title_contains or "").strip()[:MAX_QUERY_CHARS].casefold()
        url: Optional[str] = self._build_items_url()
        prefix = urlsplit(url).path
        params: Optional[dict] = {"$orderby": "fields/Modified desc", "$top": LIST_PAGE_SIZE,
                                  "$select": _ITEM_SELECT, "$expand": f"fields($select={_ITEM_FIELDS})"}
        pages: List[dict] = []
        scanned, requests_made, more = 0, 0, False
        while url:
            if requests_made >= MAX_LIST_REQUESTS:
                more = True
                break
            data = self.client.get_json(url, params)
            requests_made += 1
            params = None
            items = [item for item in data.get("value") or [] if isinstance(item, dict)]
            for position, item in enumerate(items):
                entry = parse_listed_page(item)
                scanned += 1
                if entry is None or (news_only and entry.kind == "page"):
                    continue
                if not include_drafts and entry.state is not None and not entry.state.published:
                    continue
                if wanted and wanted not in entry.title.casefold() and wanted not in entry.name.casefold():
                    continue
                if len(pages) == limit:
                    more = True
                    break
                pages.append(entry.as_dict())
            if more:
                break
            url = _checked_next_link(data.get("@odata.nextLink"), prefix)
        result: dict = {"pages": pages, "more": more}
        notes = []
        if more and len(pages) < limit:
            notes.append(f"Scanned the {scanned} most recently modified pages; older pages may also match.")
        if include_drafts and self.app_only:
            notes.append(APP_ONLY_DRAFTS_NOTE)
        if notes:
            result["notes"] = notes
        return result

    def _to_site_relative_path(self, url_or_path: str) -> str:
        """The server-relative path of a page URL on this site; refuses another host or site."""
        site = urlsplit(self.site_url)
        if url_or_path.startswith("/"):
            path = url_or_path
        else:
            parts = https_parts(url_or_path)
            if parts is None or parts.hostname != site.hostname:
                raise ToolException(f"This page is on another site; this toolkit reads {self.site_url}.")
            path = parts.path
        # urlsplit isn't used here: it would read "//other.host/..." as a host and let it past the site check
        path = unquote(re.split(r"[?#]", path, maxsplit=1)[0])
        if not path.casefold().startswith(unquote(site.path).rstrip("/").casefold() + "/"):
            raise ToolException(f"This page is on another site; this toolkit reads {self.site_url}.")
        return path

    def _normalize_page_reference(self, reference: str) -> str:
        """A URL or server-relative path for a reference with a '/': a bare host gets https, the rest is site-relative.

        ':' can't appear in a SharePoint file name, so "://" marks a URL whatever the scheme's case.
        """
        if reference.startswith("/") or "://" in reference:
            return reference
        first = reference.split("/", 1)[0]
        if "." in first and not first.casefold().endswith(".aspx"):
            return f"https://{reference}"
        return f"{urlsplit(self.site_url).path.rstrip('/')}/{reference}"

    def _resolve_page_id(self, page: str) -> str:
        reference = (page or "").strip()
        if not reference:
            raise ToolException("Give the page's id, file name or URL.")
        if _GUID_RE.match(reference):
            return reference
        wanted_path = self._to_site_relative_path(self._normalize_page_reference(reference)) if "/" in reference else ""
        name = (wanted_path or reference).rstrip("/").rsplit("/", 1)[-1]
        if not name.casefold().endswith(".aspx"):
            name += ".aspx"
            wanted_path = f"{wanted_path.rstrip('/')}.aspx" if wanted_path else ""
        data = self.client.get_json(f"{self._build_site_url()}/pages/microsoft.graph.sitePage",
                                    {"$filter": f"name eq '{_quote_odata_string(name)}'", "$select": "id,name,webUrl"})
        matches = [m for m in data.get("value") or [] if isinstance(m, dict) and m.get("id")]
        if wanted_path:
            matches = [m for m in matches
                       if unquote(urlsplit(str(m.get("webUrl") or "")).path).casefold() == wanted_path.casefold()]
            if not matches:
                raise ToolException(f"No page at {wanted_path} on this site; it may be in a subsite or another site.")
        if not matches:
            unpublished = " App-only reads published pages only." if self.app_only else ""
            raise ToolException(f"No page named '{name}' on this site, or your sign-in can't open it.{unpublished} "
                                "News links (reposts) are read by the id that get_site_pages returns.")
        if len(matches) > 1:
            urls = "; ".join(f"{m.get('id')}: {m.get('webUrl')}" for m in matches)
            raise ToolException(f"Several pages are named '{name}'. Read one by its id: {urls}")
        return str(matches[0]["id"])

    def _fetch_collapsible_labels(self, page_id: str):
        try:
            item = self.client.get_json(f"{self._build_items_url()}/{_segment(page_id)}",
                                        {"$expand": "fields($select=CanvasContent1)"})
        except LibraryMetadataError:
            return None
        fields = item.get("fields") if isinstance(item.get("fields"), dict) else {}
        return parse_collapsible_labels(fields.get("CanvasContent1", ""))

    def _fetch_news_link_url(self, page_id: str) -> Optional[str]:
        """The markdown of a news link (which `/pages` doesn't return), or None when the id isn't one."""
        try:
            item = self.client.get_json(f"{self._build_items_url()}/{_segment(page_id)}",
                                        {"$select": _ITEM_SELECT, "$expand": f"fields($select={_ITEM_FIELDS})"})
        except LibraryMetadataError:
            return None
        entry = parse_listed_page(item)
        return render_news_link(entry) if entry is not None and entry.kind == "news link" else None

    def read_page(self, page: str) -> Tuple[str, str]:
        """(file name, markdown) of one page of the site."""
        self.client.set_wait_budget(MAX_THROTTLE_WAIT)
        page_id = self._resolve_page_id(page)
        try:
            data = self.client.get_json(f"{self._build_site_url()}/pages/{_segment(page_id)}/microsoft.graph.sitePage",
                                        {"$expand": "canvasLayout"})
        except LibraryMetadataError as exc:
            if getattr(exc, "status", None) in (400, 404):
                news_link = self._fetch_news_link_url(page_id)
                if news_link is not None:
                    return page_id, news_link
            raise build_page_tool_error(exc, self.app_only, reading_page=True)
        model = parse_page(data, self._fetch_collapsible_labels(page_id))
        return model.name or page_id, render_page(model)
