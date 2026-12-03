"""Site pages of a SharePoint site, and the documents the pages link to or attach.

The walk reads the page list and each page through Microsoft Graph. It never raises for what the
site refuses: it returns what it read, one warning for each cause, and whether anything the
settings ask for may be missing, which decides if a run may remove rows it did not see.
"""
from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from html import escape
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional
from urllib.parse import quote, unquote, urljoin, urlsplit

from langchain_core.tools import ToolException

from ...runtime.utils.mcp_oauth import McpAuthorizationRequired
from .library_metadata import GRAPH_BASE, _checked_next_link, _segment

logger = logging.getLogger(__name__)

SITE_PAGE_SOURCE = "site_page"
SITE_PAGE_LINK_SOURCE = "site_page_link"

DEFAULT_PAGE_LIMIT = 500
MAX_PAGE_LIMIT = 2000
MAX_LINKS_PER_PAGE = 200
MAX_LINKED_DOCUMENTS = 2000
MAX_PAGE_LIST_REQUESTS = 200
MAX_LINKED_FROM = 20
MAX_LINK_TEXT_CHARS = 120
MAX_UNRESOLVED_LINKS = 200


class SitePagesSettingError(ToolException):
    """A site page setting of an index run that cannot be used."""

    status_code = 400

    def __init__(self, message: str):
        super().__init__(message)
        self.body = {"error": message}


@dataclass(frozen=True)
class SitePagesSettings:
    limit: int = DEFAULT_PAGE_LIMIT
    start: Optional[str] = None
    start_path: Optional[str] = None

    @property
    def starts_at_page(self) -> bool:
        return bool(self.start_path) and self.start_path.casefold().endswith(".aspx")


@dataclass
class SitePage:
    page_id: str
    title: str
    url: str
    path: str
    modified: str = ""
    html: str = ""
    # URLs of the pages that link here, in walk order; a dict keeps each once
    linked_from: Dict[str, None] = field(default_factory=dict)


@dataclass
class LinkedDocument:
    # the shape of a file listing entry: Name, Path, Created, Modified, Link, id
    listing: Dict[str, str]
    linked_from: Dict[str, None] = field(default_factory=dict)


@dataclass(frozen=True)
class UnresolvedLink:
    """A page link that points at no file or page of the site: the page it is on, its URL and its text."""
    source_url: str
    url: str
    text: str = ""


@dataclass
class SitePagesResult:
    pages: List[SitePage] = field(default_factory=list)
    documents: Dict[str, LinkedDocument] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    complete: bool = True
    # one entry for each page and link, the first MAX_UNRESOLVED_LINKS in walk order
    unresolved_links: List[UnresolvedLink] = field(default_factory=list)
    # URLs of the read pages whose links were not all followed, checked or read: a stored link of such a
    # page may still be live, so a run must not take it as removed
    partial_pages: set = field(default_factory=set)
    # link URL -> drive item id of each document link the walk resolved; empty when the walk ended early
    link_items: Dict[str, str] = field(default_factory=dict)
    # Every page of the page list, read or not, with `linked_from` filled: a source profile has to tell a
    # page the site lacks from a page the walk did not read. Empty when the walk ended early.
    listed_pages: List[SitePage] = field(default_factory=list)

    def note(self, message: str) -> None:
        self.warnings.append(message)

    def gap(self, message: str) -> None:
        """A warning about something the settings ask for that this walk did not read."""
        self.note(message)
        self.complete = False


def join_linked_from(urls) -> str:
    """Sorted, so that another walk order does not read as a change of the document."""
    return "; ".join(sorted(urls)[:MAX_LINKED_FROM])


def read_settings(site_url: str, start: Any = None, limit: Any = None) -> SitePagesSettings:
    """Check the site page settings of an index run."""
    limit = DEFAULT_PAGE_LIMIT if limit is None else limit
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_PAGE_LIMIT:
        raise SitePagesSettingError(f"site_pages_limit must be a whole number from 1 to {MAX_PAGE_LIMIT}.")
    if start is None or (isinstance(start, str) and not start.strip()):
        return SitePagesSettings(limit=limit)
    refusal = ("site_pages_start must be an https URL on the host of the toolkit's site, "
               "or a path that begins with a single '/'.")
    if not isinstance(start, str):
        raise SitePagesSettingError(refusal)
    text = start.strip()
    if text.startswith("/") and not text.startswith("//"):
        path = unquote(text.split("?", 1)[0])
    else:
        parts = https_parts(text)
        if parts is None or parts.hostname != urlsplit(site_url).hostname:
            raise SitePagesSettingError(refusal)
        path = unquote(parts.path)
    return SitePagesSettings(limit=limit, start=text, start_path="/" + path.strip("/"))


def https_parts(url: str):
    """The parts of an https URL with no user info and the default port, else None."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme != "https" or not parts.hostname or "@" in parts.netloc or port not in (None, 443):
        return None
    return parts


def link_url(page_url: str, href: str) -> str:
    """The absolute URL of a link on a page, with no fragment; "" for a blank or unreadable href.

    The walk and a source profile both turn a written href into a URL, so one function keeps them equal.
    """
    try:
        return urljoin(page_url, href.strip()).split("#", 1)[0] if href.strip() else ""
    except ValueError:
        return ""


def tenant_hosts_of(host: str) -> set:
    """The SharePoint and OneDrive hosts of the tenant the site belongs to."""
    label, _, domain = host.partition(".")
    if not domain.startswith("sharepoint."):
        return {host}
    tenant = label.removesuffix("-my")
    return {f"{tenant}.{domain}", f"{tenant}-my.{domain}"}


class _LinkCollector(HTMLParser):
    """The links of an HTML text as (href, anchor text); the text is whitespace-normalized and bounded."""

    def __init__(self):
        super().__init__()
        self.links: List[tuple] = []
        self._open: Optional[tuple] = None  # (href, text pieces) of the anchor being read

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._finish_anchor()
            href = next((value for name, value in attrs if name == "href" and value), None)
            self._open = (href, []) if href else None

    def handle_data(self, data):
        if self._open is not None:
            self._open[1].append(data)

    def handle_endtag(self, tag):
        if tag == "a":
            self._finish_anchor()

    def close(self):
        super().close()
        self._finish_anchor()

    def _finish_anchor(self):
        if self._open is not None:
            href, pieces = self._open
            self.links.append((href, " ".join("".join(pieces).split())[:MAX_LINK_TEXT_CHARS]))
            self._open = None


def _dicts(value: Any) -> List[dict]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _web_parts(layout: Any) -> List[dict]:
    if not isinstance(layout, dict):
        return []
    parts: List[dict] = []
    for section in _dicts(layout.get("horizontalSections")):
        for column in _dicts(section.get("columns")):
            parts.extend(_dicts(column.get("webparts")))
    vertical = layout.get("verticalSection")
    if isinstance(vertical, dict):
        parts.extend(_dicts(vertical.get("webparts")))
    return parts


def read_page_content(title: str, layout: Any) -> tuple:
    """The HTML of the page's text web parts, and every link the page holds as (href, anchor text), as written."""
    blocks = [f"<h1>{escape(title)}</h1>"]
    links: List[tuple] = []
    for part in _web_parts(layout):
        inner = _text(part.get("innerHtml"))
        if inner:
            blocks.append(inner)
            collector = _LinkCollector()
            collector.feed(inner)
            collector.close()
            links.extend(collector.links)
        data = part.get("data")
        content = data.get("serverProcessedContent") if isinstance(data, dict) else None
        if isinstance(content, dict):
            links.extend((_text(entry.get("value")), "") for entry in _dicts(content.get("links")))
    return "\n".join(blocks), links


class _Walk:
    def __init__(self, site_url: str, find_item: Callable[[str], Optional[dict]],
                 settings: SitePagesSettings):
        parts = urlsplit(site_url)
        self.site_url = site_url.rstrip("/")
        self.host = parts.hostname or ""
        self.tenant_hosts = tenant_hosts_of(self.host)
        self.page_prefix = (unquote(parts.path).rstrip("/") + "/sitepages/").casefold()
        self.find_item = find_item
        self.settings = settings
        self.result = SitePagesResult()
        self.listed: Dict[str, SitePage] = {}
        # page links as (source page URL, casefolded target path); pages are matched after the walk
        self.page_links: List[tuple] = []
        # link URL -> drive item id of a resolved document
        self.resolved: Dict[str, str] = {}
        self.other_hosts: set = set()
        self.unresolved: set = set()
        self.unchecked: set = set()
        self.over_page_cap: set = set()
        self.over_document_cap: set = set()
        self.unread = 0
        # True when the page list stopped at the request cap, so a link to an unlisted page may be live
        self.list_cut = False
        # The keys the walk reads from the start: a folder start never queues a page outside this set
        self.scope: set = set()

    # -- the page list -------------------------------------------------------- #
    def list_pages(self, client) -> str:
        """Fill ``listed`` from the page list; returns the URL the single pages live under."""
        base = f"{GRAPH_BASE}/sites/{_segment(client.site_id())}/pages"
        url = f"{base}/microsoft.graph.sitePage"
        prefix = urlsplit(url).path
        params: Optional[dict] = {"$select": "id,name,title,webUrl,lastModifiedDateTime"}
        requests_made = 0
        while url:
            if requests_made >= MAX_PAGE_LIST_REQUESTS:
                self.list_cut = True
                self.result.gap(f"The page list is longer than {MAX_PAGE_LIST_REQUESTS} requests; "
                                "the rest was not read")
                break
            data = client.get_json(url, params)
            requests_made += 1
            params = None
            for entry in _dicts(data.get("value")):
                page = self._listed_page(entry)
                if page is not None:
                    self.listed[page.path.casefold()] = page
            url = _checked_next_link(data.get("@odata.nextLink"), prefix)
        return base

    def _listed_page(self, entry: dict) -> Optional[SitePage]:
        page_id, name = _text(entry.get("id")), _text(entry.get("name"))
        web_url = _text(entry.get("webUrl")) or (f"SitePages/{quote(name)}" if name else "")
        if not page_id or not web_url:
            return None
        url = urljoin(f"{self.site_url}/", web_url)
        parts = https_parts(url)
        if parts is None or parts.hostname != self.host:
            return None
        path = unquote(parts.path)
        return SitePage(page_id=page_id, url=url, path=path,
                        title=_text(entry.get("title")) or name or path.rsplit("/", 1)[-1],
                        modified=_text(entry.get("lastModifiedDateTime")))

    def first_pages(self) -> List[str]:
        """The keys the walk starts from, sorted so that every run reads the same pages under a limit."""
        start = (self.settings.start_path or "").casefold()
        if self.settings.starts_at_page:
            if start in self.listed:
                return [start]
            self.result.gap("The start page was not found")
            return []
        prefix = start.rstrip("/") + "/" if start else ""
        keys = sorted(key for key in self.listed if key.startswith(prefix))
        if not keys:
            under = f"under {self.settings.start}" if self.settings.start else "on the site"
            self.result.gap(f"No site pages found {under}")
        return keys

    # -- one page ------------------------------------------------------------- #
    def read_pages(self, client, base: str, first: List[str]) -> None:
        queue = deque(first)
        queued = set(first)
        self.scope = set(first)
        attempts = 0
        while queue and attempts < self.settings.limit:
            page = self.listed[queue.popleft()]
            attempts += 1
            try:
                data = client.get_json(f"{base}/{_segment(page.page_id)}/microsoft.graph.sitePage",
                                       {"$expand": "canvasLayout"})
                page.html, links = read_page_content(page.title, data.get("canvasLayout"))
            except Exception as exc:  # one unreadable page must not end the walk
                logger.warning("[SP-site-pages] a site page could not be read: %s", type(exc).__name__)
                self.unread += 1
                continue
            self.result.pages.append(page)
            for key in self._follow(page, links):
                if self.settings.starts_at_page and key not in queued:
                    queued.add(key)
                    queue.append(key)
        if queue:
            self.result.gap(f"{_count(len(queue), 'page was', 'pages were')} not read: "
                            f"the page limit is {self.settings.limit}")

    def _follow(self, page: SitePage, hrefs: List[tuple]) -> List[str]:
        """Resolve the document links of one page and return the pages it links to.

        ``hrefs`` are (href, anchor text) pairs; a URL that appears twice keeps its first non-empty text.
        """
        links: Dict[str, str] = {}
        for href, text in hrefs:
            url = link_url(page.url, href)
            if url and https_parts(url) is not None and url != page.url:
                links[url] = links.get(url) or text
        ordered = list(links)
        self.over_page_cap.update((page.url, url) for url in ordered[MAX_LINKS_PER_PAGE:])
        if len(ordered) > MAX_LINKS_PER_PAGE:
            self.result.partial_pages.add(page.url)
        targets: List[str] = []
        for url in ordered[:MAX_LINKS_PER_PAGE]:
            parts = urlsplit(url)
            path = unquote(parts.path).casefold()
            if parts.hostname == self.host and path.startswith(self.page_prefix) and path.endswith(".aspx"):
                if path in self.listed:
                    self.page_links.append((page.url, path))
                    targets.append(path)
                else:
                    if self.list_cut:
                        # The page may be one the cut list never reached
                        self.result.partial_pages.add(page.url)
                    self._note_unresolved(page, url, links[url])
            elif parts.hostname in self.tenant_hosts:
                if self._add_document(url, page):
                    self._note_unresolved(page, url, links[url])
            else:
                self.other_hosts.add(url)
        return targets

    def _note_unresolved(self, page: SitePage, url: str, text: str) -> None:
        self.unresolved.add(url)
        if len(self.result.unresolved_links) < MAX_UNRESOLVED_LINKS:
            self.result.unresolved_links.append(UnresolvedLink(page.url, url, text))

    def _add_document(self, url: str, page: SitePage) -> bool:
        """Link a document to the page; True when the link is known to point at no file."""
        item_id = self.resolved.get(url)
        if item_id is None:
            if url in self.unresolved or url in self.unchecked:
                # Each page that links an unchecked URL is partial, not only the first one
                if url in self.unchecked:
                    self.result.partial_pages.add(page.url)
                return url in self.unresolved
            if len(self.result.documents) >= MAX_LINKED_DOCUMENTS:
                self.over_document_cap.add(url)
                self.result.partial_pages.add(page.url)
                return False
            try:
                listing = _listing_of(self.find_item(url))
            except Exception as exc:  # the file may exist, so the walk is not complete
                logger.warning("[SP-site-pages] a page link could not be checked: %s", type(exc).__name__)
                self.unchecked.add(url)
                self.result.partial_pages.add(page.url)
                return False
            if listing is None:
                self.unresolved.add(url)
                return True
            item_id = self.resolved[url] = listing["id"]
            self.result.documents.setdefault(item_id, LinkedDocument(listing))
        self.result.documents[item_id].linked_from[page.url] = None
        return False

    # -- the end of the walk -------------------------------------------------- #
    def finish(self) -> None:
        read = {page.url for page in self.result.pages}
        self.result.link_items = dict(self.resolved)
        self.result.listed_pages = [self.listed[key] for key in sorted(self.listed)]
        for source, target in self.page_links:
            self.listed[target].linked_from[source] = None
            if self.listed[target].url not in read and (self.settings.starts_at_page or target in self.scope):
                # The walk meant to read the target but it was past the page limit or could not be read, so
                # this link is not followed. A page outside a folder start is never meant to be read.
                self.result.partial_pages.add(source)
        if self.unread:
            self.result.gap(f"{_count(self.unread, 'page', 'pages')} could not be read")
        if self.over_page_cap:
            self.result.gap(f"{_count(len(self.over_page_cap), 'link was', 'links were')} not followed: "
                            f"only the first {MAX_LINKS_PER_PAGE} links of a page are followed")
        if self.over_document_cap:
            self.result.gap(
                f"{_count(len(self.over_document_cap), 'document link was', 'document links were')} "
                f"not followed: the limit is {MAX_LINKED_DOCUMENTS} linked documents in a run")
        if self.unchecked:
            self.result.gap(f"{_count(len(self.unchecked), 'link', 'links')} could not be checked: "
                            "Microsoft Graph did not answer")
        if self.other_hosts:
            self.result.note(f"{_count(len(self.other_hosts), 'link', 'links')} to other hosts "
                             "not followed")
        if self.unresolved:
            self.result.note(f"{_count(len(self.unresolved), 'link', 'links')} could not be resolved "
                             "to a file or a page")


def _count(number: int, one: str, many: str) -> str:
    return f"{number} {one if number == 1 else many}"


def _listing_of(item: Optional[dict]) -> Optional[Dict[str, str]]:
    """A driveItem in the shape of a file listing entry, or None when it lacks what a read needs."""
    if not isinstance(item, dict):
        return None
    parent = item.get("parentReference")
    folder = _text(parent.get("path")) if isinstance(parent, dict) else ""
    item_id, name = _text(item.get("id")), _text(item.get("name"))
    if not (folder and item_id and name):
        return None
    return {"Name": name, "Path": f"{folder}/{name}", "Created": _text(item.get("createdDateTime")),
            "Modified": _text(item.get("lastModifiedDateTime")), "Link": _text(item.get("webUrl")),
            "id": item_id}


def walk_site_pages(open_client: Callable[[], Any], site_url: str,
                    find_item: Callable[[str], Optional[dict]],
                    settings: SitePagesSettings) -> SitePagesResult:
    """Read the pages the settings ask for and resolve the documents they link to.

    ``open_client`` gives the Graph reader of the site; ``find_item`` turns a link into a file
    driveItem, returns None for a link that is no readable file and raises when it cannot tell.
    """
    walk = _Walk(site_url, find_item, settings)
    try:
        client = open_client()
    except ToolException:
        walk.result.gap("Site pages could not be read: the site URL must be https and include a site path")
        return walk.result
    try:
        base = walk.list_pages(client)
    except Exception as exc:  # the files of the site are indexed without its pages
        walk.result.gap(f"Site pages could not be read: {_page_list_failure(exc)}")
        return walk.result
    walk.read_pages(client, base, walk.first_pages())
    walk.finish()
    return walk.result


def _page_list_failure(exc: Exception) -> str:
    logger.warning("[SP-site-pages] the page list could not be read: %s", type(exc).__name__)
    return ("the Microsoft sign-in has expired" if isinstance(exc, McpAuthorizationRequired)
            else "Microsoft Graph did not return the page list. Check that the sign-in can read "
                 "this site (permission Sites.Read.All)")


@dataclass
class SitePageListing:
    """The pages a run would read, from the page list alone (no page content is requested)."""
    pages: List[SitePage] = field(default_factory=list)
    gaps: List[str] = field(default_factory=list)


def list_site_pages(open_client: Callable[[], Any], site_url: str, settings: SitePagesSettings) -> SitePageListing:
    """The pages a walk with these settings starts from, for the change check.

    The caller passes a folder start or none and checks `starts_at_page` itself: a start page makes the
    walk follow links, so no list shows which pages it reaches. With a folder start or none the walk
    reads the first pages of the list, sorted, up to the page limit, and follows no link, so this list
    is what the run indexes. More pages than the limit is no gap. A list that cannot be read is a gap.
    """
    walk = _Walk(site_url, lambda _url: None, settings)
    try:
        client = open_client()
    except ToolException:
        return SitePageListing(gaps=[
            "Site pages could not be listed: the site URL must be https and include a site path"])
    try:
        walk.list_pages(client)
    except Exception as exc:  # a failed list must not read as a site with no pages
        return SitePageListing(gaps=[f"Site pages could not be listed: {_page_list_failure(exc)}"])
    keys = walk.first_pages()[:settings.limit]
    gaps = [] if walk.result.complete else list(walk.result.warnings)
    return SitePageListing(pages=[walk.listed[key] for key in keys], gaps=gaps)
