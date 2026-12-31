"""The web links a SharePoint site holds outside its documents: Links lists, .url files and site pages."""
import logging
import time
from typing import Any, Callable, Dict, Optional
from urllib.parse import quote, urljoin

from langchain_core.tools import ToolException

from . import document_links
from .graph_wrapper import SharepointGraphWrapper
from .library_metadata import _segment
from .rest_wrapper import FOLDER_NOT_IN_LIBRARY, EmptyFallbackResult
from .site_pages import MAX_LINKS_PER_PAGE, SitePagesSettings, _Walk, read_page_content
from ...runtime.credential_slots import GovernedCredentialError
from ...runtime.utils.mcp_oauth import McpAuthorizationRequired

logger = logging.getLogger(__name__)

PART_TIME_BUDGET = 100
MAX_LIST_ROWS = 5000
MAX_URL_FILES = 500
# Graph names the template of a Links list, REST numbers it
LINK_LIST_TEMPLATES = ('links', '103')
# How the backends start the text of a listing gap that is no failure; any other gap is something not listed,
# unless it is a folder that only some libraries have
_FILE_LIMIT_GAP = 'the file limit'
_FALLBACK_GAP = 'the listing fell back'


class _OutOfTime(ToolException):
    """Stops a file listing; a ToolException, so that the listing of a backend passes it on."""


def _status_of(exc: Optional[BaseException]) -> Optional[int]:
    """The HTTP status behind a failure: the backends wrap the refused response in their own errors."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        status = getattr(getattr(exc, 'response', None), 'status_code', None) or getattr(exc, 'status', None)
        if status:
            return status
        # `raise ... from None` says that the error handled before is not the reason
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return None


class _Part:
    """What one kind of place gave: its links, and whether something was left out and why."""

    def __init__(self):
        self.deadline = time.monotonic() + PART_TIME_BUDGET
        self.links, self.reason, self.cut, self.read, self.timed_out = [], None, False, 0, False

    def add(self, url: str, kind: str, origin_name: str, origin_url: Optional[str]) -> None:
        if document_links._is_web(url):
            self.links.append({'url': url, 'kind': kind, 'origin_name': origin_name, 'origin_url': origin_url})

    def out_of_time(self) -> bool:
        if time.monotonic() < self.deadline:
            return False
        self.cut = self.timed_out = True
        return True

    def fail(self, exc: Exception) -> None:
        """Records why something was not read. A sign-in problem is raised: it belongs to the whole call."""
        status = _status_of(exc)
        if status == 401 or isinstance(exc, (McpAuthorizationRequired, GovernedCredentialError)):
            raise exc
        logger.warning("Some library links could not be read (%s)", type(exc).__name__)
        code = {403: 'denied', 404: 'not_found'}.get(status)
        self.reason = self.reason or code or ('too_slow' if time.monotonic() >= self.deadline else 'failed')


def _column_url(value: Any) -> str:
    """The address in a hyperlink column: {'Url': ...}, an object with .Url or plain text."""
    if isinstance(value, dict):
        value = value.get('Url')
    elif not isinstance(value, str):
        value = getattr(value, 'Url', None)
    return value.strip() if isinstance(value, str) else ''


def _or_nothing(read: Callable[..., list], *args) -> list:
    """What a list read gave; the list tools report an empty Graph fallback as an error, here it is no rows."""
    try:
        return read(*args)
    except EmptyFallbackResult:
        return []


def _link_lists(part: _Part, backend, site_url: str) -> None:
    rows_left = MAX_LIST_ROWS
    for entry in _or_nothing(backend.get_lists):
        if str(entry.get('BaseTemplate')).lower() not in LINK_LIST_TEMPLATES:
            continue
        if rows_left <= 0:
            part.cut = True
        if rows_left <= 0 or part.out_of_time():
            return
        try:
            rows = _or_nothing(backend.read_list, entry['Title'], rows_left)
        except Exception as exc:
            part.fail(exc)
            continue
        part.read += 1
        if len(rows) >= rows_left:
            part.cut = True
        rows_left -= len(rows)
        urls = [_column_url(row.get('URL')) for row in rows]
        if rows and not any(urls):
            # A Links list keeps its addresses in this column: without any, the read did not return them
            part.reason = part.reason or 'failed'
        for row, url in zip(rows, urls):
            item_id = row.get('id') or row.get('Id')
            form = (f"{site_url.rstrip('/')}/_layouts/15/listform.aspx?PageType=4&ListId={entry.get('Id')}"
                    f"&ID={item_id}") if item_id and entry.get('Id') else None
            part.add(url, 'link_item', entry['Title'], form)


def _shortcut_url(content: bytes) -> str:
    """The address of an internet shortcut (.url) file, "" when it has none."""
    encoding = 'utf-16' if content[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig'
    section = ''
    for line in content.decode(encoding, errors='replace').splitlines():
        line = line.strip()
        if line.startswith('['):
            section = line.lower()
        elif section == '[internetshortcut]':
            key, _, value = line.partition('=')
            if key.strip().lower() == 'url':
                return value.strip()
    return ''


def _url_files(part: _Part, backend, download: Callable[[str, float], bytes], folder_name: Optional[str],
               form_name: Optional[str], listing_limit: int) -> None:
    skipped, unlisted, absent = 0, False, False

    def stop_when_out_of_time() -> None:
        if part.out_of_time():
            raise _OutOfTime("The time to list the files has passed.")

    def on_skipped(_name: str) -> None:
        nonlocal skipped
        skipped += 1
        stop_when_out_of_time()

    def on_gap(reason: str) -> None:
        nonlocal skipped, unlisted, absent
        if reason.startswith(_FILE_LIMIT_GAP):
            part.cut = True
        elif reason.startswith(_FALLBACK_GAP):
            # A fallback lists everything again, so nothing of the first listing counts
            skipped, unlisted, absent = 0, False, False
        elif reason.endswith(FOLDER_NOT_IN_LIBRARY):
            absent = True
        else:
            unlisted = True
        # The REST backend reports a gap before it lists a second time, also after it caught the stop itself
        stop_when_out_of_time()

    rows = backend.get_files_list(folder_name, listing_limit, form_name, ['.url'], None,
                                  on_file_skipped=on_skipped, on_listing_gap=on_gap)
    # A folder named without its library is looked for in each one, so it is enough that one of them gave a file
    if unlisted or absent and (form_name or not (rows or skipped)):
        part.reason = 'failed'
    # The REST listing applies its limit before the name filter, and reports no gap when that cuts it
    cut_before_filter = not isinstance(backend, SharepointGraphWrapper) and len(rows) + skipped >= listing_limit
    if cut_before_filter or len(rows) > MAX_URL_FILES:
        part.cut = True
    for row in rows[:MAX_URL_FILES]:
        if part.out_of_time():
            return
        try:
            content = download(row['Path'], part.deadline)
        except Exception as exc:
            part.fail(exc)
            continue
        part.read += 1
        # REST gives no link for a file that Office cannot open
        origin = row.get('Link') or urljoin(backend.site_url, quote(row['Path']))
        part.add(_shortcut_url(content), 'url_file', row['Name'], origin)


def _page_link(page_url: str, href: str) -> str:
    """The absolute URL of a link on a page; "" for one that stays on the page or cannot be read."""
    href = href.strip()
    if not href or href.startswith('#'):
        return ''
    try:
        url = urljoin(page_url, href)
    except ValueError:
        return ''
    return url if url.split('#', 1)[0] != page_url and document_links._is_web(url) else ''


def _site_pages(part: _Part, backend) -> None:
    client = backend.library_list_client()
    client.set_wait_budget(PART_TIME_BUDGET)
    # walk_site_pages only counts the links that leave the tenant, so the pages are read here
    walk = _Walk(backend.site_url, lambda _: None, SitePagesSettings())
    base = walk.list_pages(client)
    keys = walk.first_pages()
    if walk.list_cut or len(keys) > walk.settings.limit:
        part.cut = True
    for key in keys[:walk.settings.limit]:
        if part.out_of_time():
            return
        page = walk.listed[key]
        try:
            data = client.get_json(f"{base}/{_segment(page.page_id)}/microsoft.graph.sitePage",
                                   {"$expand": "canvasLayout"})
            hrefs = read_page_content(page.title, data.get("canvasLayout"))[1]
        except Exception as exc:
            part.fail(exc)
            continue
        part.read += 1
        urls = list(dict.fromkeys(filter(None, (_page_link(page.url, href) for href, _ in hrefs))))
        if len(urls) > MAX_LINKS_PER_PAGE:
            part.cut = True
        for url in urls[:MAX_LINKS_PER_PAGE]:
            part.add(url, 'site_page', page.title, page.url)


def read_library_links(backend, download: Callable[[str, float], bytes], folder_name: Optional[str],
                       form_name: Optional[str], listing_limit: int) -> Dict[str, Any]:
    """The reply of get_library_links. A part is in 'errors' when a failure or the time left something unread,
    also when it has links, and in 'truncated' when its list of links is cut."""
    reply = {'links': [], 'errors': [], 'truncated': []}
    readers = {
        'link_lists': lambda part: _link_lists(part, backend, backend.site_url),
        'url_files': lambda part: _url_files(part, backend, download, folder_name, form_name, listing_limit),
        'site_pages': lambda part: _site_pages(part, backend),
    }
    for name, read in readers.items():
        part = _Part()
        try:
            read(part)
        except Exception as exc:
            part.fail(exc)
        reply['links'] += part.links
        reason = part.reason or ('too_slow' if part.timed_out else None)
        if reason:
            reply['errors'].append({'part': name, 'reason': reason})
        # A part that a failure or the time left with nothing has no list to call cut
        gave_nothing = not part.links and (part.reason or (part.timed_out and not part.read))
        if (reason or part.cut) and not gave_nothing:
            reply['truncated'].append(name)
    return reply
