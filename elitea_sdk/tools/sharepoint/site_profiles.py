"""Known portals: tag each document with the area and sub-area its portal gives it.

A profile is chosen by the exact host and path of the site URL. The area structure is read from pages
the page walk already read; nothing here sends a request. A portal with no Areas page and no Home page takes
its areas from the titles of the pages in one folder and its documents from a list column, which the caller
reads and hands over as a function. A profile never fails a run: when the portal
structure cannot be read, `classify` returns a fallback with its reason and the run uses the generic
portal mode.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Tuple
from urllib.parse import unquote

from .related_sections import MAX_LINK_URL_CHARS
from .site_navigation import SECTION_SEPARATOR
from .site_pages import (
    MAX_LINK_TEXT_CHARS,
    SitePage,
    SitePagesResult,
    SitePagesSettingError,
    _LinkCollector,
    https_parts,
    link_url,
)

logger = logging.getLogger(__name__)

SITE_PROFILE_AUTO = "auto"
SITE_PROFILE_OFF = "off"
UNASSIGNED = "Unassigned"
GLOBAL_VARIANT = "GLOBAL"

STATE_OK = "ok"
STATE_PARTIAL = "partial"
STATE_FALLBACK = "fallback"
STATE_OFF = "off"

# The tree is copied into the index history, so its lists and descriptions are bounded.
MAX_TREE_AREAS = 200
MAX_TREE_SUB_AREAS = 1000
# A list value that is no area name is a sub-area only when the items that carry it sit on at most this many
# areas: a category (such as a policy family) is spread over many areas, a sub-area belongs to one or two
MAX_SUB_AREA_PARENTS = 2
# A place is one document id under one sub-area
MAX_TREE_PLACES = 5000
MAX_DESCRIPTION_CHARS = 1000
MAX_TREE_DESCRIPTION_CHARS = 100000
MAX_WARNING_TITLES = 5

# What a profile writes on a document of the profile site; the re-store check compares these.
AREA_KEYS = ("area", "sub_area")
FILE_KEYS = ("document_type", "country_variant", "global_policy")
PROFILE_KEYS = (*AREA_KEYS, *FILE_KEYS)
# The key under which the profile read stores the area column of the tag list
TAG_KEY = "profile_areas"

REASON_PAGE_LIST_EMPTY = "page_list_empty"
REASON_LANDING_NOT_LISTED = "landing_not_listed"
REASON_LANDING_NOT_READ = "landing_not_read"
REASON_NO_AREA_LINKS = "no_area_links"
REASON_NO_DOCUMENT_TAGGED = "no_document_tagged"
REASON_STRUCTURE_UNREADABLE = "structure_unreadable"

_FALLBACK_WARNINGS = {
    REASON_LANDING_NOT_LISTED: "The portal profile was not used: the Areas page, the Areas block of the Home "
                               "page and the area pages of the portal are not on the site",
    REASON_LANDING_NOT_READ: "The portal profile was not used: the Areas page or the Home page could not be read",
    REASON_NO_AREA_LINKS: "The portal profile was not used: the Areas page or the Areas block of the Home page "
                          "links to no site page",
    REASON_NO_DOCUMENT_TAGGED: "The portal profile was not used: the expected page elements are missing, "
                               "no document is linked from an area page and no document names an area in "
                               "the area column",
    REASON_STRUCTURE_UNREADABLE: "The portal profile was not used: the portal structure could not be read",
}


@dataclass(frozen=True)
class SiteProfile:
    name: str
    host: str
    path: str
    short_host: str
    landing_title: str
    landing_file: str
    # A portal with no Areas page lists its areas in a block of its Home page: a heading with this text
    # and the links below it up to the next heading
    home_title: str = "Home"
    home_file: str = "Home.aspx"
    areas_block: str = "Areas"
    # A portal that draws its areas outside any page: the area pages are the pages directly in this folder
    # (below the site path) whose title is in `area_titles`, and a document takes the area names of the
    # `tag_column` column of the list `tag_list`. Empty: the profile has no such rule.
    area_folder: str = ""
    area_titles: Tuple[str, ...] = ()
    tag_list: str = ""
    tag_column: str = ""
    # The column of the library list with the address of the portal page of a file, on `short_host`
    link_column: str = ""

    @property
    def site_url(self) -> str:
        return f"https://{self.host}{self.path}"


# "Life Sciences, Healthcare, GxP" is one title: never split a title on its commas
EPAM_POLICY = SiteProfile(
    name="epam_policy", host="epam.sharepoint.com", path="/sites/policy", short_host="policy.epam.com",
    landing_title="Areas", landing_file="Areas.aspx",
    area_folder="SitePages/Policy/Parent Pages",
    area_titles=(
        "AI Compliance", "Business Continuity", "Data Privacy", "Environmental Management",
        "Global People Management", "Health & Safety Management", "Information Management",
        "IT Service Management", "Life Sciences, Healthcare, GxP", "Physical Infrastructure",
        "Procurement and Vendor Management", "Quality Management", "Risk Management", "Security"),
    tag_list="EPAM Regulations", tag_column="DocumentArea", link_column="PageName")
PROFILES: Tuple[SiteProfile, ...] = (EPAM_POLICY,)


def match_profile(site_url: Any) -> Optional[SiteProfile]:
    """The profile of a site URL, or None. Exact host and path; never a substring or a prefix."""
    if not isinstance(site_url, str):
        return None
    parts = https_parts(site_url.strip())
    if parts is None or parts.query or parts.fragment:
        return None
    # lower(), not casefold(): casefold maps a letter such as the long s to a plain one, which is another URL
    path = parts.path.lower().removesuffix("/")
    for profile in PROFILES:
        if parts.hostname == profile.host and path == profile.path:
            return profile
    return None


def page_address(profile: SiteProfile, value: Any) -> str:
    """A link column value as the address of a page on the portal host, else ""."""
    url = value.strip() if isinstance(value, str) else ""
    parts = https_parts(url) if len(url) <= MAX_LINK_URL_CHARS else None
    return url if parts is not None and parts.hostname == profile.short_host else ""


def portal_site_url(url: Any) -> Any:
    """The site URL a typed portal URL stands for: the short host with no path gives the site URL, else unchanged."""
    if not isinstance(url, str):
        return url
    parts = https_parts(url.strip())
    if parts is None or parts.query or parts.fragment or parts.path not in ("", "/"):
        return url
    for profile in PROFILES:
        if parts.hostname == profile.short_host:
            return profile.site_url
    return url


def read_site_profile(value: Any) -> str:
    """The `site_profile` setting: None, a blank string or `auto` gives auto, `off` gives off, anything else raises."""
    # A blank string is an unset field of the form, like a blank `site_pages_start`
    if value is None or (isinstance(value, str) and not value.strip()):
        return SITE_PROFILE_AUTO
    if isinstance(value, str) and value in (SITE_PROFILE_AUTO, SITE_PROFILE_OFF):
        return value
    raise SitePagesSettingError(f"site_profile must be '{SITE_PROFILE_AUTO}' or '{SITE_PROFILE_OFF}'.")


def _page_named(pages: Iterable[SitePage], title: str, file_name: str) -> Optional[SitePage]:
    """The first page with this title or this file name, compared without case."""
    title, file_name = title.casefold(), file_name.casefold()
    for page in pages:
        if page.title.casefold() == title or page.path.rsplit("/", 1)[-1].casefold() == file_name:
            return page
    return None


def choose_landing_page(profile: SiteProfile, pages: Iterable[SitePage]) -> Optional[SitePage]:
    """The page of the list that is the area landing page.

    The Areas page comes first, by title or by file name. A site with no such page gives its Home page.
    """
    pages = list(pages)
    areas_page = _page_named(pages, profile.landing_title, profile.landing_file)
    return areas_page or _page_named(pages, profile.home_title, profile.home_file)


def _page_key(url: str) -> Optional[Tuple[Any, str]]:
    """Host and path of a page URL as the walk matches pages: the path is unquoted and compared without case."""
    parts = https_parts(url)
    return None if parts is None else (parts.hostname, unquote(parts.path).casefold())


def _area_pages(profile: SiteProfile, landing: SitePage, listed: List[SitePage]) -> List[SitePage]:
    """The pages of the list that are areas.

    An Areas page gives every page it links to. A Home page gives only the pages that its Areas block links
    to, so the other blocks of the page (such as Service Delivery) add no area.
    """
    others = [page for page in listed if page.url != landing.url]
    if _page_named([landing], profile.landing_title, profile.landing_file) is landing:
        return [page for page in others if landing.url in page.linked_from]
    block = profile.areas_block.casefold()
    targets = {_page_key(link_url(landing.url, href)) for href, _text, heading in _read_html(landing.html).links
               if heading.casefold() == block}
    return [page for page in others if _page_key(page.url) in targets]


class _HeadingLinks(_LinkCollector):
    """Links as (href, anchor text, the nearest h2 to h4 text above the link); "" when no heading is above.

    `description` gives the plain text under a heading, without link text and heading text.
    """

    HEADINGS = ("h2", "h3", "h4")
    # The walk puts the page title in an h1 on top of the page; script and style hold no page text
    HIDDEN = ("h1", "script", "style")
    # Their borders separate words; an inline tag may sit inside a word
    BLOCKS = frozenset((
        "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt", "figcaption", "figure",
        "footer", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "ol", "p", "pre", "section", "table",
        "td", "th", "tr", "ul"))

    def __init__(self):
        super().__init__()
        self.heading = ""
        self._heading_tag: Optional[str] = None
        self._heading_pieces: List[str] = []
        self._hidden_tag: Optional[str] = None
        # text pieces by the heading above them; "" for the text above the first heading
        self._texts: Dict[str, List[str]] = {}

    @property
    def text_headings(self) -> List[str]:
        return list(self._texts)

    def description(self, heading: str = "") -> str:
        """The text under a heading, whitespace folded and bounded.

        The result is "" when this text holds no letter or digit.
        """
        # A NUL character cannot be stored in a database text column
        text = " ".join("".join(self._texts.get(heading, ())).replace("\x00", "").split())
        text = text[:MAX_DESCRIPTION_CHARS].rstrip()
        # Separators between links and zero-width characters can be the only text
        return text if any(char.isalnum() for char in text) else ""

    def _add_text(self, data: str) -> None:
        self._texts.setdefault(self.heading, []).append(data)

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCKS:
            self._add_text(" ")
        if tag in self.HEADINGS:
            self._heading_tag, self._heading_pieces = tag, []
        elif tag in self.HIDDEN:
            self._hidden_tag = tag
        super().handle_starttag(tag, attrs)

    def handle_data(self, data):
        if self._heading_tag is not None:
            self._heading_pieces.append(data)
        elif self._open is None and self._hidden_tag is None:
            self._add_text(data)
        super().handle_data(data)

    def handle_endtag(self, tag):
        if tag == self._heading_tag:
            # A blank heading (used for spacing) keeps the one above
            text = " ".join("".join(self._heading_pieces).split())[:MAX_LINK_TEXT_CHARS]
            self.heading = text or self.heading
            self._heading_tag = None
        if tag == self._hidden_tag:
            self._hidden_tag = None
        if tag in self.BLOCKS:
            self._add_text(" ")
        super().handle_endtag(tag)

    def _finish_anchor(self):
        before = len(self.links)
        super()._finish_anchor()
        if len(self.links) > before:
            href, text = self.links[-1]
            self.links[-1] = (href, text, self.heading)


def _read_html(html: str) -> _HeadingLinks:
    collector = _HeadingLinks()
    collector.feed(html or "")
    collector.close()
    return collector


def _descriptions(area_reads: List[Tuple[str, _HeadingLinks]],
                  sub_pages: List[Tuple[SitePage, List[SitePage]]]
                  ) -> Tuple[Dict[str, str], Dict[Tuple[str, str], str], bool]:
    """The descriptions of areas, by name, and of sub-areas, by (area, sub-area).

    The two stay apart because a sub-area can carry the name of its area.
    An error on one page keeps the descriptions already read and those of the other pages.
    The last value is True after such an error.
    """
    # A sub-area with a page of its own takes the text of that page only, never the text under a heading
    paged = {(parent.title, page.title) for page, parents in sub_pages for parent in parents}
    areas: Dict[str, str] = {}
    sub_areas: Dict[Tuple[str, str], str] = {}
    errors: List[str] = []
    for area, area_read in area_reads:
        try:
            for heading in area_read.text_headings:
                text = area_read.description(heading)
                if not text:
                    continue
                if not heading:
                    areas.setdefault(area, text)
                elif (area, heading) not in paged:
                    sub_areas.setdefault((area, heading), text)
        except Exception as exc:  # noqa: BLE001 - one page must not remove the descriptions of the others
            errors.append(type(exc).__name__)
    for page, parents in sub_pages:
        try:
            text = _read_html(page.html).description()
            if text:
                for parent in parents:
                    sub_areas.setdefault((parent.title, page.title), text)
        except Exception as exc:  # noqa: BLE001 - one page must not remove the descriptions of the others
            errors.append(type(exc).__name__)
    if errors:
        # One line for the run, with class names only: a message may hold page text
        logger.warning("[SP-profile] the descriptions of %d portal page(s) could not be read: %s",
                       len(errors), ", ".join(sorted(set(errors))))
    return areas, sub_areas, bool(errors)


Pairs = FrozenSet[Tuple[str, str]]


def tag_values(pairs: Iterable[Tuple[str, str]]) -> Dict[str, str]:
    """The chunk keys of a set of (area, sub-area) pairs: sorted names joined with "; ".

    A pair with an empty sub-area is a document on the area itself: its section path is the area name and,
    with no sub-area name in the set, its section is the area names.
    """
    pairs = set(pairs)
    areas = "; ".join(sorted({area for area, _ in pairs}))
    sub_areas = "; ".join(sorted({sub for _, sub in pairs} - {""}))
    return {"area": areas,
            "sub_area": sub_areas,
            "section_path": "; ".join(sorted(f"{area}{SECTION_SEPARATOR}{sub}" if sub else area
                                             for area, sub in pairs)),
            "section": sub_areas or areas}


@dataclass
class ProfileRead:
    """What the profile found in one walk: the tags by drive item id and by page id, and the run's state."""

    profile: SiteProfile
    state: str
    reason: str = ""
    warnings: List[str] = field(default_factory=list)
    file_pairs: Dict[str, Pairs] = field(default_factory=dict)
    page_pairs: Dict[str, Pairs] = field(default_factory=dict)
    area_names: set = field(default_factory=set)
    sub_area_pairs: set = field(default_factory=set)
    area_descriptions: Dict[str, str] = field(default_factory=dict)
    sub_area_descriptions: Dict[Tuple[str, str], str] = field(default_factory=dict)
    descriptions_failed: bool = False
    # The tag-column rule only: the list items (read once) and the area names with an area page, by the
    # comparison key of their title. Files take their area from the items, one file at a time.
    area_index: Any = None
    area_keys: Dict[str, str] = field(default_factory=dict)
    # The tag-column rule only: the sub-areas of the column, by the comparison key of their name, each with
    # its owner area and its display name
    sub_owner: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    # The tag-column rule only: the portal page address of each file that has one, by drive item id
    page_urls: Dict[str, str] = field(default_factory=dict)

    @property
    def tags_areas(self) -> bool:
        return self.state in (STATE_OK, STATE_PARTIAL)

    def _tagged_areas(self, item_metadata: Dict[str, Any]) -> Pairs:
        """The (area, sub-area) pairs of one list item, from the values of its area column.

        A name no area page has is ignored. Each area of the item pairs with the sub-areas it owns, or with an
        empty sub-area when it owns none. A sub-area that another area owns adds nothing to this item.
        """
        texts = _column_texts(item_metadata.get(TAG_KEY))
        areas = {self.area_keys[key] for key in map(_title_key, texts) if key in self.area_keys}
        subs = {self.sub_owner[key] for key in map(_title_key, texts) if key in self.sub_owner}
        pairs = set()
        for area in areas:
            owned = {name for owner, name in subs if owner == area}
            pairs.update((area, name) for name in owned or {""})
        return frozenset(pairs)

    def tag_file(self, item_id: Any, file_metadata: Dict[str, Any]) -> None:
        """Fill `file_pairs` and `page_urls` for one file from its list item, when the run reads the area column."""
        if self.area_index is None or not item_id:
            return
        entry, _how = self.area_index.match(file_metadata)
        if entry is None:
            return
        # A file with no known area still has a page that other documents link to
        address = page_address(self.profile, entry.page_url)
        if address:
            self.page_urls[item_id] = address
        pairs = self._tagged_areas(entry.metadata)
        if pairs:
            self.file_pairs[item_id] = pairs

    def file_tags(self, item_id: Any) -> Dict[str, str]:
        """The area keys of a file; `Unassigned` for a file no area page links."""
        pairs = self.file_pairs.get(item_id)
        if not pairs:
            return {key: UNASSIGNED for key in AREA_KEYS}
        return tag_values(pairs)

    def page_tags(self, page_id: Any) -> Dict[str, str]:
        pairs = self.page_pairs.get(page_id)
        if not pairs:
            return {key: UNASSIGNED for key in AREA_KEYS}
        return tag_values(pairs)


def _fallback(profile: SiteProfile, reason: str, warn: bool = True) -> ProfileRead:
    return ProfileRead(profile, STATE_FALLBACK, reason, [_FALLBACK_WARNINGS[reason]] if warn else [])


def _title_key(text: Any) -> str:
    """A title for comparison: runs of white space collapsed to one space, case folded."""
    return " ".join(str(text).split()).casefold()


def _column_texts(value: Any) -> List[str]:
    """The names in one value of the area column: a text or a list of texts, white space collapsed.

    Anything else, a blank text and a text with a NUL character (it cannot be stored) is dropped.
    """
    texts = [text for text in (value if isinstance(value, list) else [value])
             if isinstance(text, str) and "\x00" not in text]
    return [collapsed for collapsed in (" ".join(text.split()) for text in texts) if collapsed]


def _sub_area_owners(profile: SiteProfile, index: Any, area_keys: Dict[str, str]) -> Dict[str, Tuple[str, str]]:
    """The sub-areas of the column, by comparison key, each as (owner area, display name).

    A value that is no area title is a sub-area when the items that carry it sit on 1 to
    `MAX_SUB_AREA_PARENTS` areas that have a page; any other value is a category. The owner is the area with
    most such items, and a tie goes to the first name in sorted order. The display name is the first spelling
    in sorted order, so two runs over one list give one name.
    """
    titles = {_title_key(title) for title in profile.area_titles}
    counts: Dict[str, Dict[str, int]] = {}
    spellings: Dict[str, set] = {}
    for entry in index.entries:
        texts = _column_texts(entry.metadata.get(TAG_KEY))
        item_areas = {area_keys[_title_key(text)] for text in texts if _title_key(text) in area_keys}
        extras = {_title_key(text) for text in texts if _title_key(text) not in titles}
        for text in texts:
            if _title_key(text) in extras:
                spellings.setdefault(_title_key(text), set()).add(text)
        # A set of keys: a value repeated in one item counts once for each of its areas
        for key in extras:
            for area in item_areas:
                counts.setdefault(key, {}).setdefault(area, 0)
                counts[key][area] += 1
    owners: Dict[str, Tuple[str, str]] = {}
    for key, by_area in counts.items():
        if 1 <= len(by_area) <= MAX_SUB_AREA_PARENTS:
            owner = min(by_area, key=lambda area: (-by_area[area], area))
            owners[key] = (owner, min(spellings[key]))
    return owners


def _tagged_area_pages(profile: SiteProfile, listed: List[SitePage]) -> Dict[str, List[SitePage]]:
    """The listed pages directly in the area folder whose title is a profile title, by profile title.

    A page in a sub-folder (such as Certificates) is no area. Two pages with one title give one area.
    """
    folder = f"{profile.path}/{profile.area_folder.strip('/')}".casefold()
    titles = {_title_key(title): title for title in profile.area_titles}
    found: Dict[str, List[SitePage]] = {}
    for page in listed:
        name = titles.get(_title_key(page.title))
        if name and page.path.casefold().rpartition("/")[0] == folder:
            found.setdefault(name, []).append(page)
    return found


def _classify_by_tag_column(profile: SiteProfile, result: SitePagesResult, listed: List[SitePage],
                            read_library: Callable[[], Any]) -> ProfileRead:
    """The areas of a portal with no Areas page and no Home page: area pages by title, files by a list column.

    The pages need to be listed, not read. A file takes its areas and sub-areas later, one at a time
    (`tag_file`). The sub-areas are read from the same column, once, here: a failure there keeps the areas.
    """
    found = _tagged_area_pages(profile, listed)
    if not found:
        return _fallback(profile, REASON_LANDING_NOT_LISTED)
    read = ProfileRead(
        profile, STATE_OK, area_names=set(found), area_keys={_title_key(name): name for name in found},
        area_index=read_library())
    try:
        sub_owner = _sub_area_owners(profile, read.area_index, read.area_keys)
    except Exception as exc:  # noqa: BLE001 - the sub-areas must not remove the areas
        sub_owner = {}
        # The class name only: a message may hold a column value
        logger.warning("[SP-profile] the sub-areas could not be read: %s", type(exc).__name__)
        read.warnings.append("The portal profile could not read the sub-areas: documents keep their areas only")
    read.sub_owner = sub_owner
    read.sub_area_pairs = set(sub_owner.values())
    if not any(read._tagged_areas(entry.metadata) for entry in read.area_index.entries):
        return _fallback(profile, REASON_NO_DOCUMENT_TAGGED)
    read_urls = {page.url for page in result.pages}
    read.page_pairs = {page.page_id: frozenset({(name, "")}) for name, pages in found.items() for page in pages
                       if page.url in read_urls}
    missing = [title for title in profile.area_titles if _title_key(title) not in read.area_keys]
    if missing:
        shown = ", ".join(missing[:MAX_WARNING_TITLES])
        more = len(missing) - MAX_WARNING_TITLES
        read.warnings.append(
            f"The portal profile found no area page for {len(missing)} area name(s): "
            f"{shown}{f' and {more} more' if more > 0 else ''}. Their documents are Unassigned")
    return read


def classify(profile: SiteProfile, result: SitePagesResult,
             read_library: Optional[Callable[[], Any]] = None) -> ProfileRead:
    """Read the area structure from a finished walk. Never raises: a failure is a fallback.

    `read_library` returns the list items of the tag list as a `LibraryIndex`. It is called only by the
    last rule (no Areas page and no Home page), so the other rules never read the list.
    """
    try:
        return _classify(profile, result, read_library)
    except Exception as exc:  # noqa: BLE001 - a profile must never fail the run
        # The class name only: a message may hold page text
        logger.warning("[SP-profile] the portal structure could not be read: %s", type(exc).__name__)
        return _fallback(profile, REASON_STRUCTURE_UNREADABLE)


def _classify(profile: SiteProfile, result: SitePagesResult,
              read_library: Optional[Callable[[], Any]] = None) -> ProfileRead:
    listed = list(result.listed_pages)
    if not listed:
        # The walk has said why: its page list failed or the site has no pages
        return _fallback(profile, REASON_PAGE_LIST_EMPTY, warn=False)
    landing = choose_landing_page(profile, listed)
    if landing is None:
        if profile.area_titles and read_library is not None:
            return _classify_by_tag_column(profile, result, listed, read_library)
        return _fallback(profile, REASON_LANDING_NOT_LISTED)
    read_urls = {page.url for page in result.pages}
    if landing.url not in read_urls:
        return _fallback(profile, REASON_LANDING_NOT_READ)
    areas = _area_pages(profile, landing, listed)
    if not areas:
        return _fallback(profile, REASON_NO_AREA_LINKS)
    area_by_url = {page.url: page for page in areas}
    sub_pages: Dict[str, Tuple[SitePage, List[SitePage]]] = {}
    for page in listed:
        if page.url == landing.url or page.url in area_by_url:
            continue
        parents = [area for area in areas if area.url in page.linked_from]
        if parents:
            sub_pages[page.url] = (page, parents)

    headings: Dict[Tuple[str, str], set] = {}
    area_reads: List[Tuple[str, _HeadingLinks]] = []
    for area in areas:
        if area.url not in read_urls:
            continue
        area_read = _read_html(area.html)
        area_reads.append((area.title, area_read))
        for href, _text, heading in area_read.links:
            item_id = result.link_items.get(link_url(area.url, href))
            if item_id:
                headings.setdefault((area.url, item_id), set()).add(heading or area.title)
    file_pairs: Dict[str, set] = {}
    for item_id, document in result.documents.items():
        for source in document.linked_from:
            if source in area_by_url:
                area = area_by_url[source]
                for sub_area in headings.get((source, item_id), {area.title}):
                    file_pairs.setdefault(item_id, set()).add((area.title, sub_area))
            elif source in sub_pages:
                page, parents = sub_pages[source]
                file_pairs.setdefault(item_id, set()).update((parent.title, page.title) for parent in parents)
    if not file_pairs:
        return _fallback(profile, REASON_NO_DOCUMENT_TAGGED)

    page_pairs: Dict[str, set] = {}
    for area in areas:
        if area.url in read_urls:
            page_pairs[area.page_id] = {(area.title, area.title)}
    for page, parents in sub_pages.values():
        if page.url in read_urls:
            page_pairs[page.page_id] = {(parent.title, page.title) for parent in parents}
    structure_pages = (landing, *areas, *(page for page, _ in sub_pages.values()))
    unread_pages = [page for page in structure_pages[1:] if page.url not in read_urls]
    unread = [page.title for page in unread_pages]
    # The walk marks the parents of an unread page as not followed: the unread warning already says it
    explained = {url for page in unread_pages for url in page.linked_from}
    # A structure page whose links the walk did not all follow (a failed check, a link or document cap) may
    # hide a document's area just as an unread page does
    unfollowed = [page.title for page in structure_pages
                  if page.url in read_urls and page.url in result.partial_pages and page.url not in explained]
    area_descriptions: Dict[str, str] = {}
    sub_area_descriptions: Dict[Tuple[str, str], str] = {}
    descriptions_failed = False
    try:
        area_descriptions, sub_area_descriptions, descriptions_failed = _descriptions(
            area_reads, list(sub_pages.values()))
    except Exception as exc:  # noqa: BLE001 - a description error must not remove the area tags
        descriptions_failed = True
        # The class name only: a message may hold page text
        logger.warning("[SP-profile] the portal descriptions could not be read: %s", type(exc).__name__)
    read = ProfileRead(
        profile, STATE_PARTIAL if unread or unfollowed else STATE_OK,
        area_descriptions=area_descriptions, sub_area_descriptions=sub_area_descriptions,
        descriptions_failed=descriptions_failed,
        file_pairs={key: frozenset(value) for key, value in file_pairs.items()},
        page_pairs={key: frozenset(value) for key, value in page_pairs.items()},
        area_names={area.title for area in areas},
        sub_area_pairs={pair for value in file_pairs.values() for pair in value}
        | {pair for value in page_pairs.values() for pair in value if pair[0] != pair[1]})
    if unread:
        shown = ", ".join(unread[:MAX_WARNING_TITLES])
        more = len(unread) - MAX_WARNING_TITLES
        read.warnings.append(
            f"The portal profile could not read {len(unread)} area page(s): "
            f"{shown}{f' and {more} more' if more > 0 else ''}. Their documents are Unassigned")
    # Never skipped for an unread page: it names other pages than the unread warning does
    if unfollowed:
        shown = ", ".join(unfollowed[:MAX_WARNING_TITLES])
        more = len(unfollowed) - MAX_WARNING_TITLES
        read.warnings.append(
            f"The portal profile could not follow every link of {len(unfollowed)} portal page(s): "
            f"{shown}{f' and {more} more' if more > 0 else ''}. Some documents may be Unassigned")
    return read


def document_type_of(path: Any) -> str:
    """The first folder below the library root; `Unassigned` for a file at the root or an unknown path."""
    text = path if isinstance(path, str) else ""
    _, marker, below = text.partition("root:")
    parts = [unquote(part) for part in below.split("/") if part] if marker else []
    return parts[0] if len(parts) > 1 else UNASSIGNED


_COUNTRY_SUFFIX = re.compile(r"(.+)-([A-Za-z]{2})")


def country_version_of(name: Any, known_names: Dict[str, str]) -> Optional[Tuple[str, str]]:
    """(country code, global file name) when `name` is `<stem>-XX.<ext>` and the run knows `<stem>.<ext>`.

    `known_names` maps each casefolded file name of the run to its name. With no global file the suffix
    is no country: `-IT` is often a department.
    """
    if not isinstance(name, str):
        return None
    stem, extension = os.path.splitext(name)
    found = _COUNTRY_SUFFIX.fullmatch(stem)
    if found is None:
        return None
    global_name = known_names.get(f"{found.group(1)}{extension}".casefold())
    return (found.group(2).upper(), global_name) if global_name else None


def file_keys(path: Any, name: Any, known_names: Dict[str, str]) -> Dict[str, str]:
    """The keys of a file that come from its name and folder: type, country variant and global policy."""
    keys = {"document_type": document_type_of(path)}
    version = country_version_of(name, known_names)
    if version is None:
        keys["country_variant"] = GLOBAL_VARIANT
    else:
        keys["country_variant"], keys["global_policy"] = version
    return keys


class Tally:
    """The files of one run by area and sub-area, for the tree."""

    def __init__(self):
        self.areas: Dict[str, Dict[str, set]] = {}
        self.documents: set = set()
        self.unassigned: set = set()

    def add(self, key: Any, pairs: Iterable[Tuple[str, str]]) -> None:
        self.documents.add(key)
        for area, sub_area in pairs:
            self.areas.setdefault(area, {}).setdefault(sub_area, set()).add(key)

    def add_unassigned(self, key: Any) -> None:
        self.unassigned.add(key)


def _add_descriptions(tree: Dict[str, Any], read: ProfileRead) -> None:
    """Give the tree items their descriptions in tree order.

    All descriptions of a tree share one character budget.
    The first text that does not fit ends the step.
    The tree then gets `descriptions_truncated`.
    """
    budget = MAX_TREE_DESCRIPTION_CHARS
    for area in tree["areas"]:
        described = [(area, read.area_descriptions.get(area["name"]))]
        described += [(sub, read.sub_area_descriptions.get((area["name"], sub["name"]))) for sub in area["sub_areas"]]
        for entry, text in described:
            if not text:
                continue
            if len(text) > budget:
                tree["descriptions_truncated"] = True
                return
            entry["description"] = text
            budget -= len(text)


def build_tree(profile: SiteProfile, state: str, reason: str = "", read: Optional[ProfileRead] = None,
               tally: Optional[Tally] = None, built_at: Optional[str] = None) -> Dict[str, Any]:
    """The area tree of a run: names, counts, descriptions and the document ids of each sub-area.

    A document that sits on an area itself (an empty sub-area name) gives that area an `items` list; the
    area then has no sub-area for it. An area with no such document has no `items` key.

    Only `ok` and `partial` carry areas. Every tree carries `built_at`, by default the current UTC time.
    A failed description step also sets `descriptions_truncated`, so that the loss shows in the tree.
    """
    if built_at is None:
        # A fixed width, so that two build times also compare as text
        built_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    tree: Dict[str, Any] = {"profile": profile.name, "state": state, "reason": reason, "built_at": built_at,
                            "areas": [], "documents": 0, "unassigned": 0}
    if state not in (STATE_OK, STATE_PARTIAL) or read is None or tally is None:
        return tree
    names = sorted(set(read.area_names) | set(tally.areas))
    budget = MAX_TREE_SUB_AREAS
    places = MAX_TREE_PLACES
    cut = len(names) > MAX_TREE_AREAS
    for area in names[:MAX_TREE_AREAS]:
        files_by_sub = tally.areas.get(area, {})
        # An empty sub-area name is a document that sits on the area itself: it is no sub-area
        sub_names = sorted(({sub for owner, sub in read.sub_area_pairs if owner == area} | set(files_by_sub)) - {""})
        kept = sub_names[:budget]
        cut = cut or len(kept) < len(sub_names)
        budget -= len(kept)
        sub_areas = []
        for sub in kept:
            ids = sorted(files_by_sub.get(sub, ()))
            listed = ids[:places]
            cut = cut or len(listed) < len(ids)
            places -= len(listed)
            sub_areas.append({"name": sub, "documents": len(ids), "items": listed})
        entry = {"name": area, "documents": len(set().union(*files_by_sub.values())), "sub_areas": sub_areas}
        area_ids = sorted(files_by_sub.get("", ()))
        if area_ids:
            listed_ids = area_ids[:places]
            cut = cut or len(listed_ids) < len(area_ids)
            places -= len(listed_ids)
            entry["items"] = listed_ids
        tree["areas"].append(entry)
    if cut:
        tree["truncated"] = True
    _add_descriptions(tree, read)
    if read.descriptions_failed:
        tree["descriptions_truncated"] = True
    tree["documents"] = len(tally.documents)
    tree["unassigned"] = len(tally.unassigned)
    return tree
