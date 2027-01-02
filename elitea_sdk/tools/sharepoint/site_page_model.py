"""A SharePoint site page as a model: its state, sections, web parts and collapsible section labels.

Pure functions over Microsoft Graph JSON, so reading and rendering are tested without Graph. Only what a
reader of the page sees is kept: text, `serverProcessedContent` and, for images, the alt text and caption.
Editor-only configuration in a web part's `properties` (queries, filters, source sites) is never read.
"""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# PromotedState: 0 not news, 1 news that is promoted on publish (a draft news post), 2 published news
NEWS_PROMOTED_STATES = frozenset({1, 2})
REPOST_LAYOUT = "RepostPage"
TEMPLATES_PATH = "/sitepages/templates/"

IMAGE_WEB_PART = "d1d91016-032f-456d-98a4-721247c305e8"
QUICK_LINKS_WEB_PART = "c70391ea-0b10-4ee9-b2b4-006d3fcad0cd"
MARKDOWN_WEB_PART = "1ef5ed11-ce7b-44be-bc5e-4abd55101d16"
CODE_SNIPPET_WEB_PART = "7b317bca-c919-4982-af2f-8399173e5a1e"
# Web parts that pick their items when the page is viewed: only their type and heading are shown
DYNAMIC_WEB_PARTS = frozenset({
    "8c88f208-6c77-4bdb-86a0-0c47b4316588",  # News
    "a5df8fdf-b508-4b66-98a6-d83bc2597f63",  # News reel
    "0ef418ba-5d19-4ade-9db0-b339873291d0",  # News list
    "daf0b71c-6de8-4ef7-b511-faae7c388708",  # Highlighted content
    "20745d7d-8581-4a6c-bf26-68279bc123fc",  # Events
    "f92bf067-bc19-489e-a556-7fe95f508720",  # List and document library
    "cf91cf5d-ac23-4a7a-9dbc-cd9ea2a4e859",  # Page properties
    "eb95c819-ab8f-4689-bd03-0c2d65d47b1f",  # Site activity
})
# Keys of serverProcessedContent that address the site, not content a reader sees
_PLUMBING_KEYS = frozenset({"baseUrl"})
# A link's preview image holds the link's own URL when the author picked no image
_PREVIEW_IMAGE_KEY = "previewimage"
_HEADING_KEYS = ("title", "listTitle")
_ITEM_KEY_RE = re.compile(r"^(.*?\[\d+\])")
# SharePoint stores some characters of serverProcessedContent text as "%XX;" ("[" as "%5B;", "]" as "%5D;")
_SP_ESCAPE_RE = re.compile(r"%([0-9A-Fa-f]{2});")
# Characters an editor adds to code that a reader doesn't see: a zero-width space holds an empty line open, and a
# non-breaking space stands for an indent space
_ZERO_WIDTH_SPACE = "\u200b"
_NO_BREAK_SPACE = "\u00a0"
_CONTROL_DATA_RE = re.compile(r'data-sp-controldata="([^"]*)"')
COLLAPSIBLE_ZONE = 1


@dataclass(frozen=True)
class PageState:
    published: bool
    unpublished_changes: bool = False


def parse_page_state(version: Any) -> Optional[PageState]:
    """The state from a version string: 0.x was never published, N.0 is published, N.x has unpublished edits."""
    major, _, minor = str(version or "").partition(".")
    if not major.isdigit():
        return None
    if int(major) == 0:
        return PageState(published=False)
    return PageState(published=True, unpublished_changes=minor.isdigit() and int(minor) > 0)


def _is_news(promoted_state: Any) -> bool:
    try:
        return float(promoted_state) in NEWS_PROMOTED_STATES
    except (TypeError, ValueError):
        return False


def _coerce_text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _decode_sp_escapes(text: str) -> str:
    """The text with SharePoint's "%XX;" escapes turned back into their characters."""
    return _SP_ESCAPE_RE.sub(lambda match: chr(int(match.group(1), 16)), text)


def _clean_code(text: str) -> str:
    """Code as the author typed it: no editor-only characters, and no blank lines around it (indentation is kept)."""
    return text.replace(_ZERO_WIDTH_SPACE, "").replace(_NO_BREAK_SPACE, " ").strip("\r\n")


def _keep_dicts(value: Any) -> List[dict]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _read_display_name(identity: Any) -> str:
    user = identity.get("user") if isinstance(identity, dict) else None
    return _coerce_text(user.get("displayName")) if isinstance(user, dict) else ""


@dataclass(frozen=True)
class ListedPage:
    """One entry of the Site Pages library, as a listing shows it."""

    page_id: str
    name: str
    title: str
    url: str
    kind: str  # "news", "news link" or "page"
    state: Optional[PageState]
    created: str
    modified: str
    author: str
    description: str
    link: str  # the target of a news link

    def as_dict(self) -> dict:
        entry = {"id": self.page_id, "name": self.name, "title": self.title, "url": self.url, "type": self.kind,
                 "state": classify_page_state(self.state), "created": self.created, "modified": self.modified,
                 "author": self.author, "description": self.description}
        if self.state is not None and self.state.unpublished_changes:
            entry["has_unpublished_changes"] = True
        if self.link:
            entry["link"] = self.link
        return entry


def classify_page_state(state: Optional[PageState]) -> str:
    if state is None:
        return "unknown"
    return "published" if state.published else "draft"


def parse_listed_page(item: dict) -> Optional[ListedPage]:
    """The listing entry of a Site Pages library item; None for a template or an item without an id or URL."""
    fields = item.get("fields") if isinstance(item.get("fields"), dict) else {}
    ids = item.get("sharepointIds") if isinstance(item.get("sharepointIds"), dict) else {}
    page_id, url = _coerce_text(ids.get("listItemUniqueId")), _coerce_text(item.get("webUrl"))
    if not page_id or not url or TEMPLATES_PATH in url.casefold():
        return None
    name = _coerce_text(fields.get("FileLeafRef"))
    if _coerce_text(fields.get("PageLayoutType")) == REPOST_LAYOUT:
        kind = "news link"
    else:
        kind = "news" if _is_news(fields.get("PromotedState")) else "page"
    link = fields.get("_OriginalSourceUrl")
    return ListedPage(
        page_id=page_id, name=name, title=_coerce_text(fields.get("Title")) or name, url=url, kind=kind,
        state=parse_page_state(fields.get("_UIVersionString")), created=_coerce_text(item.get("createdDateTime")),
        modified=_coerce_text(item.get("lastModifiedDateTime")), author=_read_display_name(item.get("createdBy")),
        description=_coerce_text(fields.get("Description")),
        link=_coerce_text(link.get("Url")) if isinstance(link, dict) else _coerce_text(link))


def parse_collapsible_labels(canvas_content: Any) -> Optional[Dict[str, Tuple[str, bool]]]:
    """Web part id -> (label, expanded when the page opens) of the collapsible sections in `CanvasContent1`.

    The stored field is HTML whose controls carry `data-sp-controldata` JSON. None when the field can't be read
    that way, so the page renders without labels rather than with wrong ones.
    """
    if not isinstance(canvas_content, str):
        return None
    labels: Dict[str, Tuple[str, bool]] = {}
    for raw in _CONTROL_DATA_RE.findall(canvas_content):
        try:
            control = json.loads(html.unescape(raw))
        except ValueError:
            return None
        if not isinstance(control, dict):
            continue
        zone = control.get("zoneGroupMetadata")
        control_id = _coerce_text(control.get("id")) or _coerce_text(control.get("webPartId"))
        if control_id and isinstance(zone, dict) and zone.get("type") == COLLAPSIBLE_ZONE:
            labels[control_id] = (_coerce_text(zone.get("displayName")), bool(zone.get("isExpanded")))
    if canvas_content.strip() and not _CONTROL_DATA_RE.search(canvas_content):
        return None
    return labels


@dataclass
class ContentGroup:
    """The texts, links and images of one item of a web part (a Hero tile, a quick link) or of the part itself."""

    texts: List[str] = field(default_factory=list)
    html: List[str] = field(default_factory=list)
    links: List[str] = field(default_factory=list)
    images: List[Tuple[str, str]] = field(default_factory=list)  # (alt, url)
    code: List[str] = field(default_factory=list)  # source code, shown as it was typed


@dataclass
class WebPart:
    part_id: str
    kind: str  # "text", "image", "static", "dynamic" or "empty"
    type_id: str = ""
    title: str = ""
    html: str = ""
    heading: str = ""
    groups: List[ContentGroup] = field(default_factory=list)
    container_id: str = ""


@dataclass
class Section:
    parts: List[WebPart]
    label: str = ""
    collapsible: bool = False
    expanded: bool = False
    vertical: bool = False


@dataclass
class Page:
    title: str
    name: str
    url: str
    news: bool
    state: Optional[PageState]
    checked_out_by: str
    modified: str
    modified_by: str
    sections: List[Section]
    labels_read: bool


def _extract_item_key(key: str) -> str:
    """The item a serverProcessedContent key belongs to ('content[0].title' -> 'content[0]'), or '' for the part."""
    match = _ITEM_KEY_RE.match(key)
    return match.group(1) if match else ""


def _group_processed_content(processed: dict, alt_override: str = "", text_is_html_source: bool = False,
                             text_is_code: bool = False) -> List[ContentGroup]:
    groups: Dict[str, ContentGroup] = {}
    alts: Dict[str, str] = {}

    def get_or_add_group(key: str) -> ContentGroup:
        return groups.setdefault(_extract_item_key(key), ContentGroup())

    for entry in _keep_dicts(processed.get("searchablePlainTexts")):
        key, value = _coerce_text(entry.get("key")), _decode_sp_escapes(_coerce_text(entry.get("value")))
        if text_is_code:
            value = _clean_code(value)
            if value.strip() and key not in _HEADING_KEYS:
                get_or_add_group(key).code.append(value)
            continue
        value = value.strip()
        if not value or key in _HEADING_KEYS:
            continue
        if key.casefold().endswith(("alternatetext", "alttext")):
            alts[_extract_item_key(key)] = value
            continue
        get_or_add_group(key).texts.append(value)
    # The Code snippet web part keeps the code as searchable text; its HTML is the editor's own markup (a line
    # per block, line numbers, a placeholder), which the reader doesn't see as page content
    for entry in [] if text_is_code else _keep_dicts(processed.get("htmlStrings")):
        value = _coerce_text(entry.get("value")).strip()
        if value:
            get_or_add_group(_coerce_text(entry.get("key"))).html.append(value)
    for entry in _keep_dicts(processed.get("links")):
        key, value = _coerce_text(entry.get("key")), _coerce_text(entry.get("value")).strip()
        if value and key not in _PLUMBING_KEYS and value not in get_or_add_group(key).links:
            get_or_add_group(key).links.append(value)
    for entry in _keep_dicts(processed.get("imageSources")):
        key, value = _coerce_text(entry.get("key")), _coerce_text(entry.get("value")).strip()
        if value and _PREVIEW_IMAGE_KEY not in key.casefold():
            get_or_add_group(key).images.append((alts.get(_extract_item_key(key), alt_override), value))
    # The Markdown web part keeps the source of its HTML as searchable text, for the search index: the reader sees
    # the HTML only, so the source is not a second copy to show. Other web parts' texts are separate content.
    whole_part = groups.get("")
    if text_is_html_source and whole_part is not None and whole_part.html:
        whole_part.texts.clear()
    return [g for g in groups.values() if g.texts or g.html or g.links or g.images or g.code]


def _find_heading(processed: dict) -> str:
    for entry in _keep_dicts(processed.get("searchablePlainTexts")):
        value = _decode_sp_escapes(_coerce_text(entry.get("value"))).strip()
        if _coerce_text(entry.get("key")) in _HEADING_KEYS and value:
            return value
    return ""


def parse_web_part(part: dict) -> WebPart:
    part_id = _coerce_text(part.get("id"))
    if "innerHtml" in part or _coerce_text(part.get("@odata.type")).endswith("textWebPart"):
        return WebPart(part_id=part_id, kind="text", html=_coerce_text(part.get("innerHtml")))
    type_id = _coerce_text(part.get("webPartType")).casefold()
    data = part.get("data") if isinstance(part.get("data"), dict) else {}
    processed = data.get("serverProcessedContent") if isinstance(data.get("serverProcessedContent"), dict) else {}
    title = _coerce_text(data.get("title"))
    base = dict(part_id=part_id, type_id=type_id, title=title, heading=_find_heading(processed),
                container_id=_coerce_text(part.get("containerTextWebPartId")))
    if type_id in DYNAMIC_WEB_PARTS:
        return WebPart(kind="dynamic", **base)
    if type_id == IMAGE_WEB_PART:
        # Readers see an image's alt text and caption; they are the one exception to "never properties"
        props = data.get("properties") if isinstance(data.get("properties"), dict) else {}
        groups = _group_processed_content(processed, alt_override=_coerce_text(props.get("altText")))
        caption = _coerce_text(props.get("captionText")).strip()
        if caption and not any(caption in g.texts for g in groups):
            groups.append(ContentGroup(texts=[caption]))
        return WebPart(kind="image" if groups else "empty", groups=groups, **base)
    groups = _group_processed_content(processed, text_is_html_source=type_id == MARKDOWN_WEB_PART,
                                      text_is_code=type_id == CODE_SNIPPET_WEB_PART)
    return WebPart(kind="static" if groups else "empty", groups=groups, **base)


def _parse_section(parts: List[dict], labels: Optional[Dict[str, Tuple[str, bool]]], vertical: bool = False) -> Section:
    models = [parse_web_part(p) for p in parts]
    section = Section(parts=models, vertical=vertical)
    for model in models:
        if labels and model.part_id in labels:
            section.label, section.expanded = labels[model.part_id]
            section.collapsible = True
            break
    return section


def parse_page(data: dict, labels: Optional[Dict[str, Tuple[str, bool]]]) -> Page:
    """The page model of a Graph sitePage read with `$expand=canvasLayout`; `labels` is None when unread."""
    layout = data.get("canvasLayout") if isinstance(data.get("canvasLayout"), dict) else {}
    sections: List[Section] = []
    for horizontal in _keep_dicts(layout.get("horizontalSections")):
        parts = [p for column in _keep_dicts(horizontal.get("columns")) for p in _keep_dicts(column.get("webparts"))]
        sections.append(_parse_section(parts, labels))
    vertical = layout.get("verticalSection")
    if isinstance(vertical, dict) and _keep_dicts(vertical.get("webparts")):
        sections.append(_parse_section(_keep_dicts(vertical.get("webparts")), labels, vertical=True))
    publishing = data.get("publishingState") if isinstance(data.get("publishingState"), dict) else {}
    return Page(
        title=_coerce_text(data.get("title")) or _coerce_text(data.get("name")), name=_coerce_text(data.get("name")),
        url=_coerce_text(data.get("webUrl")), news=_coerce_text(data.get("promotionKind")) == "newsPost",
        state=parse_page_state(publishing.get("versionId")),
        checked_out_by=_read_display_name(publishing.get("checkedOutBy")),
        modified=_coerce_text(data.get("lastModifiedDateTime")),
        modified_by=_read_display_name(data.get("lastModifiedBy")),
        sections=sections, labels_read=labels is not None)
