"""Markdown of a SharePoint site page model, in reading order.

Images are written as plain links, not markdown images: SharePoint image URLs need a sign-in, so an image
the chat tried to display would show broken.
"""
from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup, NavigableString, Tag
from markdownify import MarkdownConverter

from .site_page_model import QUICK_LINKS_WEB_PART, ContentGroup, ListedPage, Page, PageState, Section, WebPart
from .site_pages import link_url

_HIDDEN_STYLE_RE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.IGNORECASE)
_BLANK_LINES_RE = re.compile(r"\n{3,}")
# HTML caps colspan at 1000 and rowspan at 65534. Laying spans out adds cells and repeats merged text, so each
# page gets one budget for both; a table that would exceed what is left keeps its spans unexpanded.
MAX_SPAN = {"colspan": 1000, "rowspan": 65534}
MAX_EXPANDED_CELLS = 20_000
MAX_EXPANDED_CHARS = 1_000_000
# Planning work per page, spent by every attempt whether its table fits or not, so crafted tables can't
# each burn the whole budget for free
MAX_LAYOUT_STEPS = 200_000
_KEPT_TABLE_ATTRS = frozenset({"rowspan", "colspan", "href", "src", "alt"})
_CELL_TAGS = ["td", "th"]


@dataclass
class ExpansionBudget:
    """What laying out table spans may still add on one page (cells, characters of repeated text), and the
    planning work it may still do."""

    cells: int = MAX_EXPANDED_CELLS
    chars: int = MAX_EXPANDED_CHARS
    steps: int = MAX_LAYOUT_STEPS


def format_image_line(alt: str, url: str) -> str:
    return f"Image: {alt} — {url}" if alt else f"Image: {url}"


def _read_int_attr(cell: Tag, name: str) -> int:
    try:
        return min(max(1, int(cell.get(name, 1))), MAX_SPAN[name])
    except (TypeError, ValueError):
        return 1


def _plan_span_expansion(table: Tag, budget: ExpansionBudget) -> Optional[List[Tuple[Tag, list]]]:
    """Each row's cells with spans laid out, or None when the layout would exceed the budget.

    A row's entry is either an original cell or the text of a new cell: a cell spanning rows is repeated
    down them as its plain text (never as a copy of its markup), and a cell spanning columns is followed by
    empty cells, so its text isn't read as the value of the columns next to it. The budget is spent only
    when the whole table fits.
    """
    pending: Dict[int, Tuple[str, int]] = {}  # column -> (text to repeat, rows left)
    plan: List[Tuple[Tag, list]] = []
    added = chars = 0  # what layout adds beyond the table's own cells
    for row in table.find_all("tr"):
        source = row.find_all(_CELL_TAGS, recursive=False)
        laid_out: list = []
        budget.steps -= len(pending) + 1
        row_end = max(pending, default=-1) + 1
        column = next_cell = 0
        while next_cell < len(source) or column < row_end:
            budget.steps -= 1
            if budget.steps < 0:
                return None
            if column in pending:
                text, left = pending.pop(column)
                if left > 1:
                    pending[column] = (text, left - 1)
                laid_out.append(text)
                chars += len(text)
                width = new_cells = 1
            elif next_cell < len(source):
                cell = source[next_cell]
                next_cell += 1
                rows, width = _read_int_attr(cell, "rowspan"), _read_int_attr(cell, "colspan")
                new_cells = width - 1
                # The fillers and pending entries of a wide cell are work too, so they are paid for before they're built
                budget.steps -= new_cells
                if budget.steps < 0:
                    return None
                laid_out += [cell] + [""] * new_cells
                if rows > 1:
                    pending[column] = (cell.get_text(" ", strip=True), rows - 1)
                    pending.update({column + offset: ("", rows - 1) for offset in range(1, width)})
                    row_end = max(row_end, column + width)
            else:
                laid_out.append("")
                width = new_cells = 1
            added += new_cells
            column += width
            if added > budget.cells or chars > budget.chars:
                return None
        plan.append((row, laid_out))
    budget.cells -= added
    budget.chars -= chars
    return plan


def _apply_span_expansion(plan: List[Tuple[Tag, list]], soup: BeautifulSoup) -> None:
    for row, laid_out in plan:
        for cell in row.find_all(_CELL_TAGS, recursive=False):
            cell.extract()
        for entry in laid_out:
            if isinstance(entry, Tag):
                cell = entry
            else:
                cell = soup.new_tag("td")
                if entry:
                    cell.string = entry
            row.append(cell)


def _has_span(tag: Tag) -> bool:
    return tag.name in _CELL_TAGS and (_read_int_attr(tag, "rowspan") > 1 or _read_int_attr(tag, "colspan") > 1)


def _strip_spans(scope: Tag) -> None:
    for cell in scope.find_all(_CELL_TAGS):
        for attr in ("rowspan", "colspan"):
            del cell[attr]


def _escape_cell_pipes(table: Tag) -> None:
    for text in table.find_all(string=True):
        if "|" in text:
            text.replace_with(NavigableString(text.replace("|", "\\|")))


def _strip_table_attrs(table: Tag) -> str:
    for tag in [table, *table.find_all(True)]:
        tag.attrs = {k: v for k, v in tag.attrs.items() if k in _KEPT_TABLE_ATTRS}
    return str(table)


def convert_web_part_html(html: str, page_url: str, budget: Optional[ExpansionBudget] = None) -> str:
    """Markdown of a text web part: hidden text dropped, links absolute, images as links, tables fixed.

    ``budget`` is shared by every call for one page, so many tables can't add up past it.
    """
    budget = budget if budget is not None else ExpansionBudget()
    soup = BeautifulSoup(html or "", "lxml")
    for tag in soup.find_all(style=_HIDDEN_STYLE_RE):
        tag.decompose()
    for tag in soup.find_all(hidden=True):
        tag.decompose()
    for anchor in soup.find_all("a", href=True):
        anchor["href"] = link_url(page_url, anchor["href"]) or anchor["href"]
    for image in soup.find_all("img"):
        source = link_url(page_url, image.get("src") or "")
        image.replace_with(NavigableString(format_image_line(image.get("alt", "").strip(), source)) if source else "")
    # A marker of its own per call, so page text can never name a kept table (hex: markdownify escapes "_")
    marker = f"ELITEATABLE{secrets.token_hex(8)}"
    kept: List[str] = []
    for table in soup.find_all("table"):
        if table.find_parent("table") is None and table.find("table") is not None:
            kept.append(_strip_table_attrs(table))
            table.replace_with(NavigableString(f"{marker}x{len(kept) - 1}x"))
    for table in soup.find_all("table"):
        _escape_cell_pipes(table)
        if not table.find(_has_span):
            continue
        plan = _plan_span_expansion(table, budget)
        if plan is not None:
            _apply_span_expansion(plan, soup)
    # markdownify writes a span as that many separators, so no span may survive, inside a table or stray
    _strip_spans(soup)
    markdown = MarkdownConverter(heading_style="ATX", table_infer_header=True).convert_soup(soup)
    markdown = re.sub(rf"{marker}x(\d+)x", lambda match: f"\n{kept[int(match.group(1))]}\n", markdown)
    return _BLANK_LINES_RE.sub("\n\n", markdown).strip()


def describe_page_state(state: Optional[PageState], checked_out_by: str = "") -> str:
    if state is None:
        text = "State unknown"
    elif not state.published:
        text = "Draft, never published"
    elif state.unpublished_changes:
        text = "Published; the text shown includes unpublished edits"
    else:
        text = "Published"
    return f"{text} · Checked out by {checked_out_by}" if checked_out_by else text


def _format_page_header(title: str, kind: str, state: str, modified: str, modified_by: str, url: str,
                        description: str) -> List[str]:
    lines = [f"# {title}"]
    changed = f"Modified {modified[:10]}" + (f" by {modified_by}" if modified_by else "") if modified else ""
    lines.append(" · ".join(part for part in (kind, state, changed) if part))
    if url:
        lines.append(url)
    if description:
        lines += ["", f"> {description}"]
    return lines


def _fence_code(code: str) -> str:
    """The code in a fenced block, its fence longer than any run of backticks inside it."""
    longest = max((len(run) for run in re.findall(r"`+", code)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{code}\n{fence}"


def _render_content_group(group: ContentGroup, page_url: str, budget: ExpansionBudget) -> List[str]:
    lines = [convert_web_part_html(value, page_url, budget) for value in group.html]
    lines.extend(_fence_code(code) for code in group.code)
    links = [link_url(page_url, value) or value for value in group.links]
    text = " · ".join(group.texts)
    if text and links:
        lines.append(f"- [{text}]({links[0]})" + "".join(f" ({link})" for link in links[1:]))
    elif text:
        lines.append(f"- {text}")
    else:
        lines.extend(f"- {link}" for link in links)
    lines.extend(f"- {format_image_line(alt, link_url(page_url, url) or url)}" for alt, url in group.images)
    return lines


def _render_web_part(part: WebPart, page_url: str, budget: ExpansionBudget) -> List[str]:
    if part.kind == "text":
        markdown = convert_web_part_html(part.html, page_url, budget)
        return [markdown] if markdown else []
    heading = part.heading or part.title
    lines = [f"**{heading}**"] if heading and part.kind == "static" else []
    for group in part.groups:
        lines.extend(_render_content_group(group, page_url, budget))
    return lines


def _describe_omitted_part(part: WebPart) -> str:
    name = part.title or "Web part"
    heading = f' "{part.heading}"' if part.heading and part.heading != part.title else ""
    if part.kind == "dynamic":
        return f"- {name}{heading}: its items are picked when the page is viewed"
    return f"- {name}{heading}: no readable content"


def _render_section(section: Section, page_url: str, footer: List[str], budget: ExpansionBudget) -> List[str]:
    inline: Dict[str, List[WebPart]] = {}
    for part in section.parts:
        if part.container_id and part.kind != "text":
            inline.setdefault(part.container_id, []).append(part)
    lines: List[str] = []
    for part in section.parts:
        if part.container_id and part.kind != "text":
            continue
        for placed in [part, *inline.pop(part.part_id, [])]:
            if placed.kind in ("dynamic", "empty"):
                footer.append(_describe_omitted_part(placed))
                continue
            block = _render_web_part(placed, page_url, budget)
            if block:
                lines += [*block, ""]
    for orphans in inline.values():
        for part in orphans:
            block = _render_web_part(part, page_url, budget)
            if block:
                lines += [*block, ""]
    return lines


def render_page(page: Page) -> str:
    """The page as markdown: a header, its sections in order, then what wasn't shown in full."""
    # The description is left out: SharePoint fills it from the page's first text, which the body already holds
    lines = _format_page_header(page.title, "News post" if page.news else "Page",
                                describe_page_state(page.state, page.checked_out_by),
                                page.modified, page.modified_by, page.url, "")
    footer: List[str] = []
    budget = ExpansionBudget()
    shown = 0
    for section in page.sections:
        body = _render_section(section, page.url, footer, budget)
        if not body:
            continue
        shown += 1
        if section.collapsible:
            when = "expanded" if section.expanded else "collapsed"
            lines += ["", f"## {section.label or 'Collapsible section'} (collapsible, {when} when the page opens)", ""]
        elif section.vertical:
            lines += ["", "## Side column", ""]
        elif shown > 1:
            lines += ["", "---", ""]
        else:
            lines.append("")
        lines += body
    notes: List[str] = []
    if footer:
        notes += ["Not shown in full:", *footer]
    if any(part.type_id == QUICK_LINKS_WEB_PART and part.kind == "static"
           for section in page.sections for part in section.parts):
        notes.append("Quick links: per-link audience targeting isn't applied; every link is listed.")
    if not page.labels_read:
        notes.append("Collapsible section labels couldn't be read.")
    if notes:
        lines += ["", "---", *notes]
    return _BLANK_LINES_RE.sub("\n\n", "\n".join(lines)).strip() + "\n"


def render_news_link(entry: ListedPage) -> str:
    """A news link (repost) has no page content of its own: its title, description and target."""
    lines = _format_page_header(entry.title, "News link", describe_page_state(entry.state), entry.modified,
                                entry.author, entry.url, entry.description)
    lines += ["", f"Links to: {entry.link}" if entry.link else "The link target couldn't be read."]
    return "\n".join(lines) + "\n"
