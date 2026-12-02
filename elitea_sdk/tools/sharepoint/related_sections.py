"""The links of the "Related artifacts" section of a PDF: link annotations, and lines that name a document."""
from __future__ import annotations

import logging
import re
from typing import Iterable

from ...runtime.langchain.document_loaders.sections import (
    detect_headings, outline_headings, split_heading_text)

logger = logging.getLogger(__name__)

MAX_LINK_URL_CHARS = 400
MAX_LINK_TEXT_CHARS = 120
MAX_LINKS_PER_DOCUMENT = 100
DEFAULT_SECTION_NAMES = ("Related artifacts", "Related documents")

_NAME_LINE_TRIM = " \t•·*-–—;,"
_FILE_NAME_LINE = re.compile(r"^[^\s/\\:*?\"<>|@][^/\\:*?\"<>|@]*\.[A-Za-z0-9]{2,5}$")
_DOCUMENT_ID_LINE = re.compile(r"^(?=.*\d)(?=.*[A-Za-z])[A-Za-z0-9][A-Za-z0-9._-]{1,40}$")
_NOT_A_NAME_PREFIXES = ("http://", "https://", "www.")

Position = tuple[int, float]  # (page index, top of the line); compares in reading order


def _looks_like_a_document_name(line: str) -> bool:
    if line.lower().startswith(_NOT_A_NAME_PREFIXES):
        return False
    return bool(_FILE_NAME_LINE.match(line) or _DOCUMENT_ID_LINE.match(line))


def _first_hit_top(page, needles: Iterable[str]) -> float:
    """The top of the first place on the page that holds one of the texts; 0.0 (page top) when none."""
    for needle in needles:
        hits = page.search_for(needle[:80]) if needle else []
        if hits:
            return float(min(hits, key=lambda rect: (rect.y0, rect.x0)).y0)
    return 0.0


def _headings(doc, page_texts: list[str]):
    try:
        toc = doc.get_toc()
    except Exception:  # noqa: BLE001 - a damaged outline only means the text rule decides
        toc = []
    return outline_headings(toc, page_texts) or detect_headings(page_texts)


def _heading_positions(doc, headings) -> list[tuple[Position, set]]:
    """Each heading's position and the names it answers to: its title, or its number and title."""
    found = []
    for heading in headings:
        title, number = heading.title or "", heading.number or ""
        full = f"{number} {title}".strip()
        top = _first_hit_top(doc[heading.page], [full, title, number])
        found.append(((heading.page, top), {title.casefold(), full.casefold()} - {""}))
    return found


def _starts(doc, page_texts: list[str], headings: list[tuple[Position, set]], wanted: set) -> list[Position]:
    """The sections with a wanted name: a heading of the outline or the text rule first, else a text line."""
    starts = [position for position, names in headings if names & wanted]
    if starts:
        return starts
    for index, text in enumerate(page_texts):
        for line in (text or "").splitlines():
            line = line.strip()
            if line and {line.casefold(), (split_heading_text(line)[1] or "").casefold()} & wanted:
                starts.append((index, _first_hit_top(doc[index], [line])))
                break
    return starts


def section_links(pdf_bytes: bytes, names: Iterable[str]) -> list[tuple[str, str]]:
    """The (URL, text) links of the sections with one of `names`, in document order.

    A section runs from its heading to the next heading, or to the end of the document. A line of
    the section that holds no link and looks like a file name or a document id comes back with an
    empty URL and the line as text. A URL over the bound is skipped, because a cut URL would match
    the wrong file; the text is cut. At most 100 entries. A PDF that cannot be opened, or has no such
    section, gives none.
    """
    wanted = {name.strip().casefold() for name in names if isinstance(name, str) and name.strip()}
    if not wanted or not pdf_bytes:
        return []
    import pymupdf  # tools extra: the toolkit still loads without it
    from ...runtime.langchain.document_loaders.EliteAPDFLoader import page_links

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception:  # noqa: BLE001 - pymupdf raises several types for a file it cannot read
        logger.warning("A PDF could not be opened for its related section")
        return []
    found: list[tuple[str, str]] = []

    def add(url: str, text: str) -> None:
        entry = (url, " ".join(text.split())[:MAX_LINK_TEXT_CHARS])
        if len(found) < MAX_LINKS_PER_DOCUMENT and entry not in found:
            found.append(entry)

    with doc:
        page_texts = [page.get_text() for page in doc]
        headings = _heading_positions(doc, _headings(doc, page_texts))
        for start in _starts(doc, page_texts, headings, wanted):
            end = min((position for position, _ in headings if position > start), default=(len(page_texts), 0.0))
            for index in range(start[0], min(end[0] + 1, len(page_texts))):
                page = doc[index]
                links = page_links(page)
                for area, uri, text in links:
                    if start <= (index, float(area.y0)) < end and len(uri) <= MAX_LINK_URL_CHARS:
                        add(uri, text)
                for block in page.get_text("dict").get("blocks", []):
                    for line in block.get("lines", []):
                        bbox = pymupdf.Rect(line["bbox"])
                        text = "".join(span.get("text", "") for span in line.get("spans", [])).strip(_NAME_LINE_TRIM)
                        if (start <= (index, float(bbox.y0)) < end and _looks_like_a_document_name(text)
                                and not any(bbox.intersects(area) for area, _, _ in links)):
                            add("", text)
    return found
