"""Relations between the documents of one index run: matching, the stored map and the walk over it.

Everything here works on the run catalog and sends no request. A link that points at nothing the run
indexed is reported by the caller; one bad link never fails the run.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, NamedTuple, Optional
from urllib.parse import unquote

from langchain_core.tools import ToolException

from .browser_url import parse_sharepoint_file_url
from .site_pages import https_parts

MAP_VERSION = 1
MAX_MAP_EDGES = 3000
MAX_STORED_PDF_LINKS = 500
MAX_CANDIDATES_PER_DOCUMENT = 100
MAX_RELATED_RESULTS = 100
REPORT_LINK_LABEL_LIMIT = 120
RELATED_DOCS_KEY = "related_docs"
REFERENCED_BY_KEY = "referenced_by"

REASON_NOT_FOUND = "no indexed document matches"
REASON_AMBIGUOUS = "ambiguous"
REASON_SHARING_LINK = "sharing link"
REASON_NOT_A_FILE_URL = "not a file URL"

_SPLIT_LIST_VALUE = re.compile(r"[\r\n;]+")
_HEX_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


@dataclass(frozen=True)
class CatalogEntry:
    """One indexed document as the matcher sees it."""
    item_id: str
    name: str = ""
    url: str = ""
    document_id: str = ""

    @staticmethod
    def from_metadata(metadata: dict[str, Any]) -> Optional["CatalogEntry"]:
        item_id = metadata.get("id")
        if not item_id:
            return None

        def text(key: str) -> str:
            value = metadata.get(key)
            return value.strip() if isinstance(value, str) else ""

        return CatalogEntry(item_id=str(item_id), name=text("Name"), url=text("Link"),
                            document_id=text("document_id"))


def url_key(url: Any) -> Optional[str]:
    """Host and decoded path in lower case: SharePoint paths are not case-sensitive; query and fragment drop."""
    parts = https_parts(url) if isinstance(url, str) else None
    if parts is None:
        return None
    return f"{parts.hostname}{unquote(parts.path).casefold()}"


def page_key(url: Any) -> Optional[str]:
    """`url_key` with no trailing slash: a link to a portal page may end with one that the list value lacks."""
    key = url_key(url)
    return key.rstrip("/") if key else None


def _query_has_sourcedoc(url: str) -> bool:
    parts = https_parts(url)
    return parts is not None and "sourcedoc=" in parts.query.lower()


def _guid_of(url: str) -> Optional[str]:
    """The sourcedoc document id of a viewer URL, in lower case, or None."""
    try:
        parsed = parse_sharepoint_file_url(url)
    except (ToolException, ValueError):
        return None
    return parsed.unique_id.casefold() if parsed.unique_id else None


@dataclass
class Match:
    item_id: Optional[str] = None
    reason: str = ""


@dataclass
class Catalog:
    """Lookup tables over the documents of a run; the first entry wins a duplicated URL."""
    by_url: dict[str, str] = field(default_factory=dict)
    by_guid: dict[str, str] = field(default_factory=dict)
    by_document_id: dict[str, set] = field(default_factory=dict)
    by_name: dict[str, set] = field(default_factory=dict)
    # Portal page addresses, apart from the file addresses of `by_url`, which win over them
    by_page: dict[str, set] = field(default_factory=dict)

    @classmethod
    def build(cls, entries: Iterable[CatalogEntry], page_urls: Optional[dict[str, str]] = None) -> "Catalog":
        """`page_urls` gives the portal page address of a document, by item id."""
        catalog = cls()
        for entry in entries:
            page = page_key((page_urls or {}).get(entry.item_id))
            if page:
                catalog.by_page.setdefault(page, set()).add(entry.item_id)
            if entry.url:
                if _query_has_sourcedoc(entry.url):
                    # Every Office file of a site shares the viewer path, so only its document id tells them apart
                    guid = _guid_of(entry.url)
                    if guid:
                        catalog.by_guid.setdefault(guid, entry.item_id)
                else:
                    key = url_key(entry.url)
                    if key:
                        catalog.by_url.setdefault(key, entry.item_id)
            if _HEX_ID.match(entry.item_id.casefold()):
                catalog.by_guid.setdefault(entry.item_id.casefold(), entry.item_id)
            if entry.document_id:
                catalog.by_document_id.setdefault(entry.document_id.casefold(), set()).add(entry.item_id)
            if entry.name:
                catalog.by_name.setdefault(entry.name.casefold(), set()).add(entry.item_id)
        return catalog

    def match(self, url: Any = "", text: Any = "") -> Match:
        """Match one link: URL, then the document id inside the URL, then a portal page address,
        then `document_id`, then a unique name."""
        url = url.strip() if isinstance(url, str) else ""
        text = text.strip() if isinstance(text, str) else ""
        reason = REASON_NOT_FOUND
        if url:
            key = url_key(url)
            if key in self.by_url:
                return Match(self.by_url[key])
            try:
                parsed = parse_sharepoint_file_url(url)
            except (ToolException, ValueError):
                # urlparse raises ValueError for a URL such as "https://[abc"; one bad link must not stop the join
                reason = REASON_NOT_A_FILE_URL
            else:
                if parsed.is_sharing_link:
                    reason = REASON_SHARING_LINK
                if parsed.unique_id and parsed.unique_id.casefold() in self.by_guid:
                    return Match(self.by_guid[parsed.unique_id.casefold()])
                for path in parsed.server_relative_paths:
                    found = self.by_url.get(f"{parsed.host}{unquote(path).casefold()}")
                    if found:
                        return Match(found)
            pages = self.by_page.get(page_key(url), set())
            if len(pages) == 1:
                return Match(next(iter(pages)))
            if pages:
                # The page stands for several files, so a match by the link text would be a guess
                return Match(None, REASON_AMBIGUOUS)
        for table in (self.by_document_id, self.by_name):
            hits = table.get(text.casefold(), set()) if text else set()
            if len(hits) == 1:
                return Match(next(iter(hits)))
            if len(hits) > 1:
                reason = REASON_AMBIGUOUS
        return Match(None, reason)


def candidates_of(value: Any, limit: int = MAX_CANDIDATES_PER_DOCUMENT) -> list[tuple[str, str]]:
    """The (url, text) candidates of a list field value: one per list entry, or one per line or ';' piece.

    A comma never splits, because a file name can hold one. Another type gives no candidate.
    """
    if isinstance(value, str):
        pieces = _SPLIT_LIST_VALUE.split(value)
    elif isinstance(value, (list, tuple)):
        pieces = [item for item in value if isinstance(item, str)]
    else:
        return []
    found = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        found.append((piece, "") if piece.lower().startswith("https://") else ("", piece))
        if len(found) >= limit:
            break
    return found


def describe_link(url: str, text: str) -> str:
    """The label of a link in the report: its text, else its URL without the query."""
    label = (text or "").strip() or (url or "").split("?", 1)[0].split("#", 1)[0]
    return label[:REPORT_LINK_LABEL_LIMIT]


def build_relations(edges: Iterable[tuple[str, str]]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """(related_docs, referenced_by): the links of each document and the reverse of them; self-links drop."""
    related: dict[str, set] = {}
    referenced: dict[str, set] = {}
    for source, target in edges:
        if not source or not target or source == target:
            continue
        related.setdefault(source, set()).add(target)
        referenced.setdefault(target, set()).add(source)
    return ({key: sorted(values) for key, values in related.items()},
            {key: sorted(values) for key, values in referenced.items()})


def stored_form(ids: Iterable[str]) -> str:
    """The chunk metadata form of a list of ids: joined with '; ', empty for none."""
    return "; ".join(ids)


def parse_stored_form(value: Any) -> list[str]:
    return [piece for piece in (p.strip() for p in value.split(";")) if piece] if isinstance(value, str) else []


def stored_edges(rows: dict[str, dict[str, Any]], map_edges: dict[str, list[str]]
                 ) -> tuple[dict[str, list[str]], bool]:
    """The links of each indexed document as the last run stored them, and whether the map was used.

    A row that has the key (even an empty one) is the source of its own links: the map holds at most
    MAX_MAP_EDGES links, the row all of them. Only a row without the key, as in a store that cannot
    stamp rows, takes its links from the map.
    """
    edges: dict[str, list[str]] = {}
    used_map = False
    for item_id, metadata in rows.items():
        if isinstance(metadata, dict) and RELATED_DOCS_KEY in metadata:
            targets = parse_stored_form(metadata.get(RELATED_DOCS_KEY))
        else:
            targets = list(map_edges.get(item_id, ()))
            used_map = used_map or bool(targets)
        if targets:
            edges[item_id] = targets
    return edges, used_map


def merge_links(current: Iterable[tuple[str, str]], stored: Iterable[tuple[str, str]], run_ids: set,
                full_pages: set, partial_pages: set, indexed_ids: set) -> set[tuple[str, str]]:
    """The links of this run plus the stored links it could not judge; a link whose end has no row drops.

    A stored link whose two ends still have a row stays when its source was not read in this run or is
    a partial page, or when its target is not in the run and its source is not a page read in full:
    a PDF or a list field is matched only against the documents of the run, so such a target is
    unknown, not unlinked. A page read in full resolves every link it holds, so a stored link of it
    that the run did not see is gone. Every other stored link that the run did not see is dropped.
    """
    # A link of the run to a document that ends with no row (an unsupported file, a failed download)
    # is dropped like a stored one, so it is not written again at each run
    merged = {(source, target) for source, target in current
              if source in indexed_ids and target in indexed_ids}
    for source, target in stored:
        if source == target or source not in indexed_ids or target not in indexed_ids:
            continue
        if (source not in run_ids or source in partial_pages
                or (target not in run_ids and source not in full_pages)):
            merged.add((source, target))
    return merged


def encode_map(related: dict[str, list[str]], pdf_links: dict[str, list[tuple[str, str]]]
               ) -> tuple[dict[str, Any], list[str]]:
    """The map as recorded in the run history, and one warning for each cap that cut it.

    A PDF with no link is not kept; the count of PDF links in the warning is the count of links only.
    """
    warnings = []
    total = sum(len(targets) for targets in related.values())
    kept_edges: dict[str, list[str]] = {}
    budget = MAX_MAP_EDGES
    for source in sorted(related):
        if budget <= 0:
            break
        kept_edges[source] = related[source][:budget]
        budget -= len(kept_edges[source])
    capped = total > MAX_MAP_EDGES
    if capped:
        warnings.append(f"The relation map holds the first {MAX_MAP_EDGES} of {total} links; "
                        "the search metadata of each document keeps all of its links")
    stored_links: dict[str, list[list[str]]] = {}
    count = sum(len(links) for links in pdf_links.values())
    budget = MAX_STORED_PDF_LINKS
    for source in sorted(pdf_links):
        # A PDF with no link takes no room in the map: its row records that it was read with none
        # (`related_sections_links`), so the map stays bounded by the link budget, not by the PDF count.
        # A PDF is kept whole or not at all: a cut list would pass for the full one, and the next run
        # would not download the PDF again to find the links the cut dropped
        if not pdf_links[source] or len(pdf_links[source]) > budget:
            continue
        stored_links[source] = [[url, text] for url, text in pdf_links[source]]
        budget -= len(stored_links[source])
    if count > MAX_STORED_PDF_LINKS:
        warnings.append(f"The relation map keeps only the PDFs whose links fit {MAX_STORED_PDF_LINKS} of the "
                        f"{count} links read from PDF sections; the other PDFs are read and indexed again by each run")
    encoded: dict[str, Any] = {"v": MAP_VERSION, "edges": kept_edges, "pdf_links": stored_links}
    if capped:
        # The count tells a reader of the map that links are missing from it
        encoded["capped"] = total
    return encoded, warnings


class DecodedMap(NamedTuple):
    edges: dict[str, list[str]]
    pdf_links: dict[str, list[tuple[str, str]]]
    # the link count when the edge cap cut the map, else 0
    capped: int = 0


def decode_map(raw: Any) -> Optional[DecodedMap]:
    """The edges, PDF links and cut mark of a stored map, or None when the value is no map of this version."""
    if not isinstance(raw, dict) or raw.get("v") != MAP_VERSION:
        return None
    edges_raw, links_raw = raw.get("edges"), raw.get("pdf_links")
    if not isinstance(edges_raw, dict) or not isinstance(links_raw, dict):
        return None
    edges = {str(source): [str(t) for t in targets if isinstance(t, str)]
             for source, targets in edges_raw.items() if isinstance(targets, list)}
    pdf_links: dict[str, list[tuple[str, str]]] = {}
    for source, links in links_raw.items():
        if not isinstance(links, list):
            continue
        pdf_links[str(source)] = [(str(pair[0]), str(pair[1])) for pair in links
                                  if isinstance(pair, (list, tuple)) and len(pair) == 2
                                  and all(isinstance(part, str) for part in pair)]
    capped = raw.get("capped")
    return DecodedMap(edges, pdf_links, capped if isinstance(capped, int) and not isinstance(capped, bool)
                      and capped > 0 else 0)


def related_of(edges: dict[str, list[str]], start: str, depth: int, cap: int = MAX_RELATED_RESULTS
               ) -> tuple[list[tuple[str, int, str]], bool]:
    """The documents linked to `start` within `depth` steps, both directions, each once.

    Returns ((id, depth, direction) ..., truncated). Direction is "related" for a document that
    `start` side links to and "referenced_by" for one that links to it.
    """
    reverse: dict[str, set] = {}
    for source, targets in edges.items():
        for target in targets:
            reverse.setdefault(target, set()).add(source)
    seen = {start}
    found: list[tuple[str, int, str]] = []
    frontier = deque([start])
    for level in range(1, depth + 1):
        next_frontier: deque = deque()
        for node in frontier:
            steps = [(target, "related") for target in sorted(edges.get(node, ()))]
            steps += [(source, "referenced_by") for source in sorted(reverse.get(node, ()))]
            for other, direction in steps:
                if other in seen:
                    continue
                if len(found) >= cap:
                    return found, True
                seen.add(other)
                found.append((other, level, direction))
                next_frontier.append(other)
        frontier = next_frontier
    return found, False
