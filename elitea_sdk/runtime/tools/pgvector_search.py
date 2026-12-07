"""The full-text arm of ``search_documents``: its settings and the merge with the dense arm."""

import math
import re
from collections import OrderedDict
from logging import getLogger
from typing import Any, List, NamedTuple, Optional

from langchain_core.tools import ToolException

logger = getLogger(__name__)

DEFAULT_TEXT_WEIGHT = 0.3
DEFAULT_LANGUAGE = "english"
# A Postgres text search configuration name, without a schema prefix.
LANGUAGE_NAME = re.compile(r"[a-z_]{1,63}")
MAX_TEXT_ROWS = 30


class FullTextSettings(NamedTuple):
    fields: List[str]
    weight: float
    language: Any


def parse_full_text_search(config: Any) -> Optional[FullTextSettings]:
    """Settings of the text arm, or None when it must not run.

    Raises ToolException on a badly shaped config, so the caller learns before any query runs.
    """
    if not config:
        return None
    if not isinstance(config, dict):
        raise ToolException("full_text_search must be a JSON object.")
    if not config.get("enabled"):
        return None
    fields = config.get("fields")
    if not isinstance(fields, list) or not fields or not all(isinstance(name, str) and name for name in fields):
        raise ToolException("full_text_search.fields must be a non-empty list of field names.")
    weight = config.get("weight", DEFAULT_TEXT_WEIGHT)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not -math.inf < weight < math.inf:
        raise ToolException("full_text_search.weight must be a number.")
    if weight <= 0:
        return None
    return FullTextSettings(list(dict.fromkeys(fields)), weight, config.get("language") or DEFAULT_LANGUAGE)


def chunk_key(metadata: dict, fallback: str):
    """The key under which ``search_documents`` keeps one chunk."""
    if "chunk_id" in metadata:
        return f"{metadata.get('id', fallback)}_{metadata['chunk_id']}"
    return metadata.get("id", fallback)


def merge_full_text(wrapper, doc_map: OrderedDict, query: str, settings: FullTextSettings,
                    filter: Optional[dict], search_top: Optional[int]) -> OrderedDict:
    """Add the full-text hits to the dense results and sort them again.

    A hit scores ``1 - distance``, as a dense hit does, plus ``weight * rank / best rank`` for each
    field that matches, so ``cut_off`` keeps its meaning. ``filter`` must be the filter of the dense call.
    A failure of the text arm returns ``doc_map`` unchanged.
    """
    language = str(settings.language).lower()
    if not LANGUAGE_NAME.fullmatch(language):
        return _skipped(doc_map, "invalid language name")
    try:
        if not wrapper.vector_adapter.is_vectorstore_type(wrapper.vectorstore):
            return _skipped(doc_map, "not supported")
        pool = min(MAX_TEXT_ROWS, 3 * (search_top or 10))
        hits = _text_hits(wrapper, query, settings, language, filter, pool)
        return _add_hits(doc_map, hits) if hits else doc_map
    except Exception as error:
        return _skipped(doc_map, type(error).__name__)


def _skipped(doc_map: OrderedDict, reason: str) -> OrderedDict:
    # Only the reason is logged: a database error text carries SQL values.
    logger.warning("Full-text search skipped, dense results only: %s", reason)
    return doc_map


def _text_hits(wrapper, query: str, settings: FullTextSettings, language: str,
               filter: Optional[dict], pool: int) -> dict:
    """Row id -> [document, dense score, text bonus] over all requested fields."""
    embedding = wrapper.vectorstore.embeddings.embed_query(query)
    hits = {}
    for field in settings.fields:
        rows = wrapper.vector_adapter.full_text_search(wrapper, query, embedding, field, language, filter, pool)
        best = max((rank for _, rank, _ in rows), default=0)
        if best <= 0:
            continue
        for document, rank, distance in rows:
            hit = hits.setdefault(document.id, [document, 1 - distance, 0.0])
            hit[2] += settings.weight * rank / best
    return hits


def _add_hits(doc_map: OrderedDict, hits: dict) -> OrderedDict:
    merged = OrderedDict(doc_map)
    key_of_row = {document.id: key for key, (document, _) in doc_map.items() if document.id is not None}
    for row_id, (document, dense_score, bonus) in hits.items():
        if row_id in key_of_row:
            key = key_of_row[row_id]
            kept, score = merged[key]
            merged[key] = (kept, score + bonus)
            continue
        key = chunk_key(document.metadata, row_id)
        if key in merged:
            # Another row of the same chunk already holds this key; keep both.
            key = (key, row_id)
        merged[key] = (document, dense_score + bonus)
    return OrderedDict(sorted(merged.items(), key=lambda item: item[1][1], reverse=True))
