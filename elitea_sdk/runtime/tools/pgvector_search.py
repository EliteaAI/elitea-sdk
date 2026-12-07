"""The full-text arm of ``search_documents``: its settings and the merge with the dense arm."""

import math
import os
import re
import traceback
from collections import OrderedDict
from logging import getLogger
from typing import Any, List, NamedTuple, Optional

from .index_runs_model import _exception_sqlstate

logger = getLogger(__name__)

DEFAULT_TEXT_WEIGHT = 0.3
DEFAULT_LANGUAGE = "english"
# A Postgres text search configuration name, without a schema prefix.
LANGUAGE_NAME = re.compile(r"[a-z_]{1,63}")
MAX_TEXT_ROWS = 30
# Each field is one scan without an index, so a caller must not pick how many run.
MAX_TEXT_FIELDS = 5
MAX_FIELD_NAME_LENGTH = 100


class FullTextSettings(NamedTuple):
    fields: List[str]
    weight: float
    language: Any


def parse_full_text_search(config: Any) -> Optional[FullTextSettings]:
    """Settings of the text arm, or None when it must not run.

    A badly shaped config logs one warning and also gives None: the search itself must not fail.
    ``content`` is another name for ``page_content``.
    """
    if not config:
        return None
    if not isinstance(config, dict):
        return _skipped(None, "invalid settings")
    if not config.get("enabled"):
        return None
    fields = config.get("fields")
    if fields is None:
        fields = ["page_content"]
    if not isinstance(fields, list) or not all(
            isinstance(name, str) and 0 < len(name) <= MAX_FIELD_NAME_LENGTH for name in fields):
        return _skipped(None, "invalid fields")
    fields = list(dict.fromkeys("page_content" if name == "content" else name for name in fields))
    if not 0 < len(fields) <= MAX_TEXT_FIELDS:
        return _skipped(None, "invalid fields")
    weight = config.get("weight")
    if weight is None:
        weight = DEFAULT_TEXT_WEIGHT
    if isinstance(weight, bool) or not isinstance(weight, (int, float, str)):
        return _skipped(None, "invalid weight")
    try:
        weight = float(weight)
    except (ValueError, OverflowError):
        return _skipped(None, "invalid weight")
    if not math.isfinite(weight):
        return _skipped(None, "invalid weight")
    if weight <= 0:
        return None
    return FullTextSettings(fields, weight, config.get("language") or DEFAULT_LANGUAGE)


def chunk_key(metadata: dict, fallback: str):
    """The key under which ``search_documents`` keeps one chunk."""
    if "chunk_id" in metadata:
        return f"{metadata.get('id', fallback)}_{metadata['chunk_id']}"
    return metadata.get("id", fallback)


def merge_full_text(wrapper, doc_map: OrderedDict, query: str, settings: FullTextSettings,
                    filter: Optional[dict], search_top: Optional[int]) -> OrderedDict:
    """Add the full-text hits to the dense results and sort them again.

    A hit scores ``1 - distance``, as a dense hit does, plus ``weight * rank / best rank`` for each
    field that matches. The best keyword row of a field therefore gets the full ``weight``, also when
    it matched only one common word, and can pass ``cut_off`` with a low dense score.
    ``filter`` must be the filter of the dense call. A failure of the text arm returns ``doc_map``
    unchanged.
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
        return _skipped(doc_map, _failure(error))


def _skipped(result: Optional[OrderedDict], reason: str) -> Optional[OrderedDict]:
    # Only the reason is logged: a database error text carries SQL values.
    logger.warning("Full-text search skipped, dense results only: %s", reason)
    return result


def _failure(error: Exception) -> str:
    """The error class and where it failed, with no message text and no values."""
    code = _exception_sqlstate(error)
    if code:
        return f"{type(error).__name__}, database error code {code}"
    frame = traceback.extract_tb(error.__traceback__)[-1]
    # The file name only: the full path shows how the host is laid out.
    return f"{type(error).__name__} at {os.path.basename(frame.filename)}:{frame.lineno}"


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
    """One entry per chunk key, the one with the highest score, best first."""
    merged = OrderedDict(doc_map)
    dense_rows = {document.id: (key, document, score) for key, (document, score) in doc_map.items()
                  if document.id is not None}
    for row_id, (document, dense_score, bonus) in hits.items():
        key, document, dense_score = dense_rows.get(
            row_id, (chunk_key(document.metadata, row_id), document, dense_score))
        score = dense_score + bonus
        if key not in merged or score > merged[key][1]:
            merged[key] = (document, score)
    return OrderedDict(sorted(merged.items(), key=lambda item: item[1][1], reverse=True))
