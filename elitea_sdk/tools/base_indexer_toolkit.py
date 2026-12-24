import contextvars
import copy
import itertools
import json
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
from http import HTTPStatus
from queue import Empty, Full, Queue
from typing import Any, Callable, ClassVar, Optional, Iterable, Iterator, List, Dict, Generator, Set, Tuple, Union
from uuid import uuid4

from langchain_core.callbacks import dispatch_custom_event
from langchain_core.documents import Document
from langchain_core.tools import ToolException

from ..runtime.tool_outcome import ToolErrorClass, classify_tool_error, quota_exhausted, retriable_for
from pydantic import create_model, Field, SecretStr

from . import index_change_check
from .index_params import (
    INDEX_NAME_MAX_LENGTH,
    CheckForChangesParams,
    RemoveIndexParams,
    build_base_search_params,
    build_base_stepback_search_params,
)
from .utils.content_parser import file_extension_by_chunker, process_document_by_type
from .utils.retry import is_server_error_retriable, retry_on_server_error
from .utils.tool_groups import tool_group, with_tool_groups
from .utils.serialization import serialize_tool_result
from .utils.source_info import SOURCE_INFO_KEY, build_source_info
from ..runtime.langchain.document_loaders.constants import (
    image_loaders_map,
    image_loaders_map_converted,
    loaders_allowed_to_override,
)
from ..runtime.langchain.document_loaders.utils import collect_image_description_failures
from ..runtime.tools.vectorstore_base import VectorStoreWrapperBase
from .vector_adapters.VectorStoreAdapter import (
    IDENTITY_STAMP_BATCH_SIZE,
    VectorStoreAdapterFactory,
)
from ..runtime.utils.utils import IndexerKeywords

logger = logging.getLogger(__name__)

REPORT_VERSION = 1
REPORT_ITEMS_SAMPLE_SIZE = 5
REPORT_ERRORS_SAMPLE_SIZE = 5
REPORT_ERROR_MAX_LENGTH = 500
SOURCE_WARNINGS_LIMIT = 10
ERROR_DOC_NAMES_SAMPLE_SIZE = 3
ERROR_DOC_NAMES_MAX_LENGTH = REPORT_ERROR_MAX_LENGTH // 2

DEPENDENT_DOC_META_KEY = "indexer_dependent_doc"
PARSE_SOURCE_META_KEY = "indexer_parse_source"
_STATS_COUNTER_LOCK = threading.Lock()

# SQLAlchemy embeds the failing statement and its bound parameters into every
# exception message. One failing batch of 20 chunks therefore yields a distinct
# multi-KB string per batch, which would otherwise be copied into index_meta, every
# history snapshot, the socket event and the tool result.
_ERROR_DETAIL_TAIL = re.compile(r"\s*(\[SQL:|\[parameters:|\(Background on this error).*", re.DOTALL)
_IMAGE_EXTENSIONS = frozenset(image_loaders_map) | frozenset(image_loaders_map_converted)


def _is_image_file(file_name: Optional[str]) -> bool:
    return bool(file_name) and os.path.splitext(file_name)[1].lower() in _IMAGE_EXTENSIONS


class IndexingStatus(str, Enum):
    """Outcome of an indexing run. Shared by the tool result and the report it carries
    so the two can never disagree about the same run."""
    OK = "ok"
    PARTLY_INDEXED = "partly_indexed"
    ERROR = "error"


INDEX_DATA_TOOL_NAME = "index_data"
INDEXING_STATUS_VALUES = frozenset(status.value for status in IndexingStatus)


def _is_index_run_outcome(tool_name: str, result: Any) -> bool:
    return (
        tool_name == INDEX_DATA_TOOL_NAME
        and isinstance(result, dict)
        and result.get("status") in INDEXING_STATUS_VALUES
        and isinstance(result.get("message"), str)
        and bool(result["message"].strip())
    )


def read_declared_failure(tool_name: str, result: Any) -> Optional[str]:
    if not _is_index_run_outcome(tool_name, result):
        return None
    if result["status"] != IndexingStatus.ERROR.value:
        return None
    return result["message"]


# Kept in step with the UI's RUNNABLE_INDEX_STATUSES.
COMPLETED_INDEX_STATES = frozenset({
    IndexerKeywords.INDEX_META_COMPLETED.value,
    IndexerKeywords.INDEX_META_PARTLY_OK.value,
    IndexerKeywords.INDEX_META_SCHEDULED_REINDEX.value,
})


class ReportKind(str, Enum):
    """Closed set of report categories. Drives icon and color in every renderer,
    so new tracking reasons must map onto one of these rather than extend the set."""
    INDEXED = "indexed"
    SKIPPED = "skipped"
    NOT_INDEXED = "not_indexed"
    FAILED = "failed"


@dataclass
class IndexingStats:
    """
    Tracks statistics during indexing process.
    Used by both CodeIndexerToolkit and NonCodeIndexerToolkit.

    Terminology:
    - total_fetched: All items initially fetched/considered from source
    - items_processed: Items successfully processed and yielded (after filtering)
    - total_skipped: Top-level items that were filtered out or failed entirely
    - dependent_items_skipped: Child/sub-items that failed within a successful parent document
      (e.g., individual images in a Figma file, attachments in a Confluence page)

    Invariant: total_fetched = items_processed + total_skipped
    Note: dependent_items_skipped is NOT included in total_skipped since parent docs succeeded
    """
    # Common counters
    items_processed: int = 0
    total_fetched: int = 0  # All items from source before any filtering
    items_withdrawn: int = 0
    items_counted_by_loader: bool = False

    # For code toolkits (files) - Use sets to deduplicate entries
    files_skipped_whitelist: Set[str] = field(default_factory=set)
    files_skipped_blacklist: Set[str] = field(default_factory=set)
    files_skipped_read_error: Set[str] = field(default_factory=set)
    files_skipped_empty: Set[str] = field(default_factory=set)
    files_unsupported_extension: Set[str] = field(default_factory=set)

    # For non-code toolkits (documents/runtime)
    documents_skipped_error: Set[str] = field(default_factory=set)
    documents_skipped_empty: Set[str] = field(default_factory=set)
    documents_skipped_filtered: Set[str] = field(default_factory=set)
    # Listed by the source as a document, but indexed as an attachment of another one
    documents_skipped_attachment: Set[str] = field(default_factory=set)
    runtime_skipped_extension: Set[str] = field(default_factory=set)
    runtime_skipped_error: Set[str] = field(default_factory=set)

    # Documents already indexed with the same updated_on hash — matched by
    # incremental dedup (clean_index=False) and intentionally not re-indexed.
    # Not a failure: parent is unchanged, so we skip it to save work.
    documents_already_indexed: Set[str] = field(default_factory=set)

    # Indexed documents that a source could not describe with its own metadata (SharePoint
    # library mode: no list item, or several items share the file name). Informational: the
    # documents were indexed, so these never enter total_skipped.
    documents_without_metadata: Set[str] = field(default_factory=set)
    documents_metadata_ambiguous: Set[str] = field(default_factory=set)

    # What a source read besides the listed items (SharePoint site pages), and what it could not
    # read. Informational like the two sets above: neither set enters total_skipped.
    site_pages_read: Set[str] = field(default_factory=set)
    documents_from_site_pages: Set[str] = field(default_factory=set)
    # Links of a document that matched no indexed document: "source: text (reason)". Informational.
    related_links_unmatched: Set[str] = field(default_factory=set)
    # What a source profile found in the portal structure: the area names, the area / sub-area
    # pairs, the documents with an area and the documents without one. Informational: none of
    # these enters total_skipped.
    profile_areas: Set[str] = field(default_factory=set)
    profile_sub_areas: Set[str] = field(default_factory=set)
    profile_documents: Set[str] = field(default_factory=set)
    profile_unassigned: Set[str] = field(default_factory=set)
    source_warnings: List[str] = field(default_factory=list)

    def add_source_warning(self, message: str) -> None:
        """Keep one line for the report; repeats and lines over the cap are dropped."""
        if (message and message not in self.source_warnings
                and len(self.source_warnings) < SOURCE_WARNINGS_LIMIT):
            self.source_warnings.append(message)

    # Dependent/child items that failed within successful parent documents
    # These are tracked separately since the parent document was still indexed
    dependent_items_skipped: Set[str] = field(default_factory=set)

    # Never enter total_skipped: the parent document is what the run counts.
    dependent_items_filtered: Set[str] = field(default_factory=set)
    dependent_items_unsupported: Set[str] = field(default_factory=set)
    dependent_items_empty: Set[str] = field(default_factory=set)
    images_not_described: Set[str] = field(default_factory=set)
    image_description_errors: Dict[str, Dict[str, None]] = field(default_factory=dict)

    @property
    def total_skipped(self) -> int:
        """Top-level items set aside, counted without building the name lists to_dict does."""
        return (
            len(self.files_skipped_whitelist) +
            len(self.files_skipped_blacklist) +
            len(self.files_skipped_read_error) +
            len(self.files_skipped_empty) +
            len(self.files_unsupported_extension) +
            len(self.documents_skipped_error) +
            len(self.documents_skipped_empty) +
            len(self.documents_skipped_filtered) +
            len(self.documents_skipped_attachment) +
            len(self.runtime_skipped_extension) +
            len(self.runtime_skipped_error)
        )

    @property
    def explicitly_failed_documents(self) -> Set[str]:
        return self.files_skipped_read_error | self.runtime_skipped_error

    def to_dict(self) -> Dict:
        """Convert stats to dictionary for reporting."""
        # Calculate counts for each category
        total_skipped = self.total_skipped
        files_skipped_count = (
            len(self.files_skipped_whitelist) +
            len(self.files_skipped_blacklist) +
            len(self.files_skipped_read_error) +
            len(self.files_skipped_empty) +
            len(self.files_unsupported_extension)
        )
        documents_skipped_count = (
            len(self.documents_skipped_error) +
            len(self.documents_skipped_empty) +
            len(self.documents_skipped_filtered) +
            len(self.documents_skipped_attachment)
        )
        runtime_skipped_count = (
            len(self.runtime_skipped_extension) +
            len(self.runtime_skipped_error)
        )
        dependent_items_count = len(self.dependent_items_skipped)

        return {
            "items_processed": self.items_processed,
            "total_fetched": self.total_fetched,
            "total_skipped": total_skipped,
            "files_skipped": {
                "count": files_skipped_count,
                "whitelist_filtered": sorted(self.files_skipped_whitelist),
                "whitelist_filtered_count": len(self.files_skipped_whitelist),
                "blacklist_filtered": sorted(self.files_skipped_blacklist),
                "blacklist_filtered_count": len(self.files_skipped_blacklist),
                "read_error": sorted(self.files_skipped_read_error),
                "read_error_count": len(self.files_skipped_read_error),
                "empty_content": sorted(self.files_skipped_empty),
                "empty_content_count": len(self.files_skipped_empty),
                "unsupported_extension": sorted(self.files_unsupported_extension),
                "unsupported_extension_count": len(self.files_unsupported_extension),
            },
            "documents_skipped": {
                "count": documents_skipped_count,
                "error": sorted(self.documents_skipped_error),
                "error_count": len(self.documents_skipped_error),
                "empty_content": sorted(self.documents_skipped_empty),
                "empty_content_count": len(self.documents_skipped_empty),
                "filtered": sorted(self.documents_skipped_filtered),
                "filtered_count": len(self.documents_skipped_filtered),
                "attachment": sorted(self.documents_skipped_attachment),
                "attachment_count": len(self.documents_skipped_attachment),
            },
            "runtime_skipped": {
                "count": runtime_skipped_count,
                "extension_filtered": sorted(self.runtime_skipped_extension),
                "extension_filtered_count": len(self.runtime_skipped_extension),
                "error": sorted(self.runtime_skipped_error),
                "error_count": len(self.runtime_skipped_error),
            },
            "dependent_items_skipped": {
                "count": dependent_items_count,
                "items": sorted(self.dependent_items_skipped),
            },
            "dependent_items_filtered": {
                "count": len(self.dependent_items_filtered),
                "items": sorted(self.dependent_items_filtered),
            },
            "dependent_items_unsupported": {
                "count": len(self.dependent_items_unsupported),
                "items": sorted(self.dependent_items_unsupported),
            },
            "dependent_items_empty": {
                "count": len(self.dependent_items_empty),
                "items": sorted(self.dependent_items_empty),
            },
            "images_not_described": {
                "count": len(self.images_not_described),
                "items": sorted(self.images_not_described),
            },
            "documents_already_indexed": {
                "count": len(self.documents_already_indexed),
                "items": sorted(self.documents_already_indexed),
            },
            "documents_without_metadata": {
                "count": len(self.documents_without_metadata),
                "items": sorted(self.documents_without_metadata),
            },
            "documents_metadata_ambiguous": {
                "count": len(self.documents_metadata_ambiguous),
                "items": sorted(self.documents_metadata_ambiguous),
            },
        }

    def get_summary(self) -> str:
        """Generate human-readable summary of skipped items."""
        lines = []

        # Count file-related skips (top-level)
        file_skips = (len(self.files_skipped_whitelist) +
                     len(self.files_skipped_blacklist) +
                     len(self.files_skipped_read_error) +
                     len(self.files_skipped_empty) +
                     len(self.files_unsupported_extension))

        # Count document/runtime-related skips (top-level)
        doc_skips = (len(self.documents_skipped_error) +
                    len(self.documents_skipped_empty) +
                    len(self.documents_skipped_filtered) +
                    len(self.documents_skipped_attachment) +
                    len(self.runtime_skipped_extension) +
                    len(self.runtime_skipped_error))

        total_skipped = file_skips + doc_skips
        dependent_skipped = len(self.dependent_items_skipped) + len(self.images_not_described)
        metadata_notes = len(self.documents_without_metadata) + len(self.documents_metadata_ambiguous)

        if total_skipped == 0 and dependent_skipped == 0 and metadata_notes == 0:
            return ""

        if total_skipped > 0:
            lines.append(f"\nSkipped items ({total_skipped} total):")

        # File-related skips (for code toolkits)
        if self.files_skipped_whitelist:
            sorted_whitelist = sorted(self.files_skipped_whitelist)
            lines.append(f"  - Files not in whitelist ({len(sorted_whitelist)}): {', '.join(sorted_whitelist[:5])}")
            if len(sorted_whitelist) > 5:
                lines.append(f"    ... and {len(sorted_whitelist) - 5} more")

        if self.files_skipped_blacklist:
            sorted_blacklist = sorted(self.files_skipped_blacklist)
            lines.append(f"  - Files blacklisted ({len(sorted_blacklist)}): {', '.join(sorted_blacklist[:5])}")
            if len(sorted_blacklist) > 5:
                lines.append(f"    ... and {len(sorted_blacklist) - 5} more")

        if self.files_skipped_read_error:
            sorted_read_error = sorted(self.files_skipped_read_error)
            lines.append(f"  - Files with read errors ({len(sorted_read_error)}): {', '.join(sorted_read_error[:5])}")
            if len(sorted_read_error) > 5:
                lines.append(f"    ... and {len(sorted_read_error) - 5} more")

        if self.files_skipped_empty:
            sorted_empty = sorted(self.files_skipped_empty)
            lines.append(f"  - Files with empty content ({len(sorted_empty)}): {', '.join(sorted_empty[:5])}")
            if len(sorted_empty) > 5:
                lines.append(f"    ... and {len(sorted_empty) - 5} more")

        if self.files_unsupported_extension:
            sorted_unsupported = sorted(self.files_unsupported_extension)
            lines.append(f"  - Files with unsupported extension ({len(sorted_unsupported)}): {', '.join(sorted_unsupported[:5])}")
            if len(sorted_unsupported) > 5:
                lines.append(f"    ... and {len(sorted_unsupported) - 5} more")

        # Document/attachment-related skips (for non-code toolkits)
        if self.documents_skipped_error:
            sorted_doc_error = sorted(self.documents_skipped_error)
            lines.append(f"  - Documents with errors ({len(sorted_doc_error)}): {', '.join(sorted_doc_error[:5])}")
            if len(sorted_doc_error) > 5:
                lines.append(f"    ... and {len(sorted_doc_error) - 5} more")

        if self.documents_skipped_empty:
            sorted_doc_empty = sorted(self.documents_skipped_empty)
            lines.append(f"  - Documents with no indexable content ({len(sorted_doc_empty)}): {', '.join(sorted_doc_empty[:5])}")
            if len(sorted_doc_empty) > 5:
                lines.append(f"    ... and {len(sorted_doc_empty) - 5} more")

        if self.documents_skipped_filtered:
            sorted_doc_filtered = sorted(self.documents_skipped_filtered)
            lines.append(f"  - Documents filtered out ({len(sorted_doc_filtered)}): {', '.join(sorted_doc_filtered[:5])}")
            if len(sorted_doc_filtered) > 5:
                lines.append(f"    ... and {len(sorted_doc_filtered) - 5} more")

        if self.documents_skipped_attachment:
            sorted_doc_attachment = sorted(self.documents_skipped_attachment)
            lines.append(f"  - Handled as attachments of the pages that link them ({len(sorted_doc_attachment)}): {', '.join(sorted_doc_attachment[:5])}")
            if len(sorted_doc_attachment) > 5:
                lines.append(f"    ... and {len(sorted_doc_attachment) - 5} more")

        if self.runtime_skipped_extension:
            sorted_runtime_ext = sorted(self.runtime_skipped_extension)
            lines.append(f"  - Runtime skipped (extension) ({len(sorted_runtime_ext)}): {', '.join(sorted_runtime_ext[:5])}")
            if len(sorted_runtime_ext) > 5:
                lines.append(f"    ... and {len(sorted_runtime_ext) - 5} more")

        if self.runtime_skipped_error:
            sorted_runtime_err = sorted(self.runtime_skipped_error)
            lines.append(f"  - Runtime skipped (errors) ({len(sorted_runtime_err)}): {', '.join(sorted_runtime_err[:5])}")
            if len(sorted_runtime_err) > 5:
                lines.append(f"    ... and {len(sorted_runtime_err) - 5} more")

        # Dependent items (sub-items within successful parent documents)
        if self.dependent_items_skipped:
            sorted_dependent = sorted(self.dependent_items_skipped)
            lines.append(f"\nSkipped sub-items ({len(sorted_dependent)} total, parent docs still indexed):")
            lines.append(f"  - Failed sub-items: {', '.join(sorted_dependent[:5])}")
            if len(sorted_dependent) > 5:
                lines.append(f"    ... and {len(sorted_dependent) - 5} more")

        if self.images_not_described:
            sorted_images = sorted(self.images_not_described)
            lines.append(f"\nImages that could not be described ({len(sorted_images)} total, their documents' text was still indexed):")
            lines.append(f"  - {', '.join(sorted_images[:5])}")
            if len(sorted_images) > 5:
                lines.append(f"    ... and {len(sorted_images) - 5} more")

        # Documents that matched by incremental dedup — not skipped in the failure
        # sense, so tracked in their own section to keep counts unambiguous.
        if self.documents_already_indexed:
            sorted_unchanged = sorted(self.documents_already_indexed)
            lines.append(f"\nAlready indexed, unchanged ({len(sorted_unchanged)}): "
                         f"{', '.join(sorted_unchanged[:5])}")
            if len(sorted_unchanged) > 5:
                lines.append(f"    ... and {len(sorted_unchanged) - 5} more")

        for title, names in (("Indexed with no metadata", self.documents_without_metadata),
                             ("Indexed without metadata, several list items match the file name",
                              self.documents_metadata_ambiguous)):
            if names:
                ordered = sorted(names)
                lines.append(f"\n{title} ({len(ordered)}): {', '.join(ordered[:5])}")
                if len(ordered) > 5:
                    lines.append(f"    ... and {len(ordered) - 5} more")

        return "\n".join(lines)

    def build_report(
        self,
        status: "IndexingStatus",
        indexed_count: int,
        item_labels: Tuple[str, str],
        dependent_labels: Tuple[str, str],
        errors: Optional[List[str]] = None,
        source_info: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Build the canonical indexing report for this run.

        `indexed_count` is documents newly indexed THIS run; unchanged documents are
        reported separately so the breakdown never double-counts them.

        Where a category has groups, its `count` is the sum of those carrying
        `counted: true`; groups marked `counted: false` (unchanged items, and dependent
        items belonging to a parent that is itself counted) are listed for context only.
        The `indexed` category carries its count directly and has no groups.
        """
        categories = {
            kind: {"kind": kind.value, "count": 0, "groups": []}
            for kind in ReportKind
        }
        categories[ReportKind.INDEXED]["count"] = indexed_count

        for kind, reason, label, attributes in _REPORT_GROUP_SPECS:
            items = sorted(set().union(*(getattr(self, attribute) for attribute in attributes)))
            if not items:
                continue
            categories[kind]["groups"].append(_build_report_group(reason, label, items))
            categories[kind]["count"] += len(items)

        # Dependent items belong to a parent that is itself counted, so they carry their
        # own noun and contribute nothing to the category count or to the totals —
        # counting them would make `totals.total` a documents+attachments hybrid.
        dependent_total = 0
        for kind, reason, label, attribute, group_labels in _DEPENDENT_GROUP_SPECS:
            items = sorted(getattr(self, attribute))
            if not items:
                continue
            dependent_total += len(items)
            categories[kind]["groups"].append(
                _build_report_group(
                    reason, label, items, labels=group_labels or dependent_labels,
                    dependent=True, counted=False,
                )
            )

        # Notes on the indexed items (missing source metadata, what site pages added):
        # context for the indexed count, never counted again.
        for reason, label, attribute in _METADATA_NOTE_SPECS:
            items = sorted(getattr(self, attribute))
            if items:
                categories[ReportKind.INDEXED]["groups"].append(
                    _build_report_group(reason, label, items, counted=False))

        # Unchanged items are reported beside the categories, never inside `skipped`:
        # they were not left out of the index, and folding them in would make every
        # consumer subtract them back out.
        unchanged_count = len(self.documents_already_indexed)
        if unchanged_count:
            categories[ReportKind.SKIPPED]["groups"].append(
                _build_report_group(
                    "unchanged",
                    "Already indexed (unchanged)",
                    sorted(self.documents_already_indexed),
                    counted=False,
                )
            )

        totals = {
            "indexed": indexed_count,
            "skipped": categories[ReportKind.SKIPPED]["count"],
            "not_indexed": categories[ReportKind.NOT_INDEXED]["count"],
            "failed": categories[ReportKind.FAILED]["count"],
            "unchanged": unchanged_count,
            "dependent_not_indexed": dependent_total,
        }
        totals["total"] = (
            sum(categories[kind]["count"] for kind in ReportKind) + unchanged_count
        )

        sampled_errors, errors_total = normalize_report_errors(errors)
        report = {
            "version": REPORT_VERSION,
            "status": status.value,
            "item_labels": {"singular": item_labels[0], "plural": item_labels[1]},
            "dependent_labels": {"singular": dependent_labels[0], "plural": dependent_labels[1]},
            "totals": totals,
            "categories": [categories[kind] for kind in ReportKind],
            "errors": sampled_errors,
            "errors_total": errors_total,
        }
        if source_info:
            report[SOURCE_INFO_KEY] = source_info
        # a copy: the run appends its own notes to the report's list
        if self.source_warnings:
            report["warnings"] = list(self.source_warnings)
        return report


_REPORT_GROUP_SPECS: Tuple[Tuple[ReportKind, str, str, Tuple[str, ...]], ...] = (
    (ReportKind.SKIPPED, "filtered", "Excluded by configured filters",
     ("documents_skipped_filtered",)),
    (ReportKind.SKIPPED, "attachment", "Handled as attachments of the pages that link them",
     ("documents_skipped_attachment",)),
    (ReportKind.SKIPPED, "not_in_whitelist", "Not matching the configured include patterns",
     ("files_skipped_whitelist",)),
    (ReportKind.SKIPPED, "blacklisted", "Matching the configured exclude patterns",
     ("files_skipped_blacklist",)),
    (ReportKind.SKIPPED, "empty", "Contained no indexable content",
     ("files_skipped_empty", "documents_skipped_empty")),
    (ReportKind.NOT_INDEXED, "unsupported_format", "Unsupported format",
     ("files_unsupported_extension", "runtime_skipped_extension")),
    (ReportKind.FAILED, "read_error", "Could not be read",
     ("files_skipped_read_error",)),
    (ReportKind.FAILED, "processing_error", "Could not be processed",
     ("documents_skipped_error", "runtime_skipped_error")),
)

_METADATA_NOTE_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("no_metadata", "Indexed with no metadata", "documents_without_metadata"),
    ("ambiguous_metadata", "Indexed without metadata: several list items match the file name",
     "documents_metadata_ambiguous"),
    ("site_pages_read", "Site pages read", "site_pages_read"),
    ("found_through_site_pages", "Documents found through site pages", "documents_from_site_pages"),
    ("related_links_unmatched", "Related links not matched", "related_links_unmatched"),
    ("profile_areas", "Areas found", "profile_areas"),
    ("profile_sub_areas", "Sub-areas found", "profile_sub_areas"),
    ("profile_documents", "Documents with an area", "profile_documents"),
    ("profile_unassigned", "Unassigned documents", "profile_unassigned"),
)

_DEPENDENT_GROUP_SPECS: Tuple[Tuple[ReportKind, str, str, str, Optional[Tuple[str, str]]], ...] = (
    (ReportKind.SKIPPED, "filtered", "Excluded by configured filters",
     "dependent_items_filtered", None),
    (ReportKind.NOT_INDEXED, "unsupported_format", "Unsupported format",
     "dependent_items_unsupported", None),
    (ReportKind.SKIPPED, "empty", "Contained no indexable content",
     "dependent_items_empty", None),
    (ReportKind.FAILED, "processing_error", "Could not be processed",
     "dependent_items_skipped", None),
    (ReportKind.FAILED, "image_description_error", "Could not be described",
     "images_not_described", ("image", "images")),
)

_CATEGORY_RENDERING = {
    ReportKind.INDEXED: ("✓", "indexed"),
    ReportKind.SKIPPED: ("⚠", "skipped"),
    ReportKind.NOT_INDEXED: ("⚠", "not indexed"),
    ReportKind.FAILED: ("✕", "failed"),
}


def _build_report_group(
    reason: str,
    label: str,
    items: List[str],
    labels: Optional[Tuple[str, str]] = None,
    dependent: bool = False,
    counted: bool = True,
) -> Dict[str, Any]:
    group = {
        "reason": reason,
        "label": label,
        "count": len(items),
        "items": items[:REPORT_ITEMS_SAMPLE_SIZE],
    }
    if len(items) > REPORT_ITEMS_SAMPLE_SIZE:
        group["more"] = len(items) - REPORT_ITEMS_SAMPLE_SIZE
    if not counted:
        group["counted"] = False
    if dependent:
        group["dependent"] = True
    if labels:
        group["item_labels"] = {"singular": labels[0], "plural": labels[1]}
    return group


def normalize_report_errors(errors: Optional[List[str]]) -> Tuple[List[str], int]:
    """Strip driver-level detail, deduplicate and cap indexing error messages.

    Returns the sample to carry in the report plus the full distinct count, so every
    downstream copy of the report inherits the same bound.
    """
    distinct: List[str] = []
    for raw in errors or []:
        if not raw:
            continue
        message = _ERROR_DETAIL_TAIL.sub("", str(raw)).strip()
        if not message:
            continue
        if len(message) > REPORT_ERROR_MAX_LENGTH:
            message = message[:REPORT_ERROR_MAX_LENGTH].rstrip() + "…"
        if message not in distinct:
            distinct.append(message)
    return distinct[:REPORT_ERRORS_SAMPLE_SIZE], len(distinct)


def record_grouped_error(result: Dict[str, Any], doc_names: List[str], exc: Exception) -> None:
    root_cause = _ERROR_DETAIL_TAIL.sub("", str(exc)).strip() or str(exc)
    names = result.setdefault("error_groups", {}).setdefault(root_cause, {})
    for doc_name in doc_names:
        names.setdefault(doc_name, None)


def _sample_document_names(names: Dict[str, None]) -> str:
    listed: List[str] = []
    for name in list(names)[:ERROR_DOC_NAMES_SAMPLE_SIZE]:
        candidate = ", ".join(listed + [name])
        if len(candidate) > ERROR_DOC_NAMES_MAX_LENGTH:
            break
        listed.append(name)
    if not listed:
        return ""
    remainder = len(names) - len(listed)
    sampled = ", ".join(listed)
    return f"{sampled} and {remainder} more" if remainder else sampled


def render_grouped_errors(error_groups: Dict[str, Dict[str, None]]) -> List[str]:
    rendered: List[str] = []
    for root_cause, names in (error_groups or {}).items():
        head = _sample_document_names(names)
        if not head:
            rendered.append(root_cause)
            continue
        budget = REPORT_ERROR_MAX_LENGTH - len(head) - len(": ") - len("…")
        if budget < len(root_cause):
            root_cause = root_cause[:budget].rstrip() + "…"
        rendered.append(f"{head}: {root_cause}")
    return rendered


def indexed_rows_of(entry: Dict[str, Any]):
    return zip(entry.get('ids') or [],
               entry.get('commit_hashes') or [],
               entry.get('blob_shas') or [])


def _record_lost_images(toolkit, label: str, failures: List[str], content_kept: bool = True) -> None:
    stats = toolkit.get_indexing_stats() or toolkit._init_indexing_stats()
    if content_kept:
        stats.images_not_described.update(
            f"{label}: lost image {count}" for count in range(1, len(failures) + 1)
        )
    for failure in failures:
        cause = _ERROR_DETAIL_TAIL.sub("", failure).strip() or failure
        stats.image_description_errors.setdefault(cause, {})[label] = None


def _resolve_base_total(base_total) -> Optional[int]:
    return base_total() if callable(base_total) else base_total


def _sample_skipped_payload(skipped: Any, sample_size: int = REPORT_ITEMS_SAMPLE_SIZE) -> Any:
    """Cut every name list in an IndexingStats.to_dict() payload down to a sample.

    The `*_count` fields beside each list stay exact, which is all the totals heuristic
    and the legacy renderers ever read.
    """
    if isinstance(skipped, dict):
        return {key: _sample_skipped_payload(value, sample_size) for key, value in skipped.items()}
    if isinstance(skipped, list):
        return skipped[:sample_size]
    return skipped


def build_error_report(
    error_message: str,
    item_labels: Tuple[str, str],
    dependent_labels: Tuple[str, str],
    stats: Optional[IndexingStats] = None,
    indexed_count: int = 0,
    failure: Optional[BaseException] = None,
    retriable: Optional[bool] = None,
    source_info: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Report for a run that aborted before producing a result.

    Its totals are meaningless (an early failure never fetched anything) and must not
    drive persisted counts — it exists so the history entry renders this run's failure
    instead of silently repeating the previous run's summary.
    """
    report = (stats or IndexingStats()).build_report(
        status=IndexingStatus.ERROR,
        indexed_count=indexed_count,
        item_labels=item_labels,
        dependent_labels=dependent_labels,
        errors=[error_message],
        source_info=source_info,
    )
    if failure is not None:
        report.update(describe_failure_cause(failure))
    if retriable is not None:
        # The classifier describes the error; only the caller knows whether THIS run could
        # make progress on a retry.
        report["retriable"] = retriable
    return report


def describe_failure_cause(failure: BaseException) -> Dict[str, Any]:
    """Publish what kind of failure this was as fields, so nobody has to match substrings
    to learn whether waiting could help. Empty when unclassifiable: no label is safer than
    a wrong one a consumer would branch on.
    """
    error_class = classify_tool_error(failure)
    if error_class is None:
        return {}
    return {
        "error_class": error_class.value,
        "retriable": retriable_for(error_class),
    }


def _pick_noun(count: int, labels: Dict[str, str]) -> str:
    return labels["singular"] if count == 1 else labels["plural"]


def _group_labels(group: Dict[str, Any], default: Dict[str, str]) -> Dict[str, str]:
    return group.get("item_labels") or default


def render_report_text(report: Dict[str, Any]) -> str:
    """Render the report as plain text for the LLM-facing tool message.

    Every line except the headline is deliberately shaped so that it does NOT end in
    `<number> <word>`: an older UI still parses this message with a regex that reformats
    such lines, and only the headline is meant to be reformatted by it.
    """
    totals = report.get("totals", {})
    item_labels = report.get("item_labels") or {"singular": "document", "plural": "documents"}
    status = report.get("status")
    indexed = totals.get("indexed", 0)
    unchanged = totals.get("unchanged", 0)

    up_to_date = is_up_to_date_run(totals)
    if status == IndexingStatus.ERROR.value and indexed == 0:
        lines = [f"Failed to index {item_labels['plural']}."]
    elif status == IndexingStatus.PARTLY_INDEXED.value:
        lines = [f"Partially indexed {indexed} {_pick_noun(indexed, item_labels)}."]
    elif indexed > 0:
        lines = [f"Successfully indexed {indexed} {_pick_noun(indexed, item_labels)}."]
    elif up_to_date:
        lines = [f"Up to date — {unchanged} {_pick_noun(unchanged, item_labels)} unchanged."]
    else:
        lines = ["No new documents to index."]

    source_info = report.get(SOURCE_INFO_KEY)
    if source_info:
        lines.append(_render_source_line(source_info))

    for category in report.get("categories", []):
        lines.extend(_render_category_lines(category, item_labels))

    # Unchanged items are in the store, not left out of it. Reporting them as "skipped"
    # beside a chip that counts them as indexed reads as a contradiction.
    if unchanged and not up_to_date:
        lines.append(
            f"ℹ {unchanged} {_pick_noun(unchanged, item_labels)} already indexed (unchanged)"
        )

    for warning in report.get("warnings") or []:
        lines.append(f"⚠ {warning}")

    errors = report.get("errors") or []
    if errors:
        lines.append("Errors:")
        lines.extend(f"    - {message}" for message in errors)
        hidden_errors = report.get("errors_total", len(errors)) - len(errors)
        if hidden_errors > 0:
            lines.append(f"    ... and {hidden_errors} more distinct errors")

    return "\n".join(lines)


def _render_source_line(source_info: Dict[str, str]) -> str:
    location = source_info.get("location")
    return f'Source: {source_info["type"]} "{location}"' if location else f'Source: {source_info["type"]}'


def is_up_to_date_run(totals: Dict[str, int]) -> bool:
    """A run where nothing changed — the common outcome of a scheduled reindex.

    Such a run must never be described by its zero indexed count; the unchanged count
    is the whole story and every surface says so.
    """
    return (
        totals.get("indexed", 0) == 0
        and totals.get("failed", 0) == 0
        and totals.get("unchanged", 0) > 0
    )


def snapshot_loader_metadata(document: Document) -> Optional[Dict[str, Any]]:
    """Copy of the loader's metadata for a pipeline retry to restart from.

    None when the metadata holds something uncopyable: the retry then keeps the
    mutated-in-place document rather than failing it outright on the snapshot.
    """
    try:
        return copy.deepcopy(document.metadata)
    except Exception as exc:
        logger.warning(f"Could not snapshot document metadata for a pipeline retry: {exc}")
        return None


def _render_category_lines(category: Dict[str, Any], item_labels: Dict[str, str]) -> List[str]:
    kind = ReportKind(category["kind"])
    icon, verb = _CATEGORY_RENDERING[kind]
    # The unchanged group is reported on its own line, not under "skipped".
    groups = [group for group in category.get("groups", []) if group.get("reason") != "unchanged"]
    count = category.get("count", 0)

    if count:
        headline_count, headline_labels = count, item_labels
    else:
        dependent_count = sum(group.get("count", 0) for group in groups if group.get("dependent"))
        if not dependent_count:
            return []
        headline_count = dependent_count
        headline_labels = next(
            _group_labels(group, item_labels) for group in groups if group.get("dependent")
        )

    lines = [f"{icon} {headline_count} {_pick_noun(headline_count, headline_labels)} {verb}"]
    for group in groups:
        labels = _group_labels(group, item_labels)
        group_count = group.get("count", 0)
        items = group.get("items") or []
        suffix = f": {', '.join(items)}" if items else ""
        # Named so its count cannot be read as part of the category total.
        counted = (
            f"{group_count} {_pick_noun(group_count, labels)}"
            if group.get("dependent") else str(group_count)
        )
        lines.append(f"    - {group['label']} ({counted}){suffix}")
        if group.get("more"):
            lines.append(f"      ... and {group['more']} more {labels['plural']}")
    return lines


DEFAULT_CUT_OFF = 0.1
# The keys the SDK owns on the index_meta row. Everything else — task_id,
# conversation_id, index_configuration, task_disconnected_timeout_sec — belongs to the
# platform, and a full-row rewrite from a stale snapshot reverted it.
# index_meta_init also writes index_configuration, only at the start of a run that the platform did not dispatch.
SDK_OWNED_META_KEYS = (
    "indexed_chunks", "updated", "state", "updated_on",
    "error", "report", "skipped", "total", "indexed", "history",
    "last_run_scope", "unindexed_items", "relation_map", "site_profile_tree",
)
# Describe the latest successful run only. The row keeps no copy in a history entry
# built from it; the one entry of the last successful run gets them in index_meta_update,
# and every older entry loses them, so the history holds one copy of each.
LATEST_RUN_META_KEYS = ("last_run_scope", "unindexed_items", "relation_map", "site_profile_tree")
# The keys a toolkit hands over in the `run_facts` dict of index_meta_update. The three
# other latest-run keys have their own parameters.
RUN_FACT_META_KEYS = ("site_profile_tree",)
# The history is copied into each indexes-list read, so the one stored copy stays small:
# about 100 bytes an entry, 200 KB at the cap. The relation map is the other large copy: its
# caps (3000 edges, 500 PDF links, and no entry for a PDF without a link) hold it to about 550 KB
# with ASCII link text and about 820 KB with non-ASCII link text. Beyond the cap a skipped file shows as
# "added" in the change check; raise it when a real index records more skipped files.
MAX_UNINDEXED_ITEMS = 2_000
# Mirrors the core-side vault default for `task_disconnected_timeout_sec`; used
# only when the meta row never carried the key (agent-invoked fresh runs).
TASK_DISCONNECTED_TIMEOUT_DEFAULT = 7200.0
INDEX_RUN_HEARTBEAT_INTERVAL = 60.0
# All id-less documents normalize to this shared key; sharing one key would
# mutually damage-mark and mis-attribute supersedes across unrelated documents,
# so they stay insert-only — never staged, never damage-attributed.
IDLESS_STAGING_KEY = "None"


def stored_metadata_form(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Metadata as `add_documents` will store it, minus the run id it stamps.

    The coercions mirror llm_processor.add_documents, which flattens lists and dicts in
    place on its way to add_texts. Predicting the stored form is what lets a candidate
    chunk be compared against a row that was written by an earlier process.
    """
    stored = {}
    for key, value in metadata.items():
        if key == IndexerKeywords.RUN_ID.value:
            continue
        if isinstance(value, list):
            stored[key] = "; ".join(str(item) for item in value)
        elif isinstance(value, dict):
            stored[key] = json.dumps(value)
        else:
            stored[key] = value
    return stored


def chunk_digest(text_digest: str, metadata: Dict[str, Any]) -> bytes:
    payload = json.dumps(stored_metadata_form(metadata), sort_keys=True, default=str)
    return sha256(f"{text_digest}\0{payload}".encode("utf-8")).digest()


def candidate_chunk_digest(document: Document) -> bytes:
    text_digest = sha256((document.page_content or "").encode("utf-8")).hexdigest()
    return chunk_digest(text_digest, document.metadata)


retry_like_add_documents = retry_on_server_error(
    max_attempts=5, wait_seconds=(15, 30, 60, 120), log=logger
)


@retry_like_add_documents
def embed_probe_texts(embeddings, texts: List[str]) -> List[List[float]]:
    return embeddings.embed_documents(texts)


def probe_failure_can_clear(failure: BaseException) -> bool:
    return (is_server_error_retriable(failure)
            or getattr(failure, "status_code", None) == HTTPStatus.REQUEST_TIMEOUT
            or classify_tool_error(failure) is ToolErrorClass.INFRASTRUCTURE)


def vectors_agree(stored: List[float], current: List[float], tolerance: float) -> bool:
    if len(stored) != len(current):
        return False
    scale = max(math.hypot(*stored), math.hypot(*current))
    return scale > 0 and math.dist(stored, current) <= tolerance * scale


class AdoptionProbeUnavailable(ToolException):
    pass


class IndexRunRefusedError(ToolException):
    """Refusal to start an indexing run while another one owns the index.

    Must never flow through the generic index_data failure handling: the shared
    meta row and the failed-state event both belong to the run that IS live.
    """


@dataclass
class _IndexRunState:
    """Per-run coordination state; recreated at every index_data entry so a
    reused wrapper can never inherit another run's latch or staging maps."""
    run_id: str
    clean_index: bool = False
    finalized: bool = False
    meta_id: Optional[str] = None
    disconnected_timeout: float = TASK_DISCONNECTED_TIMEOUT_DEFAULT
    loader_attested: bool = False
    staged_removal_ids: Dict[str, Set[str]] = field(default_factory=dict)
    pending_chunk_counts: Dict[str, int] = field(default_factory=dict)
    recorded_row_pks: Dict[str, List[str]] = field(default_factory=dict)
    parse_source_ids: Iterator[int] = field(default_factory=itertools.count)
    parse_source_row_pks: Dict[int, List[str]] = field(default_factory=dict)
    discarded_parse_sources: Set[int] = field(default_factory=set)
    damaged_keys: Set[str] = field(default_factory=set)
    pipeline_failed_keys: Set[str] = field(default_factory=set)
    doc_names: Dict[str, str] = field(default_factory=dict)
    counted_doc_keys: Set[str] = field(default_factory=set)
    explicitly_failed_keys: Set[str] = field(default_factory=set)
    seen_keys: Set[str] = field(default_factory=set)
    preskipped_keys: Set[str] = field(default_factory=set)
    source_info: Dict[str, str] = field(default_factory=dict)
    source_target: Dict[str, str] = field(default_factory=dict)
    source_restamp_ids: List[str] = field(default_factory=list)
    unchanged_skip_enabled: bool = False
    indexed_data: Optional[Dict[str, Dict[str, Any]]] = None
    identity_backfill: Dict[str, str] = field(default_factory=dict)
    identity_backfill_visited_keys: Set[str] = field(default_factory=set)
    adopted_from_run_id: Optional[str] = None
    adopted_chunk_count: int = 0
    adoptable_chunks: Dict[str, List[str]] = field(default_factory=dict)
    adopted_row_pks: Set[str] = field(default_factory=set)
    reused_row_pks: Set[str] = field(default_factory=set)
    resumable_files: Dict[str, tuple] = field(default_factory=dict)
    resumed_files: Set[str] = field(default_factory=set)
    resumed_chunk_count: int = 0
    orphan_candidate_ids: List[str] = field(default_factory=list)
    orphan_candidate_doc_count: int = 0
    heartbeat_stop: Optional[threading.Event] = None
    heartbeat_thread: Optional[threading.Thread] = None
    # Read by the heartbeat thread; written only from the main thread, which is
    # where _consume_pipeline_output and every _flush_chunk run even on the
    # parallel path (the executor wraps the pipeline, not the flush).
    chunks_written: int = 0
    # Scope of the last successful run, read from the meta row at run start; None
    # when the row has none (an index built before the scope was recorded).
    last_run_scope: dict[str, Any] | None = None
    meta_existed: bool = False
    # Scope of this run, written to the meta row only when the run succeeds.
    run_scope: dict[str, Any] | None = None
    # Base documents the loader yielded that ended with no row: {key: marker}.
    unindexed_items: dict[str, str] = field(default_factory=dict)


_ACTIVE_INDEXING_STATS: "contextvars.ContextVar[Optional[IndexingStats]]" = contextvars.ContextVar(
    "elitea_active_indexing_stats", default=None
)

_LOADER_PREFETCH_SENTINEL = object()
_LOADER_PREFETCH_STOP_CHECK_INTERVAL_SECONDS = 0.5
_LOADER_PREFETCH_JOIN_TIMEOUT_SECONDS = 5.0


class _LoaderPrefetch:
    """Drives a base-document loader on one producer thread so the fetch overlaps the embed."""

    def __init__(self, documents, depth: int, run_label: str, run_stats=None):
        self._source = iter(documents)
        self._run_stats = run_stats
        self._queue: "Queue[Any]" = Queue(maxsize=max(1, depth))
        self._stop = threading.Event()
        self._error: Optional[BaseException] = None
        self._head: List[Any] = []
        self._produced = 0
        self._exhausted = False
        self._caller_context = contextvars.copy_context()
        self._thread = threading.Thread(
            target=self._caller_context.run,
            args=(self._produce,),
            name=f"index-loader-{run_label}",
            daemon=True,
        )

    def __enter__(self) -> "_LoaderPrefetch":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def _next_item(self):
        while True:
            try:
                return self._queue.get(timeout=_LOADER_PREFETCH_STOP_CHECK_INTERVAL_SECONDS)
            except Empty:
                if not self._thread.is_alive():
                    try:
                        return self._queue.get_nowait()
                    except Empty:
                        return _LOADER_PREFETCH_SENTINEL

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=_LOADER_PREFETCH_STOP_CHECK_INTERVAL_SECONDS)
                return True
            except Full:
                continue
        return False

    def _produce(self):
        if self._run_stats is not None:
            _ACTIVE_INDEXING_STATS.set(self._run_stats)
        try:
            for document in self._source:
                if not self._put(document):
                    return
                self._produced += 1
        except BaseException as exc:
            self._error = exc
        finally:
            self._put(_LOADER_PREFETCH_SENTINEL)

    def has_documents(self) -> bool:
        """Block for the first document, re-raising a loader that died producing it."""
        if self._head:
            return True
        if self._exhausted:
            return False
        item = self._next_item()
        if item is _LOADER_PREFETCH_SENTINEL:
            self._exhausted = True
            self._reraise()
            return False
        self._head.append(item)
        return True

    def documents(self) -> Generator[Any, None, None]:
        if self._head:
            yield self._head.pop()
        while not self._exhausted:
            item = self._next_item()
            if item is _LOADER_PREFETCH_SENTINEL:
                self._exhausted = True
                break
            yield item
        self._reraise()

    def total(self) -> Optional[int]:
        return self._produced if self._exhausted else None

    @property
    def produced_count(self) -> int:
        return self._produced

    def _reraise(self):
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    def close(self):
        self._stop.set()
        self._thread.join(timeout=_LOADER_PREFETCH_JOIN_TIMEOUT_SECONDS)
        if self._thread.is_alive():
            logger.warning(
                f"Base-document loader thread did not stop within "
                f"{_LOADER_PREFETCH_JOIN_TIMEOUT_SECONDS}s; leaving it to the daemon exit."
            )


class IndexTools(str, Enum):
    """Enum for index-related tool names."""
    INDEX_DATA = "index_data"
    SEARCH_INDEX = "search_index"
    STEPBACK_SEARCH_INDEX = "stepback_search_index"
    STEPBACK_SUMMARY_INDEX = "stepback_summary_index"
    REMOVE_INDEX = "remove_index"
    LIST_INDEXES = "list_indexes"
    CHECK_FOR_CHANGES = "check_for_changes"

BaseSearchParams = build_base_search_params(
    cut_off_default=DEFAULT_CUT_OFF, include_output_fields=True
)
BaseStepbackSearchParams = build_base_stepback_search_params(cut_off_default=DEFAULT_CUT_OFF)


class BaseIndexerToolkit(VectorStoreWrapperBase):
    """Base class for tool API wrappers that support vector store functionality."""

    doctype: str = "document"

    # Travel inside the report so no consumer holds a toolkit-to-noun mapping.
    index_item_labels: ClassVar[Tuple[str, str]] = ("document", "documents")
    index_dependent_labels: ClassVar[Tuple[str, str]] = ("attachment", "attachments")
    index_source_type: ClassVar[str] = ""

    # When true the document count comes from the stats, not from the chunk count.
    loader_yields_chunks: ClassVar[bool] = False

    loader_prefetch_depth: ClassVar[int] = 64

    loader_skips_unchanged_by_identity: ClassVar[bool] = False

    # Orphan deletion (removing docs absent from the source) is the sole delete
    # built on absence evidence, so it only ever runs for toolkits that positively
    # attest their paging loop ran to its natural end — generator exhaustion is
    # NOT attestation, and a mid-paging 429 returning a short page set would
    # otherwise mass-delete the difference under a green banner. Opt in only
    # after a reviewed paging-loop audit.
    loader_attests_completion: ClassVar[bool] = False

    adoption_enabled: ClassVar[bool] = True

    adoption_max_chunks: ClassVar[int] = 200_000

    adoption_probe_max_relative_distance: ClassVar[float] = 0.1
    adoption_probe_rows: ClassVar[int] = 3

    # Adoption re-stamps every row in one statement under the index meta lock, which Stop,
    # discard, cancel and promote all contend for. Measured: 10.2s at 500k rows, 26s at 1M,
    # minutes beyond. Past this the generation is discarded instead, which loses it — both
    # outcomes are bad, and this is where blocking the index becomes the worse one.
    adoption_restamp_max_chunks: ClassVar[int] = 500_000

    connection_string: Optional[SecretStr] = None
    collection_name: Optional[str] = None
    elitea: Any = None # Elitea client, if available

    def __init__(self, **kwargs):
        conn = kwargs.get('connection_string', None)
        connection_string = conn.get_secret_value() if isinstance(conn, SecretStr) else conn
        collection_name = kwargs.get('collection_schema')
        
        if 'vectorstore_type' not in kwargs:
            kwargs['vectorstore_type'] = 'PGVector'
        vectorstore_type = kwargs.get('vectorstore_type')
        if connection_string:
            # Initialize vectorstore params only if connection string is provided
            kwargs['vectorstore_params'] = VectorStoreAdapterFactory.create_adapter(vectorstore_type).get_vectorstore_params(collection_name, connection_string)
        super().__init__(**kwargs)

    def _index_tool_params(self, **kwargs) -> dict[str, tuple[type, Field]]:
        """
        Returns a list of fields for index_data args schema.
        NOTE: override this method in subclasses to provide specific parameters for certain toolkit.
        """
        return {}

    def _has_collections(self) -> bool:
        """
        Safely check if there are any indexed collections for this toolkit.

        Returns:
            bool: True if collections exist, False otherwise.
        """
        try:
            self._ensure_vectorstore_initialized()
            collections = self.vector_adapter.list_collections(self)
            return bool(collections and len(collections) > 0)
        except Exception as e:
            logger.debug(f"Could not check collections (vectorstore may not be configured): {e}")
            return False

    def _remove_metadata_keys(self) -> List[str]:
        """ Returns a list of metadata keys to be removed from documents before indexing.
        Override this method in subclasses to provide specific keys to remove."""
        return [IndexerKeywords.CONTENT_IN_BYTES.value, IndexerKeywords.CONTENT_FILE_NAME.value,
                DEPENDENT_DOC_META_KEY]

    def _base_loader(self, **kwargs) -> Generator[Document, None, None]:
        """ Loads documents from a source, processes them,
        and returns a list of Document objects with base metadata: id and created_on."""
        yield from ()

    def get_indexing_stats(self) -> Optional[IndexingStats]:
        """The statistics of the run owning this thread, else the wrapper's current run.

        A thread the loader spawns for itself has no context of its own, so it silently
        falls back to the wrapper's current run -- possibly a later one -- and must do
        I/O only.
        """
        return _ACTIVE_INDEXING_STATS.get(None) or getattr(self, '_indexing_stats', None)

    def get_indexing_stats_summary(self) -> str:
        """Get a human-readable summary of skipped items."""
        stats = self.get_indexing_stats()
        return stats.get_summary() if stats else ""

    def _init_indexing_stats(self) -> IndexingStats:
        stats = IndexingStats()
        self._indexing_stats = stats
        if _ACTIVE_INDEXING_STATS.get(None) is not None:
            _ACTIVE_INDEXING_STATS.set(stats)
        return stats

    def _track_document_unchanged(self, doc_identifier: str):
        """Kept apart from documents_skipped_* so the report can tell "nothing to do"
        from "something went wrong". Lives on the base because _reduce_duplicates does:
        code toolkits skip unchanged documents through that same path.
        """
        stats = self.get_indexing_stats() or self._init_indexing_stats()
        stats.documents_already_indexed.add(doc_identifier)

    def _track_document_failed(self, doc_name: str, base_doc: Optional[Document] = None):
        self._withdraw_document(doc_name, base_doc, 'documents_skipped_error')

    def _track_document_empty(self, doc_name: str, base_doc: Optional[Document] = None):
        stats = self.get_indexing_stats() or self._init_indexing_stats()
        if doc_name in stats.documents_skipped_error | stats.explicitly_failed_documents:
            return
        self._withdraw_document(doc_name, base_doc, 'documents_skipped_empty')

    def _note_unindexed_item(self, base_doc: Document):
        """Remember a base document that ended with no row, so the change check does not call it new."""
        run = getattr(self, '_index_run', None)
        if run is None or not self._has_source_listing():
            return
        key = self.key_fn(base_doc)
        if key is None or str(key) == IDLESS_STAGING_KEY:
            return
        if str(key) in run.pipeline_failed_keys or str(key) in run.explicitly_failed_keys:
            # A failed item is not a deliberate skip: it must show as new until a run indexes it.
            return
        run.unindexed_items[str(key)] = self._document_marker(base_doc)

    def _unindexed_items_to_record(self) -> dict[str, str]:
        run = self._index_run
        # A key that failed after it was noted (a repeated key, a late flush failure) is not a skip.
        failed = run.pipeline_failed_keys | run.explicitly_failed_keys
        items = {key: marker for key, marker in run.unindexed_items.items() if key not in failed}
        if len(items) > MAX_UNINDEXED_ITEMS:
            logger.warning("Skipped items of the run exceed the record cap; the extra ones are not recorded.")
            return dict(itertools.islice(items.items(), MAX_UNINDEXED_ITEMS))
        return dict(items)

    def _relation_map_to_record(self) -> dict[str, Any] | None:
        """The relation map of this run for the meta row; None for a toolkit that builds none."""
        return None

    def _run_facts_to_record(self) -> dict[str, Any] | None:
        """Other facts of this run for the meta row, `{key: value}`; None for a toolkit with none."""
        return None

    def _track_document_left_empty_by_error(self, document: Document):
        if document.page_content or document.metadata.get(IndexerKeywords.CONTENT_IN_BYTES.value):
            return
        doc_name = self._extract_doc_name(document.metadata)
        self._track_explicit_base_failure(document, doc_name, 'runtime_skipped_error')
        run = getattr(self, '_index_run', None)
        failed_key = str(self.key_fn(document))
        if run is not None and failed_key != IDLESS_STAGING_KEY:
            run.pipeline_failed_keys.add(failed_key)
            run.doc_names.setdefault(failed_key, doc_name)

    def _open_parse_source(self) -> Optional[int]:
        run = getattr(self, '_index_run', None)
        return None if run is None else next(run.parse_source_ids)

    def _discard_parse_sources(self, parse_sources: Iterable[Optional[int]]):
        run = getattr(self, '_index_run', None)
        if run is not None:
            run.discarded_parse_sources.update(source for source in parse_sources if source is not None)

    def _is_parse_source_discarded(self, parse_source: Optional[int]) -> bool:
        run = getattr(self, '_index_run', None)
        return run is not None and parse_source in run.discarded_parse_sources

    def _withdraw_document(self, doc_name: str, base_doc: Optional[Document], skip_set_name: str):
        stats = self.get_indexing_stats() or self._init_indexing_stats()
        if base_doc is not None and self._is_base_doc_tracked_as_skipped(base_doc):
            return
        skip_set = getattr(stats, skip_set_name)
        with _STATS_COUNTER_LOCK:
            if doc_name in skip_set:
                return
            skip_set.add(doc_name)
            stats.items_withdrawn += 1
            stats.items_processed = max(stats.items_processed - 1, 0)

    def _track_dependent_parse_failure(self, item_name: str, reason: str):
        if hasattr(self, '_track_skipped_attachment'):
            self._track_skipped_attachment(item_name, reason=reason)

    def _track_base_parse_failure(self, doc_name: str, skip_set_name: str):
        doc_name = str(doc_name)
        stats = self.get_indexing_stats() or self._init_indexing_stats()
        skip_set = getattr(stats, skip_set_name)
        with _STATS_COUNTER_LOCK:
            if doc_name in skip_set:
                return
            skip_set.add(doc_name)
            stats.items_withdrawn += 1
            stats.items_processed = max(stats.items_processed - 1, 0)

    def _track_download_failure(self, base_doc: Document):
        self._track_explicit_base_failure(
            base_doc, self._extract_doc_name(base_doc.metadata), 'files_skipped_read_error')

    def _track_explicit_base_failure(self, base_doc: Document, doc_name: str, skip_set_name: str):
        self._track_base_parse_failure(doc_name, skip_set_name)
        run = getattr(self, '_index_run', None)
        failed_key = str(self.key_fn(base_doc))
        if run is not None and failed_key != IDLESS_STAGING_KEY:
            run.explicitly_failed_keys.add(failed_key)

    _LOST_IMAGE_LOCATION_KEYS: ClassVar[Tuple[str, ...]] = ('file_path', 'path', 'key', 'id')

    @classmethod
    def _lost_image_label(cls, metadata: dict, source_name: str, dependent: bool) -> str:
        meta_lower = {str(key).lower(): value for key, value in metadata.items()}
        if dependent:
            location = meta_lower.get(IndexerKeywords.PARENT.value)
            return f"{source_name} (in {location})" if location not in (None, '', -1) else source_name
        location = next((str(meta_lower[key]) for key in cls._LOST_IMAGE_LOCATION_KEYS if meta_lower.get(key)), None)
        return f"{source_name} ({location})" if location and location != source_name else source_name

    def _parse_tracking_lost_images(self, label: str, parse: Callable[[], Any],
                                    standalone_image: bool = False) -> List[Document]:
        with collect_image_description_failures() as failures:
            chunks = list(parse())
        if failures and (chunks or standalone_image):
            _record_lost_images(self, label, failures, content_kept=bool(chunks))
        return chunks

    def _stream_tracking_lost_images(self, label: str, parse: Callable[[], Any],
                                     standalone_image: bool = False) -> Generator[Document, None, None]:
        produced = False
        parse_source = None
        with collect_image_description_failures() as failures:
            for chunk in parse():
                produced = True
                parse_source = chunk.metadata.get(PARSE_SOURCE_META_KEY)
                yield chunk
        if failures and (produced or standalone_image) and not self._is_parse_source_discarded(parse_source):
            _record_lost_images(self, label, failures, content_kept=produced)

    def _render_image_description_errors(self) -> List[str]:
        stats = self.get_indexing_stats()
        if not stats or not stats.image_description_errors:
            return []
        model = getattr(self.llm, 'model_name', None) or getattr(self.llm, 'model', None)
        describer = f"Model '{model}'" if isinstance(model, str) and model else "The model"
        return render_grouped_errors({
            f"{describer} could not describe images: {cause}": documents
            for cause, documents in stats.image_description_errors.items()
        })

    def _track_document_damaged(self, doc_name: str):
        stats = self.get_indexing_stats() or self._init_indexing_stats()
        stats.documents_skipped_error.add(doc_name)

    def _stamp_loader_stats(self, documents_count: int):
        """Record what the loader produced, for toolkits that don't track it themselves.

        Called once the loader generator has been exhausted, so every skip it recorded is
        already in the stats. Loaders that count differently — the code indexer yields
        chunks, some non-code loaders emit several documents per source item — have
        already stamped their own numbers, and those win.
        """
        stats = self.get_indexing_stats()
        if stats is None:
            return
        loader_counts_in_its_own_unit = (
            self.loader_yields_chunks or stats.items_counted_by_loader or stats.items_processed
        )
        if not loader_counts_in_its_own_unit:
            stats.items_processed = max(documents_count - stats.items_withdrawn, 0)
        # Counting only yielded documents would break the documented invariant as soon as
        # a loader skips items before yielding: the chip would read "179 / 179" next to a
        # report listing twelve skips.
        stats.total_fetched = stats.total_fetched or (
            stats.items_processed + stats.total_skipped
        )

    def _process_document(self, base_document: Document) -> Generator[Document, None, None]:
        """ Process an existing base document to extract relevant metadata for full document preparation.
        Used for late processing of documents after we ensure that the document has to be indexed to avoid
        time-consuming operations for documents which might be useless.

        Args:
            document (Document): The base document to process.

        Returns:
            Document: The processed document with metadata."""
        yield from ()

    @tool_group('write')
    def index_data(self, **kwargs):
        index_name = kwargs.get("index_name")
        # Reject empty/None index_name early — otherwise it gets formatted into the
        # index_meta document's page_content as the literal string "index_meta_None",
        # poisoning the collection with unattached meta rows.
        if not index_name or not str(index_name).strip():
            raise ToolException(
                "index_data requires a non-empty 'index_name' (the collection suffix)."
            )
        clean_index = kwargs.get("clean_index")
        chunking_tool = kwargs.get("chunking_tool")
        chunking_config = kwargs.get("chunking_config")

        # Store the interval in a private dict to avoid Pydantic field errors
        if not hasattr(self, "_index_meta_config"):
            self._index_meta_config: Dict[str, Any] = {}

        # Optional initiator hint (e.g. 'schedule', 'user', 'llm') — used by
        # index_meta_update to promote a successful completion to
        # 'scheduled_reindex' when the run came from the platform scheduler.
        initiator_hint = kwargs.get("_initiator")
        if initiator_hint:
            self._index_meta_config["initiator"] = initiator_hint
        else:
            self._index_meta_config.pop("initiator", None)

        self._index_run = _IndexRunState(run_id=uuid4().hex[:12], clean_index=bool(clean_index),
                                         source_info=build_source_info(self.index_source_type))

        result = {"count": 0, "failed_count": 0, "docs_count": 0, "failed_docs": 0}
        #
        try:
            self._ensure_vectorstore_initialized()
            staging = getattr(self.vector_adapter, "supports_run_staging", False)
            if clean_index and not staging:
                self._clean_index(index_name)
            #
            self.index_meta_init(index_name, kwargs)
            if staging:
                self._start_run_heartbeat(index_name)
            self._load_adopted_chunk_digests()
            self._emit_index_event(index_name)
            #
            self._log_tool_event(f"Indexing data into collection with suffix '{index_name}'. It can take some time...")
            self._log_tool_event(f"Loading the documents to index...{kwargs}")
            # A second index_data call on the same wrapper would otherwise accumulate
            # the previous run's counts into this run's report.
            self._indexing_stats = IndexingStats()
            empty_loader = False
            # The heartbeat outlives the document loop so the phases between it and the
            # terminal write keep reporting. It does NOT cover promote itself: promote
            # takes the meta row and the run row FOR UPDATE before its delete loop, and
            # both heartbeat statements target exactly those rows, so the tick blocks
            # until promote commits — parking one pooled connection for its duration.
            # Freshness ACROSS promote comes from the committed stamp taken before it,
            # and is worth one horizon. Stopped in the finally below.
            self._index_run.unchanged_skip_enabled = (
                self.loader_skips_unchanged_by_identity
                and not (staging and self._index_run.clean_index)
            )
            stream = _LoaderPrefetch(self._base_loader(**kwargs),
                                     self.loader_prefetch_depth,
                                     self._index_run.run_id,
                                     run_stats=self.get_indexing_stats())
            try:
                with stream:
                    # A loader that soft-fails to zero documents over a previously
                    # built index must never publish or rewrite counts.
                    empty_loader = (not stream.has_documents()
                                    and not self._index_run.preskipped_keys
                                    and not self._loader_confirmed_empty_source()
                                    and self._has_previous_index_run())
                    if not empty_loader:
                        self._log_tool_event(f"Base documents are streaming in. "
                                             f"Search for possible document duplicates and remove them from the indexing list...")
                        reuse_fetched_corpus = ({"indexed_data": self._index_run.indexed_data}
                                                if self._index_run.indexed_data is not None else {})
                        documents = self._reduce_duplicates(stream.documents(), index_name,
                                                            **reuse_fetched_corpus)
                        self._log_tool_event(f"Duplicates were removed. "
                                             f"Processing documents to collect dependencies and prepare them for indexing...")
                        self._save_index_generator(documents, stream.total, chunking_tool, chunking_config, index_name=index_name, result=result)
            finally:
                self._stamp_loader_stats(stream.produced_count)
                self._index_run.indexed_data = None
            if empty_loader:
                return self._finalize_empty_loader_run(index_name)
            #
            result["count"] += self._index_run.resumed_chunk_count
            chunks_count = result["count"]
            failed_chunks_count = result.get("failed_count", 0)
            succeeded_chunks_count = chunks_count - failed_chunks_count
            docs_count = result.get("docs_count", 0)
            errors = (render_grouped_errors(result.get("error_groups"))
                      + self._render_image_description_errors()
                      + result.get("errors", []))

            run = self._index_run
            damaged_doc_keys = (run.damaged_keys | run.pipeline_failed_keys) if staging else set()
            flush_damaged_keys = (run.damaged_keys - run.pipeline_failed_keys) if staging else set()
            for flush_damaged_key in flush_damaged_keys:
                self._track_document_damaged(run.doc_names.get(flush_damaged_key, flush_damaged_key))

            stats = self.get_indexing_stats()
            skipped_data = stats.to_dict() if stats else None

            # Unchanged docs are yielded but never re-indexed, so they come off the
            # processed count.
            unchanged_count = (
                skipped_data.get("documents_already_indexed", {}).get("count", 0)
                if skipped_data else 0
            )
            effective_processed = (
                (skipped_data.get("items_processed", 0) - unchanged_count)
                if skipped_data else 0
            )
            if self.loader_yields_chunks and effective_processed > 0:
                docs_count = effective_processed

            if flush_damaged_keys:
                # Counted on buffer append, before any flush outcome — keeping
                # them would render the damaged docs as retained content.
                docs_count = max(docs_count - len(run.counted_doc_keys & flush_damaged_keys), 0)

            lost_documents = (bool(damaged_doc_keys)
                              or result.get("failed_docs", 0) > 0
                              or bool(stats and stats.explicitly_failed_documents))
            nothing_survived = docs_count + unchanged_count <= 0

            # Chunk counts drive the state only — never the user-facing summary.
            if failed_chunks_count > 0 and succeeded_chunks_count > 0:
                final_state = IndexerKeywords.INDEX_META_PARTLY_OK.value
                status = IndexingStatus.PARTLY_INDEXED
            elif failed_chunks_count > 0 >= succeeded_chunks_count:
                final_state = IndexerKeywords.INDEX_META_FAILED.value
                status = IndexingStatus.ERROR
            elif lost_documents and nothing_survived:
                final_state = IndexerKeywords.INDEX_META_FAILED.value
                status = IndexingStatus.ERROR
            elif lost_documents:
                final_state = IndexerKeywords.INDEX_META_PARTLY_OK.value
                status = IndexingStatus.PARTLY_INDEXED
            else:
                final_state = IndexerKeywords.INDEX_META_COMPLETED.value
                status = IndexingStatus.OK

            report = (stats or IndexingStats()).build_report(
                status=status,
                indexed_count=docs_count,
                item_labels=self.index_item_labels,
                dependent_labels=self.index_dependent_labels,
                errors=errors,
                source_info=self._index_run.source_info,
            )
            if staging and final_state != IndexerKeywords.INDEX_META_FAILED.value:
                self._append_retained_orphan_warning(report)
                self._append_resumed_run_note(report)
            message = render_report_text(report)

            if staging:
                if final_state in (IndexerKeywords.INDEX_META_COMPLETED.value,
                                   IndexerKeywords.INDEX_META_PARTLY_OK.value):
                    superseded_ids, damaged_pk_ids, orphan_ids = self._assemble_promote_sets()
                    promote_outcome = self._promote_index_run(
                        index_name, superseded_ids, orphan_ids, damaged_pk_ids
                    )
                    if promote_outcome != "promoted":
                        return self._build_aborted_result(promote_outcome, index_name)
                else:
                    self._discard_index_run(index_name)
            if final_state != IndexerKeywords.INDEX_META_FAILED.value:
                warned = len(stats.source_warnings) if stats else 0
                self._restamp_unchanged_rows()
                # The report was built before the corpus was published, so a warning the stamp raised joins it here
                if stats and len(stats.source_warnings) > warned:
                    report.setdefault("warnings", []).extend(stats.source_warnings[warned:])
                    message = render_report_text(report)

            # Final update should always be forced (pass chunks count for indexed_chunks field).
            # Include unchanged docs in the indexed count so the UI reflects total items
            # currently in the vector store, not just newly indexed ones.
            indexed_total = docs_count + unchanged_count
            # Only a run that published its corpus describes what the index covers. A
            # failed run leaves the stored scope and skipped items of the last good run.
            # A non-staging run writes the facts with its full row, so they do not depend on staging.
            record_run_facts = final_state != IndexerKeywords.INDEX_META_FAILED.value
            written_state = self.index_meta_update(
                index_name, final_state, succeeded_chunks_count,
                error=message if status is not IndexingStatus.OK else None,
                skipped=skipped_data, docs_count=indexed_total, report=report,
                last_run_scope=run.run_scope if record_run_facts else None,
                unindexed_items=(self._unindexed_items_to_record()
                                 if record_run_facts and self._has_source_listing() else None),
                relation_map=self._relation_map_to_record() if record_run_facts else None,
                run_facts=self._run_facts_to_record() if record_run_facts else None,
            )
            self._emit_index_event(index_name,
                                   error=message if status is not IndexingStatus.OK else None,
                                   state=written_state or final_state)
            #
            return {"status": status.value, "message": message, "report": report}
        except IndexRunRefusedError:
            # The refusal must not flip the SHARED meta row or emit a failed-state
            # event — both belong to the live run that owns the index; the raised
            # exception is how this caller learns about the refusal.
            self._stop_run_heartbeat()
            raise
        except Exception as e:
            # Do maximum effort at least send custom event for supposed changed status
            self._stop_run_heartbeat()
            logger.exception(f"Indexing failed for index '{index_name}'")
            msg = str(e)
            # A spent quota refuses the same first files every time, so a corpus larger than
            # one quota window only finishes if the rows are kept. Parking is worth it only
            # where a later run would claim them; elsewhere the sweep deletes them anyway, a
            # window later, with every attempt still calling itself retriable.
            parkable = quota_exhausted(e) or isinstance(e, AdoptionProbeUnavailable)
            unresumable = (self._staging_active() and parkable
                           and self._unresumable_quota_reason())
            park_for_resume = (self._staging_active() and parkable
                               and not unresumable)
            resumable_quota = not unresumable
            if unresumable:
                msg = (f"{msg}; the progress already made is discarded rather than retried "
                       f"indefinitely, because {unresumable}. Raise the API quota for this "
                       f"credential, or narrow the index scope, so a run can finish within "
                       f"one quota window")
            if self._staging_active() and not park_for_resume:
                try:
                    self._discard_index_run(index_name)
                except Exception as de:
                    logger.error(f"Failed to discard staged rows for index '{index_name}': {de}")
                    msg = f"{msg}; additionally failed to discard staged rows for the run: {de}"
            try:
                if self._staging_active() and self._foreign_live_run_exists(index_name):
                    # A pre-registration failure inside the dispatch window must not
                    # flip the shared row while a registered run is mid-flight; the
                    # emit below still surfaces this run's failure to its initiator.
                    logger.warning(
                        f"Skipping FAILED index_meta write for '{index_name}': another live run owns the index"
                    )
                else:
                    # Without an error report the history entry would keep rendering the
                    # previous run's summary.
                    error_report = build_error_report(
                        msg,
                        item_labels=self.index_item_labels,
                        dependent_labels=self.index_dependent_labels,
                        stats=self.get_indexing_stats(),
                        failure=e,
                        retriable=None if resumable_quota else False,
                        source_info=self._index_run.source_info,
                    )
                    self.index_meta_update(index_name, IndexerKeywords.INDEX_META_FAILED.value, result["count"],
                                           error=msg, report=error_report)
            except Exception as ie:
                logger.error(f"Failed to update index meta status to FAILED for index '{index_name}': {ie}")
                msg = f"{msg}; additionally failed to update index meta status to FAILED: {ie}"
            if park_for_resume:
                try:
                    self._discard_index_run(index_name, retain_for_resume=True)
                except Exception as de:
                    logger.error(f"Failed to park staged rows for index '{index_name}': {de}")
            self._emit_index_event(index_name, error=msg, state=IndexerKeywords.INDEX_META_FAILED.value)
            if unresumable:
                # An agent sees the exception, not the meta row, so the remedy travels with
                # it; `from e` keeps the provider error reachable for the classifier.
                raise ToolException(msg) from e
            raise e
        finally:
            # Backstop for every exit; the handlers above stop it first, so their
            # ordering is unchanged.
            self._stop_run_heartbeat()

    def _staging_active(self) -> bool:
        adapter = self.vector_adapter
        return bool(
            adapter is not None
            and getattr(adapter, "supports_run_staging", False)
            and getattr(self, "_index_run", None) is not None
        )

    def _ensure_index_runs_table(self):
        try:
            self.vector_adapter.ensure_index_runs_table(self)
        except Exception as exc:
            # A provisioning failure must ride the refusal path: through the
            # generic handler it would flip the shared meta row to failed.
            raise IndexRunRefusedError(
                f"Could not provision the index run coordination table: {exc}"
            ) from exc

    def _register_index_run(self, index_name: str, task_id: Optional[str], meta_lock_id: Optional[str]):
        run = self._index_run
        registered, blocker = self.vector_adapter.register_index_run(
            self, index_name, run.run_id, task_id=task_id, meta_lock_id=meta_lock_id
        )
        if registered:
            return
        if blocker is None:
            raise IndexRunRefusedError(
                f"Another indexing run for index '{index_name}' was in progress; please retry."
            )
        heartbeat = blocker.get("heartbeat")
        if heartbeat is not None and (time.time() - heartbeat) > run.disconnected_timeout:
            # The reclaim sweep runs immediately before registration and cannot
            # have missed a stale blocker — this is a sweep/timeout-source
            # failure, never a live concurrent run.
            logger.error(
                f"Registration refused for index '{index_name}' by STALE pending run "
                f"'{blocker.get('run_id')}' (heartbeat {heartbeat}); the reclaim sweep or its "
                f"timeout source is broken"
            )
            raise IndexRunRefusedError(
                f"Indexing for '{index_name}' is blocked by a stale run marker that could not be "
                "reclaimed; check the indexer logs."
            )
        raise IndexRunRefusedError(
            f"Another indexing run is already in progress for index '{index_name}'; wait for it "
            "to finish or stop it before starting a new one."
        )

    def _adoption_is_available(self) -> bool:
        run = getattr(self, "_index_run", None)
        return bool(
            self.adoption_enabled
            and self._staging_active()
            and run is not None
            and not run.clean_index
        )

    def _claim_adoptable_run(self, index_name: str, stale_before: float) -> Optional[str]:
        if not self._adoption_is_available():
            return None
        try:
            return self.vector_adapter.claim_adoptable_run(
                self, index_name, stale_before, self.adoption_restamp_max_chunks
            )
        except Exception as claim_failure:
            logger.warning(
                f"Could not claim an interrupted run of '{index_name}' for adoption, so this "
                f"run starts from scratch: {claim_failure}"
            )
            return None

    def _adopt_claimed_run(self, index_name: str, claimed_run_id: Optional[str]) -> None:
        if not claimed_run_id:
            return
        run = self._index_run
        try:
            adopted = self.vector_adapter.adopt_run_chunks(
                self, index_name, claimed_run_id, run.run_id
            )
        except Exception as adoption_failure:
            # The parked row keeps its rows and its hidden status, so a later run can retry.
            logger.warning(
                f"Could not adopt the staged rows of run '{claimed_run_id}', so this run "
                f"re-indexes them: {adoption_failure}"
            )
            return
        if adopted:
            run.adopted_from_run_id = claimed_run_id
            run.adopted_chunk_count = adopted
            logger.info(
                f"Adopted {adopted} staged rows from the interrupted run '{claimed_run_id}'"
            )

    def _load_adopted_chunk_digests(self) -> None:
        run = getattr(self, "_index_run", None)
        if run is None or not run.adopted_from_run_id:
            return
        if not self._adopted_rows_embed_like_this_run():
            self._release_adopted_rows()
            return
        try:
            digests, row_pks, truncated = self.vector_adapter.read_run_staged_digests(
                self, run.run_id, chunk_digest, self.adoption_max_chunks
            )
        except Exception as read_failure:
            logger.warning(
                f"Could not index the adopted rows for reuse, so they are dropped and "
                f"re-indexed: {read_failure}"
            )
            self._release_adopted_rows()
            return
        if truncated:
            # Dropping these lost the progress, so a corpus needing several quota windows
            # never converged. The ids alone are cheap enough to keep the fence exact, which
            # is all file-level resumption needs; only chunk-content reuse is given up.
            try:
                row_pks = self.vector_adapter.read_run_row_pks(self, run.run_id)
            except Exception as read_failure:
                logger.warning(
                    f"Could not read the adopted row ids, so they are dropped and "
                    f"re-indexed: {read_failure}"
                )
                self._release_adopted_rows()
                return
            logger.info(
                f"The adopted run holds more than {self.adoption_max_chunks} rows, so "
                f"{len(row_pks)} are kept by id and only the first are reusable by content"
            )
        # The digest map may be partial; the id set never is. A chunk the map covers is
        # reused, anything else superseded — correct either way, and partial reuses more.
        run.adoptable_chunks = digests
        run.adopted_row_pks = row_pks
        try:
            run.resumable_files = self.vector_adapter.read_run_complete_files(
                self, run.run_id
            )
        except Exception as read_failure:
            # Costs the fetch it would have skipped; the chunks are still reusable.
            logger.warning(
                f"Could not index the adopted rows by file, so every file is fetched "
                f"again: {read_failure}"
            )
            run.resumable_files = {}
        # A silently empty reuse map is indistinguishable from a working one: the run
        # still succeeds, just at full cost. This line is the only signal that the
        # digests were prepared at all.
        logger.info(f"Indexed {len(row_pks)} adopted rows for reuse")

    def _adopted_rows_embed_like_this_run(self) -> bool:
        run = self._index_run
        try:
            samples = self.vector_adapter.read_run_embedding_samples(
                self, run.run_id, self.adoption_probe_rows
            )
        except Exception as read_failure:
            logger.warning(
                f"Could not read the adopted rows' vectors, so they are dropped and "
                f"re-embedded: {read_failure}"
            )
            return False
        try:
            current = embed_probe_texts(self.embeddings, [text for text, _ in samples]) if samples else []
        except Exception as probe_failure:
            if probe_failure_can_clear(probe_failure):
                raise AdoptionProbeUnavailable(
                    f"Could not reach '{self.embedding_model}' to check the rows adopted from an "
                    f"interrupted run; they are kept for the next run to check: {probe_failure}"
                ) from probe_failure
            logger.warning(
                f"'{self.embedding_model}' rejected the adoption probe, so the adopted rows are "
                f"dropped and re-embedded: {probe_failure}"
            )
            return False
        if samples and len(current) == len(samples) and all(
            vectors_agree(stored, fresh, self.adoption_probe_max_relative_distance)
            for (_, stored), fresh in zip(samples, current)
        ):
            return True
        logger.warning(
            f"The adopted rows were not embedded the way '{self.embedding_model}' embeds now, "
            f"so they are dropped and re-embedded rather than mixed with this run's vectors"
        )
        return False

    def _release_adopted_rows(self) -> None:
        """Delete the adopted rows when this run cannot reuse them.

        They already carry this run's id, so promote would publish them beside the copies
        this run is about to embed. Nothing else can reach them: dedup reads through the
        pending-run filter, and the supersede set is built from the reuse map that is
        empty here. This runs before the first flush, so every row carrying the run id is
        an adopted one.
        """
        run = self._index_run
        try:
            self.vector_adapter.drop_run_chunks(self, run.run_id)
        except Exception as drop_failure:
            logger.error(
                f"Could not drop the adopted rows of run '{run.run_id}'; the run is "
                f"abandoned rather than risk publishing them twice: {drop_failure}"
            )
            raise
        run.adopted_from_run_id = None
        run.adopted_chunk_count = 0
        run.adoptable_chunks = {}
        run.adopted_row_pks = set()

    def resumable_file_identity(self, file_path: str) -> Optional[str]:
        """The identity of a file this run already holds in full, or None."""
        run = getattr(self, "_index_run", None)
        if run is None:
            return None
        entry = run.resumable_files.get(file_path)
        return entry[0] if entry else None

    def adopt_resumed_file(self, file_path: str, index_name: str) -> None:
        """Claim the rows of a file skipped before it was fetched, and retire the
        generation those rows replace.

        Skipping means the file reaches neither _consume_pipeline_output nor
        _reduce_duplicates. The first would claim its rows, without which
        _assemble_promote_sets supersedes exactly the chunks the skip relied on. The
        second is the only place that nominates the previous generation's rows for
        removal, without which promote publishes the old rows beside the new ones.
        Both have to happen here instead.
        """
        run = self._index_run
        entry = run.resumable_files.get(file_path)
        if not entry:
            return
        run.reused_row_pks.update(entry[1])
        run.resumed_files.add(file_path)
        run.resumed_chunk_count += len(entry[1])
        run.chunks_written += len(entry[1])
        self._stage_resumed_file_removal(file_path, index_name)

    def _stage_resumed_file_removal(self, file_path: str, index_name: str) -> None:
        run = self._index_run
        indexed_data = self._read_indexed_data_once(index_name)
        previous = indexed_data.get(file_path)
        if not previous or previous['metadata'].get('collection') != index_name:
            return
        run.staged_removal_ids.setdefault(file_path, set()).update(
            str(removal_id) for removal_id in self.remove_ids_fn(indexed_data, file_path)
        )

    def _claim_adopted_row(self, document: Document) -> Optional[str]:
        run = getattr(self, "_index_run", None)
        if run is None or not run.adoptable_chunks:
            return None
        candidates = run.adoptable_chunks.get(candidate_chunk_digest(document))
        if not candidates:
            return None
        # Popped, never peeked: N identical chunks must consume N distinct rows, or the
        # unclaimed duplicates survive promote as copies.
        row_pk = candidates.pop()
        run.reused_row_pks.add(row_pk)
        return row_pk

    def _read_disconnected_timeout(self, metadata: Dict[str, Any]) -> float:
        try:
            timeout = float(metadata.get("task_disconnected_timeout_sec"))
        except (TypeError, ValueError):
            return TASK_DISCONNECTED_TIMEOUT_DEFAULT
        return timeout if timeout > 0 else TASK_DISCONNECTED_TIMEOUT_DEFAULT

    def _start_run_heartbeat(self, index_name: str):
        run = self._index_run
        stop_signal = threading.Event()

        def _tick():
            try:
                self.vector_adapter.heartbeat_index_run(
                    self, index_name, run.run_id, run.meta_id, run.chunks_written
                )
            except Exception as exc:
                logger.warning(f"Index run heartbeat failed for '{index_name}': {exc}")

        # Seeded before the first wait: `run_chunks` does not survive the
        # platform's run-start reset, and until the key exists the list view has
        # nothing to render but the previous run's counts.
        _tick()

        def _tick_forever():
            while not stop_signal.wait(INDEX_RUN_HEARTBEAT_INTERVAL):
                if run.finalized:
                    return
                _tick()

        run.heartbeat_stop = stop_signal
        run.heartbeat_thread = threading.Thread(
            target=_tick_forever,
            name=f"index-run-heartbeat-{run.run_id}",
            daemon=True,
        )
        run.heartbeat_thread.start()

    def _stop_run_heartbeat(self):
        run = getattr(self, "_index_run", None)
        if run is not None and run.heartbeat_stop is not None:
            run.heartbeat_stop.set()

    def _assemble_promote_sets(self):
        run = self._index_run
        damaged_doc_keys = run.damaged_keys | run.pipeline_failed_keys
        superseded_ids: List[str] = []
        for doc_key, removal_ids in run.staged_removal_ids.items():
            if doc_key in damaged_doc_keys:
                continue
            if run.pending_chunk_counts.get(doc_key, 0) != 0:
                continue
            superseded_ids.extend(removal_ids)
        damaged_pk_ids = [
            row_pk
            for doc_key in damaged_doc_keys
            for row_pk in run.recorded_row_pks.get(doc_key, [])
        ]
        damaged_pk_ids.extend(
            row_pk
            for parse_source in run.discarded_parse_sources
            for row_pk in run.parse_source_row_pks.get(parse_source, [])
        )
        # An adopted row this run did not reuse describes content the run did not produce:
        # a document the source reverted, deleted, or re-chunked. It carries this run's id,
        # so promote would publish it unless it is superseded here. This one rule is what
        # keeps a resumed run's generation identical to a clean run's.
        superseded_ids.extend(run.adopted_row_pks - run.reused_row_pks)
        orphan_ids = (
            run.orphan_candidate_ids
            if self.loader_attests_completion and run.loader_attested
            else []
        )
        return superseded_ids, damaged_pk_ids, orphan_ids

    def _promote_index_run(self, index_name: str, superseded_ids: List[str],
                           orphan_ids: List[str], damaged_pk_ids: List[str]) -> str:
        run = self._index_run
        outcome = self.vector_adapter.promote_run(
            self, index_name, run.run_id, superseded_ids, orphan_ids, damaged_pk_ids
        )
        run.finalized = True
        return outcome

    def _unresumable_quota_reason(self) -> Optional[str]:
        """Why a quota failure cannot keep its progress, phrased as something to act on.

        None when it can. Each branch is a case where a later run would not claim the parked
        rows, so parking them only delays their deletion by one sweep.
        """
        run = getattr(self, "_index_run", None)
        if run is not None and run.clean_index:
            return ("Clean Index rewrites the whole corpus and never resumes from an "
                    "interrupted run, so turning it off would let a later run continue")
        if not self.adoption_enabled:
            return "resuming interrupted runs is switched off for this index"
        if not self._generation_fits_the_restamp_bound():
            return (f"the interrupted generation is larger than this index can re-stamp in "
                    f"one step, over adoption_restamp_max_chunks="
                    f"{self.adoption_restamp_max_chunks}")
        return None

    def _generation_fits_the_restamp_bound(self) -> bool:
        """Whether a later run's claim would accept this generation, or refuse it for size
        and leave the sweep to delete it."""
        run = getattr(self, "_index_run", None)
        if run is None:
            return False
        generation = run.chunks_written + len(run.adopted_row_pks - run.reused_row_pks)
        if generation <= self.adoption_restamp_max_chunks:
            return True
        logger.warning(
            f"The interrupted generation holds {generation} rows, above "
            f"adoption_restamp_max_chunks ({self.adoption_restamp_max_chunks}), so no later "
            f"run could adopt it; the rows are discarded rather than parked to be swept."
        )
        return False

    def _discard_index_run(self, index_name: str, retain_for_resume: bool = False):
        run = getattr(self, "_index_run", None)
        # The latch makes promote and discard mutually exclusive: a terminal meta
        # write failing AFTER promote must not delete the corpus just published.
        if run is None or run.finalized:
            return
        self.vector_adapter.discard_run(self, index_name, run.run_id,
                                        retain_chunks=retain_for_resume)
        run.finalized = True

    def _foreign_live_run_exists(self, index_name: str) -> bool:
        run = self._index_run
        try:
            live_run_ids = self.vector_adapter.get_pending_run_ids(
                self, index_name, include_cancelled=False
            )
        except Exception as exc:
            logger.warning(f"Could not check live runs for index '{index_name}': {exc}")
            return False
        return any(live_run_id != run.run_id for live_run_id in live_run_ids)

    def _finalize_empty_loader_run(self, index_name: str):
        message = ("Indexing failed: the loader returned no content while the index holds data "
                   "from previous runs.")
        if self._staging_active():
            # Only staging adapters preserve the previous generation; a
            # non-staging clean run has already wiped it before loading.
            message += " Previously indexed data remains available for search."
            self._discard_index_run(index_name)
        stats = self.get_indexing_stats()
        if stats and stats.source_warnings:
            message += " " + ". ".join(stats.source_warnings) + "."
        report = build_error_report(
            message,
            item_labels=self.index_item_labels,
            dependent_labels=self.index_dependent_labels,
            stats=self.get_indexing_stats(),
            source_info=self._index_run.source_info,
        )
        self.index_meta_update(index_name, IndexerKeywords.INDEX_META_FAILED.value, 0,
                               error=message, report=report)
        self._emit_index_event(index_name, error=message,
                               state=IndexerKeywords.INDEX_META_FAILED.value)
        return {"status": IndexingStatus.ERROR.value, "message": message, "report": report}

    def _build_aborted_result(self, outcome: str, index_name: str):
        # Terminal meta write AND success emit are both skipped on every aborted
        # branch: cancel's snapshot already finalized the row, and a success
        # report for a discarded corpus must never reach the transcript.
        if outcome == "aborted-cancelled":
            message = ("Indexing run was cancelled: the new data was discarded and the previously "
                       "indexed data remains available for search.")
        elif outcome == "aborted-row-deleted":
            message = f"Index '{index_name}' was deleted while the run was in progress; nothing was published."
        else:
            message = ("Indexing run was superseded or reclaimed before completion: nothing was "
                       "published and the previously indexed data remains available for search.")
            logger.error(f"Promote aborted for index '{index_name}': the run is no longer pending")
        report = build_error_report(
            message,
            item_labels=self.index_item_labels,
            dependent_labels=self.index_dependent_labels,
            stats=self.get_indexing_stats(),
            source_info=self._index_run.source_info,
        )
        return {"status": IndexingStatus.ERROR.value, "message": message, "report": report}

    @staticmethod
    def _staging_key(metadata: dict) -> str:
        parent = metadata.get(IndexerKeywords.PARENT.value)
        if parent is not None:
            return str(parent)
        doc_id = metadata.get('id')
        if doc_id is not None:
            return str(doc_id)
        return str(metadata.get('filename'))

    def _record_flushed_chunk(self, run: _IndexRunState, chunk_keys: List[str], inserted_ids):
        if inserted_ids is None or len(inserted_ids) != len(chunk_keys):
            # Empty-content chunks are dropped before buffering, so add_documents
            # inserts one row per buffered chunk; a length mismatch means the
            # per-doc attribution is unknowable, and deleting by a bad zip could
            # destroy an undamaged doc's rows — damage the whole batch instead.
            logger.error(
                f"add_documents returned {0 if inserted_ids is None else len(inserted_ids)} ids "
                f"for {len(chunk_keys)} chunks; marking the whole batch damaged"
            )
            self._mark_batch_damaged(run, chunk_keys)
            return
        for chunk_key, row_pk in zip(chunk_keys, inserted_ids):
            if chunk_key == IDLESS_STAGING_KEY:
                continue
            run.recorded_row_pks.setdefault(chunk_key, []).append(str(row_pk))
            run.pending_chunk_counts[chunk_key] = run.pending_chunk_counts.get(chunk_key, 0) - 1

    @staticmethod
    def _record_parse_source_rows(run: _IndexRunState, parse_sources: List[Optional[int]], inserted_ids):
        if inserted_ids is None or len(inserted_ids) != len(parse_sources):
            return
        for parse_source, row_pk in zip(parse_sources, inserted_ids):
            if parse_source is not None:
                run.parse_source_row_pks.setdefault(parse_source, []).append(str(row_pk))

    @staticmethod
    def _mark_batch_damaged(run: _IndexRunState, chunk_keys: List[str]):
        run.damaged_keys.update(
            chunk_key for chunk_key in set(chunk_keys) if chunk_key != IDLESS_STAGING_KEY
        )

    def _append_resumed_run_note(self, report: Dict[str, Any]):
        """Report reuse to the user.

        Adoption is invisible everywhere else: retained rows are excluded from
        indexed_chunks while they are hidden, and a resumed run's counts are identical
        to a clean run's. Without this line the only way to tell a resume happened is to
        time the run.
        """
        run = getattr(self, "_index_run", None)
        if run is None or not run.reused_row_pks:
            return
        reused = len(run.reused_row_pks)
        chunks = "chunk was" if reused == 1 else "chunks were"
        report.setdefault("warnings", []).append(
            f"Resumed the interrupted run: {reused} {chunks} reused instead of being "
            f"embedded again."
        )

    def _append_retained_orphan_warning(self, report: Dict[str, Any]):
        run = self._index_run
        if not run.orphan_candidate_ids:
            return
        if self.loader_attests_completion and run.loader_attested:
            return
        count = run.orphan_candidate_doc_count
        noun = self.index_item_labels[0] if count == 1 else self.index_item_labels[1]
        report.setdefault("warnings", []).append(
            f"Kept {count} previously indexed {noun} the source did not return in this run: "
            "the loader cannot confirm source deletions, so previously indexed data stays searchable."
        )

    @staticmethod
    def _dependent_keys(indexed_data: dict[str, dict[str, Any]]) -> set[str]:
        dependent_keys = set()
        for entry in indexed_data.values():
            for dependent_key in entry.get(IndexerKeywords.DEPENDENT_DOCS.value) or []:
                dependent_keys.add(str(dependent_key))
        return dependent_keys

    @staticmethod
    def _is_base_row(doc_key: str, entry: dict[str, Any], dependent_keys: set[str]) -> bool:
        """True for a row that stands for a source item, not for a part of one."""
        if doc_key in dependent_keys:
            return False
        if entry.get('pk_fallback'):
            return False
        # -1 is the adapter's no-parent sentinel; any other value (including
        # None — a dependent whose parent had no id and so can never appear
        # in seen_keys) marks a dependent row that falls with its parent.
        return entry.get(IndexerKeywords.PARENT.value, -1) == -1

    def _collect_orphan_candidates(self, indexed_data: dict[str, dict[str, Any]],
                                   seen_keys: set[str]) -> tuple[list[str], int]:
        dependent_keys = self._dependent_keys(indexed_data)
        orphan_ids: List[str] = []
        orphan_doc_count = 0
        for doc_key, entry in indexed_data.items():
            if doc_key in seen_keys or not self._is_base_row(doc_key, entry, dependent_keys):
                continue
            orphan_doc_count += 1
            orphan_ids.extend(
                str(row_id) for row_id in (entry.get('all_chunks') or entry.get('ids') or [])
            )
        return orphan_ids, orphan_doc_count

    def _save_index_generator(self, base_documents: Generator[Document, None, None],
                              base_total: Union[int, Callable[[], Optional[int]], None],
                              chunking_tool, chunking_config, result, index_name: Optional[str] = None):
        self._ensure_vectorstore_initialized()
        known_total = _resolve_base_total(base_total)
        if known_total is None:
            self._log_tool_event("Base documents are streaming in from the loader.")
        else:
            self._log_tool_event(f"Base documents are ready for indexing. {known_total} base documents in total to index.")
        from ..runtime.langchain.interfaces.llm_processor import add_documents
        #
        pg_vector_add_docs_chunk: list = []
        pg_vector_add_parse_sources: List[Optional[int]] = []
        failed_flushes: List[Tuple[List[str], List[str], List[Optional[int]], Exception]] = []

        staging = self._staging_active()
        run = getattr(self, "_index_run", None)

        def _release_pending_chunk(chunk_key: str):
            if staging and chunk_key != IDLESS_STAGING_KEY:
                run.pending_chunk_counts[chunk_key] -= 1

        def _flush_chunk():
            """Flush the buffered documents to the vectorstore."""
            buffered = list(zip(pg_vector_add_docs_chunk, pg_vector_add_parse_sources))
            pg_vector_add_docs_chunk.clear()
            pg_vector_add_parse_sources.clear()
            for doc, parse_source in buffered:
                if self._is_parse_source_discarded(parse_source):
                    _release_pending_chunk(self._staging_key(doc.metadata))
            buffered = [(doc, parse_source) for doc, parse_source in buffered
                        if not self._is_parse_source_discarded(parse_source)]
            if not buffered:
                return
            chunk = [doc for doc, _ in buffered]
            chunk_parse_sources = [parse_source for _, parse_source in buffered]
            chunk_keys = [self._staging_key(doc.metadata) for doc in chunk] if staging else []
            try:
                inserted_ids = add_documents(vectorstore=self.vectorstore, documents=chunk)
                self._log_tool_event(f"{len(chunk)} documents have been indexed. Continuing...")
                if run is not None:
                    # Counted here rather than at queue time so the number the UI
                    # renders is chunks that actually landed, not chunks buffered.
                    run.chunks_written += len(chunk)
                if staging:
                    self._record_flushed_chunk(run, chunk_keys, inserted_ids)
                    self._record_parse_source_rows(run, chunk_parse_sources, inserted_ids)
            except Exception as exc:
                from traceback import format_exc
                err = format_exc()
                logger.error(f"Failed to add {len(chunk)} documents to vectorstore: {err}")
                failed_flushes.append((
                    [self._extract_doc_name(doc.metadata) for doc in chunk],
                    chunk_keys, chunk_parse_sources, exc,
                ))

        def _settle_failed_flushes():
            for doc_names, chunk_keys, chunk_parse_sources, exc in failed_flushes:
                kept = []
                for position, parse_source in enumerate(chunk_parse_sources):
                    if not self._is_parse_source_discarded(parse_source):
                        kept.append(position)
                    elif staging:
                        _release_pending_chunk(chunk_keys[position])
                if not kept:
                    continue
                result["failed_count"] = result.get("failed_count", 0) + len(kept)
                record_grouped_error(result, [doc_names[position] for position in kept], exc)
                if staging:
                    # Failed chunks are dropped, never retried, so a doc with any
                    # chunk in this batch can never reach pending count zero —
                    # damaged is what routes its staged ids OUT of the promote set
                    # and its already-persisted rows INTO the promote-txn delete.
                    self._mark_batch_damaged(run, [chunk_keys[position] for position in kept])
            failed_flushes.clear()

        def _run_pipeline(base_doc: Document) -> List[Document]:
            """Full serial pipeline for one base doc → materialized chunk list.
            Safe to invoke from a worker thread: the nested-pool guards inside
            ``_collect_dependencies`` and ``_apply_loaders_chunkers`` force the
            serial branch when called off the main thread, so we never nest
            executors. All side effects (skip trackers, metadata mutation on
            the doc's own dict) are thread-safe: set.add is GIL-safe and each
            worker touches only its own doc."""
            return list(_stream_pipeline(base_doc))

        def _stream_pipeline(base_doc: Document) -> Generator[Document, None, None]:
            docs_gen = self._extend_data((base_doc for _ in range(1)))
            docs_gen = self._collect_dependencies(docs_gen)
            docs_gen = self._apply_loaders_chunkers(docs_gen, chunking_tool, chunking_config)
            return self._clean_metadata(docs_gen)

        def _restore_for_retry(base_doc: Document, loader_metadata: Optional[Dict[str, Any]], exc: Exception) -> None:
            logger.warning(
                f"Pipeline failed for '{self._extract_doc_name(base_doc.metadata)}', "
                f"retrying once: {exc}"
            )
            if loader_metadata is not None:
                base_doc.metadata = loader_metadata

        def _run_pipeline_with_retry(base_doc: Document) -> List[Document]:
            # Bounded retry for the fetch/parse half only — the flush path already
            # retries inside add_documents, and stacking the two would multiply a
            # flush failure by the whole backoff chain.
            # The pipeline consumes and rewrites the doc's own metadata (content
            # bytes popped, keys stripped, dependent ids appended), so the retry
            # gets the loader's state back instead of attempt 1's leftovers.
            loader_metadata = snapshot_loader_metadata(base_doc)
            try:
                return _run_pipeline(base_doc)
            except Exception as exc:
                _restore_for_retry(base_doc, loader_metadata, exc)
                return _run_pipeline(base_doc)

        def _revocable_handover(chunks: Iterable[Document]) -> Generator[Document, None, None]:
            attempt_source = self._open_parse_source()
            for chunk in chunks:
                chunk.metadata.setdefault(PARSE_SOURCE_META_KEY, attempt_source)
                yield chunk

        def _stream_attempt(base_doc: Document) -> Generator[Document, None, None]:
            attempt_sources = set()
            try:
                for chunk in _revocable_handover(_stream_pipeline(base_doc)):
                    attempt_sources.add(chunk.metadata[PARSE_SOURCE_META_KEY])
                    yield chunk
            except Exception:
                self._discard_parse_sources(attempt_sources)
                raise

        def _stream_pipeline_with_retry(base_doc: Document) -> Generator[Document, None, None]:
            loader_metadata = snapshot_loader_metadata(base_doc)
            try:
                yield from _stream_attempt(base_doc)
                return
            except Exception as exc:
                _restore_for_retry(base_doc, loader_metadata, exc)
            yield from _stream_attempt(base_doc)

        def _buffer_is_full() -> bool:
            return (len(pg_vector_add_docs_chunk) >= self.max_docs_per_add
                    or sum(len(doc.page_content) for doc in pg_vector_add_docs_chunk) >= self.max_chars_per_add)

        def _handle_pipeline_failure(base_doc: Document, base_doc_counter: int, exc: Exception) -> None:
            from traceback import format_exc
            doc_name = self._extract_doc_name(base_doc.metadata)
            logger.error(f"Pipeline failed for base doc #{base_doc_counter} '{doc_name}': {format_exc()}")
            record_grouped_error(result, [doc_name], exc)
            result["failed_docs"] = result.get("failed_docs", 0) + 1
            self._track_document_failed(doc_name, base_doc)
            if staging:
                failed_doc_key = str(self.key_fn(base_doc))
                if failed_doc_key != IDLESS_STAGING_KEY:
                    run.pipeline_failed_keys.add(failed_doc_key)
                    run.doc_names.setdefault(failed_doc_key, doc_name)

        def _consume_pipeline_output(base_doc: Document, base_doc_counter: int, chunks: Iterable[Document]) -> None:
            """Main-thread-only. Applies index_name/collection metadata, buffers
            chunks, and updates per-base-doc counters + skip trackers. Kept
            single-writer to preserve original ordering of side effects."""
            _doc_name = self._extract_doc_name(base_doc.metadata)
            logger.debug(f"Indexing base document #{base_doc_counter}: {base_doc}")

            dependent_docs_counter = 0
            chunks_by_parse_source: Dict[int, int] = {}
            for doc in chunks:
                parse_source = doc.metadata.pop(PARSE_SOURCE_META_KEY, None)
                if self._is_parse_source_discarded(parse_source):
                    continue
                if not doc.page_content:
                    # To avoid case when all documents have empty content
                    # See llm_processor.add_documents which exclude metadata of docs with empty content
                    continue
                if parse_source is not None:
                    chunks_by_parse_source[parse_source] = chunks_by_parse_source.get(parse_source, 0) + 1
                if 'id' not in doc.metadata or 'updated_on' not in doc.metadata:
                    logger.warning(f"Document is missing required metadata field 'id' or 'updated_on': {doc.metadata}")
                if staging:
                    doc.metadata[IndexerKeywords.RUN_ID.value] = run.run_id
                if index_name:
                    if not doc.metadata.get('collection'):
                        doc.metadata['collection'] = index_name
                    else:
                        doc.metadata['collection'] += f";{index_name}"
                if staging:
                    chunk_key = self._staging_key(doc.metadata)
                    if chunk_key != IDLESS_STAGING_KEY:
                        run.pending_chunk_counts[chunk_key] = run.pending_chunk_counts.get(chunk_key, 0) + 1
                        run.doc_names.setdefault(chunk_key, _doc_name)
                    adopted_row_pk = self._claim_adopted_row(doc)
                    if adopted_row_pk is not None:
                        # The row this run would have written is already committed under
                        # this run's id, so it counts as flushed without an embedding call.
                        run.chunks_written += 1
                        if chunk_key != IDLESS_STAGING_KEY:
                            run.recorded_row_pks.setdefault(chunk_key, []).append(adopted_row_pk)
                            run.pending_chunk_counts[chunk_key] -= 1
                        if parse_source is not None:
                            run.parse_source_row_pks.setdefault(parse_source, []).append(adopted_row_pk)
                        dependent_docs_counter += 1
                        continue
                pg_vector_add_docs_chunk.append(doc)
                pg_vector_add_parse_sources.append(parse_source)
                dependent_docs_counter += 1
                if _buffer_is_full():
                    _flush_chunk()

            dependent_docs_counter -= sum(
                count for parse_source, count in chunks_by_parse_source.items()
                if self._is_parse_source_discarded(parse_source)
            )

            running_total = _resolve_base_total(base_total)
            out_of = f" out of {running_total}" if running_total is not None else ""
            msg = (f"Indexed document #{base_doc_counter} '{_doc_name}'{out_of} "
                   f"(with {dependent_docs_counter} chunks).")
            logger.debug(msg)
            self._log_tool_event(msg)
            result["count"] += dependent_docs_counter
            if dependent_docs_counter == 0:
                self._track_document_empty(_doc_name, base_doc)
                self._note_unindexed_item(base_doc)
            elif not self._is_base_doc_explicitly_failed(base_doc):
                result["docs_count"] += 1
                if staging:
                    counted_key = str(self.key_fn(base_doc))
                    if counted_key != IDLESS_STAGING_KEY:
                        run.counted_doc_keys.add(counted_key)

        workers = getattr(self, "_index_workers", 1) or 1

        try:
            if workers <= 1:
                # Serial path — identical semantics to the pre-Phase-6 loop.
                partial_rows_roll_back = staging
                base_doc_counter = 0
                for base_doc in base_documents:
                    base_doc_counter += 1
                    _doc_name = self._extract_doc_name(base_doc.metadata)
                    self._log_tool_event(f"Processing document #{base_doc_counter}: '{_doc_name}'.")
                    self._log_tool_event(
                        f"Dependent documents for '{_doc_name}' were processed. "
                        f"Applying chunking tool '{chunking_tool if chunking_tool else 'default'}' if specified and preparing documents for indexing..."
                    )
                    if partial_rows_roll_back:
                        try:
                            _consume_pipeline_output(base_doc, base_doc_counter, _stream_pipeline_with_retry(base_doc))
                        except Exception as exc:
                            _handle_pipeline_failure(base_doc, base_doc_counter, exc)
                            _consume_pipeline_output(base_doc, base_doc_counter, [])
                        _settle_failed_flushes()
                        continue
                    try:
                        chunks = _run_pipeline_with_retry(base_doc)
                    except Exception as exc:
                        _handle_pipeline_failure(base_doc, base_doc_counter, exc)
                        chunks = []
                    _consume_pipeline_output(base_doc, base_doc_counter, chunks)
                    _settle_failed_flushes()
                if pg_vector_add_docs_chunk:
                    _flush_chunk()
                return

            # Parallel path — outer per-base-doc executor with unordered dispatch.
            # This is where cross-doc parallelism lives: previously the outer for-loop
            # was serial and only fed 1 doc into the inner Phase 4/5 executors, so
            # they only ever saw 1 in-flight task. Now the full pipeline runs per
            # worker (with inner parallelism disabled via the nested-pool guards),
            # so N base docs are truly processed concurrently.
            executor = ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="indexer-base",
            )
            try:
                in_flight: Dict[Any, Any] = {}  # future -> (base_doc, counter)
                counter = 0
                doc_iter = iter(base_documents)

                def _submit_next() -> bool:
                    nonlocal counter
                    try:
                        base_doc = next(doc_iter)
                    except StopIteration:
                        return False
                    counter += 1
                    _doc_name = self._extract_doc_name(base_doc.metadata)
                    self._log_tool_event(f"Processing document #{counter}: '{_doc_name}'.")
                    self._log_tool_event(
                        f"Dependent documents for '{_doc_name}' were processed. "
                        f"Applying chunking tool '{chunking_tool if chunking_tool else 'default'}' if specified and preparing documents for indexing..."
                    )
                    in_flight[executor.submit(_run_pipeline_with_retry, base_doc)] = (base_doc, counter)
                    return True

                for _ in range(workers):
                    if not _submit_next():
                        break

                while in_flight:
                    done, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                    for future in done:
                        base_doc, base_doc_counter = in_flight.pop(future)
                        try:
                            chunks = future.result()
                        except Exception as exc:
                            _handle_pipeline_failure(base_doc, base_doc_counter, exc)
                            chunks = []
                        _consume_pipeline_output(base_doc, base_doc_counter, chunks)
                        _settle_failed_flushes()
                        _submit_next()
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

            if pg_vector_add_docs_chunk:
                _flush_chunk()
        finally:
            _settle_failed_flushes()

    def _apply_loaders_chunkers(self, documents: Generator[Document, None, None], chunking_tool: str=None, chunking_config=None) -> Generator[Document, None, None]:
        from ..tools.chunkers import __all__ as chunkers

        if chunking_config is None:
            chunking_config = {}
        chunking_config['embedding'] = self.embeddings
        chunking_config['llm'] = self.llm

        def _filter_parsing_errors(docs_generator, source_document: Document, source_name: str,
                                   dependent: bool = False):
            parse_source = self._open_parse_source()
            handed_over = False
            for doc in docs_generator:
                if doc.page_content and doc.page_content.startswith("Unsupported extension for file"):
                    if dependent:
                        self._track_dependent_parse_failure(source_name, reason="unsupported")
                    elif hasattr(self, '_track_skipped_file_unsupported'):
                        self._track_base_parse_failure(source_name, 'files_unsupported_extension')
                    continue
                if doc.page_content and doc.page_content.startswith("Error during content parsing for file"):
                    if dependent:
                        self._track_dependent_parse_failure(source_name, reason="error")
                    else:
                        self._track_explicit_base_failure(source_document, source_name, 'runtime_skipped_error')
                    if handed_over:
                        self._discard_parse_sources([parse_source])
                    continue
                if not doc.page_content or not doc.page_content.strip():
                    if dependent:
                        self._track_dependent_parse_failure(source_name, reason="empty")
                    elif hasattr(self, '_track_skipped_file_empty'):
                        self._track_base_parse_failure(source_name, 'files_skipped_empty')
                    continue
                handed_over = True
                if parse_source is not None:
                    doc.metadata[PARSE_SOURCE_META_KEY] = parse_source
                yield doc

        def _chunk_one(document):
            """Per-doc chunking. Safe to run on a worker thread — mutates only the doc's own metadata and
            uses a per-call shallow copy of chunking_config."""
            local_config = dict(chunking_config)
            dependent = bool(document.metadata.get(DEPENDENT_DOC_META_KEY))
            if content_type := document.metadata.get(IndexerKeywords.CONTENT_FILE_NAME.value, None):
                # apply parsing based on content type and chunk if chunker was applied to parent doc
                content = document.metadata.pop(IndexerKeywords.CONTENT_IN_BYTES.value, None)
                source_name = self._parse_failure_label(
                    document.metadata, content_type, dependent)
                return self._stream_tracking_lost_images(
                    self._lost_image_label(document.metadata, source_name, dependent), lambda: _filter_parsing_errors(
                    process_document_by_type(
                        document=document,
                        content=content,
                        extension_source=content_type, llm=self.llm, chunking_config=local_config,
                        image_cache=getattr(self, "_image_cache", None)),
                    source_document=document, source_name=source_name, dependent=dependent
                ), standalone_image=_is_image_file(content_type))
            if chunking_tool and (content_in_bytes := document.metadata.pop(IndexerKeywords.CONTENT_IN_BYTES.value, None)) is not None:
                if not content_in_bytes:
                    # Content bytes are empty (e.g. an empty ADO wiki page).
                    # Track so the number shows up in indexing stats instead of
                    # silently disappearing between "fetched" and "indexed",
                    # and drop the document — yielding it downstream would end up
                    # in the vector store with no content.
                    source_name = self._parse_failure_label(
                        document.metadata,
                        str(document.metadata.get(IndexerKeywords.CONTENT_FILE_NAME.value)
                            or 'unknown'),
                        dependent,
                    )
                    if dependent:
                        self._track_dependent_parse_failure(source_name, reason="empty")
                    elif hasattr(self, '_track_skipped_file_empty'):
                        self._track_base_parse_failure(source_name, 'files_skipped_empty')
                    return []
                # apply parsing based on content type resolved from chunking_tool
                content_type = file_extension_by_chunker(chunking_tool)
                source_name = self._parse_failure_label(
                    document.metadata, content_type, dependent)
                return self._stream_tracking_lost_images(
                    self._lost_image_label(document.metadata, source_name, dependent), lambda: _filter_parsing_errors(
                    process_document_by_type(
                        document=document,
                        content=content_in_bytes,
                        extension_source=content_type, llm=self.llm, chunking_config=local_config,
                        image_cache=getattr(self, "_image_cache", None)),
                    source_document=document, source_name=source_name, dependent=dependent
                ), standalone_image=_is_image_file(content_type))
            if chunking_tool:
                # apply default chunker from toolkit config. No parsing.
                chunker = chunkers.get(chunking_tool)
                return list(chunker(file_content_generator=iter([document]), config=local_config))
            # return as is if neither chunker nor content type are specified
            return [document]

        def _chunk_one_in_worker(document):
            return list(_chunk_one(document))

        workers = getattr(self, "_index_workers", 1) or 1
        # Nested-pool guard: when called from an outer indexer worker thread
        # (Phase 6 base-doc executor), fall back to serial to avoid explosive
        # thread fan-out. The outer pool already provides cross-doc parallelism.
        if workers <= 1 or threading.current_thread() is not threading.main_thread():
            for document in documents:
                yield from _chunk_one(document)
            return

        # Unordered fan-out mirrors _collect_dependencies_parallel (Phase 4).
        # Workers do the heavy per-doc chunker LLM parse; yielding as-completed
        # keeps the pool saturated when one doc (e.g. large PDF, multi-sheet
        # Excel) is much slower than the others. Doc order is not required
        # downstream — add_documents writes chunks independently.
        executor = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="indexer-chunk",
        )
        try:
            in_flight: set = set()
            doc_iter = iter(documents)
            for _ in range(workers):
                try:
                    in_flight.add(executor.submit(_chunk_one_in_worker, next(doc_iter)))
                except StopIteration:
                    break
            while in_flight:
                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in done:
                    chunks = future.result()
                    try:
                        in_flight.add(executor.submit(_chunk_one_in_worker, next(doc_iter)))
                    except StopIteration:
                        pass
                    yield from chunks
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    
    def _extend_data(self, documents: Generator[Document, None, None]):
        yield from documents

    _DOC_NAME_KEYS: ClassVar[Tuple[str, ...]] = (
        'name', 'file_path', 'path', 'filename', 'title', 'key', 'issue_key', 'id',
    )

    @classmethod
    def _extract_doc_name(cls, metadata: dict) -> str:
        meta_lower = {k.lower(): v for k, v in metadata.items()}
        for key in cls._DOC_NAME_KEYS:
            value = meta_lower.get(key)
            if value:
                return str(value)
        return 'unknown'

    def _parse_failure_label(self, metadata: dict, content_label: str, dependent: bool) -> str:
        return content_label if dependent else self._document_label(metadata, content_label)

    @classmethod
    def _document_label(cls, metadata: dict, fallback: str) -> str:
        name = cls._extract_doc_name(metadata)
        return fallback if name == 'unknown' else name

    def _is_base_doc_tracked_as_skipped(self, base_doc: Document) -> bool:
        """Return True if any identifier of ``base_doc`` already appears in a skip set.

        Prevents double-counting when ``_filter_parsing_errors`` or the empty-content-bytes
        path already recorded the document, and the outer per-base-doc fallback in
        ``_save_index_generator`` would otherwise add it again to a different category.
        """
        stats = self.get_indexing_stats()
        if stats is None:
            return False
        meta = base_doc.metadata or {}
        candidates = {
            str(meta.get('id') or ''),
            str(meta.get('name') or ''),
            str(meta.get('path') or ''),
            str(meta.get('file_path') or ''),
            self._extract_doc_name(meta),
        }
        candidates.discard('')
        candidates.discard('unknown')
        if not candidates:
            return False
        for skip_set in (
            stats.files_skipped_whitelist,
            stats.files_skipped_blacklist,
            stats.files_skipped_read_error,
            stats.files_skipped_empty,
            stats.files_unsupported_extension,
            stats.documents_skipped_error,
            stats.documents_skipped_filtered,
            stats.runtime_skipped_extension,
            stats.runtime_skipped_error,
        ):
            if candidates & skip_set:
                return True
        return False

    def _is_base_doc_explicitly_failed(self, base_doc: Document) -> bool:
        run = getattr(self, '_index_run', None)
        return run is not None and str(self.key_fn(base_doc)) in run.explicitly_failed_keys

    def _collect_dependencies(self, documents: Generator[Document, None, None]):
        # Parallelism opt-in: subclasses (e.g. AzureDevOpsApiWrapper) set
        # self._index_workers from tool params. Absent → 1 → identical to
        # the original serial path. When >1, we fan out _process_document calls
        # (per-page image LLM + attachment downloads) across a bounded worker
        # pool while keeping all yields and metadata mutation on the main
        # thread so downstream _apply_loaders_chunkers / add_documents see the
        # same deterministic order as the serial version.
        workers = getattr(self, "_index_workers", 1) or 1

        # Nested-pool guard: when called from an outer indexer worker thread
        # (Phase 6 base-doc executor), fall back to serial. The outer pool
        # already provides cross-doc parallelism; nesting would multiply threads.
        if workers <= 1 or threading.current_thread() is not threading.main_thread():
            yield from self._collect_dependencies_serial(documents)
            return

        yield from self._collect_dependencies_parallel(documents, workers)

    def _collect_dependencies_serial(self, documents: Generator[Document, None, None]):
        for document in documents:
            yield from self._emit_document_with_deps(
                document,
                list(self._process_document(document)),
            )

    def _collect_dependencies_parallel(
        self,
        documents: Generator[Document, None, None],
        workers: int,
    ):
        def _work(doc):
            # Materialize the per-doc generator on the worker so image LLM /
            # attachment I/O overlap. All state mutation stays on main thread.
            return doc, list(self._process_document(doc))

        executor = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="indexer-doc",
        )
        try:
            # Unordered dispatch: results flow through as they complete, so a
            # single slow document (large PDF vision parse, big attachment)
            # cannot leave the other workers idle. Doc order is not required —
            # add_documents writes chunks independently and _reduce_duplicates
            # already ran upstream.
            in_flight: set = set()
            doc_iter = iter(documents)
            for _ in range(workers):
                try:
                    in_flight.add(executor.submit(_work, next(doc_iter)))
                except StopIteration:
                    break
            while in_flight:
                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in done:
                    document, deps = future.result()
                    try:
                        in_flight.add(executor.submit(_work, next(doc_iter)))
                    except StopIteration:
                        pass
                    yield from self._emit_document_with_deps(document, deps)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _emit_document_with_deps(self, document: Document, deps: List[Document]):
        """Yield dependents (with parent-refs set) then the parent with merged
        dependent_docs metadata. Shared body of serial + parallel paths — keeps
        the yield contract identical."""
        # Build a case-insensitive lookup for important metadata keys
        meta = document.metadata
        meta_lower = {k.lower(): v for k, v in meta.items()}

        doc_id = (
                meta_lower.get('id') or
                meta_lower.get('path') or
                meta_lower.get('name') or
                meta_lower.get('file_path') or
                meta_lower.get('source') or
                'unknown'
        )
        doc_display = {
            k: meta_lower.get(k)
            for k in ('id', 'name', 'path', 'link', 'created', 'updated_on')
            if meta_lower.get(k) is not None
        }
        logger.debug(f"_collect_dependencies: processing document — {doc_display}")

        doc_name = self._extract_doc_name(meta)
        self._log_tool_event(message=f"Collecting the dependencies for document "
                                     f"'{doc_name}' (ID: '{doc_id}') to collect dependencies if any...")

        parent_id = document.metadata.get('id', None)
        parent_updated_on = document.metadata.get('updated_on')
        collected_dep_ids = []

        for dep in deps:
            dep_id = dep.metadata.get('id', '')
            if dep_id:
                collected_dep_ids.append(dep_id)
            dep.metadata[IndexerKeywords.PARENT.value] = parent_id
            dep.metadata[DEPENDENT_DOC_META_KEY] = True
            if parent_updated_on is not None:
                dep.metadata.setdefault('updated_on', parent_updated_on)
            yield dep

        existing_deps = document.metadata.get(IndexerKeywords.DEPENDENT_DOCS.value, '')
        collected_deps_str = ';'.join(collected_dep_ids)

        if existing_deps and collected_deps_str:
            document.metadata[IndexerKeywords.DEPENDENT_DOCS.value] = f"{existing_deps};{collected_deps_str}"
        elif collected_deps_str:
            document.metadata[IndexerKeywords.DEPENDENT_DOCS.value] = collected_deps_str
        # else: keep existing_deps as-is (or empty)

        yield document

    def _clean_metadata(self, documents: Generator[Document, None, None]):
        for document in documents:
            remove_keys = self._remove_metadata_keys()
            for key in remove_keys:
                document.metadata.pop(key, None)
            yield document

    def _read_indexed_data_once(self, index_name: str) -> Dict[str, Dict[str, Any]]:
        run = getattr(self, "_index_run", None)
        if run is None:
            return self._get_indexed_data(index_name)
        if run.indexed_data is None:
            run.indexed_data = self._get_indexed_data(index_name)
        return run.indexed_data

    @staticmethod
    def _every_row_carries(entry: Dict[str, Any], identity: str) -> bool:
        stored = entry.get('blob_shas') or []
        return bool(stored) and all(row_identity == identity for row_identity in stored)

    def _collect_unchanged_identities(self, indexed_data: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
        identities = {}
        for key, entry in indexed_data.items():
            stored = entry.get('blob_shas') or []
            unanimous = stored[0] if stored else None
            if unanimous and all(identity == unanimous for identity in stored):
                identities[key] = unanimous
        return identities

    def _note_identity_backfill(self, document: Document, entry: Dict[str, Any]):
        return

    def _flush_identity_backfill(self, only_when_full: bool = False):
        run = getattr(self, "_index_run", None)
        if run is None or not run.identity_backfill:
            return
        if only_when_full and len(run.identity_backfill) < IDENTITY_STAMP_BATCH_SIZE:
            return
        try:
            self.vector_adapter.stamp_code_identity(self, run.identity_backfill)
        except Exception as e:
            logger.error(
                f"Could not stamp the content identity onto already indexed rows, so the "
                f"unchanged-file skip stays disarmed for this index: {e}"
            )
        finally:
            run.identity_backfill = {}

    def _record_index_source(self, location: Optional[str] = None, url: Optional[str] = None):
        """Record the target this run resolved, for its report."""
        run = getattr(self, "_index_run", None)
        if run is not None:
            run.source_info = build_source_info(self.index_source_type, location=location, url=url)

    def _chunk_source_location(self, metadata: Dict[str, Any]) -> Optional[str]:
        return None

    def _chunk_source_url(self, metadata: Dict[str, Any]) -> Optional[str]:
        return None

    def _chunk_source_id(self, metadata: Dict[str, Any]) -> Optional[str]:
        return metadata.get('id')

    def _with_source_info(self, docs: Any) -> Any:
        """Attach where each found chunk came from, built from the chunk's own metadata."""
        if not isinstance(docs, list):
            return docs
        for doc in docs:
            metadata = doc.get('metadata') if isinstance(doc, dict) else None
            if isinstance(metadata, dict):
                doc['metadata'] = {**metadata, SOURCE_INFO_KEY: build_source_info(
                    self.index_source_type,
                    location=self._chunk_source_location(metadata),
                    url=self._chunk_source_url(metadata),
                    item_id=self._chunk_source_id(metadata),
                )}
        return docs

    def _queue_unchanged_restamp(self, indexed_data: Dict[str, Dict[str, Any]], unchanged_keys: Set[str]):
        return

    def _restamp_unchanged_rows(self):
        """Write this run's source target onto its unchanged rows, once the run's corpus is published."""
        run = getattr(self, "_index_run", None)
        if run is None or not run.source_restamp_ids:
            return
        try:
            self.vector_adapter.stamp_source_target(self, run.source_restamp_ids, run.source_target)
        except Exception as e:
            logger.error(f"Could not stamp the repository and branch onto unchanged rows: {e}")
        finally:
            run.source_restamp_ids = []

    def _adopt_preskipped_keys(self):
        run = getattr(self, "_index_run", None)
        if run is None:
            return
        for key in run.preskipped_keys:
            run.seen_keys.add(key)
            if key not in run.resumed_files:
                self._track_document_unchanged(key)

    def _reduce_duplicates(
            self,
            documents: Generator[Any, None, None],
            index_name: str,
            log_msg: str = "Verification of documents to index started",
            *,
            indexed_data: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Generator[Document, None, None]:
        """Generic duplicate reduction logic for documents."""
        self._ensure_vectorstore_initialized()
        self._log_tool_event(log_msg, tool_name="index_documents")
        if indexed_data is None:
            indexed_data = self._get_indexed_data(index_name)
        indexed_keys = set(indexed_data.keys())
        run = getattr(self, "_index_run", None)
        staging = self._staging_active()
        if not indexed_keys:
            self._log_tool_event("Vectorstore is empty, indexing all incoming documents", tool_name="index_documents")
            yield from documents
            self._adopt_preskipped_keys()
            return

        docs_to_remove = set()
        unchanged_keys = set()
        # clean_index means the unchanged-skip is disabled — every visited doc is
        # nominated for a full rebuild — while the dedup pass itself still runs:
        # nomination and the seen-keys record only exist at visit time.
        skip_unchanged = not (staging and run.clean_index)

        for document in documents:
            key = self.key_fn(document)
            key = key if isinstance(key, str) else str(key)
            if run is not None:
                run.seen_keys.add(key)
            if key in indexed_keys and index_name == indexed_data[key]['metadata'].get('collection'):
                if skip_unchanged and self.compare_fn(document, indexed_data[key]):
                    unchanged_keys.add(key)
                    self._note_identity_backfill(document, indexed_data[key])
                    self._flush_identity_backfill(only_when_full=True)
                    if hasattr(self, '_track_document_unchanged'):
                        self._track_document_unchanged(
                            document.metadata.get('path')
                            or document.metadata.get('name')
                            or key
                        )
                    continue
                yield document
                removal_ids = self.remove_ids_fn(indexed_data, key)
                if staging:
                    # Nominations are staged, never deleted here: they enter the
                    # promote set only once the doc's replacement chunks actually
                    # flushed (or the doc legitimately produced zero chunks).
                    if key != IDLESS_STAGING_KEY:
                        run.staged_removal_ids.setdefault(key, set()).update(
                            str(removal_id) for removal_id in removal_ids
                        )
                else:
                    docs_to_remove.update(removal_ids)
            else:
                yield document

        self._adopt_preskipped_keys()
        self._flush_identity_backfill()
        if run is not None:
            unchanged_keys |= run.preskipped_keys - run.resumed_files
        self._queue_unchanged_restamp(indexed_data, unchanged_keys)

        if staging:
            run.orphan_candidate_ids, run.orphan_candidate_doc_count = (
                self._collect_orphan_candidates(indexed_data, run.seen_keys)
            )
        if docs_to_remove:
            self._log_tool_event(
                f"Removing {len(docs_to_remove)} documents from vectorstore that are already indexed with different updated_on.",
                tool_name="index_documents"
            )
            self.vectorstore.delete(ids=list(docs_to_remove))
    
    def _get_indexed_data(self, index_name: str):
        raise NotImplementedError("Subclasses must implement this method")

    def key_fn(self, document: Document):
        raise NotImplementedError("Subclasses must implement this method")

    def compare_fn(self, document: Document, idx):
        raise NotImplementedError("Subclasses must implement this method")
    
    def remove_ids_fn(self, idx_data, key: str):
        raise NotImplementedError("Subclasses must implement this method")

    @tool_group('read')
    def list_indexes(self):
        """Lists all indexes in the vector store."""
        return super().list_collections()

    @tool_group('delete')
    def remove_index(self, index_name: str):
        """Removes the named index and all of its indexed data from the vector store."""
        if not index_name or not str(index_name).strip():
            raise ToolException(
                f"remove_index requires a non-empty 'index_name'. {self._available_indexes_note()}"
            )

        deleted_count = super()._clean_collection(index_name=index_name, including_index_meta=True)

        if deleted_count == 0:
            raise ToolException(f"Index '{index_name}' not found. {self._available_indexes_note()}")

        self._emit_index_data_removed_event(index_name)
        return (f"Index '{index_name}' has been removed from the vector store.\n"
                f"{self._available_indexes_note()}")

    def _list_source_items(self, index_configuration: dict[str, Any]) -> index_change_check.SourceListing:
        """List the source with the scope of the saved index configuration.

        A toolkit that overrides this gets the `check_for_changes` tool. The listing
        must read metadata only, never file content.
        """
        raise NotImplementedError("This toolkit cannot list its source")

    def _has_source_listing(self) -> bool:
        return type(self)._list_source_items is not BaseIndexerToolkit._list_source_items

    def _indexed_item(self, key: str, entry: dict[str, Any],
                      listing: index_change_check.SourceListing) -> index_change_check.ListedItem:
        """One indexed base row, in the shape of the source listing; `listing` is the one being compared."""
        metadata = entry.get('metadata') or {}
        name = str(metadata.get('name') or '')
        return index_change_check.ListedItem(
            key=key, name=name, path=str(metadata.get('path') or name), marker=self._stored_marker(metadata),
        )

    def _stored_marker(self, metadata: dict[str, Any]) -> str:
        """The change marker of a stored row. Must match what the listing gives for the same item."""
        return str(metadata.get('updated_on') or '')

    def _document_marker(self, document: Document) -> str:
        """The change marker of a base document the loader yielded."""
        return self._stored_marker(document.metadata)

    def _is_unchecked_row(self, entry: dict[str, Any], index_configuration: dict[str, Any] | None = None) -> bool:
        """True for a base row that the source listing does not cover; the check leaves it out.

        ``index_configuration`` is the saved configuration of the index, for a toolkit whose settings
        decide which rows its listing covers.
        """
        return False

    def _describe_unchecked_rows(self, listing: index_change_check.SourceListing,
                                 index_configuration: dict[str, Any], rows: list[dict[str, Any]]) -> None:
        """Fit the listing's unchecked texts to the rows the check left out; the listing alone cannot see them."""

    def _run_scope_keys(self, index_configuration: dict[str, Any]) -> dict[str, Any] | None:
        """The keys of an index configuration that decide which source items a run covers.

        None means the toolkit does not track a scope. The name differs from `_index_scope`
        on purpose: the Confluence wrapper already defines that one with another signature.
        """
        return None

    @tool_group('read')
    def check_for_changes(self, index_name: str):
        """Compares the source with an existing index and reports which items were added, changed or removed.

        It reads the source listing and the stored index only: nothing is indexed, deleted or rewritten.
        The status is `up_to_date`, `add_only`, `needs_clean_reindex`, or `incomplete` when the source
        listing cannot be trusted (a file limit, a failed listing page, ids that do not match the index,
        or an empty listing of an index that holds items).
        """
        if not index_name or not str(index_name).strip():
            raise ToolException(
                f"check_for_changes requires a non-empty 'index_name'. {self._available_indexes_note()}"
            )
        if not self._has_source_listing():
            raise ToolException("This toolkit cannot check an index for changes.")
        index_meta = super().get_index_meta(index_name)
        if not index_meta:
            raise ToolException(f"Index '{index_name}' not found. {self._available_indexes_note()}")
        run_stopped = False
        if (index_meta.get("metadata") or {}).get("state") == IndexerKeywords.INDEX_META_IN_PROGRESS.value:
            run_stopped = self._index_run_looks_stopped(index_meta.get("metadata") or {})
            if not run_stopped:
                # A run publishes its rows in steps, so a check now could report a half-published index.
                raise ToolException(
                    f"Index '{index_name}' is being indexed now. Run check_for_changes when the run ends. "
                    "If the run has stopped, start a new index run to recover the index."
                )
        configuration = self._stored_index_configuration(index_meta.get("metadata") or {})
        if not configuration:
            raise ToolException(
                f"Index '{index_name}' has no saved indexing configuration, so the source cannot be "
                f"listed. Run index_data first. {self._available_indexes_note()}"
            )
        listing = self._list_source_items(configuration)
        self._add_scope_blocker(listing, configuration, index_meta.get("metadata") or {})
        indexed_data = self._get_indexed_data(index_name)
        dependent_keys = self._dependent_keys(indexed_data)
        indexed: dict[str, index_change_check.ListedItem] = {}
        excluded_rows: list[dict[str, Any]] = []
        for key, entry in indexed_data.items():
            if not self._is_base_row(key, entry, dependent_keys):
                continue
            if self._is_unchecked_row(entry, configuration):
                excluded_rows.append(entry)
                continue
            indexed[key] = self._indexed_item(key, entry, listing)
        unindexed = self._stored_unindexed_items(index_meta.get("metadata") or {})
        comparison = index_change_check.compare(listing, indexed, unindexed)
        if run_stopped:
            comparison.warnings.append(
                "the last index run stopped before it finished; the check read the last published rows")
        unindexed_recorded = unindexed is not None
        self._describe_unchecked_rows(listing, configuration, excluded_rows)
        return index_change_check.build_report(
            index_name, comparison, listing, unindexed_recorded, len(excluded_rows)
        )

    def _index_run_looks_stopped(self, metadata: dict[str, Any]) -> bool:
        """True when a staged run has sent no heartbeat for the disconnect timeout, so its worker is gone.

        A staged run writes `updated_on` to the meta row every minute and keeps its rows invisible
        until it publishes, so the last published rows can still be read. An adapter without run
        staging sends no heartbeat, so nothing there proves a run stopped.
        """
        if not getattr(getattr(self, "vector_adapter", None), "supports_run_staging", False):
            return False
        raw_tick = metadata.get("updated_on")
        if raw_tick is None:
            return False
        try:
            last_tick = float(raw_tick)
        except (TypeError, ValueError):
            return False
        return time.time() - last_tick > self._read_disconnected_timeout(metadata)

    def _add_scope_blocker(self, listing: index_change_check.SourceListing, configuration: dict[str, Any],
                           metadata: dict[str, Any]):
        """Name the scope cause when the next full run cannot confirm which source items are gone."""
        current = self._run_scope_keys(configuration)
        if current is None:
            return
        stored = self._stored_last_run_scope(metadata)
        if stored is None:
            listing.attest_blockers.append("no earlier run recorded its scope")
        elif stored != current:
            listing.attest_blockers.append("the saved scope differs from the last run")

    def _available_indexes_note(self) -> str:
        try:
            return f"Available indexes: {serialize_tool_result(self.list_indexes())}"
        except ToolException as error:
            return f"Could not list the available indexes: {error}"

    def _build_collection_filter(self, filter: dict | str, index_name: str = "") -> dict:
        """Builds a filter for the collection based on the provided suffix."""

        filter = filter if isinstance(filter, dict) else json.loads(filter)
        if index_name:
            filter.update({"collection": {
                "$eq": index_name.strip()
            }})

        # Exclude index meta documents from search results
        exclusions: List[dict] = [
            {"$or": [
                {"type": {"$exists": False}},
                {"type": {"$ne": IndexerKeywords.INDEX_META_TYPE.value}}
            ]}
        ]
        pending_run_ids = self.get_pending_run_ids(index_name.strip() if index_name else "")
        if pending_run_ids:
            # A bare $nin is NULL-false for rows without the key — the
            # $exists:False disjunct is what keeps every legacy row visible.
            exclusions.append({"$or": [
                {IndexerKeywords.RUN_ID.value: {"$exists": False}},
                {IndexerKeywords.RUN_ID.value: {"$nin": pending_run_ids}}
            ]})

        if filter:
            filter = {"$and": [filter, *exclusions]}
        else:
            filter = exclusions[0] if len(exclusions) == 1 else {"$and": exclusions}
        return filter

    @tool_group('read')
    def search_index(self,
                     query: str,
                     index_name: str = "",
                     filter: dict | str = {}, cut_off: float = DEFAULT_CUT_OFF,
                     search_top: int = 10, reranker: dict = {},
                     full_text_search: Optional[Dict[str, Any]] = None,
                     reranking_config: Optional[Dict[str, Dict[str, Any]]] = None,
                     extended_search: Optional[List[str]] = None,
                     output_fields: Optional[List[str]] = None,
                     **kwargs):
        """Searches indexed documents in the vector store.

        Args:
            query: Search query string.
            index_name: Collection/index name to search in.
            filter: Filter criteria for search.
            cut_off: Minimum similarity score threshold.
            search_top: Maximum number of results to return.
            reranker: Legacy reranking configuration.
            full_text_search: Full-text search configuration.
            reranking_config: Advanced reranking configuration.
            extended_search: Extended search chunk types.
            output_fields: Fields to include in output. Supports:
                - "page_content": document content
                - "score": similarity score
                - "metadata": all metadata fields
                - "metadata.<field>": specific metadata field (e.g., "metadata.source")
                If None or empty list, returns all fields (backward compatible).
                If all specified fields are invalid, returns all fields.

        Returns:
            List of documents with requested fields, or error message string.
        """
        available_indexes = self.list_indexes()
        if index_name and index_name not in available_indexes:
            return f"Index '{index_name}' not found. Available indexes: {serialize_tool_result(available_indexes)}"

        filter = self._build_collection_filter(filter, index_name)
        found_docs = super().search_documents(
            query,
            doctype=self.doctype,
            filter=filter,
            cut_off=cut_off,
            search_top=search_top,
            reranker=reranker,
            full_text_search=full_text_search,
            reranking_config=reranking_config,
            extended_search=extended_search
        )

        found_docs = self._with_source_info(found_docs)
        # Apply field filtering if specified (non-empty list)
        if output_fields and isinstance(found_docs, list):
            found_docs = self._filter_result_fields(found_docs, output_fields)

        return found_docs if found_docs else f"No documents found by query '{query}' and filter '{filter}'"

    def _filter_result_fields(
        self,
        docs: List[Dict[str, Any]],
        include_fields: List[str]
    ) -> List[Dict[str, Any]]:
        """Filter document results to include only specified fields.

        Args:
            docs: List of document dicts with page_content, metadata, score.
            include_fields: Fields to include. Supports:
                - "page_content", "score", "metadata" (top-level)
                - "metadata.<field>" (specific metadata field, split by first dot only)

        Returns:
            Filtered list of documents. If no valid fields found, returns original docs.
        """
        if not include_fields or not docs:
            return docs

        # Parse field specifications
        top_level_fields = set()  # page_content, score, metadata
        metadata_fields = set()   # specific metadata fields (without "metadata." prefix)
        include_full_metadata = False

        for field in include_fields:
            if field == "metadata":
                include_full_metadata = True
            elif field.startswith("metadata."):
                # Split by first dot only: "metadata.config.timeout" -> "config.timeout"
                metadata_field = field.split(".", 1)[1] if len(field) > 9 else None
                if metadata_field:
                    metadata_fields.add(metadata_field)
            elif field in ("page_content", "score"):
                top_level_fields.add(field)

        # If no valid fields specified, return original docs (backward compatible)
        if not top_level_fields and not include_full_metadata and not metadata_fields:
            return docs

        filtered_docs = []
        any_field_found = False

        for doc in docs:
            filtered = {}

            # Include top-level fields
            if "page_content" in top_level_fields and "page_content" in doc:
                filtered["page_content"] = doc["page_content"]
                any_field_found = True

            if "score" in top_level_fields and "score" in doc:
                filtered["score"] = doc["score"]
                any_field_found = True

            # Handle metadata
            if include_full_metadata:
                if "metadata" in doc:
                    filtered["metadata"] = doc["metadata"]
                    any_field_found = True
            elif metadata_fields:
                if "metadata" in doc and doc["metadata"]:
                    filtered_metadata = {}
                    for mfield in metadata_fields:
                        if mfield in doc["metadata"]:
                            filtered_metadata[mfield] = doc["metadata"][mfield]
                            any_field_found = True

                    if filtered_metadata:
                        filtered["metadata"] = filtered_metadata

            filtered_docs.append(filtered)

        # If no valid fields were actually found in any doc, return original docs
        if not any_field_found:
            return docs

        return filtered_docs

    @tool_group('read')
    def stepback_search_index(self,
                     query: str,
                     messages: List[Dict[str, Any]] = [],
                     index_name: str = "",
                     filter: dict | str = {}, cut_off: float = DEFAULT_CUT_OFF,
                     search_top: int = 10, reranker: dict = {},
                     full_text_search: Optional[Dict[str, Any]] = None,
                     reranking_config: Optional[Dict[str, Dict[str, Any]]] = None,
                     extended_search: Optional[List[str]] = None,
                     **kwargs):
        """ Searches indexed documents in the vector store."""
        filter = self._build_collection_filter(filter, index_name)
        found_docs = super().stepback_search(
            query,
            messages,
            self.doctype,
            filter=filter,
            cut_off=cut_off,
            search_top=search_top,
            full_text_search=full_text_search,
            reranking_config=reranking_config,
            extended_search=extended_search
        )
        found_docs = self._with_source_info(found_docs)
        return f"Found {len(found_docs)} documents matching the query\n{json.dumps(found_docs, indent=4)}" if found_docs else "No documents found matching the query."

    @tool_group('read')
    def stepback_summary_index(self,
                     query: str,
                     messages: List[Dict[str, Any]] = [],
                     index_name: str = "",
                     filter: dict | str = {}, cut_off: float = DEFAULT_CUT_OFF,
                     search_top: int = 10, reranker: dict = {},
                     full_text_search: Optional[Dict[str, Any]] = None,
                     reranking_config: Optional[Dict[str, Dict[str, Any]]] = None,
                     extended_search: Optional[List[str]] = None,
                     **kwargs):
        """ Generates a summary of indexed documents using stepback technique."""

        filter = self._build_collection_filter(filter, index_name)
        return super().stepback_summary(
            query, 
            messages, 
            self.doctype, 
            filter=filter, 
            cut_off=cut_off, 
            search_top=search_top,
            full_text_search=full_text_search, 
            reranking_config=reranking_config, 
            extended_search=extended_search
        )
    
    def _resolve_initiator(self) -> Optional[str]:
        """Raw initiator value for the current run ('schedule', 'user', 'llm', ...).

        Reads the initiator hint from (in order):
          1. ``self._index_meta_config["initiator"]`` — set by callers of ``index_data`` via
             the ``_initiator`` kwarg (see ``index_data``).
          2. ``self._runnable_config["metadata"]["initiator"]`` — set by the pylon
             indexer worker on the RunnableConfig.metadata before invoking the tool.
          3. The ambient LangChain runnable config (contextvar-based propagation).
        """
        def _pluck(config):
            if not isinstance(config, dict):
                return None
            metadata = config.get("metadata")
            if isinstance(metadata, dict) and metadata.get("initiator"):
                return metadata.get("initiator")
            return None

        candidate = None
        cfg = getattr(self, "_index_meta_config", None)
        if isinstance(cfg, dict):
            candidate = cfg.get("initiator")
        if not candidate:
            candidate = _pluck(self._runnable_config)
        if not candidate:
            try:
                from langchain_core.runnables.config import var_child_runnable_config
                ambient = var_child_runnable_config.get()
                candidate = _pluck(ambient) if ambient else None
            except (ImportError, LookupError) as e:
                logger.debug(f"Ambient runnable config unavailable, skipping initiator lookup: {e}")
                candidate = None
        if candidate is None:
            return None
        return str(candidate).strip() or None

    def _is_scheduled_run(self) -> bool:
        """Return True when the current indexing run was triggered by the platform scheduler."""
        initiator = self._resolve_initiator()
        return initiator is not None and initiator.lower() == "schedule"

    def _attest_loader_completion(self):
        """Record that the loader enumerated the whole source, not a partial page."""
        run = getattr(self, "_index_run", None)
        if run is not None:
            run.loader_attested = True

    def _loader_confirmed_empty_source(self) -> bool:
        run = getattr(self, "_index_run", None)
        return bool(self.loader_attests_completion and run is not None and run.loader_attested)

    def _has_previous_index_run(self) -> bool:
        """True when this index was already built before the current run started."""
        return getattr(self, "_index_meta_config", {}).get("previous_runs", 0) > 0

    def _count_completed_runs(self, metadata: Dict[str, Any]) -> int:
        """Number of runs that finished with a usable index.

        Counting every non-'created' entry would also count in-progress markers, and the
        platform pre-creates one before the first run ever starts — which made a first
        indexing look like a reindex on every surface that asks.
        """
        history_raw = metadata.get("history", "[]")
        try:
            history = json.loads(history_raw) if history_raw and history_raw.strip() else []
        except (json.JSONDecodeError, TypeError):
            return 0
        if not isinstance(history, list):
            return 0
        return len([
            entry for entry in history
            if isinstance(entry, dict) and entry.get("state") in COMPLETED_INDEX_STATES
        ])

    @staticmethod
    def _stored_index_configuration(metadata: dict[str, Any]) -> dict[str, Any] | None:
        """The saved index configuration as a dict, or None when it is missing or unreadable.

        `add_documents` writes the meta row with its dict values as JSON strings, so the
        vector store hands the configuration back as a string.
        """
        configuration = metadata.get("index_configuration")
        if isinstance(configuration, str):
            try:
                configuration = json.loads(configuration)
            except json.JSONDecodeError:
                return None
        return configuration if isinstance(configuration, dict) else None

    @staticmethod
    def _stored_last_run_scope(metadata: dict[str, Any]) -> dict[str, Any] | None:
        """The scope of the last successful run, or None when no run recorded one."""
        return BaseIndexerToolkit._stored_run_fact(metadata, "last_run_scope")

    @staticmethod
    def _stored_unindexed_items(metadata: dict[str, Any]) -> dict[str, str] | None:
        """The skipped items of the last successful run, or None when no run recorded them."""
        return BaseIndexerToolkit._stored_run_fact(metadata, "unindexed_items")

    @staticmethod
    def _stored_run_fact(metadata: dict[str, Any], key: str) -> dict[str, Any] | None:
        """A fact of the last successful run (`last_run_scope`, `unindexed_items`), or None.

        The platform rebuilds the row at every dispatch and keeps only its own keys and the
        history, so the row key is gone by the time a run starts. The history entry of the
        successful run still carries the fact. The row holds it as a JSON string.
        """
        value = metadata.get(key)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                value = None
        if isinstance(value, dict):
            return value
        history_raw = metadata.get("history")
        if not isinstance(history_raw, str) or not history_raw.strip():
            return None
        try:
            history = json.loads(history_raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(history, list):
            return None
        for entry in reversed(history):
            if (isinstance(entry, dict) and entry.get("state") in COMPLETED_INDEX_STATES
                    and isinstance(entry.get(key), dict)):
                return entry[key]
        return None

    def index_meta_init(self, index_name: str, index_configuration: dict[str, Any]):
        from ..runtime.langchain.interfaces.llm_processor import add_documents
        self._ensure_vectorstore_initialized()
        run = getattr(self, "_index_run", None)
        staging = self._staging_active()
        if staging:
            self._ensure_index_runs_table()
        index_meta = super().get_index_meta(index_name)
        initiator = self._resolve_initiator()
        if run is not None:
            run.meta_existed = bool(index_meta)
            run.last_run_scope = self._stored_last_run_scope((index_meta or {}).get("metadata") or {})
            run.run_scope = self._run_scope_keys(index_configuration)
        if not index_meta:
            self._log_tool_event(
                f"There is no existing index_meta for collection '{index_name}'. Initializing it.",
                tool_name="index_data"
            )
            if staging:
                # Fresh init: no meta row exists yet, so no guard can flip it and
                # registration needs no meta lock; registering before the row is
                # created closes the two-simultaneous-first-calls race.
                # The reclaim sweep still has to run first, with the default
                # timeout since there is no meta row to read one from: a pending
                # row can outlive its meta row (crash before the row is written,
                # or an index removal) and would otherwise refuse this name for good.
                stale_before = time.time() - run.disconnected_timeout
                claimed_run_id = self._claim_adoptable_run(index_name, stale_before)
                self.vector_adapter.sweep_stale_index_runs(
                    self, index_name, stale_before, except_run_id=claimed_run_id
                )
                self._register_index_run(index_name, task_id=None, meta_lock_id=None)
                self._adopt_claimed_run(index_name, claimed_run_id)
            created_on = time.time()
            metadata = {
                "collection": index_name,
                "type": IndexerKeywords.INDEX_META_TYPE.value,
                "indexed": 0,
                "updated": 0,
                "state": IndexerKeywords.INDEX_META_IN_PROGRESS.value,
                "index_configuration": index_configuration,
                "created_on": created_on,
                "updated_on": created_on,
                "task_id": None,
                "conversation_id": None,
                "toolkit_id": self.toolkit_id,
                "initiator": initiator,
                "reindex": False,
                # Initialize error field to keep track of the latest failure reason if any
                "error": None,
            }
            created_entry = {**metadata, "state": IndexerKeywords.INDEX_META_CREATED.value}
            metadata["history"] = json.dumps([created_entry, metadata])
            index_meta_doc = Document(page_content=f"{IndexerKeywords.INDEX_META_TYPE.value}_{index_name}", metadata=metadata)
            add_documents(vectorstore=self.vectorstore, documents=[index_meta_doc])
            if staging:
                refreshed_meta = super().get_index_meta(index_name)
                run.meta_id = refreshed_meta.get("id") if refreshed_meta else None
        else:
            # Reindex: the collection already has an index_meta row. Reset it to
            # in_progress with a fresh created_on so the start event (emitted right after)
            # carries state=in_progress instead of the previous run's terminal state.
            # Without this the platform's reconcile-on-stop registry never populates for a
            # reindex (it only registers on in_progress), so a stopped reindex stays stuck.
            now = time.time()
            metadata = copy.deepcopy(index_meta.get("metadata", {}))
            if staging:
                run.meta_id = index_meta.get("id")
                run.disconnected_timeout = self._read_disconnected_timeout(metadata)
                # Order is normative: reclaim sweep BEFORE registration (the
                # partial unique index has no staleness carve-out, so an unswept
                # dead pending row would refuse every later run forever), and
                # registration BEFORE the reset write below — a REFUSED run must
                # never rewrite the live run's created_on/history, which core's
                # Stop and task-id corroborations key on.
                # Adoption claims the interrupted run before the sweep can reclaim it, and
                # re-stamps its rows only after registration: until the live run row
                # exists, rows carrying its id would match no pending run and so would be
                # visible to every reader.
                stale_before = time.time() - run.disconnected_timeout
                claimed_run_id = self._claim_adoptable_run(index_name, stale_before)
                self.vector_adapter.sweep_stale_index_runs(
                    self, index_name, stale_before, except_run_id=claimed_run_id
                )
                self._register_index_run(
                    index_name,
                    task_id=metadata.get("task_id"),
                    meta_lock_id=index_meta.get("id"),
                )
                self._adopt_claimed_run(index_name, claimed_run_id)
            metadata["initiator"] = initiator
            metadata["reindex"] = self._count_completed_runs(metadata) > 0
            previous_state = metadata.get("state")
            metadata["state"] = IndexerKeywords.INDEX_META_IN_PROGRESS.value
            metadata["created_on"] = now
            metadata["updated_on"] = now
            metadata["error"] = None
            # Both describe the PREVIOUS run. Carrying them over would make a failed or
            # stopped reindex render last run's successful summary verbatim.
            metadata["report"] = None
            metadata["skipped"] = None
            # A terminal previous state means task_id is a leftover of a finished run —
            # keeping it would make the platform's reconcile guard skip the row on Stop.
            # An in_progress row was pre-created by the platform for THIS run: clearing
            # it loses the only reliable stamp (the one-shot platform re-stamp races our
            # full-row writes) and permanently disables the UI Stop button.
            if previous_state != IndexerKeywords.INDEX_META_IN_PROGRESS.value:
                metadata["task_id"] = None
                metadata["conversation_id"] = None
                # No dispatch saved this run's settings on a terminal row. On an in_progress row
                # the platform copy stays: it holds the secret templates, not resolved values.
                metadata["index_configuration"] = index_configuration
            # Append a new run entry to history (like fresh-init records the run) instead of
            # leaving history[-1] pointing at the previous run's terminal state; also makes
            # is_reindex (len(history) > 1) correct for this run.
            history_raw = metadata.pop("history", "[]")
            try:
                history = json.loads(history_raw) if history_raw and history_raw.strip() else []
                if not isinstance(history, list):
                    history = []
            except (json.JSONDecodeError, TypeError):
                history = []
            # history key already popped -> no nesting; the latest-run keys stay out of the entry
            history.append({k: v for k, v in metadata.items() if k not in LATEST_RUN_META_KEYS})
            metadata["history"] = json.dumps(history)
            index_meta_doc = Document(
                page_content=index_meta.get("content", f"{IndexerKeywords.INDEX_META_TYPE.value}_{index_name}"),
                metadata=metadata,
            )
            add_documents(vectorstore=self.vectorstore, documents=[index_meta_doc], ids=[index_meta.get("id")])
        # The history already holds this run's in-progress entry, so this counts
        # strictly the runs before it. Captured here to avoid a second read later.
        if not hasattr(self, "_index_meta_config"):
            self._index_meta_config: Dict[str, Any] = {}
        self._index_meta_config["previous_runs"] = self._count_completed_runs(metadata)

    def index_meta_update(self, index_name: str, state: str, result: int, error: Optional[str] = None,
                          skipped: Optional[Dict] = None, docs_count: Optional[int] = None,
                          report: dict | None = None,
                          last_run_scope: dict[str, Any] | None = None,
                          unindexed_items: dict[str, str] | None = None,
                          relation_map: dict[str, Any] | None = None,
                          run_facts: dict[str, Any] | None = None):
        """Patch the SDK-owned keys of the `index_meta` document.

        Mid-run progress no longer comes through here — it rides the run
        heartbeat, which reports a moving chunk count without an embedding call
        and without rewriting keys the platform owns.

        Args:
            index_name: Index name to update meta for.
            state: New state value for the `index_meta` record.
            result: Number of processed documents to store in the `updated` field.
            error: Optional error message to record when the state represents a failed index.
            skipped: Optional dictionary containing skipped items data from indexing stats.
            report: Optional canonical indexing report for this run. When present and not an
                    error report it also derives the persisted totals, so the numbers can
                    never contradict the breakdown rendered next to them.
            last_run_scope: Scope keys of a successful run; a failed run passes none, so the
                    stored value of the last good run stays.
            unindexed_items: Base documents of a successful run that ended with no row,
                    `{key: marker}`; None leaves the stored value alone.
            relation_map: Links between the documents of a successful run, as the toolkit
                    built them; None leaves the stored value alone.
            run_facts: Other facts of a successful run, `{key: value}`, stored like the
                    relation map. Only the keys of `RUN_FACT_META_KEYS` are kept.
        """
        accepted_facts = {}
        for name, value in (run_facts or {}).items():
            if name in RUN_FACT_META_KEYS and value is not None:
                accepted_facts[name] = value
            elif name not in RUN_FACT_META_KEYS:
                logger.warning("A run fact with an unknown key was dropped")
        self._ensure_vectorstore_initialized()
        index_meta_raw = super().get_index_meta(index_name)
        from ..runtime.langchain.interfaces.llm_processor import add_documents
        #
        if index_meta_raw:
            metadata = copy.deepcopy(index_meta_raw.get("metadata", {}))
            # A committed Stop is recorded on THIS row, and that is the only record of
            # it that survives: the run row's own `cancelled` is relabelled `discarded`
            # by discard_run, which accepts a cancelled row and runs immediately before
            # this write on every failure path — so the adapter's cancelled-run guard
            # cannot see it. Reporting the worker's resulting exception as a failure
            # would overwrite the state core's notification fence keys on, turning a
            # deliberate Stop into an "Indexing failed" alert.
            if (state == IndexerKeywords.INDEX_META_FAILED.value
                    and metadata.get("state") == IndexerKeywords.INDEX_META_CANCELLED.value):
                logger.info(
                    f"Skipping FAILED index_meta write for '{index_name}': the run was cancelled"
                )
                return metadata.get("state")
            # indexed_chunks = number of chunks stored in vector store
            metadata["indexed_chunks"] = self.get_indexed_count(index_name)
            metadata["updated"] = result
            # Promote a successful completion to 'scheduled_reindex' when the run was
            # triggered by the platform scheduler AND the index had already been built
            # before. At this point the history still carries the current run as
            # in-progress, so what is counted is strictly the earlier runs.
            if (state == IndexerKeywords.INDEX_META_COMPLETED.value
                    and self._is_scheduled_run()
                    and self._count_completed_runs(metadata) > 0):
                state = IndexerKeywords.INDEX_META_SCHEDULED_REINDEX.value
            metadata["state"] = state
            metadata["updated_on"] = time.time()
            # Attach error if provided, else clear on success
            if error is not None:
                metadata["error"] = error
            elif state == IndexerKeywords.INDEX_META_COMPLETED.value:
                # Clear previous error on successful completion
                metadata["error"] = None
            if report is not None:
                metadata["report"] = json.dumps(report)
            # A JSON string like `history`: core reads row values with `.strip()`.
            if last_run_scope is not None:
                metadata["last_run_scope"] = json.dumps(last_run_scope)
            if unindexed_items is not None:
                # The platform rebuilds the row at each dispatch and keeps the history, so the
                # history entry below is the copy that survives. A second copy in the row would
                # only double the size of the meta row; None also clears a copy that an older
                # version wrote, which `_stored_run_fact` would read before the history.
                metadata["unindexed_items"] = None
            if relation_map is not None:
                # Same reason: the history entry holds the one copy, and it can be large.
                metadata["relation_map"] = None
            for name in accepted_facts:
                # The history entry holds the one copy, as for the relation map.
                metadata[name] = None
            # Only a sample of each name list is persisted: this blob is copied into
            # every history entry and re-shipped by every indexes-list read. The counts
            # beside it stay exact.
            if skipped is not None:
                metadata["skipped"] = json.dumps(_sample_skipped_payload(skipped))

            successful_report_totals = (
                report.get("totals")
                if report is not None and report.get("status") != IndexingStatus.ERROR.value
                else None
            )
            if successful_report_totals is not None:
                # `indexed` stays unchanged-inclusive: it answers "items currently in
                # the store", not "items indexed this run".
                metadata["total"] = successful_report_totals.get("total", 0)
                metadata["indexed"] = (
                    successful_report_totals.get("indexed", 0)
                    + successful_report_totals.get("unchanged", 0)
                )
            elif report is None and skipped is not None:
                items_processed = skipped.get("items_processed", 0)
                total_skipped = skipped.get("total_skipped", 0)
                total_fetched = skipped.get("total_fetched", 0)

                # Consistent formula for both code and non-code indexers:
                # - total = all items initially fetched/considered from source
                # - indexed = items successfully processed (total - skipped)
                #
                # If total_fetched is set, use it. Otherwise fall back to heuristic:
                # - If total_skipped > items_processed, they're disjoint (code indexer)
                # - Otherwise items_processed includes all fetched items (non-code indexer)
                if total_fetched > 0:
                    # Explicit total_fetched provided
                    metadata["total"] = total_fetched
                    metadata["indexed"] = docs_count if docs_count is not None else total_fetched - total_skipped
                elif total_skipped > items_processed:
                    # Code indexer: items_processed and total_skipped are disjoint
                    metadata["total"] = items_processed + total_skipped
                    metadata["indexed"] = docs_count if docs_count is not None else items_processed
                else:
                    # Non-code indexer: items_processed is all fetched, skipped is subset
                    metadata["total"] = items_processed
                    metadata["indexed"] = docs_count if docs_count is not None else items_processed - total_skipped
            elif report is None:
                # Only a report-less TERMINAL success may equate the doc count
                # with the chunk count.
                if state in COMPLETED_INDEX_STATES:
                    metadata["indexed"] = metadata["indexed_chunks"]
            else:
                # A failed run leaves both counts alone: the store still holds and
                # serves the previous run's documents, so those remain the true counts.
                pass
            #
            history_raw = metadata.pop("history", "[]")
            try:
                history = json.loads(history_raw) if history_raw.strip() else []
                # replace the last history item with updated metadata
                # The latest-run keys describe the row, not one run: a copy in every
                # history entry would be re-shipped by every indexes-list read.
                entry = {k: v for k, v in metadata.items() if k not in LATEST_RUN_META_KEYS}
                # The dispatch reset of the platform drops the row keys but keeps the
                # history, so the successful run's entry is where the facts survive.
                recorded = {"last_run_scope": last_run_scope, "unindexed_items": unindexed_items,
                            "relation_map": relation_map, **accepted_facts}
                recorded = {name: value for name, value in recorded.items() if value is not None}
                entry.update(recorded)
                if history and isinstance(history, list):
                    for older in history[:-1]:
                        if isinstance(older, dict):
                            for name in recorded:
                                older.pop(name, None)
                    history[-1] = entry
                else:
                    history = [entry]
            except (json.JSONDecodeError, TypeError):
                logger.warning(f"Failed to load index history: {history_raw}. Create new with only current item.")
                history = [metadata]
            #
            metadata["history"] = json.dumps(history)
            if getattr(self.vector_adapter, "supports_run_staging", False):
                # `history`, `report` and `skipped` go over as the JSON STRINGS built
                # above. Core reads them back with an unguarded `.strip()`, and a
                # native JSONB value there raises inside its run-start reset, which
                # the platform answers by killing the dispatched task.
                patch = {key: metadata[key] for key in SDK_OWNED_META_KEYS if key in metadata}
                run = getattr(self, "_index_run", None)
                matched = self.vector_adapter.update_index_meta_keys(
                    self, index_meta_raw.get("id"), run.run_id if run is not None else None, patch,
                )
                if not matched:
                    logger.warning(
                        f"index_meta patch for '{index_name}' matched no row: the index was "
                        f"removed, or this run was cancelled and must not revert that."
                    )
            else:
                # No SQL layer to patch through; keep the full-row upsert.
                index_meta_doc = Document(page_content=index_meta_raw.get("content", ""), metadata=metadata)
                add_documents(vectorstore=self.vectorstore, documents=[index_meta_doc], ids=[index_meta_raw.get("id")])
            return state
        return None

    def _emit_index_event(self, index_name: str, error: Optional[str] = None, state: Optional[str] = None):
        """
        Emit custom event for index data operation.

        Args:
            index_name: The name of the index
            error: Error message if the operation failed, None otherwise
            state: Explicit event state; terminal emits always pass it so the
                   state can never be derived from error-presence
        """
        index_meta = super().get_index_meta(index_name)
        
        if not index_meta:
            logger.warning(
                f"No index_meta found for index '{index_name}'. "
                "Cannot emit index event."
            )
            return
        
        metadata = index_meta.get("metadata", {})
        
        # Taken from the count captured at init rather than the current history, which
        # differs between the start and end events of the same run.
        is_reindex = self._has_previous_index_run()

        # Build event message
        event_data = {
            "id": index_meta.get("id"),
            "index_name": index_name,
            "state": state if state is not None else ("failed" if error is not None else metadata.get("state")),
            "error": error,
            "reindex": is_reindex,
            "indexed": metadata.get("indexed", 0),
            "total": metadata.get("total", 0),
            "report": metadata.get("report"),
            "updated": metadata.get("updated", 0),
            # Retention claims downstream key on this live pending-excluded count,
            # never on the remembered reindex flag.
            "indexed_chunks": metadata.get("indexed_chunks", 0),
            "toolkit_id": metadata.get("toolkit_id"),
            "created_at": metadata.get("created_on"),
            "updated_on": metadata.get("updated_on"),
        }
        
        # Emit the event — skip silently when no ambient LangChain run context
        # exists (e.g. standalone script mode), matching the guard in
        # BaseToolApiWrapper._log_tool_event.
        if self._runnable_config is None and not self._has_ambient_runnable_context():
            return
        try:
            dispatch_custom_event("index_data_status", event_data)
            logger.debug(
                f"Emitted index_data_status event for index "
                f"'{index_name}': {event_data}"
            )
        except Exception as e:
            logger.warning(f"Failed to emit index_data_status event: {e}")

    def _emit_index_data_removed_event(self, index_name: str):
        """
        Emit custom event for index data removing.

        Args:
            index_name: The name of the index
            toolkit_id: The toolkit identifier
        """
        # Build event message
        event_data = {
            "index_name": index_name,
            "toolkit_id": self.toolkit_id,
            "project_id": self.elitea.project_id,
        }
        # Emit the event — skip silently when no ambient LangChain run context
        # exists (e.g. standalone script mode).
        if self._runnable_config is None and not self._has_ambient_runnable_context():
            return
        try:
            dispatch_custom_event("index_data_removed", event_data)
            logger.debug(
                f"Emitted index_data_removed event for index "
                f"'{index_name}': {event_data}"
            )
        except Exception as e:
            logger.warning(f"Failed to emit index_data_removed event: {e}")

    @with_tool_groups
    def get_available_tools(self, filter_by_collections: bool = False):
        """
        Returns the standardized vector search tools.

        Args:
            filter_by_collections: When True, only return indexer tools if the toolkit has indexed collections.
                                   This reduces token usage for agents with lazy_tools_mode enabled.
                                   Default is False (always return all indexer tools for UI display).

        When collections exist (or filter_by_collections=False), the following tools are available:
        - index_data: Load data to index
        - list_indexes: List available indexes
        - search_index: Search indexed documents
        - stepback_search_index: Search with stepback technique
        - stepback_summary_index: Generate summary using stepback
        - remove_index: Remove indexed data

        This method constructs the argument schemas for each tool, merging base parameters with any extra parameters
        defined in the subclass. It also handles the special case for chunking tools and their configuration.

        Returns:
            list: List of tool dictionaries with name, ref, description, and args_schema.
        """
        # Only filter by collections when explicitly requested (lazy_tools_mode optimization)
        # By default, always show all tools for UI display
        if filter_by_collections:
            has_collections = self._has_collections()
            if not has_collections:
                logger.debug(f"Toolkit has no collections and filter_by_collections=True, skipping all indexer tools")
                return []
            logger.debug(f"Toolkit has collections, adding all indexer tools")
        else:
            logger.debug(f"filter_by_collections=False, returning all indexer tools")

        index_params = {
            "index_name": (
                str,
                Field(
                    description=f"Index name (max {INDEX_NAME_MAX_LENGTH} characters)",
                    min_length=1, max_length=INDEX_NAME_MAX_LENGTH,
                )
            ),
            "clean_index": (
                Optional[bool],
                Field(default=False,
                      description="Optional flag to rebuild the index by re-processing every document "
                                  "from the source instead of skipping unchanged ones; previously "
                                  "indexed documents the source no longer returns are deleted only "
                                  "when the toolkit confirms a complete source listing, otherwise "
                                  "they may remain searchable")
            ),
            "progress_step": (
                Optional[int],
                Field(default=10, ge=0, le=100, description="Optional step size for progress reporting during indexing")
            ),
        }
        chunking_config = (
            Optional[dict],
            Field(description="Chunking tool configuration", default=loaders_allowed_to_override)
        )

        index_extra_params = self._index_tool_params() or {}
        chunking_tool = index_extra_params.pop("chunking_tool", None)
        if chunking_tool:
            index_params = {
                **index_params,
                "chunking_tool": chunking_tool,
            }
        index_params["chunking_config"] = chunking_config
        index_args_schema = create_model("IndexData", **index_params, **index_extra_params)

        tools = [
            {
                "name": IndexTools.INDEX_DATA.value,
                "mode": IndexTools.INDEX_DATA.value,
                "ref": self.index_data,
                "description": "Loads data to index.",
                "args_schema": index_args_schema,
            },
            {
                "name": IndexTools.LIST_INDEXES.value,
                "mode": IndexTools.LIST_INDEXES.value,
                "ref": self.list_indexes,
                "description": self.list_indexes.__doc__,
                "args_schema": create_model("ListIndexesParams")
            },
            {
                "name": IndexTools.SEARCH_INDEX.value,
                "mode": IndexTools.SEARCH_INDEX.value,
                "ref": self.search_index,
                "description": self.search_index.__doc__,
                "args_schema": BaseSearchParams
            },
            {
                "name": IndexTools.STEPBACK_SEARCH_INDEX.value,
                "mode": IndexTools.STEPBACK_SEARCH_INDEX.value,
                "ref": self.stepback_search_index,
                "description": self.stepback_search_index.__doc__,
                "args_schema": BaseStepbackSearchParams
            },
            {
                "name": IndexTools.STEPBACK_SUMMARY_INDEX.value,
                "mode": IndexTools.STEPBACK_SUMMARY_INDEX.value,
                "ref": self.stepback_summary_index,
                "description": self.stepback_summary_index.__doc__,
                "args_schema": BaseStepbackSearchParams
            },
            {
                "name": IndexTools.REMOVE_INDEX.value,
                "mode": IndexTools.REMOVE_INDEX.value,
                "ref": self.remove_index,
                "description": self.remove_index.__doc__,
                "args_schema": RemoveIndexParams
            },
        ]
        if self._has_source_listing():
            tools.append({
                "name": IndexTools.CHECK_FOR_CHANGES.value,
                "mode": IndexTools.CHECK_FOR_CHANGES.value,
                "ref": self.check_for_changes,
                "description": self.check_for_changes.__doc__,
                "args_schema": CheckForChangesParams,
            })

        return tools
