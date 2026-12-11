"""The Jira change check, and the rule that decides when a full index run may remove issues."""
import re
import time
from unittest.mock import Mock

import pytest
import requests
from atlassian.errors import ApiError
from langchain_core.documents import Document
from langchain_core.tools import ToolException
from requests.exceptions import HTTPError

from elitea_sdk.runtime.tools.vectorstore_base import VectorStoreWrapperBase
from elitea_sdk.runtime.utils.utils import IndexerKeywords
from elitea_sdk.tools import index_change_check as check
from elitea_sdk.tools.chunkers import __all__ as chunkers
from elitea_sdk.tools.utils import content_parser
from elitea_sdk.tools.jira.api_wrapper import JiraApiWrapper
from elitea_sdk.tools.vector_adapters.VectorStoreAdapter import VectorStoreAdapter

INDEX_NAME = "jira"
ALL_ISSUES_JQL = 'created >= "1970-01-01" ORDER BY updated DESC'
META_TYPE = IndexerKeywords.INDEX_META_TYPE.value
JANUARY = "2026-01-01T10:00:00.000+0000"
MARCH = "2026-03-01T10:00:00.000+0000"


class StubJira:
    """Synthetic issues behind the search endpoint of both Jira API versions."""

    url = "https://jira.example/"

    def __init__(self, api_version: str):
        self.api_version = api_version
        self.issues: dict[str, dict] = {}
        self.calls: list[dict] = []
        self.answers_total = True
        self.failure = None
        # Issue ids the page walk misses, as Jira Cloud can for an issue edited while it is read.
        self.skipped: set = set()
        self.confirm_failure = None

    def put(self, issue_id, key, updated=JANUARY, **fields):
        self.issues[str(issue_id)] = {"id": str(issue_id), "key": key, "fields": {
            "summary": f"summary of {key}", "updated": updated, **fields}}

    def resource_url(self, name):
        return f"{self.url}{name}"

    def get(self, url, params=None):
        self.calls.append(dict(params))
        if self.failure:
            raise self.failure
        by_id = re.fullmatch(r"id in \(([\d,]+)\)(?: AND \((.*)\))?", params["jql"], re.DOTALL)
        if by_id:
            if self.confirm_failure == "http":
                raise HTTPError("server error", response=Mock(status_code=500))
            wanted = by_id.group(1).split(",")
            jql = by_id.group(2) or ""
            candidates = [issue for issue_id, issue in self.issues.items() if issue_id in wanted]
        else:
            jql = params["jql"].split(" ORDER BY ")[0]
            candidates = [issue for issue_id, issue in self.issues.items() if issue_id not in self.skipped]
        found = [issue for issue in candidates
                 if not jql.startswith("project = ") or issue["key"].startswith(jql.split()[-1] + "-")]
        start = int(params.get("nextPageToken") or params.get("startAt") or 0)
        end = start + params["maxResults"]
        answer = {"issues": found[start:end]}
        if self.api_version == "3":
            answer["isLast"] = end >= len(found)
            if not answer["isLast"]:
                answer["nextPageToken"] = str(end)
        elif self.answers_total:
            answer["total"] = len(found)
        if by_id and self.confirm_failure == "no-end-proof":
            answer.pop("total", None)
            answer.pop("isLast", None)
        return answer


class PlainAdapter(VectorStoreAdapter):
    """An in-memory store without run staging; it reads parent and dependents the way pgvector does."""

    supports_run_staging = False
    get_vectorstore_params = list_collections = remove_collection = get_indexed_ids = None
    get_code_indexed_data = add_to_collection = None

    def discard_run(self, *args, **kwargs):
        return "discarded"

    def clean_collection(self, wrapper, index_name="", including_index_meta=False):
        rows = wrapper.vectorstore.rows
        for row_id in [row_id for row_id, row in rows.items() if row["metadata"].get("type") != META_TYPE]:
            del rows[row_id]

    def get_indexed_data(self, wrapper, index_name):
        result = {}
        for row_id, row in wrapper.vectorstore.rows.items():
            meta = row["metadata"]
            if meta.get("type") == META_TYPE:
                continue
            doc_id = str(meta.get("id", row_id))
            if doc_id in result and meta.get("chunk_id"):
                result[doc_id]["all_chunks"].append(row_id)
                continue
            dependents = meta.get(IndexerKeywords.DEPENDENT_DOCS.value) or ""
            result[doc_id] = {
                "metadata": meta, "id": row_id, "all_chunks": [row_id], "pk_fallback": "id" not in meta,
                IndexerKeywords.DEPENDENT_DOCS.value: [part for part in dependents.split(";") if part],
                IndexerKeywords.PARENT.value: meta.get(IndexerKeywords.PARENT.value, -1),
            }
        return result

    def get_index_meta(self, wrapper, index_name):
        return [{"id": row_id, "content": row["content"], "metadata": row["metadata"]}
                for row_id, row in wrapper.vectorstore.rows.items() if row["metadata"].get("type") == META_TYPE]

    def promote_run(self, *args):
        raise AssertionError("a run without staging never promotes")


class StagedAdapter(PlainAdapter):
    """Run staging as pgvector does it: promote deletes the rows the toolkit hands over."""

    supports_run_staging = True

    def ensure_index_runs_table(self, wrapper):
        return None

    def register_index_run(self, wrapper, index_name, run_id, task_id=None, meta_lock_id=None):
        return True, None

    def sweep_stale_index_runs(self, wrapper, index_name, stale_before, except_run_id=None):
        return []

    def heartbeat_index_run(self, wrapper, index_name, run_id, meta_id, chunks_written=None):
        return None

    def update_index_meta_keys(self, wrapper, meta_id, run_id, patch):
        wrapper.vectorstore.rows[meta_id]["metadata"].update(patch)
        return 1

    def promote_run(self, wrapper, index_name, run_id, superseded_ids, orphan_ids, damaged_ids):
        for row_id in [*superseded_ids, *orphan_ids, *damaged_ids]:
            wrapper.vectorstore.rows.pop(row_id, None)
        return "promoted"


class Store:

    def __init__(self):
        self.rows = {}
        self.counter = 0

    def add_texts(self, texts, metadatas=None, ids=None):
        added = []
        for position, text in enumerate(texts):
            row_id = (ids[position] if ids else None) or f"row-{self.counter}"
            self.counter += 1
            self.rows[row_id] = {"content": text, "metadata": dict(metadatas[position])}
            added.append(row_id)
        return added

    def delete(self, ids):
        for row_id in ids:
            self.rows.pop(row_id, None)

    def ids(self):
        return {row["metadata"]["id"] for row in self.rows.values() if row["metadata"].get("type") != META_TYPE}

    def meta(self):
        return next(row["metadata"] for row in self.rows.values() if row["metadata"].get("type") == META_TYPE)


def one_chunk(documents, config, *args, **kwargs):
    for document in documents:
        yield Document(page_content=document.page_content or "text",
                       metadata={**document.metadata, "chunk_id": 1, "chunk_type": "document"})


def two_chunks_per_issue(content, *args, **kwargs):
    """The seam under process_document_by_type: every issue becomes two chunks."""
    return [Document(page_content=f"part {number}", metadata={}) for number in (1, 2)]


def build_world(monkeypatch, api_version="3", adapter=StagedAdapter):
    jira = StubJira(api_version)
    toolkit = JiraApiWrapper.model_construct(api_version=api_version)
    store = Store()
    for name, value in (("base_url", jira.url), ("vectorstore", store), ("vector_adapter", adapter()), ("toolkit_id", None),
                        ("max_docs_per_add", 100), ("embeddings", None), ("llm", None)):
        object.__setattr__(toolkit, name, value)
    monkeypatch.setitem(chunkers, "one_chunk", one_chunk)
    monkeypatch.setattr(VectorStoreWrapperBase, "_ensure_vectorstore_initialized", lambda self: None)
    monkeypatch.setattr(VectorStoreWrapperBase, "get_indexed_count", lambda self, name: len(self.vectorstore.ids()))
    monkeypatch.setattr(JiraApiWrapper, "_get_client", lambda self: jira)
    monkeypatch.setattr(JiraApiWrapper, "_is_scheduled_run", lambda self: False)
    monkeypatch.setattr(JiraApiWrapper, "_log_tool_event", lambda self, *a, **kw: None)
    monkeypatch.setattr(JiraApiWrapper, "_emit_index_event", lambda self, name, error=None, state=None: None)
    for issue_id, key in ((101, "AAA-1"), (102, "AAA-2"), (103, "AAA-3")):
        jira.put(issue_id, key)
    return toolkit, jira, store


def index(toolkit, **configuration):
    return toolkit.index_data(index_name=INDEX_NAME, chunking_tool="one_chunk", **configuration)


def checked(toolkit):
    return toolkit.check_for_changes(INDEX_NAME)


def attested(toolkit):
    return toolkit._index_run.loader_attested


@pytest.fixture(params=["2", "3"], ids=["v2", "v3"])
def world(request, monkeypatch):
    return build_world(monkeypatch, request.param)


@pytest.fixture
def waits(monkeypatch):
    seconds: list = []
    monkeypatch.setattr(time, "sleep", seconds.append)
    return seconds


class TestCheckReport:

    def test_the_toolkit_offers_the_check_tool(self):
        tools = JiraApiWrapper.model_construct().get_available_tools()

        assert "check_for_changes" in [tool["name"] for tool in tools]

    def test_an_unchanged_source_is_up_to_date(self, world):
        toolkit, _, store = world
        index(toolkit)

        report = checked(toolkit)

        assert report["status"] == check.STATUS_UP_TO_DATE
        assert report["counts"]["unchanged"] == 3
        assert store.meta()["last_run_scope"] is not None
        assert toolkit._stored_last_run_scope(store.meta()) == {"jql": None, "max_total_issues": 1000}
        assert toolkit._stored_unindexed_items(store.meta()) == {}

    def test_a_new_issue_is_added(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(104, "AAA-4")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_ADD_ONLY
        assert report["items"] == {"added": ["AAA-4"], "changed": [], "removed": []}

    def test_a_newer_update_time_is_changed(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(101, "AAA-1", updated=MARCH)

        report = checked(toolkit)

        assert report["status"] == check.STATUS_NEEDS_CLEAN_REINDEX
        assert report["items"] == {"added": [], "changed": ["AAA-1"], "removed": []}

    def test_the_same_instant_with_another_offset_is_unchanged(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(101, "AAA-1", updated="2026-01-01T12:00:00.000+0200")

        assert checked(toolkit)["status"] == check.STATUS_UP_TO_DATE

    def test_a_deleted_issue_is_removed(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        del jira.issues["102"]

        report = checked(toolkit)

        assert report["status"] == check.STATUS_NEEDS_CLEAN_REINDEX
        assert report["items"] == {"added": [], "changed": [], "removed": ["AAA-2"]}

    def test_an_issue_moved_to_another_project_is_changed_not_removed_and_added(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(102, "BBB-7", updated=MARCH)

        report = checked(toolkit)

        assert report["items"] == {"added": [], "changed": ["BBB-7"], "removed": []}

    def test_the_listing_sends_the_saved_jql_and_reads_only_the_update_time(self, world):
        toolkit, jira, _ = world
        index(toolkit, jql="project = AAA")
        jira.put(201, "BBB-1")
        jira.calls.clear()

        report = checked(toolkit)

        assert report["status"] == check.STATUS_UP_TO_DATE
        assert [(call["jql"], call["fields"], call["maxResults"]) for call in jira.calls] == [
            ("project = AAA", "updated", 100)]

    def test_an_issue_that_leaves_the_saved_jql_is_removed(self, world):
        toolkit, jira, _ = world
        index(toolkit, jql="project = AAA")
        jira.put(103, "BBB-3", updated=MARCH)

        assert checked(toolkit)["items"]["removed"] == ["AAA-3"]

    @pytest.mark.parametrize("configuration", [{}, {"jql": None}, {"jql": ""}], ids=["missing", "null", "empty"])
    def test_a_configuration_without_jql_lists_all_issues(self, monkeypatch, configuration):
        toolkit, jira, _ = build_world(monkeypatch)

        toolkit._list_source_items(configuration)

        assert jira.calls[0]["jql"] == ALL_ISSUES_JQL

    def test_comment_and_attachment_rows_are_not_reported(self, monkeypatch):
        toolkit, jira, _ = with_dependents(monkeypatch)
        index(toolkit, include_comments=True, include_attachments=True)

        report = checked(toolkit)

        assert report["status"] == check.STATUS_UP_TO_DATE
        assert report["counts"]["unchanged"] == 3


class TestRerunWithNewSettings:
    """A re-run with other settings makes the check list the source with those settings."""

    def test_a_rerun_without_jql_is_checked_against_all_issues(self, world):
        toolkit, jira, _ = world
        index(toolkit, jql="project = AAA")
        jira.put(104, "BBB-4")
        index(toolkit)

        report = checked(toolkit)

        assert report["status"] == check.STATUS_UP_TO_DATE
        assert report["counts"]["unchanged"] == 4
        assert "saved scope differs" not in report["reason"]

    def test_a_new_issue_after_a_rerun_with_new_settings_is_added(self, world):
        toolkit, jira, _ = world
        index(toolkit, jql="project = AAA")
        index(toolkit)
        jira.put(105, "BBB-5")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_ADD_ONLY
        assert report["items"] == {"added": ["BBB-5"], "changed": [], "removed": []}


class TestListingTrust:

    def test_a_capped_listing_is_incomplete(self, world):
        toolkit, _, _ = world
        index(toolkit, max_total_issues=2)

        report = checked(toolkit)

        assert report["status"] == check.STATUS_INCOMPLETE
        assert "the limit of 2 issues (max_total_issues) was reached" in report["warnings"]

    def test_a_change_in_a_capped_listing_needs_a_clean_reindex_and_says_it_is_incomplete(self, world):
        toolkit, jira, _ = world
        index(toolkit, max_total_issues=2)
        jira.put(101, "AAA-1", updated=MARCH)

        report = checked(toolkit)

        assert report["status"] == check.STATUS_NEEDS_CLEAN_REINDEX
        assert "The listing is incomplete" in report["reason"]

    @pytest.mark.parametrize("configuration, listed, complete", [
        ({}, 1000, False), ({"max_total_issues": None}, 1001, True)], ids=["missing", "saved-null"])
    def test_the_cap_is_the_default_when_missing_and_off_when_saved_as_null(
            self, monkeypatch, configuration, listed, complete):
        toolkit, jira, _ = build_world(monkeypatch)
        for issue_id in range(1, 999):
            jira.put(1000 + issue_id, f"AAA-{1000 + issue_id}")

        listing = toolkit._list_source_items(configuration)

        assert (len(listing.items), listing.complete) == (listed, complete)
        assert listing.attest_blockers == listing.gaps

    def test_an_empty_source_with_an_empty_index_is_up_to_date(self, monkeypatch):
        toolkit, jira, _ = build_world(monkeypatch)
        jira.issues.clear()
        index(toolkit)

        assert attested(toolkit)
        assert checked(toolkit)["status"] == check.STATUS_UP_TO_DATE

    def test_an_empty_listing_of_an_index_with_issues_is_incomplete(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.issues.clear()

        report = checked(toolkit)

        assert report["status"] == check.STATUS_INCOMPLETE
        assert check.EMPTY_LISTING_WARNING in report["warnings"]
        assert report["items"]["removed"] == []

    def test_a_rate_limit_that_stays_makes_the_check_incomplete(self, world, waits):
        toolkit, jira, _ = world
        index(toolkit)
        jira.failure = HTTPError("too many", response=Mock(status_code=429))

        report = checked(toolkit)

        assert report["status"] == check.STATUS_INCOMPLETE
        assert "Jira answered 429 (rate limit) after 3 retries" in report["warnings"]
        assert waits == [2, 4, 8]

    def test_a_rate_limit_after_a_page_keeps_the_listed_issues(self, monkeypatch, waits):
        toolkit, jira, _ = build_world(monkeypatch)
        for issue_id in range(1, 151):
            jira.put(1000 + issue_id, f"AAA-{1000 + issue_id}")
        first_page = jira.get(None, {"jql": ALL_ISSUES_JQL, "maxResults": 100})
        limited = HTTPError("too many", response=Mock(status_code=429))
        monkeypatch.setattr(jira, "get", Mock(side_effect=[first_page] + [limited] * 4))

        listing = toolkit._list_source_items({})

        assert len(listing.items) == 100
        assert not listing.complete

    @pytest.mark.parametrize("failure", [
        HTTPError("unauthorized", response=Mock(status_code=401)), HTTPError("no response"),
        ApiError("refused"), requests.ConnectionError("unreachable")],
        ids=["401", "no-response", "api-error", "connection"])
    def test_a_failed_listing_is_a_tool_error(self, world, waits, failure):
        toolkit, jira, _ = world
        index(toolkit)
        jira.failure = failure

        with pytest.raises(ToolException, match="Unable to list Jira issues"):
            checked(toolkit)
        assert waits == []

    def test_an_issue_without_an_id_is_a_tool_error(self, monkeypatch):
        toolkit, jira, _ = build_world(monkeypatch)
        del jira.issues["101"]["id"]

        with pytest.raises(ToolException, match="Unable to list Jira issues"):
            toolkit._list_source_items({})

    @pytest.mark.parametrize("api_version", ["2", "3"])
    def test_two_thousand_issues_take_twenty_listing_calls_with_fields_updated(self, monkeypatch, api_version):
        toolkit, jira, _ = build_world(monkeypatch, api_version)
        for issue_id in range(1, 1998):
            jira.put(1000 + issue_id, f"AAA-{1000 + issue_id}")

        listing = toolkit._list_source_items({"max_total_issues": None})

        assert (len(listing.items), listing.complete) == (2000, True)
        assert len(jira.calls) <= 21
        assert {call["fields"] for call in jira.calls} == {"updated"}

    def test_the_check_of_two_thousand_stub_issues_ends_under_sixty_seconds(self, monkeypatch):
        toolkit, jira, store = build_world(monkeypatch)
        index(toolkit, max_total_issues=None)
        for issue_id in range(1, 1998):
            jira.put(1000 + issue_id, f"AAA-{1000 + issue_id}")
            store.add_texts(["text"], [{"id": str(1000 + issue_id), "issue_key": f"AAA-{1000 + issue_id}",
                                        "updated_on": JANUARY, "collection": INDEX_NAME}])
        started = time.monotonic()

        report = checked(toolkit)

        assert time.monotonic() - started < 60
        assert report["counts"]["unchanged"] == 2000


class TestMarkerAndScope:

    @pytest.mark.parametrize("stored, listed", [
        ("2026-12-01T10:00:00.000+0000", "2026-12-01T12:00:00.000+0200"),
        ("2026-12-01T10:00:00.000+0000", "2026-12-01T10:00:00.000Z"),
        ("2026-12-01T10:00:00+00:00", "2026-12-01T05:00:00.000-0500"),
    ])
    def test_one_instant_gives_one_marker(self, stored, listed):
        toolkit = JiraApiWrapper.model_construct()

        assert toolkit._stored_marker({"updated_on": stored}) == toolkit._stored_marker({"updated_on": listed})

    @pytest.mark.parametrize("value, marker", [
        (None, ""), ("", ""), ("yesterday", "yesterday"), ("вчера\x00", "вчера\x00"), (0, ""), (17, "17"),
        (["2026"], "['2026']"),
        ("0001-01-01T00:00:00.000+0500", "0001-01-01T00:00:00.000+0500")])
    def test_a_value_that_is_not_a_time_stays_as_text(self, value, marker):
        toolkit = JiraApiWrapper.model_construct()

        assert toolkit._stored_marker({"updated_on": value}) == marker

    @pytest.mark.parametrize("configuration, scope", [
        ({}, {"jql": None, "max_total_issues": 1000}),
        ({"jql": "  ", "max_total_issues": None}, {"jql": None, "max_total_issues": None}),
        ({"jql": " project = AAA ", "max_total_issues": 5, "include_comments": True},
         {"jql": "project = AAA", "max_total_issues": 5}),
    ])
    def test_the_run_scope_is_the_jql_and_the_cap(self, configuration, scope):
        assert JiraApiWrapper.model_construct()._run_scope_keys(configuration) == scope

    def test_the_index_arguments_and_the_issue_metadata_keep_their_shape(self):
        toolkit = JiraApiWrapper.model_construct()
        object.__setattr__(toolkit, "base_url", "https://jira.example/")

        params = toolkit._index_tool_params()
        issue = {"id": "1", "key": "AAA-1", "fields": {"summary": "s"}}
        metadata = toolkit._process_issue_for_indexing(issue).metadata

        assert {name: field.default for name, (_, field) in params.items()} == {
            "jql": None, "fields_to_extract": None, "fields_to_index": None, "include_attachments": False,
            "include_comments": False, "process_images": False, "max_total_issues": 1000,
            "skip_attachment_extensions": [], "chunking_tool": "markdown"}
        assert set(metadata) == {"id", "issue_key", "source", "author", "status", "updated_on", "created_on",
                                 "project", "issuetype", "type"}


def with_dependents(monkeypatch, adapter=StagedAdapter):
    toolkit, jira, store = build_world(monkeypatch, adapter=adapter)
    for issue_id, key in ((101, "AAA-1"), (102, "AAA-2"), (103, "AAA-3")):
        jira.put(issue_id, key, attachment=[{"id": f"9{issue_id}", "filename": "note.txt"}])
    monkeypatch.setattr(JiraApiWrapper, "_get_attachment_bytes", lambda self, *a: b"attached")
    monkeypatch.setattr(JiraApiWrapper, "get_processed_comments_list_with_image_description",
                        lambda self, client, key, **kw: [{"id": f"c-{key}", "processed_content": "a comment"}])
    return toolkit, jira, store


def with_comment_numbered_like_an_issue(monkeypatch, adapter=StagedAdapter):
    """AAA-2 holds the only comment, and its Jira comment id is the issue id of AAA-3."""
    toolkit, jira, store = build_world(monkeypatch, adapter=adapter)
    monkeypatch.setattr(JiraApiWrapper, "get_processed_comments_list_with_image_description",
                        lambda self, client, key, **kw: [{"id": "103", "processed_content": "a comment"}]
                        if key == "AAA-2" else [])
    return toolkit, jira, store


def strip_comment_id_prefix(store):
    """An index in which a comment row is stored under the bare comment id."""
    for row in store.rows.values():
        metadata = row["metadata"]
        for name in ("id", IndexerKeywords.DEPENDENT_DOCS.value):
            if name in metadata:
                metadata[name] = metadata[name].replace("comment_", "")


def stored_entry(row_ids, parent=-1):
    return {"metadata": {}, "all_chunks": row_ids, IndexerKeywords.PARENT.value: parent,
            IndexerKeywords.DEPENDENT_DOCS.value: []}


def strip_recorded_scope(store):
    """An index built before runs recorded their scope."""
    store.meta().pop("last_run_scope", None)
    store.meta().pop("history", None)


class TestOrphanRemoval:

    @pytest.mark.parametrize("adapter", [PlainAdapter, StagedAdapter])
    def test_a_complete_full_run_attests(self, monkeypatch, adapter):
        toolkit, jira, store = build_world(monkeypatch, adapter=adapter)
        index(toolkit)
        assert attested(toolkit)
        del jira.issues["102"]

        index(toolkit)

        assert attested(toolkit)
        assert store.ids() == ({"101", "103"} if adapter is StagedAdapter else {"101", "102", "103"})

    def test_a_clean_index_run_with_staging_removes_the_issue_that_left(self, world):
        toolkit, jira, store = world
        index(toolkit)
        del jira.issues["102"]

        index(toolkit, clean_index=True)

        assert store.ids() == {"101", "103"}
        assert checked(toolkit)["status"] == check.STATUS_UP_TO_DATE

    @pytest.mark.parametrize("adapter", [PlainAdapter, StagedAdapter])
    def test_a_clean_index_run_after_an_edit_leaves_only_the_new_chunks_of_that_issue(self, monkeypatch, adapter):
        toolkit, jira, store = build_world(monkeypatch, adapter=adapter)
        monkeypatch.setattr(content_parser, "process_content_by_type", two_chunks_per_issue)
        index(toolkit)
        assert len(store.rows) == 7
        jira.put(102, "AAA-2", updated=MARCH, summary="edited summary")
        assert checked(toolkit)["status"] == check.STATUS_NEEDS_CLEAN_REINDEX

        index(toolkit, clean_index=True)

        rows_of_102 = [row for row in store.rows.values() if row["metadata"].get("id") == "102"]
        assert len(rows_of_102) == 2
        assert {row["metadata"]["updated_on"] for row in rows_of_102} == {MARCH}
        assert checked(toolkit)["status"] == check.STATUS_UP_TO_DATE

    def test_the_scope_of_the_history_counts_after_the_platform_rebuilds_the_row(self, world):
        toolkit, jira, store = world
        index(toolkit)
        store.meta().pop("last_run_scope")
        del jira.issues["102"]

        index(toolkit)

        assert store.ids() == {"101", "103"}

    def test_a_result_equal_to_the_cap_with_a_clear_end_attests(self, world):
        toolkit, _, _ = world

        index(toolkit, max_total_issues=3)

        assert attested(toolkit)

    def _assert_kept(self, toolkit, store):
        assert not attested(toolkit)
        assert "102" in store.ids()

    def test_a_listing_gap_keeps_every_issue(self, monkeypatch, caplog):
        toolkit, jira, store = build_world(monkeypatch, "2")
        index(toolkit)
        del jira.issues["102"]
        jira.answers_total = False

        index(toolkit)

        self._assert_kept(toolkit, store)
        assert "cannot remove unseen issues: the listing is incomplete" in caplog.text
        assert "issues failed to process" not in caplog.text

    def test_an_issue_that_leaves_a_read_page_while_paging_is_a_gap(self, monkeypatch):
        toolkit, jira, _ = build_world(monkeypatch, "2")
        for issue_id in range(1, 248):
            jira.put(1000 + issue_id, f"AAA-{1000 + issue_id}")
        search = jira.get

        def search_while_an_issue_leaves(url, params=None):
            if params["startAt"] == 100:
                jira.issues.pop("101", None)
            return search(url, params)

        monkeypatch.setattr(jira, "get", search_while_an_issue_leaves)

        index(toolkit)

        assert not attested(toolkit)

    def test_a_capped_run_keeps_every_issue(self, world):
        toolkit, jira, store = world
        index(toolkit, max_total_issues=3)
        del jira.issues["102"]
        jira.put(104, "AAA-4")
        jira.put(105, "AAA-5")

        index(toolkit, max_total_issues=3)

        self._assert_kept(toolkit, store)

    @pytest.mark.parametrize("how", ["no-document", "raises"])
    def test_an_issue_that_cannot_become_a_document_keeps_every_issue(self, world, monkeypatch, caplog, how):
        toolkit, jira, store = world
        index(toolkit)
        del jira.issues["102"]
        if how == "no-document":
            del jira.issues["103"]["fields"]["summary"]
        else:
            process = JiraApiWrapper._process_issue_for_indexing

            def raise_for_one(self, issue, fields_to_index=None):
                if issue["id"] == "103":
                    raise KeyError("summary")
                return process(self, issue, fields_to_index)

            monkeypatch.setattr(JiraApiWrapper, "_process_issue_for_indexing", raise_for_one)

        result = index(toolkit)

        self._assert_kept(toolkit, store)
        assert "Could not be processed (1): AAA-3" in str(result)
        assert "cannot remove unseen issues: some issues failed to process" in caplog.text
        assert "the listing is incomplete" not in caplog.text

    def test_an_empty_result_after_an_earlier_run_keeps_every_issue(self, world):
        toolkit, jira, store = world
        index(toolkit)
        jira.issues.clear()

        index(toolkit)

        self._assert_kept(toolkit, store)

    def test_a_changed_jql_keeps_every_issue(self, world):
        toolkit, jira, store = world
        index(toolkit)
        jira.put(102, "BBB-2")

        index(toolkit, jql="project = AAA")

        self._assert_kept(toolkit, store)

    def test_the_first_run_of_a_legacy_index_removes_nothing_and_the_report_says_why(self, world):
        toolkit, jira, store = world
        index(toolkit)
        strip_recorded_scope(store)
        del jira.issues["102"]
        report = checked(toolkit)

        index(toolkit)

        assert "no earlier run recorded its scope" in report["reason"]
        self._assert_kept(toolkit, store)
        assert toolkit._stored_last_run_scope(store.meta()) == {"jql": None, "max_total_issues": 1000}

    def test_a_loader_call_outside_an_index_run_attests_nothing(self, monkeypatch):
        toolkit, _, _ = build_world(monkeypatch)

        documents = list(toolkit._base_loader())

        assert len(documents) == 3
        assert getattr(toolkit, "_index_run", None) is None

    def test_an_attested_run_keeps_the_comments_and_attachments_of_unchanged_issues(self, monkeypatch):
        toolkit, jira, store = with_dependents(monkeypatch)
        index(toolkit, include_comments=True, include_attachments=True)
        before = store.ids()
        jira.put(104, "AAA-4")

        index(toolkit, include_comments=True, include_attachments=True)

        assert attested(toolkit)
        assert len(before) == 9
        assert before <= store.ids()

    @pytest.mark.parametrize("adapter, clean_index", [(StagedAdapter, False), (StagedAdapter, True),
                                                      (PlainAdapter, True)],
                             ids=["staged", "staged-clean-index", "plain-clean-index"])
    def test_the_comments_and_attachments_of_an_issue_that_left_are_removed(self, monkeypatch, adapter,
                                                                            clean_index):
        toolkit, jira, store = with_dependents(monkeypatch, adapter=adapter)
        index(toolkit, include_comments=True, include_attachments=True)
        before = store.ids()
        del jira.issues["102"]

        index(toolkit, include_comments=True, include_attachments=True, clean_index=clean_index)

        assert store.ids() == before - {"102", "attach_9102", "comment_c-AAA-2"}
        assert checked(toolkit)["status"] == check.STATUS_UP_TO_DATE

    @pytest.mark.parametrize("clean_index", [False, True], ids=["full", "clean-index"])
    def test_a_run_that_cannot_attest_keeps_the_comments_and_attachments(self, monkeypatch, clean_index):
        toolkit, jira, store = with_dependents(monkeypatch)
        index(toolkit, include_comments=True, include_attachments=True)
        before = store.ids()
        del jira.issues["102"]
        del jira.issues["103"]["fields"]["summary"]

        index(toolkit, include_comments=True, include_attachments=True, clean_index=clean_index)

        assert not attested(toolkit)
        assert before <= store.ids()

    def test_a_run_without_the_dependent_flags_still_removes_the_stored_dependents(self, monkeypatch):
        toolkit, jira, store = with_dependents(monkeypatch)
        index(toolkit, include_comments=True, include_attachments=True)
        before = store.ids()
        del jira.issues["102"]

        index(toolkit)

        assert store.ids() == before - {"102", "attach_9102", "comment_c-AAA-2"}

    def test_a_comment_numbered_like_an_issue_does_not_hide_that_issue_from_the_check(self, monkeypatch):
        toolkit, jira, _ = with_comment_numbered_like_an_issue(monkeypatch)
        index(toolkit, include_comments=True)
        unchanged = checked(toolkit)
        jira.put(103, "AAA-3", updated=MARCH)

        edited = checked(toolkit)

        assert unchanged["status"] == check.STATUS_UP_TO_DATE
        assert unchanged["counts"]["unchanged"] == 3
        assert edited["counts"]["changed"] == 1
        assert edited["counts"]["added"] == 0

    @pytest.mark.parametrize("left, remaining", [("102", {"101", "103"}),
                                                 ("103", {"101", "102", "comment_103"})],
                             ids=["the-commented-issue-leaves", "the-issue-with-that-number-leaves"])
    def test_a_comment_numbered_like_an_issue_goes_only_with_its_own_issue(self, monkeypatch, left, remaining):
        toolkit, jira, store = with_comment_numbered_like_an_issue(monkeypatch)
        index(toolkit, include_comments=True)
        del jira.issues[left]
        report = checked(toolkit)

        index(toolkit, include_comments=True)

        assert report["counts"]["removed"] == 1
        assert report["counts"]["added"] == 0
        assert attested(toolkit)
        assert store.ids() == remaining

    @pytest.mark.parametrize("adapter", [PlainAdapter, StagedAdapter])
    def test_one_clean_index_run_replaces_comment_rows_that_have_a_bare_id(self, monkeypatch, adapter):
        toolkit, _, store = with_comment_numbered_like_an_issue(monkeypatch, adapter)
        index(toolkit, include_comments=True)
        strip_comment_id_prefix(store)

        index(toolkit, include_comments=True, clean_index=True)

        assert store.ids() == {"101", "102", "103", "comment_103"}
        assert checked(toolkit)["status"] == check.STATUS_UP_TO_DATE

    def test_every_chunk_of_a_dependent_goes_with_its_issue_and_the_count_stays_in_issues(self):
        toolkit = JiraApiWrapper.model_construct()
        indexed = {
            "101": stored_entry(["kept"]),
            "c-1": stored_entry(["kept-comment"], parent="101"),
            "102": stored_entry(["gone"]),
            "c-2": stored_entry(["gone-comment-1", "gone-comment-2"], parent="102"),
            "attach_9": stored_entry(["gone-attachment"], parent="102"),
            "c-3": stored_entry(["left-behind"], parent="999"),
            "c-4": stored_entry(["no-parent-id"], parent=None),
            # A bare comment id equal to a live issue id: the entry holds the rows of both.
            "103": stored_entry(["comment-of-gone-issue", "live-issue"], parent="102"),
        }

        row_ids, issues = toolkit._collect_orphan_candidates(indexed, seen_keys={"101", "103"})

        assert sorted(row_ids) == ["gone", "gone-attachment", "gone-comment-1", "gone-comment-2", "left-behind"]
        assert issues == 1


def older_index_with_the_issue_row_first(monkeypatch, adapter=StagedAdapter):
    """AAA-2 holds a comment stored under the bare id 101, after the row of the issue AAA-1."""
    toolkit, jira, store = build_world(monkeypatch, adapter=adapter)
    monkeypatch.setattr(JiraApiWrapper, "get_processed_comments_list_with_image_description",
                        lambda self, client, key, **kw: [{"id": "101", "processed_content": "a comment"}]
                        if key == "AAA-2" else [])
    index(toolkit, include_comments=True)
    strip_comment_id_prefix(store)
    return toolkit, jira, store


def old_comment_row_is_stored(store):
    return any(row["metadata"].get("id") == "101" and row["metadata"].get("type") == "comment"
               for row in store.rows.values())


class TestIssueRowSharedWithABareCommentId:

    def test_the_check_does_not_report_the_live_issue_as_added(self, monkeypatch):
        toolkit, _, _ = older_index_with_the_issue_row_first(monkeypatch)

        report = checked(toolkit)

        assert report["status"] == check.STATUS_UP_TO_DATE
        assert report["counts"]["unchanged"] == 3

    def test_the_check_reports_the_deleted_issue_as_removed(self, monkeypatch):
        toolkit, jira, _ = older_index_with_the_issue_row_first(monkeypatch)
        del jira.issues["101"]

        report = checked(toolkit)

        assert report["items"] == {"added": [], "changed": [], "removed": ["AAA-1"]}

    @pytest.mark.parametrize("adapter", [PlainAdapter, StagedAdapter])
    def test_one_clean_index_run_removes_the_deleted_issue(self, monkeypatch, adapter):
        toolkit, jira, store = older_index_with_the_issue_row_first(monkeypatch, adapter)
        del jira.issues["101"]

        index(toolkit, include_comments=True, clean_index=True)

        assert store.ids() == {"102", "103", "comment_101"}
        assert checked(toolkit)["status"] == check.STATUS_UP_TO_DATE

    def test_a_full_run_keeps_the_comment_of_the_live_issue_until_it_is_written_again(self, monkeypatch):
        toolkit, jira, store = older_index_with_the_issue_row_first(monkeypatch)
        del jira.issues["101"]

        index(toolkit, include_comments=True)

        assert attested(toolkit)
        assert old_comment_row_is_stored(store)

        jira.put(102, "AAA-2", updated=MARCH)
        index(toolkit, include_comments=True)
        index(toolkit, include_comments=True)

        assert store.ids() == {"102", "103", "comment_101"}

    def test_a_clean_index_run_keeps_the_comment_of_a_live_issue_that_the_walk_missed(self, monkeypatch):
        toolkit, jira, store = older_index_with_the_issue_row_first(monkeypatch)
        del jira.issues["101"]
        jira.skipped = {"102"}

        index(toolkit, include_comments=True, clean_index=True)

        assert attested(toolkit)
        assert "102" in store.ids()
        assert old_comment_row_is_stored(store)


def id_queries(jira):
    return [call["jql"] for call in jira.calls if call["jql"].startswith("id in (")]


class TestRemovalIsConfirmed:

    @pytest.mark.parametrize("clean_index", [False, True], ids=["full", "clean-index"])
    def test_a_run_keeps_a_live_issue_that_the_walk_missed(self, monkeypatch, clean_index):
        toolkit, jira, store = with_dependents(monkeypatch)
        index(toolkit, include_comments=True, include_attachments=True)
        before = store.ids()
        jira.issues["102"]["fields"]["updated"] = MARCH
        jira.skipped = {"102"}

        index(toolkit, include_comments=True, include_attachments=True, clean_index=clean_index)

        assert attested(toolkit)
        assert before <= store.ids()

    def test_a_run_removes_only_the_issue_that_jira_no_longer_matches(self, world):
        toolkit, jira, store = world
        index(toolkit)
        del jira.issues["103"]
        jira.skipped = {"102"}

        index(toolkit)

        assert store.ids() == {"101", "102"}

    def test_a_run_removes_an_issue_that_left_a_saved_jql_with_an_order(self, world):
        toolkit, jira, store = world
        index(toolkit, jql="project = AAA ORDER BY created")
        jira.put(103, "BBB-3", updated=MARCH)
        report = checked(toolkit)

        index(toolkit, jql="project = AAA ORDER BY created")

        assert report["items"]["removed"] == ["AAA-3"]
        assert store.ids() == {"101", "102"}
        assert id_queries(jira) == ["id in (103) AND (project = AAA)"] * 2

    @pytest.mark.parametrize("edited, status, changed", [
        (MARCH, check.STATUS_NEEDS_CLEAN_REINDEX, ["AAA-2"]), (JANUARY, check.STATUS_UP_TO_DATE, [])],
        ids=["edited", "unedited"])
    def test_the_check_compares_a_live_issue_that_the_walk_missed(self, world, edited, status, changed):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(102, "AAA-2", updated=edited)
        jira.skipped = {"102"}

        report = checked(toolkit)

        assert report["status"] == status
        assert report["items"] == {"added": [], "changed": changed, "removed": []}

    @pytest.mark.parametrize("clean_index", [False, True], ids=["full", "clean-index"])
    @pytest.mark.parametrize("failure", ["http", "no-end-proof"])
    def test_a_run_removes_no_issue_when_jira_does_not_confirm(self, world, caplog, failure, clean_index):
        toolkit, jira, store = world
        index(toolkit)
        del jira.issues["102"]
        jira.confirm_failure = failure

        result = index(toolkit, clean_index=clean_index)

        assert not attested(toolkit)
        assert store.ids() == {"101", "102", "103"}
        assert "Kept 1 previously indexed issue" in str(result)
        assert "Jira did not confirm" in str(result)
        assert "Jira did not confirm" in caplog.text

        jira.confirm_failure = None
        retried = index(toolkit)

        assert attested(toolkit)
        assert store.ids() == {"101", "103"}
        assert "previously indexed" not in str(retried)
        assert "Jira did not confirm" not in str(retried)

    @pytest.mark.parametrize("failure", ["http", "no-end-proof"])
    def test_the_check_names_no_removed_issue_when_jira_does_not_confirm(self, world, failure):
        toolkit, jira, _ = world
        index(toolkit)
        del jira.issues["102"]
        jira.confirm_failure = failure

        report = checked(toolkit)

        assert report["status"] == check.STATUS_INCOMPLETE
        assert report["counts"]["removed"] == 0
        assert "Jira did not confirm which unlisted issues left the query" in report["warnings"]

    def test_nothing_is_asked_when_no_issue_is_missing_or_the_listing_is_incomplete(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        index(toolkit)
        checked(toolkit)
        index(toolkit, max_total_issues=2)
        checked(toolkit)

        assert id_queries(jira) == []

    def test_the_ids_are_asked_in_batches_of_one_hundred(self, world):
        toolkit, jira, _ = world

        matching = toolkit._issues_still_matching(None, {str(issue_id) for issue_id in range(100, 350)})

        assert [len(query.split(")")[0].split(",")) for query in id_queries(jira)] == [100, 100, 50]
        assert sorted(item.key for item in matching) == ["101", "102", "103"]

    @pytest.mark.parametrize("ids", [set(), {"attach_9", ""}], ids=["none", "no-issue-id"])
    def test_nothing_is_asked_without_an_issue_id(self, world, ids):
        toolkit, jira, _ = world

        assert toolkit._issues_still_matching(None, ids) == []
        assert jira.calls == []

    def test_only_the_older_search_turns_the_query_validation_off(self, world):
        toolkit, jira, _ = world

        toolkit._issues_still_matching(None, {"101"})

        assert jira.calls[-1].get("validateQuery") == ("false" if jira.api_version == "2" else None)

    @pytest.mark.parametrize("jql, saved", [
        (None, ' AND (created >= "1970-01-01")'),
        ("ORDER BY updated", ""),
        ("project = AAA order\n  by created, key", " AND (project = AAA)"),
        ('summary ~ "order by" OR key = AAA-1 Order By key', ' AND (summary ~ "order by" OR key = AAA-1)'),
        ("summary ~ 'é \\' order by' ORDER BY key", " AND (summary ~ 'é \\' order by')"),
        ("sortorder = 1", " AND (sortorder = 1)")],
        ids=["default", "order-only", "lower-case", "words-in-a-value", "escaped-quote", "word-inside-a-name"])
    def test_the_saved_query_is_asked_without_its_order(self, monkeypatch, jql, saved):
        toolkit, jira, _ = build_world(monkeypatch)

        toolkit._issues_still_matching(jql, {"101"})

        assert jira.calls[-1]["jql"] == "id in (101)" + saved
