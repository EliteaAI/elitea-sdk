"""Relations between the documents of a SharePoint index run with site pages: the run, the stamp and the tool."""
import json
from unittest.mock import MagicMock

import pytest
from langchain_core.tools import ToolException

from elitea_sdk.runtime.tools.vectorstore_base import VectorStoreWrapperBase
from elitea_sdk.tools.base_indexer_toolkit import BaseIndexerToolkit, stored_metadata_form
from elitea_sdk.tools.sharepoint import api_wrapper
from elitea_sdk.tools.sharepoint import related_sections
from elitea_sdk.tools.sharepoint import relations as rel
from elitea_sdk.tools.sharepoint.api_wrapper import SharepointApiWrapper, read_related_sections
from elitea_sdk.tools.vector_adapters.VectorStoreAdapter import VectorStoreAdapter
from tests.tools.sharepoint.helpers import SITE, listed_file, toolkit_with
from tests.tools.sharepoint.test_site_pages_index import (
    EXTRA, HOME, LISTED, TRAVEL, PagesBackend, menu, toolkit_for)  # noqa: F401 - menu is an autouse fixture
from tests.tools.test_clean_index_after_change_check import INDEX_NAME, FakeVectorStore, StagedAdapter
from tests.tools.test_indexing_report import ReportKind, category, group

pymupdf = pytest.importorskip("pymupdf")  # the PDF the run downloads is parsed for real; needs the tools extra

POLICY = "Policy.pdf"
POLICY_URL = f"{SITE}/Lib/{POLICY}"
RELATION_KEYS = ("related_docs", "referenced_by")


class StampingAdapter(StagedAdapter):
    """A staged adapter whose row stamp merges the keys and records each call."""

    def __init__(self):
        super().__init__()
        self.stamps = []
        self.fail_with = None
        # The row count the adapter reports when it caught every batch error and wrote nothing
        self.report_written = None
        # Cut a call into batches of this size, as the real adapter does, and let the batches listed in
        # `failed_batches` (by position) write nothing
        self.batch_size = None
        self.failed_batches = set()

    def stamp_source_target(self, vectorstore_wrapper, row_ids, source_target):
        if self.fail_with:
            raise self.fail_with
        if self.report_written is not None:
            return self.report_written
        self.stamps.append((list(row_ids), dict(source_target)))
        size = self.batch_size or max(len(row_ids), 1)
        written = 0
        for position, start in enumerate(range(0, len(row_ids), size)):
            if position in self.failed_batches:
                continue
            for row_id in row_ids[start:start + size]:
                vectorstore_wrapper.vectorstore.rows[row_id]["metadata"].update(source_target)
                written += 1
        return written


def pdf_bytes():
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Travel policy of the company", fontsize=11)
    return doc.tobytes()


class World:
    def __init__(self, monkeypatch):
        self.backend = PagesBackend()
        read_text_file = self.backend.load_file_content_in_bytes
        self.backend.load_file_content_in_bytes = lambda path: (
            pdf_bytes() if path.lower().endswith(".pdf") else read_text_file(path))
        # a.txt names a document that exists and one that does not; the PDF gets its section links below
        self.backend.files.append(listed_file(POLICY, file_id="f4"))
        self.pdf_links = [(LISTED, "Linked"), (f"{SITE}/Lib/later.txt", "Later")]
        self.pdf_reads = []
        toolkit = toolkit_with(self.backend)
        toolkit.read_site_navigation = True
        self.store = FakeVectorStore()
        self.adapter = StampingAdapter()
        for name, value in (("vectorstore", self.store), ("vector_adapter", self.adapter), ("toolkit_id", None),
                            ("max_docs_per_add", 100), ("embeddings", None), ("llm", None)):
            object.__setattr__(toolkit, name, value)
        monkeypatch.setattr(VectorStoreWrapperBase, "_ensure_vectorstore_initialized", lambda self: None)
        monkeypatch.setattr(VectorStoreWrapperBase, "get_indexed_count",
                            lambda self, name: len(self.vectorstore.data_rows()))
        for name in ("_is_scheduled_run", "_log_tool_event", "_emit_index_event"):
            monkeypatch.setattr(SharepointApiWrapper, name, lambda self, *a, **kw: False)

        def section_links(content, names):
            self.pdf_reads.append(tuple(names))
            return list(self.pdf_links)

        monkeypatch.setattr(api_wrapper, "section_links", section_links)
        original = SharepointApiWrapper._file_metadata

        def file_metadata(file):
            metadata = original(file)
            if metadata.get("Name") == "a.txt":
                metadata["related_documents"] = "linked.txt; Missing.docx"
            return metadata

        monkeypatch.setattr(SharepointApiWrapper, "_file_metadata", staticmethod(file_metadata))
        self.toolkit = toolkit

    def index(self, **settings):
        report = self.toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True, **settings)["report"]
        return report, {row["metadata"]["id"]: row["metadata"] for row in self.store.data_rows()}


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def ids(stored):
    return {piece for piece in stored.split("; ") if piece}


class TestIndexRunRelations:
    def test_a_run_stamps_both_directions_and_reports_the_links_it_could_not_match(self, world):
        report, rows = world.index()

        # p1 links f2, f3 and p2; p2 links f3; the PDF links f2; a.txt names linked.txt by its list field
        assert ids(rows["p1"]["related_docs"]) == {"f2", "f3", "p2"}
        assert ids(rows["f2"]["referenced_by"]) == {"p1", "f1", "f4"}
        assert rows["f4"]["related_docs"] == "f2"
        assert ids(rows["f3"]["referenced_by"]) == {"p1", "p2"}
        assert ids(rows["f1"]["related_docs"]) == {"f2"}
        unmatched = json.dumps(group(report, ReportKind.INDEXED, "related_links_unmatched"))
        assert "a.txt: Missing.docx" in unmatched and "Policy.pdf: Later" in unmatched

    def test_the_run_keeps_the_map_in_the_index_record(self, world):
        world.index()

        meta = world.toolkit.get_index_meta(INDEX_NAME)["metadata"]
        decoded = api_wrapper.decode_map(SharepointApiWrapper._stored_run_fact(meta, "relation_map"))

        assert decoded is not None
        edges, pdf_links, _ = decoded
        assert set(edges["p1"]) >= {"f2", "f3", "p2"}
        assert pdf_links == {"f4": world.pdf_links}

    def test_a_second_run_with_no_change_stamps_and_embeds_nothing(self, world):
        world.index()
        stamps = len(world.adapter.stamps)
        embedded = {row_id for row_id, row in world.store.rows.items() if row in world.store.data_rows()}
        assert world.store.chunks_of("f4")[0]["metadata"]["related_sections_read"]

        _, rows = world.index()

        assert len(world.adapter.stamps) == stamps
        assert rows["p1"]["related_docs"]
        # a row embedded again would have a new row id
        assert {row_id for row_id, row in world.store.rows.items() if row in world.store.data_rows()} == embedded

    def test_a_pdf_that_is_not_downloaded_again_keeps_its_links(self, world):
        world.index()
        reads = len(world.pdf_reads)

        _, rows = world.index()

        assert len(world.pdf_reads) == reads
        assert rows["f4"]["related_docs"] == "f2"

    def test_a_pdf_past_the_stored_link_cap_is_downloaded_again_and_keeps_its_edges(self, world, monkeypatch):
        monkeypatch.setattr(rel, "MAX_STORED_PDF_LINKS", 1)
        world.pdf_links = [(LISTED, "Linked")]
        world.backend.files.append(listed_file("Another.pdf", file_id="f6"))
        world.index()
        reads = len(world.pdf_reads)

        _, rows = world.index()

        # the map kept the links of f4 only, so f6 is the one PDF read again
        assert len(world.pdf_reads) == reads + 1
        assert rows["f6"]["related_docs"] == "f2"
        assert rows["f4"]["related_docs"] == "f2"

    def test_a_pdf_that_crosses_the_stored_link_cap_keeps_all_its_links_on_the_next_run(self, world, monkeypatch):
        monkeypatch.setattr(rel, "MAX_STORED_PDF_LINKS", 1)
        world.index()
        world.backend.files.append(listed_file("later.txt", file_id="f5"))

        world.index()
        _, rows = world.index()

        assert ids(rows["f4"]["related_docs"]) == {"f2", "f5"}
        assert rows["f5"]["referenced_by"] == "f4"

    def test_a_target_added_later_matches_a_link_the_pdf_kept(self, world):
        world.index()
        world.backend.files.append(listed_file("later.txt", file_id="f5"))
        reads = len(world.pdf_reads)

        report, rows = world.index()

        assert len(world.pdf_reads) == reads
        assert ids(rows["f4"]["related_docs"]) == {"f2", "f5"}
        assert rows["f5"]["referenced_by"] == "f4"
        assert "Later" not in json.dumps(group(report, ReportKind.INDEXED, "related_links_unmatched"))

    def test_a_document_that_loses_its_last_link_gets_an_empty_value(self, world):
        world.index()
        world.backend.files = [f for f in world.backend.files if f["Name"] != "linked.txt"]
        world.backend.pages = {"Home.aspx": ("p1", [EXTRA, TRAVEL]), "Travel.aspx": ("p2", [EXTRA])}

        _, rows = world.index()

        assert "f2" not in rows
        assert rows["f1"]["related_docs"] == "" and rows["f4"]["related_docs"] == ""

    def test_the_links_of_one_run_do_not_reach_the_next_run_of_the_wrapper(self, world):
        world.index()
        world.pdf_links = []
        world.backend.files = [f for f in world.backend.files if f["Name"] != POLICY]

        _, rows = world.index()

        assert "f4" not in rows
        assert POLICY_URL not in rows["f2"]["referenced_by"]

    def test_a_pdf_stored_without_the_section_mark_is_downloaded_again(self, world):
        world.index()
        for row in world.store.data_rows():
            row["metadata"].pop("related_sections_read", None)
        reads = len(world.pdf_reads)

        world.index()

        assert len(world.pdf_reads) == reads + 1

    def test_other_section_names_download_the_pdf_again(self, world):
        world.index()
        reads = world.pdf_reads[:]

        world.index(related_sections=["Annex"])

        assert reads == [("Related artifacts", "Related documents")]
        assert world.pdf_reads[-1] == ("Annex",)

    def test_an_unreadable_pdf_section_warns_and_is_read_again_by_the_next_run(self, world, monkeypatch):
        def broken(content, names):
            raise ValueError("broken pdf")

        monkeypatch.setattr(api_wrapper, "section_links", broken)

        report, rows = world.index()

        assert "related_sections_read" not in rows["f4"]
        assert "The related section of 1 PDF(s) could not be read" in report["warnings"]

    def test_a_pdf_that_cannot_be_opened_is_counted_read_again_and_keeps_its_old_edges(self, world, monkeypatch):
        real = related_sections.section_links
        world.index()
        for row in world.store.data_rows():
            row["metadata"].pop("related_sections_read", None)
        reads = []

        def unopenable(content, names):
            reads.append(names)
            return real(b"this is not a pdf", names)

        monkeypatch.setattr(api_wrapper, "section_links", unopenable)

        report, rows = world.index()

        assert len(reads) == 1
        assert "related_sections_read" not in rows["f4"]
        assert rows["f4"]["related_docs"] == "f2"
        assert "The related section of 1 PDF(s) could not be read" in report["warnings"]
        meta = world.toolkit.get_index_meta(INDEX_NAME)["metadata"]
        _, pdf_links, _ = api_wrapper.decode_map(SharepointApiWrapper._stored_run_fact(meta, "relation_map"))
        assert pdf_links == {"f4": world.pdf_links}

        _, rows = world.index()

        assert len(reads) == 2
        assert "related_sections_read" not in rows["f4"]

    def test_a_pdf_with_no_section_link_has_no_map_entry_and_is_not_downloaded_again(self, world):
        world.pdf_links = []
        world.index()
        reads = len(world.pdf_reads)

        _, rows = world.index()

        assert rows["f4"]["related_sections_links"] == 0
        assert api_wrapper.decode_map(recorded_map(world)).pdf_links == {}
        assert len(world.pdf_reads) == reads

    def test_a_pdf_with_no_map_entry_and_no_stored_count_is_downloaded_again(self, world):
        world.pdf_links = []
        world.index()
        for row in world.store.data_rows():
            row["metadata"].pop("related_sections_links", None)
        reads = len(world.pdf_reads)

        world.index()

        assert len(world.pdf_reads) == reads + 1

    def test_an_empty_section_list_reads_no_pdf_section(self, world):
        _, rows = world.index(related_sections=[])

        assert world.pdf_reads == []
        assert not rows["f4"].get("related_docs") and "related_sections_read" not in rows["f4"]


class TestOptionOff:
    def test_a_run_without_site_pages_relates_nothing_and_stamps_nothing(self, world):
        result = world.toolkit.index_data(index_name=INDEX_NAME)
        rows = {row["metadata"]["id"]: row["metadata"] for row in world.store.data_rows()}

        assert all(key not in row for row in rows.values() for key in RELATION_KEYS)
        assert world.adapter.stamps == [] and world.pdf_reads == []
        meta = world.toolkit.get_index_meta(INDEX_NAME)["metadata"]
        assert SharepointApiWrapper._stored_run_fact(meta, "relation_map") is None
        assert "related_links_unmatched" not in json.dumps(result)

    def test_the_default_section_names_leave_the_scope_as_it_was(self, world):
        world.index()
        meta = world.toolkit.get_index_meta(INDEX_NAME)["metadata"]

        assert "related_sections" not in SharepointApiWrapper._stored_last_run_scope(meta)

    def test_other_section_names_are_part_of_the_scope(self, world):
        world.index(related_sections=["Annex", "Links"])
        meta = world.toolkit.get_index_meta(INDEX_NAME)["metadata"]

        assert SharepointApiWrapper._stored_last_run_scope(meta)["related_sections"] == ["annex", "links"]


class TestRelatedSectionsSetting:
    @pytest.mark.parametrize("value", ["Related artifacts", 5, [3], ["a"] * 11, ["x" * 81], {"a": 1}])
    def test_a_bad_value_is_refused_with_status_400(self, value):
        with pytest.raises(ToolException) as raised:
            read_related_sections(value)

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("value", ["Related artifacts", 5, ["a"] * 11, ["x" * 81]])
    def test_a_bad_value_stops_the_run_before_any_listing(self, world, value):
        with pytest.raises(ToolException):
            world.toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True, related_sections=value)

        assert world.backend.page_requests == [] and world.backend.content_reads == []

    def test_none_gives_the_default_names_and_an_empty_list_none(self):
        assert read_related_sections(None) == ("Related artifacts", "Related documents")
        assert read_related_sections([]) == ()

    def test_names_at_the_caps_pass_and_a_repeat_in_other_case_counts_once(self):
        assert len(read_related_sections([f"name {number}" for number in range(10)])) == 10
        assert read_related_sections(["x" * 80]) == ("x" * 80,)
        assert read_related_sections([" Annex ", "ANNEX"]) == ("Annex",)


class TestRelationFailures:
    def test_a_failed_stamp_keeps_the_run_complete_and_warns_once(self, world, monkeypatch):
        world.adapter.fail_with = RuntimeError("store down")
        base_stamp = BaseIndexerToolkit._restamp_unchanged_rows
        base_ran = []
        monkeypatch.setattr(BaseIndexerToolkit, "_restamp_unchanged_rows",
                            lambda self: (base_ran.append(True), base_stamp(self))[1])

        report, rows = world.index()

        assert base_ran == [True]
        assert sorted(rows) == ["f1", "f2", "f3", "f4", "p1", "p2"]
        assert report["status"] == "ok"
        warnings = [w for w in report["warnings"] if w.startswith("Links between documents could not be written")]
        assert len(warnings) == 1

    def test_a_stamp_that_wrote_no_row_warns_once_and_keeps_the_run_complete(self, world):
        world.adapter.report_written = 0

        report, rows = world.index()

        assert sorted(rows) == ["f1", "f2", "f3", "f4", "p1", "p2"]
        assert report["status"] == "ok"
        warnings = [w for w in report["warnings"] if w.startswith("Links between documents could not be written")]
        assert len(warnings) == 1

    def test_an_adapter_without_the_row_stamp_adds_no_warning(self, world, monkeypatch):
        monkeypatch.setattr(StampingAdapter, "stamp_source_target", VectorStoreAdapter.stamp_source_target)

        report, rows = world.index()

        assert sorted(rows) == ["f1", "f2", "f3", "f4", "p1", "p2"]
        assert [w for w in report.get("warnings", []) if w.startswith("Links between documents")] == []

    def test_a_failed_row_read_keeps_the_run_complete_and_warns(self, world, monkeypatch):
        read_rows = SharepointApiWrapper._get_indexed_data
        stamp = SharepointApiWrapper._stamp_relations
        stamping = []

        def read(self, index_name):
            if stamping:
                raise RuntimeError("read failed")
            return read_rows(self, index_name)

        def stamp_with_failing_read(self, run):
            stamping.append(True)
            return stamp(self, run)

        monkeypatch.setattr(SharepointApiWrapper, "_get_indexed_data", read)
        monkeypatch.setattr(SharepointApiWrapper, "_stamp_relations", stamp_with_failing_read)

        report, rows = world.index()

        assert sorted(rows) == ["f1", "f2", "f3", "f4", "p1", "p2"]
        assert [w for w in report["warnings"] if w.startswith("Links between documents could not be written")]

    def test_a_failed_join_keeps_the_old_map_and_warns(self, world, monkeypatch):
        world.index()
        before = world.toolkit.get_index_meta(INDEX_NAME)["metadata"]

        def fail(*args, **kwargs):
            raise RuntimeError("join failed")

        monkeypatch.setattr(SharepointApiWrapper, "_join_relations", fail)

        report, _ = world.index()

        assert [w for w in report["warnings"] if w.startswith("Links between documents could not be computed")]
        after = world.toolkit.get_index_meta(INDEX_NAME)["metadata"]
        assert SharepointApiWrapper._stored_run_fact(after, "relation_map") == \
            SharepointApiWrapper._stored_run_fact(before, "relation_map")


def recorded_map(world):
    meta = world.toolkit.get_index_meta(INDEX_NAME)["metadata"]
    return SharepointApiWrapper._stored_run_fact(meta, "relation_map")


def map_edges(world):
    return api_wrapper.decode_map(recorded_map(world)).edges


def refuse_requests(world, monkeypatch, *, ending=None, containing=None):
    """Make the Graph requests whose URL ends or holds a text fail, as a page list or a page can."""
    get_json = world.backend.get_json

    def refuse(url, params=None):
        if (ending and url.endswith(ending)) or (containing and containing in url):
            raise RuntimeError("request failed")
        return get_json(url, params)

    monkeypatch.setattr(world.backend, "get_json", refuse)


def tool_ids(world, document):
    result = world.toolkit.get_related_documents(INDEX_NAME, document)
    return {item["id"] for item in result["related"]}, result


class TestGapsKeepStoredLinks:
    PAGE_LIST = "/pages/microsoft.graph.sitePage"

    def test_a_second_run_whose_page_list_cannot_be_read_keeps_the_page_links(self, world, monkeypatch):
        world.index()
        refuse_requests(world, monkeypatch, ending=self.PAGE_LIST)

        _, rows = world.index()

        assert ids(rows["f2"]["referenced_by"]) == {"p1", "f1", "f4"}
        assert ids(rows["f3"]["referenced_by"]) == {"p1", "p2"}
        assert ids(rows["p1"]["related_docs"]) == {"f2", "f3", "p2"}
        edges = map_edges(world)
        assert set(edges["p1"]) == {"f2", "f3", "p2"} and edges["p2"] == ["f3"]

    def test_a_page_that_cannot_be_read_keeps_its_stored_links_and_the_page_that_links_it_too(
            self, world, monkeypatch):
        world.index()
        refuse_requests(world, monkeypatch, containing="/pages/p2/")

        _, rows = world.index()

        assert "p2" in rows and rows["p2"]["related_docs"] == "f3"
        assert ids(rows["f3"]["referenced_by"]) == {"p1", "p2"}
        # p1 links the page the walk could not read, so its links are not all judged
        assert ids(rows["p1"]["related_docs"]) == {"f2", "f3", "p2"}

    def test_a_page_past_a_lowered_page_limit_keeps_its_row_and_links_and_the_tool_agrees(self, world):
        world.index()

        _, rows = world.index(site_pages_limit=1)

        assert "p2" in rows and rows["p2"]["related_docs"] == "f3"
        assert ids(rows["f3"]["referenced_by"]) == {"p1", "p2"}
        found, result = tool_ids(world, "f3")
        assert found == {"p1", "p2"} and result["truncated"] is False

    def test_a_page_read_in_full_that_links_a_page_past_the_limit_keeps_that_link(self, world):
        world.index()

        _, rows = world.index(site_pages_limit=1)

        assert ids(rows["p1"]["related_docs"]) == {"f2", "f3", "p2"}
        assert rows["p2"]["referenced_by"] == "p1"

    def test_a_page_with_a_link_graph_cannot_check_keeps_all_its_stored_links(self, world, monkeypatch):
        world.index()
        find_linked_file = world.backend.find_linked_file

        def cannot_check(url):
            if url == EXTRA:
                raise RuntimeError("graph did not answer")
            return find_linked_file(url)

        monkeypatch.setattr(world.backend, "find_linked_file", cannot_check)

        _, rows = world.index()

        assert ids(rows["p1"]["related_docs"]) == {"f2", "f3", "p2"}
        assert ids(rows["p2"]["related_docs"]) == {"f3"}
        assert ids(rows["f3"]["referenced_by"]) == {"p1", "p2"}

    def test_a_file_a_page_read_in_full_no_longer_links_loses_the_link_in_both_rows(self, world, monkeypatch):
        world.index()
        # p1 stops linking p2 and f3; p2 cannot be read, so f3 keeps its row through the gap
        world.backend.pages = {"Home.aspx": ("p1", [LISTED]), "Travel.aspx": ("p2", [EXTRA])}
        refuse_requests(world, monkeypatch, containing="/pages/p2/")

        _, rows = world.index()

        assert "f3" in rows
        assert ids(rows["p1"]["related_docs"]) == {"f2"}
        assert ids(rows["f3"]["referenced_by"]) == {"p2"}
        assert rows["p2"]["referenced_by"] == ""
        assert tool_ids(world, "f3")[0] == {"p2"}

    def test_a_library_row_outside_the_run_keeps_its_links(self, world):
        world.index()

        _, rows = world.index(limit_files=0)

        assert rows["f1"]["related_docs"] == "f2"
        assert rows["f4"]["related_docs"] == "f2"
        assert ids(rows["f2"]["referenced_by"]) == {"p1", "f1", "f4"}


class TestLinksToDocumentsWithNoRow:
    def test_a_link_to_a_file_that_ends_with_no_row_is_not_stamped_or_recorded(self, world, monkeypatch):
        world.backend.files.append(listed_file("broken.txt", file_id="f7"))
        read_text_file = world.backend.load_file_content_in_bytes

        def read(path):
            if path.endswith("broken.txt"):
                raise RuntimeError("download failed")
            return read_text_file(path)

        monkeypatch.setattr(world.backend, "load_file_content_in_bytes", read)
        world.pdf_links = [(LISTED, "Linked"), (f"{SITE}/Lib/broken.txt", "Broken")]

        _, rows = world.index()

        assert "f7" not in rows
        assert rows["f4"]["related_docs"] == "f2"
        assert "f7" not in json.dumps(map_edges(world))
        assert "f7" not in tool_ids(world, "f4")[0]

    def test_ids_with_no_row_do_not_count_toward_the_tool_cap(self, world):
        world.index()
        stale = "; ".join(f"gone-{number}" for number in range(rel.MAX_RELATED_RESULTS + 50))
        for row in world.store.data_rows():
            if row["metadata"]["id"] == "f1":
                row["metadata"]["related_docs"] = f"f2; {stale}"

        found, result = tool_ids(world, "f1")

        assert found == {"f2"} and result["truncated"] is False


class TestStampBatches:
    def test_a_failed_later_batch_leaves_the_lead_row_unstamped_and_the_next_run_writes_the_group(
            self, world, monkeypatch):
        world.index()
        lead = world.store.chunks_of("f4")[0]
        for number in range(501):
            world.store.rows[f"f4-chunk-{number}"] = {
                "content": "more", "metadata": {**lead["metadata"], "chunk_id": f"c{number}"}}
        world.backend.files.append(listed_file("later.txt", file_id="f5"))
        world.adapter.batch_size = 500
        world.adapter.failed_batches = {1}

        report, _ = world.index()

        # the PDF keeps its links, so its group has the new target; the second batch of its chunks failed
        assert lead["metadata"]["related_docs"] == "f2"
        assert world.store.rows["f4-chunk-0"]["metadata"]["related_docs"] == "f2; f5"
        assert [w for w in report["warnings"] if w.startswith("Links between documents could not be written")]

        world.adapter.failed_batches = set()
        world.index()

        assert {row["metadata"]["related_docs"] for row in world.store.chunks_of("f4")} == {"f2; f5"}


class TestMapCap:
    def test_a_map_cap_below_the_link_count_leaves_the_tool_and_the_rows_in_agreement(self, world, monkeypatch):
        monkeypatch.setattr(rel, "MAX_MAP_EDGES", 2)
        _, rows = world.index()

        for item_id, metadata in rows.items():
            stamped = ids(metadata.get("related_docs", "")) | ids(metadata.get("referenced_by", ""))
            found, result = tool_ids(world, item_id)
            assert found == stamped, item_id
            assert result["truncated"] is False
        assert api_wrapper.decode_map(recorded_map(world)).capped > 2

    @pytest.mark.parametrize("cap, truncated", [(2, True), (3000, False)])
    def test_a_store_without_the_row_stamp_reports_a_cut_map_as_truncated(
            self, world, monkeypatch, cap, truncated):
        monkeypatch.setattr(StampingAdapter, "stamp_source_target", VectorStoreAdapter.stamp_source_target)
        monkeypatch.setattr(rel, "MAX_MAP_EDGES", cap)
        world.index()

        result = world.toolkit.get_related_documents(INDEX_NAME, "f2")

        assert result["truncated"] is truncated


class TestRunsThatCannotJudge:
    def test_a_run_whose_sign_in_cannot_read_pages_records_no_map_and_stamps_nothing(self, world, monkeypatch):
        world.index()
        before = recorded_map(world)
        stamps = len(world.adapter.stamps)
        reads = len(world.pdf_reads)
        with monkeypatch.context() as inactive:
            inactive.setattr(SharepointApiWrapper, "_read_site_pages", lambda self, kwargs: None)
            world.index()

        assert recorded_map(world) == before and len(world.adapter.stamps) == stamps

        _, rows = world.index()

        # the PDF is not downloaded again and keeps its link
        assert len(world.pdf_reads) == reads
        assert rows["f4"]["related_docs"] == "f2"

    def test_a_stamp_whose_row_read_fails_keeps_the_last_map_and_warns_once(self, world, monkeypatch):
        world.index()
        before = recorded_map(world)
        world.backend.pages = {"Home.aspx": ("p1", [LISTED, TRAVEL]), "Travel.aspx": ("p2", [EXTRA])}
        read_rows = SharepointApiWrapper._get_indexed_data
        stamp = SharepointApiWrapper._stamp_relations
        stamping = []

        def read(self, index_name):
            if stamping:
                raise RuntimeError("read failed")
            return read_rows(self, index_name)

        def stamp_with_failing_read(self, run):
            stamping.append(True)
            return stamp(self, run)

        with monkeypatch.context() as failing:
            failing.setattr(SharepointApiWrapper, "_get_indexed_data", read)
            failing.setattr(SharepointApiWrapper, "_stamp_relations", stamp_with_failing_read)
            report, _ = world.index()

        assert stamping == [True]
        assert recorded_map(world) == before
        warnings = [w for w in report["warnings"] if w.startswith("Links between documents could not be written")]
        assert len(warnings) == 1


class TestGetRelatedDocuments:
    def test_depth_outside_one_and_two_is_refused_before_any_read(self, world, monkeypatch):
        read = MagicMock()
        monkeypatch.setattr(SharepointApiWrapper, "get_index_meta", read)

        for depth in (0, 3, True, "1"):
            with pytest.raises(ToolException):
                world.toolkit.get_related_documents(INDEX_NAME, "p1", depth)

        read.assert_not_called()

    @pytest.mark.parametrize("index_name, document", [("", "p1"), (INDEX_NAME, " "), (None, "p1"), (INDEX_NAME, 5)])
    def test_an_empty_or_wrong_argument_is_refused(self, world, index_name, document):
        with pytest.raises(ToolException):
            world.toolkit.get_related_documents(index_name, document)

    def test_an_unknown_index_is_refused(self, world):
        with pytest.raises(ToolException, match="not found"):
            world.toolkit.get_related_documents("nothing", "p1")

    def test_an_index_without_a_map_is_refused(self, world):
        world.toolkit.index_data(index_name=INDEX_NAME)

        with pytest.raises(ToolException, match="holds no document relations"):
            world.toolkit.get_related_documents(INDEX_NAME, "p1")

    def test_a_document_that_is_not_in_the_index_is_refused(self, world):
        world.index()

        with pytest.raises(ToolException, match="is not in index"):
            world.toolkit.get_related_documents(INDEX_NAME, "nowhere.docx")

    def test_depth_one_gives_both_directions_with_name_url_and_section(self, world):
        world.index()

        result = world.toolkit.get_related_documents(INDEX_NAME, "f2")

        found = {(item["id"], item["direction"]) for item in result["related"]}
        assert found == {("p1", "referenced_by"), ("f1", "referenced_by"), ("f4", "referenced_by")}
        page = next(item for item in result["related"] if item["id"] == "p1")
        assert page["name"] == "Home.aspx" and page["url"] and page["depth"] == 1 and "section_path" in page
        assert result["truncated"] is False and result["document"]["id"] == "f2"

    def test_depth_two_adds_the_documents_of_the_documents(self, world):
        world.index()

        result = world.toolkit.get_related_documents(INDEX_NAME, "f4", 2)

        by_id = {item["id"]: item for item in result["related"]}
        assert by_id["f2"]["depth"] == 1 and by_id["p1"]["depth"] == 2

    def test_a_document_is_found_by_its_url_and_by_its_unique_name(self, world):
        world.index()

        by_url = world.toolkit.get_related_documents(INDEX_NAME, POLICY_URL)
        by_name = world.toolkit.get_related_documents(INDEX_NAME, POLICY)

        assert by_url["document"]["id"] == by_name["document"]["id"] == "f4"

    def test_a_map_of_an_index_with_site_pages_off_is_refused(self, world, monkeypatch):
        world.index()
        monkeypatch.setattr(SharepointApiWrapper, "_stored_last_run_scope",
                            staticmethod(lambda metadata: {"include_site_pages": False}))

        with pytest.raises(ToolException, match="holds no document relations"):
            world.toolkit.get_related_documents(INDEX_NAME, "f2")


class TestPageChangeCheck:
    def changed(self, world, monkeypatch, modified="2027-02-02"):
        """The page list after one edit (Home), one new page (News) and one deleted page (Travel)."""
        world.index()
        world.backend.pages = {"Home.aspx": ("p1", [LISTED]), "News.aspx": ("p3", [])}
        get_json = world.backend.get_json

        def lists_new_dates(url, params=None):
            answer = get_json(url, params)
            for page in answer.get("value", []):
                if page["id"] == "p1":
                    page["lastModifiedDateTime"] = modified
            return answer

        monkeypatch.setattr(world.backend, "get_json", lists_new_dates)
        return world.toolkit.check_for_changes(INDEX_NAME)

    def test_added_changed_and_removed_pages_are_reported(self, world, monkeypatch):
        report = self.changed(world, monkeypatch)

        assert report["status"] == "needs_clean_reindex"
        assert report["items"]["added"] == ["/sites/x/SitePages/News.aspx"]
        assert report["items"]["changed"] == ["/sites/x/SitePages/Home.aspx"]
        assert report["items"]["removed"] == ["/sites/x/SitePages/Travel.aspx"]

    def test_the_check_reads_the_page_list_once_and_no_page_content(self, world, monkeypatch):
        self.changed(world, monkeypatch)
        world.backend.page_requests.clear()

        world.toolkit.check_for_changes(INDEX_NAME)

        assert len(world.backend.page_requests) == 1
        assert world.backend.page_requests[0].endswith("/pages/microsoft.graph.sitePage")

    def test_a_failed_page_list_gives_no_removed_page_and_still_reports_a_changed_file(self, world, monkeypatch):
        world.index()
        world.backend.files[0]["Modified"] = "2027-03-03"

        def refuse(url, params=None):
            raise RuntimeError("list failed")

        monkeypatch.setattr(world.backend, "get_json", refuse)
        report = world.toolkit.check_for_changes(INDEX_NAME)

        assert report["items"]["removed"] == []
        assert report["items"]["changed"] == ["/sites/x/Lib/a.txt"]
        assert report["warnings"]

    def test_a_start_page_keeps_the_site_pages_unchecked(self, world, monkeypatch):
        world.index(site_pages_start=HOME)
        monkeypatch.setattr(SharepointApiWrapper, "_stored_index_configuration",
                            staticmethod(lambda metadata: {"include_site_pages": True, "site_pages_start": HOME}))
        world.backend.page_requests.clear()

        report = world.toolkit.check_for_changes(INDEX_NAME)

        assert "Site pages are not checked" in report["warnings"]
        assert world.backend.page_requests == []


    def test_pages_over_the_page_limit_leave_the_listing_complete_and_a_removed_file_is_reported(
            self, world, monkeypatch):
        world.index(site_pages_limit=1)
        monkeypatch.setattr(SharepointApiWrapper, "_stored_index_configuration",
                            staticmethod(lambda metadata: {"include_site_pages": True, "site_pages_limit": 1}))
        world.backend.files = [f for f in world.backend.files if f["Name"] != "a.txt"]

        listing = world.toolkit._list_source_items({"include_site_pages": True, "site_pages_limit": 1})
        report = world.toolkit.check_for_changes(INDEX_NAME)

        assert listing.complete and listing.gaps == []
        assert [item.key for item in listing.items if item.key.startswith("p")] == ["p1"]
        assert report["items"]["removed"] == ["/sites/x/Lib/a.txt"]

    def test_a_pages_only_index_checks_its_page_rows(self, world, monkeypatch):
        world.index(limit_files=0)
        monkeypatch.setattr(SharepointApiWrapper, "_stored_index_configuration",
                            staticmethod(lambda metadata: {"include_site_pages": True, "limit_files": 0}))
        world.backend.pages = {"Home.aspx": ("p1", [LISTED])}

        report = world.toolkit.check_for_changes(INDEX_NAME)

        assert report["items"]["removed"] == ["/sites/x/SitePages/Travel.aspx"]


class TestSectionFilter:
    def test_the_stored_section_values_are_strings_a_filter_can_match(self, world):
        _, rows = world.index()

        assert all(isinstance(rows[key]["section"], str) and isinstance(rows[key]["section_path"], str)
                   for key in ("p1", "p2", "f1", "f3"))
        assert rows["f3"]["section_path"] == "Policies / Travel — Reise"
        assert rows["f1"]["section"] == "Other"

    def test_the_stored_form_of_a_row_keeps_the_section_strings(self):
        page = {"section": "Policies", "section_path": "Policies / Travel", "source_type": "site_page"}

        assert stored_metadata_form(page) == page

    @pytest.mark.parametrize("condition", [{"$eq": "Other"}, {"$like": "Policies /%"}])
    def test_a_section_condition_passes_into_the_collection_filter(self, world, condition):
        built = world.toolkit._build_collection_filter({"section_path": condition}, INDEX_NAME)

        assert built["$and"][0] == {"section_path": condition, "collection": {"$eq": INDEX_NAME}}
