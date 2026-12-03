"""An index run of a SharePoint toolkit, with and without its site pages."""
import json
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.tools import ToolException
from pydantic import ValidationError, create_model

from elitea_sdk.runtime.tools.vectorstore_base import VectorStoreWrapperBase
from elitea_sdk.runtime.utils.utils import IndexerKeywords
from elitea_sdk.tools.base_indexer_toolkit import IndexingStats, _IndexRunState
from elitea_sdk.tools.sharepoint.api_wrapper import SharepointApiWrapper
from elitea_sdk.tools.sharepoint.graph_wrapper import SharepointGraphWrapper
from elitea_sdk.tools.sharepoint.library_metadata import JoinCounts, LibraryEntry, LibraryIndex, LibrarySettings
from tests.tools.sharepoint.helpers import SITE, Backend, listed_file, toolkit_with
from tests.tools.test_clean_index_after_change_check import INDEX_NAME, FakeVectorStore, StagedAdapter
from tests.tools.test_indexing_report import ReportKind, group

HOME = f"{SITE}/SitePages/Home.aspx"
TRAVEL = f"{SITE}/SitePages/Travel.aspx"
LISTED = f"{SITE}/Lib/linked.txt"
EXTRA = f"{SITE}/Other/extra.txt"
MENU = {"Nodes": [{"Title": "Policies", "SimpleUrl": "", "Nodes": [
    {"Title": "Travel — Reise", "SimpleUrl": "/sites/x/SitePages/Travel.aspx", "Nodes": []}]}]}
TRAVEL_SECTION = ("Policies / Travel — Reise", "Travel — Reise")
OTHER = ("Other", "Other")


def drive_item(item_id, name, url):
    return {"id": item_id, "name": name, "webUrl": url, "createdDateTime": "c",
            "lastModifiedDateTime": "2026-01-01", "file": {},
            "parentReference": {"path": "/drives/d/root:/Docs"}}


class PagesBackend(Backend, SharepointGraphWrapper):
    """The delegated Graph backend with its network calls replaced."""

    def __init__(self):
        super().__init__([listed_file("a.txt", file_id="f1"), listed_file("linked.txt", file_id="f2")])
        self.pages = {"Home.aspx": ("p1", [LISTED, EXTRA, TRAVEL]), "Travel.aspx": ("p2", [EXTRA])}
        self.linked = {LISTED: drive_item("f2", "linked.txt", LISTED),
                       EXTRA: drive_item("f3", "extra.txt", EXTRA)}
        self.page_requests = []
        self.token_requests = 0

    def library_list_client(self):
        return self

    def site_id(self):
        return "site-1"

    def get_json(self, url, params=None):
        self.page_requests.append(url)
        if url.endswith("/pages/microsoft.graph.sitePage"):
            return {"value": [{"id": page_id, "name": name, "title": name[:-5], "webUrl": f"{SITE}/SitePages/{name}",
                               "lastModifiedDateTime": "2026-01-01"} for name, (page_id, _) in self.pages.items()]}
        links = next(links for page_id, links in self.pages.values() if f"/pages/{page_id}/" in url)
        html = "<p>Grüße</p>" + "".join(f'<a href="{link}">link</a>' for link in links)
        return {"canvasLayout": {"horizontalSections": [{"columns": [{"webparts": [{"innerHtml": html}]}]}]}}

    def find_linked_file(self, url):
        return self.linked.get(url)

    def get_sharepoint_token(self):
        self.token_requests += 1
        return "sp-token"

    def load_file_content_in_bytes(self, path):
        self.content_reads.append(path)
        return f"content of {path}".encode()


def toolkit_for(backend, navigation=True):
    toolkit = toolkit_with(backend)
    if navigation is not None:
        toolkit.read_site_navigation = navigation
    toolkit._indexing_stats = IndexingStats()
    toolkit._index_run = _IndexRunState(run_id="r", clean_index=False)
    return toolkit


@pytest.fixture(autouse=True)
def menu():
    answer = MagicMock(status_code=200, headers={})
    answer.iter_content.side_effect = lambda **kwargs: iter([json.dumps(MENU).encode()])
    with patch("requests.get", return_value=answer) as get:
        yield get


def load(toolkit, **kwargs):
    kwargs.setdefault("include_site_pages", True)
    return list(toolkit._base_loader(**kwargs))


def sections(documents):
    return {d.metadata["id"]: (d.metadata["section_path"], d.metadata["section"]) for d in documents}


def library_toolkit(fields_by_name, categories=None):
    """A toolkit whose run with library_lists joins files to a list holding these fields, and the counts."""
    index = LibraryIndex()
    for item_id, (name, fields) in enumerate(fields_by_name.items()):
        index.add(LibraryEntry("Lib", str(item_id), None, name, fields))
    library = LibrarySettings.from_settings(["Lib"], None, categories), index, JoinCounts()
    toolkit = toolkit_for(PagesBackend())
    # The file listing names no lists, so only the loader gets a join, as in the product
    toolkit._library_join_context = lambda lists=None, *args, **kwargs: library if lists else None
    return toolkit, library[2]


def load_with_library(toolkit, **kwargs):
    return load(toolkit, library_lists=["Lib"], **kwargs)


def toolkit_that_reads_the_lists():
    toolkit = toolkit_for(PagesBackend())
    toolkit._library_join_context = SharepointApiWrapper._library_join_context.__get__(toolkit)
    return toolkit


class TestOptionOff:
    def test_the_loader_gives_the_listed_files_and_asks_for_nothing_else(self, menu):
        backend = PagesBackend()
        toolkit = toolkit_for(backend, navigation=None)

        documents = list(toolkit._base_loader(path="Lib", site_pages_start="/sites/x", site_pages_limit=1))

        assert [d.metadata for d in documents] == [
            {"Name": name, "Path": f"/sites/x/Lib/{name}", "Created": "c", "updated_on": "2026-01-01",
             "Link": f"{SITE}/Lib/{name}", "id": file_id}
            for name, file_id in (("a.txt", "f1"), ("linked.txt", "f2"))]
        assert backend.calls == [{"folder": "Lib", "limit": 10000, "form": None, "include": None, "skip": None}]
        assert backend.page_requests == [] and backend.token_requests == 0
        menu.assert_not_called()
        assert toolkit._index_run.loader_attested

    def test_the_page_settings_change_the_scope_only_with_the_option_on(self):
        toolkit = toolkit_for(PagesBackend())
        settings = {"site_pages_start": " /sites/x/SitePages ", "site_pages_limit": 7}

        assert toolkit._run_scope_keys({**settings, "include_site_pages": False}) == toolkit._run_scope_keys({})
        on = toolkit._run_scope_keys({**settings, "include_site_pages": True})
        assert {key: on[key] for key in on if key not in toolkit._run_scope_keys({})} == {
            "include_site_pages": True, "site_pages_start": "/sites/x/SitePages", "site_pages_limit": 7}
        assert toolkit._run_scope_keys({"include_site_pages": True}) == toolkit._run_scope_keys(
            {"include_site_pages": True, "site_pages_start": "  ", "site_pages_limit": 500})


class TestOptionOn:
    def test_files_pages_and_linked_files_come_once_each_with_their_section(self):
        toolkit = toolkit_for(PagesBackend())

        documents = load(toolkit)

        assert [(d.metadata["id"], d.metadata.get("source_type")) for d in documents] == [
            ("f1", None), ("f2", None), ("p1", "site_page"), ("p2", "site_page"), ("f3", "site_page_link")]
        assert sections(documents) == {
            "f1": OTHER, "f2": OTHER, "p1": OTHER, "p2": TRAVEL_SECTION, "f3": TRAVEL_SECTION}
        assert {d.metadata["id"]: d.metadata["linked_from"] for d in documents} == {
            "f1": "", "f2": HOME, "p1": "", "p2": HOME, "f3": f"{HOME}; {TRAVEL}"}
        assert documents[3].metadata == {
            "source_type": "site_page", "id": "p2", "title": "Travel", "Name": "Travel.aspx",
            "Path": "/sites/x/SitePages/Travel.aspx", "Link": TRAVEL, "updated_on": "2026-01-01",
            "section_path": TRAVEL_SECTION[0], "section": TRAVEL_SECTION[1], "linked_from": HOME}
        assert documents[4].metadata["Path"] == "/drives/d/root:/Docs/extra.txt"
        stats = toolkit.get_indexing_stats()
        assert stats.site_pages_read == {"/sites/x/SitePages/Home.aspx", "/sites/x/SitePages/Travel.aspx"}
        assert stats.documents_from_site_pages == {"/sites/x/Lib/linked.txt", "/sites/x/Other/extra.txt"}
        assert stats.source_warnings == []

    def test_a_document_the_navigation_links_has_that_section(self, menu):
        menu_with_file = {"Nodes": [{"Title": "Forms", "SimpleUrl": f"{SITE}/Lib/a.txt"}]}
        menu.return_value.iter_content.side_effect = lambda **kwargs: iter([json.dumps(menu_with_file).encode()])
        backend = PagesBackend()
        backend.linked[f"{SITE}/Lib/a.txt"] = drive_item("f1", "a.txt", f"{SITE}/Lib/a.txt")

        assert sections(load(toolkit_for(backend)))["f1"] == ("Forms", "Forms")

    def test_a_navigation_link_that_cannot_be_checked_warns_and_still_allows_removal(self, menu):
        menu_with_file = {"Nodes": [{"Title": "Forms", "SimpleUrl": f"{SITE}/Lib/broken.txt"}]}
        menu.return_value.iter_content.side_effect = lambda **kwargs: iter([json.dumps(menu_with_file).encode()])
        backend = PagesBackend()
        backend.find_linked_file = MagicMock(side_effect=lambda url: backend.linked[url])
        toolkit = toolkit_for(backend)

        load(toolkit)

        assert any("navigation" in w and "could not be checked" in w
                   for w in toolkit.get_indexing_stats().source_warnings)
        assert toolkit._index_run.loader_attested

    def test_the_extension_filters_apply_to_linked_files(self):
        toolkit = toolkit_for(PagesBackend())

        documents = load(toolkit, skip_extensions=["extra.*"])

        assert "f3" not in sections(documents)
        assert "extra.txt" in toolkit.get_indexing_stats().documents_skipped_filtered

    @pytest.mark.parametrize("pattern", ["txt", ".txt", "*.txt", "TXT"])
    @pytest.mark.parametrize("setting, loaded", [("include_extensions", True), ("skip_extensions", False)])
    def test_linked_files_follow_the_extension_rules_of_listed_files(self, setting, loaded, pattern):
        documents = load(toolkit_for(PagesBackend()), **{setting: [pattern]})

        assert ("f3" in sections(documents)) is loaded

    def test_a_blank_include_pattern_keeps_the_linked_files(self):
        assert "f3" in sections(load(toolkit_for(PagesBackend()), include_extensions=[""]))

    @pytest.mark.parametrize("category, loaded", [("HR", True), ("Legal", False)])
    def test_a_linked_file_after_the_file_limit_is_loaded_when_its_category_passes(self, category, loaded):
        toolkit, _ = library_toolkit(
            {"a.txt": {"category": "HR"}, "linked.txt": {"category": category}}, ["HR"])

        documents = load_with_library(toolkit, limit_files=1)

        assert [d.metadata.get("source_type") for d in documents if d.metadata["id"] == "f2"] == (
            ["site_page_link"] if loaded else [])
        assert [d.metadata["id"] for d in documents][0] == "f1"

    def test_a_file_the_categories_filter_drops_is_judged_once(self):
        toolkit, counts = library_toolkit(
            {"a.txt": {"category": "HR"}, "linked.txt": {"category": "Legal"}, "extra.txt": {"category": "HR"}},
            ["HR"])

        documents = load_with_library(toolkit)

        assert "f2" not in sections(documents) and counts.category_skipped == 1

    @pytest.mark.parametrize("item_id, section", [("f1", OTHER), ("f3", TRAVEL_SECTION)])
    def test_library_columns_named_like_the_site_fields_keep_their_values(self, item_id, section):
        columns = {"section": "Finance", "section_path": "Company / Finance", "linked_from": "Intranet"}
        toolkit, _ = library_toolkit({"a.txt": dict(columns), "extra.txt": dict(columns)})

        [metadata] = [d.metadata for d in load_with_library(toolkit) if d.metadata["id"] == item_id]

        assert {key: metadata[f"list_{key}"] for key in columns} == columns
        assert (metadata["section_path"], metadata["section"]) == section
        assert metadata["linked_from"] != columns["linked_from"]

    def test_library_columns_keep_their_names_with_the_option_off(self):
        toolkit, _ = library_toolkit({"a.txt": {"section": "Finance"}})

        metadata = load_with_library(toolkit, include_site_pages=False)[0].metadata

        assert metadata["section"] == "Finance" and "list_section" not in metadata

    def test_without_library_files_the_pages_and_their_files_are_loaded(self):
        backend = PagesBackend()
        toolkit = toolkit_for(backend)

        documents = load(toolkit, limit_files=0)

        assert sorted(sections(documents)) == ["f2", "f3", "p1", "p2"]
        assert backend.calls == [] and toolkit._index_run.loader_attested

    def test_without_library_files_the_linked_files_pass_the_categories_filter(self):
        index = LibraryIndex()
        index.add(LibraryEntry("Lib", "1", None, "linked.txt", {"category": "Legal"}))
        index.add(LibraryEntry("Lib", "2", None, "extra.txt", {"category": "HR"}))
        toolkit = toolkit_that_reads_the_lists()

        with patch("elitea_sdk.tools.sharepoint.api_wrapper.build_index", return_value=index):
            documents = load(toolkit, limit_files=0, library_lists=["Lib"], categories=["HR"])

        assert sorted(sections(documents)) == ["f3", "p1", "p2"]
        [kept] = [d.metadata for d in documents if d.metadata["id"] == "f3"]
        assert (kept["category"], kept["metadata_status"]) == ("HR", "ok")
        assert "/sites/x/Lib/linked.txt" in toolkit.get_indexing_stats().documents_skipped_filtered

    def test_without_library_files_a_categories_filter_still_needs_a_library_list(self):
        toolkit = toolkit_that_reads_the_lists()

        with pytest.raises(ToolException, match="needs at least one library list"):
            load(toolkit, limit_files=0, categories=["HR"])

        assert not toolkit._index_run.loader_attested

    @pytest.mark.parametrize("files, labels", [
        ((("/drives/d/root:", "Leave.docx"), ("/drives/d/root:", "Travel.docx")),
         {"/Leave.docx (f2)", "/Travel.docx (f3)"}),
        ((("/drives/d/root:/HR", "Règles.docx"), ("/drives/d/root:/IT", "Règles.docx")),
         {"/HR/Règles.docx (f2)", "/IT/Règles.docx (f3)"}),
        ((("/drives/d1/root:/Docs", "Règles.docx"), ("/drives/d2/root:/Docs", "Règles.docx")),
         {"/Docs/Règles.docx (f2)", "/Docs/Règles.docx (f3)"}),
    ], ids=["two-names", "one-name-in-two-folders", "one-name-in-two-libraries"])
    def test_office_files_that_share_a_viewer_path_are_each_counted(self, files, labels):
        backend = PagesBackend()
        for url, item_id, (parent, name) in zip((LISTED, EXTRA), ("f2", "f3"), files):
            viewer = f"{SITE}/_layouts/15/Doc.aspx?sourcedoc=%7B{item_id}%7D&action=default"
            backend.linked[url] = drive_item(item_id, name, viewer)
            backend.linked[url]["parentReference"]["path"] = parent
        toolkit = toolkit_for(backend)

        load(toolkit, limit_files=0)

        assert toolkit.get_indexing_stats().documents_from_site_pages == labels

    @pytest.mark.parametrize("backend, settings", [
        (PagesBackend, {"include_onenote": True}),
        (PagesBackend, {"include_site_pages": False}),
        (lambda: Backend([]), {}),
    ], ids=["onenote-on", "option-off", "no-page-reading"])
    def test_a_run_without_files_cannot_remove_rows_in_these_cases(self, backend, settings):
        toolkit = toolkit_for(backend())
        toolkit._onenote_base_loader = lambda config: iter(())

        load(toolkit, limit_files=0, **settings)

        assert not toolkit._index_run.loader_attested

    def test_an_unreadable_navigation_warns_and_puts_every_item_in_the_fallback_section(self):
        toolkit = toolkit_for(PagesBackend(), navigation=False)

        documents = load(toolkit)

        assert set(sections(documents).values()) == {OTHER} and len(documents) == 5
        [warning] = toolkit.get_indexing_stats().source_warnings
        assert "Read site navigation" in warning
        assert toolkit._index_run.loader_attested

    def test_an_unusable_start_stops_the_run_before_any_listing(self):
        backend = PagesBackend()

        with pytest.raises(ToolException) as refused:
            load(toolkit_for(backend), site_pages_start="https://example.com/a.aspx")

        assert refused.value.status_code == 400 and refused.value.body["error"]
        assert backend.calls == [] and backend.page_requests == []

    def test_a_page_gives_its_html_as_content(self):
        toolkit = toolkit_for(PagesBackend())
        page = load(toolkit)[2]

        [extended] = list(toolkit._extend_data(iter([page])))

        content = extended.metadata[IndexerKeywords.CONTENT_IN_BYTES.value].decode()
        assert content.startswith("<h1>Home</h1>") and "Grüße" in content
        assert extended.metadata[IndexerKeywords.CONTENT_FILE_NAME.value] == "p1.html"
        assert (extended.metadata["title"], extended.metadata["Link"]) == ("Home", HOME)
        assert toolkit._backend.content_reads == []

    def test_a_page_without_content_is_a_failed_item(self):
        toolkit = toolkit_for(PagesBackend())
        page = load(toolkit)[2]
        page.metadata["id"] = "gone"

        [extended] = list(toolkit._extend_data(iter([page])))

        assert IndexerKeywords.CONTENT_IN_BYTES.value not in extended.metadata
        assert "gone" in toolkit._index_run.explicitly_failed_keys

    def test_a_linked_file_is_read_by_its_drive_path(self):
        toolkit = toolkit_for(PagesBackend())
        linked = load(toolkit)[4]

        list(toolkit._extend_data(iter([linked])))

        assert toolkit._backend.content_reads == ["/drives/d/root:/Docs/extra.txt"]

    @pytest.mark.parametrize("limit, attested", [(2, True), (1, False)])
    def test_only_a_complete_walk_lets_the_run_remove_rows(self, limit, attested):
        toolkit = toolkit_for(PagesBackend())

        load(toolkit, site_pages_limit=limit)

        assert toolkit._index_run.loader_attested is attested

    def test_the_change_check_lists_the_pages_with_one_request_and_leaves_linked_files_out(self, menu):
        backend = PagesBackend()
        toolkit = toolkit_for(backend)
        configuration = {"include_site_pages": True}

        listing = toolkit._list_source_items(configuration)

        assert [(item.key, item.name, item.marker) for item in listing.items if item.key.startswith("p")] == [
            ("p1", "Home.aspx", "2026-01-01"), ("p2", "Travel.aspx", "2026-01-01")]
        assert listing.attest_blockers == [
            "Files linked from site pages are included in the index and are not checked"]
        assert listing.complete
        assert listing.unchecked_note == "Files linked from site pages are not checked"
        assert [kind for kind in ("site_page", "site_page_link", "onenote")
                if toolkit._is_unchecked_row({"metadata": {"source_type": kind}}, configuration)
                ] == ["site_page_link", "onenote"]
        assert not toolkit._is_unchecked_row({"metadata": {}}, configuration)
        # one list request; no page content, no navigation, no token
        assert len(backend.page_requests) == 1 and backend.page_requests[0].endswith("/pages/microsoft.graph.sitePage")
        assert backend.token_requests == 0
        menu.assert_not_called()

    @pytest.mark.parametrize("start", ["/sites/x/SitePages/Home.aspx", f"{HOME}"])
    def test_an_index_that_starts_at_a_page_keeps_its_site_pages_unchecked_and_makes_no_request(self, start, menu):
        backend = PagesBackend()
        toolkit = toolkit_for(backend)
        configuration = {"include_site_pages": True, "site_pages_start": start}

        listing = toolkit._list_source_items(configuration)

        assert "Site pages are included in the index and are not checked" in listing.attest_blockers
        assert listing.unchecked_note == "Site pages are not checked"
        assert all(toolkit._is_unchecked_row({"metadata": {"source_type": kind}}, configuration)
                   for kind in ("site_page", "site_page_link", "onenote"))
        assert backend.page_requests == [] and backend.token_requests == 0
        menu.assert_not_called()

    def test_the_change_check_of_a_rest_sign_in_keeps_its_site_pages_unchecked(self):
        toolkit = toolkit_for(Backend([listed_file()]))

        listing = toolkit._list_source_items({"include_site_pages": True})

        assert "Site pages are included in the index and are not checked" in listing.attest_blockers
        assert toolkit._is_unchecked_row({"metadata": {"source_type": "site_page"}}, {"include_site_pages": True})

    @pytest.mark.parametrize("settings, note, reason", [
        ({}, "OneNote pages are not checked",
         "OneNote pages are in the index but OneNote is now off, so the next complete full run can delete them."),
        ({"include_onenote": True}, "OneNote pages are not checked",
         "OneNote pages are not checked, so changes there are not reported."),
        ({"include_site_pages": True}, "Files linked from site pages are not checked",
         "Files linked from site pages are not checked, so changes there are not reported. A changed page or "
         "file may hold changed links. OneNote pages left in the index can be deleted by the next complete "
         "full run."),
        ({"include_site_pages": True, "include_onenote": True},
         "OneNote pages and files linked from site pages are not checked",
         "OneNote pages and files linked from site pages are not checked, so changes there are not reported. "
         "A changed page or file may hold changed links."),
        ({"include_site_pages": True, "site_pages_start": "/sites/x/SitePages/Home.aspx"},
         "Site pages are not checked",
         "Site pages are not checked, so changes there are not reported. OneNote pages left in the index "
         "can be deleted by the next complete full run."),
        ({"include_site_pages": True, "site_pages_start": "/sites/x/SitePages/Home.aspx", "include_onenote": True},
         "OneNote pages and site pages are not checked",
         "OneNote pages and site pages are not checked, so changes there are not reported."),
    ])
    def test_the_change_check_names_the_sources_it_leaves_out(self, settings, note, reason):
        listing = toolkit_for(PagesBackend(), navigation=None)._list_source_items(settings)

        assert (listing.unchecked_note, listing.unchecked_reason) == (note, reason)

    def test_a_backend_without_delegated_graph_access_warns_and_indexes_the_files(self, menu):
        toolkit = toolkit_for(Backend([listed_file()]))

        documents = load(toolkit)

        assert [d.metadata["id"] for d in documents] == ["f1"] and "section_path" not in documents[0].metadata
        assert toolkit.get_indexing_stats().source_warnings == [
            "Include site pages needs delegated Microsoft Graph access"]
        assert toolkit._index_run.loader_attested
        menu.assert_not_called()


class TestUnchangedItems:
    @staticmethod
    def unchanged(toolkit, document, **stored):
        row = {**document.metadata, **stored}
        return toolkit.compare_fn(document, {"metadata": {k: v for k, v in row.items() if v is not None}})

    @pytest.mark.parametrize("stored, unchanged", [
        ({}, True),
        ({"section_path": "Old"}, False),
        ({"section": "Old"}, False),
        ({"linked_from": TRAVEL}, False),
        ({"section_path": None, "section": None, "linked_from": None}, False),
        ({"source_type": "site_page_link"}, False),
    ])
    def test_a_moved_file_is_indexed_again(self, stored, unchanged):
        toolkit = toolkit_for(PagesBackend())
        document = load(toolkit)[1]

        assert self.unchanged(toolkit, document, **stored) is unchanged

    @pytest.mark.parametrize("stored, unchanged", [
        ({"section_path": "Old", "section": "Old"}, True),
        ({"linked_from": TRAVEL}, False),
        ({"section_path": None, "section": None}, False),
    ])
    def test_an_unreadable_navigation_keeps_the_stored_sections(self, stored, unchanged):
        toolkit = toolkit_for(PagesBackend(), navigation=False)
        document = load(toolkit)[1]

        assert self.unchanged(toolkit, document, **stored) is unchanged

    def test_with_the_option_off_stored_sections_are_not_compared(self):
        toolkit = toolkit_for(PagesBackend())
        load(toolkit)
        document = load(toolkit, include_site_pages=False)[1]

        assert self.unchanged(toolkit, document, section_path="Old", linked_from=HOME)


class TestSettings:
    def test_the_index_tool_offers_the_settings_with_their_bounds(self):
        params = toolkit_for(PagesBackend())._index_tool_params()
        names = ("include_site_pages", "site_pages_start", "site_pages_limit")
        model = create_model("Params", **{name: params[name] for name in names})

        assert model().model_dump() == {
            "include_site_pages": False, "site_pages_start": None, "site_pages_limit": 500}
        for limit in (0, 2001):
            with pytest.raises(ValidationError):
                model(site_pages_limit=limit)

    def test_the_option_promises_section_metadata_for_files_and_site_pages(self):
        _, setting = toolkit_for(PagesBackend())._index_tool_params()["include_site_pages"]

        assert ("Every indexed file and site page gets the metadata section_path, section and "
                "linked_from.") in setting.description

    @pytest.mark.parametrize("settings, expected", [({}, None), ({"read_site_navigation": True}, True)])
    def test_the_credential_setting_reaches_the_toolkit(self, settings, expected):
        toolkit = SharepointApiWrapper(site_url=SITE, token="t", scopes=["Sites.Read.All"], llm=None, **settings)

        assert toolkit.read_site_navigation is expected


class TestIndexRun:
    @pytest.fixture
    def world(self, monkeypatch):
        backend = PagesBackend()
        toolkit = toolkit_with(backend)
        toolkit.read_site_navigation = True
        store = FakeVectorStore()
        for name, value in (("vectorstore", store), ("vector_adapter", StagedAdapter()), ("toolkit_id", None),
                            ("max_docs_per_add", 100), ("embeddings", None), ("llm", None)):
            object.__setattr__(toolkit, name, value)
        monkeypatch.setattr(VectorStoreWrapperBase, "_ensure_vectorstore_initialized", lambda self: None)
        monkeypatch.setattr(VectorStoreWrapperBase, "get_indexed_count",
                            lambda self, name: len(self.vectorstore.data_rows()))
        for name in ("_is_scheduled_run", "_log_tool_event", "_emit_index_event"):
            monkeypatch.setattr(SharepointApiWrapper, name, lambda self, *a, **kw: False)
        return toolkit, backend, store

    @staticmethod
    def index(world, **settings):
        """One index run with site pages on, then the stored rows by item id."""
        toolkit, _, store = world
        toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True, **settings)
        return {row["metadata"]["id"]: row["metadata"] for row in store.data_rows()}

    @pytest.mark.parametrize("limit_files", [0, -1])
    def test_pages_only_runs_keep_the_rows_of_listed_files(self, world, limit_files):
        self.index(world)
        self.index(world, limit_files=limit_files)

        rows = self.index(world, limit_files=limit_files)

        assert sorted(rows) == ["f1", "f2", "f3", "p1", "p2"] and "source_type" not in rows["f1"]

    def test_a_second_pages_only_run_removes_a_gone_page_and_a_gone_linked_document(self, world):
        self.index(world)
        world[1].pages = {"Home.aspx": ("p1", [LISTED])}

        after_the_settings_change = self.index(world, limit_files=0)
        rows = self.index(world, limit_files=0)

        assert sorted(after_the_settings_change) == ["f1", "f2", "f3", "p1", "p2"]
        assert sorted(rows) == ["f1", "f2", "p1"]

    def test_a_pages_only_run_with_an_unreadable_page_removes_nothing(self, world):
        self.index(world)
        self.index(world, limit_files=0)
        world[1].pages = {"Home.aspx": ("p1", [LISTED]), "Travel.aspx": ("p2", None)}

        rows = self.index(world, limit_files=0)

        assert sorted(rows) == ["f1", "f2", "f3", "p1", "p2"]

    def test_a_pages_only_run_that_finds_no_page_fails_and_removes_nothing(self, world):
        toolkit, backend, store = world
        self.index(world)
        self.index(world, limit_files=0)
        toolkit.vector_adapter.discard_run = MagicMock()
        backend.pages = {}

        result = toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True, limit_files=0)

        assert result["status"] == "error" and len(store.data_rows()) == 5

    def test_a_run_that_lists_files_removes_a_file_that_is_gone(self, world):
        self.index(world)
        world[1].files = world[1].files[1:]

        assert sorted(self.index(world)) == ["f2", "f3", "p1", "p2"]

    def test_the_run_report_holds_the_warnings_and_the_page_note(self, world):
        toolkit = world[0]
        toolkit.read_site_navigation = False

        report = toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True)["report"]

        assert [w for w in report["warnings"] if w.startswith("Site navigation is not read")]
        assert group(report, ReportKind.INDEXED, "site_pages_read")["count"] == 2

    def test_a_run_that_fails_keeps_the_warnings_in_its_report(self, world, monkeypatch):
        toolkit = world[0]
        toolkit.read_site_navigation = False
        reports = []
        write = SharepointApiWrapper.index_meta_update

        def record(self, *args, **kwargs):
            reports.append(kwargs.get("report"))
            return write(self, *args, **kwargs)

        def fail(self, documents, *args, **kwargs):
            list(documents)
            raise RuntimeError("store failed")

        monkeypatch.setattr(SharepointApiWrapper, "index_meta_update", record)
        monkeypatch.setattr(SharepointApiWrapper, "_save_index_generator", fail)

        with pytest.raises(Exception, match="store failed"):
            toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True)

        assert [w for w in reports[-1]["warnings"] if w.startswith("Site navigation is not read")]

    def test_the_change_check_names_site_pages_left_after_the_option_is_turned_off(self, world, monkeypatch):
        toolkit = world[0]
        toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True)
        # The platform rewrites the saved settings; an SDK run alone keeps those of the first run
        monkeypatch.setattr(SharepointApiWrapper, "_stored_index_configuration",
                            staticmethod(lambda metadata: {"include_site_pages": False}))

        report = toolkit.check_for_changes(INDEX_NAME)

        assert ("Site pages are in the index but are now off, so they are not checked and the next complete "
                "full run can delete them.") in report["reason"]
        assert "Site pages are not checked" in report["warnings"]
        assert "OneNote" not in json.dumps(report)

    @pytest.mark.parametrize("settings, ending", [
        ({"include_site_pages": True},
         "Files linked from site pages are not checked, so changes there are not reported. "
         "A changed page or file may hold changed links."),
        ({"include_site_pages": False, "include_onenote": True},
         "OneNote pages and site pages are not checked, so changes there are not reported. Site pages are left "
         "in the index although Include site pages is off."),
    ], ids=["site-pages-on", "site-pages-off-onenote-on"])
    def test_the_change_check_ends_with_the_reason_for_the_site_pages_it_left_out(
            self, world, monkeypatch, settings, ending):
        toolkit = world[0]
        toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True)
        monkeypatch.setattr(SharepointApiWrapper, "_stored_index_configuration",
                            staticmethod(lambda metadata: settings))

        assert toolkit.check_for_changes(INDEX_NAME)["reason"].endswith(ending)

    @pytest.mark.parametrize("limit_files", [0, -1])
    def test_the_change_check_of_a_pages_only_index_leaves_the_library_rows_out(
            self, world, monkeypatch, limit_files):
        toolkit = world[0]
        toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True)
        monkeypatch.setattr(SharepointApiWrapper, "_stored_index_configuration",
                            staticmethod(lambda metadata: {"include_site_pages": True, "limit_files": limit_files}))

        report = toolkit.check_for_changes(INDEX_NAME)

        assert report["counts"]["removed"] == 0 and report["items"]["removed"] == []
        assert report["status"] == "up_to_date"
        assert "Files linked from site pages are not checked, and so are the library files" in report["warnings"]
        assert "This index lists no library file (its file limit is 0)" in report["reason"]

    @pytest.mark.parametrize("configuration, expected", [
        ({"include_site_pages": True, "limit_files": 0}, True),
        ({"include_site_pages": True, "limit_files": -5}, True),
        ({"include_site_pages": True, "limit_files": 1}, False),
        ({"include_site_pages": True}, False),
        ({"include_site_pages": True, "limit_files": None}, False),
        ({"include_site_pages": False, "limit_files": 0}, False),
        ({"limit_files": 0}, False),
        (None, False),
    ])
    def test_only_a_pages_only_configuration_leaves_the_library_rows_out(self, configuration, expected):
        toolkit = toolkit_for(PagesBackend())

        assert toolkit._is_unchecked_row({"metadata": {"Name": "a.txt"}}, configuration) is expected

    def test_the_change_check_of_an_index_with_files_still_compares_the_library_rows(self, world, monkeypatch):
        toolkit, backend, _ = world
        toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True)
        backend.files = backend.files[1:]
        monkeypatch.setattr(SharepointApiWrapper, "_stored_index_configuration",
                            staticmethod(lambda metadata: {"include_site_pages": True}))

        report = toolkit.check_for_changes(INDEX_NAME)

        assert report["counts"]["removed"] == 1
        assert "library files" not in json.dumps(report["warnings"])

    def test_a_linked_file_listed_after_the_option_is_turned_off_loses_the_link_source_type(self, world):
        toolkit, backend, store = world
        toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True)
        backend.files.append(listed_file("extra.txt", file_id="f3"))

        toolkit.index_data(index_name=INDEX_NAME, include_site_pages=False)

        rows = {row["metadata"]["id"]: row["metadata"] for row in store.data_rows()}
        assert rows["f3"].get("source_type") != "site_page_link"

    def test_a_second_run_removes_a_page_that_is_gone_and_stores_a_new_section(self, world, menu):
        toolkit, backend, store = world

        def run():
            toolkit.index_data(index_name=INDEX_NAME, include_site_pages=True)
            return {row["metadata"]["id"]: row["metadata"] for row in store.data_rows()}

        first = run()
        assert sorted(first) == ["f1", "f2", "f3", "p1", "p2"]
        assert (first["f3"]["section_path"], first["f3"]["source_type"]) == (TRAVEL_SECTION[0], "site_page_link")

        backend.pages = {"Home.aspx": ("p1", [LISTED, EXTRA])}
        second = run()

        assert sorted(second) == ["f1", "f2", "f3", "p1"]
        assert (second["f3"]["section_path"], second["f3"]["linked_from"]) == ("Other", HOME)
