"""An index run of a SharePoint toolkit on a site with a portal profile."""
import json
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch
from urllib.parse import quote

import pytest

from elitea_sdk.tools.base_indexer_toolkit import stored_metadata_form
from elitea_sdk.tools.sharepoint.api_wrapper import SharepointApiWrapper
from elitea_sdk.tools.sharepoint.library_metadata import JoinCounts, LibraryEntry, LibraryIndex, LibrarySettings
from elitea_sdk.tools.sharepoint.site_pages import SitePagesSettingError
from elitea_sdk.tools.sharepoint import site_profiles
from elitea_sdk.tools.sharepoint.site_profiles import EPAM_POLICY, UNASSIGNED
from tests.tools.sharepoint.helpers import Backend, listed_file
from tests.tools.sharepoint.portal_recording import FILES, LIBRARY_BASE, PAGE_BASE, SITE, PortalBackend, file_url
from tests.tools.sharepoint.test_site_pages_index import PagesBackend, toolkit_for

OTHER_SITE = "https://epam.sharepoint.com/sites/other"
PROFILE_FIELDS = {"area", "sub_area", "document_type", "country_variant", "global_policy"}
MENU = {"Nodes": [{"Title": "Policies", "SimpleUrl": "", "Nodes": [
    {"Title": "Finance", "SimpleUrl": "/sites/policy/SitePages/Finance.aspx", "Nodes": []}]}]}


@pytest.fixture(autouse=True)
def menu():
    answer = MagicMock(status_code=200, headers={})
    answer.iter_content.side_effect = lambda **kwargs: iter([json.dumps(MENU).encode()])
    with patch("requests.get", return_value=answer) as get:
        yield get


def portal_toolkit(backend=None, site=SITE):
    toolkit = toolkit_for(backend or PortalBackend())
    toolkit.site_url = site
    return toolkit


def run(toolkit, **settings):
    """The documents of one loader run, by id; no PDF section names, so a stored PDF row is not read again for them."""
    settings.setdefault("related_sections", [])
    return {document.metadata["id"]: document for document in toolkit._base_loader(**settings)}


def files_of(documents):
    return {item_id: document for item_id, document in documents.items() if item_id.startswith("d-")}


def stored_rows(documents):
    return {item_id: {"metadata": stored_metadata_form(document.metadata)} for item_id, document in documents.items()}


def changed(toolkit, documents, stored):
    return {item_id for item_id, document in files_of(documents).items() if not toolkit.compare_fn(document, stored[item_id])}


class TestProfileRun:
    def test_the_portal_is_read_from_its_areas_with_no_setting(self):
        toolkit = portal_toolkit()

        documents = run(toolkit)
        files = files_of(documents)

        assert set(files) == {item_id for _, _, item_id in FILES}
        assert files["d-travel"].metadata["area"] == "Finance"
        assert files["d-travel"].metadata["sub_area"] == "Expenses; Travel"
        assert (files["d-guide"].metadata["area"], files["d-guide"].metadata["sub_area"]) == ("People", "Hiring")
        assert files["d-security-it"].metadata["area"] == UNASSIGNED
        assert files["d-loose"].metadata["document_type"] == UNASSIGNED
        assert files["d-screening-in"].metadata["country_variant"] == "IN"
        assert files["d-screening-in"].metadata["global_policy"] == "EPAM_BackgroundCheckScreening.pdf"
        pages = [d.metadata for item_id, d in documents.items() if not item_id.startswith("d-")]
        assert pages and all("area" in page and "sub_area" in page for page in pages)
        stats = toolkit._indexing_stats
        assert stats.profile_areas == {"Finance", "People"}
        assert len(stats.profile_documents) == 5 and len(stats.profile_unassigned) == 2
        tree = toolkit._run_facts_to_record()["site_profile_tree"]
        assert tree["state"] == "ok" and [area["name"] for area in tree["areas"]] == ["Finance", "People"]

    def test_the_saved_tree_of_a_run_has_its_build_time_and_the_documents_of_each_sub_area(self):
        toolkit = portal_toolkit()
        run(toolkit)

        tree = toolkit._run_facts_to_record()["site_profile_tree"]

        assert datetime.fromisoformat(tree["built_at"]).utcoffset() == timedelta(0)
        items = {(area["name"], sub["name"]): sub["items"] for area in tree["areas"] for sub in area["sub_areas"]}
        assert items[("Finance", "Travel")] == items[("Finance", "Expenses")] == ["d-travel"]
        assert items[("People", "Hiring")] == ["d-guide", "d-screening"]

    def test_the_profile_off_gives_the_site_pages_mode_or_files_only(self):
        pages_on = portal_toolkit()
        documents = run(pages_on, site_profile="off", include_site_pages=True)
        files_only = portal_toolkit()
        only_files = run(files_only, site_profile="off")

        assert len(documents) > len(files_of(documents)) and not any(PROFILE_FIELDS & d.metadata.keys() for d in documents.values())
        assert all("section_path" in d.metadata for d in files_of(documents).values())
        assert set(only_files) == set(files_of(only_files)) and not any(PROFILE_FIELDS & d.metadata.keys() for d in only_files.values())
        assert files_only._run_facts_to_record()["site_profile_tree"]["state"] == "off"

    def test_a_bad_value_stops_the_run_but_never_the_scope_or_the_change_check(self):
        toolkit = portal_toolkit()

        with pytest.raises(SitePagesSettingError) as raised:
            run(toolkit, site_profile="on")

        assert raised.value.status_code == 400
        assert toolkit._run_scope_keys({"site_profile": "on"}) == toolkit._run_scope_keys({"site_profile": "off"})
        assert toolkit._list_source_items({"site_profile": "on"}).items

    def test_another_site_gets_no_profile_key_no_tree_and_its_old_scope(self):
        toolkit = portal_toolkit(site=OTHER_SITE)

        documents = run(toolkit)

        assert set(documents) == set(files_of(documents))
        assert not any(PROFILE_FIELDS & d.metadata.keys() for d in documents.values())
        assert toolkit._run_facts_to_record() is None
        assert toolkit._run_scope_keys({}) == toolkit_for(PagesBackend())._run_scope_keys({})

    def test_a_sign_in_without_graph_keeps_the_files_only_run(self):
        toolkit = toolkit_for(Backend([listed_file()]))
        toolkit.site_url = SITE

        documents = run(toolkit)

        assert documents and toolkit._run_facts_to_record() is None
        assert toolkit._indexing_stats.source_warnings == []
        assert "site_profile" not in toolkit._run_scope_keys({})


class TestFallback:
    def test_an_unreadable_landing_page_warns_and_reads_the_pages_as_the_site_pages_mode(self):
        backend = PortalBackend()
        backend.unreadable = {"Areas.aspx"}
        toolkit = portal_toolkit(backend)

        documents = run(toolkit)
        generic = run(portal_toolkit(), site_profile="off", include_site_pages=True)

        warnings = [text for text in toolkit._indexing_stats.source_warnings if "portal profile was not used" in text]
        assert len(warnings) == 1
        assert set(generic) - set(documents) == {"p-areas"}  # the page that could not be read has no document
        files = files_of(documents)
        assert not any("area" in d.metadata for d in files.values())
        assert files["d-travel"].metadata["country_variant"] == "GLOBAL" and files["d-loose"].metadata["document_type"] == UNASSIGNED
        assert files["d-travel"].metadata["section_path"] == "Policies / Finance"
        assert files["d-loose"].metadata["section_path"] == "Other"
        assert toolkit._run_facts_to_record()["site_profile_tree"]["state"] == "fallback"


class TestScopeAndChangeCheck:
    def test_a_profile_run_adds_its_pages_and_profile_to_the_scope_and_lists_the_pages(self):
        toolkit = portal_toolkit()
        scope = toolkit._run_scope_keys({})

        assert scope["include_site_pages"] is True and scope["site_profile"] == EPAM_POLICY.name
        assert scope["site_pages_start"] is None
        assert "site_profile" not in toolkit._run_scope_keys({"site_profile": "off"})
        assert toolkit._pages_are_checked({"include_site_pages": True})
        listing = toolkit._list_source_items({})
        keys = {item.key for item in listing.items}
        assert {"p-areas", "p-finance", "p-people", "p-hiring", "p-welcome"} <= keys
        assert toolkit._is_unchecked_row({"metadata": {"source_type": "site_page_link"}}, {})
        assert not toolkit._is_unchecked_row({"metadata": {"source_type": "site_page"}}, {})

    def test_the_first_check_after_the_profile_turns_on_blocks_on_the_saved_scope(self):
        before = portal_toolkit(site=OTHER_SITE)._run_scope_keys({})
        toolkit = portal_toolkit()
        listing = toolkit._list_source_items({})

        toolkit._add_scope_blocker(listing, {}, {"last_run_scope": json.dumps(before)})

        assert "the saved scope differs from the last run" in listing.attest_blockers
        assert {item.key for item in listing.items} >= {"p-areas", "p-finance"}
        # the first profile run proves nothing about gone rows, so it removes none
        run_state = toolkit._index_run
        run_state.meta_existed, run_state.run_scope, run_state.last_run_scope = True, toolkit._run_scope_keys({}), before
        assert not toolkit._run_may_remove_orphans({}, [], 5, 10000)
        run_state.last_run_scope = toolkit._run_scope_keys({})
        assert toolkit._run_may_remove_orphans({}, [], 5, 10000)

    def test_a_saved_portal_index_with_no_site_pages_setting_is_described_as_a_profile_run(self):
        rows = [{"metadata": {"source_type": "site_page_link"}}, {"metadata": {"source_type": "site_page"}}]
        toolkit = portal_toolkit()
        listing = toolkit._list_source_items({})
        listing.unchecked_reason = ""

        toolkit._describe_unchecked_rows(listing, {}, rows)

        assert listing.unchecked_note == "Files linked from site pages are not checked"
        assert "Files linked from site pages are not checked, so changes there are not reported." in listing.unchecked_reason
        assert "now off" not in listing.unchecked_reason

        other = portal_toolkit(site=OTHER_SITE)
        other_listing = other._list_source_items({})
        other._describe_unchecked_rows(other_listing, {}, rows)

        assert "are now off" in other_listing.unchecked_reason


class TestRunsOnOneIndex:
    def first_run(self):
        toolkit = portal_toolkit()
        return stored_rows(run(toolkit))

    def test_a_fallback_run_keeps_the_tags_of_the_good_run(self):
        stored = self.first_run()
        backend = PortalBackend()
        backend.unreadable = {"Areas.aspx"}
        toolkit = portal_toolkit(backend)

        documents = run(toolkit)

        assert changed(toolkit, documents, stored) == set()
        assert stored["d-travel"]["metadata"]["area"] == "Finance"

    def test_a_run_with_a_failed_page_list_keeps_the_tags_of_the_good_run(self):
        stored = self.first_run()
        backend = PortalBackend()
        backend.list_fails = True
        toolkit = portal_toolkit(backend)

        documents = run(toolkit)

        assert toolkit._profile_run.walk_incomplete
        assert files_of(documents) and not any("area" in d.metadata for d in documents.values())
        assert changed(toolkit, documents, stored) == set()
        assert stored["d-travel"]["metadata"]["area"] == "Finance"

    def test_a_run_with_every_area_page_unreadable_keeps_the_tags_of_the_good_run(self):
        stored = self.first_run()
        backend = PortalBackend()
        backend.unreadable = {"Finance.aspx", "People.aspx"}
        toolkit = portal_toolkit(backend)

        documents = run(toolkit)

        assert toolkit._profile_run.walk_incomplete
        assert changed(toolkit, documents, stored) == set()
        assert stored["d-travel"]["metadata"]["area"] == "Finance"

    def test_a_good_run_stores_again_a_file_whose_area_changed(self):
        stored = self.first_run()
        stored["d-intro"]["metadata"]["area"] = "Old"
        toolkit = portal_toolkit()

        assert changed(toolkit, run(toolkit), stored) == {"d-intro"}

    def test_a_partial_run_keeps_the_tags_of_a_file_it_leaves_unassigned(self):
        stored = self.first_run()
        backend = PortalBackend()
        backend.unreadable = {"People.aspx"}
        toolkit = portal_toolkit(backend)

        documents = run(toolkit)

        assert files_of(documents)["d-guide"].metadata["area"] == UNASSIGNED
        assert changed(toolkit, documents, stored) == set()

    @pytest.mark.parametrize("pages", [False, True])
    def test_an_off_run_stores_each_file_again_without_the_profile_keys_and_then_nothing(self, pages):
        stored = self.first_run()
        toolkit = portal_toolkit()
        documents = run(toolkit, site_profile="off", include_site_pages=pages)

        assert changed(toolkit, documents, stored) == {item_id for _, _, item_id in FILES}
        assert not any(PROFILE_FIELDS & d.metadata.keys() for d in documents.values())
        assert ("section_path" in files_of(documents)["d-travel"].metadata) is pages
        assert toolkit._run_scope_keys({"site_profile": "off"}) != portal_toolkit()._run_scope_keys({})
        assert toolkit._run_facts_to_record()["site_profile_tree"]["state"] == "off"
        again = portal_toolkit()
        assert changed(again, run(again, site_profile="off", include_site_pages=pages), stored_rows(documents)) == set()


class TestLibraryAreaAcrossRuns:
    LIBRARY = {"intro.pdf":{"area": "Library Area"}}

    def library_toolkit(self):
        index = LibraryIndex()
        for number, (name, fields) in enumerate(self.LIBRARY.items()):
            index.add(LibraryEntry("Lib", str(number), None, name, fields))
        library = LibrarySettings.from_settings(["Lib"], None, None), index, JoinCounts()
        toolkit = portal_toolkit()
        toolkit._library_join_context = lambda lists=None, *args, **kwargs: library if lists else None
        return toolkit

    def test_an_off_run_gives_the_library_area_back_and_then_stores_nothing_again(self):
        ok = self.library_toolkit()
        ok_documents = run(ok, library_lists=["Lib"])
        intro = ok_documents["d-intro"].metadata
        assert (intro["area"], intro["list_area"]) == ("Finance", "Library Area")

        off = self.library_toolkit()
        off_documents = run(off, library_lists=["Lib"], site_profile="off")
        assert changed(off, off_documents, stored_rows(ok_documents)) == {item_id for _, _, item_id in FILES}
        intro = off_documents["d-intro"].metadata
        assert intro["area"] == "Library Area" and "list_area" not in intro
        assert not (PROFILE_FIELDS - {"area"}) & intro.keys() and "section_path" not in intro

        again = self.library_toolkit()
        again_documents = run(again, library_lists=["Lib"], site_profile="off")
        assert changed(again, again_documents, stored_rows(off_documents)) == set()


LIVE_FILES = (("", "Privacy And Security.docx", "d-a"), ("", "Quality.pdf", "d-b"), ("", "Governance.pdf", "d-c"),
              ("", "Other.pdf", "d-o"))
# the DocumentArea value of each library item
LIVE_AREAS = {"Privacy And Security.docx": ["Data Privacy", "Security"],
              "Quality.pdf": ["corporate governance", "quality   management"],
              "Governance.pdf": ["Corporate Governance"]}
# file name -> title of the area pages in the Parent Pages folder; the file name of Health & Safety drops the "&"
LIVE_TITLES = {"Health  Safety Management": "Health & Safety Management", "Generative AI": "AI Compliance",
               "Corporate Governance": "Corporate Governance"}
# list items with no file in the run: they put the category value on three areas, so it is no sub-area
LIVE_LIST_ONLY = {"Family.pdf": ["Risk Management", "Information Management", "Corporate Governance"]}


class LiveBackend(PortalBackend):
    """The live portal: no Areas page and no Home page; the area pages sit in the Parent Pages folder and
    the library list EPAM Regulations holds the DocumentArea column. It is its own list client too."""

    def __init__(self, areas=None, files=LIVE_FILES):
        titles = [*(title for title in EPAM_POLICY.area_titles if not title.startswith("Health")), *LIVE_TITLES]
        pages = {f"Policy/Parent Pages/{title}.aspx": (f"p-live-{number}", "<p>An area</p>")
                 for number, title in enumerate(titles)}
        pages["Welcome.aspx"] = ("p-welcome", "<p>Welcome</p>")
        super().__init__(pages, files)
        self.areas = LIVE_AREAS if areas is None else areas
        self.library_files = files
        self.list_reads = []
        self.list_error = None

    def get_json(self, url, params=None):
        if url.endswith("/pages/microsoft.graph.sitePage"):
            return {"value": [
                {"id": page_id, "name": name.rsplit("/", 1)[-1], "webUrl": f"{PAGE_BASE}/{quote(name)}",
                 "title": LIVE_TITLES.get(name.rsplit("/", 1)[-1][:-5], name.rsplit("/", 1)[-1][:-5]),
                 "lastModifiedDateTime": "2026-01-01"} for name, (page_id, _) in self.pages.items()]}
        return super().get_json(url, params)

    def resolve_lists(self, names):
        self.list_reads.append(list(names))
        if self.list_error:
            raise self.list_error
        return [(name, {"id": "list-1", "webUrl": LIBRARY_BASE}) for name in names]

    def list_items(self, list_id, budget):
        items = [{"id": f"item-{number}", "webUrl": file_url(folder, name),
                  "fields": {"FileLeafRef": name, "DocumentArea": self.areas[name]}}
                 for number, (folder, name, _) in enumerate(self.library_files) if name in self.areas]
        return items + [{"id": f"only-{number}", "webUrl": file_url("", name),
                         "fields": {"FileLeafRef": name, "DocumentArea": value}}
                        for number, (name, value) in enumerate(LIVE_LIST_ONLY.items())]


class TestAreasFromTheDocumentAreaColumn:
    def test_the_areas_are_the_parent_pages_and_each_document_takes_the_areas_of_its_column(self):
        backend = LiveBackend()
        toolkit = portal_toolkit(backend)

        files = files_of(run(toolkit))

        assert backend.list_reads == [["EPAM Regulations"]]
        keys = ("area", "sub_area", "section_path", "section")
        assert [files["d-a"].metadata[key] for key in keys] == ["Data Privacy; Security", "", "Data Privacy; Security",
                                                               "Data Privacy; Security"]
        assert files["d-b"].metadata["area"] == "Quality Management"
        assert files["d-c"].metadata["area"] == files["d-o"].metadata["area"] == UNASSIGNED
        stats = toolkit._indexing_stats
        assert stats.profile_areas == set(EPAM_POLICY.area_titles) and stats.profile_sub_areas == set()
        assert len(stats.profile_documents) == 2 and len(stats.profile_unassigned) == 2

    def test_the_saved_tree_lists_the_documents_on_each_area_and_no_sub_areas(self):
        toolkit = portal_toolkit(LiveBackend())
        run(toolkit)

        tree = toolkit._run_facts_to_record()["site_profile_tree"]

        by_name = {area["name"]: area for area in tree["areas"]}
        assert (tree["state"], tree["reason"], tree["documents"], tree["unassigned"]) == ("ok", "", 2, 2)
        assert len(tree["areas"]) == 14 and "Corporate Governance" not in by_name
        assert by_name["Data Privacy"]["items"] == by_name["Security"]["items"] == ["d-a"]
        assert by_name["Quality Management"]["items"] == ["d-b"]
        assert "items" not in by_name["Risk Management"]
        assert all(area["sub_areas"] == [] for area in tree["areas"])
        assert json.loads(json.dumps(tree)) == tree

    def test_the_area_pages_are_tagged_and_the_stored_files_are_not_stored_again_by_a_second_run(self):
        first = portal_toolkit(LiveBackend())
        documents = run(first)
        pages = [d.metadata for item_id, d in documents.items() if not item_id.startswith("d-")]
        assert pages and {page["area"] for page in pages} >= {"AI Compliance", "Data Privacy"}
        stored = stored_rows(documents)

        second = portal_toolkit(LiveBackend())

        assert changed(second, run(second), stored) == set()

    def test_a_run_that_sets_library_lists_keeps_its_own_fields_beside_the_profile_tags(self):
        backend = LiveBackend()
        toolkit = portal_toolkit(backend)
        # the test helper stubs the join of the user's lists; this run reads them for real
        toolkit._library_join_context = SharepointApiWrapper._library_join_context.__get__(toolkit)

        files = files_of(run(toolkit, library_lists=["EPAM Regulations"]))

        assert backend.list_reads == [["EPAM Regulations"], ["EPAM Regulations"]]
        assert files["d-a"].metadata["area"] == "Data Privacy; Security"
        assert files["d-a"].metadata["list_area"] == ["Data Privacy", "Security"]

    def test_a_list_that_cannot_be_read_gives_a_fallback_and_the_run_goes_on_without_the_areas(self):
        backend = LiveBackend()
        backend.list_error = RuntimeError("the list failed")
        toolkit = portal_toolkit(backend)

        files = files_of(run(toolkit))

        assert set(files) == {item_id for _, _, item_id in LIVE_FILES}
        assert not any("area" in d.metadata for d in files.values())
        tree = toolkit._run_facts_to_record()["site_profile_tree"]
        assert (tree["state"], tree["reason"], tree["areas"]) == ("fallback", "structure_unreadable", [])

    def test_an_areas_page_on_the_site_keeps_the_old_rule_and_never_reads_the_list(self):
        backend = PortalBackend()
        backend.resolve_lists = lambda names: pytest.fail("the list must not be read")
        toolkit = portal_toolkit(backend)

        run(toolkit)

        assert toolkit._run_facts_to_record()["site_profile_tree"]["state"] == "ok"


PEOPLE = "Global People Management"
SCREENING = "Background Check Screening"
SUB_AREA_FILES = (("", "EPAM_BackgroundCheckScreening-DE.pdf", "d-bg"), ("", "Hiring.pdf", "d-hire"),
                  ("", "Plain.pdf", "d-plain"), ("", "Category.pdf", "d-cat"))
# DocumentArea per file: one sub-area on one area, two sub-areas, an area alone, a category on three areas
SUB_AREA_COLUMN = {"EPAM_BackgroundCheckScreening-DE.pdf": [PEOPLE, SCREENING],
                   "Hiring.pdf": [PEOPLE, "Hiring", SCREENING],
                   "Plain.pdf": ["Security"],
                   "Category.pdf": ["Security", "Data Privacy", "Risk Management", "Corporate Governance"]}


def sub_area_run(**changes):
    toolkit = portal_toolkit(LiveBackend(areas=SUB_AREA_COLUMN, files=SUB_AREA_FILES))
    return toolkit, run(toolkit, **changes)


class TestSubAreasFromTheDocumentAreaColumn:
    def test_a_document_has_its_area_and_its_sub_area_in_the_chunk_keys(self):
        _, documents = sub_area_run()

        files = files_of(documents)
        keys = ("area", "sub_area", "section_path", "section")
        assert [files["d-bg"].metadata[key] for key in keys] == [PEOPLE, SCREENING, f"{PEOPLE} / {SCREENING}", SCREENING]
        assert files["d-hire"].metadata["sub_area"] == f"{SCREENING}; Hiring"
        assert files["d-plain"].metadata["sub_area"] == ""
        assert files["d-cat"].metadata["area"] == "Data Privacy; Risk Management; Security"
        assert files["d-cat"].metadata["sub_area"] == ""

    def test_the_sub_area_key_holds_the_name_the_search_filter_matches(self):
        _, documents = sub_area_run()

        stored = stored_metadata_form(files_of(documents)["d-bg"].metadata)

        assert stored["sub_area"] == SCREENING

    def test_the_saved_tree_lists_the_sub_areas_with_their_documents(self):
        toolkit, _ = sub_area_run()

        tree = toolkit._run_facts_to_record()["site_profile_tree"]

        by_name = {area["name"]: area for area in tree["areas"]}
        assert by_name[PEOPLE]["sub_areas"] == [{"name": SCREENING, "documents": 2, "items": ["d-bg", "d-hire"]},
                                                {"name": "Hiring", "documents": 1, "items": ["d-hire"]}]
        assert by_name[PEOPLE]["documents"] == 2
        assert by_name["Security"]["sub_areas"] == [] and by_name["Security"]["items"] == ["d-cat", "d-plain"]
        assert "Corporate Governance" not in by_name
        assert json.loads(json.dumps(tree)) == tree

    def test_a_stored_document_with_an_empty_sub_area_is_stored_again_and_a_second_run_stores_nothing(self):
        first, documents = sub_area_run()
        stored = stored_rows(documents)
        old_rows = {key: {"metadata": dict(row["metadata"])} for key, row in stored.items()}
        old_rows["d-bg"]["metadata"]["sub_area"] = ""

        assert changed(first, documents, old_rows) == {"d-bg"}
        second, again = sub_area_run()
        assert changed(second, again, stored) == set()

    def test_an_error_in_the_sub_area_step_keeps_the_areas_and_the_run_state(self, monkeypatch):
        def broken(*args):
            raise RuntimeError("secret-column-value")
        monkeypatch.setattr(site_profiles, "_sub_area_owners", broken)

        toolkit, documents = sub_area_run()

        files = files_of(documents)
        assert files["d-bg"].metadata["area"] == PEOPLE and files["d-bg"].metadata["sub_area"] == ""
        tree = toolkit._run_facts_to_record()["site_profile_tree"]
        assert (tree["state"], tree["reason"]) == ("ok", "")
        assert all(area["sub_areas"] == [] for area in tree["areas"])
        warnings = toolkit._indexing_stats.source_warnings
        assert warnings == ["The portal profile could not read the sub-areas: documents keep their areas only"]


class TestSearchFilter:
    def test_the_area_and_sub_area_filters_reach_the_vector_filter(self):
        toolkit = portal_toolkit()
        condition = {"area": {"$eq": "Finance"}, "sub_area": {"$like": "Travel"}}

        with patch.object(type(toolkit), "get_pending_run_ids", return_value=[]):
            built = toolkit._build_collection_filter(dict(condition), "idx")

        assert built["$and"][0] == {**condition, "collection": {"$eq": "idx"}}


def page_of(slug):
    return f"https://{EPAM_POLICY.short_host}/pages/policies/{slug}"


NO_VALUE = object()
# Graph gives a hyperlink column as an object; a text value counts too
PAGE_NAMES = {"Quality.pdf": {"Url": page_of("quality"), "Description": "Quality"},
              "Governance.pdf": page_of("governance")}
LIBRARY_LISTS = ["EPAM Regulations"]


class PageNameBackend(LiveBackend):
    """The live portal whose library list also has the column with the portal page address of a file."""

    def __init__(self, page_names=None):
        super().__init__()
        self.page_names = PAGE_NAMES if page_names is None else page_names
        self.item_reads = 0

    def list_items(self, list_id, budget):
        self.item_reads += 1
        items = super().list_items(list_id, budget)
        for item in items:
            value = self.page_names.get(item["fields"]["FileLeafRef"], NO_VALUE)
            if value is not NO_VALUE:
                item["fields"]["PageName"] = value
        return items


class TwiceListedBackend(PageNameBackend):
    """Quality.pdf matches two list items, so no item can be taken for it."""

    def list_items(self, list_id, budget):
        items = super().list_items(list_id, budget)
        return items + [{**item, "id": f"{item['id']}-copy"} for item in items
                        if item["fields"]["FileLeafRef"] == "Quality.pdf"]


def library_reading_toolkit(backend, site=SITE):
    toolkit = portal_toolkit(backend, site=site)
    # the test helper stubs the join of the user's lists; these tests read them for real
    toolkit._library_join_context = SharepointApiWrapper._library_join_context.__get__(toolkit)
    return toolkit


def relations_after(backend, links, **settings):
    """The toolkit and the relations of a run whose PDF files hold these links in their related section."""
    toolkit = portal_toolkit(backend)
    run(toolkit, related_sections=None, **settings)
    relation_run = toolkit._relation_run
    relation_run.pdf_links = {item_id: [link if isinstance(link, tuple) else (link, "") for link in found]
                              for item_id, found in links.items()}
    toolkit._join_relations(relation_run, None)
    return toolkit, relation_run.related


def related_after(backend, links, **settings):
    return relations_after(backend, links, **settings)[1]


def listed(backend, site=SITE):
    toolkit = library_reading_toolkit(backend, site)
    return {row["id"]: row for row in toolkit.get_files_list(library_lists=LIBRARY_LISTS)}


def test_a_related_link_with_a_page_address_relates_two_files():
    related = related_after(PageNameBackend(), {
        "d-b": [page_of("governance"), page_of("quality")],
        "d-o": [f"{page_of('QUALITY')}/?web=1#top"],
    })

    # Governance.pdf has no known area, and the link of Quality.pdf to its own page is dropped
    assert related == {"d-b": ["d-c"], "d-o": ["d-b"]}


def test_a_page_address_of_two_files_relates_neither_even_when_the_link_text_is_a_file_name():
    shared = {name: {"Url": page_of("shared")} for name in ("Quality.pdf", "Governance.pdf")}

    toolkit, related = relations_after(PageNameBackend(shared),
                                       {"d-o": [(page_of("shared"), "Privacy And Security.docx")]})

    assert related == {}
    assert [line for line in toolkit._indexing_stats.related_links_unmatched if "(ambiguous)" in line]


@pytest.mark.parametrize("bad", [
    NO_VALUE,
    None,
    "",
    7,
    [page_of("quality")],
    {"Description": "Quality"},
    {"Url": None},
    "http://policy.epam.com/pages/policies/quality",
    "https://epam.sharepoint.com/pages/policies/quality",
])
def test_a_bad_page_column_gives_no_page_match(bad):
    link = bad if isinstance(bad, str) and bad else page_of("quality")
    backend = PageNameBackend({"Quality.pdf": bad, "Governance.pdf": page_of("governance")})

    related = related_after(backend, {"d-o": [link, page_of("governance")]})

    assert related == {"d-o": ["d-c"]}


def test_a_file_that_two_list_items_match_gets_no_page_address():
    related = related_after(TwiceListedBackend(), {"d-o": [page_of("quality"), page_of("governance")]})
    rows = listed(TwiceListedBackend())

    assert related == {"d-o": ["d-c"]}
    assert "portal_page_url" not in rows["d-b"]


def test_a_failed_read_of_the_area_column_finishes_the_run_with_no_page_match():
    backend = PageNameBackend()
    backend.list_error = RuntimeError("the list failed")

    assert related_after(backend, {"d-o": [page_of("quality")]}) == {}


def test_a_failed_read_of_a_user_library_list_fails_the_run_and_the_listing():
    backend = PageNameBackend()
    backend.list_error = RuntimeError("the list failed")

    with pytest.raises(RuntimeError, match="the list failed"):
        run(library_reading_toolkit(backend), library_lists=LIBRARY_LISTS)
    with pytest.raises(RuntimeError, match="the list failed"):
        library_reading_toolkit(backend).get_files_list(library_lists=LIBRARY_LISTS)


def test_a_profile_that_is_off_gives_no_page_match():
    backend = PageNameBackend()

    assert related_after(backend, {"d-o": [page_of("quality")]}, site_profile="off", include_site_pages=True) == {}
    assert backend.list_reads == []


def test_the_page_column_gives_the_address():
    names = {"Quality.pdf": {"Url": f" {page_of('quality')} "}, "Governance.pdf": page_of("governance")}

    rows = listed(PageNameBackend(names))

    assert rows["d-b"].get("portal_page_url") == page_of("quality")
    assert rows["d-c"].get("portal_page_url") == page_of("governance")


@pytest.mark.parametrize("value, expected", [
    ("https://POLICY.EPAM.COM/pages/a", "https://POLICY.EPAM.COM/pages/a"),
    ("https://policy.epam.com:443/pages/a", "https://policy.epam.com:443/pages/a"),
    (page_of("\u00fcbersicht"), page_of("\u00fcbersicht")),
    (page_of("a" * (400 - len(page_of("")))), page_of("a" * (400 - len(page_of(""))))),
    (page_of("a" * (401 - len(page_of("")))), None),
    ("https://user@policy.epam.com/pages/a", None),
    ("https://policy.epam.com.example.com/pages/a", None),
    ("https://policy.epam.com:8443/pages/a", None),
    ("https://[abc", None),
    ("/pages/a", None),
    ("   ", None),
])
def test_a_page_address_is_a_short_https_address_on_the_portal_host(value, expected):
    rows = listed(PageNameBackend({"Quality.pdf": {"Url": value}}))

    assert rows["d-b"].get("portal_page_url") == expected


def test_a_listing_returns_the_page_address():
    rows = listed(PageNameBackend())
    without_column = listed(PageNameBackend({}))
    other_site = listed(PageNameBackend(), site=OTHER_SITE)

    assert rows["d-b"].get("portal_page_url") == page_of("quality")
    # Other.pdf has no list item and Privacy And Security.docx has no value
    assert "portal_page_url" not in rows["d-o"] and "portal_page_url" not in rows["d-a"]
    assert {key: value for key, value in rows["d-b"].items() if key != "portal_page_url"} == without_column["d-b"]
    assert rows["d-b"]["library_digest"] == without_column["d-b"]["library_digest"]
    assert not any("portal_page_url" in row for row in (*without_column.values(), *other_site.values()))


def test_the_page_column_adds_no_chunk_metadata():
    def chunks(page_names):
        documents = run(library_reading_toolkit(PageNameBackend(page_names)), library_lists=LIBRARY_LISTS)
        return {item_id: document.metadata for item_id, document in files_of(documents).items()}

    # an object value is no simple value, so the list join copies nothing from it
    with_column = chunks({"Quality.pdf": {"Url": page_of("quality")}})

    assert with_column == chunks({})
    assert with_column["d-b"]["library_digest"]
    assert not any("portal_page_url" in metadata for metadata in with_column.values())


def test_the_page_column_adds_no_list_request_and_no_log_line_holds_an_address(caplog):
    caplog.set_level("DEBUG")
    reads, events = [], []
    for page_names in ({}, {"Quality.pdf": {"Url": page_of("quality")}}):
        backend = PageNameBackend(page_names)
        toolkit = library_reading_toolkit(backend)
        toolkit._log_tool_event = lambda *args, **kwargs: events.append(str((args, kwargs)))
        run(toolkit, library_lists=LIBRARY_LISTS)
        toolkit.get_files_list(library_lists=LIBRARY_LISTS)
        reads.append((backend.list_reads, backend.item_reads))

    assert reads[0] == reads[1]
    # the index run reads the area column and the user's lists; the listing reads the user's lists once
    assert reads[1] == ([LIBRARY_LISTS] * 3, 3)
    assert caplog.records and page_of("quality") not in caplog.text + "".join(events)
