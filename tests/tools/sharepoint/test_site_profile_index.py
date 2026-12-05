"""An index run of a SharePoint toolkit on a site with a portal profile."""
import json
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from elitea_sdk.tools.base_indexer_toolkit import stored_metadata_form
from elitea_sdk.tools.sharepoint.library_metadata import JoinCounts, LibraryEntry, LibraryIndex, LibrarySettings
from elitea_sdk.tools.sharepoint.site_pages import SitePagesSettingError
from elitea_sdk.tools.sharepoint.site_profiles import EPAM_POLICY, UNASSIGNED
from tests.tools.sharepoint.helpers import Backend, listed_file
from tests.tools.sharepoint.portal_recording import FILES, SITE, PortalBackend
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


class TestSearchFilter:
    def test_the_area_and_sub_area_filters_reach_the_vector_filter(self):
        toolkit = portal_toolkit()
        condition = {"area": {"$eq": "Finance"}, "sub_area": {"$like": "Travel"}}

        with patch.object(type(toolkit), "get_pending_run_ids", return_value=[]):
            built = toolkit._build_collection_filter(dict(condition), "idx")

        assert built["$and"][0] == {**condition, "collection": {"$eq": "idx"}}
