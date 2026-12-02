"""The portal profile as a user meets it: a loader run on a recorded portal, then the report and the saved tree.

The portal here has two areas, a document listed in two areas, two country versions, and two documents no
area page links. Every case reads the portal through the real loader, never through the area reader alone.
"""
import json
from unittest.mock import patch

import pytest

from elitea_sdk.tools.base_indexer_toolkit import IndexingStatus
from elitea_sdk.tools.sharepoint.site_profiles import EPAM_POLICY, UNASSIGNED
from tests.tools.sharepoint.portal_recording import PortalBackend, link, page_link
from tests.tools.sharepoint.test_portal_alias import SHORT
from tests.tools.sharepoint.test_portal_alias import build as build_wrapper_kwargs
from tests.tools.sharepoint.test_site_profile_index import PROFILE_FIELDS, files_of, portal_toolkit, run
from tests.tools.test_indexing_report import PAGE_LABELS, ReportKind, group

FILES = (
    ("Finance", "Travel-Policy.pdf", "d-travel"),
    ("Finance", "Shared-Policy.pdf", "d-shared"),
    ("Finance", "Security.pdf", "d-security"),
    ("Finance", "Security-IT.pdf", "d-security-it"),
    ("People", "Hiring-Guide.pdf", "d-guide"),
    ("People", "Handbook.pdf", "d-handbook"),
    ("People", "Handbook-IN.pdf", "d-handbook-in"),
    ("", "Orphan.pdf", "d-orphan"),
    ("Archive", "Stray.pdf", "d-stray"),
)
PAGES = {
    "Areas.aspx": ("p-areas", page_link("Finance.aspx") + page_link("People.aspx")),
    "Finance.aspx": ("p-finance", "<h2>Travel</h2>" + link("Finance", "Travel-Policy.pdf")
                     + "<h2>Expenses</h2>" + link("Finance", "Shared-Policy.pdf")
                     + "<h2>Security</h2>" + link("Finance", "Security.pdf") + link("Finance", "Security-IT.pdf")),
    "People.aspx": ("p-people", "<h2>Hiring</h2>" + link("People", "Hiring-Guide.pdf") + link("Finance", "Shared-Policy.pdf")
                    + "<h2>Handbook</h2>" + link("People", "Handbook.pdf") + link("People", "Handbook-IN.pdf")),
    "Welcome.aspx": ("p-welcome", "<p>Welcome</p>"),
}
LINKED = {"d-travel", "d-shared", "d-security", "d-security-it", "d-guide", "d-handbook", "d-handbook-in"}
SUB_AREAS = {"Finance / Travel", "Finance / Expenses", "Finance / Security", "People / Hiring", "People / Handbook"}


def portal(pages=None, **backend_changes):
    backend = PortalBackend(PAGES if pages is None else pages, FILES)
    for name, value in backend_changes.items():
        setattr(backend, name, value)
    return portal_toolkit(backend)


def values(document, key):
    return set(document.metadata[key].split("; "))


def report_of(toolkit, documents):
    return toolkit._indexing_stats.build_report(
        status=IndexingStatus.OK, indexed_count=len(documents), item_labels=PAGE_LABELS,
        dependent_labels=("attachment", "attachments"))


class TestAutomaticProfile:
    def test_the_short_portal_host_turns_the_profile_on_with_no_setting(self):
        wrapper = build_wrapper_kwargs(site_url=SHORT)
        toolkit = portal_toolkit(PortalBackend(PAGES, FILES), site=wrapper["site_url"])

        documents = run(toolkit)

        assert "site_profile" not in wrapper
        assert toolkit._site_profile_of() is EPAM_POLICY
        assert files_of(documents)["d-travel"].metadata["area"] == "Finance"

    def test_the_source_reports_the_numbers_of_areas_sub_areas_and_documents_it_found(self):
        toolkit = portal()

        documents = run(toolkit)
        report = report_of(toolkit, documents)

        counts = {reason: group(report, ReportKind.INDEXED, reason)["count"]
                  for reason in ("profile_areas", "profile_sub_areas", "profile_documents", "profile_unassigned")}
        assert counts == {"profile_areas": 2, "profile_sub_areas": len(SUB_AREAS),
                          "profile_documents": len(LINKED), "profile_unassigned": 2}
        tree = toolkit._run_facts_to_record()["site_profile_tree"]
        assert (tree["state"], tree["documents"], tree["unassigned"]) == ("ok", len(LINKED), 2)

    @pytest.mark.parametrize("site", [
        "https://epam.sharepoint.com/sites/policy-old",
        "https://epam.sharepoint.com/sites/policy/Shared%20Documents",
        "https://epam.sharepoint.com.example.com/sites/policy",
        "https://policy.epam.com.example.com",
        "https://policy.epam.com",  # the short host reaches the profile only after the wrapper resolves it
        "https://other.sharepoint.com/sites/policy",
        "https://epam.sharepoint.com/sites/other",
    ])
    def test_a_site_with_another_url_never_uses_the_profile(self, site):
        toolkit = portal_toolkit(PortalBackend(PAGES, FILES), site=site)

        documents = run(toolkit)

        assert toolkit._site_profile_of() is None
        assert not any(PROFILE_FIELDS & d.metadata.keys() for d in documents.values())
        assert toolkit._run_facts_to_record() is None
        assert not [text for text in toolkit._indexing_stats.source_warnings if "portal profile" in text]
        assert not toolkit._indexing_stats.profile_areas


class TestAreasOfDocuments:
    def test_every_document_linked_from_an_area_page_has_its_area_and_sub_area(self):
        documents = files_of(run(portal()))

        expected = {"d-travel": ("Finance", "Travel"), "d-security": ("Finance", "Security"),
                    "d-security-it": ("Finance", "Security"), "d-guide": ("People", "Hiring"),
                    "d-handbook": ("People", "Handbook"), "d-handbook-in": ("People", "Handbook")}
        for item_id, (area, sub_area) in expected.items():
            assert (documents[item_id].metadata["area"], documents[item_id].metadata["sub_area"]) == (area, sub_area)

    def test_a_document_listed_in_two_sub_areas_has_both(self):
        shared = files_of(run(portal()))["d-shared"]

        assert values(shared, "sub_area") == {"Expenses", "Hiring"}
        assert values(shared, "area") == {"Finance", "People"}

    def test_the_pages_of_the_portal_carry_the_area_keys_too(self):
        documents = run(portal())

        pages = [d.metadata for item_id, d in documents.items() if not item_id.startswith("d-")]
        assert pages and all("area" in page and "sub_area" in page for page in pages)


class TestUnassigned:
    def test_documents_no_area_page_links_are_indexed_under_unassigned(self):
        documents = files_of(run(portal()))

        for item_id in ("d-orphan", "d-stray"):
            assert documents[item_id].metadata["area"] == UNASSIGNED
            assert documents[item_id].metadata["sub_area"] == UNASSIGNED

    def test_the_report_lists_the_unassigned_documents_by_name(self):
        toolkit = portal()
        documents = run(toolkit)

        entry = group(report_of(toolkit, documents), ReportKind.INDEXED, "profile_unassigned")

        assert entry["count"] == 2 and entry["counted"] is False
        assert sorted(item.rsplit("/", 1)[-1] for item in entry["items"]) == ["Orphan.pdf", "Stray.pdf"]

    def test_a_linked_document_is_never_listed_as_unassigned(self):
        toolkit = portal()
        documents = run(toolkit)

        entry = group(report_of(toolkit, documents), ReportKind.INDEXED, "profile_unassigned")

        assert not [item for item in entry["items"] if "Shared-Policy" in item or "Travel-Policy" in item]


class TestAreaTreeAndFilters:
    def test_the_saved_tree_lists_each_area_with_its_sub_areas_and_counts(self):
        toolkit = portal()
        run(toolkit)

        tree = toolkit._run_facts_to_record()["site_profile_tree"]

        assert json.loads(json.dumps(tree)) == tree
        areas = {area["name"]: area for area in tree["areas"]}
        assert set(areas) == {"Finance", "People"}
        assert {(name, sub["name"]): sub["documents"] for name, area in areas.items() for sub in area["sub_areas"]} == {
            ("Finance", "Travel"): 1, ("Finance", "Expenses"): 1, ("Finance", "Security"): 2,
            ("People", "Hiring"): 2, ("People", "Handbook"): 2}
        assert areas["Finance"]["documents"] == 4 and areas["People"]["documents"] == 4

    def test_the_search_filter_takes_an_area_and_a_sub_area_next_to_the_index_name(self):
        toolkit = portal()
        condition = {"area": {"$like": "People"}, "sub_area": {"$like": "Hiring"}}

        with patch.object(type(toolkit), "get_pending_run_ids", return_value=[]):
            built = toolkit._build_collection_filter(dict(condition), "idx")

        assert built["$and"][0] == {**condition, "collection": {"$eq": "idx"}}

    def test_a_document_in_two_sub_areas_is_stored_as_one_joined_value_a_like_filter_can_match(self):
        shared = files_of(run(portal()))["d-shared"].metadata

        assert shared["sub_area"] == "Expenses; Hiring"
        assert "Hiring" in shared["sub_area"] and "Expenses" in shared["sub_area"]


class TestCountryVersions:
    def test_a_country_version_is_tagged_with_its_country_and_its_global_policy(self):
        documents = files_of(run(portal()))

        assert documents["d-security-it"].metadata["country_variant"] == "IT"
        assert documents["d-security-it"].metadata["global_policy"] == "Security.pdf"
        assert documents["d-handbook-in"].metadata["country_variant"] == "IN"
        assert documents["d-handbook-in"].metadata["global_policy"] == "Handbook.pdf"

    def test_a_global_policy_is_tagged_global_with_no_global_policy_of_its_own(self):
        documents = files_of(run(portal()))

        for item_id in ("d-security", "d-handbook", "d-travel"):
            assert documents[item_id].metadata["country_variant"] == "GLOBAL"
            assert "global_policy" not in documents[item_id].metadata

    def test_a_suffix_with_no_global_file_is_no_country(self):
        files = tuple(entry for entry in FILES if entry[1] != "Security.pdf")
        toolkit = portal_toolkit(PortalBackend(PAGES, files))

        documents = files_of(run(toolkit))

        assert documents["d-security-it"].metadata["country_variant"] == "GLOBAL"
        assert "global_policy" not in documents["d-security-it"].metadata


class TestFallbackToTheGenericMode:
    def read_case(self, toolkit):
        documents = run(toolkit)
        report = report_of(toolkit, documents)
        return files_of(documents), report, toolkit._run_facts_to_record()["site_profile_tree"]

    @pytest.mark.parametrize("case", ["landing_not_listed", "landing_unreadable", "no_area_links", "no_documents"])
    def test_a_structure_that_cannot_be_read_warns_and_reads_the_pages_in_the_generic_mode(self, case):
        pages = dict(PAGES)
        unreadable = set()
        if case == "landing_not_listed":
            del pages["Areas.aspx"]
        elif case == "landing_unreadable":
            unreadable = {"Areas.aspx"}
        elif case == "no_area_links":
            pages["Areas.aspx"] = ("p-areas", "<p>Nothing</p>")
        else:
            pages["Finance.aspx"] = ("p-finance", "<p>Empty</p>")
            pages["People.aspx"] = ("p-people", "<p>Empty</p>")
        files, report, tree = self.read_case(portal(pages, unreadable=unreadable))

        assert [text for text in report["warnings"] if "portal profile was not used" in text]
        assert tree["state"] == "fallback" and tree["areas"] == []
        assert files and not any("area" in d.metadata or "sub_area" in d.metadata for d in files.values())
        assert all("section_path" in d.metadata for d in files.values())
        assert len(files) == len(FILES)

    def test_a_failed_page_list_never_fails_the_run_and_leaves_no_area_keys(self):
        toolkit = portal(list_fails=True)

        files, report, tree = self.read_case(toolkit)

        assert tree["state"] == "fallback" and files
        assert not any("area" in d.metadata for d in files.values())
        assert report.get("warnings"), "a failed page list must warn: nothing fails silently"

    def test_one_unreadable_area_page_keeps_the_other_areas_and_warns(self):
        files, report, tree = self.read_case(portal(unreadable={"People.aspx"}))

        assert [text for text in report["warnings"] if "People" in text]
        assert tree["state"] == "partial"
        assert files["d-travel"].metadata["area"] == "Finance"
        assert files["d-guide"].metadata["area"] == UNASSIGNED
