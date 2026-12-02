"""The relation matcher, the map and the walk over it. No request is made: the run catalog is all it reads."""
import pytest

from elitea_sdk.tools.sharepoint import relations as rel
from elitea_sdk.tools.sharepoint.relations import Catalog, CatalogEntry

HOST = "https://contoso.sharepoint.com"
GUID = "11111111-2222-3333-4444-555555555555"
OTHER_GUID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


def viewer_url(guid, name):
    return f"{HOST}/sites/hr/_layouts/15/Doc.aspx?sourcedoc=%7B{guid.upper()}%7D&file={name}&action=default"


def entries():
    return [
        CatalogEntry("f1", "Policy.pdf", f"{HOST}/sites/hr/Shared Documents/Policy.pdf", "POL-1"),
        CatalogEntry("f2", "Handbook.docx", viewer_url(GUID, "Handbook.docx"), "HB-2"),
        CatalogEntry("f3", "Other.docx", viewer_url(OTHER_GUID, "Other.docx")),
        CatalogEntry("p1", "Home.aspx", f"{HOST}/sites/hr/SitePages/Home.aspx"),
        CatalogEntry("d1", "Report.pdf", f"{HOST}/sites/hr/Shared Documents/a/Report.pdf", "REP-9"),
        CatalogEntry("d2", "Report.pdf", f"{HOST}/sites/hr/Shared Documents/b/Report.pdf", "REP-10"),
    ]


@pytest.fixture
def catalog():
    return Catalog.build(entries())


class TestMatchOrder:
    def test_the_url_wins_over_a_document_id_and_a_name_that_point_elsewhere(self, catalog):
        match = catalog.match(f"{HOST}/sites/hr/Shared Documents/Policy.pdf", "HB-2")
        assert match.item_id == "f1"
        assert catalog.match("", "HB-2").item_id == "f2"
        assert catalog.match("", "Policy.pdf").item_id == "f1"

    def test_a_link_that_differs_only_in_path_case_and_encoding_matches_by_url(self, catalog):
        assert catalog.match(f"{HOST}/SITES/HR/shared%20documents/POLICY.PDF?web=1#top").item_id == "f1"

    def test_a_link_to_an_indexed_site_page_matches_by_url(self, catalog):
        assert catalog.match(f"{HOST}/sites/hr/SitePages/Home.aspx").item_id == "p1"

    def test_the_viewer_url_of_an_office_file_matches_by_its_document_id_not_by_the_shared_path(self, catalog):
        assert catalog.match(viewer_url(GUID, "Whatever.docx")).item_id == "f2"
        assert catalog.match(viewer_url(OTHER_GUID, "x.docx")).item_id == "f3"

    def test_an_existing_access_link_matches_the_stored_link_of_a_plain_file(self, catalog):
        url = f"{HOST}/:b:/r/sites/hr/Shared%20Documents/Policy.pdf?csf=1&web=1"
        assert catalog.match(url).item_id == "f1"

    def test_a_path_in_the_id_query_matches_the_stored_link(self, catalog):
        url = f"{HOST}/sites/hr/Shared Documents/Forms/AllItems.aspx?id=%2Fsites%2Fhr%2FShared%20Documents%2FPolicy.pdf"
        assert catalog.match(url).item_id == "f1"


class TestMatchMisses:
    def test_an_opaque_sharing_link_is_a_sharing_link_miss(self, catalog):
        match = catalog.match(f"{HOST}/:b:/s/hr/EaBcDeFgHiJk?e=abc")
        assert match.item_id is None
        assert match.reason == rel.REASON_SHARING_LINK

    @pytest.mark.parametrize("url", [
        f"{HOST}/sites/hr/SitePages/NotIndexed.aspx",
        f"{HOST}/sites/hr/Shared Documents/Forms/AllItems.aspx?viewid=1",
        f"{HOST}/",
        "mailto:someone@contoso.com",
        f"{HOST}/sites/hr/_layouts/15/Doc.aspx?sourcedoc=not-an-id&file=x.docx",
        "http://contoso.sharepoint.com/sites/hr/Shared Documents/Policy.pdf",
        "https://[abc",
    ])
    def test_a_link_to_no_file_is_a_not_a_file_url_miss_and_the_next_link_still_matches(self, catalog, url):
        match = catalog.match(url)
        assert match.item_id is None and match.reason == rel.REASON_NOT_A_FILE_URL
        assert catalog.match(f"{HOST}/sites/hr/Shared Documents/Policy.pdf").item_id == "f1"

    def test_a_file_url_that_nothing_indexed_matches_is_not_found(self, catalog):
        match = catalog.match(f"{HOST}/sites/hr/Shared Documents/Missing.pdf", "Missing.pdf")
        assert match.item_id is None and match.reason == rel.REASON_NOT_FOUND

    def test_a_not_a_file_url_still_matches_by_its_text(self, catalog):
        assert catalog.match(f"{HOST}/sites/hr/SitePages/NotIndexed.aspx", "POL-1").item_id == "f1"

    def test_an_indexed_document_with_an_unparsable_link_does_not_stop_the_catalog(self):
        bad = CatalogEntry("f9", "Bad.docx", "https://[abc?sourcedoc=%7B" + GUID + "%7D")
        catalog = Catalog.build([bad] + entries())

        assert catalog.match(f"{HOST}/sites/hr/Shared Documents/Policy.pdf").item_id == "f1"

    @pytest.mark.parametrize("url, text", [(None, None), ("", ""), (5, ["x"]), ("   ", "  ")])
    def test_empty_and_wrong_typed_input_matches_nothing(self, catalog, url, text):
        assert catalog.match(url, text).item_id is None


class TestDocumentIdAndName:
    def test_a_document_id_matches_when_the_url_misses(self, catalog):
        assert catalog.match(f"{HOST}/sites/hr/Gone.pdf", "pol-1").item_id == "f1"

    def test_a_unique_name_matches_when_the_document_id_misses_too(self, catalog):
        assert catalog.match("", "handbook.DOCX").item_id == "f2"

    def test_two_files_with_the_name_are_ambiguous(self, catalog):
        match = catalog.match("", "Report.pdf")
        assert match.item_id is None and match.reason == rel.REASON_AMBIGUOUS

    def test_a_duplicated_url_keeps_the_first_entry(self):
        twice = Catalog.build([CatalogEntry("a", "x.pdf", f"{HOST}/sites/hr/x.pdf"),
                               CatalogEntry("b", "y.pdf", f"{HOST}/sites/hr/x.pdf")])
        assert twice.match(f"{HOST}/sites/hr/x.pdf").item_id == "a"

    def test_an_entry_without_an_id_is_not_built(self):
        assert CatalogEntry.from_metadata({"Name": "x"}) is None
        built = CatalogEntry.from_metadata({"id": 7, "Name": "x.pdf", "Link": None, "document_id": ["a"]})
        assert built == CatalogEntry("7", "x.pdf", "", "")


class TestCandidates:
    def test_a_text_value_splits_on_lines_and_semicolons_but_not_on_commas(self):
        found = rel.candidates_of("A.pdf; B, final.pdf\r\n\n  ;C.pdf ")
        assert found == [("", "A.pdf"), ("", "B, final.pdf"), ("", "C.pdf")]

    def test_a_list_value_gives_one_candidate_per_entry(self):
        found = rel.candidates_of(["A.pdf", " ", 3, None, f"{HOST}/x.pdf"])
        assert found == [("", "A.pdf"), (f"{HOST}/x.pdf", "")]

    @pytest.mark.parametrize("value", [None, 5, {"a": 1}, ""])
    def test_another_type_or_an_empty_value_gives_no_candidate(self, value):
        assert rel.candidates_of(value) == []

    def test_candidates_stop_at_the_cap(self):
        value = [f"f{i}.pdf" for i in range(rel.MAX_CANDIDATES_PER_DOCUMENT + 1)]
        assert len(rel.candidates_of(value)) == rel.MAX_CANDIDATES_PER_DOCUMENT
        assert len(rel.candidates_of(value[:-1])) == rel.MAX_CANDIDATES_PER_DOCUMENT

    def test_a_link_label_is_its_text_or_the_url_without_the_query(self):
        assert rel.describe_link(f"{HOST}/a.pdf?token=secret#x", "") == f"{HOST}/a.pdf"
        assert rel.describe_link("u", "Äö text") == "Äö text"
        assert len(rel.describe_link("", "x" * 500)) == rel.REPORT_LINK_LABEL_LIMIT


class TestBuildRelations:
    def test_referenced_by_is_the_inverse_of_related_docs(self):
        related, referenced = rel.build_relations([("a", "b"), ("a", "c"), ("b", "c"), ("a", "b")])
        assert related == {"a": ["b", "c"], "b": ["c"]}
        assert referenced == {"b": ["a"], "c": ["a", "b"]}

    def test_a_self_link_and_an_empty_end_are_dropped(self):
        assert rel.build_relations([("a", "a"), ("", "b"), ("a", "")]) == ({}, {})
        assert rel.build_relations([]) == ({}, {})

    def test_the_stored_form_joins_with_a_semicolon_and_reads_back(self):
        assert rel.stored_form(["a", "b"]) == "a; b"
        assert rel.stored_form([]) == ""
        assert rel.parse_stored_form("a; b;; ") == ["a", "b"]
        assert rel.parse_stored_form(None) == [] and rel.parse_stored_form(["a"]) == []


class TestMap:
    def test_a_map_reads_back_what_was_encoded(self):
        stored, warnings = rel.encode_map({"a": ["b"]}, {"p": [("https://x/y", "Y")]})
        assert warnings == []
        assert stored == {"v": 1, "edges": {"a": ["b"]}, "pdf_links": {"p": [["https://x/y", "Y"]]}}
        assert rel.decode_map(stored) == ({"a": ["b"]}, {"p": [("https://x/y", "Y")]})

    def test_the_edge_cap_keeps_the_cap_and_warns_once_with_the_count(self):
        related = {f"s{i:04d}": ["t"] for i in range(rel.MAX_MAP_EDGES + 1)}
        stored, warnings = rel.encode_map(related, {})
        assert len(stored["edges"]) == rel.MAX_MAP_EDGES
        assert len(warnings) == 1 and str(rel.MAX_MAP_EDGES + 1) in warnings[0]
        assert rel.encode_map({k: ["t"] for k in list(related)[:rel.MAX_MAP_EDGES]}, {})[1] == []

    def test_the_pdf_link_cap_drops_a_pdf_that_does_not_fit_whole_and_warns_once_with_the_count(self):
        links = {"p": [(f"https://x/{i}", "t") for i in range(rel.MAX_STORED_PDF_LINKS + 1)]}
        stored, warnings = rel.encode_map({}, links)
        assert stored["pdf_links"] == {}
        assert len(warnings) == 1 and str(rel.MAX_STORED_PDF_LINKS + 1) in warnings[0]

    def test_a_pdf_after_the_one_that_does_not_fit_is_kept_when_it_fits(self, monkeypatch):
        monkeypatch.setattr(rel, "MAX_STORED_PDF_LINKS", 2)
        links = {"a": [("u1", "1")], "b": [("u2", "2"), ("u3", "3")], "c": [("u4", "4")]}
        stored, _ = rel.encode_map({}, links)
        assert stored["pdf_links"] == {"a": [["u1", "1"]], "c": [["u4", "4"]]}

    @pytest.mark.parametrize("raw", [
        None, [], "x", {}, {"v": 2, "edges": {}, "pdf_links": {}}, {"v": 1, "edges": [], "pdf_links": {}},
        {"v": 1, "edges": {}, "pdf_links": None},
    ])
    def test_a_value_that_is_no_map_decodes_to_none(self, raw):
        assert rel.decode_map(raw) is None

    def test_a_damaged_entry_is_skipped_and_the_rest_is_kept(self):
        raw = {"v": 1, "edges": {"a": ["b", 3, None], "c": "oops"},
               "pdf_links": {"p": [["u", "t"], ["only"], [1, 2], "x"], "q": "bad"}}
        assert rel.decode_map(raw) == ({"a": ["b"]}, {"p": [("u", "t")]})


class TestRelatedOf:
    EDGES = {"a": ["b"], "b": ["c"], "d": ["a"]}

    def test_depth_one_lists_both_directions(self):
        found, truncated = rel.related_of(self.EDGES, "a", 1)
        assert found == [("b", 1, "related"), ("d", 1, "referenced_by")] and not truncated

    def test_depth_two_adds_the_next_ring_once(self):
        found, _ = rel.related_of(self.EDGES, "a", 2)
        assert found == [("b", 1, "related"), ("d", 1, "referenced_by"), ("c", 2, "related")]

    def test_a_cycle_gives_each_document_once_and_never_the_start(self):
        found, truncated = rel.related_of({"a": ["b"], "b": ["a"]}, "a", 2)
        assert found == [("b", 1, "related")] and not truncated

    def test_a_document_with_no_link_and_an_unknown_document_give_nothing(self):
        assert rel.related_of(self.EDGES, "zzz", 2) == ([], False)
        assert rel.related_of({}, "a", 1) == ([], False)

    def test_the_cap_cuts_the_list_and_sets_truncated_only_when_more_exist(self):
        edges = {"a": [f"t{i:03d}" for i in range(rel.MAX_RELATED_RESULTS + 1)]}
        found, truncated = rel.related_of(edges, "a", 1)
        assert len(found) == rel.MAX_RELATED_RESULTS and truncated
        found, truncated = rel.related_of({"a": edges["a"][:-1]}, "a", 1)
        assert len(found) == rel.MAX_RELATED_RESULTS and not truncated
