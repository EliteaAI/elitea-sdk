"""The related-section reader of a PDF, on PDFs the tests generate. Needs the tools extra (pymupdf)."""
import pytest

pymupdf = pytest.importorskip("pymupdf")

from elitea_sdk.runtime.langchain.document_loaders.EliteAPDFLoader import EliteAPDFLoader, page_links  # noqa: E402
from elitea_sdk.tools.sharepoint import related_sections as rs  # noqa: E402

URL_A = "https://contoso.sharepoint.com/sites/hr/Shared%20Documents/A.pdf"
URL_B = "https://contoso.sharepoint.com/sites/hr/Shared%20Documents/B.pdf"
URL_C = "https://contoso.sharepoint.com/sites/hr/Shared%20Documents/C.pdf"


def make_pdf(lines, toc=None, fontsize=11, step=24):
    """A PDF with one text line each; an item (text, uri) also gets a link over its words.

    Lines run down a page and continue on the next one, so a long list makes a long document.
    """
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for item in lines:
        text, uri = item if isinstance(item, tuple) else (item, None)
        if y > 760:
            page, y = doc.new_page(), 72
        page.insert_text((72, y), text, fontsize=fontsize)
        if uri:
            hit = page.search_for(text)[0]
            page.insert_link({"kind": pymupdf.LINK_URI, "from": hit, "uri": uri})
        y += step
    if toc:
        doc.set_toc(toc)
    return doc.tobytes()


class TestSectionLinks:
    def test_a_plain_last_section_gives_its_links_and_the_lines_that_name_a_document(self):
        pdf = make_pdf([
            "Introduction", "Some text", ("Before link", URL_C),
            "Related artifacts", ("Policy A", URL_A), ("Policy B", URL_B), "SOP-12", "Policy C.docx",
            "free text that names nothing"])
        assert rs.section_links(pdf, rs.DEFAULT_SECTION_NAMES) == [
            (URL_A, "Policy A"), (URL_B, "Policy B"), ("", "SOP-12"), ("", "Policy C.docx")]

    def test_the_outline_decides_where_the_section_ends(self):
        pdf = make_pdf(
            ["Related artifacts", ("Policy A", URL_A), "Next chapter", ("Policy B", URL_B)],
            toc=[[1, "Related artifacts", 1], [1, "Next chapter", 1]])
        assert rs.section_links(pdf, ["Related artifacts"]) == [(URL_A, "Policy A")]

    def test_a_numbered_heading_after_the_section_ends_it(self):
        pdf = make_pdf([
            "1 Introduction", "text one", "2 Scope", "text two",
            "Related artifacts", ("Policy A", URL_A),
            "3 Annex", ("Policy B", URL_B)])
        assert rs.section_links(pdf, ["Related artifacts"]) == [(URL_A, "Policy A")]

    def test_a_section_runs_over_pages_to_the_next_heading(self):
        lines = ["Related artifacts"] + [(f"Doc{i:03d}", f"{URL_A}?n={i}") for i in range(60)]
        pdf = make_pdf(lines + ["Appendix", ("Late", URL_B)], toc=[[1, "Related artifacts", 1], [1, "Appendix", 3]],
                       step=16)
        found = rs.section_links(pdf, ["Related artifacts"])
        assert [text for _, text in found] == [f"Doc{i:03d}" for i in range(60)]

    def test_a_set_name_finds_its_section_and_the_default_names_do_not(self):
        pdf = make_pdf(["See also", ("Policy A", URL_A)])
        assert rs.section_links(pdf, ["See ALSO "]) == [(URL_A, "Policy A")]
        assert rs.section_links(pdf, rs.DEFAULT_SECTION_NAMES) == []

    @pytest.mark.parametrize("names", [[], [""], ["  "], [None, 5], ()])
    def test_no_usable_name_reads_nothing(self, names):
        assert rs.section_links(make_pdf(["Related artifacts", ("A", URL_A)]), names) == []

    @pytest.mark.parametrize("data", [b"", None])
    def test_no_bytes_give_no_link(self, data):
        assert rs.section_links(data, ["Related artifacts"]) == []

    @pytest.mark.parametrize("data", [b"not a pdf at all", b"%PDF-1.7 cut short", b"\x00" * 64])
    def test_bytes_that_are_no_pdf_raise_so_the_caller_can_tell_them_from_no_links(self, data):
        with pytest.raises(Exception):
            rs.section_links(data, ["Related artifacts"])

    def test_a_pdf_with_no_such_section_gives_no_link(self):
        assert rs.section_links(make_pdf(["Intro", ("Policy A", URL_A)]), ["Related artifacts"]) == []

    def test_a_non_ascii_link_text_and_name_are_kept(self):
        pdf = make_pdf(["Related artifacts", ("Politique Écologique", URL_A), "Résumé final.pdf"])
        assert rs.section_links(pdf, ["Related artifacts"]) == [
            (URL_A, "Politique Écologique"), ("", "Résumé final.pdf")]

    def test_the_url_bound_skips_a_longer_url_and_keeps_one_at_the_bound(self):
        at_bound = "https://x.example/" + "a" * (rs.MAX_LINK_URL_CHARS - len("https://x.example/"))
        pdf = make_pdf(["Related artifacts", ("Kept", at_bound), ("Skipped", at_bound + "a")])
        assert rs.section_links(pdf, ["Related artifacts"]) == [(at_bound, "Kept")]

    def test_the_text_bound_cuts_a_longer_text(self):
        long_text = " ".join(["abcdefgh"] * 25)
        pdf = make_pdf(["Related artifacts", (long_text, URL_A)], fontsize=4)
        (url, text), = rs.section_links(pdf, ["Related artifacts"])
        assert url == URL_A and len(text) == rs.MAX_LINK_TEXT_CHARS

    def test_the_link_cap_keeps_the_first_hundred_in_document_order(self):
        lines = ["Related artifacts"] + [(f"Doc{i:03d}", f"{URL_A}?n={i}") for i in range(rs.MAX_LINKS_PER_DOCUMENT + 20)]
        found = rs.section_links(make_pdf(lines, fontsize=8, step=10), ["Related artifacts"])
        assert len(found) == rs.MAX_LINKS_PER_DOCUMENT
        assert found[0][1] == "Doc000" and found[-1][1] == f"Doc{rs.MAX_LINKS_PER_DOCUMENT - 1:03d}"

    def test_the_same_link_twice_is_kept_once(self):
        pdf = make_pdf(["Related artifacts", ("Policy A", URL_A), ("Policy A", URL_A)])
        assert rs.section_links(pdf, ["Related artifacts"]) == [(URL_A, "Policy A")]


class TestPageLinks:
    def pdf_page(self):
        built = pymupdf.open()
        page = built.new_page()
        page.insert_text((72, 100), "Read Alpha now", fontsize=11)
        page.insert_text((72, 200), "No text here", fontsize=11)
        page.insert_link({"kind": pymupdf.LINK_URI, "from": page.search_for("Alpha")[0], "uri": URL_A})
        page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(300, 300, 340, 320), "uri": URL_B})
        page.insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(300, 400, 340, 420), "page": 0})
        # Links are read back from a saved file, as the indexer reads them
        doc = pymupdf.open(stream=built.tobytes(), filetype="pdf")
        return doc, doc[0]

    def test_page_links_gives_area_uri_and_text_and_empty_text_for_a_link_over_no_words(self):
        doc, page = self.pdf_page()
        with doc:
            found = page_links(page)
        assert [(uri, text) for _, uri, text in found] == [(URL_A, "Alpha"), (URL_B, "")]
        assert found[1][0] == pymupdf.Rect(300, 300, 340, 320)

    def test_the_loader_writes_each_link_as_markdown_and_falls_back_to_no_text(self):
        doc, page = self.pdf_page()
        with doc:
            text = EliteAPDFLoader(file_content=b"x").read_pdf_page(doc, page, 1)
        assert text == f"Page: 1\nRead [Alpha]({URL_A}) now\n\n[No text]({URL_B}) here\n"
