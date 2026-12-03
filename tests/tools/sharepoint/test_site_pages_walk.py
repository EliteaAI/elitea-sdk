"""The walk over a site's pages: which pages are read, which linked documents are found, and what it reports."""
import json
from contextlib import contextmanager
from urllib.parse import urlsplit
from unittest.mock import patch

import pytest
import requests
from langchain_core.tools import ToolException

from elitea_sdk.tools.sharepoint import site_pages
from elitea_sdk.tools.sharepoint.graph_wrapper import SharepointGraphWrapper
from tests.tools.sharepoint.helpers import SITE

GRAPH = "https://graph.microsoft.com/v1.0"
HOST = "https://tenant.sharepoint.com"
PAGE_LIST = f"{GRAPH}/sites/site-id/pages/microsoft.graph.sitePage"


class Answer:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self.ok = status < 400
        self.headers = {}
        self.url = ""
        self._body = body if body is not None else {}
        self.text = json.dumps(self._body)

    def json(self):
        return self._body

    def iter_content(self, chunk_size=1):
        yield self.text.encode()

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def close(self):
        pass


def text_part(*hrefs):
    anchors = "".join(f'<a href="{href}">link</a>' for href in hrefs)
    return {"innerHtml": f"<p>Texte à lire {anchors}</p>"}


def link_part(*urls):
    return {"data": {"serverProcessedContent": {"links": [{"key": "url", "value": url} for url in urls]}}}


def layout(*parts):
    return {"horizontalSections": [{"columns": [{"webparts": list(parts)}]}]}


class FakeGraph:
    """Answers the GET requests the walk makes; every other URL is a 404."""

    def __init__(self):
        self.requests = []
        self.routes = {
            f"{GRAPH}/sites/tenant.sharepoint.com:/sites/x": {"id": "site-id"},
            f"{GRAPH}/sites/site-id/drives": {"value": [
                {"id": "docs", "name": "Documents", "webUrl": f"{SITE}/Shared%20Documents"},
                {"id": "assets", "name": "Site Assets", "webUrl": f"{SITE}/SiteAssets"},
            ]},
            f"{GRAPH}/sites/site-id/drive": {"id": "docs"},
            PAGE_LIST: {"value": []},
        }

    def page(self, name, *parts, title=None):
        page_id = "id-" + name.replace(" ", "-").replace("/", "-")
        self.routes[PAGE_LIST]["value"].append({
            "id": page_id, "name": f"{name}.aspx", "title": title or name,
            "webUrl": f"{SITE}/SitePages/{name}.aspx", "lastModifiedDateTime": "2026-01-01T00:00:00Z",
        })
        self.routes[f"{GRAPH}/sites/site-id/pages/{page_id}/microsoft.graph.sitePage"] = {
            "canvasLayout": layout(*parts)}

    def item(self, drive, path, item_id, **extra):
        folder, _, name = path.rpartition("/")
        body = {"id": item_id, "name": name, "file": {}, "webUrl": f"{HOST}/{item_id}",
                "parentReference": {"path": f"/drives/{drive}/root:/{folder}"},
                "lastModifiedDateTime": "2026-02-02T00:00:00Z", **extra}
        self.routes[f"{GRAPH}/drives/{drive}/root:/{path}"] = body
        return body

    def share(self, url, answer):
        self.routes[f"{GRAPH}/shares/{SharepointGraphWrapper._encode_share_id(url)}/driveItem"] = answer

    def get(self, url, **kwargs):
        self.requests.append((url, kwargs))
        answer = self.routes.get(url, Answer(404))
        return answer if isinstance(answer, Answer) else Answer(body=answer)

    @property
    def urls(self):
        return [url for url, _ in self.requests]


@contextmanager
def serving(graph):
    with patch("requests.get", side_effect=graph.get), \
            patch("elitea_sdk.tools.sharepoint.graph_retry.time.sleep"):
        yield


def walk(graph, site=SITE, **settings):
    backend = SharepointGraphWrapper(site_url=site, token="graph-token", scopes=["Sites.Read.All"])
    with serving(graph):
        return site_pages.walk_site_pages(backend.library_list_client, site, backend.find_linked_file,
                                          site_pages.read_settings(site, **settings))


def page_url(name):
    return f"{SITE}/SitePages/{name}.aspx"


class TestLinkedDocuments:
    def test_documents_in_a_library_and_in_page_assets_are_found_by_path_with_their_pages(self):
        graph = FakeGraph()
        policy = "/sites/x/Shared%20Documents/HR/R%C3%A8gles.pdf"
        graph.page("Home", text_part(policy), link_part(f"{SITE}/SiteAssets/SitePages/Home/guide.pdf"))
        graph.page("Other", text_part(f"{HOST}{policy}#page=2", f"{HOST}{policy}"))
        graph.item("docs", "HR/R%C3%A8gles.pdf", "f1")
        graph.item("assets", "SitePages/Home/guide.pdf", "f2")

        result = walk(graph)

        assert result.complete and result.warnings == []
        assert [page.title for page in result.pages] == ["Home", "Other"]
        assert "Texte à lire" in result.pages[0].html and result.pages[0].html.startswith("<h1>Home</h1>")
        assert sorted(result.documents) == ["f1", "f2"]
        assert list(result.documents["f1"].linked_from) == [page_url("Home"), page_url("Other")]
        assert result.documents["f2"].listing == {
            "Name": "guide.pdf", "Path": "/drives/assets/root:/SitePages/Home/guide.pdf", "Created": "",
            "Modified": "2026-02-02T00:00:00Z", "Link": f"{HOST}/f2", "id": "f2"}
        assert not [url for url in graph.urls if "/shares/" in url]
        assert sum(url.endswith("HR/R%C3%A8gles.pdf") for url in graph.urls) == 1

    def test_a_link_to_another_site_of_the_tenant_is_read_through_shares(self):
        graph = FakeGraph()
        other = f"{HOST}/sites/other/Docs/a.pdf"
        personal = "https://tenant-my.sharepoint.com/personal/u/Documents/b.pdf"
        missed = f"{SITE}/subsite/Docs/c.pdf"
        graph.page("Home", text_part(other, personal, missed))
        for number, url in enumerate((other, personal, missed)):
            graph.share(url, {"id": f"s{number}", "name": "doc.pdf", "file": {},
                              "parentReference": {"path": "/drives/else/root:"}})

        result = walk(graph)

        assert sorted(result.documents) == ["s0", "s1", "s2"]
        assert result.complete and result.warnings == []

    def test_only_graph_is_called_and_links_to_other_hosts_are_counted(self):
        graph = FakeGraph()
        graph.page("Home", text_part(
            "https://example.com/a.pdf", "https://tenant.sharepoint.com.evil.com/b.pdf",
            "https://othertenant.sharepoint.com/sites/x/Docs/c.pdf", "http://tenant.sharepoint.com/sites/x/d.pdf",
            "https://user@tenant.sharepoint.com/sites/x/e.pdf", "https://tenant.sharepoint.com:8443/f.pdf",
            "mailto:someone@example.com", "http://[broken", "", "#top"))

        result = walk(graph)

        assert result.documents == {} and result.complete
        assert result.warnings == ["3 links to other hosts not followed"]
        assert all(url.startswith("https://graph.microsoft.com/") for url in graph.urls)
        assert not [url for url in graph.urls if "/drives/" in url or "/shares/" in url]

    @pytest.mark.parametrize("status", [403, 404])
    def test_a_refused_or_missing_file_and_a_folder_are_unresolved_but_the_walk_is_complete(self, status):
        graph = FakeGraph()
        refused = f"{HOST}/sites/other/Docs/secret.pdf"
        graph.page("Home", text_part(refused, "/sites/x/Shared%20Documents/HR"))
        graph.share(refused, Answer(status))
        graph.item("docs", "HR", "folder", file=None)
        del graph.routes[f"{GRAPH}/drives/docs/root:/HR"]["file"]

        result = walk(graph)

        assert result.documents == {} and result.complete
        assert result.warnings == ["2 links could not be resolved to a file or a page"]

    @pytest.mark.parametrize("status", [429, 500, 302])
    def test_a_link_graph_does_not_answer_for_leaves_the_walk_incomplete(self, status):
        graph = FakeGraph()
        graph.page("Home", text_part("/sites/x/Shared%20Documents/a.pdf"))
        graph.routes[f"{GRAPH}/drives/docs/root:/a.pdf"] = Answer(status)

        result = walk(graph)

        assert not result.complete
        assert result.warnings == ["1 link could not be checked: Microsoft Graph did not answer"]

    @pytest.mark.parametrize("status, complete, warning", [
        (403, True, "1 link could not be resolved to a file or a page"),
        (404, True, "1 link could not be resolved to a file or a page"),
        (401, False, "1 link could not be checked: Microsoft Graph did not answer"),
        (429, False, "1 link could not be checked: Microsoft Graph did not answer"),
        (500, False, "1 link could not be checked: Microsoft Graph did not answer"),
    ])
    def test_only_a_refused_or_missing_drive_list_of_a_linked_site_is_a_missing_file(
            self, status, complete, warning):
        graph = FakeGraph()
        graph.page("Home", text_part(
            f"{HOST}/sites/other/_layouts/15/Doc.aspx?sourcedoc=%7B0f8fad5b-d9cb-469f-a165-70867728950e%7D"))
        graph.routes[f"{GRAPH}/sites/tenant.sharepoint.com:/sites/other"] = {"id": "other-id"}
        graph.routes[f"{GRAPH}/sites/other-id/drives"] = Answer(status)

        result = walk(graph)

        assert f"{GRAPH}/sites/other-id/drives" in graph.urls
        assert result.documents == {} and result.complete is complete
        assert result.warnings == [warning]

    @pytest.mark.parametrize("href", [
        "/sites/x/Shared%20Documents/%2E%2E/%2E%2E/%2E%2E/me/drive/items/ITEM",
        f"{SITE}/Shared%20Documents/../../../me/drive/items/ITEM",
        f"{SITE}/Shared%20Documents/%2E/a.pdf",
        f"{SITE}/Shared%20Documents/..%5C..%5Cme/drive/items/ITEM",
        f"{SITE}/_layouts/15/download.aspx?id=/sites/x/Shared%20Documents/%2E%2E/%2E%2E/me/drive/items/ITEM",
        f"{HOST}/:b:/r/sites/x/Shared%20Documents/%2E%2E/%2E%2E/me/drive/items/ITEM",
        f"{HOST}/sites/x/%2E%2E/%2E%2E/me/_layouts/15/Doc.aspx"
        "?sourcedoc=%7B0f8fad5b-d9cb-469f-a165-70867728950e%7D",
    ])
    def test_a_link_with_dot_segments_is_unresolved_and_asks_graph_for_nothing(self, href):
        graph = FakeGraph()
        graph.page("Home", text_part(href))

        result = walk(graph)

        assert result.documents == {} and result.complete
        assert result.warnings == ["1 link could not be resolved to a file or a page"]
        assert [url for url in graph.urls if "/pages/" not in url] == [
            f"{GRAPH}/sites/tenant.sharepoint.com:/sites/x"]

    def test_encoded_dots_in_a_viewer_parameter_are_not_decoded_a_second_time(self):
        graph = FakeGraph()
        graph.page("Home", text_part(
            f"{SITE}/_layouts/15/download.aspx"
            "?id=/sites/x/Shared%20Documents/%252E%252E/%252E%252E/me/drive/items/ITEM"))

        walk(graph)

        assert f"{GRAPH}/drives/docs/root:/%252E%252E/%252E%252E/me/drive/items/ITEM" in graph.urls
        assert not [url for url in graph.urls if "/.." in url]

    def test_a_sharing_link_is_read_with_one_shares_call(self):
        graph = FakeGraph()
        sharing = f"{HOST}/:w:/s/x/EaBc?e=1"
        graph.page("Home", text_part(sharing))
        graph.share(sharing, {"id": "s0", "name": "doc.docx", "file": {},
                              "parentReference": {"path": "/drives/else/root:"}})

        result = walk(graph)

        assert list(result.documents) == ["s0"] and result.warnings == []
        assert [url for url in graph.urls if "/shares/" in url or "/drives/" in url] == [
            f"{GRAPH}/shares/{SharepointGraphWrapper._encode_share_id(sharing)}/driveItem"]

    @pytest.mark.parametrize("answer", [Answer(403), Answer(404), Answer(body={"id": "d", "folder": {}})])
    def test_a_refused_or_folder_sharing_link_is_unresolved_and_the_walk_is_complete(self, answer):
        graph = FakeGraph()
        sharing = f"{HOST}/:f:/s/x/EaBc?e=1"
        graph.page("Home", text_part(sharing))
        graph.share(sharing, answer)

        result = walk(graph)

        assert result.documents == {} and result.complete
        assert result.warnings == ["1 link could not be resolved to a file or a page"]
        assert sum("/shares/" in url for url in graph.urls) == 1

    @pytest.mark.parametrize("href", [
        f"{HOST}/:b:/r/sites/x/Shared%20Documents/HR/a.pdf?csf=1",
        f"{SITE}/Shared%20Documents/Forms/AllItems.aspx?id=%2Fsites%2Fx%2FShared%20Documents%2FHR%2Fa.pdf",
    ])
    def test_a_viewer_link_to_a_file_of_this_site_is_read_by_its_drive_path(self, href):
        graph = FakeGraph()
        graph.page("Home", text_part(href))
        graph.item("docs", "HR/a.pdf", "f1")

        result = walk(graph)

        assert list(result.documents) == ["f1"] and result.warnings == []
        assert not [url for url in graph.urls if "/shares/" in url]

    def test_a_path_its_library_does_not_hold_is_looked_up_once_before_shares(self):
        graph = FakeGraph()
        graph.page("Home", text_part("/sites/x/Shared%20Documents/gone.pdf"))

        walk(graph)

        assert sum("/drives/docs/root:" in url for url in graph.urls) == 1
        assert sum("/shares/" in url for url in graph.urls) == 1

    def test_a_link_outside_the_libraries_probes_no_drive_and_logs_no_path(self, caplog):
        graph = FakeGraph()
        graph.page("Home", text_part("/sites/x/_layouts/15/download.ashx"))

        result = walk(graph)

        assert result.documents == {} and result.complete
        assert not [url for url in graph.urls if "/drives/" in url or url.endswith("/drive")]
        assert "download.ashx" not in caplog.text


class TestWalkFacts:
    """What a source profile reads from the result: page links, resolved documents and listed pages."""

    def test_a_walk_with_no_start_records_the_page_links_without_following_them(self):
        graph = FakeGraph()
        graph.page("Areas", text_part("Finance.aspx"))
        graph.page("Finance", text_part("Travel.aspx"))
        graph.page("Travel")

        result = walk(graph)

        by_title = {page.title: list(page.linked_from) for page in result.pages}
        assert by_title == {"Areas": [], "Finance": [page_url("Areas")], "Travel": [page_url("Finance")]}

    def test_link_items_map_each_resolved_link_to_its_drive_item(self):
        graph = FakeGraph()
        policy = "/sites/x/Shared%20Documents/HR/Rules.pdf"
        missing = "/sites/x/Shared%20Documents/HR/Missing.pdf"
        graph.page("Home", text_part(policy, f"{HOST}{policy}#page=2", missing))
        graph.item("docs", "HR/Rules.pdf", "f1")

        result = walk(graph)

        assert result.link_items == {f"{HOST}{policy}": "f1"}

    def test_every_listed_page_is_kept_with_its_links_also_when_it_was_not_read(self):
        graph = FakeGraph()
        graph.page("Areas", text_part("Finance.aspx"))
        graph.page("Finance")
        graph.routes[f"{GRAPH}/sites/site-id/pages/id-Finance/microsoft.graph.sitePage"] = Answer(500)

        result = walk(graph)

        assert [page.title for page in result.pages] == ["Areas"]
        listed = {page.title: list(page.linked_from) for page in result.listed_pages}
        assert listed == {"Areas": [], "Finance": [page_url("Areas")]}

    def test_a_walk_that_ends_early_has_no_link_items_and_no_listed_pages(self):
        graph = FakeGraph()
        graph.routes[PAGE_LIST] = Answer(403)

        result = walk(graph)

        assert result.link_items == {} and result.listed_pages == []
        assert not result.complete

    @pytest.mark.parametrize("href, expected", [
        ("Child.aspx", f"{SITE}/SitePages/Child.aspx"),
        ("/sites/x/SitePages/Child.aspx", f"{SITE}/SitePages/Child.aspx"),
        ("  Child.aspx#top ", f"{SITE}/SitePages/Child.aspx"),
        (f"{HOST}/sites/x/Lib/a%20b.pdf#page=2", f"{HOST}/sites/x/Lib/a%20b.pdf"),
        ("", ""),
        ("   ", ""),
        ("http://[::1", ""),
        ("Règles.pdf", f"{SITE}/SitePages/Règles.pdf"),
    ])
    def test_the_link_url_helper_joins_strips_and_drops_the_fragment(self, href, expected):
        assert site_pages.link_url(page_url("Home"), href) == expected

    def test_the_walk_follows_a_link_through_the_shared_helper(self):
        graph = FakeGraph()
        graph.page("Home", text_part("Child.aspx#section", "http://[::1"))
        graph.page("Child")

        result = walk(graph)

        child = next(page for page in result.pages if page.title == "Child")
        assert list(child.linked_from) == [page_url("Home")]
        assert result.warnings == []


class TestPagesFromAStart:
    def test_relative_links_are_joined_and_followed_and_unlinked_pages_are_not_read(self):
        graph = FakeGraph()
        graph.page("Home", text_part("/sites/x/SitePages/Child.aspx", "Grand%20Child.aspx", "Home.aspx",
                                     "Gone.aspx"))
        graph.page("Child", text_part(page_url("Home")))
        graph.page("Grand Child")
        graph.page("Unlinked")

        result = walk(graph, start="/sites/x/SitePages/home.aspx")

        assert [page.title for page in result.pages] == ["Home", "Child", "Grand Child"]
        by_title = {page.title: list(page.linked_from) for page in result.pages}
        assert by_title["Child"] == [page_url("Home")] and by_title["Home"] == [page_url("Child")]
        assert result.complete
        assert result.warnings == ["1 link could not be resolved to a file or a page"]

    def test_a_folder_start_reads_the_pages_under_it(self):
        graph = FakeGraph()
        graph.page("Policies/One")
        graph.page("PoliciesArchive")

        result = walk(graph, start=f"{SITE}/SitePages/Policies/")

        assert [page.title for page in result.pages] == ["Policies/One"] and result.complete

    @pytest.mark.parametrize("start, warning", [
        ("/sites/x/SitePages/Missing.aspx", "The start page was not found"),
        ("/sites/x/SitePages/Missing", "No site pages found under /sites/x/SitePages/Missing"),
        (None, "No site pages found on the site"),
    ])
    def test_a_start_with_no_page_is_reported(self, start, warning):
        graph = FakeGraph()
        if start:
            graph.page("Home")

        result = walk(graph, start=start)

        assert result.pages == [] and result.warnings == [warning] and not result.complete


class TestLimitsAndFailures:
    def test_the_page_limit_is_reported_with_the_number_of_pages_left(self):
        graph = FakeGraph()
        for name in ("C", "A", "B"):
            graph.page(name)

        result = walk(graph, limit=1)

        assert [page.title for page in result.pages] == ["A"]
        assert result.warnings == ["2 pages were not read: the page limit is 1"] and not result.complete

    def test_link_and_document_caps_are_reported(self):
        graph = FakeGraph()
        graph.page("Home", text_part(*[f"/sites/x/Shared%20Documents/{n}.pdf" for n in range(4)]))
        for n in range(4):
            graph.item("docs", f"{n}.pdf", f"f{n}")

        with patch.object(site_pages, "MAX_LINKS_PER_PAGE", 3), patch.object(site_pages, "MAX_LINKED_DOCUMENTS", 2):
            result = walk(graph)

        assert sorted(result.documents) == ["f0", "f1"] and not result.complete
        assert result.warnings == [
            "1 link was not followed: only the first 3 links of a page are followed",
            "1 document link was not followed: the limit is 2 linked documents in a run"]

    def test_a_page_that_cannot_be_read_is_counted_and_the_others_are_read(self):
        graph = FakeGraph()
        graph.page("Bad")
        graph.page("Good")
        graph.routes[f"{GRAPH}/sites/site-id/pages/id-Bad/microsoft.graph.sitePage"] = Answer(500)

        result = walk(graph)

        assert [page.title for page in result.pages] == ["Good"]
        assert result.warnings == ["1 page could not be read"] and not result.complete

    def test_unexpected_shapes_in_the_list_and_the_layout_are_skipped(self):
        graph = FakeGraph()
        graph.page("Home")
        graph.routes[PAGE_LIST]["value"] += [None, "text", {"id": 7, "name": "N.aspx"}, {"id": "no-name"},
                                             {"id": "away", "webUrl": "https://example.com/SitePages/A.aspx"}]
        parts = [5, {"innerHtml": ["a"]}, {"data": []},
                 {"data": {"serverProcessedContent": {"links": {"a": 1}}}},
                 {"data": {"serverProcessedContent": {"links": [None, {"value": 3}]}}}]
        columns = [{"webparts": parts}]
        graph.routes[f"{GRAPH}/sites/site-id/pages/id-Home/microsoft.graph.sitePage"] = {"canvasLayout": {
            "horizontalSections": [None, {"columns": "x"}, {"columns": columns}],
            "verticalSection": {"webparts": [link_part("https://example.com/v.pdf")]}}}

        result = walk(graph)

        assert [page.title for page in result.pages] == ["Home"] and result.complete
        assert result.warnings == ["1 link to other hosts not followed"]

    def test_the_page_list_is_read_to_its_end(self):
        graph = FakeGraph()
        graph.page("Second")
        second = graph.routes[PAGE_LIST]
        graph.routes[f"{PAGE_LIST}?$skiptoken=2"] = second
        graph.routes[PAGE_LIST] = {"value": [], "@odata.nextLink": f"{PAGE_LIST}?$skiptoken=2"}

        assert [page.title for page in walk(graph).pages] == ["Second"]

    @pytest.mark.parametrize("answer", [
        Answer(403), Answer(404), {"value": [], "@odata.nextLink": "https://example.com/next"},
    ])
    def test_a_refused_page_list_is_a_warning(self, answer):
        graph = FakeGraph()
        graph.routes[PAGE_LIST] = answer

        result = walk(graph)

        assert result.pages == [] and not result.complete
        assert len(result.warnings) == 1 and result.warnings[0].startswith("Site pages could not be read: ")
        assert "example.com" not in result.warnings[0]

    def test_an_expired_sign_in_is_a_warning(self):
        graph = FakeGraph()
        graph.routes[PAGE_LIST] = Answer(401)
        backend = SharepointGraphWrapper(site_url=SITE, token="graph-token", scopes=[],
                                         oauth_discovery_endpoint="https://login.microsoftonline.com/tenant/v2.0")
        with serving(graph), patch("elitea_sdk.runtime.utils.mcp_oauth.fetch_oauth_authorization_server_metadata",
                                   return_value=None):
            result = site_pages.walk_site_pages(backend.library_list_client, SITE, backend.find_linked_file,
                                                site_pages.read_settings(SITE))

        assert result.warnings == ["Site pages could not be read: the Microsoft sign-in has expired"]
        assert not result.complete

    def test_a_tenant_root_site_is_a_warning(self):
        result = walk(FakeGraph(), site=HOST)

        assert not result.complete
        assert result.warnings == [
            "Site pages could not be read: the site URL must be https and include a site path"]


class TestSettings:
    @pytest.mark.parametrize("start", [
        "http://tenant.sharepoint.com/sites/x/SitePages/A.aspx", "https://example.com/sites/x/SitePages/A.aspx",
        "https://user@tenant.sharepoint.com/sites/x", "https://tenant.sharepoint.com:8443/sites/x",
        "//example.com/sites/x", "sites/x/SitePages", "https://[broken", ["/sites/x"],
    ])
    def test_a_start_off_the_site_host_is_refused(self, start):
        with pytest.raises(ToolException) as refused:
            site_pages.read_settings(SITE, start=start)

        assert refused.value.status_code == 400 and refused.value.body == {"error": str(refused.value)}
        assert "example.com" not in str(refused.value)

    @pytest.mark.parametrize("limit", [0, -1, 2001, True, "5", 1.5])
    def test_a_limit_outside_its_range_is_refused(self, limit):
        with pytest.raises(ToolException) as refused:
            site_pages.read_settings(SITE, limit=limit)

        assert refused.value.status_code == 400

    @pytest.mark.parametrize("start, limit, expected", [
        (None, None, (None, 500)), ("  ", 1, (None, 1)), ("/", 2000, ("/", 2000)),
        (f"{SITE}/SitePages/Caf%C3%A9.aspx?web=1", 500, ("/sites/x/SitePages/Café.aspx", 500)),
    ])
    def test_a_usable_start_becomes_a_server_relative_path(self, start, limit, expected):
        settings = site_pages.read_settings(SITE, start=start, limit=limit)
        expected_path, expected_limit = expected

        assert settings.start_path == expected_path
        assert settings.limit == expected_limit

    def test_linked_from_lists_at_most_twenty_pages_in_a_stable_order(self):
        urls = [f"{SITE}/SitePages/{n:02}.aspx" for n in range(25)]

        joined = site_pages.join_linked_from(reversed(urls))

        assert joined.split("; ") == urls[:20]
        assert urlsplit(joined.split("; ")[0]).hostname == "tenant.sharepoint.com"


def html_part(html):
    return {"innerHtml": html}


class TestUnresolvedLinks:
    def test_an_unresolved_link_keeps_its_page_and_its_normalized_anchor_text(self):
        graph = FakeGraph()
        missing = "/sites/x/Shared%20Documents/missing.pdf"
        graph.page("Home", html_part(f'<a href="{missing}">  Annual \n <b>policy</b> </a> <a href="Gone.aspx">Old page</a>'),
                   link_part(f"{SITE}/Shared%20Documents/other.pdf"))

        result = walk(graph)

        assert [(link.source_url, link.url, link.text) for link in result.unresolved_links] == [
            (page_url("Home"), f"{HOST}{missing}", "Annual policy"),
            (page_url("Home"), page_url("Gone"), "Old page"),
            (page_url("Home"), f"{SITE}/Shared%20Documents/other.pdf", "")]

    def test_the_same_missing_file_linked_from_two_pages_is_kept_for_each_page(self):
        graph = FakeGraph()
        missing = "/sites/x/Shared%20Documents/missing.pdf"
        graph.page("A", html_part(f'<a href="{missing}">first</a>'))
        graph.page("B", html_part(f'<a href="{missing}">second</a>'))

        result = walk(graph)

        assert [(link.source_url, link.text) for link in result.unresolved_links] == [
            (page_url("A"), "first"), (page_url("B"), "second")]
        assert result.warnings == ["1 link could not be resolved to a file or a page"]
        assert sum(url.endswith("missing.pdf") for url in graph.urls) == 1

    def test_a_link_graph_did_not_answer_for_is_not_an_unresolved_link(self):
        graph = FakeGraph()
        graph.page("Home", html_part('<a href="/sites/x/Shared%20Documents/a.pdf">a</a>'))
        graph.routes[f"{GRAPH}/drives/docs/root:/a.pdf"] = Answer(500)

        assert walk(graph).unresolved_links == []

    def test_a_resolved_link_and_a_link_to_another_host_are_not_unresolved(self):
        graph = FakeGraph()
        graph.page("Home", html_part('<a href="/sites/x/Shared%20Documents/a.pdf">a</a>'
                                     '<a href="https://example.com/x.pdf">away</a>'))
        graph.item("docs", "a.pdf", "f1")

        assert walk(graph).unresolved_links == []

    def test_the_anchor_text_is_bounded_and_an_anchor_without_text_is_empty(self):
        graph = FakeGraph()
        graph.page("Home", html_part('<a href="/sites/x/Shared%20Documents/a.pdf">' + "x" * 300 + "</a>"
                                     '<a href="/sites/x/Shared%20Documents/b.pdf"></a>'
                                     '<a href="/sites/x/Shared%20Documents/c.pdf">unclosed'))

        texts = [link.text for link in walk(graph).unresolved_links]

        assert texts == ["x" * site_pages.MAX_LINK_TEXT_CHARS, "", "unclosed"]

    def test_the_kept_links_stop_at_the_cap_and_the_count_note_still_counts_all(self):
        graph = FakeGraph()
        graph.page("Home", html_part("".join(
            f'<a href="/sites/x/Shared%20Documents/m{n}.pdf">m{n}</a>' for n in range(3))))

        with patch.object(site_pages, "MAX_UNRESOLVED_LINKS", 2):
            result = walk(graph)

        assert [link.text for link in result.unresolved_links] == ["m0", "m1"]
        assert result.warnings == ["3 links could not be resolved to a file or a page"]

    def test_a_link_with_no_href_and_a_nested_anchor_do_not_break_the_walk(self):
        graph = FakeGraph()
        graph.page("Home", html_part('<a name="top">no href</a><a href="/sites/x/Shared%20Documents/a.pdf">one'
                                     '<a href="/sites/x/Shared%20Documents/b.pdf">two</a>'))

        assert [link.text for link in walk(graph).unresolved_links] == ["one", "two"]


def listing(graph, site=SITE, **settings):
    backend = SharepointGraphWrapper(site_url=site, token="graph-token", scopes=["Sites.Read.All"])
    with serving(graph):
        return site_pages.list_site_pages(backend.library_list_client, site, site_pages.read_settings(site, **settings))


class TestListSitePages:
    def test_a_folder_start_lists_the_pages_under_it_sorted_without_reading_a_page(self):
        graph = FakeGraph()
        for name in ("Policies/B", "Policies/A", "Other", "PoliciesArchive"):
            graph.page(name)

        result = listing(graph, start=f"{SITE}/SitePages/Policies/")

        assert [page.title for page in result.pages] == ["Policies/A", "Policies/B"]
        assert result.gaps == []
        assert result.pages[0].modified == "2026-01-01T00:00:00Z" and result.pages[0].page_id == "id-Policies-A"
        assert not [url for url in graph.urls if "/pages/id-" in url]

    def test_no_start_lists_every_page_and_the_limit_keeps_the_first_pages_the_walk_reads(self):
        graph = FakeGraph()
        for name in ("C", "A", "B"):
            graph.page(name)

        assert [page.title for page in listing(graph).pages] == ["A", "B", "C"]
        limited = listing(graph, limit=2)

        assert [page.title for page in limited.pages] == ["A", "B"]
        assert limited.gaps == []
        assert [page.title for page in walk(graph, limit=2).pages] == [page.title for page in limited.pages]

    @pytest.mark.parametrize("start, gap", [
        ("/sites/x/SitePages/Missing", "No site pages found under /sites/x/SitePages/Missing"),
        (None, "No site pages found on the site"),
    ])
    def test_a_folder_with_no_page_is_a_gap_so_no_stored_page_reads_as_removed(self, start, gap):
        graph = FakeGraph()
        if start:
            graph.page("Home")

        result = listing(graph, start=start)

        assert result.pages == [] and result.gaps == [gap]

    @pytest.mark.parametrize("answer", [
        Answer(403), Answer(500), {"value": [], "@odata.nextLink": "https://example.com/next"},
    ])
    def test_a_page_list_that_cannot_be_read_is_a_gap(self, answer):
        graph = FakeGraph()
        graph.routes[PAGE_LIST] = answer

        result = listing(graph)

        assert result.pages == [] and len(result.gaps) == 1
        assert result.gaps[0].startswith("Site pages could not be listed: ")
        assert "example.com" not in result.gaps[0]

    def test_a_tenant_root_site_is_a_gap(self):
        result = listing(FakeGraph(), site=HOST)

        assert result.gaps == [
            "Site pages could not be listed: the site URL must be https and include a site path"]

    def test_an_expired_sign_in_is_a_gap_with_its_reason(self):
        graph = FakeGraph()
        graph.routes[PAGE_LIST] = Answer(401)
        backend = SharepointGraphWrapper(site_url=SITE, token="graph-token", scopes=[],
                                         oauth_discovery_endpoint="https://login.microsoftonline.com/tenant/v2.0")
        with serving(graph), patch("elitea_sdk.runtime.utils.mcp_oauth.fetch_oauth_authorization_server_metadata",
                                   return_value=None):
            result = site_pages.list_site_pages(backend.library_list_client, SITE, site_pages.read_settings(SITE))

        assert result.gaps == ["Site pages could not be listed: the Microsoft sign-in has expired"]

    def test_a_page_list_longer_than_the_request_cap_is_a_gap(self):
        graph = FakeGraph()
        graph.page("Home")
        graph.routes[PAGE_LIST]["@odata.nextLink"] = PAGE_LIST

        with patch.object(site_pages, "MAX_PAGE_LIST_REQUESTS", 2):
            result = listing(graph)

        assert [page.title for page in result.pages] == ["Home"]
        assert result.gaps == ["The page list is longer than 2 requests; the rest was not read"]


class TestPartialPages:
    """A page whose links were not all followed, checked or read must not read as a page that dropped a link."""

    def test_a_page_with_a_link_past_the_per_page_cap_is_partial(self):
        graph = FakeGraph()
        graph.page("Home", text_part(*[f"/sites/x/Shared%20Documents/{n}.pdf" for n in range(4)]))
        graph.page("Quiet", text_part("/sites/x/Shared%20Documents/0.pdf"))
        for n in range(4):
            graph.item("docs", f"{n}.pdf", f"f{n}")

        with patch.object(site_pages, "MAX_LINKS_PER_PAGE", 3):
            result = walk(graph)

        assert result.partial_pages == {page_url("Home")}

    def test_two_pages_that_link_a_url_past_the_document_cap_are_both_partial(self):
        graph = FakeGraph()
        graph.page("Home", text_part("/sites/x/Shared%20Documents/0.pdf", "/sites/x/Shared%20Documents/1.pdf"))
        graph.page("Other", text_part("/sites/x/Shared%20Documents/1.pdf"))
        graph.page("Third", text_part("/sites/x/Shared%20Documents/0.pdf"))
        for n in range(2):
            graph.item("docs", f"{n}.pdf", f"f{n}")

        with patch.object(site_pages, "MAX_LINKED_DOCUMENTS", 1):
            result = walk(graph)

        assert result.partial_pages == {page_url("Home"), page_url("Other")}

    def test_two_pages_that_link_a_url_graph_cannot_check_are_both_partial(self):
        graph = FakeGraph()
        graph.page("Home", text_part("/sites/x/Shared%20Documents/a.pdf"))
        graph.page("Other", text_part("/sites/x/Shared%20Documents/a.pdf"))
        graph.page("Quiet")
        graph.routes[f"{GRAPH}/drives/docs/root:/a.pdf"] = Answer(500)

        result = walk(graph)

        assert result.partial_pages == {page_url("Home"), page_url("Other")}

    def test_a_page_that_links_a_page_past_the_page_limit_is_partial(self):
        graph = FakeGraph()
        graph.page("A", text_part(page_url("B")))
        graph.page("B")

        result = walk(graph, limit=1)

        assert [page.title for page in result.pages] == ["A"]
        assert result.partial_pages == {page_url("A")}

    def test_a_folder_start_page_that_links_a_page_outside_the_folder_is_not_partial(self):
        graph = FakeGraph()
        graph.page("Policies/One", text_part(page_url("Home"), "/sites/x/Shared%20Documents/a.pdf"))
        graph.page("Home")
        graph.item("docs", "a.pdf", "f1")

        result = walk(graph, start=f"{SITE}/SitePages/Policies/")

        assert [page.title for page in result.pages] == ["Policies/One"]
        assert result.partial_pages == set()

    def test_a_folder_start_page_that_links_a_page_in_the_folder_past_the_limit_is_partial(self):
        graph = FakeGraph()
        graph.page("Policies/A", text_part(page_url("Policies/B"), page_url("Home")))
        graph.page("Policies/B")
        graph.page("Home")

        result = walk(graph, start=f"{SITE}/SitePages/Policies/", limit=1)

        assert [page.title for page in result.pages] == ["Policies/A"]
        assert result.partial_pages == {page_url("Policies/A")}

    def test_a_page_that_links_a_page_that_cannot_be_read_is_partial(self):
        graph = FakeGraph()
        graph.page("A", text_part(page_url("B")))
        graph.page("B")
        graph.routes[f"{GRAPH}/sites/site-id/pages/id-B/microsoft.graph.sitePage"] = Answer(500)

        result = walk(graph)

        assert result.partial_pages == {page_url("A")}

    def test_a_link_to_an_unlisted_page_is_partial_only_when_the_page_list_was_cut(self):
        complete = FakeGraph()
        complete.page("Home", text_part("Late.aspx"))
        cut = FakeGraph()
        cut.page("Home", text_part("Late.aspx"))
        cut.routes[PAGE_LIST]["@odata.nextLink"] = PAGE_LIST

        with patch.object(site_pages, "MAX_PAGE_LIST_REQUESTS", 2):
            cut_result = walk(cut)
        complete_result = walk(complete)

        assert complete_result.partial_pages == set()
        assert cut_result.partial_pages == {page_url("Home")}

    def test_a_page_whose_links_all_resolve_is_not_partial(self):
        graph = FakeGraph()
        graph.page("Home", text_part(page_url("Other"), "/sites/x/Shared%20Documents/a.pdf",
                                     "/sites/x/Shared%20Documents/missing.pdf", "https://example.com/x.pdf"))
        graph.page("Other")
        graph.item("docs", "a.pdf", "f1")

        result = walk(graph)

        assert result.partial_pages == set() and result.complete is True
