"""get_site_pages and read_site_page: listing, state, rendering, labels and errors (#7752).

The Graph shapes below follow live responses from a test tenant (2026-12-18), with names and ids replaced.
"""
import html
import json

import pytest
from langchain_core.tools import ToolException

from elitea_sdk.tools.sharepoint import graph_retry
from elitea_sdk.tools.sharepoint.api_wrapper import SharepointApiWrapper
from elitea_sdk.tools.sharepoint.library_metadata import LibraryMetadataError
from elitea_sdk.tools.sharepoint.rest_wrapper import SharepointRestWrapper
from elitea_sdk.tools.sharepoint.site_page_model import (
    parse_collapsible_labels, parse_listed_page, parse_page, parse_page_state,
)
from elitea_sdk.tools.sharepoint.site_page_render import convert_web_part_html, render_page
from elitea_sdk.tools.sharepoint.site_page_tools import MAX_LIST_REQUESTS, SitePageReader

SITE = "https://tenant.sharepoint.com/sites/hr"
GRAPH = "https://graph.microsoft.com/v1.0"
LIBRARY_ID = "lib-1"
NEWS = "8c88f208-6c77-4bdb-86a0-0c47b4316588"
EVENTS = "20745d7d-8581-4a6c-bf26-68279bc123fc"
QUICK_LINKS = "c70391ea-0b10-4ee9-b2b4-006d3fcad0cd"
IMAGE = "d1d91016-032f-456d-98a4-721247c305e8"
PAGE_ID = "11111111-2222-3333-4444-555555555555"


def item(name, version="1.0", promoted=0, layout="Article", title=None, description="", link=None, item_id=None):
    fields = {"Title": title or name.removesuffix(".aspx"), "FileLeafRef": name, "PageLayoutType": layout,
              "PromotedState": float(promoted), "_UIVersionString": version, "Description": description}
    if link:
        fields["_OriginalSourceUrl"] = link
    return {"id": "7", "webUrl": f"{SITE}/SitePages/{name}", "createdDateTime": "2026-12-01T10:00:00Z",
            "lastModifiedDateTime": "2026-12-02T10:00:00Z",
            "createdBy": {"user": {"displayName": "Author One", "email": "author@tenant.test"}},
            "sharepointIds": {"listItemUniqueId": item_id or f"id-{name}"}, "fields": fields}


def text_part(part_id, inner):
    return {"@odata.type": "#microsoft.graph.textWebPart", "id": part_id, "innerHtml": inner}


def standard_part(part_id, type_id, title, processed=None, properties=None, container=None):
    part = {"@odata.type": "#microsoft.graph.standardWebPart", "id": part_id, "webPartType": type_id,
            "data": {"title": title, "serverProcessedContent": processed or {}, "properties": properties or {}}}
    if container:
        part["containerTextWebPartId"] = container
    return part


def site_page(sections, version="1.0", news=False, vertical=None, **extra):
    layout = {"horizontalSections": [
        {"id": str(i + 1), "columns": [{"id": "1", "webparts": parts}]} for i, parts in enumerate(sections)]}
    if vertical:
        layout["verticalSection"] = {"webparts": vertical}
    data = {"id": PAGE_ID, "name": "Handbook.aspx", "title": "Handbook", "webUrl": f"{SITE}/SitePages/Handbook.aspx",
            "promotionKind": "newsPost" if news else "page", "description": "What staff need to know",
            "lastModifiedDateTime": "2026-12-03T09:00:00Z",
            "lastModifiedBy": {"user": {"displayName": "Editor Two", "email": "editor@tenant.test"}},
            "publishingState": {"level": "draft" if version != "1.0" else "published", "versionId": version},
            "canvasLayout": layout}
    data.update(extra)
    return data


def canvas_content(*controls):
    """CanvasContent1 as SharePoint stores it: HTML whose controls carry data-sp-controldata JSON."""
    return "<div>" + "".join(
        f'<div data-sp-canvascontrol="" data-sp-controldata="{html.escape(json.dumps(c))}"></div>' for c in controls
    ) + "</div>"


def zone(control_id, label, expanded):
    return {"controlType": 4, "id": control_id, "zoneGroupMetadata": {"type": 1, "displayName": label,
                                                                       "isExpanded": expanded}}


class FakeClient:
    """A GraphListClient double: answers by URL suffix and records every call."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []
        self.wait = None

    def set_wait_budget(self, seconds):
        self.wait = seconds

    def site_id(self):
        return "site-1"

    def get_json(self, url, params=None):
        self.calls.append((url, params))
        for suffix, answer in self.routes.items():
            if url.split("?")[0].endswith(suffix):
                if isinstance(answer, Exception):
                    raise answer
                return answer(url, params) if callable(answer) else answer
        raise AssertionError(f"unexpected call {url}")


LISTS = {"value": [{"id": "docs", "list": {"template": "documentLibrary"}},
                   {"id": LIBRARY_ID, "list": {"template": "webPageLibrary"}}]}


def reader(routes, app_only=False):
    return SitePageReader(FakeClient({"/lists": LISTS, **routes}), SITE, app_only)


# --------------------------------------------------------------------------- #
#  State and listing entries                                                   #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("version, published, edits", [
    ("0.2", False, False), ("1.0", True, False), ("1.1", True, True), ("3.0", True, False)])
def test_state_comes_from_the_version_not_the_level(version, published, edits):
    state = parse_page_state(version)
    assert (state.published, state.unpublished_changes) == (published, edits)


def test_unreadable_version_has_no_state():
    assert parse_page_state("") is None and parse_page_state("draft") is None


def test_listing_entry_marks_news_news_links_and_pending_edits():
    news = parse_listed_page(item("Q4.aspx", promoted=2))
    repost = parse_listed_page(item("Link.aspx", promoted=2, layout="RepostPage", link="https://example.test/a"))
    edited = parse_listed_page(item("Policy.aspx", version="2.3")).as_dict()
    assert news.kind == "news" and repost.kind == "news link"
    assert repost.as_dict()["link"] == "https://example.test/a"
    assert edited["state"] == "published" and edited["has_unpublished_changes"] is True
    assert edited["author"] == "Author One" and "email" not in json.dumps(edited)


def test_templates_are_not_listed():
    template = item("Tpl.aspx")
    template["webUrl"] = f"{SITE}/SitePages/Templates/Tpl.aspx"
    assert parse_listed_page(template) is None


# --------------------------------------------------------------------------- #
#  Collapsible labels                                                          #
# --------------------------------------------------------------------------- #

def test_labels_are_read_from_stored_html_by_web_part_id():
    labels = parse_collapsible_labels(canvas_content(
        {"controlType": 4, "id": "p1"}, zone("p2", "FAQ", False), zone("p3", "Contacts", True)))
    assert labels == {"p2": ("FAQ", False), "p3": ("Contacts", True)}


@pytest.mark.parametrize("content", ['[{"id": "p2"}]', "<div>not a canvas</div>", None])
def test_unknown_canvas_formats_give_no_labels_rather_than_wrong_ones(content):
    assert parse_collapsible_labels(content) is None


def test_a_page_with_no_controls_has_no_labels_and_no_failure():
    assert parse_collapsible_labels("") == {}


# --------------------------------------------------------------------------- #
#  Text and tables                                                             #
# --------------------------------------------------------------------------- #

CONTACTS = ('<figure class="table"><table><tbody>'
            '<tr><td><strong>Office</strong></td><td><strong>Contact</strong></td><td><strong>Phone</strong></td></tr>'
            '<tr><td rowspan="2">Berlin</td><td>Anna</td><td>+49 1</td></tr>'
            '<tr><td>Jonas</td><td>+49 2</td></tr>'
            '<tr><td>Warsaw</td><td colspan="2">Mailbox a|b<br>(no phone)</td></tr>'
            '</tbody></table></figure>')


def test_table_spans_land_in_their_columns_and_pipes_are_escaped():
    markdown = convert_web_part_html(CONTACTS, f"{SITE}/SitePages/x.aspx")
    rows = [line for line in markdown.splitlines() if line.startswith("|")]
    assert rows[0] == "| **Office** | **Contact** | **Phone** |"
    assert rows[3] == "| Berlin | Jonas | +49 2 |"
    assert rows[4] == "| Warsaw | Mailbox a\\|b (no phone) |  |"


def test_hidden_text_is_dropped_and_links_and_images_are_absolute():
    markdown = convert_web_part_html(
        '<p>Visible <span style="display: none">secret</span><a href="/sites/hr/SitePages/B.aspx">B</a></p>'
        '<p><img src="/sites/hr/SiteAssets/chart.png" alt="Chart"></p>', f"{SITE}/SitePages/A.aspx")
    assert "secret" not in markdown
    assert "[B](https://tenant.sharepoint.com/sites/hr/SitePages/B.aspx)" in markdown
    assert "Image: Chart — https://tenant.sharepoint.com/sites/hr/SiteAssets/chart.png" in markdown
    assert "![" not in markdown


def test_a_nested_table_is_kept_as_html():
    markdown = convert_web_part_html('<table><tr><td><table><tr><td>inner</td></tr></table></td></tr></table>', SITE)
    assert "<table>" in markdown and "inner" in markdown


# --------------------------------------------------------------------------- #
#  Rendering a page                                                            #
# --------------------------------------------------------------------------- #

def test_page_renders_sections_labels_web_parts_and_footer_in_order():
    data = site_page([
        [text_part("p1", "<h2>Overview</h2><p>Always visible</p>")],
        [text_part("p2", "<p>Collapsed text</p>")],
        [standard_part("p3", NEWS, "News", {"links": [{"key": "baseUrl", "value": "/sites/hr"}]},
                       properties={"filterKQLQuery": "ContentType:Secret"}),
         standard_part("p4", EVENTS, "Events", {"searchablePlainTexts": [{"key": "title", "value": "Team calendar"}]},
                       properties={"selectedListId": "list-guid"}),
         standard_part("p5", QUICK_LINKS, "Quick links", {
             "searchablePlainTexts": [{"key": "title", "value": "Benefits and payroll"},
                                      {"key": "items[0].title", "value": "Benefits"}],
             "links": [{"key": "items[0].sourceItem.url", "value": "/sites/hr/SitePages/Benefits.aspx"}]})],
    ])
    markdown = render_page(parse_page(data, {"p2": ("FAQ", False)}))
    assert markdown.splitlines()[0] == "# Handbook"
    assert "Page · Published · Modified 2026-12-03 by Editor Two" in markdown
    assert markdown.index("Always visible") < markdown.index("## FAQ (collapsible, collapsed when the page opens)")
    assert markdown.index("## FAQ") < markdown.index("Collapsed text")
    assert "- [Benefits](https://tenant.sharepoint.com/sites/hr/SitePages/Benefits.aspx)" in markdown
    assert "**Benefits and payroll**\n- [Benefits]" in markdown
    assert markdown.count("Quick links") == 1  # only the footer note: the editor's heading replaces the type title
    footer = markdown[markdown.index("Not shown in full:"):]
    assert "- News: its items are picked when the page is viewed" in footer
    assert '- Events "Team calendar": its items are picked when the page is viewed' in footer
    assert "audience targeting isn't applied" in footer


def test_editor_only_properties_never_reach_the_output():
    data = site_page([[standard_part("p3", NEWS, "News", properties={"filterKQLQuery": "ContentType:Secret",
                                                                     "newsSiteList": [{"Url": "https://x/sites/m&a"}]}),
                       standard_part("p4", "custom-spfx", "Custom", {"searchablePlainTexts": [
                           {"key": "body", "value": "Shown"}]}, properties={"apiKey": "hidden-config"})]])
    markdown = render_page(parse_page(data, {}))
    assert "Secret" not in markdown and "m&a" not in markdown and "hidden-config" not in markdown
    assert "Shown" in markdown


def test_image_alt_text_and_caption_are_the_allowed_properties():
    data = site_page([[standard_part("p1", IMAGE, "Image", {"imageSources": [
        {"key": "imageSource", "value": "/sites/hr/SiteAssets/team.jpg"}]},
        properties={"altText": "The team", "captionText": "Offsite 2026", "siteId": "not-shown"})]])
    markdown = render_page(parse_page(data, {}))
    assert "Image: The team — https://tenant.sharepoint.com/sites/hr/SiteAssets/team.jpg" in markdown
    assert "Offsite 2026" in markdown and "not-shown" not in markdown


def test_inline_web_part_follows_its_text_web_part():
    data = site_page([[text_part("t1", "<p>Before</p>"), text_part("t2", "<p>After</p>"),
                       standard_part("img", "custom", "Inline", {"searchablePlainTexts": [
                           {"key": "caption", "value": "Inline caption"}]}, container="t1")]])
    markdown = render_page(parse_page(data, {}))
    assert markdown.index("Before") < markdown.index("Inline caption") < markdown.index("After")


def test_pending_edits_and_drafts_say_so_in_the_header():
    edited = render_page(parse_page(site_page([[text_part("p", "<p>x</p>")]], version="1.1"), {}))
    draft = render_page(parse_page(site_page([[text_part("p", "<p>x</p>")]], version="0.2", publishingState={
        "level": "checkout", "versionId": "0.2", "checkedOutBy": {"user": {"displayName": "Editor Two"}}}), {}))
    assert "Published; the text shown includes unpublished edits" in edited
    assert "Draft, never published · Checked out by Editor Two" in draft


def test_unread_labels_are_reported_not_guessed():
    markdown = render_page(parse_page(site_page([[text_part("p1", "<p>a</p>")], [text_part("p2", "<p>b</p>")]]),
                                      None))
    assert "Collapsible section labels couldn't be read." in markdown and "collapsible," not in markdown


# --------------------------------------------------------------------------- #
#  Listing through the Site Pages library                                      #
# --------------------------------------------------------------------------- #

def test_the_site_pages_library_is_found_on_a_later_page_of_lists():
    next_link = "https://graph.microsoft.com/v1.0/sites/site-1/lists?$skiptoken=2"
    first_page = {"value": [{"id": "docs", "list": {"template": "documentLibrary"}}], "@odata.nextLink": next_link}
    pages = SitePageReader(FakeClient({
        "/lists": lambda url, params: LISTS if url == next_link else first_page,
        "/items": {"value": [item("A.aspx")]}}), SITE, app_only=False)
    assert [entry["name"] for entry in pages.list_pages()["pages"]] == ["A.aspx"]
    assert pages.client.calls[0][1]["$top"] == 200 and pages.client.calls[1] == (next_link, None)


def test_short_pages_of_lists_are_followed_until_the_library_is_found():
    base = "https://graph.microsoft.com/v1.0/sites/site-1/lists"

    def lists_page(url, params):
        page = int(url.split("$skiptoken=")[1]) if "$skiptoken=" in url else 0
        if page == 15:
            return LISTS
        return {"value": [{"id": f"l{page}-{i}", "list": {"template": "genericList"}} for i in range(20)],
                "@odata.nextLink": f"{base}?$skiptoken={page + 1}"}

    pages = SitePageReader(FakeClient({"/lists": lists_page, "/items": {"value": [item("A.aspx")]}}), SITE, False)
    assert [entry["name"] for entry in pages.list_pages()["pages"]] == ["A.aspx"]


def test_the_library_search_stops_after_the_list_cap():
    endless = {"value": [{"id": "x", "list": {"template": "genericList"}}] * 200,
               "@odata.nextLink": "https://graph.microsoft.com/v1.0/sites/site-1/lists?$skiptoken=n"}
    pages = SitePageReader(FakeClient({"/lists": endless}), SITE, app_only=False)
    with pytest.raises(ToolException, match="no Site Pages library"):
        pages.list_pages()
    assert len(pages.client.calls) == 11


def test_a_site_without_a_site_pages_library_says_so():
    lists = {"value": [{"id": "docs", "list": {"template": "documentLibrary"}},
                       {"list": {"template": "webPageLibrary"}}]}
    with pytest.raises(ToolException, match="no Site Pages library"):
        SitePageReader(FakeClient({"/lists": lists}), SITE, app_only=False).list_pages()


def test_listing_reads_the_library_items_newest_first_with_the_system_list_lookup():
    pages = reader({"/items": {"value": [item("A.aspx")]}})
    result = pages.list_pages()
    lists_call, items_call = pages.client.calls
    assert lists_call[1] == {"$select": "id,name,list,system", "$top": 200}
    assert items_call[0].endswith(f"/lists/{LIBRARY_ID}/items")
    assert items_call[1]["$orderby"] == "fields/Modified desc"
    assert result == {"pages": [parse_listed_page(item("A.aspx")).as_dict()], "more": False}


def test_news_includes_news_links_and_drafts_need_asking():
    rows = [item("Page.aspx"), item("Q4.aspx", promoted=2), item("Link.aspx", promoted=2, layout="RepostPage"),
            item("Draft.aspx", version="0.1", promoted=1)]
    news = reader({"/items": {"value": rows}}).list_pages(news_only=True)
    with_drafts = reader({"/items": {"value": rows}}).list_pages(news_only=True, include_drafts=True)
    assert [p["name"] for p in news["pages"]] == ["Q4.aspx", "Link.aspx"]
    assert [p["name"] for p in with_drafts["pages"]] == ["Q4.aspx", "Link.aspx", "Draft.aspx"]


def test_title_filter_matches_title_or_file_name_case_insensitively():
    rows = [item("Travel-Policy.aspx", title="Travel"), item("Other.aspx", title="Expense POLICY")]
    result = reader({"/items": {"value": rows}}).list_pages(title_contains="policy")
    assert [p["name"] for p in result["pages"]] == ["Travel-Policy.aspx", "Other.aspx"]


def test_limit_sets_more_when_another_page_matches():
    result = reader({"/items": {"value": [item(f"P{i}.aspx") for i in range(3)]}}).list_pages(limit=2)
    assert len(result["pages"]) == 2 and result["more"] is True


def test_paging_stops_at_the_request_cap_and_says_how_far_it_read():
    def page_of_items(url, params):
        return {"value": [item("Page.aspx")], "@odata.nextLink": f"{GRAPH}/sites/site-1/lists/{LIBRARY_ID}/items?p=2"}
    pages = reader({"/items": page_of_items})
    result = pages.list_pages(news_only=True)
    assert len([c for c in pages.client.calls if c[0].split("?")[0].endswith("/items")]) == MAX_LIST_REQUESTS
    assert result["more"] is True and result["pages"] == []
    assert result["notes"] == [f"Scanned the {MAX_LIST_REQUESTS} most recently modified pages; "
                               "older pages may also match."]


def test_app_only_asked_for_drafts_explains_why_none_come_back():
    result = reader({"/items": {"value": [item("A.aspx")]}}, app_only=True).list_pages(include_drafts=True)
    assert result["notes"] == ["App-only sees published pages only; drafts need a delegated sign-in."]


def test_each_tool_call_starts_a_throttling_budget():
    pages = reader({"/items": {"value": []}})
    pages.list_pages()
    assert pages.client.wait == 20.0


# --------------------------------------------------------------------------- #
#  Reading a page                                                              #
# --------------------------------------------------------------------------- #

def page_routes(data=None, labels_content=""):
    return {f"/pages/{PAGE_ID}/microsoft.graph.sitePage": data or site_page([[text_part("p1", "<p>Body</p>")]]),
            f"/items/{PAGE_ID}": {"fields": {"CanvasContent1": labels_content}}}


def test_read_by_id_joins_labels_and_reads_the_page_once():
    pages = reader(page_routes(site_page([[text_part("p1", "<p>Body</p>")]]),
                               canvas_content(zone("p1", "FAQ", True))))
    name, markdown = pages.read_page(PAGE_ID)
    assert name == "Handbook.aspx"
    assert "## FAQ (collapsible, expanded when the page opens)" in markdown
    assert pages.client.calls[0] == (f"{GRAPH}/sites/site-1/pages/{PAGE_ID}/microsoft.graph.sitePage",
                                     {"$expand": "canvasLayout"})


def test_read_by_name_escapes_the_quote_in_the_filter():
    routes = {**page_routes(), "/pages/microsoft.graph.sitePage": {"value": [{"id": PAGE_ID}]}}
    pages = reader(routes)
    pages.read_page("O'Brien")
    assert pages.client.calls[0][1]["$filter"] == "name eq 'O''Brien.aspx'"


@pytest.mark.parametrize("url", ["https://other.sharepoint.com/sites/hr/SitePages/A.aspx",
                                 f"{SITE}-archive/SitePages/A.aspx", "/sites/finance/SitePages/A.aspx"])
def test_a_url_on_another_site_is_refused_not_resolved_by_name(url):
    pages = reader({})
    with pytest.raises(ToolException, match="another site"):
        pages.read_page(url)
    assert pages.client.calls == []


def test_several_pages_with_one_name_are_listed_by_id():
    routes = {"/pages/microsoft.graph.sitePage": {"value": [
        {"id": "a", "webUrl": f"{SITE}/SitePages/One/FAQ.aspx"}, {"id": "b", "webUrl": f"{SITE}/SitePages/Two/FAQ.aspx"}]}}
    with pytest.raises(ToolException, match="Several pages are named 'FAQ.aspx'.*a: .*b: "):
        reader(routes).read_page("FAQ.aspx")


def test_a_news_link_is_read_from_its_library_item():
    routes = {f"/pages/{PAGE_ID}/microsoft.graph.sitePage": LibraryMetadataError("gone", 404),
              f"/items/{PAGE_ID}": item("Link.aspx", promoted=2, layout="RepostPage", item_id=PAGE_ID,
                                        description="Partner news", link="https://example.test/article")}
    _, markdown = reader(routes).read_page(PAGE_ID)
    assert markdown.startswith("# Link\nNews link · Published")
    assert "Links to: https://example.test/article" in markdown


def test_app_only_refused_on_a_page_hints_it_may_be_unpublished():
    routes = {f"/pages/{PAGE_ID}/microsoft.graph.sitePage": LibraryMetadataError("no", 403)}
    with pytest.raises(ToolException, match="Sites.Read.All.*may be unpublished"):
        reader(routes, app_only=True).read_page(PAGE_ID)


NO_LIBRARY = {"value": [{"id": "docs", "list": {"template": "documentLibrary"}}]}


def test_a_missing_library_leaves_the_page_readable_without_labels():
    routes = {"/lists": NO_LIBRARY, **page_routes()}
    _, markdown = SitePageReader(FakeClient(routes), SITE, app_only=False).read_page(PAGE_ID)
    assert "Body" in markdown and "labels couldn't be read" in markdown


def test_a_missing_page_on_a_site_without_a_library_says_the_page_is_missing():
    routes = {"/lists": NO_LIBRARY, f"/pages/{PAGE_ID}/microsoft.graph.sitePage": LibraryMetadataError("gone", 404)}
    toolkit = SharepointApiWrapper.model_construct()
    toolkit._page_reader = SitePageReader(FakeClient(routes), SITE, app_only=False)
    with pytest.raises(ToolException, match="No such site or page"):
        toolkit.read_site_page(PAGE_ID)


def test_failed_label_call_still_returns_the_text():
    routes = {**page_routes(), f"/items/{PAGE_ID}": LibraryMetadataError("no", 403)}
    _, markdown = reader(routes).read_page(PAGE_ID)
    assert "Body" in markdown and "labels couldn't be read" in markdown


# --------------------------------------------------------------------------- #
#  Toolkit wiring and shared pieces                                            #
# --------------------------------------------------------------------------- #

def test_both_tools_are_registered_as_read_tools():
    tools = {t["name"]: t for t in SharepointApiWrapper.model_construct().get_available_tools()}
    assert tools["get_site_pages"]["group"] == "read" and tools["read_site_page"]["group"] == "read"


def test_throttling_past_the_budget_gets_its_own_message():
    toolkit = SharepointApiWrapper.model_construct(site_url=SITE)
    toolkit._page_reader = reader({"/items": LibraryMetadataError("x", 429, retry_after=30)})
    with pytest.raises(ToolException, match=r"throttling requests \(HTTP 429\); try again in 30 seconds"):
        toolkit.get_site_pages()


def test_a_long_page_is_read_in_line_slices():
    toolkit = SharepointApiWrapper.model_construct(site_url=SITE)
    body = "".join(f"<p>Chapter {i}</p>" for i in range(1, 16))
    toolkit._page_reader = reader(page_routes(site_page([[text_part("p1", body)]])))
    sliced = toolkit.read_site_page(PAGE_ID, start_line=1, end_line=3)
    assert "Chapter 15" not in json.dumps(sliced) and "Handbook" in json.dumps(sliced)


def test_a_bearer_only_sign_in_is_told_pages_need_graph():
    toolkit = SharepointApiWrapper.model_construct(site_url=SITE)
    toolkit._backend = SharepointRestWrapper.__new__(SharepointRestWrapper)
    toolkit._backend._client_id = None
    toolkit._backend._client_secret = None
    with pytest.raises(ToolException, match="Site pages need a Microsoft Graph sign-in"):
        toolkit.get_site_pages()


def test_retry_stops_when_the_wait_budget_would_be_exceeded():
    class Throttled:
        status_code = 429
        headers = {"Retry-After": "15"}

        def close(self):
            pass

    sleeps = []
    resp = graph_retry.send_with_retry(lambda: Throttled(), sleeps.append, max_total_wait=20)
    assert resp.status_code == 429 and sleeps == [15.0]


def test_graph_refusals_carry_their_status():
    from elitea_sdk.tools.sharepoint.library_metadata import GraphListClient

    class Forbidden:
        status_code = 403
        headers = {}

    with pytest.raises(LibraryMetadataError) as caught:
        GraphListClient(SITE, get_token=lambda: "t")._raise_for_status(Forbidden())
    assert caught.value.status == 403


def test_an_expired_sign_in_during_the_label_call_still_asks_to_sign_in():
    from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired
    routes = {**page_routes(), f"/items/{PAGE_ID}": McpAuthorizationRequired("sign in", server_url=SITE)}
    with pytest.raises(McpAuthorizationRequired):
        reader(routes).read_page(PAGE_ID)


def test_hero_tiles_show_each_link_once_and_skip_link_preview_images():
    data = site_page([[standard_part("h", "c4bd7b2f-7b6e-4599-8485-16504575f590", "Hero", {
        "searchablePlainTexts": [{"key": "content[0].title", "value": "Welcome"},
                                 {"key": "content[0].alternateText", "value": "A team meeting"}],
        "links": [{"key": "content[0].link", "value": "https://example.test/welcome"},
                  {"key": "content[0].callToActionLink", "value": "https://example.test/welcome"}],
        "imageSources": [{"key": "content[0].image.url", "value": "/sites/hr/SiteAssets/tile.jpg"},
                         {"key": "content[0].previewImage.url", "value": "https://example.test/welcome"}]})]])
    markdown = render_page(parse_page(data, {}))
    assert "- [Welcome](https://example.test/welcome)\n" in markdown
    assert "- Image: A team meeting — https://tenant.sharepoint.com/sites/hr/SiteAssets/tile.jpg" in markdown
    assert markdown.count("example.test/welcome") == 1


def test_markdown_web_part_is_shown_once_without_its_searchable_source():
    markdown_source = "# Release handbook\nSee the %5B;team wiki%5D;(https://example.com/wiki) for more detail."
    data = site_page([[standard_part("md", "1ef5ed11-ce7b-44be-bc5e-4abd55101d16", "Markdown", {
        "htmlStrings": [{"key": "html", "value": '<h1>Release handbook</h1><p>See the <a href="https://example.com/wiki">'
                                                  'team wiki</a> for more detail.</p>'}],
        "searchablePlainTexts": [{"key": "markdown", "value": markdown_source}]})]])
    markdown = render_page(parse_page(data, {}))
    assert markdown.count("Release handbook") == 1
    assert "[team wiki](https://example.com/wiki)" in markdown
    assert "%5B;" not in markdown and "- #" not in markdown


CODE_SNIPPET = "7b317bca-c919-4982-af2f-8399173e5a1e"
EDITOR_MARKUP = ('<div class="editor"><pre>xxxxxxxxxx</pre></div><div>1</div><div>10</div><div>1</div>'
                 '<pre>// Release checklist runner</pre><div>2</div><pre>const steps = [</pre>')


def code_snippet_page(source):
    return site_page([[standard_part("cs", CODE_SNIPPET, "Code snippet", {
        "htmlStrings": [{"key": "html", "value": EDITOR_MARKUP}],
        "searchablePlainTexts": [{"key": "code", "value": source}]})]])


def test_code_snippet_is_shown_once_as_one_fenced_block_without_editor_markup():
    source = "// Release checklist runner\nconst steps = %5B;\n\u00a0\u00a0{ name: \"qa\" },\n\u200b\n%5D;;"
    markdown = render_page(parse_page(code_snippet_page(source), {}))
    assert ('**Code snippet**\n```\n// Release checklist runner\nconst steps = [\n  { name: "qa" },\n\n];\n```'
            in markdown)
    assert markdown.count("Release checklist runner") == 1 and markdown.count("```") == 2
    assert "xxxxxxxxxx" not in markdown and "%5B;" not in markdown and "- //" not in markdown
    assert "\u200b" not in markdown and "\u00a0" not in markdown


def test_code_snippet_keeps_the_indent_of_its_first_line():
    markdown = render_page(parse_page(code_snippet_page("\n  indented()\n"), {}))
    assert "```\n  indented()\n```" in markdown


def test_code_snippet_fence_is_longer_than_any_backticks_in_the_code():
    markdown = render_page(parse_page(code_snippet_page("```js\nrun()\n```"), {}))
    assert "````\n```js\nrun()\n```\n````" in markdown


def test_code_snippet_holding_only_blank_characters_is_not_shown():
    markdown = render_page(parse_page(code_snippet_page("\u200b\n\u00a0"), {}))
    assert "```" not in markdown and "xxxxxxxxxx" not in markdown


def test_other_web_part_keeps_its_own_text_next_to_its_html():
    data = site_page([[standard_part("c", "custom-spfx", "Custom", {
        "htmlStrings": [{"key": "body", "value": "<p>Intro</p>"}],
        "searchablePlainTexts": [{"key": "footer", "value": "Contact HR before 1 May"}]})]])
    markdown = render_page(parse_page(data, {}))
    assert "Intro" in markdown and "Contact HR before 1 May" in markdown


def test_web_part_heading_has_its_percent_escapes_decoded():
    data = site_page([[standard_part("p", "custom", "Custom", {"searchablePlainTexts": [
        {"key": "title", "value": "%5B;HR%5D; Useful links"}, {"key": "body", "value": "Body"}]})]])
    markdown = render_page(parse_page(data, {}))
    assert "**[HR] Useful links**" in markdown and "%5B;" not in markdown


def test_item_text_next_to_item_html_is_kept():
    data = site_page([[standard_part("c", "custom", "Cards", {
        "searchablePlainTexts": [{"key": "items[0].title", "value": "Card title"}],
        "htmlStrings": [{"key": "items[0].description", "value": "<p>Card body</p>"}]})]])
    markdown = render_page(parse_page(data, {}))
    assert "Card title" in markdown and "Card body" in markdown


def test_percent_escapes_in_web_part_text_are_decoded():
    data = site_page([[standard_part("p", "custom", "Custom", {"searchablePlainTexts": [
        {"key": "body", "value": "Link %5B;wiki%5D;(https://example.com) and 100% sure"}]})]])
    markdown = render_page(parse_page(data, {}))
    assert "Link [wiki](https://example.com) and 100% sure" in markdown


def test_sections_holding_only_footer_web_parts_add_no_rule():
    data = site_page([[text_part("p1", "<p>Body</p>")], [standard_part("n", NEWS, "News")],
                      [text_part("p2", "<p>Tail</p>")]])
    body = render_page(parse_page(data, {})).split("Not shown in full:")[0]
    assert body.count("---") == 2  # one between the two text sections, one before the footer


def test_the_page_description_is_not_repeated_above_the_body():
    markdown = render_page(parse_page(site_page([[text_part("p1", "<p>Body</p>")]]), {}))
    assert "What staff need to know" not in markdown


def test_app_only_name_lookup_miss_says_drafts_are_not_visible():
    routes = {"/pages/microsoft.graph.sitePage": {"value": []}}
    with pytest.raises(ToolException, match="App-only reads published pages only"):
        reader(routes, app_only=True).read_page("Draft.aspx")


# --------------------------------------------------------------------------- #
#  Review round 1                                                              #
# --------------------------------------------------------------------------- #

def test_a_url_in_a_subsite_is_not_answered_with_the_parent_page_of_the_same_name():
    routes = {"/pages/microsoft.graph.sitePage": {"value": [{"id": PAGE_ID, "webUrl": f"{SITE}/SitePages/Home.aspx"}]}}
    with pytest.raises(ToolException, match="No page at /sites/hr/sub/SitePages/Home.aspx"):
        reader(routes).read_page(f"{SITE}/sub/SitePages/Home.aspx")


def test_a_url_reads_the_page_whose_path_matches_exactly():
    routes = {**page_routes(), "/pages/microsoft.graph.sitePage": {"value": [
        {"id": "other", "webUrl": f"{SITE}/SitePages/Old/Handbook.aspx"},
        {"id": PAGE_ID, "webUrl": f"{SITE}/SitePages/Handbook.aspx"}]}}
    name, _ = reader(routes).read_page("/sites/hr/SitePages/Handbook.aspx#benefits")
    assert name == "Handbook.aspx"


def test_draft_news_is_news():
    assert parse_listed_page(item("Draft.aspx", version="0.1", promoted=1)).kind == "news"


@pytest.mark.parametrize("name", ["http-status-codes.aspx", "https-migration"])
def test_names_starting_with_http_are_names_not_urls(name):
    routes = {**page_routes(), "/pages/microsoft.graph.sitePage": {"value": [{"id": PAGE_ID}]}}
    pages = reader(routes)
    pages.read_page(name)
    assert pages.client.calls[0][1]["$filter"].startswith(f"name eq '{name}")


def test_an_upper_case_scheme_on_another_host_is_refused():
    pages = reader({})
    with pytest.raises(ToolException, match="another site"):
        pages.read_page("HTTPS://other.sharepoint.com/sites/hr/SitePages/A.aspx")
    assert pages.client.calls == []


def test_absurd_spans_are_not_expanded():
    import time
    started = time.perf_counter()
    markdown = convert_web_part_html('<table><tr><td colspan="1000000">wide</td></tr><tr><td rowspan="99999">tall</td>'
                                '</tr></table>', SITE)
    assert time.perf_counter() - started < 2 and "wide" in markdown and "tall" in markdown
    assert len(markdown) < 20_000  # the clamped 1,000 columns at most


def test_every_nested_table_comes_back_once():
    nested = "".join(f"<table><tr><td><table><tr><td>inner{i}</td></tr></table></td></tr></table>" for i in range(12))
    markdown = convert_web_part_html(nested, SITE)
    assert all(markdown.count(f"inner{i}<") == 1 for i in range(12))


class _Throttled:
    status_code = 429
    headers = {"Retry-After": "19"}

    def close(self):
        pass


def test_the_throttling_budget_covers_every_request_of_one_tool_call():
    from elitea_sdk.tools.sharepoint.library_metadata import GraphListClient

    class Session:
        def get(self, *args, **kwargs):
            return _Throttled()

    slept = []
    client = GraphListClient(SITE, get_token=lambda: "t", session=Session(), sleep=slept.append)
    client.set_wait_budget(20.0)
    for _ in range(3):
        with pytest.raises(LibraryMetadataError) as caught:
            client.get_json(f"{GRAPH}/sites/x")
        assert caught.value.status == 429
    assert sum(slept) <= 20.0
    client.set_wait_budget(20.0)
    with pytest.raises(LibraryMetadataError):
        client.get_json(f"{GRAPH}/sites/x")
    assert sum(slept) <= 40.0 and slept[-1] == 19.0



# --------------------------------------------------------------------------- #
#  Review round 2                                                              #
# --------------------------------------------------------------------------- #

def test_a_long_merged_cell_is_not_copied_into_every_row():
    import time
    long_cell = "x" * 10_000
    html_table = f'<table><tr><td rowspan="5000">{long_cell}</td><td>a</td></tr>' + "<tr><td>b</td></tr>" * 10 + "</table>"
    started = time.perf_counter()
    markdown = convert_web_part_html(html_table, SITE)
    # repeated only into the 10 rows that exist, never into the 4,989 the span declares
    assert time.perf_counter() - started < 2 and markdown.count(long_cell) == 11


def test_a_stray_cell_outside_a_table_keeps_no_span():
    markdown = convert_web_part_html('<p>intro</p><tr><td colspan="20000000">x</td></tr>', SITE)
    assert len(markdown) < 100


def test_page_text_that_looks_like_a_marker_is_left_alone():
    text = "ELITEATABLEx0x and ELITEA-NESTED-TABLE-0-END"
    assert text in convert_web_part_html(f"<p>{text}</p>", SITE)


@pytest.mark.parametrize("reference", ["contoso.sharepoint.com/sites/OTHER/SitePages/Home.aspx",
                                       "https://other.sharepoint.com/sites/hr/SitePages/Home.aspx"])
def test_a_reference_to_another_host_without_a_scheme_is_refused(reference):
    pages = reader({})
    with pytest.raises(ToolException, match="another site"):
        pages.read_page(reference)
    assert pages.client.calls == []


def test_a_site_relative_path_resolves_on_this_site_only():
    routes = {**page_routes(), "/pages/microsoft.graph.sitePage": {"value": [
        {"id": PAGE_ID, "webUrl": f"{SITE}/SitePages/Handbook.aspx"}]}}
    assert reader(routes).read_page("SitePages/Handbook.aspx")[0] == "Handbook.aspx"
    with pytest.raises(ToolException, match="No page at /sites/hr/sites/OTHER/SitePages/Handbook.aspx"):
        reader(routes).read_page("sites/OTHER/SitePages/Handbook.aspx")


def test_a_path_without_the_extension_still_matches_the_page():
    routes = {**page_routes(), "/pages/microsoft.graph.sitePage": {"value": [
        {"id": PAGE_ID, "webUrl": f"{SITE}/SitePages/Handbook.aspx"}]}}
    assert reader(routes).read_page("/sites/hr/SitePages/Handbook")[0] == "Handbook.aspx"



def test_filler_cells_under_a_tall_span_count_towards_the_budget():
    # 99 declared columns, then one cell spanning 300 rows: about 30,000 laid-out cells, over the budget,
    # though only 399 are declared. Sized so that a missing guard fails the test without exhausting memory.
    rows = "<tr></tr>" * 299
    html_table = f'<table><tr><td colspan="99"></td><td rowspan="300">x</td></tr>{rows}</table>'
    markdown = convert_web_part_html(html_table, SITE)
    assert "x" in markdown and markdown.count("|") < 1_000


def test_an_ordinary_table_with_spans_is_still_expanded():
    body = "".join(f"<tr><td>r{i}</td><td>v{i}</td></tr>" for i in range(1, 1000))
    markdown = convert_web_part_html(f'<table><tr><td rowspan="1000">Group</td><td>v0</td></tr>{body}</table>', SITE)
    assert markdown.count("| Group |") == 1000



# --------------------------------------------------------------------------- #
#  Review round 4                                                              #
# --------------------------------------------------------------------------- #

def test_a_merged_cell_full_of_markup_is_repeated_as_text_not_copied():
    import time
    cell = "<br>" * 5000 + "<p>&nbsp;</p>" * 2000 + "<strong>Berlin</strong>"
    rows = "".join(f"<tr><td>r{i}</td></tr>" for i in range(1, 200))
    started = time.perf_counter()
    markdown = convert_web_part_html(f'<table><tr><td rowspan="200">{cell}</td><td>r0</td></tr>{rows}</table>', SITE)
    assert time.perf_counter() - started < 3
    assert markdown.count("Berlin") == 200 and len(markdown) < 20_000


def test_many_tables_share_one_budget():
    from elitea_sdk.tools.sharepoint.site_page_render import MAX_EXPANDED_CELLS
    rows = "<tr><td>v</td></tr>" * 99
    table = f'<table><tr><td rowspan="100">Group</td><td>v</td></tr>{rows}</table>'
    fitting = MAX_EXPANDED_CELLS // 99  # each table adds 99 repeated cells
    markdown = convert_web_part_html(table * (fitting + 5), SITE)
    # the fitting tables repeat Group down 100 rows; the 5 past the budget show it once, unexpanded
    assert markdown.count("| Group |") == fitting * 100 + 5


def test_web_parts_of_one_page_share_one_budget():
    from elitea_sdk.tools.sharepoint.site_page_render import MAX_EXPANDED_CELLS
    span = MAX_EXPANDED_CELLS // 2 + 2  # each table adds just over half the budget
    rows = "<tr><td>v</td></tr>" * (span - 1)
    table = f'<table><tr><td rowspan="{span}">Group</td><td>v</td></tr>{rows}</table>'
    markdown = render_page(parse_page(site_page([[text_part("a", table)], [text_part("b", table)]]), {}))
    assert markdown.count("| Group |") == span + 1  # the first expands, the second shows Group once


def test_repeated_text_counts_towards_the_budget():
    long_cell = "y" * 10_000
    rows = "<tr><td>v</td></tr>" * 149
    markdown = convert_web_part_html(f'<table><tr><td rowspan="150">{long_cell}</td><td>v</td></tr>{rows}</table>', SITE)
    assert markdown.count(long_cell) == 1  # 1.5M characters of repeats would pass the budget, so no expansion



# --------------------------------------------------------------------------- #
#  Review round 5                                                              #
# --------------------------------------------------------------------------- #

def test_skipped_pending_columns_do_not_make_planning_quadratic():
    import time
    table = ("<table><tr>" + '<td><td colspan=999 rowspan=60000>' * 5 + "<td colspan=1000>" * 5
             + "<td rowspan=60000><tr>" + "<td colspan=1000>" * 5 + "<tr></table>")
    started = time.perf_counter()
    convert_web_part_html(table * 40, SITE)
    assert time.perf_counter() - started < 3


def test_tables_that_fail_their_plan_still_spend_planning_work():
    import time
    table = "<table><tr><td colspan=1000 rowspan=60000>" + "<tr>" * 21 + "</table>"
    started = time.perf_counter()
    convert_web_part_html(table * 2_000, SITE)  # measured 0.96 s; without the allowance each table plans 20,000 steps
    assert time.perf_counter() - started < 4


def test_only_added_cells_count_so_big_plain_tables_leave_span_tables_expanded():
    plain = "<table>" + "<tr>" + "<td>c</td>" * 10 + "</tr>" * 1 + ("<tr>" + "<td>c</td>" * 10 + "</tr>") * 2_000 + "</table>"
    spanned = '<table><tr><td colspan="10">Q3 Report</td></tr>' + ("<tr>" + "<td>n</td>" * 10 + "</tr>") * 2_000 + "</table>"
    markdown = convert_web_part_html(plain + spanned, SITE)
    assert "| Q3 Report |  |  |  |  |  |  |  |  |  |" in markdown



def test_a_wide_merged_cell_pays_planning_steps_for_its_fillers():
    from bs4 import BeautifulSoup
    from elitea_sdk.tools.sharepoint.site_page_render import MAX_LAYOUT_STEPS, ExpansionBudget, _plan_span_expansion
    table = BeautifulSoup("<table><tr>" + "<td rowspan=2 colspan=1000>" * 21 + "</table>", "lxml").table
    budget = ExpansionBudget()
    assert _plan_span_expansion(table, budget) is None
    assert MAX_LAYOUT_STEPS - budget.steps >= 20_000
