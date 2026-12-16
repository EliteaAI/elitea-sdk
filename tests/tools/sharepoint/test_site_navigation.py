"""The sections the site navigation gives, and the token its read uses."""
import json
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
import requests

from elitea_sdk.configurations.sharepoint import SharepointConfiguration
from elitea_sdk.tools.sharepoint import site_navigation
from elitea_sdk.tools.sharepoint.graph_wrapper import SharepointGraphWrapper
from tests.tools.sharepoint.helpers import SITE

MENU_URL = f"{SITE}/_api/navigation/MenuState"
ENDPOINT = "https://login.microsoftonline.com/tenant/oauth2/v2.0/token"


def node(title, url="", *children):
    return {"Title": title, "SimpleUrl": url, "Nodes": list(children)}


MENU = {"Nodes": [
    node("Policies", "http://linkless.header/",
         node("Travel — Reise", "/sites/x/SitePages/Travel%20Rules.aspx"),
         node("Forms", "/sites/x/Shared%20Documents/Form.pdf"),
         node("Elsewhere", "https://example.com/SitePages/A.aspx")),
    node("Duplicate", "/sites/x/sitepages/travel rules.aspx?web=1"),
    node("  ", "/sites/x/SitePages/Untitled.aspx"),
    node(None, "", node("Under no title", "https://tenant.sharepoint.com/sites/x/SitePages/Deep.aspx")),
]}


def answer(status=200, body=MENU):
    resp = MagicMock(status_code=status, headers={})
    text = body if isinstance(body, str) else json.dumps(body)
    resp.iter_content.return_value = [text.encode()]
    return resp


@contextmanager
def sharepoint(*answers):
    with patch("requests.get", side_effect=list(answers)) as get, \
            patch("elitea_sdk.tools.sharepoint.graph_retry.time.sleep"):
        yield get


def read(*answers, site=SITE, enabled=True, token="sp-token"):
    get_token = MagicMock(return_value=token)
    with sharepoint(*answers) as get:
        navigation = site_navigation.read_navigation(site, enabled, get_token)
    return navigation, get, get_token


class TestSections:
    def test_a_node_gives_its_page_the_titles_from_the_top(self):
        navigation, get, _ = read(answer())

        assert navigation.readable
        assert navigation.first_section([f"{SITE}/SitePages/Travel Rules.aspx"]) == (
            "Policies / Travel — Reise", "Travel — Reise")
        assert navigation.first_section([f"{SITE}/SitePages/Deep.aspx"]) == ("Under no title", "Under no title")
        assert get.call_args.args == (MENU_URL,)

    def test_a_node_that_links_a_document_gives_the_document_its_section(self):
        navigation, _, _ = read(answer())
        find_item = MagicMock(return_value={"id": "form"})

        found, unchecked = navigation.document_sections(find_item)

        assert found == {"form": ("Policies / Forms", "Forms")} and unchecked == 0
        find_item.assert_called_once_with(f"{SITE.rsplit('/sites', 1)[0]}/sites/x/Shared%20Documents/Form.pdf")

    @pytest.mark.parametrize("find_item, unchecked", [
        (MagicMock(return_value=None), 0), (MagicMock(return_value={"id": 5}), 0),
        (MagicMock(side_effect=requests.HTTPError("HTTP 503")), 1),
    ])
    def test_a_document_link_with_no_item_gives_no_section(self, find_item, unchecked):
        navigation, _, _ = read(answer())

        assert navigation.document_sections(find_item) == ({}, unchecked)

    def test_viewer_links_give_each_document_the_section_of_its_node(self):
        viewer = "/sites/x/_layouts/15/Doc.aspx"
        travel = f"{viewer}?sourcedoc=%7B11111111-1111-1111-1111-111111111111%7D&action=default"
        leave = f"{viewer}?SourceDoc=%7B22222222-2222-2222-2222-222222222222%7D"
        again = f"{viewer}?sourcedoc=%7B11111111-1111-1111-1111-111111111111%7D&action=edit"
        library = "/sites/x/Shared%20Documents/Forms/AllItems.aspx"
        pay = f"{library}?ID=%2Fsites%2Fx%2FShared%20Documents%2FPay.pdf&parent=%2Fsites%2Fx"
        tax = f"{library}?id=%2Fsites%2Fx%2FShared%20Documents%2FTax.pdf"
        menu = {"Nodes": [node("Travel", travel), node("Leave", leave), node("Again", again),
                          node("Pay", pay), node("Tax", tax)]}
        items = {f"https://tenant.sharepoint.com{link}": {"id": item_id}
                 for link, item_id in ((travel, "travel"), (leave, "leave"), (pay, "pay"), (tax, "tax"))}
        navigation, _, _ = read(answer(body=menu))
        find_item = MagicMock(side_effect=items.get)

        found, unchecked = navigation.document_sections(find_item)

        assert found == {"travel": ("Travel", "Travel"), "leave": ("Leave", "Leave"),
                         "pay": ("Pay", "Pay"), "tax": ("Tax", "Tax")}
        assert unchecked == 0
        assert [call.args[0] for call in find_item.call_args_list] == list(items)

    @pytest.mark.parametrize("query", ["?web=1", "?ID=5", "?id=", "?sourcedoc="])
    def test_a_page_link_with_a_query_that_names_no_document_is_still_that_page(self, query):
        menu = {"Nodes": [node("News", f"/sites/x/SitePages/News.aspx{query}")]}
        navigation, _, _ = read(answer(body=menu))
        find_item = MagicMock()

        assert navigation.first_section([f"{SITE}/SitePages/News.aspx"]) == ("News", "News")
        assert navigation.document_sections(find_item) == ({}, 0)
        find_item.assert_not_called()

    @pytest.mark.parametrize("site", [SITE, f"{SITE}/"])
    def test_a_link_without_a_leading_slash_is_relative_to_the_site(self, site):
        menu = {"Nodes": [node("News", "SitePages/News.aspx")]}
        navigation, _, _ = read(answer(body=menu), site=site)

        assert navigation.first_section([f"{SITE}/SitePages/News.aspx"]) == ("News", "News")

    @pytest.mark.parametrize("urls", [
        [], [f"{SITE}/SitePages/Outside.aspx"], [f"{SITE}/SitePages/Untitled.aspx"],
        ["https://example.com/SitePages/A.aspx"], ["not a url"],
    ])
    def test_a_page_outside_the_navigation_is_in_the_fallback_section(self, urls):
        navigation, _, _ = read(answer())

        assert navigation.first_section(urls) == ("Other", "Other")

    def test_the_first_linked_page_the_navigation_holds_wins(self):
        navigation, _, _ = read(answer())

        assert navigation.first_section([f"{SITE}/SitePages/Outside.aspx", f"{SITE}/SitePages/Deep.aspx",
                                         f"{SITE}/SitePages/Travel Rules.aspx"])[1] == "Under no title"

    def test_a_menu_deeper_than_the_recursion_limit_is_read(self):
        menu = node("leaf", "/sites/x/SitePages/Leaf.aspx")
        for _ in range(2000):
            menu = node("", "", menu)
        with patch.object(site_navigation.json, "loads", return_value={"Nodes": [menu]}):
            navigation, _, _ = read(answer())

        assert navigation.first_section([f"{SITE}/SitePages/Leaf.aspx"])[1] == "leaf"


class TestUnreadableNavigation:
    def test_the_setting_off_asks_for_nothing_and_warns(self):
        navigation, get, get_token = read(enabled=False)

        assert navigation.warning == ("Site navigation is not read: turn on Read site navigation in the "
                                      "credential; sections are set to Other")
        assert not navigation.readable
        get.assert_not_called()
        get_token.assert_not_called()

    def test_no_token_asks_for_nothing_and_names_the_sign_ins_that_cannot_read_it(self):
        navigation, get, _ = read(token=None)

        assert ("A sign-in that stores no refresh token (a delegated Entra sign-in, or Auto refresh token off) "
                "cannot read the navigation") in navigation.warning
        assert "AllSites.Read" in navigation.warning and navigation.warning.endswith("sections are set to Other")
        get.assert_not_called()

    @pytest.mark.parametrize("response, reason", [
        (answer(401), "refused the sign-in (HTTP 401)"),
        (answer(403), "refused access to the navigation (HTTP 403)"),
        (answer(404), "did not find the navigation (HTTP 404)"),
        (answer(500), "answered HTTP 500"),
        (answer(body="<html>secret page</html>"), "the answer is not JSON"),
        (answer(body="[" * 100000), "the answer is not JSON"),
        (answer(body=[1]), "unexpected form"),
        (answer(body={"Nodes": "none"}), "unexpected form"),
        (answer(body={"Nodes": []}), "the navigation is empty"),
        (answer(body={"Nodes": [None, 5]}), "the navigation is empty"),
    ])
    def test_a_refused_or_unusable_answer_is_a_warning(self, response, reason):
        navigation, _, _ = read(response)

        assert navigation.warning.startswith("Site navigation could not be read: ")
        assert reason in navigation.warning and "secret" not in navigation.warning
        assert navigation.first_section([f"{SITE}/SitePages/Deep.aspx"]) == ("Other", "Other")
        response.close.assert_called_once_with()

    def test_an_answer_over_the_size_cap_is_a_warning(self):
        with patch.object(site_navigation, "MAX_NAVIGATION_BYTES", 10):
            navigation, _, _ = read(answer())

        assert "too large" in navigation.warning

    def test_a_connection_failure_is_a_warning_without_its_message(self):
        navigation, get, _ = read(*[requests.ConnectionError("host secret")] * 5)

        assert navigation.warning == ("Site navigation could not be read: SharePoint did not answer; "
                                      "sections are set to Other")
        assert get.call_count == 5

    def test_a_throttled_read_is_retried(self):
        navigation, get, _ = read(answer(429), answer())

        assert navigation.readable and get.call_count == 2


class TestSharePointToken:
    def test_the_token_goes_only_to_the_site_host_and_no_redirect_is_followed(self):
        navigation, get, _ = read(answer(302))

        assert "HTTP 302" in navigation.warning
        get.assert_called_once()
        assert get.call_args.args == (MENU_URL,)
        assert get.call_args.kwargs["headers"]["Authorization"] == "Bearer sp-token"
        assert get.call_args.kwargs["allow_redirects"] is False
        assert "verify" not in get.call_args.kwargs

    @pytest.mark.parametrize("site", [
        "http://tenant.sharepoint.com/sites/x", "https://user@tenant.sharepoint.com/sites/x",
        "https://tenant.sharepoint.com:8443/sites/x", "", "https://[broken",
    ])
    def test_an_unsafe_site_url_is_refused_before_any_token_or_request(self, site):
        navigation, get, get_token = read(site=site)

        assert "must be https" in navigation.warning
        get.assert_not_called()
        get_token.assert_not_called()

    # #7918: the SharePoint token comes from the platform; the wrapper never redeems a refresh token
    def test_the_host_token_comes_from_the_platform_and_leaves_the_graph_token(self):
        asked = []
        backend = SharepointGraphWrapper(site_url=SITE, token="graph-token", scopes=["Sites.Read.All"],
                                         host_token_fetcher=lambda rejected: asked.append(rejected) or "sp-token")
        with patch("requests.post") as post:
            assert backend.get_sharepoint_token() == "sp-token"
        post.assert_not_called()
        assert asked == [None] and backend._token == "graph-token"

    @pytest.mark.parametrize("fetcher", [None, lambda rejected: None, lambda rejected: 1 / 0])
    def test_no_platform_token_gives_none(self, fetcher):
        backend = SharepointGraphWrapper(site_url=SITE, token="graph-token", scopes=[], host_token_fetcher=fetcher)
        assert backend.get_sharepoint_token() is None

    @pytest.mark.parametrize("site, host", [
        ("https://tenant.sharepoint.com/sites/x", "tenant.sharepoint.com"),
        ("https://evil.example.com/sites/x", None), ("https://tenant.sharepoint.com.evil.io/x", None),
    ])
    def test_the_host_token_is_asked_only_for_a_sharepoint_host(self, site, host):
        from elitea_sdk.tools.sharepoint.api_wrapper import _host_token_fetcher
        calls = []
        client = type("Client", (), {"stored_login_refresher": lambda self, *a, **k: calls.append(k) or "t"})()
        fetch = _host_token_fetcher(client, "uuid-1", site)
        if host is None:
            assert fetch is None
        else:
            assert fetch(None) == "t" and calls == [{"sharepoint_host": host}]


class TestCredentialSetting:
    FIELDS = {"client_id": "app", "client_secret": "stub",
              "oauth_discovery_endpoint": "https://login.microsoftonline.com/tenant"}

    def test_a_saved_credential_without_the_setting_loads_with_it_off(self):
        assert SharepointConfiguration(**self.FIELDS).read_site_navigation is False

    def test_the_setting_adds_no_permission_to_the_graph_scopes_or_the_sign_in(self):
        config = SharepointConfiguration(**self.FIELDS, read_site_navigation=True)
        with patch("elitea_sdk.runtime.utils.mcp_oauth.fetch_oauth_authorization_server_metadata",
                   return_value=None):
            error = SharepointConfiguration._build_mcp_authorization_required(
                message="stub", site_url=SITE, oauth_discovery_endpoint=config.oauth_discovery_endpoint,
                scopes=config.scopes)

        assert config.read_site_navigation is True
        assert not [scope for scope in config.scopes if "AllSites" in scope]
        assert not [scope for scope in error.resource_metadata["scopes_supported"] if "AllSites" in scope]

    def test_the_setting_is_named_after_the_permission(self):
        field = SharepointConfiguration.model_json_schema()["properties"]["read_site_navigation"]

        assert field["title"] == "Read site navigation (SharePoint permission AllSites.Read)"
        assert field["default"] is False and "AllSites.Read" in field["description"]


class TestTokenRenewal:
    # A long run outlives the host token: a 401 asks the platform again with the rejected token (#7918)
    def test_a_rejected_token_is_renewed_once(self):
        get_token, renew = MagicMock(return_value="old"), MagicMock(return_value="new")
        with sharepoint(answer(401), answer()) as get:
            navigation = site_navigation.read_navigation(SITE, True, get_token, renew)
        renew.assert_called_once_with("old")
        assert [c.kwargs["headers"]["Authorization"] for c in get.call_args_list] == ["Bearer old", "Bearer new"]
        assert navigation.document_sections(lambda url: None) is not None

    def test_a_renewal_that_gives_the_same_token_is_not_retried(self):
        get_token, renew = MagicMock(return_value="old"), MagicMock(return_value="old")
        with sharepoint(answer(401)) as get:
            site_navigation.read_navigation(SITE, True, get_token, renew)
        assert get.call_count == 1
