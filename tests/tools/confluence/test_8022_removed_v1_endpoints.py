"""#8022: a Confluence Cloud site that has removed the v1 content endpoints (they answer 410 Gone)."""
import json
import re
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from elitea_sdk.tools.confluence import ConfluenceToolkit
from elitea_sdk.tools.confluence.api_wrapper import ConfluenceAPIWrapper

GONE = r"/wiki/rest/api/(content(/\d+(/child/.*|/label)?)?|space(/\w+)?)$"


class Site:
    """Answers the client's HTTP calls; `gone`: the v1 content endpoints are removed, as on new Cloud sites."""

    def __init__(self, gone=True, titles=()):
        self.gone, self.titles, self.calls, self.created = gone, set(titles), [], None

    def answer(self, method, url, data=None, **_):
        parts = urlsplit(url)
        path, query = parts.path, {k: v[0] for k, v in parse_qs(parts.query).items()}
        self.calls.append((method, path))
        if self.gone and re.match(GONE, path) and not (method == "POST" and path.endswith("/label")):
            return 410, {"message": "com.atlassian.GoneException: This deprecated endpoint has been removed."}
        if path == "/wiki/api/v2/spaces":
            return 200, {"results": [{"id": "77", "key": "AT", "homepageId": "500"}] if query["keys"] == "AT" else []}
        if path == "/wiki/api/v2/pages" and method == "GET":
            assert query["space-id"] == "77" and query["status"] == "current"
            return 200, {"results": [{"id": "9"}] if query["title"] in self.titles else []}
        if path == "/wiki/api/v2/pages":
            self.created = json.loads(data)
            return 200, {"id": "111", "title": self.created["title"], "status": "current", "spaceId": "77",
                         "version": {"number": 1, "authorId": "me"}, "_links": {"webui": "/spaces/AT/pages/111"}}
        if path.endswith("/label"):
            return 200, {"results": []}
        return 404, {"message": "not found"}


@pytest.fixture
def connect():
    patches = []

    def make(site, **settings):
        def request(_session, method, url, **kwargs):
            status, body = site.answer(method, url, **kwargs)
            response = requests.Response()
            response.status_code, response._content, response.url = status, json.dumps(body).encode(), url
            response.reason, response.headers["Content-Type"] = "", "application/json"
            return response
        patches.append(patch.object(requests.Session, "request", request))
        patches[-1].start()
        return ConfluenceAPIWrapper(**{"base_url": "https://x.atlassian.net", "username": "u", "api_key": "k",
                                       "cloud": True, "llm": None, "number_of_retries": 1, **settings})
    yield make
    for item in patches:
        item.stop()


@pytest.mark.parametrize("tool", ["create_page", "create_pages"])
def test_a_page_is_created_under_the_homepage_without_a_removed_call(connect, tool):
    site = Site()
    wrapper = connect(site, labels=["ai"])
    if tool == "create_page":
        wrapper.create_page(title="New", body="<p>x</p>", space="AT")
    else:
        wrapper.create_pages(pages_info='[{"New": "<p>x</p>"}]', space="AT")
    assert (site.created["spaceId"], site.created["parentId"], site.created["title"]) == ("77", "500", "New")
    assert ("POST", "/wiki/rest/api/content/111/label") in site.calls
    assert not [call for call in site.calls if re.match(GONE, call[1]) and not call[1].endswith("/label")]


def test_a_taken_title_is_not_created_again(connect):
    site = Site(titles=["New"])
    assert "already exists" in connect(site).create_page(title="New", body="x", space="AT")
    assert site.created is None


def test_an_unknown_space_is_said(connect):
    with pytest.raises(Exception, match="spaceId for space key 'NOPE'"):
        connect(Site()).create_page(title="New", body="x", space="NOPE")


@pytest.mark.parametrize("version, advice", [
    ("Auto", "does not support API v2 yet"), ("2", "does not support API v2 yet"),
    ("1", "set API Version to Auto or 2"),
])
def test_a_removed_endpoint_is_named_and_keeps_its_response(connect, version, advice):
    wrapper = connect(Site(), api_version=version)
    with pytest.raises(requests.HTTPError) as error:
        wrapper.client.get_page_by_id("5")
    assert "removed this Confluence REST API v1 endpoint" in str(error.value) and advice in str(error.value)
    assert error.value.response.status_code == 410


def test_v1_selected_on_cloud_tells_the_user_to_change_the_setting(connect):
    with pytest.raises(Exception, match="set API Version to Auto or 2"):
        connect(Site(), api_version="1").create_page(title="New", body="x", space="AT")


@pytest.mark.parametrize("version, says_setting", [("1", True), ("2", False)])
def test_the_generic_tool_explains_a_410(connect, version, says_setting):
    answer = connect(Site(), api_version=version).execute_generic_confluence("GET", "/rest/api/content/5")
    assert "under /api/v2" in answer and ("set API Version" in answer) is says_setting


def test_other_errors_keep_their_text(connect):
    with pytest.raises(requests.HTTPError, match="^not found$"):
        connect(Site(gone=False)).client.get("rest/api/other")


@pytest.mark.parametrize("cloud, url, expected", [
    (True, "https://x.atlassian.net", "https://x.atlassian.net/wiki/rest/api/user/current"),
    (True, "https://x.atlassian.net/wiki/", "https://x.atlassian.net/wiki/rest/api/user/current"),
    (False, "https://kb.example.com", "https://kb.example.com/rest/api/user/current"),
])
def test_the_connection_check_uses_an_endpoint_that_is_not_removed(cloud, url, expected):
    class Settings:   # pylint: disable=R0903
        base_url, confluence_configuration = url, {"token": "t"}
    Settings.cloud = cloud
    response = requests.Response()
    response.status_code = 200
    with patch("elitea_sdk.tools.confluence.requests.get", return_value=response) as get:
        assert ConfluenceToolkit.toolkit_config_schema().check_connection(Settings) is None
    assert get.call_args.args[0] == expected
