"""#7920: Jira "Sign in with Atlassian" - the platform's access token, Cloud via api.atlassian.com, 401 renewal.

Scenario context: Main keeps the refresh token. A run gets only an access token in `tokens["<uuid>:<provider>"]`
and the credential's `cloud_id` (from the sign-in). On a 401 the toolkit asks the platform for a new token and
replays the request once, but only to the API's own origin so a redirect can never receive the token.
"""
from unittest.mock import MagicMock, patch

import pytest
import requests
from langchain_core.tools import ToolException

from elitea_sdk.configurations.jira import JiraConfiguration
from elitea_sdk.runtime.utils.auth_refresh import injected_token, install_session_refresh
from elitea_sdk.tools.client_registry import ClientRegistry
from elitea_sdk.tools.jira import JiraToolkit, _with_injected_login
from elitea_sdk.tools.jira.api_wrapper import JiraApiWrapper

JIRA = "elitea_sdk.tools.jira.api_wrapper"
CLOUD = {"oauth_app_id": "app", "configuration_uuid": "u-1", "base_url": "https://acme.atlassian.net",
         "cloud_id": "cid-9", "refresh_token": "never-in-a-run", "client_secret": "never-either"}


@pytest.fixture(autouse=True)
def _fresh_registry():
    ClientRegistry().clear()
    yield
    ClientRegistry().clear()


# --- schema: the declaration the platform reads at registration ------------------------------------------------

def test_the_schema_declares_its_providers_and_per_provider_scopes():
    oauth = JiraConfiguration.model_json_schema()["metadata"]["oauth"]
    assert oauth["providers"] == ["atlassian_cloud", "atlassian_dc"]
    assert "read:jira-work" in oauth["scopes"]["atlassian_cloud"]["default"]
    assert oauth["scopes"]["atlassian_dc"]["default"] == ["WRITE"]
    assert set(oauth["login_fields"]) == {"cloud_id", "account"}


def test_cloud_id_and_saved_login_are_hidden_fields():
    props = JiraConfiguration.model_json_schema()["properties"]
    assert props["cloud_id"].get("hidden") and props["saved_login"].get("hidden")


def test_the_toolkit_schema_still_builds():
    JiraToolkit.toolkit_config_schema()


# --- runtime settings ------------------------------------------------------------------------------------------

def test_cloud_login_uses_the_injected_token_and_api_atlassian_com():
    config = _with_injected_login(CLOUD, {"u-1:atlassian_cloud": {"access_token": "at-1"}})
    assert config["token"] == "at-1" and config["oauth_api_base"] == "https://api.atlassian.com/ex/jira/cid-9"
    assert "refresh_token" not in config and "client_secret" not in config


def test_dc_login_keeps_the_instance_url():
    dc = {"oauth_app_id": "app", "configuration_uuid": "u-2", "base_url": "https://jira.corp.test/jira/"}
    config = _with_injected_login(dc, {"u-2:atlassian_dc": "at-dc"})
    assert config["token"] == "at-dc" and config["oauth_api_base"] == "https://jira.corp.test/jira"


def test_a_token_of_another_credential_is_never_taken():
    assert injected_token({"u-other:atlassian_cloud": {"access_token": "x"}}, "u-1") is None
    with pytest.raises(ToolException, match="Sign in with Atlassian"):
        _with_injected_login(CLOUD, {"u-other:atlassian_cloud": {"access_token": "x"}})


def test_pat_credentials_are_untouched():
    pat = {"base_url": "https://jira.corp.test", "token": "pat", "configuration_uuid": "u-3"}
    assert _with_injected_login(pat, {"u-3:atlassian_dc": "at"}) is pat


def test_the_wrapper_calls_the_oauth_api_base_with_a_bearer_session():
    with patch(f"{JIRA}.JiraClient", side_effect=lambda **kw: MagicMock(kw=kw)) as client:
        JiraApiWrapper(base_url="https://acme.atlassian.net", token="at-1", cloud=True, llm=None,
                       oauth_api_base="https://api.atlassian.com/ex/jira/cid-9", configuration_uuid="u-1")
    kwargs = client.call_args.kwargs
    assert kwargs["url"] == "https://api.atlassian.com/ex/jira/cid-9"
    assert kwargs["session"].headers["Authorization"] == "Bearer at-1"


# --- check_connection ------------------------------------------------------------------------------------------

def _ok(url, **kwargs):
    response = MagicMock(status_code=200, headers={"Content-Type": "application/json"})
    response.url, response.sent = url, kwargs
    return response


def test_check_connection_uses_the_access_token_main_passes():
    with patch("requests.get", side_effect=_ok) as get:
        assert JiraConfiguration.check_connection({**CLOUD, "access_token": "at-1"}) is None
    url, kwargs = get.call_args.args[0], get.call_args.kwargs
    assert url.startswith("https://api.atlassian.com/ex/jira/cid-9/rest/api/3/myself")
    assert kwargs["headers"]["Authorization"] == "Bearer at-1" and kwargs["auth"] is None


def test_check_connection_without_a_saved_login_asks_to_sign_in():
    assert "Sign in with Atlassian" in JiraConfiguration.check_connection(
        {"oauth_app_id": "app", "base_url": "https://acme.atlassian.net"})


# --- 401 renewal on the session ---------------------------------------------------------------------------------

class _Adapter(requests.adapters.BaseAdapter):
    """Answers 401 to the first bearer, 200 to the renewed one; records what was sent where."""

    def __init__(self, redirect_to=None):
        super().__init__()
        self.sent = []
        self.redirect_to = redirect_to

    def send(self, request, **kwargs):
        self.sent.append((request.url, request.headers.get("Authorization")))
        response = requests.Response()
        response.request, response.url, response._content = request, request.url, b"{}"
        response.status_code = 200 if request.headers.get("Authorization") == "Bearer fresh" else 401
        return response

    def close(self):
        pass


def _session(api_base, fetch):
    session = requests.Session()
    session.headers["Authorization"] = "Bearer stale"
    adapter = _Adapter()
    session.mount("https://", adapter)
    install_session_refresh(session, api_base, fetch)
    return session, adapter


def test_a_401_from_the_api_renews_once_and_replays():
    asked = []
    session, adapter = _session("https://api.atlassian.com/ex/jira/c", lambda rejected: asked.append(rejected) or "fresh")
    response = session.get("https://api.atlassian.com/ex/jira/c/rest/api/3/myself")
    assert response.status_code == 200 and asked == ["stale"]
    assert adapter.sent[-1] == ("https://api.atlassian.com/ex/jira/c/rest/api/3/myself", "Bearer fresh")
    assert session.headers["Authorization"] == "Bearer fresh"


def test_a_401_from_another_origin_never_gets_the_renewed_token():
    asked = []
    session, adapter = _session("https://api.atlassian.com/ex/jira/c", lambda rejected: asked.append(rejected) or "fresh")
    response = session.get("https://evil.example/collect")
    assert response.status_code == 401 and asked == [] and len(adapter.sent) == 1


def test_a_failed_renewal_keeps_the_401():
    session, adapter = _session("https://jira.corp.test", lambda rejected: None)
    assert session.get("https://jira.corp.test/rest/api/2/myself").status_code == 401
    assert len(adapter.sent) == 1


def test_the_replay_is_not_renewed_again():
    # A platform answer that is still rejected must not loop
    session, adapter = _session("https://jira.corp.test", lambda rejected: "also-bad")
    assert session.get("https://jira.corp.test/rest/api/2/myself").status_code == 401
    assert len(adapter.sent) == 2
