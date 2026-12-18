"""#7921: Confluence "Sign in with Atlassian" - same model as Jira (#7920).

Scenario context: Main keeps the refresh token; a run gets an access token in `tokens["<uuid>:<provider>"]` plus the
credential's `cloud_id`. Cloud REST goes through api.atlassian.com/ex/confluence/{cloud_id}/wiki, Data Center through
its own URL. Links shown to users and stored in indexes must keep the site URL, never the gateway.
"""
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.tools import ToolException

from elitea_sdk.configurations.confluence import ConfluenceConfiguration
from elitea_sdk.tools.confluence import ConfluenceToolkit, _with_injected_login
from elitea_sdk.tools.confluence.api_wrapper import ConfluenceAPIWrapper

GATEWAY = "https://api.atlassian.com/ex/confluence/cid-9/wiki"
CLOUD = {"oauth_app_id": "app", "configuration_uuid": "u-1", "base_url": "https://acme.atlassian.net",
         "cloud_id": "cid-9", "refresh_token": "never-in-a-run", "client_secret": "never-either"}


def test_the_schema_declares_providers_and_hidden_login_fields():
    schema = ConfluenceConfiguration.model_json_schema()
    assert schema["metadata"]["oauth"]["providers"] == ["atlassian_cloud", "atlassian_dc"]
    assert schema["properties"]["cloud_id"].get("hidden") and schema["properties"]["saved_login"].get("hidden")
    ConfluenceToolkit.toolkit_config_schema()


def test_cloud_login_uses_the_injected_token_and_the_gateway():
    config = _with_injected_login(CLOUD, {"u-1:atlassian_cloud": {"access_token": "at-1"}})
    assert config["token"] == "at-1" and config["oauth_api_base"] == GATEWAY
    assert "refresh_token" not in config and "client_secret" not in config


def test_dc_login_keeps_the_instance_url():
    dc = {"oauth_app_id": "app", "configuration_uuid": "u-2", "base_url": "https://wiki.corp.test/"}
    config = _with_injected_login(dc, {"u-2:atlassian_dc": "at-dc"})
    assert config["token"] == "at-dc" and config["oauth_api_base"] == "https://wiki.corp.test"


def test_not_signed_in_fails_with_a_clear_message():
    with pytest.raises(ToolException, match="Sign in with Atlassian"):
        _with_injected_login(CLOUD, {})


def test_pat_credentials_are_untouched():
    pat = {"base_url": "https://wiki.corp.test", "token": "pat"}
    assert _with_injected_login(pat, {}) is pat


def _wrapper(**extra):
    payload = {**_with_injected_login(CLOUD, {"u-1:atlassian_cloud": "at-1"}), "cloud": True, "llm": None, **extra}
    return ConfluenceAPIWrapper(**payload)


def test_the_client_talks_to_the_gateway_with_a_bearer_session():
    wrapper = _wrapper()
    assert wrapper.client.url == GATEWAY
    assert wrapper.client.session.headers["Authorization"] == "Bearer at-1"


def test_page_links_keep_the_site_url():
    wrapper = _wrapper()
    assert wrapper._site_api_url() == "https://acme.atlassian.net/wiki"
    assert wrapper._build_page_url("/spaces/S/pages/1").startswith("https://acme.atlassian.net/wiki/")


def test_a_401_renews_the_token_through_the_platform():
    elitea = MagicMock()
    elitea.stored_login_refresher = MagicMock(return_value="at-2")
    wrapper = _wrapper(elitea=elitea)
    session = wrapper.client.session
    calls = []

    def send(request, **kwargs):
        calls.append(request.headers["Authorization"])
        response = MagicMock(status_code=401 if len(calls) == 1 else 200, request=request)
        for hook in session.hooks["response"]:
            response = hook(response, **kwargs) or response
        return response

    with patch.object(session, "send", side_effect=send):
        session.get(f"{GATEWAY}/rest/api/space")
    assert calls == ["Bearer at-1", "Bearer at-2"]
    elitea.stored_login_refresher.assert_called_once_with("u-1", "at-1")


def test_check_connection_uses_the_access_token_through_the_gateway():
    ok = MagicMock(status_code=200)
    with patch("requests.get", return_value=ok) as get:
        assert ConfluenceConfiguration.check_connection(
            {"base_url": "https://acme.atlassian.net", "oauth_app_id": "app", "cloud_id": "cid-9",
             "access_token": "at-1", "token": "stale-pat"}) is None
    url, = get.call_args.args
    assert url == f"{GATEWAY}/rest/api/user/current"
    assert get.call_args.kwargs["headers"]["Authorization"] == "Bearer at-1"


def test_check_connection_without_a_saved_login_asks_to_sign_in():
    assert "Not signed in" in ConfluenceConfiguration.check_connection(
        {"base_url": "https://acme.atlassian.net", "oauth_app_id": "app"})
