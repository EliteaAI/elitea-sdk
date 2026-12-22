"""#7922: Azure DevOps "Sign in with Microsoft" (Entra) next to the PAT.

Scenario context: Main keeps the refresh token; a run gets an access token in `tokens["<uuid>:microsoft_entra"]`.
The ADO toolkits then authenticate with Bearer instead of the PAT basic auth, and a 401 renews the token through
the platform (`stored_login_refresher`) and replays the request once. A PAT credential keeps the old path exactly.
"""
from unittest.mock import MagicMock, patch

import pytest
import requests
from langchain_core.tools import ToolException
from azure.devops.v7_0.git.git_client import GitClient
from msrest.authentication import BasicAuthentication
from pydantic import SecretStr

from elitea_sdk.configurations.ado import AdoConfiguration
from elitea_sdk.tools.ado import utils as ado_utils
from elitea_sdk.tools.ado.repos import repos_wrapper as repos_module
from elitea_sdk.tools.ado.test_plan import test_plan_wrapper as plans_module
from elitea_sdk.tools.ado.wiki import ado_wrapper as wiki_module
from elitea_sdk.tools.ado.work_item import ado_wrapper as boards_module

ADO_SCOPE = "499b84ac-1321-427f-aa17-267ca6975798/.default"
ORG = "https://dev.azure.com/acme"
SIGNED_IN = {"organization_url": ORG, "oauth_app_id": "app", "configuration_uuid": "u-1",
             "refresh_token": "never-in-a-run", "client_secret": "never-either"}
TOKENS = {"u-1:microsoft_entra": {"access_token": "at-1"}}


# --- credential schema (AC-1, AC-11) --------------------------------------------------------------------------------

def test_the_schema_offers_token_and_sign_in_with_microsoft():
    schema = AdoConfiguration.model_json_schema()
    subsections = schema["metadata"]["sections"]["auth"]["subsections"]
    assert [s["name"] for s in subsections] == ["Token", "Sign in with Microsoft"]
    assert subsections[1]["key_fields"] == ["oauth_app_id"]


def test_the_schema_declares_entra_with_the_azure_devops_scope_only():
    oauth = AdoConfiguration.model_json_schema()["metadata"]["oauth"]
    assert oauth["providers"] == ["microsoft_entra"]
    entra = oauth["scopes"]["microsoft_entra"]
    assert [o["value"] for o in entra["checkbox_options"]] == [ADO_SCOPE]
    assert entra["default"] == [ADO_SCOPE]


def test_login_fields_are_hidden_and_the_pat_is_optional():
    props = AdoConfiguration.model_json_schema()["properties"]
    assert props["refresh_token"].get("hidden") and props["saved_login"].get("hidden")
    AdoConfiguration(organization_url=ORG, oauth_app_id="app")   # no PAT needed in Sign in mode
    AdoConfiguration(organization_url=ORG, token="pat")          # PAT credentials as before


# --- credential Test connection (AC-3, AC-8) ------------------------------------------------------------------------

def _response(status):
    response = MagicMock(status_code=status)
    return response


def test_check_connection_uses_the_saved_login_as_bearer():
    with patch("requests.get", return_value=_response(200)) as get:
        assert AdoConfiguration.check_connection(
            {"organization_url": ORG, "oauth_app_id": "app", "access_token": "at-1"}) is None
    assert get.call_args.kwargs["headers"]["Authorization"] == "Bearer at-1"
    assert get.call_args.kwargs.get("auth") is None


def test_check_connection_with_a_refused_login_says_how_to_fix_it():
    with patch("requests.get", return_value=_response(401)):
        message = AdoConfiguration.check_connection(
            {"organization_url": ORG, "oauth_app_id": "app", "access_token": "at-1"})
    assert "Sign in again" in message and "Entra" in message


def test_check_connection_without_a_saved_login_asks_to_sign_in():
    with patch("requests.get") as get:
        message = AdoConfiguration.check_connection({"organization_url": ORG, "oauth_app_id": "app"})
    assert "Sign in with Microsoft" in message
    get.assert_not_called()


def test_check_connection_with_a_pat_is_unchanged():
    with patch("requests.get", return_value=_response(200)) as get:
        assert AdoConfiguration.check_connection({"organization_url": ORG, "token": "pat"}) is None
    auth = get.call_args.kwargs["auth"]
    assert (auth.username, auth.password) == ("", "pat")


# --- runtime config from the injected login (AC-4, AC-5, AC-6) ------------------------------------------------------

def test_a_signed_in_config_takes_the_injected_token_and_drops_login_secrets():
    config = ado_utils.ado_runtime_config(SIGNED_IN, TOKENS)
    assert config["access_token"] == "at-1" and config["configuration_uuid"] == "u-1"
    assert not config.get("token")
    assert "refresh_token" not in config and "client_secret" not in config


def test_not_signed_in_fails_with_a_clear_message():
    with pytest.raises(ToolException, match="Sign in with Microsoft"):
        ado_utils.ado_runtime_config(SIGNED_IN, {})


@pytest.mark.parametrize("url", ["https://attacker.example", "http://dev.azure.com/acme",
                                 "https://dev.azure.com.attacker.example/acme"])
def test_a_signed_in_token_never_goes_to_another_host(url):
    with pytest.raises(ToolException, match="dev.azure.com"):
        ado_utils.ado_runtime_config({**SIGNED_IN, "organization_url": url}, TOKENS)


def test_a_pat_config_is_untouched():
    pat = {"organization_url": ORG, "token": "pat"}
    assert ado_utils.ado_runtime_config(pat, TOKENS) is pat


# --- msrest credentials (AC-4, AC-7, AC-8) --------------------------------------------------------------------------

def test_a_pat_builds_basic_auth_exactly_as_before():
    creds = ado_utils.ado_credentials(ORG, token="pat")
    assert type(creds) is BasicAuthentication
    session = creds.signed_session(requests.Session())
    assert not session.hooks["response"]   # no refresh hook on PAT sessions


def test_a_signed_in_login_builds_bearer_auth():
    creds = ado_utils.ado_credentials(ORG, access_token="at-1", fetch=lambda rejected: None)
    session = creds.signed_session(requests.Session())
    assert session.headers["Authorization"] == "Bearer at-1"


class _Adapter(requests.adapters.BaseAdapter):
    """Answers 401 to every bearer but the renewed one; records what was sent where."""

    def __init__(self):
        super().__init__()
        self.sent = []

    def send(self, request, **kwargs):
        self.sent.append((request.url, request.headers.get("Authorization")))
        response = requests.Response()
        response.request, response.url, response._content = request, request.url, b"{}"
        response.status_code = 200 if request.headers.get("Authorization") == "Bearer fresh" else 401
        return response

    def close(self):
        pass


def _signed_session(fetch, session=None):
    creds = ado_utils.ado_credentials(ORG, access_token="stale", fetch=fetch)
    session = session or requests.Session()
    adapter = _Adapter()
    session.mount("https://", adapter)
    return creds, creds.signed_session(session), adapter


def test_a_401_renews_through_the_platform_and_replays_once():
    asked = []
    _, session, adapter = _signed_session(lambda rejected: asked.append(rejected) or "fresh")
    response = session.get(f"{ORG}/_apis/projects")
    assert response.status_code == 200 and asked == ["stale"]
    assert adapter.sent == [(f"{ORG}/_apis/projects", "Bearer stale"), (f"{ORG}/_apis/projects", "Bearer fresh")]


def test_later_requests_keep_the_renewed_token():
    # msrest re-signs the session before every request: the renewed token must win over the first one
    creds, session, adapter = _signed_session(lambda rejected: "fresh")
    session.get(f"{ORG}/_apis/projects")
    creds.signed_session(session)
    session.get(f"{ORG}/_apis/wit/workitems/1")
    assert adapter.sent[-1] == (f"{ORG}/_apis/wit/workitems/1", "Bearer fresh")


def test_signing_the_same_session_again_installs_one_hook():
    creds, session, _ = _signed_session(lambda rejected: "fresh")
    creds.signed_session(session)
    creds.signed_session(session)
    assert len(session.hooks["response"]) == 1


@pytest.mark.parametrize("url", [
    "https://almsearch.dev.azure.com/acme/_apis/search/codesearchresults",
    "https://vssps.dev.azure.com/acme/_apis/profile/profiles/me",
    "https://acme.visualstudio.com/_apis/projects",
])
def test_every_azure_devops_host_is_renewed(url):
    _, session, adapter = _signed_session(lambda rejected: "fresh")
    assert session.get(url).status_code == 200
    assert adapter.sent[-1] == (url, "Bearer fresh")


@pytest.mark.parametrize("url", ["https://evil.test/x", "https://dev.azure.com.evil.test/x",
                                 "http://dev.azure.com/acme/x"])
def test_a_401_from_another_host_never_gets_the_renewed_token(url):
    asked = []
    _, session, adapter = _signed_session(lambda rejected: asked.append(rejected) or "fresh")
    session.mount("http://", adapter)
    assert session.get(url).status_code == 401
    assert asked == [] and len(adapter.sent) == 1


def test_a_failed_renewal_keeps_the_401():
    _, session, adapter = _signed_session(lambda rejected: None)
    assert session.get(f"{ORG}/_apis/projects").status_code == 401
    assert len(adapter.sent) == 1


# --- every ADO client is built from the login (AC-4, AC-6, AC-8) ----------------------------------------------------

def _fake_connection(base_url, creds):
    connection = MagicMock(base_url=base_url, creds=creds)
    return connection


LOGIN = {"organization_url": ORG, "project": "P", "access_token": SecretStr("at-1"), "configuration_uuid": "u-1",
         "llm": None}


@pytest.mark.parametrize("module, cls", [
    pytest.param(boards_module, "AzureDevOpsApiWrapper", id="boards"),
    pytest.param(wiki_module, "AzureDevOpsApiWrapper", id="wiki"),
])
def test_boards_and_wiki_clients_use_bearer(module, cls):
    with patch.object(module, "Connection", side_effect=_fake_connection) as connection:
        getattr(module, cls)(**LOGIN)
    creds = connection.call_args.kwargs["creds"]
    assert creds.signed_session(requests.Session()).headers["Authorization"] == "Bearer at-1"


def test_test_plans_and_their_work_item_wrapper_use_the_login():
    with patch.object(plans_module, "Connection", side_effect=_fake_connection) as connection, \
            patch.object(boards_module, "Connection", side_effect=_fake_connection) as nested:
        wrapper = plans_module.TestPlanApiWrapper(**LOGIN)
    for call in (connection, nested):
        creds = call.call_args.kwargs["creds"]
        assert creds.signed_session(requests.Session()).headers["Authorization"] == "Bearer at-1"
    assert wrapper._work_item_wrapper.configuration_uuid == "u-1"
    assert wrapper._work_item_wrapper.token is None


def test_repos_client_uses_bearer():
    with patch.object(repos_module, "GitClient") as git_client:
        git_client.return_value = MagicMock(spec=GitClient)
        repos_module.ReposApiWrapper(**LOGIN)
    creds = git_client.call_args.kwargs["creds"]
    assert creds.signed_session(requests.Session()).headers["Authorization"] == "Bearer at-1"


def test_search_client_uses_bearer():
    creds = ado_utils.ado_credentials(ORG, access_token="at-1", fetch=None)
    with patch.object(ado_utils, "Connection", side_effect=_fake_connection) as connection:
        ado_utils.create_search_client(ORG, creds)
    assert connection.call_args.kwargs["creds"] is creds


def test_a_wrapper_without_pat_or_login_is_refused():
    with patch.object(boards_module, "Connection", side_effect=_fake_connection):
        with pytest.raises(Exception, match="token|Sign in"):
            boards_module.AzureDevOpsApiWrapper(organization_url=ORG, project="P", llm=None)


def test_a_pat_wrapper_still_uses_basic_auth():
    with patch.object(boards_module, "Connection", side_effect=_fake_connection) as connection:
        boards_module.AzureDevOpsApiWrapper(organization_url=ORG, project="P", token=SecretStr("pat"), llm=None)
    assert type(connection.call_args.kwargs["creds"]) is BasicAuthentication


def test_the_signed_in_wrapper_renews_through_the_run_refresher():
    refresher = MagicMock(return_value="fresh")
    elitea = MagicMock(stored_login_refresher=refresher)
    with patch.object(boards_module, "Connection", side_effect=_fake_connection) as connection:
        boards_module.AzureDevOpsApiWrapper(**LOGIN, elitea=elitea)
    creds = connection.call_args.kwargs["creds"]
    session = requests.Session()
    adapter = _Adapter()
    session.mount("https://", adapter)
    creds.signed_session(session)
    assert session.get(f"{ORG}/_apis/projects").status_code == 200
    assert refresher.call_args.args[:2] == ("u-1", "at-1")


# --- toolkit entry points (AC-4, AC-5) ------------------------------------------------------------------------------

def test_the_boards_entry_point_passes_the_injected_login():
    from elitea_sdk.tools import ado as ado_package
    tool = {"type": "ado_boards", "toolkit_name": "b",
            "settings": {"ado_configuration": dict(SIGNED_IN), "project": "P", "tokens": TOKENS}}
    with patch.object(ado_package.AzureDevOpsWorkItemsToolkit, "get_toolkit") as get_toolkit:
        ado_package.get_tools("ado_boards", tool)
    passed = get_toolkit.call_args.kwargs["ado_configuration"]
    assert passed["access_token"] == "at-1" and "refresh_token" not in passed


def test_the_repos_entry_point_passes_the_injected_login():
    from elitea_sdk.tools.ado import repos as repos_package
    tool = {"type": "ado_repos", "toolkit_name": "r",
            "settings": {"ado_configuration": dict(SIGNED_IN), "project": "P", "tokens": TOKENS}}
    with patch.object(repos_package.AzureDevOpsReposToolkit, "get_toolkit") as get_toolkit:
        repos_package.get_tools(tool)
    passed = get_toolkit.call_args.kwargs["ado_configuration"]
    assert passed["access_token"] == "at-1" and "client_secret" not in passed


# --- toolkit-level Test connection (PR review) ----------------------------------------------------------------------

from elitea_sdk.tools.ado.repos import AzureDevOpsReposToolkit  # noqa: E402
from elitea_sdk.tools.ado.test_plan import AzureDevOpsPlansToolkit  # noqa: E402
from elitea_sdk.tools.ado.wiki import AzureDevOpsWikiToolkit  # noqa: E402
from elitea_sdk.tools.ado.work_item import AzureDevOpsWorkItemsToolkit  # noqa: E402

TOOLKITS = [AzureDevOpsWorkItemsToolkit, AzureDevOpsWikiToolkit, AzureDevOpsPlansToolkit, AzureDevOpsReposToolkit]


def _toolkit_check(toolkit, ado, project="P"):
    model = toolkit.toolkit_config_schema()
    return model.model_construct(ado_configuration=AdoConfiguration(**ado), project=project,
                                 repository_id=[]).check_connection()


@pytest.mark.parametrize("toolkit", TOOLKITS)
@pytest.mark.parametrize("project", ["P", None])
def test_a_toolkit_check_sends_the_redeemed_login(toolkit, project):
    ok = MagicMock(status_code=200)
    with patch("requests.get", return_value=ok) as get:
        assert _toolkit_check(toolkit, {"organization_url": ORG, "oauth_app_id": "app", "access_token": "at-1"},
                              project) is None
    assert get.call_args.kwargs["headers"]["Authorization"] == "Bearer at-1"


@pytest.mark.parametrize("toolkit", TOOLKITS)
def test_a_toolkit_check_without_a_login_asks_to_sign_in_and_sends_nothing(toolkit):
    with patch("requests.get") as get, pytest.raises(ValueError, match="Sign in with Microsoft"):
        _toolkit_check(toolkit, {"organization_url": ORG, "oauth_app_id": "app"})
    get.assert_not_called()


@pytest.mark.parametrize("toolkit", TOOLKITS)
def test_a_toolkit_check_never_sends_the_login_to_another_host(toolkit):
    with patch("requests.get") as get, pytest.raises(ValueError, match="dev.azure.com"):
        _toolkit_check(toolkit, {"organization_url": "https://attacker.example", "oauth_app_id": "app",
                                 "access_token": "at-1"})
    get.assert_not_called()


@pytest.mark.parametrize("toolkit", TOOLKITS)
def test_a_toolkit_check_with_a_pat_is_unchanged(toolkit):
    with patch("requests.get", return_value=MagicMock(status_code=200)) as get:
        assert _toolkit_check(toolkit, {"organization_url": ORG, "token": "pat"}) is None
    assert get.call_args.kwargs["headers"]["Authorization"] == "Bearer pat"
