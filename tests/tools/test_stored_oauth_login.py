"""Stored-login support for the Microsoft delegated toolkits (SharePoint, Outlook, Teams, MS Graph).

A credential may carry a hidden ``refresh_token`` saved by the server-side sign-in (#7917). Since #7918 it
never reaches the run: the platform injects an access token under ``<configuration_uuid>:<authority>`` and
renews it on a 401 (the run's ``stored_login_refresher``, #7916). check_connection gets the access token Main
redeemed. No code path here may call Entra's token endpoint.
"""
import importlib

import pytest

from elitea_sdk.configurations.ms_graph import MsGraphConfiguration
from elitea_sdk.configurations.outlook import OutlookConfiguration
from elitea_sdk.configurations.sharepoint import SharepointConfiguration
from elitea_sdk.configurations.teams import TeamsConfiguration
from elitea_sdk.runtime.utils import mcp_oauth
from elitea_sdk.runtime.utils.auth_refresh import refresh_on_401, renewed
from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired, entra_token_endpoint

AUTHORITY = "https://login.microsoftonline.com/tenant-1"
CONFIGS = [OutlookConfiguration, TeamsConfiguration, SharepointConfiguration]
# (toolkit module, settings key) of every Microsoft toolkit that takes a stored login
TOOLKITS = [
    ("elitea_sdk.tools.outlook", "outlook_configuration"),
    ("elitea_sdk.tools.teams", "teams_configuration"),
    ("elitea_sdk.tools.ms_graph", "ms_graph_configuration"),
    ("elitea_sdk.tools.sharepoint", "sharepoint_configuration"),
]
SECRETS = ("stored-refresh", "the-secret")


@pytest.fixture
def no_entra(monkeypatch):
    """Fails the test if anything posts to a token endpoint."""
    posted = []
    monkeypatch.setattr(mcp_oauth.requests, "post", lambda *a, **k: posted.append(a) or pytest.fail("token POST"))
    return posted


@pytest.mark.parametrize("config_cls", CONFIGS)
def test_refresh_token_field_is_hidden_and_stored_as_secret(config_cls):
    # Hidden in the UI; password format makes the platform keep it as a vault secret.
    field = config_cls.model_json_schema()["properties"]["refresh_token"]
    assert field["hidden"] is True
    assert {"format": "password", "type": "string", "writeOnly": True} in field["anyOf"]
    assert "refresh_token" not in config_cls.model_json_schema().get("required", [])


def test_7345_entra_token_endpoint_accepts_v2_authority():
    # A ".../<tenant>/v2.0" discovery endpoint gave ".../v2.0/oauth2/v2.0/token", which Entra answers with 404
    assert entra_token_endpoint(AUTHORITY + "/v2.0") == f"{AUTHORITY}/oauth2/v2.0/token"
    assert entra_token_endpoint(AUTHORITY + "/v2.0/") == f"{AUTHORITY}/oauth2/v2.0/token"


def test_entra_token_endpoint_shape():
    assert entra_token_endpoint(AUTHORITY + "/") == f"{AUTHORITY}/oauth2/v2.0/token"


def test_the_sdk_has_no_stored_login_refresh_any_more():
    assert not hasattr(mcp_oauth, "access_token_from_stored_login")


# --- check_connection -------------------------------------------------------------------------

@pytest.mark.parametrize("config_cls", CONFIGS)
def test_check_connection_without_a_token_asks_to_log_in(config_cls, no_entra, monkeypatch):
    # Even with a refresh token in the settings: the SDK does not redeem it
    monkeypatch.setattr(mcp_oauth, "fetch_oauth_authorization_server_metadata", lambda *a, **k: None)
    settings = {"oauth_discovery_endpoint": AUTHORITY, "client_id": "c", "client_secret": "s",
                "refresh_token": "stored-refresh", "site_url": "https://contoso.sharepoint.com/sites/x"}
    with pytest.raises(McpAuthorizationRequired):
        config_cls.check_connection(settings)


@pytest.mark.parametrize("config_cls", [OutlookConfiguration, TeamsConfiguration])
def test_check_connection_uses_the_access_token_main_passes(config_cls, no_entra, monkeypatch):
    seen = {}
    monkeypatch.setattr(config_cls, "_call_graph_api",
                        staticmethod(lambda access_token, *a, **k: seen.update(token=access_token)))
    assert config_cls.check_connection({"oauth_discovery_endpoint": AUTHORITY, "access_token": "main-at"}) is None
    assert seen["token"] == "main-at"


def test_ms_graph_check_uses_the_access_token_main_passes(no_entra, monkeypatch):
    calls = []

    class Ok:
        status_code, ok = 200, True

    monkeypatch.setattr("elitea_sdk.configurations.ms_graph.requests.get",
                        lambda url, headers=None, **k: calls.append(headers["Authorization"]) or Ok())
    assert MsGraphConfiguration.check_connection({"oauth_discovery_endpoint": AUTHORITY,
                                                  "access_token": "main-at"}) is None
    assert calls == ["Bearer main-at"]


# --- AC #7918: no login secret in the runtime settings ----------------------------------------

@pytest.mark.parametrize("module_path, settings_key", TOOLKITS)
def test_the_runtime_settings_carry_no_refresh_token_or_client_secret(module_path, settings_key, monkeypatch):
    module = importlib.import_module(module_path)
    captured = {}
    wrapper_cls = next(v for k, v in vars(module).items() if k.endswith("ApiWrapper") and isinstance(v, type))

    def capture(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(module, wrapper_cls.__name__, capture)
    toolkit_cls = next(v for k, v in vars(module).items() if k.endswith("Toolkit") and hasattr(v, "get_toolkit"))
    config = {"oauth_discovery_endpoint": AUTHORITY, "configuration_uuid": "uuid-1", "client_id": "c",
              "client_secret": "the-secret", "refresh_token": "stored-refresh",
              "site_url": "https://contoso.sharepoint.com/sites/x", "scopes": ["Sites.Read.All"]}
    injected = {f"uuid-1:{AUTHORITY}": {"access_token": "at", "refresh_token": "browser-refresh"}}
    with pytest.raises(RuntimeError, match="stop"):
        toolkit_cls.get_toolkit(**{settings_key: config, "tokens": injected})
    assert captured["token"] == "at"
    for field in ("refresh_token", "client_secret", "oauth_token_endpoint"):
        assert field not in captured, field
    flat = repr({k: v for k, v in captured.items() if k != "tokens"})
    assert not any(secret in flat for secret in SECRETS)


@pytest.mark.parametrize("module_path, cls_name", [
    ("elitea_sdk.tools.outlook.graph_wrapper", "OutlookGraphWrapper"),
    ("elitea_sdk.tools.teams.graph_wrapper", "TeamsGraphWrapper"),
    ("elitea_sdk.tools.sharepoint.graph_wrapper", "SharepointGraphWrapper"),
])
def test_graph_wrappers_take_no_refresh_token_or_secret(module_path, cls_name):
    import inspect
    params = inspect.signature(getattr(importlib.import_module(module_path), cls_name).__init__).parameters
    assert not {"refresh_token", "client_secret", "oauth_token_endpoint"} & set(params)
    assert "token_fetcher" in params


# --- the 401 retry through the platform -------------------------------------------------------

class _Resp:
    def __init__(self, status):
        self.status_code, self.closed = status, False

    def close(self):
        self.closed = True


def test_refresh_on_401_renews_once_and_resends():
    sent, holder = [], {"token": "old"}
    answers = iter([_Resp(401), _Resp(200)])
    resp = refresh_on_401(lambda token: sent.append(token) or next(answers),
                          lambda: holder["token"], lambda t: holder.update(token=t), lambda rejected: "new")
    assert resp.status_code == 200 and sent == ["old", "new"] and holder["token"] == "new"


@pytest.mark.parametrize("fetch", [None, lambda rejected: None, lambda rejected: "old"])
def test_refresh_on_401_keeps_the_401_when_the_platform_cannot_renew(fetch):
    sent = []
    resp = refresh_on_401(lambda token: sent.append(token) or _Resp(401), lambda: "old", lambda t: None, fetch)
    assert resp.status_code == 401 and sent == ["old"]


def test_a_failing_platform_fetcher_means_no_renewal():
    from elitea_sdk.runtime.utils.auth_refresh import platform_token_fetcher

    class Client:
        def stored_login_refresher(self, *a, **k):
            raise RuntimeError("bus down")

    assert renewed("old", platform_token_fetcher(Client(), "uuid-1")) is None
    assert platform_token_fetcher(object(), "uuid-1") is None   # outside a platform run
    assert platform_token_fetcher(Client(), None) is None


@pytest.mark.parametrize("module_path, cls_name", [
    ("elitea_sdk.tools.teams.graph_wrapper", "TeamsGraphWrapper"),
    ("elitea_sdk.tools.sharepoint.graph_wrapper", "SharepointGraphWrapper"),
])
def test_a_401_without_a_platform_fetcher_never_calls_entra(module_path, cls_name, monkeypatch):
    module = importlib.import_module(module_path)
    posted = []
    monkeypatch.setattr(module.requests, "post", lambda *a, **k: posted.append(a) or None)
    wrapper = object.__new__(getattr(module, cls_name))
    wrapper._token, wrapper._token_fetcher = "old", None
    assert wrapper._try_refresh_token() is False
    assert posted == []


# --- secrets never leave for a non-Entra host -------------------------------------------------
# Anyone who can edit a shared credential could otherwise point the authority at their own server.

EVIL = ["https://evil.example.com/tenant-1", "http://login.microsoftonline.com/tenant-1",
        "https://login.microsoftonline.com.evil.com/t", "https://user@login.microsoftonline.com/t", ""]


@pytest.mark.parametrize("authority", EVIL)
def test_entra_token_endpoint_refuses_other_hosts(authority):
    with pytest.raises(ValueError):
        entra_token_endpoint(authority)


@pytest.mark.parametrize("config_cls", CONFIGS)
def test_credential_with_non_entra_authority_cannot_be_saved(config_cls):
    base = {"client_id": "c", "client_secret": "s", "site_url": "https://contoso.sharepoint.com/sites/a"}
    with pytest.raises(ValueError, match="login.microsoftonline.com"):
        config_cls.model_validate({**base, "oauth_discovery_endpoint": "https://evil.example.com/t"})
    config_cls.model_validate({**base, "oauth_discovery_endpoint": AUTHORITY})


def test_an_outlook_401_without_a_platform_fetcher_is_sent_once_and_never_calls_entra(monkeypatch):
    from elitea_sdk.tools.outlook import graph_wrapper as module
    sent, posted = [], []

    class Unauthorized(_Resp):
        ok, url, reason, text = False, "u", "Unauthorized", ""

        def json(self):
            return {}

        def raise_for_status(self):
            raise RuntimeError("401")

    monkeypatch.setattr(module.requests, "get", lambda *a, **k: sent.append(a) or Unauthorized(401))
    monkeypatch.setattr(module.requests, "post", lambda *a, **k: posted.append(a))
    wrapper = module.OutlookGraphWrapper(token="old", scopes=[])
    with pytest.raises(RuntimeError, match="401"):
        wrapper._get("https://graph.microsoft.com/v1.0/me")
    assert len(sent) == 1 and posted == []
