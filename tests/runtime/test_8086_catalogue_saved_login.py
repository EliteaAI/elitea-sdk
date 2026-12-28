"""#8086: a pre-configured MCP server offers a saved login, and uses it only for the server it was made for."""
import pytest

from elitea_sdk.runtime.toolkits import mcp as mcp_toolkit
from elitea_sdk.runtime.toolkits import mcp_config
from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired

URL = "https://mcp.example.test/mcp"
OTHER = "https://other.example.test/mcp"
HTTP = {"type": "http", "url": URL}


@pytest.mark.parametrize("config, offered", [
    (HTTP, True),
    ({**HTTP, "client_id": "app", "client_secret": "s"}, True),
    ({**HTTP, "refresh_supported": True}, True),
    ({**HTTP, "refresh_supported": False}, False),
    ({**HTTP, "headers": {"X-Key": "{api_key}"}}, True),
    ({**HTTP, "headers": {"authorization": "Bearer {personal_token}"}}, False),
    ({**HTTP, "url": "https://mcp.example.test/{project_id}/mcp"}, False),
    ({**HTTP, "url": URL + "?key=secret"}, False),
    ({**HTTP, "url": "https://user:secret@mcp.example.test/mcp"}, False),
    ({"type": "http"}, False),
    ({"type": "stdio", "command": "npx"}, False),
])
def test_only_a_server_that_can_sign_in_offers_a_saved_login(monkeypatch, config, offered):
    monkeypatch.setattr(mcp_config, "_discover_tools_for_http_server", lambda *_a, **_k: [])
    previous = mcp_config.get_all_mcp_server_configs()
    mcp_config.refresh_mcp_server_configs({"Example": config})
    try:
        [model] = mcp_config.get_mcp_config_toolkit_schemas()
        schema = model.model_json_schema()
    finally:
        mcp_config.refresh_mcp_server_configs(previous)

    assert ("mcp_login_configuration" in schema["properties"]) is offered
    assert schema["metadata"].get("mcp_server_url") == (URL if offered else None)
    # The form is told only about a server that cannot keep a login
    assert schema["metadata"].get("refresh_supported") is (False if config.get("refresh_supported") is False else None)
    assert "client_secret" not in str(schema["metadata"])


def test_both_toolkit_kinds_describe_the_field_alike(monkeypatch):
    monkeypatch.setattr(mcp_config, "_discover_tools_for_http_server", lambda *_a, **_k: [])
    previous = mcp_config.get_all_mcp_server_configs()
    mcp_config.refresh_mcp_server_configs({"Example": HTTP})
    try:
        [model] = mcp_config.get_mcp_config_toolkit_schemas()
    finally:
        mcp_config.refresh_mcp_server_configs(previous)
    generic = mcp_toolkit.McpToolkit.toolkit_config_schema().model_json_schema()

    assert model.model_json_schema()["properties"]["mcp_login_configuration"] \
        == generic["properties"]["mcp_login_configuration"]


@pytest.fixture
def connect(monkeypatch):
    """Load the toolkit; the server accepts one token only. Returns the Authorization values it was sent."""
    def run(tokens, accepted="saved", server_name="example", toolkit_name="Example"):
        sent = []

        class Loaded:
            def get_tools(self):
                return []

        def get_toolkit(**kwargs):
            sent.append((kwargs["headers"].get("Authorization"), kwargs["session_id"]))
            if sent[-1][0] != f"Bearer {accepted}":
                raise McpAuthorizationRequired(message="401", server_url=URL)
            return Loaded()

        monkeypatch.setattr(mcp_toolkit.McpToolkit, "get_toolkit", get_toolkit)
        try:
            mcp_config.McpConfigToolkit.get_toolkit(server_name=server_name, server_config=HTTP,
                                                    toolkit_name=toolkit_name, mcp_tokens=tokens)
        except McpAuthorizationRequired:
            sent.append("sign-in needed")
        return sent
    return run


def test_the_saved_login_kept_by_url_is_used(connect):
    assert connect({URL: {"access_token": "saved"}}) == [("Bearer saved", None)]


def test_a_rejected_browser_token_is_followed_by_the_saved_login(connect):
    tokens = {"mcp_example": {"access_token": "browser", "session_id": "s", "fallback_access_token": "saved",
                              "fallback_server_url": URL}}

    assert connect(tokens) == [("Bearer browser", "s"), ("Bearer saved", None)]


def test_a_saved_login_of_another_server_is_never_the_fallback(connect):
    tokens = {"mcp_example": {"access_token": "browser", "fallback_access_token": "saved",
                              "fallback_server_url": OTHER}}

    assert connect(tokens) == [("Bearer browser", None), "sign-in needed"]


@pytest.mark.parametrize("names", [
    {"server_name": "mcp"}, {"toolkit_name": "mcp"}, {"toolkit_name": OTHER}, {"server_name": OTHER},
], ids=["server name ends the URL", "toolkit name ends the URL", "toolkit named by URL", "server named by URL"])
def test_a_name_never_picks_a_token_kept_for_another_url(connect, names):
    assert connect({OTHER: {"access_token": "saved"}}, **names) == [(None, None), "sign-in needed"]


def test_a_browser_token_kept_by_name_still_works(connect):
    assert connect({"mcp_example": {"access_token": "saved"}}) == [("Bearer saved", None)]
