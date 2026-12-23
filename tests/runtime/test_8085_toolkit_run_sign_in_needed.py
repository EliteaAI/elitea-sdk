"""#8085: a single toolkit tool run on an MCP server that needs a sign-in says so, instead of "Tool not found"."""
import pytest

from elitea_sdk.runtime.toolkits import tools as runtime_tools
from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired, McpContext
from elitea_sdk.runtime.utils.toolkit_utils import instantiate_toolkit_with_client

URL = "https://mcp.example.test/mcp"


@pytest.fixture(params=["mcp", "mcp_search"])
def toolkit(request, monkeypatch):
    """A custom and a pre-configured MCP toolkit whose server answers 401."""
    def refuse(**_kwargs):
        raise McpAuthorizationRequired(message=f"MCP server {URL} requires OAuth authorization", server_url=URL)

    monkeypatch.setattr(runtime_tools, "_mcp_tools", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(runtime_tools.McpToolkit, "get_toolkit", refuse)
    monkeypatch.setattr(runtime_tools.McpConfigToolkit, "get_toolkit", refuse)
    return {"id": 5, "type": request.param, "toolkit_name": "Search", "settings": {"url": URL}}


def run(toolkit):
    with pytest.raises(McpAuthorizationRequired) as caught:
        instantiate_toolkit_with_client(toolkit, object(), None, mcp_context=McpContext(reraise_on_auth_required=True))
    return caught.value


def test_the_error_names_the_toolkit_and_the_linked_credential(toolkit):
    toolkit["settings"]["mcp_login_configuration"] = {"elitea_title": "search_login"}

    error = run(toolkit)

    assert "needs a sign-in" in str(error) and "Open the credential 'search_login' and use Login." in str(error)
    assert error.to_dict()["server_url"] == URL and error.to_dict()["message"] == str(error)


def test_without_a_linked_credential_none_is_named(toolkit):
    assert str(run(toolkit)).endswith("needs a sign-in.")


def test_an_agent_still_gets_the_sign_in_proxy(toolkit):
    [proxy] = runtime_tools.get_tools([toolkit], mcp_context=McpContext())

    assert proxy.name == "mcp_authorize_Search"
