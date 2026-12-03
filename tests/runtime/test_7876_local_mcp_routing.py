"""A local MCP server keeps its own name next to built-in toolkits (#7876)."""
from itertools import count

import pytest
from langchain_core.tools import StructuredTool

from elitea_sdk.runtime.clients.client import EliteAClient
from elitea_sdk.runtime.credential_slots import SLOT_KEY, GovernedCredentialError
from elitea_sdk.runtime.langchain.assistant import Assistant
from elitea_sdk.runtime.toolkits import security
from elitea_sdk.runtime.toolkits import tools as runtime_tools
from elitea_sdk.runtime.utils import toolkit_utils
from elitea_sdk.runtime.utils.toolkit_identity import is_local_mcp

LOCAL_MARK = {"local_mcp": True}
LEGACY_MARK = {"mcp": True, "categories": ["MCP"]}
_toolkit_ids = count(1)


class _McpClient:
    """Stands in for EliteAClient: only the registered local MCP servers are visible."""

    def __init__(self, *server_names):
        self.servers = [
            {"name": name, "tools": [{"name": f"{name}_tool", "description": "", "inputSchema": {"type": "object"}}]}
            for name in server_names
        ]
        self.lookups = 0

    def get_mcp_toolkits(self):
        self.lookups += 1
        return self.servers


@pytest.fixture
def builtin_loads(monkeypatch):
    loaded = []

    def load(tools_list, *_args, **_kwargs):
        loaded.extend(tool["type"] for tool in tools_list)
        return []

    monkeypatch.setattr(runtime_tools, "elitea_tools", load)
    monkeypatch.setattr(runtime_tools, "community_tools", load)
    return loaded


@pytest.fixture
def mcp_config_loads(monkeypatch):
    loaded = []
    monkeypatch.setattr(runtime_tools.McpConfigToolkit, "get_toolkit",
                        classmethod(lambda _cls, **kwargs: loaded.append(kwargs) or []))
    return loaded


@pytest.fixture
def memory_loads(monkeypatch):
    loaded = []
    monkeypatch.setattr(runtime_tools.MemoryToolkit, "get_toolkit",
                        classmethod(lambda _cls, **kwargs: loaded.append(kwargs)))
    return loaded


@pytest.fixture(autouse=True)
def _no_blocked_toolkits():
    security.configure_blocklist(blocked_toolkits=[], blocked_tools={})
    yield
    security.configure_blocklist(blocked_toolkits=[], blocked_tools={})


def _toolkit(toolkit_type, meta=None, **settings):
    return {"id": next(_toolkit_ids), "type": toolkit_type, "toolkit_name": f"My {toolkit_type}",
            "settings": {"selected_tools": [], **settings}, "meta": meta or {}}


def _names(tools):
    return sorted(tool.name for tool in tools)


@pytest.mark.parametrize("meta, expected", [
    (LOCAL_MARK, True),
    (LEGACY_MARK, True),
    ({"mcp": True, "categories": ("MCP",)}, True),
    ({"mcp": True}, False),
    ({"mcp": True, "categories": ["mcp"]}, False),
    ({"categories": ["MCP"]}, False),
    ({"local_mcp": "true"}, False),
    (None, False),
    ("local_mcp", False),
])
def test_the_local_mcp_predicate(meta, expected):
    assert is_local_mcp(meta) is expected


@pytest.mark.parametrize("meta", [LOCAL_MARK, LEGACY_MARK])
def test_a_local_jira_runs_through_the_mcp_client_never_the_builtin_loader(builtin_loads, meta):
    client = _McpClient("jira")

    tools = runtime_tools.get_tools([_toolkit("jira", meta)], client)

    assert _names(tools) == ["jira_tool"]
    assert builtin_loads == []


def test_a_local_mcp_atlassian_is_not_a_preconfigured_mcp(builtin_loads, mcp_config_loads):
    tools = runtime_tools.get_tools([_toolkit("mcp_atlassian", LOCAL_MARK)], _McpClient("mcp_atlassian"))

    assert _names(tools) == ["mcp_atlassian_tool"]
    assert mcp_config_loads == []


def test_a_local_memory_is_not_the_memory_toolkit(builtin_loads, memory_loads):
    tools = runtime_tools.get_tools([_toolkit("memory", LEGACY_MARK)], _McpClient("memory"))

    assert _names(tools) == ["memory_tool"]
    assert memory_loads == []


class _StoreChosen(Exception):
    pass


def _memory_store_tool(monkeypatch, toolkit):
    def choose(_self, memory_tool):
        raise _StoreChosen(memory_tool)

    monkeypatch.setattr(Assistant, "_configure_store", choose)
    with pytest.raises(_StoreChosen) as chosen:
        Assistant(elitea=_McpClient(), data={"instructions": "", "tools": [toolkit], "meta": {}},
                  client=object(), app_type="openai")
    return chosen.value.args[0]


def test_a_local_memory_is_not_the_agents_memory_store(monkeypatch):
    assert _memory_store_tool(monkeypatch, _toolkit("memory", LOCAL_MARK)) is None


def test_a_builtin_memory_is_still_the_agents_memory_store(monkeypatch):
    builtin_memory = _toolkit("memory")

    assert _memory_store_tool(monkeypatch, builtin_memory) is builtin_memory


def test_a_builtin_github_gets_no_tools_from_a_local_server_named_github(builtin_loads):
    tools = runtime_tools.get_tools([_toolkit("github")], _McpClient("github"))

    assert tools == []
    assert builtin_loads == ["github", "github"]


def test_a_community_toolkit_gets_no_tools_from_a_local_server_of_its_name(builtin_loads):
    tools = runtime_tools.get_tools([_toolkit("analyse_jira")], _McpClient("analyse_jira"))

    assert tools == []


def test_an_unmarked_toolkit_of_an_unknown_type_still_resolves_to_its_server(builtin_loads):
    tools = runtime_tools.get_tools([_toolkit("my_server")], _McpClient("my_server"))

    assert _names(tools) == ["my_server_tool"]


class _ProviderToolkit:
    """Stands in for a provider-hub toolkit that elitea_tools loads through settings['module']."""

    @classmethod
    def get_toolkit(cls, **_params):
        return cls()

    def get_tools(self):
        return [StructuredTool.from_function(lambda: "", name="provider_tool", description="provider")]


def _provider_hub_row(meta=None):
    return _toolkit("confluence_cloud", meta, module=__name__, **{"class": "_ProviderToolkit"})


def test_a_provider_hub_toolkit_gets_no_tools_from_a_local_server_of_its_name():
    tools = runtime_tools.get_tools([_provider_hub_row()], _McpClient("confluence_cloud"))

    assert _names(tools) == ["provider_tool"]


def test_a_local_mcp_whose_settings_carry_a_module_still_resolves_to_its_server(builtin_loads):
    tools = runtime_tools.get_tools([_provider_hub_row(LOCAL_MARK)], _McpClient("confluence_cloud"))

    assert _names(tools) == ["confluence_cloud_tool"]
    assert builtin_loads == []


def test_a_blocked_type_is_skipped_even_when_it_is_a_local_mcp(builtin_loads):
    security.configure_blocklist(blocked_toolkits=["Jira"], blocked_tools={})

    tools = runtime_tools.get_tools([_toolkit("jira", LOCAL_MARK)], _McpClient("jira"))

    assert tools == []


def test_a_local_jira_with_a_governed_credential_slot_is_refused(builtin_loads):
    governed = _toolkit("jira", LOCAL_MARK, jira_configuration={SLOT_KEY: {"v": 1, "fields": ["api_key"]}})

    with pytest.raises(GovernedCredentialError) as refused:
        runtime_tools.get_tools([governed], _McpClient("jira"))

    assert refused.value.reason_code == "UNSUPPORTED_AUTH_MODE"


def test_local_and_unknown_servers_share_one_server_lookup(builtin_loads):
    client = _McpClient("jira", "memory", "my_server")

    tools = runtime_tools.get_tools(
        [_toolkit("jira", LOCAL_MARK), _toolkit("memory", LEGACY_MARK), _toolkit("my_server")], client)

    assert _names(tools) == ["jira_tool", "memory_tool", "my_server_tool"]
    assert client.lookups == 1


def test_the_toolkit_test_forwards_meta(monkeypatch):
    received = []
    monkeypatch.setattr(runtime_tools, "get_tools", lambda tools_list, *_a, **_k: received.extend(tools_list) or [])

    toolkit_utils.instantiate_toolkit_with_client(
        {"type": "jira", "toolkit_name": "jira", "settings": {}, "meta": LOCAL_MARK}, llm_client=object())

    assert received[0]["meta"] == LOCAL_MARK


def test_the_toolkit_test_of_a_local_jira_reaches_the_mcp_client(builtin_loads):
    config = {"type": "jira", "toolkit_name": "jira", "settings": {"selected_tools": []}, "meta": LOCAL_MARK}

    validated = EliteAClient._validate_toolkit_config(object(), config)
    tools = toolkit_utils.instantiate_toolkit_with_client(validated, llm_client=object(), elitea_client=_McpClient("jira"))

    assert _names(tools) == ["jira_tool"]
    assert builtin_loads == []
