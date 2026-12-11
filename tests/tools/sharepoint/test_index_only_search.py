"""The read tools of a SharePoint index build without a sign-in when only they are selected.

The vector store is a stub and every host is made up. The sign-in request of the toolkit stays in force for every
other selection.
"""
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired
from elitea_sdk.tools.sharepoint import SharepointToolkit
from elitea_sdk.tools.sharepoint.api_wrapper import SharepointApiWrapper

MODULE = "elitea_sdk.tools.sharepoint.api_wrapper"
SITE_URL = "https://example.sharepoint.com/sites/demo"
OAUTH_ENDPOINT = "https://login.example.com/tenant-id"
READ_TOOLS = ["list_indexes", "search_index", "stepback_search_index", "stepback_summary_index"]


class StubAdapter:
    """The vector adapter of the index: one index and no run in progress."""

    supports_run_staging = False

    def get_vectorstore_params(self, collection_name, connection_string=None):
        return {"collection_name": collection_name}

    def list_collections(self, _wrapper):
        return ["docs"]

    def get_pending_run_ids(self, _wrapper, _index_name):
        return []


class StubVectorStore:
    def __init__(self):
        self.calls = []

    def similarity_search_with_score(self, query, filter=None, k=10):
        self.calls.append(query)
        return [(Document(page_content="stubbed hit", metadata={"id": "d1", "source": "a.docx"}), 0.2)]


class StubLlm:
    def invoke(self, _messages):
        return AIMessage(content="rewritten query")


@pytest.fixture(name="vector_store")
def fixture_vector_store():
    store = StubVectorStore()
    with patch("elitea_sdk.runtime.tools.vectorstore_base.VectorStoreAdapterFactory.create_adapter",
               return_value=StubAdapter()), \
            patch("elitea_sdk.runtime.langchain.interfaces.llm_processor.get_vectorstore", return_value=store):
        yield store


@pytest.fixture(name="clients")
def fixture_clients():
    with patch(f"{MODULE}.SharepointGraphWrapper") as graph, patch(f"{MODULE}.SharepointRestWrapper") as rest:
        yield graph, rest


def oauth_config(**over):
    config = {"site_url": SITE_URL, "oauth_discovery_endpoint": OAUTH_ENDPOINT, "configuration_uuid": "cfg-1",
              "configuration_type": "sharepoint"}
    config.update(over)
    return config


def build(selected_tools, config=None, **kwargs):
    kwargs.setdefault("embedding_model", "embed-model")
    kwargs.setdefault("pgvector_configuration", {"connection_string": "postgresql://user:pass@example.com/db"})
    kwargs.setdefault("llm", StubLlm())
    return SharepointToolkit.get_toolkit(selected_tools=selected_tools, toolkit_name="sp",
                                         sharepoint_configuration=config or oauth_config(), **kwargs)


def build_without_sign_in(selected_tools, config=None, **kwargs):
    try:
        return build(selected_tools, config, **kwargs)
    except McpAuthorizationRequired as error:
        pytest.fail(f"the toolkit asked for a sign-in: {error}")


def tool_named(toolkit, name):
    return next(tool for tool in toolkit.get_tools() if tool.name == name)


def test_search_index_alone_reads_the_index_without_a_sign_in(vector_store, clients):
    toolkit = build_without_sign_in(["search_index"])

    assert [tool.name for tool in toolkit.get_tools()] == ["search_index"]
    result = tool_named(toolkit, "search_index").invoke({"query": "anything"})
    assert result[0]["page_content"] == "stubbed hit"
    assert vector_store.calls == ["anything"]
    assert [mock.called for mock in clients] == [False, False]


def test_stepback_search_index_alone_is_built_and_callable(vector_store, clients):
    toolkit = build_without_sign_in(["stepback_search_index"])

    assert [tool.name for tool in toolkit.get_tools()] == ["stepback_search_index"]
    result = tool_named(toolkit, "stepback_search_index").invoke({"query": "anything"})
    assert "stubbed hit" in result
    assert vector_store.calls == ["rewritten query"]
    assert [mock.called for mock in clients] == [False, False]


def test_stepback_summary_index_alone_answers_from_the_stubbed_hits(vector_store, clients):
    class RecordingLlm:
        def __init__(self):
            self.prompts = []

        def invoke(self, messages):
            content = messages[0].content
            self.prompts.append(content[0]["text"] if isinstance(content, list) else content)
            return AIMessage(content="summary answer" if len(self.prompts) > 1 else "rewritten query")

    llm = RecordingLlm()
    toolkit = build_without_sign_in(["stepback_summary_index"], llm=llm)

    assert [tool.name for tool in toolkit.get_tools()] == ["stepback_summary_index"]
    result = tool_named(toolkit, "stepback_summary_index").invoke({"query": "anything"})
    assert result == "summary answer"
    assert vector_store.calls == ["rewritten query"]
    assert "stubbed hit" in llm.prompts[-1]
    assert [mock.called for mock in clients] == [False, False]


@pytest.mark.parametrize("name", READ_TOOLS)
def test_each_read_tool_alone_is_built_alone(vector_store, clients, name):
    toolkit = build_without_sign_in([name])

    assert [tool.name for tool in toolkit.get_tools()] == [name]


def test_two_read_tools_build_exactly_those_two(vector_store, clients):
    toolkit = build_without_sign_in(["search_index", "list_indexes"])

    assert sorted(tool.name for tool in toolkit.get_tools()) == ["list_indexes", "search_index"]
    assert tool_named(toolkit, "list_indexes").invoke({}) == ["docs"]


def test_a_repeated_read_tool_still_builds(vector_store, clients):
    toolkit = build_without_sign_in(["search_index", "search_index"])

    assert [tool.name for tool in toolkit.get_tools()] == ["search_index"]


def test_the_sharepoint_clients_are_never_built_even_with_an_app_secret(vector_store, clients):
    toolkit = build_without_sign_in(["search_index"], oauth_config(client_id="app-id", client_secret="app-secret"))

    tool_named(toolkit, "search_index").invoke({"query": "anything"})
    assert [mock.called for mock in clients] == [False, False]


def test_the_index_reader_is_the_wrapper_of_those_tools(vector_store, clients):
    toolkit = build_without_sign_in(["search_index"])

    wrapper = tool_named(toolkit, "search_index").api_wrapper
    assert isinstance(wrapper, SharepointApiWrapper)
    assert type(wrapper) is not SharepointApiWrapper


@pytest.mark.parametrize("selected", [
    ["get_files_list"],
    [],
    None,
    ["check_for_changes"],
    ["search_index", "get_files_list"],
    ["search_index", "check_for_changes"],
    ["search_index", "index_data"],
    ["search_index", {"name": "search_index"}],
    ["search_index", None],
    ["SEARCH_INDEX"],
    "search_index",
], ids=["sharepoint-tool", "empty", "none", "change-check", "read-plus-sharepoint", "read-plus-change-check",
        "read-plus-index-data", "read-plus-dict", "read-plus-none", "other-case", "string"])
def test_every_other_selection_still_asks_for_a_sign_in(vector_store, clients, selected):
    with pytest.raises(McpAuthorizationRequired):
        build(selected)

    assert [mock.called for mock in clients] == [False, False]


@pytest.mark.parametrize("key", ["index_only", "index_reader", "selected_tools_mode"])
def test_no_setting_or_credential_key_turns_the_mode_on(vector_store, clients, key):
    with pytest.raises(McpAuthorizationRequired):
        build(["get_files_list"], oauth_config(**{key: True}), **{key: True})


def test_a_resolved_token_keeps_the_graph_backend_for_a_read_tool(vector_store, clients):
    graph, _rest = clients

    toolkit = build(["search_index"], tokens={f"cfg-1:{OAUTH_ENDPOINT}": "made-up-token"})

    wrapper = tool_named(toolkit, "search_index").api_wrapper
    assert type(wrapper) is SharepointApiWrapper
    assert graph.call_args.kwargs["token"] == "made-up-token"


def test_an_entra_delegated_credential_keeps_the_governed_path(vector_store, clients):
    graph, _rest = clients
    config = oauth_config(auth_mode="entra_delegated", access_token="released-made-up-token")

    toolkit = build(["search_index"], config)

    wrapper = tool_named(toolkit, "search_index").api_wrapper
    assert type(wrapper) is SharepointApiWrapper
    assert graph.call_args.kwargs["token"] == "released-made-up-token"


def test_an_entra_delegated_credential_without_a_token_still_refuses(vector_store, clients):
    from langchain_core.tools import ToolException

    config = oauth_config(auth_mode="entra_delegated")

    with pytest.raises(ToolException):
        build(["search_index"], config)


def test_a_missing_vector_configuration_drops_the_read_tools(vector_store, clients):
    toolkit = build(["search_index"], embedding_model=None, pgvector_configuration={})

    assert toolkit.get_tools() == []


def test_the_index_reader_has_no_backend_to_read_the_source(vector_store, clients):
    toolkit = build_without_sign_in(["search_index"])

    wrapper = tool_named(toolkit, "search_index").api_wrapper
    with pytest.raises(AttributeError):
        wrapper.get_files_list()
    assert [mock.called for mock in clients] == [False, False]
