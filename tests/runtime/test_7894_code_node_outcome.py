"""#7894: a code node whose code raises reports status=error, and the pipeline still goes on."""
from unittest.mock import patch

import pytest
import yaml
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver

from elitea_sdk.runtime.langchain.langraph_agent import create_graph
from elitea_sdk.runtime.tool_outcome import run_error_flag
from elitea_sdk.runtime.tools.application import Application

TRACEBACK = "Traceback (most recent call last):\n  File \"<exec>\", line 1\nValueError: boom"
FAILED = {"error": TRACEBACK, "status": "Execution failed", "execution_info": "Execution time: 0.01s"}
OK = {"result": "fine", "execution_info": "Execution time: 0.01s"}


class _FakeLLM:
    temperature = 0
    max_tokens = 100
    _get_model_default_parameters = {"temperature": 0, "max_tokens": 100}

    def bind_tools(self, tools, **kwargs):
        return self


def _pipeline(on_error="END", node_type="code"):
    code_node = {"id": "run_code", "type": "code", "code": {"type": "fixed", "value": "raise ValueError('boom')"},
                 "input": ["messages"], "output": ["res"]}
    child_node = {"id": "run_code", "type": "toolkit", "toolkit_name": "tk", "tool": "child_app",
                  "input": ["messages"], "output": ["res"],
                  "input_mapping": {"task": {"type": "fixed", "value": "go"}}}
    node = code_node if node_type == "code" else child_node
    node["condition"] = {
        "condition_input": ["last_tool_outcome"],
        "condition_definition": "{% if last_tool_outcome.status == 'error' %}" + on_error + "{% else %}after{% endif %}",
        "conditional_outputs": [on_error, "after"], "default_output": "END"}
    marker = {"type": "state_modifier", "input": ["messages"], "output": ["landed"], "transition": "END"}
    return yaml.dump({
        "name": "code-outcome", "entry_point": "run_code",
        "state": {"input": {"type": "str"}, "messages": {"type": "list"},
                  "res": {"type": "str"}, "landed": {"type": "str"}},
        "nodes": [node, {**marker, "id": "after", "template": "ok-branch"},
                  {**marker, "id": "handler", "template": "error-branch"}]})


def _sandbox(*results):
    """A sandbox tool that gives each result once, then repeats the last."""
    queue = list(results)
    return StructuredTool.from_function(
        func=lambda code: queue.pop(0) if len(queue) > 1 else queue[0],
        name="pyodide_sandbox", description="sandbox")


def _graph(results, tools=(), **kwargs):
    with patch("elitea_sdk.runtime.tools.sandbox.create_sandbox_tool", return_value=_sandbox(*results)):
        return create_graph(client=_FakeLLM(), yaml_schema=_pipeline(**kwargs), tools=list(tools), memory=MemorySaver())


def _invoke(graph):
    with run_error_flag() as holder:
        result = graph.invoke({"messages": [HumanMessage(content="go")]}, config={"configurable": {"thread_id": "t"}})
    return result, holder


@pytest.mark.parametrize("failure", [
    FAILED,
    {"status": "Execution failed"},
    {"error": "Error executing code: no runtime"},
])
def test_raising_code_node_reports_error_and_takes_the_error_branch(failure):
    result, holder = _invoke(_graph([failure], on_error="handler"))

    assert result["last_tool_outcome"]["status"] == "error"
    assert result["landed"] == "error-branch"
    assert "error" not in holder


def test_output_variable_still_holds_the_traceback():
    result, _ = _invoke(_graph([FAILED], on_error="handler"))

    assert result["res"] == TRACEBACK
    assert result["last_tool_outcome"]["message"] == TRACEBACK


def test_clean_run_reports_success():
    result, _ = _invoke(_graph([OK], on_error="handler"))

    assert result["last_tool_outcome"]["status"] == "success"
    assert result["landed"] == "ok-branch"


def test_retry_loop_that_succeeds_does_not_fail_the_run():
    result, holder = _invoke(_graph([FAILED, FAILED, OK], on_error="run_code"))

    assert result["res"] == "fine"
    assert result["last_tool_outcome"]["status"] == "success"
    assert "error" not in holder


def _child(graph):
    return Application(name="child_app", description="child", application=graph, client=None, is_subgraph=True,
                       metadata={"toolkit_type": "application", "toolkit_name": "tk", "tool_name": "child_app"})


def _run_parent_of(child_graph):
    return _invoke(_graph([OK], tools=[_child(child_graph)], node_type="child", on_error="handler"))[0]


def _failing_tool():
    def fail(task):
        raise RuntimeError("no connection")
    return StructuredTool.from_function(
        func=fail, name="child_app", description="fails",
        metadata={"toolkit_type": "jira", "toolkit_name": "tk", "tool_name": "child_app"})


def test_a_child_that_ends_on_a_failed_tool_fails_the_parent_node():
    result = _run_parent_of(_graph([OK], tools=[_failing_tool()], node_type="child"))

    assert result["last_tool_outcome"]["status"] == "error"
    assert "no connection" in result["last_tool_outcome"]["message"]
    assert result["landed"] == "error-branch"


def test_a_code_error_the_child_handled_does_not_fail_the_parent_node():
    result = _run_parent_of(_graph([FAILED], on_error="handler"))

    assert result["last_tool_outcome"]["status"] == "success"
    assert result["landed"] == "ok-branch"


def test_a_tool_error_the_child_answered_does_not_fail_the_parent_node():
    response = {"messages": [HumanMessage(content="go"), AIMessage(content="Used the cached data instead")],
                "last_tool_outcome": {"status": "error", "message": "no connection"}}
    result = _run_parent_of(RunnableLambda(lambda *_a, **_k: response))

    assert result["last_tool_outcome"]["status"] == "success"
    assert result["landed"] == "ok-branch"
