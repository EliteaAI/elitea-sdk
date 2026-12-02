"""A rejected credential is told apart from other tool errors and kept for the run (#7832).

The predicate reads only structured signals; every site that turns a tool exception into an outcome marks it; the
run-error holder keeps the rejection next to the first error and clears it only for the same toolkit's tool; Code
Mode reads failures from outcomes, hands them to the enclosing sink and never pays a model rewrite.
"""
import asyncio

import pytest
from github import BadCredentialsException, GithubException, RateLimitExceededException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool, ToolException
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, ValidationError

from elitea_sdk.runtime.langchain.assistant import Assistant
from elitea_sdk.runtime.middleware.strategies import LoggingStrategy, TransformErrorStrategy
from elitea_sdk.runtime.middleware.tool_exception_handler import (
    ToolExceptionHandlerMiddleware,
    swarm_handle_tool_errors,
)
from elitea_sdk.runtime.tool_outcome import (
    HOLDER_CREDENTIAL_KEY,
    PROVIDER_CATEGORY_ATTR,
    ToolOutcome,
    ToolResultStatus,
    credential_rejected,
    note_run_error,
    outcome_sink,
    resolve_run_error,
    run_error_flag,
)
from elitea_sdk.runtime import tool_outcome
from elitea_sdk.runtime.toolkits import security
from elitea_sdk.runtime.tools.code_mode import BridgeDispatcher, CodeModeStubs, read_code_mode_limits
from elitea_sdk.runtime.tools.function import FunctionTool
from elitea_sdk.runtime.tools.lazy_tools import ToolRegistry
from elitea_sdk.runtime.tools.tool_binding import build_tool_binding_plan
from elitea_sdk.tools.exceptions import CredentialRejected

BAD_CREDENTIALS = {"message": "Bad credentials", "documentation_url": "https://docs.github.com/rest"}


class AuthenticationError(Exception):
    """Stands in for openai.AuthenticationError, matched by class name."""


class _Response:
    """A requests/httpx response carrying only a status."""

    def __init__(self, status_code):
        self.status_code = status_code


class _HttpError(Exception):
    """An HTTP client error that keeps the response, as requests.HTTPError does."""

    def __init__(self, status_code):
        super().__init__(f"{status_code} Client Error")
        self.response = _Response(status_code)


class _Args(BaseModel):
    """A schema whose only field takes text."""
    item: str


def _raised_inside(cause, wrapper):
    """The exception a toolkit raises inside the except block of cause, chained as Python chains it there."""
    try:
        try:
            raise cause
        except Exception as caught:
            raise wrapper(f"Failed to get issue: {caught}")
    except Exception as raised:
        return raised


def _hidden_cause():
    """A 401 behind `raise ... from None`, which the raiser judged misleading."""
    try:
        try:
            raise BadCredentialsException(401, BAD_CREDENTIALS)
        except Exception:
            raise ToolException("Failed to get issue") from None
    except Exception as raised:
        return raised


def _provider_categorised():
    """A provider error carrying its machine-readable category."""
    error = RuntimeError("provider refused the key")
    setattr(error, PROVIDER_CATEGORY_ATTR, "authentication_error")
    return error


def _validation_error():
    """A pydantic error whose rejected input is the text 'bad credentials'."""
    try:
        _Args.model_validate({"item": ["bad credentials"]})
    except ValidationError as error:
        return error


@pytest.mark.parametrize("make_error", [
    lambda: _raised_inside(GithubException(401, BAD_CREDENTIALS), ToolException),
    lambda: _raised_inside(_HttpError(401), ToolException),
    lambda: CredentialRejected("the service refused the key"),
    lambda: _raised_inside(CredentialRejected("refused"), ToolException),
    lambda: BadCredentialsException(401, BAD_CREDENTIALS),
    lambda: AuthenticationError("invalid api key"),
    _provider_categorised,
], ids=["401-through-context", "401-on-response", "credential-rejected", "credential-rejected-wrapped",
        "bad-credentials", "authentication-error-name", "provider-category"])
def test_a_refused_credential_is_recognised_from_structured_signals(make_error):
    assert credential_rejected(make_error()) is True


@pytest.mark.parametrize("make_error", [
    lambda: _raised_inside(GithubException(403, {"message": "Resource not accessible"}), ToolException),
    lambda: RateLimitExceededException(403, {"message": "API rate limit exceeded"}),
    lambda: _raised_inside(GithubException(404, {"message": "Not Found"}), ToolException),
    lambda: TimeoutError("timed out"),
    _hidden_cause,
    lambda: _raised_inside(GithubException(404, {"message": "Not Found"}),
                           lambda text: ToolException(f"Failed to retrieve artifact 'invalid credentials.md': {text}")),
    _validation_error,
], ids=["403", "quota-403", "404", "timeout", "from-none", "words-in-a-404", "words-in-validation-input"])
def test_other_failures_and_words_in_messages_are_not_a_rejection(make_error):
    assert credential_rejected(make_error()) is False


def _github_tool(func, name="get_issue", toolkit_id=7, toolkit_name="Org-A"):
    """A GitHub tool as the toolkit loader builds it, with the row id and the name the owner chose."""
    return StructuredTool.from_function(
        func=func, name=name, description="Read an issue.", args_schema=_Args,
        metadata={"toolkit_type": "github", "toolkit_name": toolkit_name, "toolkit_id": toolkit_id, "tool_name": name},
    )


def _revoked(item):
    """A GitHub call whose PAT was revoked."""
    raise _raised_inside(BadCredentialsException(401, BAD_CREDENTIALS), ToolException)


def _not_found(item):
    """A GitHub call on a missing issue."""
    raise _raised_inside(GithubException(404, {"message": "Not Found"}), ToolException)


def _wrapped(tool, strategies=None):
    """The tool as an agent or a pipeline node gets it: behind the tool-exception middleware."""
    middleware = ToolExceptionHandlerMiddleware(strategies=strategies or [LoggingStrategy()])
    return middleware.wrap_tool(tool)


def test_the_middleware_marks_the_outcome_with_the_toolkit_identity():
    with run_error_flag() as holder, outcome_sink() as sink:
        _wrapped(_github_tool(_revoked)).invoke({"item": "1"})

    assert sink[-1].status is ToolResultStatus.ERROR
    assert sink[-1].credential_rejected is True
    assert (sink[-1].toolkit_id, sink[-1].toolkit_name) == (7, "Org-A")
    assert holder[HOLDER_CREDENTIAL_KEY] == {"toolkit_id": 7, "toolkit": "Org-A", "tool": "get_issue"}


def test_the_middleware_leaves_a_404_unmarked():
    with run_error_flag() as holder, outcome_sink() as sink:
        _wrapped(_github_tool(_not_found)).invoke({"item": "1"})

    assert sink[-1].credential_rejected is False
    assert "error" in holder
    assert HOLDER_CREDENTIAL_KEY not in holder


def test_the_swarm_handler_marks_a_rejection():
    error = _raised_inside(BadCredentialsException(401, BAD_CREDENTIALS), ToolException)

    with run_error_flag() as holder, outcome_sink() as sink:
        swarm_handle_tool_errors(error)

    assert sink[-1].credential_rejected is True
    assert holder[HOLDER_CREDENTIAL_KEY]["tool"] == ""


def test_a_pipeline_node_whose_tool_was_not_wrapped_marks_a_rejection():
    node = FunctionTool(
        name="issue_node", tool=_github_tool(_revoked),
        input_mapping={"item": {"type": "fixed", "value": "1"}}, input_variables=[], output_variables=["issue"],
    )

    with run_error_flag() as holder:
        node.invoke({})

    assert holder[HOLDER_CREDENTIAL_KEY] == {"toolkit_id": 7, "toolkit": "Org-A", "tool": "get_issue"}


class _Runtime:
    """The minimum the assistant asks of the platform client."""

    def get_mcp_toolkits(self):
        """No MCP toolkits."""
        return []


class _ScriptedLLM:
    """Asks for the given tool names one per turn, then answers."""
    temperature = 0
    max_tokens = 1000
    _get_model_default_parameters = {'temperature': 0, 'max_tokens': 1000}

    def __init__(self, tool_names):
        self.tool_names = list(tool_names)

    def bind_tools(self, tools, **kwargs):
        """The model sees the tools; the script ignores them."""
        return self

    def invoke(self, messages, config=None):
        """The next scripted call, or the final answer once every call has a result."""
        done = sum(isinstance(m, ToolMessage) for m in messages)
        if done >= len(self.tool_names):
            return AIMessage(content='FINAL')
        return AIMessage(content='', tool_calls=[
            {'name': self.tool_names[done], 'args': {'item': 'x'}, 'id': f'call-{done}'},
        ])


def _agent_run(tool_names, tools, middleware=True):
    """One agent run over the tools; returns the run-error holder."""
    assistant = Assistant(
        elitea=_Runtime(),
        data={'instructions': 'Use tools', 'tools': [], 'meta': {}},
        client=_ScriptedLLM(tool_names),
        tools=tools,
        memory=MemorySaver(),
        app_type='predict',
        middleware=[ToolExceptionHandlerMiddleware(strategies=[LoggingStrategy()])] if middleware else [],
    )
    with run_error_flag() as holder:
        assistant.runnable().invoke(
            {'messages': [HumanMessage(content='go')]}, config={'configurable': {'thread_id': 't'}},
        )
    return holder


def test_an_agent_that_explains_a_rejection_keeps_it_for_the_run():
    holder = _agent_run(['get_issue'], [_github_tool(_revoked)])

    assert holder[HOLDER_CREDENTIAL_KEY]["toolkit"] == "Org-A"


def test_a_rejection_that_escaped_the_middleware_is_marked_by_the_agent_loop():
    holder = _agent_run(['get_issue'], [_github_tool(_revoked)], middleware=False)

    assert holder[HOLDER_CREDENTIAL_KEY] == {"toolkit_id": 7, "toolkit": "Org-A", "tool": "get_issue"}


def _flaky_once():
    """A tool whose first call meets a refused key and whose second succeeds."""
    calls = []

    def flaky(item):
        calls.append(item)
        if len(calls) == 1:
            _revoked(item)
        return "issue"
    return flaky


def test_a_later_success_of_the_same_toolkit_clears_the_rejection():
    holder = _agent_run(['get_issue', 'get_issue'], [_github_tool(_flaky_once())])

    assert HOLDER_CREDENTIAL_KEY not in holder


def _two_toolkits(dead, healthy):
    """Two GitHub toolkits exposing the same tool name, so the model sees aliases."""
    tools = [
        _github_tool(dead, toolkit_id=8, toolkit_name="Org-B"),
        _github_tool(healthy, toolkit_id=7, toolkit_name="Org-A"),
    ]
    aliases = {plan_tool.metadata["toolkit_id"]: plan_tool.name
               for plan_tool in build_tool_binding_plan(tools).provider_tools}
    return tools, aliases


def test_a_healthy_toolkit_with_the_same_tool_name_does_not_clear_a_dead_one():
    tools, aliases = _two_toolkits(_revoked, lambda item: "issue")

    holder = _agent_run([aliases[8], aliases[7]], tools)

    assert holder[HOLDER_CREDENTIAL_KEY]["toolkit_id"] == 8


def test_an_aliased_retry_of_the_same_toolkit_clears_the_rejection():
    tools, aliases = _two_toolkits(_flaky_once(), lambda item: "issue")

    holder = _agent_run([aliases[8], aliases[8]], tools)

    assert aliases[8] != "get_issue"
    assert HOLDER_CREDENTIAL_KEY not in holder


def _rejection(tool="get_issue", toolkit_id=7):
    """The outcome the middleware builds for a refused key."""
    return ToolOutcome(status=ToolResultStatus.ERROR, message="Bad credentials", tool_name=tool,
                       toolkit_type="github", toolkit_name="Org-A", toolkit_id=toolkit_id, credential_rejected=True)


def test_a_harmless_first_error_does_not_hide_a_later_rejection():
    with run_error_flag() as holder:
        note_run_error(ToolOutcome(status=ToolResultStatus.ERROR, message="Not Found", tool_name="get_file"))
        note_run_error(_rejection())

    assert holder["error"]["tool"] == "get_file"
    assert holder[HOLDER_CREDENTIAL_KEY]["tool"] == "get_issue"


@pytest.mark.parametrize("held_id, success_id, cleared", [
    (7, 7, True),
    (7, "7", True),
    (8, 7, False),
    (None, 7, False),
    (7, None, False),
], ids=["same-id", "int-and-str-id", "other-toolkit", "no-held-id", "no-success-id"])
def test_only_the_same_toolkit_clears_a_rejection(held_id, success_id, cleared):
    with run_error_flag() as holder:
        note_run_error(_rejection(toolkit_id=held_id))
        resolve_run_error("get_issue", "github", success_id)

    assert (HOLDER_CREDENTIAL_KEY not in holder) is cleared


@pytest.fixture
def clean_security():
    """Code Mode reads the process-wide blocklist and sensitive list; start each test clean."""
    security.reset_blocklist()
    security.reset_sensitive_tools()
    yield
    security.reset_blocklist()
    security.reset_sensitive_tools()


def _dispatcher(tools):
    """The Code Mode bridge over the given tools."""
    return BridgeDispatcher(CodeModeStubs(ToolRegistry.from_tools(tools)), None, read_code_mode_limits(), None)


def _counting_rewrite(monkeypatch):
    """Count the model rewrites the transform strategy makes, without calling a model."""
    rewrites = []

    def rewrite(self, context):
        rewrites.append(context.tool_name)
        return "rewritten"
    monkeypatch.setattr(TransformErrorStrategy, "_generate_llm_error", rewrite)
    return rewrites


def test_code_mode_refuses_a_rejected_call_and_hands_the_outcome_on(clean_security):
    dispatcher = _dispatcher([_wrapped(_github_tool(_revoked))])

    with run_error_flag() as holder, outcome_sink() as enclosing:
        with pytest.raises(RuntimeError, match="Org_A.get_issue failed"):
            asyncio.run(dispatcher("Org_A.get_issue", '{"item": "1"}'))

    assert [o.credential_rejected for o in enclosing] == [True]
    assert holder[HOLDER_CREDENTIAL_KEY]["toolkit"] == "Org-A"


def test_code_mode_failing_calls_never_wait_on_a_model_rewrite(clean_security, monkeypatch):
    rewrites = _counting_rewrite(monkeypatch)
    strategies = [TransformErrorStrategy(llm=object()), LoggingStrategy()]
    dispatcher = _dispatcher([_wrapped(_github_tool(_not_found), strategies)])

    for number in range(3):
        with pytest.raises(RuntimeError, match="Org_A.get_issue failed"):
            asyncio.run(dispatcher("Org_A.get_issue", f'{{"item": "{number}"}}'))

    assert rewrites == []


def test_the_template_switch_does_not_reach_a_direct_call_running_alongside(clean_security, monkeypatch):
    rewrites = _counting_rewrite(monkeypatch)
    strategies = [TransformErrorStrategy(llm=object()), LoggingStrategy()]
    program_tool = _wrapped(_github_tool(_not_found), strategies)
    direct_tool = _wrapped(_github_tool(_not_found, name="get_pull_request"), strategies)
    dispatcher = _dispatcher([program_tool])

    async def program_call():
        """A failing call made by a running program."""
        with pytest.raises(RuntimeError, match="Org_A.get_issue failed"):
            await dispatcher("Org_A.get_issue", '{"item": "1"}')

    async def both():
        """The program call and a direct agent call at the same time."""
        await asyncio.gather(program_call(), direct_tool.ainvoke({"item": "2"}))

    asyncio.run(both())

    assert rewrites == ["get_pull_request"]


def _flaky_once_with(error_raiser):
    """A tool whose first call fails through error_raiser and whose second succeeds."""
    calls = []

    def flaky(item):
        calls.append(item)
        if len(calls) == 1:
            error_raiser(item)
        return "issue"
    return flaky


def _crashes(item):
    """A tool failure the middleware would not word, as when the error escapes it."""
    raise RuntimeError("connection dropped")


def test_another_toolkits_success_does_not_clear_a_held_error():
    tools, aliases = _two_toolkits(lambda item: "issue", _not_found)

    holder = _agent_run([aliases[7], aliases[8]], tools)

    assert holder["error"]["toolkit_id"] == 7


@pytest.mark.parametrize("held_id, success_id, cleared", [
    (7, 7, True),
    (7, "7", True),
    (7, 8, False),
    (None, 8, True),
    (7, None, True),
], ids=["same-id", "int-and-str-id", "other-toolkit", "no-held-id", "no-success-id"])
def test_a_held_error_is_cleared_unless_the_success_is_known_to_be_another_toolkits(held_id, success_id, cleared):
    with run_error_flag() as holder:
        note_run_error(ToolOutcome(status=ToolResultStatus.ERROR, message="Not Found", tool_name="get_issue",
                                   toolkit_type="github", toolkit_id=held_id))
        resolve_run_error("get_issue", "github", success_id)

    assert ("error" not in holder) is cleared


def test_an_aliased_error_that_escaped_the_middleware_is_cleared_by_a_later_success():
    tools, aliases = _two_toolkits(_flaky_once_with(_crashes), lambda item: "issue")

    holder = _agent_run([aliases[8], aliases[8]], tools, middleware=False)

    assert aliases[8] != "get_issue"
    assert "error" not in holder


def test_clearing_one_toolkits_rejection_keeps_another_toolkits():
    with run_error_flag() as holder:
        note_run_error(_rejection(tool="get_issue", toolkit_id=1))
        note_run_error(_rejection(tool="list_branches_in_repo", toolkit_id=2))
        resolve_run_error("get_issue", "github", 1)

    assert holder[HOLDER_CREDENTIAL_KEY]["toolkit_id"] == 2
    assert holder[HOLDER_CREDENTIAL_KEY]["tool"] == "list_branches_in_repo"


def test_clearing_every_held_rejection_leaves_none():
    with run_error_flag() as holder:
        note_run_error(_rejection(tool="get_issue", toolkit_id=1))
        note_run_error(_rejection(tool="list_branches_in_repo", toolkit_id=2))
        resolve_run_error("list_branches_in_repo", "github", 2)
        resolve_run_error("get_issue", "github", 1)

    assert HOLDER_CREDENTIAL_KEY not in holder


class _RecordingLock:
    """Stands in for the record lock and snapshots the holder when it is taken and when it is released."""

    def __init__(self, holder):
        self.holder = holder
        self.held = False
        self.on_enter = []
        self.on_exit = []

    def __enter__(self):
        self.on_enter.append(dict(self.holder))
        self.held = True
        return self

    def __exit__(self, *exc):
        self.held = False
        self.on_exit.append(dict(self.holder))
        return False


REJECTIONS_KEY = "credential_rejections"


def test_holding_and_clearing_a_rejection_both_run_under_the_record_lock(monkeypatch):
    with run_error_flag() as holder:
        lock = _RecordingLock(holder)
        monkeypatch.setattr(tool_outcome, "_CREDENTIAL_RECORD_LOCK", lock)
        note_run_error(_rejection(tool="get_issue", toolkit_id=1))
        resolve_run_error("get_issue", "github", 1)

    hold_enter, clear_enter = lock.on_enter
    hold_exit, clear_exit = lock.on_exit
    assert REJECTIONS_KEY not in hold_enter and HOLDER_CREDENTIAL_KEY not in hold_enter
    assert REJECTIONS_KEY in hold_exit and HOLDER_CREDENTIAL_KEY in hold_exit
    assert REJECTIONS_KEY in clear_enter and HOLDER_CREDENTIAL_KEY in clear_enter
    assert REJECTIONS_KEY not in clear_exit and HOLDER_CREDENTIAL_KEY not in clear_exit


def test_clearing_one_of_two_rejections_rewrites_the_record_under_the_lock(monkeypatch):
    with run_error_flag() as holder:
        lock = _RecordingLock(holder)
        monkeypatch.setattr(tool_outcome, "_CREDENTIAL_RECORD_LOCK", lock)
        note_run_error(_rejection(tool="get_issue", toolkit_id=1))
        note_run_error(_rejection(tool="get_issue", toolkit_id=2))
        resolve_run_error("get_issue", "github", 1)

    clear_exit = lock.on_exit[-1]
    assert [held["toolkit_id"] for held in clear_exit[REJECTIONS_KEY]] == [2]
    assert clear_exit[HOLDER_CREDENTIAL_KEY]["toolkit_id"] == 2


class _WatchedHolder(dict):
    """A run-error record that notes, for each read of the rejection list, whether the record lock was held."""

    def __init__(self):
        super().__init__()
        self.lock = None
        self.list_reads_under_lock = []

    def get(self, key, default=None):
        """Note the lock state on a read of the rejection list."""
        if key == REJECTIONS_KEY:
            self.list_reads_under_lock.append(self.lock.held)
        return super().get(key, default)


def test_clearing_reads_the_rejection_list_under_the_lock(monkeypatch):
    holder = _WatchedHolder()
    holder.lock = _RecordingLock(holder)
    monkeypatch.setattr(tool_outcome, "_CREDENTIAL_RECORD_LOCK", holder.lock)
    token = tool_outcome._RUN_ERROR_FLAG.set(holder)
    try:
        note_run_error(_rejection(tool="get_issue", toolkit_id=1))
        resolve_run_error("get_issue", "github", 1)
    finally:
        tool_outcome._RUN_ERROR_FLAG.reset(token)

    assert holder.list_reads_under_lock == [True]


def test_after_a_clear_the_run_reads_the_first_rejection_still_held():
    with run_error_flag() as holder:
        for toolkit_id in (1, 2, 3):
            note_run_error(_rejection(tool="get_issue", toolkit_id=toolkit_id))
        resolve_run_error("get_issue", "github", 1)

    assert holder[HOLDER_CREDENTIAL_KEY]["toolkit_id"] == 2
