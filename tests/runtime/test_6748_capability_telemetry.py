"""What a discovery turn tells the worker's usage rows (#6748, D10): how a discovered tool's toolkit was offered, and
one event naming what the prompt offered and the turn did not use."""
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from elitea_sdk.runtime.langchain.constants import (
    CAPABILITY_UNUSED_EVENT,
    DISCOVERED_TOOLKIT_REFUSALS,
    LOAD_TOOLKIT_AGENT_REFERENCE,
    LOAD_TOOLKIT_CONVERSATION_LIMIT,
    LOAD_TOOLKIT_SUCCESS_HEADER,
    LOAD_TOOLKIT_TURN_LIMIT,
    LOAD_TOOLKIT_UNKNOWN_REFERENCE,
    RUN_AGENT_CONVERSATION_LIMIT,
    RUN_AGENT_FETCH_REFUSALS,
    RUN_AGENT_MISSING_VARIABLES,
    RUN_AGENT_TOOLKIT_REFERENCE,
    RUN_AGENT_TURN_LIMIT,
    RUN_AGENT_UNKNOWN_REFERENCE,
    RUN_AGENT_UNKNOWN_VARIABLES,
)
from elitea_sdk.runtime.tools.capability_outcomes import call_outcome
from elitea_sdk.runtime.tools.capability_tools import CapabilityRegistry, SearchCapabilitiesTool
from elitea_sdk.runtime.tools.skill_tools import SkillRegistry
from tests.runtime.fixtures_6748_shipped_skill_turns import RecordingChat
from tests.runtime.test_6748_discovered_toolkits import (
    GITHUB,
    JIRA,
    PROJECT_ID,
    FakeToolkits,
    Fetcher,
    _capabilities,
    _invoke,
    _load,
    _node,
    _step,
)
from tests.runtime.test_6748_run_agent import DRAFTER, ToolStarts

PULL_REQUESTS = {'ref': 'toolkit:140', 'kind': 'toolkit', 'id': 140, 'project_id': PROJECT_ID,
                 'name': 'Pull Requests', 'description': 'Lists the pull requests merged in a sprint for release notes.',
                 'toolkit_type': 'github', 'tool_names': ['get_issue', 'create_issue']}
RELEASE_AGENT = {**DRAFTER, 'description': 'Drafts release notes from the pull requests merged this sprint.'}
SUGGESTION_MODE = {'list_max_entries': 0}


class CustomEvents(BaseCallbackHandler):
    def __init__(self):
        self.events = []

    def on_custom_event(self, name, data, *, run_id, **kwargs):
        self.events.append((name, data))


def _invoke_in_a_run(node, configurable, callbacks):
    """Invoke the node inside a parent run, as the graph does, so its custom events have a run to belong to."""
    RunnableLambda(lambda state, config: node.invoke(state, config)).invoke(
        {'messages': []}, {'configurable': configurable, 'callbacks': callbacks})


def _turn(*steps, entries=(DRAFTER, GITHUB, JIRA), settings=None, chat_history=()):
    """One discovery turn with the given model steps; returns the custom events and the tool starts it produced."""
    events, starts = CustomEvents(), ToolStarts()
    llm = RecordingChat(messages=iter([*steps, AIMessage(content='finished')]), seen=[], bound_tools=[])
    configurable = {'thread_id': 'parent', 'project_capabilities': _capabilities(list(entries), **(settings or {})),
                    'capability_fetcher': Fetcher(entries=(GITHUB, JIRA, PULL_REQUESTS))}
    _invoke_in_a_run(_node(llm, FakeToolkits(), chat_history=list(chat_history)), configurable, [events, starts])
    return events.events, starts.starts


def _unused_events(events):
    return [data for name, data in events if name == CAPABILITY_UNUSED_EVENT]


def _via(starts, tool_name='get_issue'):
    return next(start for start in starts if start['name'] == tool_name)['metadata'].get('discovered_via')


def test_a_listed_toolkit_s_tools_say_they_were_listed():
    _events, starts = _turn(_step(_load('toolkit:135')), _step(_invoke('toolkit:135', 'get_issue', {'issue_number': 1})))

    assert _via(starts) == 'listed'


def test_a_suggested_toolkit_s_tools_say_they_were_suggested():
    _events, starts = _turn(_step(_load('toolkit:140')), _step(_invoke('toolkit:140', 'get_issue', {'issue_number': 1})),
                            entries=(RELEASE_AGENT, GITHUB, PULL_REQUESTS), settings=SUGGESTION_MODE)

    assert _via(starts) == 'suggested'


def test_a_searched_toolkit_s_tools_say_they_were_searched():
    search = {'id': 'search-1', 'name': 'search_capabilities', 'args': {'query': 'Jira access'}}
    _events, starts = _turn(_step(search), _step(_load('toolkit:136')),
                            _step(_invoke('toolkit:136', 'get_issue', {'issue_number': 1})), settings=SUGGESTION_MODE)

    assert _via(starts) == 'searched'


def test_a_toolkit_the_run_never_offered_carries_its_reference_only():
    _events, starts = _turn(_step(_load('toolkit:136')), _step(_invoke('toolkit:136', 'get_issue', {'issue_number': 1})),
                            settings=SUGGESTION_MODE)

    metadata = next(start for start in starts if start['name'] == 'get_issue')['metadata']
    assert metadata.get('discovered_ref') == 'toolkit:136' and 'discovered_via' not in metadata


def test_a_listed_turn_reports_only_how_many_listed_entities_went_unused():
    events, _starts = _turn(_step(_load('toolkit:135')))

    assert _unused_events(events) == [{'offered_by': 'listed', 'offered': 3, 'unused': 2}]


def test_a_suggested_turn_names_the_suggested_references_it_did_not_use():
    events, _starts = _turn(entries=(RELEASE_AGENT, GITHUB, PULL_REQUESTS), settings=SUGGESTION_MODE)

    assert _unused_events(events) == [{'offered_by': 'suggested', 'offered': 2, 'unused': 2,
                                       'refs': ['agent:42', 'toolkit:140']}]


def test_a_reference_used_by_any_discovery_call_of_the_turn_counts_as_used():
    events, _starts = _turn(_step(_load('toolkit:140')), entries=(RELEASE_AGENT, GITHUB, PULL_REQUESTS),
                            settings=SUGGESTION_MODE)

    assert _unused_events(events) == [{'offered_by': 'suggested', 'offered': 2, 'unused': 1, 'refs': ['agent:42']}]


def test_a_call_of_an_earlier_turn_does_not_count_as_used_in_this_one():
    earlier = [HumanMessage(content='earlier'), _step(_load('toolkit:140', 'old')), AIMessage(content='done')]

    events, _starts = _turn(entries=(RELEASE_AGENT, GITHUB, PULL_REQUESTS), settings=SUGGESTION_MODE, chat_history=earlier)

    assert _unused_events(events)[0]['refs'] == ['agent:42', 'toolkit:140']


def test_a_turn_that_used_everything_it_offered_reports_nothing():
    events, _starts = _turn(_step(_load('toolkit:140')), entries=(GITHUB, PULL_REQUESTS), settings=SUGGESTION_MODE)

    assert _unused_events(events) == []


def test_a_turn_without_discovery_reports_nothing():
    events = CustomEvents()
    llm = RecordingChat(messages=iter([AIMessage(content='finished')]), seen=[], bound_tools=[])

    _invoke_in_a_run(_node(llm, FakeToolkits()), {'thread_id': 'parent'}, [events])

    assert _unused_events(events.events) == []


def test_the_success_header_keeps_the_leading_words_elitea_core_counts_loads_by():
    assert LOAD_TOOLKIT_SUCCESS_HEADER.format(ref='toolkit:7').startswith('Toolkit toolkit:7 is loaded.')


# --- outcomes of the discovery calls, as the worker's usage rows record them ----------------------------------------

@pytest.mark.parametrize('message, code', [
    *((message, code) for code, message in RUN_AGENT_FETCH_REFUSALS.items()),
    *((message, code) for code, message in DISCOVERED_TOOLKIT_REFUSALS.items()),
    (RUN_AGENT_UNKNOWN_REFERENCE, 'unknown_reference'), (LOAD_TOOLKIT_UNKNOWN_REFERENCE, 'unknown_reference'),
    (RUN_AGENT_TOOLKIT_REFERENCE, 'wrong_kind'), (LOAD_TOOLKIT_AGENT_REFERENCE, 'wrong_kind'),
    (RUN_AGENT_UNKNOWN_VARIABLES.format(names='x', declared='y'), 'unknown_variables'),
    (RUN_AGENT_MISSING_VARIABLES.format(names='version'), 'missing_variables'),
    (RUN_AGENT_TURN_LIMIT, 'turn_limit'), (LOAD_TOOLKIT_TURN_LIMIT, 'turn_limit'),
    (RUN_AGENT_CONVERSATION_LIMIT, 'conversation_limit'), (LOAD_TOOLKIT_CONVERSATION_LIMIT, 'conversation_limit'),
])
def test_every_refusal_of_run_agent_and_load_toolkit_has_its_own_code(message, code):
    assert call_outcome('run_agent', message, failed=True) == {'outcome': code}
    assert call_outcome('load_toolkit', f'Error executing load_toolkit: {message}', failed=True) == {'outcome': code}


def test_a_failure_that_is_no_refusal_is_an_error():
    assert call_outcome('run_agent', 'Traceback: boom', failed=True) == {'outcome': 'error'}


def test_a_call_that_ran_is_ok():
    assert call_outcome('run_agent', 'The notes are drafted.', failed=False) == {'outcome': 'ok'}
    assert call_outcome('load_toolkit', LOAD_TOOLKIT_SUCCESS_HEADER.format(ref='toolkit:1'), failed=False) == {
        'outcome': 'ok'}


def test_a_search_reports_how_many_entries_it_returned_and_when_it_found_nothing():
    search = SearchCapabilitiesTool(registry=CapabilityRegistry.from_sources(
        _capabilities([GITHUB, PULL_REQUESTS]), SkillRegistry.from_sources([], [])))

    found = search.invoke({'queries': ['pull requests merged in a sprint', 'nothing like this']})
    missed = search.invoke({'query': 'zebra'})

    assert call_outcome('search_capabilities', found, failed=False) == {'outcome': 'ok', 'results': 1}
    assert call_outcome('search_capabilities', missed, failed=False) == {'outcome': 'no_result', 'results': 0}
    assert call_outcome('search_capabilities', search.invoke({}), failed=False) == {'outcome': 'no_query', 'results': 0}


def test_a_toolkit_loaded_before_it_was_searched_says_it_was_searched_once_it_was():
    search = {'id': 'search-1', 'name': 'search_capabilities', 'args': {'query': 'Jira access'}}
    first = _invoke('toolkit:136', 'get_issue', {'issue_number': 1})
    second = {**_invoke('toolkit:136', 'get_issue', {'issue_number': 2}), 'id': 'invoke-2'}
    _events, starts = _turn(_step(_load('toolkit:136')), _step(first), _step(search), _step(second),
                            settings=SUGGESTION_MODE)

    assert [start['metadata'].get('discovered_via') for start in starts if start['name'] == 'get_issue'] == [
        None, 'searched']
