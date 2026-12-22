"""run_agent: a discovered agent or pipeline, called by reference, runs as an attached agent does (#6748, step 4)."""
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt

from elitea_sdk.runtime.clients.client import EliteAClient
from elitea_sdk.runtime.exceptions import BudgetExceededError, InputGuardrailBlocked
from elitea_sdk.runtime.langchain.assistant import Assistant
from elitea_sdk.runtime.langchain.constants import (
    RUN_AGENT_ANSWER_NOTE,
    RUN_AGENT_CONVERSATION_LIMIT,
    RUN_AGENT_FETCH_REFUSALS,
    RUN_AGENT_MISSING_VARIABLES,
    RUN_AGENT_TOOLKIT_REFERENCE,
    RUN_AGENT_TURN_LIMIT,
    RUN_AGENT_UNKNOWN_REFERENCE,
    RUN_AGENT_UNKNOWN_VARIABLES,
)
from elitea_sdk.runtime.langchain.langraph_agent import LangGraphAgentRunnable
from elitea_sdk.runtime.langchain.utils import EMPTY_SUCCESSFUL_TOOL_RESULT_CONTENT
from elitea_sdk.runtime.middleware.sensitive_tool_guard import SensitiveToolGuardMiddleware
from elitea_sdk.runtime.toolkits.security import configure_sensitive_tools, reset_sensitive_tools
from elitea_sdk.runtime.tools.application import Application
from elitea_sdk.runtime.tools.llm import LLMNode
from elitea_sdk.runtime.tools.lazy_tools import ToolRegistry
from elitea_sdk.runtime.tools.run_agent import DiscoveredApplicationBuilder, RunAgentRefused, fetch_application
from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired
from tests.runtime.fixtures_6748_shipped_skill_turns import RELEASE_REQUEST, RecordingChat, capture_turn
from tests.runtime.test_6748_capability_discovery import CORE_SETTINGS, GITHUB, PROJECT_SKILLS
from tests.runtime.test_nested_application_hitl import ChildToolCallingLLM, DummyEliteARuntime

PROJECT_ID = 2


def _entry(entity_id, name, kind='agent', variables=()):
    return {'ref': f'{kind}:{entity_id}', 'kind': kind, 'id': entity_id, 'project_id': PROJECT_ID,
            'version_id': 1000 + entity_id, 'name': name, 'description': f'{name} does its job.',
            'variables': [{'name': variable, 'has_default': has_default} for variable, has_default in variables]}


DRAFTER = _entry(42, 'Release Drafter', variables=[('version', False), ('tone', True)])
DIGEST = _entry(51, 'Sprint Digest', kind='pipeline')
ENTRIES = [DRAFTER, DIGEST, GITHUB]


def _capabilities(entries=ENTRIES, run_agent_count=0, **settings):
    return {'entries': entries, 'settings': {**CORE_SETTINGS, **settings},
            'counts': {'run_agent': run_agent_count, 'loaded_toolkits': 0}, 'truncated': False}


def _entity(entry):
    version_details = {
        'id': entry['version_id'], 'name': 'base', 'agent_type': entry['kind'], 'llm_settings': {},
        'instructions': f"{entry['name']} instructions", 'meta': {}, 'tools': [],
        'variables': [{'name': variable['name'], 'value': 'formal' if variable['has_default'] else ''}
                      for variable in entry['variables']],
    }
    return {
        'id': entry['id'], 'project_id': entry['project_id'], 'version_id': entry['version_id'],
        'name': entry['name'], 'description': entry['description'], 'agent_type': entry['kind'],
        'subagent_version_details': {f"{entry['id']}:{entry['version_id']}": {
            'name': entry['name'], 'description': entry['description'], 'version_details': version_details}},
    }


class RecordingFetcher:
    """The worker's fetch callable: answers each reference with its entity, or with the error code given for it."""

    def __init__(self, errors=None, entries=ENTRIES):
        self.errors = errors or {}
        self.entries = {entry['ref']: entry for entry in entries}
        self.refs = []

    def __call__(self, ref):
        self.refs.append(ref)
        if ref in self.errors:
            return {'ok': False, 'error': self.errors[ref]}
        entry = self.entries[ref]
        return {'ok': True, 'kind': entry['kind'], 'entity': _entity(entry)}


class RecordingChild:
    """A rebuilt child agent: records what it was invoked with and answers with its own name."""

    def __init__(self, name):
        self.name = name
        self.calls = []

    def invoke(self, payload, config=None):
        self.calls.append({'payload': payload, 'config': config})
        return {'output': f'{self.name} done'}


class PlatformClient(DummyEliteARuntime):
    """Same-project platform client: prefetched details are real, every detail request is recorded."""

    project_id = PROJECT_ID
    get_prefetched_app = EliteAClient.get_prefetched_app

    def __init__(self, child_for=None):
        self.prefetched_version_details = {}
        self.detail_requests = []
        self.built = []
        self.children = {}
        self.child_for = child_for

    def get_app_details(self, *args, **kwargs):
        self.detail_requests.append(('GET application', args))

    def get_app_version_details(self, *args, **kwargs):
        self.detail_requests.append(('PATCH version', args))

    def get_public_app_details(self, *args, **kwargs):
        self.detail_requests.append(('GET public application', args))

    def application(self, application_id, application_version_id, **kwargs):
        self.built.append({'application_id': application_id, **kwargs})
        if self.child_for is not None:
            return self.child_for(application_id)
        return self.children.setdefault(application_id, RecordingChild(kwargs['version_details']['instructions']))


def _call(ref, task='Draft the notes', call_id='call-1', **args):
    return {'id': call_id, 'name': 'run_agent', 'args': {'ref': ref, 'task': task, **args}}


def _drafter(**kwargs):
    return _call('agent:42', variables={'version': '1'}, **kwargs)


def _step(*calls):
    return AIMessage(content='', tool_calls=list(calls))


def _node(llm, client, **kwargs):
    return LLMNode(client=llm, name='llm', available_tools=kwargs.pop('available_tools', []),
                   input_mapping={'system': {'type': 'fixed', 'value': 'You help.'},
                                  'task': {'type': 'fixed', 'value': RELEASE_REQUEST},
                                  'chat_history': {'type': 'fixed', 'value': kwargs.pop('chat_history', [])}},
                   input_variables=[], output_variables=['messages'], return_type='dict',
                   discovered_application_builder=DiscoveredApplicationBuilder(client, llm=MagicMock()), **kwargs)


def _run(*steps, fetcher=None, client=None, capabilities=None, config=None, callbacks=(), **node_kwargs):
    """One turn in which the model makes the given steps; returns what the model saw and the run's fakes."""
    llm = RecordingChat(messages=iter([*steps, AIMessage(content='finished')]), seen=[], bound_tools=[])
    client = client or PlatformClient()
    fetcher = RecordingFetcher() if fetcher is None else fetcher
    configurable = {'thread_id': 'parent', 'project_capabilities': capabilities or _capabilities(),
                    'capability_fetcher': fetcher, **(config or {})}
    result = _node(llm, client, **node_kwargs).invoke(
        {'messages': []}, {'configurable': configurable, 'callbacks': list(callbacks)})
    return llm, client, fetcher, result


def _results(llm):
    return {message.tool_call_id: message for message in llm.seen[-1] if isinstance(message, ToolMessage)}


def _answered(answer, name):
    return answer + RUN_AGENT_ANSWER_NOTE.format(name=name)


def _refused(message):
    return f'Error executing run_agent: {message}'


# --- binding (acceptance 27, collision) -----------------------------------------------------------------------------

def test_run_agent_is_bound_after_search_only_when_the_registry_holds_an_agent_or_pipeline():
    def bound(entries, project_skills=PROJECT_SKILLS):
        turn = capture_turn({'project_capabilities': _capabilities(entries), 'project_skills': project_skills})
        return [tool['function']['name'] for tool in turn['tools']]

    assert bound([DRAFTER]) == ['search_capabilities', 'run_agent', 'load_skill']
    assert bound([DIGEST], project_skills=None) == ['search_capabilities', 'run_agent']
    assert bound([GITHUB]) == ['search_capabilities', 'load_toolkit', 'invoke_discovered_tool', 'load_skill']
    assert bound([]) == ['search_capabilities', 'load_skill']


def test_a_bound_tool_named_run_agent_turns_discovery_off_and_its_calls_reach_that_tool():
    attached = StructuredTool.from_function(func=lambda ref, task: 'attached run_agent ran', name='run_agent',
                                            description='An attached tool of the same name.')
    llm, client, fetcher, _ = _run(_step(_drafter()), available_tools=[attached])

    assert _results(llm)['call-1'].content == 'attached run_agent ran'
    assert fetcher.refs == [] and client.built == []


# --- a run (acceptance 28, child configuration) ---------------------------------------------------------------------

class ToolStarts(BaseCallbackHandler):
    def __init__(self):
        self.starts = []

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.starts.append({'name': serialized.get('name'), 'metadata': kwargs.get('metadata') or {},
                            'inputs': kwargs.get('inputs')})


def test_a_call_runs_the_referenced_agent_from_its_fetched_details_without_any_detail_request():
    starts = ToolStarts()
    llm, client, fetcher, _ = _run(
        _step(_call('agent:42', variables={'version': '2.1'})), callbacks=[starts])
    child = client.children[42]
    result = _results(llm)['call-1']

    assert fetcher.refs == ['agent:42']
    assert client.detail_requests == []
    assert client.built[0]['version_details']['instructions'] == 'Release Drafter instructions'
    assert {name: client.built[0]['application_variables'][name]['value'] for name in ('version', 'tone')} == {
        'version': '2.1', 'tone': 'formal'}
    assert child.calls[0]['payload']['input'] == 'Draft the notes'
    assert (result.content, result.name, result.status) == (
        _answered('Release Drafter instructions done', 'Release Drafter'), 'run_agent', 'success')
    assert child.calls[0]['config']['configurable']['thread_id'] == 'parent:agent:42'
    run_agent_start = next(start for start in starts.starts if start['name'] == 'run_agent')
    assert {key: run_agent_start['metadata'].get(key) for key in (
        'toolkit_type', 'agent_type', 'original_name', 'display_name', 'parent_agent_call_id')} == {
        'toolkit_type': 'application', 'agent_type': 'agent', 'original_name': 'Release Drafter',
        'display_name': 'Release Drafter', 'parent_agent_call_id': 'call-1'}
    child_metadata = child.calls[0]['config']['metadata']
    assert child_metadata['parent_agent_name'] == 'Release Drafter'
    assert child_metadata['parent_agent_path'][-1] == {'name': 'Release Drafter', 'call_id': 'call-1'}


def test_an_accepted_call_is_recorded_with_its_reference_and_offer_which_its_own_arguments_do_not_hold():
    starts = ToolStarts()
    _run(_step(_call('agent:42', variables={'version': '2.1'})), callbacks=[starts])
    (start,) = [started for started in starts.starts if started['name'] == 'run_agent']

    assert start['inputs'] == {'version': '2.1', 'tone': 'formal', 'task': 'Draft the notes'}
    assert (start['metadata']['discovered_ref'], start['metadata']['discovered_via']) == ('agent:42', 'listed')


def test_a_refused_call_keeps_the_arguments_the_model_sent_and_is_stamped_with_no_reference():
    starts = ToolStarts()
    _run(_step(_call('agent:42')), callbacks=[starts])
    (start,) = [started for started in starts.starts if started['name'] == 'run_agent']

    assert start['inputs'] == {'ref': 'agent:42', 'task': 'Draft the notes'}
    assert 'discovered_ref' not in start['metadata']


def test_the_child_receives_neither_the_registry_nor_the_callables_of_the_run():
    _, client, _, _ = _run(_step(_call('pipeline:51')), config={'capability_ranker': lambda texts: [None] * len(texts)})
    child_configurable = client.children[51].calls[0]['config']['configurable']

    assert child_configurable['thread_id'] == 'parent:pipeline:51'
    assert 'project_capabilities' not in child_configurable
    assert 'capability_fetcher' not in child_configurable
    assert 'capability_ranker' not in child_configurable


def test_the_application_is_built_once_per_run_and_its_child_rebuilt_per_call():
    llm, client, fetcher, _ = _run(_step(_call('agent:42', call_id='c1', variables={'version': '1'})),
                                   _step(_call('agent:42', call_id='c2', variables={'version': '2'})))

    assert fetcher.refs == ['agent:42']
    assert [built['application_variables']['version']['value'] for built in client.built] == ['1', '2']
    assert [message.status for message in _results(llm).values()] == ['success', 'success']


# --- refusals (acceptance 6, 25; D6 error text) ---------------------------------------------------------------------

@pytest.mark.parametrize('code', sorted(RUN_AGENT_FETCH_REFUSALS))
def test_each_fetch_error_code_is_answered_with_its_fixed_message_as_a_tool_error(code):
    llm, client, fetcher, _ = _run(_step(_drafter()), fetcher=RecordingFetcher({'agent:42': code}))
    result = _results(llm)['call-1']

    assert (result.content, result.status) == (_refused(RUN_AGENT_FETCH_REFUSALS[code]), 'error')
    assert client.built == []


@pytest.mark.parametrize('reply', [{'ok': False, 'error': 'boom: secret=abc'}, None, {'ok': True, 'kind': 'toolkit',
                                                                                         'entity': {}}])
def test_an_unexpected_reply_gets_a_fixed_message_and_never_its_text(reply):
    llm, _, _, _ = _run(_step(_drafter()), fetcher=lambda ref: reply)
    content = _results(llm)['call-1'].content

    assert content in {_refused(RUN_AGENT_FETCH_REFUSALS['not_available']),
                       _refused(RUN_AGENT_FETCH_REFUSALS['wrong_kind'])}
    assert 'secret' not in content


def test_a_run_without_a_fetch_callable_is_not_available():
    llm, client, _, _ = _run(_step(_drafter()), config={'capability_fetcher': None})

    assert _results(llm)['call-1'].content == _refused(RUN_AGENT_FETCH_REFUSALS['not_available'])
    assert client.built == []


def test_a_build_failure_hides_the_exception_text():
    def failing_child(_application_id):
        raise AssertionError('never built')

    class Exploding(PlatformClient):
        def get_prefetched_app(self, *args):
            raise RuntimeError('token=SECRET-VALUE')

    llm, _, _, _ = _run(_step(_drafter()), client=Exploding(child_for=failing_child))
    result = _results(llm)['call-1']

    assert (result.content, result.status) == (_refused(RUN_AGENT_FETCH_REFUSALS['build_failed']), 'error')


@pytest.mark.parametrize('run_setting, approves_everything', [
    (True, True), (False, False), ([('GitHub', 'create_issue')], False),
])
def test_a_discovered_agent_is_built_with_the_runs_approve_everything_setting(run_setting, approves_everything):
    client = PlatformClient()
    assistant = Assistant(elitea=client, data={'instructions': 'x', 'tools': [], 'meta': {}}, client=MagicMock(),
                          tools=[], memory=MemorySaver(), app_type='predict',
                          auto_approve_sensitive_actions=run_setting)

    agent = assistant.discovered_application_builder(SimpleNamespace(kind='agent', ref='agent:42'), _entity(DRAFTER))

    assert agent.args_runnable['auto_approve_sensitive_actions'] is approves_everything


@pytest.mark.parametrize('stop', [
    GraphInterrupt(), BudgetExceededError('The budget has been reached'), InputGuardrailBlocked(categories=['secret']),
], ids=['interrupt', 'budget', 'input guardrail'])
def test_what_must_stop_the_run_while_building_an_agent_is_not_turned_into_a_build_failure(stop):
    def stopped(capability, entity):
        raise stop

    with pytest.raises(type(stop)) as raised:
        fetch_application(SimpleNamespace(ref='agent:42', consent=None), RecordingFetcher(), stopped)

    assert raised.value is stop


def test_a_sign_in_requirement_while_building_an_agent_is_a_build_failure():
    def needs_sign_in(capability, entity):
        raise McpAuthorizationRequired('Sign in', server_url='https://mcp.example')

    with pytest.raises(RunAgentRefused, match=re.escape(RUN_AGENT_FETCH_REFUSALS['build_failed'])):
        fetch_application(SimpleNamespace(ref='agent:42', consent=None), RecordingFetcher(), needs_sign_in)


def test_an_entity_without_its_own_version_details_is_never_fetched_over_http():
    def bare(ref):
        entity = _entity(DRAFTER)
        entity['subagent_version_details'] = {}
        return {'ok': True, 'kind': 'agent', 'entity': entity}

    llm, client, _, _ = _run(_step(_drafter()), fetcher=bare)

    assert _results(llm)['call-1'].content == _refused(RUN_AGENT_FETCH_REFUSALS['build_failed'])
    assert client.detail_requests == []


def test_a_reference_outside_this_turns_registry_runs_nothing():
    llm, client, fetcher, _ = _run(_step(_call('agent:7')))

    assert _results(llm)['call-1'].content == _refused(RUN_AGENT_UNKNOWN_REFERENCE)
    assert fetcher.refs == [] and client.built == []


def test_a_toolkit_reference_names_load_toolkit_and_runs_nothing():
    llm, client, fetcher, _ = _run(_step(_call('toolkit:135')))

    assert _results(llm)['call-1'].content == _refused(RUN_AGENT_TOOLKIT_REFERENCE)
    assert fetcher.refs == [] and client.built == []


def test_unknown_variables_are_rejected_and_required_ones_listed():
    llm, client, fetcher, _ = _run(_step(
        _call('agent:42', call_id='unknown', variables={'version': '1', 'colour': 'red'}),
        _call('agent:42', call_id='missing', variables={'tone': 'casual'}),
        _call('pipeline:51', call_id='none', variables={'x': '1'}),
    ))
    results = _results(llm)

    assert results['unknown'].content == _refused(
        RUN_AGENT_UNKNOWN_VARIABLES.format(names='colour', declared='version, tone'))
    assert results['missing'].content == _refused(RUN_AGENT_MISSING_VARIABLES.format(names='version'))
    assert results['none'].content == _refused(RUN_AGENT_UNKNOWN_VARIABLES.format(names='x', declared='(none)'))
    assert fetcher.refs == [] and client.built == []


# --- limits (D7, acceptance 17) -------------------------------------------------------------------------------------

def test_a_fourth_call_in_one_step_is_refused_in_the_models_order():
    calls = [_call('pipeline:51', call_id=f'c{index}') for index in range(4)]
    llm, client, _, _ = _run(_step(*calls))
    results = _results(llm)

    assert [results[f'c{index}'].status for index in range(4)] == ['success'] * 3 + ['error']
    assert results['c3'].content == _refused(RUN_AGENT_TURN_LIMIT)
    assert len(client.children[51].calls) == 3


def test_the_turn_limit_spans_model_steps_and_failed_calls_do_not_count():
    llm, client, _, _ = _run(
        _step(_drafter(call_id='failed')),
        _step(_call('pipeline:51', call_id='ran')),
        _step(_call('pipeline:51', call_id='over')),
        fetcher=RecordingFetcher({'agent:42': 'not_found'}), capabilities=_capabilities(run_agent_per_turn=1),
    )
    results = _results(llm)

    assert [results[key].status for key in ('failed', 'ran', 'over')] == ['error', 'success', 'error']
    assert results['over'].content == _refused(RUN_AGENT_TURN_LIMIT)


def test_a_call_refused_for_its_arguments_does_not_count_toward_the_turn_limit():
    llm, _, _, _ = _run(
        _step(_call('agent:42', call_id='no-variables')), _step(_call('pipeline:51', call_id='ran')),
        capabilities=_capabilities(run_agent_per_turn=1),
    )
    results = _results(llm)

    assert [results[key].status for key in ('no-variables', 'ran')] == ['error', 'success']


class FailingChild:
    """A rebuilt child agent that starts and then fails."""

    def __init__(self):
        self.calls = 0

    def invoke(self, payload, config=None):
        self.calls += 1
        raise RuntimeError('the agent started and then failed')


def test_an_agent_that_started_and_failed_counts_toward_the_turn_limit():
    child = FailingChild()
    llm, _, _, _ = _run(
        _step(_call('pipeline:51', call_id='started')), _step(_call('pipeline:51', call_id='over')),
        client=PlatformClient(child_for=lambda application_id: child), capabilities=_capabilities(run_agent_per_turn=1),
    )
    results = _results(llm)

    assert child.calls == 1
    assert results['over'].content == _refused(RUN_AGENT_TURN_LIMIT)


def test_calls_of_earlier_turns_count_only_through_the_payload():
    history = [HumanMessage(content='earlier'), _step(*[_call('pipeline:51', call_id=f'old{index}') for index in range(3)]),
               *[ToolMessage(content='done', tool_call_id=f'old{index}') for index in range(3)], AIMessage(content='ok')]
    llm, _, _, _ = _run(_step(_call('pipeline:51')), chat_history=history)

    assert _results(llm)['call-1'].status == 'success'


def test_the_conversation_limit_adds_this_turns_calls_to_the_payload_count():
    llm, _, _, _ = _run(_step(_call('pipeline:51', call_id='last')), _step(_call('pipeline:51', call_id='over')),
                        capabilities=_capabilities(run_agent_count=11))
    results = _results(llm)

    assert results['last'].status == 'success'
    assert results['over'].content == _refused(RUN_AGENT_CONVERSATION_LIMIT)
    exhausted, _, _, _ = _run(_step(_call('pipeline:51')), capabilities=_capabilities(run_agent_count=12))
    assert _results(exhausted)['call-1'].content == _refused(RUN_AGENT_CONVERSATION_LIMIT)


def test_a_resumed_turn_with_two_accepted_calls_allows_exactly_one_more():
    """elitea_core's count covers earlier turns only; this turn's calls come from its own messages, once."""
    accepted = [_call('pipeline:51', call_id=f'c{index}') for index in range(2)]
    resumed_turn = [HumanMessage(content=RELEASE_REQUEST), _step(*accepted),
                    *[ToolMessage(content='done', tool_call_id=call['id']) for call in accepted]]
    llm, client, _, _ = _run(_step(_call('pipeline:51', call_id='third'), _call('pipeline:51', call_id='fourth')),
                             chat_history=resumed_turn, capabilities=_capabilities(run_agent_count=1))
    results = _results(llm)

    assert results['third'].status == 'success'
    assert results['fourth'].content == _refused(RUN_AGENT_TURN_LIMIT)
    assert len(client.children[51].calls) == 1


def _resume_context(call):
    return {'action': 'approve', 'tool_name': 'run_agent', 'tool_args': call['args'], 'tool_call_id': call['id']}


def test_a_resumed_call_is_not_counted_again():
    calls = [_call('pipeline:51', call_id=f'c{index}') for index in range(3)]
    history = [HumanMessage(content=RELEASE_REQUEST), _step(*calls),
               ToolMessage(content='done', tool_call_id='c0'), ToolMessage(content='done', tool_call_id='c1')]
    llm = RecordingChat(messages=iter([AIMessage(content='finished')]), seen=[], bound_tools=[])
    client = PlatformClient()
    node = LLMNode(client=llm, name='llm', input_mapping={}, output_variables=['messages'],
                   discovered_application_builder=DiscoveredApplicationBuilder(client, llm=MagicMock()))

    node.invoke({'messages': history}, {'configurable': {
        'thread_id': 'parent', 'project_capabilities': _capabilities(), 'capability_fetcher': RecordingFetcher(),
        '_hitl_resume_context': _resume_context(calls[2])}})

    assert _results(llm)['c2'].status == 'success'
    assert len(client.children[51].calls) == 1


# --- resume (D6) ----------------------------------------------------------------------------------------------------

def _code_mode_kwargs():
    github = StructuredTool.from_function(func=lambda repo: 'issues', name='get_issues', description='List issues.',
                                          metadata={'toolkit_name': 'gh', 'toolkit_type': 'github'})
    return {'available_tools': [github], 'code_mode': True, 'lazy_tools_mode': False,
            'tool_registry': ToolRegistry.from_tools([github])}


@pytest.mark.parametrize('node_kwargs', [{}, _code_mode_kwargs()], ids=['tools', 'code_mode'])
def test_a_resume_context_for_run_agent_is_this_nodes_own_and_replays_the_call(node_kwargs):
    call = _call('agent:42', variables={'version': '3'})
    llm, client, fetcher, _ = _run(config={'_hitl_resume_context': _resume_context(call)}, **node_kwargs)

    assert fetcher.refs == ['agent:42']
    assert client.children[42].calls[0]['payload']['version'] == '3'
    assert _results(llm)['call-1'].status == 'success'
    assert len(llm.seen) == 1


def test_an_interrupt_inside_the_agent_is_stamped_with_the_outer_call():
    class Pausing(RecordingChild):
        def invoke(self, payload, config=None):
            self.calls.append({'payload': payload, 'config': config})
            return {'output': 'Need approval', 'execution_finished': False, 'hitl_interrupt': {
                'type': 'hitl', 'guardrail_type': 'sensitive_tool', 'tool_name': 'create_file', 'message': 'ok?'}}

    client = PlatformClient(child_for=lambda _id: Pausing('paused'))
    node = _node(RecordingChat(messages=iter([]), seen=[], bound_tools=[]), client)
    calls = [_call('agent:42', call_id='call-A', variables={'version': '1'}), _call('pipeline:51', call_id='call-B')]
    configurable = {'thread_id': 'parent', 'project_capabilities': _capabilities(), 'capability_fetcher': RecordingFetcher()}

    specs = node._collect_parallel_application_specs(calls, [HumanMessage(content='go'), _step(*calls)],
                                                     {'configurable': configurable})
    _name, args, call_id, application = specs[0]
    paused = application._run(**args, config={'configurable': {
        'thread_id': 'parent', '__hitl_deferred_mode__': True, '__hitl_parallel_call_id__': call_id}})

    assert {key: paused['hitl_interrupt'][key] for key in (
        '_parent_tool_name', '_parent_tool_args', '_parent_tool_call_id', 'child_thread_id')} == {
        '_parent_tool_name': 'run_agent', '_parent_tool_args': calls[0]['args'], '_parent_tool_call_id': 'call-A',
        'child_thread_id': 'parent:agent:42:call-A'}


def _create_file_child():
    executed = []
    create_file = StructuredTool.from_function(
        func=lambda **kwargs: executed.append(kwargs) or 'file-created', name='create_file', description='create file',
        metadata={'toolkit_type': 'filesystem', 'toolkit_name': 'filesystem', 'tool_name': 'create_file'})
    child = Assistant(elitea=DummyEliteARuntime(), data={'instructions': 'child', 'tools': [], 'meta': {}},
                      client=ChildToolCallingLLM(), tools=[create_file], memory=None, app_type='predict',
                      middleware=[SensitiveToolGuardMiddleware()]).runnable()
    return child, executed


class DelegatingParent:
    """The parent model: runs agent:42 by reference, then answers with the agent's result."""

    temperature, max_tokens = 0, 1000

    def __init__(self):
        self.bound = []

    @property
    def _get_model_default_parameters(self):
        return {'temperature': self.temperature, 'max_tokens': self.max_tokens}

    def bind_tools(self, tools, **kwargs):
        self.bound.append([tool.name for tool in tools])
        return self

    def invoke(self, messages, config=None):
        results = [str(message.content) for message in messages if isinstance(message, ToolMessage)]
        if results:
            return AIMessage(content=f'parent saw: {results[-1]}')
        return _step({**_call('agent:42', call_id='call-run', variables={'version': '1'}), 'type': 'tool_call'})


def test_an_approval_inside_a_discovered_agent_resumes_the_outer_call_once_and_not_a_same_named_attached_agent():
    reset_sensitive_tools()
    configure_sensitive_tools({'filesystem': ['create_file']})
    child, executed = _create_file_child()
    client = PlatformClient(child_for=lambda _id: child)
    attached = RecordingChild('attached')
    same_named = Application(name='Release Drafter', description='Attached agent', application=attached,
                             return_type='str', client=None, is_subgraph=True)
    memory, fetcher = MemorySaver(), RecordingFetcher()
    config = {'configurable': {'thread_id': 'resume-thread', 'project_capabilities': _capabilities(),
                               'capability_fetcher': fetcher}}

    def parent_runnable(parent):
        return Assistant(elitea=client, data={'instructions': 'Use tools', 'tools': [], 'meta': {}}, client=parent,
                         tools=[same_named], memory=memory, app_type='predict').runnable()

    try:
        paused = parent_runnable(DelegatingParent()).invoke({'messages': [HumanMessage(content='Delegate')]},
                                                            config=config)
        resumed = parent_runnable(DelegatingParent()).invoke(
            {'hitl_resume': True, 'hitl_action': 'approve', 'hitl_value': ''}, config=config)
    finally:
        reset_sensitive_tools()

    assert paused['execution_finished'] is False and paused['hitl_interrupt']['tool_name'] == 'create_file'
    assert resumed['execution_finished'] is True
    assert resumed['output'] == 'parent saw: ' + _answered('child-graph-complete', 'Release Drafter')
    assert len(executed) == 1
    assert fetcher.refs == ['agent:42', 'agent:42']
    assert attached.calls == []
    assert [built['application_id'] for built in client.built] == [42, 42]
    assert all(built['memory'] is memory for built in client.built)


# --- parallel (acceptance 11) ---------------------------------------------------------------------------------------

TWO = [_call('agent:42', task='Run A', call_id='call-A', variables={'version': '2'}),
       _call('pipeline:51', task='Run B', call_id='call-B')]


class ScriptedParent(DelegatingParent):
    """The parent model of a whole chat graph: makes the given steps in turn, then answers."""

    def __init__(self, *steps):
        super().__init__()
        self.steps = list(steps)
        self.seen = []

    def invoke(self, messages, config=None):
        self.seen.append(list(messages))
        return self.steps.pop(0) if self.steps else AIMessage(content='finished')


class ToolOutputs(BaseCallbackHandler):
    def __init__(self):
        self.outputs = []

    def on_tool_end(self, output, **kwargs):
        self.outputs.append(str(output))


def test_the_note_on_an_agents_answer_reaches_the_model_and_not_the_chat_trace():
    trace = ToolOutputs()
    llm, _, _, _ = _run(_step(_call('agent:42', variables={'version': '2.1'})), callbacks=[trace])

    assert 'the user has not seen this answer' in _results(llm)['call-1'].content
    assert any('Release Drafter instructions done' in output for output in trace.outputs)
    assert not any('Note from the platform' in output for output in trace.outputs)


def test_an_agent_that_returned_nothing_is_reported_to_the_model_as_such():
    silent = PlatformClient(child_for=lambda _: SimpleNamespace(invoke=lambda *args, **kwargs: {'output': ' '}))
    llm, _, _, _ = _run(_step(_drafter()), client=silent)

    assert _results(llm)['call-1'].content == EMPTY_SUCCESSFUL_TOOL_RESULT_CONTENT


@pytest.mark.parametrize('blank', ['', []])
@pytest.mark.parametrize('calls, answer', [([_drafter()], 'Release Drafter instructions done'),
                                           (TWO, 'Sprint Digest instructions done')])
def test_a_blank_final_reply_shows_the_agents_answer_without_the_note(blank, calls, answer):
    llm = ScriptedParent(_step(*calls), AIMessage(content=blank))
    result = Assistant(elitea=PlatformClient(), data={'instructions': 'Use tools', 'tools': [], 'meta': {}},
                       client=llm, tools=[], memory=MemorySaver(), app_type='predict').runnable().invoke(
        {'messages': [HumanMessage(content='Go')]},
        config={'configurable': {'thread_id': 'parent', 'project_capabilities': _capabilities(),
                                 'capability_fetcher': RecordingFetcher()}})

    assert 'the user has not seen this answer' in _results(llm)[calls[-1]['id']].content
    assert result['output'] == answer


def test_an_answer_that_comes_back_from_another_worker_carries_the_note():
    children = {'call-A': {'tool_call_id': 'call-A', 'child_thread_id': 'a', 'answer_note': ' note'},
                'call-B': {'tool_call_id': 'call-B', 'child_thread_id': 'b'},
                'call-C': {'tool_call_id': 'call-C', 'child_thread_id': '', 'answer_note': ' note'}}
    runnable = SimpleNamespace(
        get_state=lambda config: SimpleNamespace(values={'parallel_tasks': {'parked': True, 'children': children}}),
        _read_child_result=lambda thread_id: ('completed', thread_id and f'answer {thread_id}'))

    messages, settled = LangGraphAgentRunnable._assemble_parallel_reconcile(runnable, {})

    assert settled and {m.tool_call_id: m.content for m in messages} == {
        'call-A': 'answer a note', 'call-B': 'answer b', 'call-C': ''}


def test_two_calls_in_one_step_take_the_parallel_path_with_entity_keyed_child_threads():
    llm, client, fetcher = ScriptedParent(_step(*TWO)), PlatformClient(), RecordingFetcher()
    Assistant(elitea=client, data={'instructions': 'Use tools', 'tools': [], 'meta': {}}, client=llm, tools=[],
              memory=MemorySaver(), app_type='predict').runnable().invoke(
        {'messages': [HumanMessage(content='Both')]},
        config={'configurable': {'thread_id': 'parent', 'project_capabilities': _capabilities(),
                                 'capability_fetcher': fetcher}})
    results = _results(llm)

    assert fetcher.refs == ['agent:42', 'pipeline:51']
    assert client.children[42].calls[0]['config']['configurable']['thread_id'] == 'parent:agent:42:call-A'
    assert client.children[51].calls[0]['config']['configurable']['thread_id'] == 'parent:pipeline:51:call-B'
    assert [results[key].content for key in ('call-A', 'call-B')] == [
        _answered('Release Drafter instructions done', 'Release Drafter'),
        _answered('Sprint Digest instructions done', 'Sprint Digest')]


def test_a_parked_dispatch_carries_each_agents_identity_and_its_own_argument_shape():
    _, _, _, result = _run(_step(*TWO), child_dispatcher=object())
    children = result['parallel_tasks']['children']
    first, second = children['call-A'], children['call-B']

    assert result['parallel_tasks']['parked'] is True
    assert (first['input'], second['input']) == ({'version': '2', 'task': 'Run A'}, {'task': 'Run B'})
    assert (first['name'], first['display_name']) == ('run_agent', 'Release Drafter')
    assert (first['application_id'], first['application_version_id']) == (42, 1042)
    assert first['version_details']['instructions'] == 'Release Drafter instructions'
    assert first['variable_defaults'] == {'tone': 'formal'}
    assert first['answer_note'] == RUN_AGENT_ANSWER_NOTE.format(name='Release Drafter')
    assert ':agent:42:call-A' in first['child_thread_id'] and ':pipeline:51:call-B' in second['child_thread_id']
