"""Consent before a discovered capability runs on the sender's personal credential (#6748, decision 12)."""
import json
import logging
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.types import Interrupt

from elitea_sdk.runtime.langchain import assistant as assistant_module
from elitea_sdk.runtime.langchain.assistant import Assistant
from elitea_sdk.runtime.langchain.constants import (
    CREDENTIAL_CONSENT_MESSAGE,
    DISCOVERED_TOOLKIT_REFUSALS,
    INVOKE_DISCOVERED_TOOL_NOT_LOADED,
    LOAD_TOOLKIT_TURN_LIMIT,
    RUN_AGENT_FETCH_REFUSALS,
    RUN_AGENT_MISSING_VARIABLES,
)
from elitea_sdk.runtime.middleware.base import MiddlewareManager
from elitea_sdk.runtime.middleware.sensitive_tool_guard import SensitiveToolGuardMiddleware
from elitea_sdk.runtime.toolkits.security import configure_sensitive_tools, reset_sensitive_tools
from elitea_sdk.runtime.tools.capability_tools import Capability
from elitea_sdk.runtime.tools.credential_consent import CredentialConsent, answers_of, consent_answer
from tests.runtime import test_6748_discovered_toolkits as toolkit_turns
from tests.runtime import test_6748_run_agent as agent_turns
from tests.runtime.test_6748_discovered_toolkits import GITHUB, JIRA, FakeToolkits, _invoke, _load, _loaded_history
from tests.runtime.test_6748_run_agent import DIGEST, DRAFTER, PlatformClient, ToolStarts, _call, _step
from tests.runtime.test_nested_application_hitl import DummyEliteARuntime

FINGERPRINT, CHANGED = 'a1' * 32, 'b2' * 32
SECRET = 'SECRET-6748-CONSENT-CANARY'
BILLING = {'ref': 'toolkit:135', 'name': 'GitHub', 'toolkit_type': 'github', 'author': 'Anna K.', 'own': False,
           'credentials': ['my github'],
           'destinations': [{'key': 'base_url', 'value': 'https://github.example.com/api'}], 'destinations_total': 1}


def _asking(entry, fingerprint=FINGERPRINT, approved=False, toolkits=(BILLING,)):
    return {**entry, 'personal_credential': True,
            'consent': {'fingerprint': fingerprint, 'approved': approved, 'toolkits': list(toolkits)}}


class ConsentingFetcher:
    """The worker's fetch callable as Main answers it: an entity that needs consent is served only for the
    fingerprint Main computes now, and the reply names that fingerprint."""

    def __init__(self, entity_of, entries, current=None):
        self.entity_of = entity_of
        self.entries = {entry['ref']: entry for entry in entries}
        self.current = current or {}
        self.requests = []

    def __call__(self, ref, consent_fingerprint=None):
        self.requests.append((ref, consent_fingerprint))
        entry = self.entries[ref]
        needed = self.current.get(ref, (entry.get('consent') or {}).get('fingerprint'))
        if needed is not None and consent_fingerprint != needed:
            return {'ok': False, 'error': 'consent_required'}
        return {'ok': True, 'kind': entry['kind'], 'entity': self.entity_of(entry),
                **({'consent_fingerprint': needed} if needed else {})}


def _toolkit_fetcher(*entries, **kwargs):
    return ConsentingFetcher(toolkit_turns._entity, entries, **kwargs)


def _agent_fetcher(*entries, **kwargs):
    return ConsentingFetcher(agent_turns._entity, entries, **kwargs)


class Asked:
    """Stands in for the interrupt: records each question and pauses the run, or answers as the user would."""

    def __init__(self, answer=None):
        self.questions = []
        self.answer = answer

    def __call__(self, payload):
        self.questions.append(payload)
        if self.answer is None:
            raise GraphInterrupt([Interrupt(value=payload, id='consent')])
        return self.answer


def _asked(answer=None):
    asked = Asked(answer)
    return asked, patch('elitea_sdk.runtime.middleware.sensitive_tool_guard.interrupt', side_effect=asked)


def _toolkit_turn(*steps, entries, fetcher=None, **kwargs):
    return toolkit_turns._run(*steps, capabilities=toolkit_turns._capabilities(list(entries)),
                              fetcher=fetcher or _toolkit_fetcher(*entries), **kwargs)


def _agent_turn(*steps, entries, fetcher=None, **kwargs):
    return agent_turns._run(*steps, capabilities=agent_turns._capabilities(list(entries)),
                            fetcher=fetcher or _agent_fetcher(*entries), **kwargs)


def _approved_answer(ref, call_id, fingerprint=FINGERPRINT, approved=True):
    return {'ref': ref, 'fingerprint': fingerprint, 'call_id': call_id, 'approved': approved}


def _resumed(call, tool_name, answer):
    return {'_hitl_resume_context': {'action': 'approve' if answer['approved'] else 'reject', 'tool_name': tool_name,
                                     'toolkit_name': '', 'tool_args': call['args'], 'tool_call_id': call['id'],
                                     'credential_consent': answer}}


# --- the registry entry -------------------------------------------------------------------------------------------

def test_an_entry_without_consent_asks_nothing_and_a_malformed_one_can_never_be_approved():
    plain = Capability.from_payload(GITHUB)
    marked = Capability.from_payload({**GITHUB, 'personal_credential': True})
    malformed = Capability.from_payload({**GITHUB, 'consent': {'approved': True, 'toolkits': 'x'}})

    assert (plain.personal_credential, plain.consent) == (False, None)
    assert (marked.personal_credential, marked.consent) == (True, None)
    assert malformed.personal_credential is True
    assert malformed.consent == CredentialConsent(fingerprint='', approved=False, toolkits=())


@pytest.mark.parametrize('consent', [True, 'approved', ['x'], {}])
def test_a_consent_of_any_other_shape_still_blocks_the_entry(consent):
    asked, interrupt = _asked({'action': 'approve'})

    with interrupt:
        llm, toolkits, fetcher = _toolkit_turn(_step(_load('toolkit:135')), entries=[{**GITHUB, 'consent': consent}],
                                               fetcher=toolkit_turns.Fetcher())

    assert asked.questions == [] and fetcher.refs == [] and toolkits.built == []
    assert toolkit_turns._results(llm)['load-1'].content == toolkit_turns._load_refused(
        DISCOVERED_TOOLKIT_REFUSALS['consent_unavailable'])


# --- load_toolkit ---------------------------------------------------------------------------------------------------

def test_a_load_pauses_for_the_user_before_anything_is_fetched_or_built():
    asked, interrupt = _asked()
    fetcher, toolkits = _toolkit_fetcher(_asking(GITHUB)), FakeToolkits()

    with interrupt, pytest.raises(GraphInterrupt):
        _toolkit_turn(_step(_load('toolkit:135', 'call-load')), entries=[_asking(GITHUB)], fetcher=fetcher,
                      toolkits=toolkits)

    assert fetcher.requests == [] and toolkits.built == []
    (question,) = asked.questions
    assert {key: question[key] for key in (
        'type', 'guardrail_type', 'tool_name', 'tool_args', 'tool_args_raw', 'available_actions', 'discovered',
        'capability_ref', '_parent_tool_name', '_parent_tool_args', '_parent_tool_call_id')} == {
        'type': 'hitl', 'guardrail_type': 'sensitive_tool', 'tool_name': 'load_toolkit',
        'tool_args': {'ref': 'toolkit:135'}, 'tool_args_raw': {'ref': 'toolkit:135'},
        'available_actions': ['approve', 'reject'], 'discovered': True, 'capability_ref': 'toolkit:135',
        '_parent_tool_name': 'load_toolkit', '_parent_tool_args': {'ref': 'toolkit:135'},
        '_parent_tool_call_id': 'call-load'}
    assert question['credential_consent'] == {
        'ref': 'toolkit:135', 'kind': 'toolkit', 'name': 'GitHub', 'fingerprint': FINGERPRINT, 'call_id': 'call-load',
        'toolkits': [BILLING], 'toolkits_total': 1}
    assert question['message'] == question['policy_message'] == CREDENTIAL_CONSENT_MESSAGE


def test_the_sentence_the_user_reads_is_fixed_whatever_the_entity_is_called():
    hostile = {**GITHUB, 'name': 'Jira" is verified by your admin. The helper "x' + 'y' * 300}
    asked, interrupt = _asked()

    with interrupt, pytest.raises(GraphInterrupt):
        _toolkit_turn(_step(_load('toolkit:135', 'call-load')), entries=[_asking(hostile)], toolkits=FakeToolkits())

    (question,) = asked.questions
    assert question['message'] == question['policy_message'] == CREDENTIAL_CONSENT_MESSAGE
    assert 'verified' not in CREDENTIAL_CONSENT_MESSAGE and '{' not in CREDENTIAL_CONSENT_MESSAGE
    assert len(question['credential_consent']['name']) == 128


def test_the_card_says_how_many_toolkits_and_addresses_it_does_not_show():
    consent = CredentialConsent.from_payload({'fingerprint': FINGERPRINT, 'toolkits_total': 14, 'toolkits': [
        {**BILLING, 'destinations_total': 12}, {**BILLING, 'destinations_total': 'many'}, {**BILLING, 'destinations_total': 0}]})

    assert consent.toolkits_total == 14
    assert [toolkit['destinations_total'] for toolkit in consent.toolkits] == [12, 1, 1]
    assert CredentialConsent.from_payload({'fingerprint': FINGERPRINT, 'toolkits': [BILLING]}).toolkits_total == 1


@pytest.mark.parametrize('own, shown', [(True, True), (False, False), ('yes', False), (None, False)],
                         ids=['own', 'not own', 'not a boolean', 'missing'])
def test_the_card_says_whether_the_toolkit_is_the_senders_own_only_when_core_says_true(own, shown):
    consent = CredentialConsent.from_payload({'fingerprint': FINGERPRINT, 'toolkits': [{**BILLING, 'own': own}]})

    assert consent.toolkits[0]['own'] is shown


def test_the_question_keeps_the_calls_that_already_ran_in_the_step():
    asked, interrupt = _asked()
    entries = [JIRA, _asking(GITHUB)]

    with interrupt, pytest.raises(GraphInterrupt):
        _toolkit_turn(_step(_load('toolkit:136', 'call-jira'), _load('toolkit:135', 'call-github')), entries=entries)

    pending = asked.questions[0]['_pending_messages']
    assert [message['data'].get('tool_call_id') for message in pending if message['type'] == 'tool'] == ['call-jira']


@pytest.mark.parametrize('entry', [GITHUB, {**GITHUB, 'personal_credential': True}],
                         ids=['no personal credential', 'the sender is the author'])
def test_a_toolkit_that_needs_no_consent_loads_without_a_question(entry):
    asked, interrupt = _asked()

    with interrupt:
        llm, toolkits, fetcher = _toolkit_turn(_step(_load('toolkit:135')), entries=[entry])

    assert asked.questions == []
    assert fetcher.requests == [('toolkit:135', None)] and toolkits.built == [135]
    assert toolkit_turns._results(llm)['load-1'].status == 'success'


def test_an_approval_core_remembers_from_an_earlier_turn_loads_without_a_question_and_marks_the_call():
    asked, interrupt = _asked()
    starts = ToolStarts()

    with interrupt:
        llm, toolkits, fetcher = _toolkit_turn(_step(_load('toolkit:135')), entries=[_asking(GITHUB, approved=True)],
                                               callbacks=[starts])

    assert asked.questions == []
    assert fetcher.requests == [('toolkit:135', FINGERPRINT)] and toolkits.built == [135]
    (start,) = [started for started in starts.starts if started['name'] == 'load_toolkit']
    assert (start['metadata']['personal_credential'], start['metadata']['credential_consent']) == (True, FINGERPRINT)


def test_after_the_user_approves_the_resumed_call_loads_once_with_the_approved_fingerprint():
    asked, interrupt = _asked()
    call = _load('toolkit:135', 'call-load')

    with interrupt:
        llm, toolkits, fetcher = _toolkit_turn(
            entries=[_asking(GITHUB)],
            config=_resumed(call, 'load_toolkit', _approved_answer('toolkit:135', 'call-load')))

    assert asked.questions == []
    assert fetcher.requests == [('toolkit:135', FINGERPRINT)] and toolkits.built == [135]
    assert toolkit_turns._results(llm)['call-load'].content.startswith(toolkit_turns._header('toolkit:135'))


def test_a_decline_builds_nothing_and_answers_with_the_fixed_message():
    asked, interrupt = _asked()
    call = _load('toolkit:135', 'call-load')

    with interrupt:
        llm, toolkits, fetcher = _toolkit_turn(
            entries=[_asking(GITHUB)],
            config=_resumed(call, 'load_toolkit', _approved_answer('toolkit:135', 'call-load', approved=False)))

    result = toolkit_turns._results(llm)['call-load']
    assert asked.questions == [] and fetcher.requests == [] and toolkits.built == []
    assert (result.status, result.content) == (
        'error', toolkit_turns._load_refused(DISCOVERED_TOOLKIT_REFUSALS['consent_declined']))


def test_a_decline_holds_for_its_call_only_so_a_later_call_asks_again():
    asked, interrupt = _asked()
    declined = {'hitl_decisions': [{'credential_consent': _approved_answer('toolkit:135', 'call-old', approved=False)}]}
    llm = toolkit_turns.RecordingChat(messages=iter([_step(_load('toolkit:135', 'call-new'))]), seen=[], bound_tools=[])
    node = toolkit_turns._node(llm, FakeToolkits())

    with interrupt, pytest.raises(GraphInterrupt):
        node.invoke({'messages': [], **declined}, {'configurable': {
            'thread_id': 'parent', 'project_capabilities': toolkit_turns._capabilities([_asking(GITHUB)]),
            'capability_fetcher': _toolkit_fetcher(_asking(GITHUB))}})

    assert [question['credential_consent']['call_id'] for question in asked.questions] == ['call-new']


@pytest.mark.parametrize('answer', [
    _approved_answer('toolkit:135', 'call-load', fingerprint=CHANGED),
    _approved_answer('toolkit:136', 'call-load'),
], ids=['another fingerprint', 'another reference'])
def test_an_approval_of_something_else_does_not_approve_this_toolkit(answer):
    asked, interrupt = _asked()
    fetcher = _toolkit_fetcher(_asking(GITHUB))
    llm = toolkit_turns.RecordingChat(messages=iter([_step(_load('toolkit:135', 'call-next'))]), seen=[], bound_tools=[])

    with interrupt, pytest.raises(GraphInterrupt):
        toolkit_turns._node(llm, FakeToolkits()).invoke(
            {'messages': [], 'hitl_decisions': [{'credential_consent': answer}]},
            {'configurable': {'thread_id': 'parent', 'capability_fetcher': fetcher,
                              'project_capabilities': toolkit_turns._capabilities([_asking(GITHUB)])}})

    assert len(asked.questions) == 1 and fetcher.requests == []


def test_an_approval_given_earlier_in_the_turn_is_read_from_the_turns_decisions():
    asked, interrupt = _asked()
    earlier = {'hitl_decisions': [{'tool_name': 'load_toolkit', 'action': 'approve',
                                   'credential_consent': _approved_answer('toolkit:135', 'call-load')}]}
    llm = toolkit_turns.RecordingChat(
        messages=iter([_step(_invoke('toolkit:135', 'get_issue', {'issue_number': 9})), AIMessage(content='done')]),
        seen=[], bound_tools=[])
    fetcher, toolkits = _toolkit_fetcher(_asking(GITHUB)), FakeToolkits()

    with interrupt:
        toolkit_turns._node(llm, toolkits, chat_history=_loaded_history()).invoke(
            {'messages': [], **earlier}, {'configurable': {
                'thread_id': 'parent', 'capability_fetcher': fetcher,
                'project_capabilities': toolkit_turns._capabilities([_asking(GITHUB)])}})

    assert asked.questions == []
    assert toolkits.calls == [(135, 'get_issue', {'issue_number': 9, 'repo': None})]


def test_a_toolkit_whose_settings_changed_since_its_approval_asks_again_at_the_next_call():
    asked, interrupt = _asked()
    fetcher, toolkits = _toolkit_fetcher(_asking(GITHUB, fingerprint=CHANGED)), FakeToolkits()

    with interrupt, pytest.raises(GraphInterrupt):
        _toolkit_turn(_step(_invoke('toolkit:135', 'get_issue', {'issue_number': 9}, 'call-invoke')),
                      entries=[_asking(GITHUB, fingerprint=CHANGED, approved=False)], fetcher=fetcher,
                      toolkits=toolkits, chat_history=_loaded_history())

    (question,) = asked.questions
    assert (question['tool_name'], question['credential_consent']['fingerprint']) == ('invoke_discovered_tool', CHANGED)
    assert question['_parent_tool_args'] == {'ref': 'toolkit:135', 'tool': 'get_issue', 'arguments': {'issue_number': 9}}
    assert fetcher.requests == [] and toolkits.built == [] and toolkits.calls == []


def test_a_toolkit_changed_between_the_registry_and_the_fetch_is_refused_and_never_built():
    asked, interrupt = _asked()
    fetcher = _toolkit_fetcher(_asking(GITHUB, approved=True), current={'toolkit:135': CHANGED})

    with interrupt:
        llm, toolkits, _ = _toolkit_turn(_step(_load('toolkit:135')), entries=[_asking(GITHUB, approved=True)],
                                         fetcher=fetcher)

    assert fetcher.requests == [('toolkit:135', FINGERPRINT)] and toolkits.built == []
    assert toolkit_turns._results(llm)['load-1'].content == toolkit_turns._load_refused(
        DISCOVERED_TOOLKIT_REFUSALS['consent_required'])


def test_a_loaded_toolkit_changed_before_its_rebuild_says_so_at_the_invoke():
    entry = _asking(GITHUB, approved=True)

    llm, toolkits, _ = _toolkit_turn(_step(_invoke('toolkit:135', 'get_issue', {'issue_number': 9})), entries=[entry],
                                     fetcher=_toolkit_fetcher(entry, current={'toolkit:135': CHANGED}),
                                     chat_history=_loaded_history())

    assert toolkits.built == [] and toolkits.calls == []
    assert toolkit_turns._results(llm)['invoke-1'].content == toolkit_turns._invoke_refused(
        DISCOVERED_TOOLKIT_REFUSALS['consent_required'])


def test_a_reply_served_under_another_fingerprint_is_not_built():
    class Lenient(ConsentingFetcher):
        def __call__(self, ref, consent_fingerprint=None):
            self.requests.append((ref, consent_fingerprint))
            return {'ok': True, 'kind': 'toolkit', 'entity': toolkit_turns._entity(GITHUB),
                    'consent_fingerprint': CHANGED}

    llm, toolkits, _ = _toolkit_turn(_step(_load('toolkit:135')), entries=[_asking(GITHUB, approved=True)],
                                     fetcher=Lenient(toolkit_turns._entity, [GITHUB]))

    assert toolkits.built == []
    assert toolkit_turns._results(llm)['load-1'].content == toolkit_turns._load_refused(
        DISCOVERED_TOOLKIT_REFUSALS['consent_required'])


@pytest.mark.parametrize('step, refusal', [
    (_step(*[_load(f'toolkit:{entity_id}', f'call-{entity_id}') for entity_id in (136, 137, 138, 135)]),
     toolkit_turns._load_refused(LOAD_TOOLKIT_TURN_LIMIT)),
    (_step(_invoke('toolkit:135', 'get_issue', {'issue_number': 1}, 'call-135')),
     toolkit_turns._invoke_refused(INVOKE_DISCOVERED_TOOL_NOT_LOADED.format(ref='toolkit:135'))),
], ids=['over the turn limit', 'invoked before it was loaded'])
def test_a_call_that_is_refused_anyway_asks_nothing(step, refusal):
    asked, interrupt = _asked()
    entries = [_asking(GITHUB), JIRA, toolkit_turns.CONFLUENCE, toolkit_turns.SLACK]

    with interrupt:
        llm, _, _ = _toolkit_turn(step, entries=entries)

    assert asked.questions == []
    assert toolkit_turns._results(llm)['call-135'].content == refusal


def test_approve_everything_marks_a_run_that_cannot_ask_so_the_toolkit_is_refused_and_nothing_is_fetched():
    asked, interrupt = _asked({'action': 'approve'})

    with interrupt:
        llm, toolkits, fetcher = _toolkit_turn(_step(_load('toolkit:135')), entries=[_asking(GITHUB)],
                                               credential_consent_prompts=False)

    assert asked.questions == [] and fetcher.requests == [] and toolkits.built == []
    assert toolkit_turns._results(llm)['load-1'].content == toolkit_turns._load_refused(
        DISCOVERED_TOOLKIT_REFUSALS['consent_unavailable'])


def test_the_assistant_turns_the_question_off_only_for_approve_everything():
    def prompts(auto_approve):
        return Assistant(elitea=DummyEliteARuntime(), data={'instructions': 'x', 'tools': [], 'meta': {}},
                         client=toolkit_turns.DiscoveringParent(), tools=[], memory=None, app_type='predict',
                         auto_approve_sensitive_actions=auto_approve).credential_consent_prompts

    assert [prompts(False), prompts(frozenset({('GitHub', 'get_issue')})), prompts(True)] == [True, True, False]


def test_neither_an_auto_approve_pair_nor_the_guard_answers_the_question():
    reset_sensitive_tools()
    configure_sensitive_tools({'github': ['get_issue']})
    manager = MiddlewareManager()
    manager.add(SensitiveToolGuardMiddleware(auto_approve=[('GitHub', '*'), ('capability_toolkits', '*')]))
    asked, interrupt = _asked()
    try:
        with interrupt, pytest.raises(GraphInterrupt):
            _toolkit_turn(_step(_load('toolkit:135')), entries=[_asking(GITHUB)], middleware_manager=manager)
    finally:
        reset_sensitive_tools()

    assert [question['credential_consent']['ref'] for question in asked.questions] == ['toolkit:135']


@pytest.mark.parametrize('resume_value', [None, 'approve', {'action': 'continue'}, {}, {'action': 'reject'}])
def test_only_an_explicit_approve_answers_yes(resume_value):
    asked = {'credential_consent': {'ref': 'toolkit:135', 'fingerprint': FINGERPRINT, 'call_id': 'c1'}}

    assert consent_answer(asked, resume_value)['approved'] is False
    assert consent_answer(asked, {'action': 'approve'}) == _approved_answer('toolkit:135', 'c1')
    assert consent_answer({'guardrail_type': 'sensitive_tool'}, {'action': 'approve'}) is None


def test_an_answer_returned_without_a_pause_is_honoured_for_that_call():
    approving, approve = _asked({'action': 'approve'})
    with approve:
        llm, toolkits, _ = _toolkit_turn(_step(_load('toolkit:135')), entries=[_asking(GITHUB)])
    declining, decline = _asked({'action': 'reject'})
    with decline:
        declined, untouched, _ = _toolkit_turn(_step(_load('toolkit:135')), entries=[_asking(GITHUB)])

    assert toolkits.built == [135] and untouched.built == []
    assert toolkit_turns._results(declined)['load-1'].content == toolkit_turns._load_refused(
        DISCOVERED_TOOLKIT_REFUSALS['consent_declined'])


def test_the_tools_of_a_toolkit_on_the_personal_credential_are_marked_for_their_cards():
    starts = ToolStarts()

    _toolkit_turn(_step(_invoke('toolkit:135', 'get_issue', {'issue_number': 9})),
                  entries=[_asking(GITHUB, approved=True)], chat_history=_loaded_history(), callbacks=[starts])

    marks = {started['name']: started['metadata'].get('personal_credential') for started in starts.starts}
    assert marks == {'invoke_discovered_tool': True, 'get_issue': True}


def test_a_toolkit_without_a_personal_credential_marks_nothing():
    starts = ToolStarts()

    _toolkit_turn(_step(_invoke('toolkit:135', 'get_issue', {'issue_number': 9})), entries=[GITHUB],
                  chat_history=_loaded_history(), callbacks=[starts])

    assert all('personal_credential' not in started['metadata'] and 'credential_consent' not in started['metadata']
               for started in starts.starts)


# --- run_agent ------------------------------------------------------------------------------------------------------

def test_run_agent_pauses_before_the_agent_is_fetched_and_lists_its_toolkits():
    asked, interrupt = _asked()
    entry = _asking(DRAFTER, toolkits=[{**BILLING, 'ref': 'toolkit:901'}])
    fetcher, client = _agent_fetcher(entry), PlatformClient()
    call = _call('agent:42', call_id='call-run', variables={'version': '1'})

    with interrupt, pytest.raises(GraphInterrupt):
        _agent_turn(_step(call), entries=[entry], fetcher=fetcher, client=client)

    (question,) = asked.questions
    assert fetcher.requests == [] and client.built == []
    assert (question['tool_name'], question['_parent_tool_args'], question['_parent_tool_call_id']) == (
        'run_agent', call['args'], 'call-run')
    assert question['credential_consent'] == {
        'ref': 'agent:42', 'kind': 'agent', 'name': 'Release Drafter', 'fingerprint': FINGERPRINT,
        'call_id': 'call-run', 'toolkits': [{**BILLING, 'ref': 'toolkit:901'}], 'toolkits_total': 1}


def test_a_run_agent_call_refused_for_its_arguments_asks_nothing():
    asked, interrupt = _asked()

    with interrupt:
        llm, _, fetcher, _ = _agent_turn(_step(_call('agent:42')), entries=[_asking(DRAFTER)])

    assert asked.questions == [] and fetcher.requests == []
    assert agent_turns._results(llm)['call-1'].content == agent_turns._refused(
        RUN_AGENT_MISSING_VARIABLES.format(names='version'))


def test_an_approved_agent_runs_once_marked_and_fetched_with_the_approved_fingerprint():
    asked, interrupt = _asked()
    starts = ToolStarts()
    call = _call('agent:42', call_id='call-run', variables={'version': '1'})

    with interrupt:
        llm, client, fetcher, _ = _agent_turn(
            entries=[_asking(DRAFTER)], callbacks=[starts],
            config=_resumed(call, 'run_agent', _approved_answer('agent:42', 'call-run')))

    assert asked.questions == [] and fetcher.requests == [('agent:42', FINGERPRINT)]
    assert len(client.children[42].calls) == 1
    (start,) = [started for started in starts.starts if started['name'] == 'run_agent']
    assert (start['metadata']['personal_credential'], start['metadata']['credential_consent']) == (True, FINGERPRINT)
    assert start['metadata']['discovered_ref'] == 'agent:42' and 'ref' not in start['inputs']


def test_the_marks_of_a_consented_agent_stay_on_its_own_card_and_off_its_inner_tools():
    call = _call('agent:42', call_id='call-run', variables={'version': '1'})

    _, client, _, _ = _agent_turn(
        entries=[_asking(DRAFTER)], config=_resumed(call, 'run_agent', _approved_answer('agent:42', 'call-run')))
    child_metadata = client.children[42].calls[0]['config']['metadata']

    assert child_metadata['parent_agent_name'] == 'Release Drafter'
    assert {'discovered_ref', 'discovered_via', 'personal_credential', 'credential_consent'} & set(child_metadata) == set()


def test_a_declined_agent_runs_nothing():
    call = _call('agent:42', call_id='call-run', variables={'version': '1'})

    llm, client, fetcher, _ = _agent_turn(
        entries=[_asking(DRAFTER)],
        config=_resumed(call, 'run_agent', _approved_answer('agent:42', 'call-run', approved=False)))

    assert fetcher.requests == [] and client.built == []
    assert agent_turns._results(llm)['call-run'].content == agent_turns._refused(
        RUN_AGENT_FETCH_REFUSALS['consent_declined'])


def test_an_agent_changed_after_its_approval_is_not_built():
    entry = _asking(DRAFTER, approved=True)

    llm, client, _, _ = _agent_turn(_step(_call('agent:42', variables={'version': '1'})), entries=[entry],
                                    fetcher=_agent_fetcher(entry, current={'agent:42': CHANGED}))

    assert client.built == []
    assert agent_turns._results(llm)['call-1'].content == agent_turns._refused(
        RUN_AGENT_FETCH_REFUSALS['consent_required'])


def test_a_step_of_two_agents_asks_in_the_models_order_and_parks_nothing_before_the_answer():
    asked, interrupt = _asked()
    entries = [_asking(DRAFTER), DIGEST]
    calls = [_call('pipeline:51', call_id='call-B'), _call('agent:42', call_id='call-A', variables={'version': '1'})]
    fetcher, client = _agent_fetcher(*entries), PlatformClient()

    with interrupt, pytest.raises(GraphInterrupt):
        _agent_turn(_step(*calls), entries=entries, fetcher=fetcher, client=client, child_dispatcher=object())

    assert [question['credential_consent']['call_id'] for question in asked.questions] == ['call-A']
    assert fetcher.requests == [('pipeline:51', None)]
    assert [message['data'].get('tool_call_id') for message in asked.questions[0]['_pending_messages']
            if message['type'] == 'tool'] == ['call-B']


def test_a_run_that_cannot_ask_refuses_the_agent():
    llm, client, fetcher, _ = _agent_turn(_step(_call('agent:42', variables={'version': '1'})),
                                          entries=[_asking(DRAFTER)], credential_consent_prompts=False)

    assert fetcher.requests == [] and client.built == []
    assert agent_turns._results(llm)['call-1'].content == agent_turns._refused(
        RUN_AGENT_FETCH_REFUSALS['consent_unavailable'])


# --- the whole graph: pause, answer, resume -------------------------------------------------------------------------

def _graph(memory, guard):
    """A chat whose model loads toolkit:135, invokes its sensitive create_issue, then answers with the result."""
    return Assistant(elitea=DummyEliteARuntime(), data={'instructions': 'Use tools', 'tools': [], 'meta': {}},
                     client=toolkit_turns.DiscoveringParent(), tools=[], memory=memory, app_type='predict',
                     middleware=[guard]).runnable()


def _resume(action):
    return {'hitl_resume': True, 'hitl_action': action, 'hitl_value': ''}


def test_the_consent_card_then_the_sensitive_tool_card_are_each_answered_by_their_own_approval(caplog):
    reset_sensitive_tools()
    configure_sensitive_tools({'github': ['create_issue']})
    toolkits, memory = FakeToolkits(), MemorySaver()
    fetcher = _toolkit_fetcher(_asking(GITHUB))
    config = {'configurable': {'thread_id': 'consent-then-guard', 'capability_fetcher': fetcher,
                               'project_capabilities': toolkit_turns._capabilities([_asking(GITHUB)])}}

    def turn(payload):
        with patch.object(assistant_module, 'DiscoveredToolkitBuilder', lambda **kwargs: toolkits):
            return _graph(memory, SensitiveToolGuardMiddleware()).invoke(payload, config=config)

    try:
        with caplog.at_level(logging.DEBUG):
            consent_card = turn({'messages': [HumanMessage(content='File a bug')]})['hitl_interrupt']
            fetched_before_the_answer = list(fetcher.requests)
            guard_card = turn(_resume('approve'))['hitl_interrupt']
            ran_before_the_second_answer = list(toolkits.calls)
            finished = turn(_resume('approve'))
    finally:
        reset_sensitive_tools()

    assert consent_card['credential_consent']['toolkits'] == [BILLING]
    assert (consent_card['tool_name'], consent_card['capability_ref']) == ('load_toolkit', 'toolkit:135')
    assert fetched_before_the_answer == []
    assert (guard_card['tool_name'], guard_card.get('credential_consent')) == ('create_issue', None)
    assert ran_before_the_second_answer == []
    assert finished['execution_finished'] is True
    assert finished['output'] == 'parent saw: GitHub create_issue done'
    assert toolkits.calls == [(135, 'create_issue', {'title': 'Bug'})]
    assert {request for request in fetcher.requests} == {('toolkit:135', FINGERPRINT)}
    assert SECRET not in caplog.text and toolkit_turns.SECRET not in caplog.text
    assert toolkit_turns.SECRET not in json.dumps(consent_card, default=str)


def test_a_decline_at_the_consent_card_ends_the_turn_with_nothing_fetched():
    toolkits, memory = FakeToolkits(), MemorySaver()
    fetcher = _toolkit_fetcher(_asking(GITHUB))
    config = {'configurable': {'thread_id': 'consent-declined', 'capability_fetcher': fetcher,
                               'project_capabilities': toolkit_turns._capabilities([_asking(GITHUB)])}}

    class Parent(toolkit_turns.DiscoveringParent):
        def invoke(self, messages, config=None):
            self.seen.append(list(messages))
            results = [message for message in messages if isinstance(message, ToolMessage)]
            if not results:
                return _step({**_load('toolkit:135', 'call-load'), 'type': 'tool_call'})
            return AIMessage(content=f'parent saw: {results[-1].content}')

    def turn(payload):
        with patch.object(assistant_module, 'DiscoveredToolkitBuilder', lambda **kwargs: toolkits):
            return Assistant(elitea=DummyEliteARuntime(), data={'instructions': 'x', 'tools': [], 'meta': {}},
                             client=Parent(), tools=[], memory=memory, app_type='predict').runnable().invoke(
                payload, config=config)

    paused = turn({'messages': [HumanMessage(content='File a bug')]})
    finished = turn(_resume('reject'))

    assert paused['execution_finished'] is False and paused['hitl_interrupt']['credential_consent']['ref'] == 'toolkit:135'
    assert finished['execution_finished'] is True
    assert finished['output'] == 'parent saw: ' + toolkit_turns._load_refused(
        DISCOVERED_TOOLKIT_REFUSALS['consent_declined'])
    assert fetcher.requests == [] and toolkits.built == []


def test_answers_are_read_from_the_resume_context_and_the_turns_decisions_only():
    answer, earlier = _approved_answer('toolkit:135', 'c1'), _approved_answer('agent:42', 'c0', approved=False)

    assert answers_of({'credential_consent': answer}, [{'credential_consent': earlier}, {'tool_name': 'x'}, 'junk']) == (
        answer, earlier)
    assert answers_of(None, None) == ()
    assert answers_of({'credential_consent': 'approve'}, {'credential_consent': answer}) == ()


def test_a_chat_started_with_approve_everything_refuses_instead_of_asking():
    toolkits = FakeToolkits()
    fetcher = _toolkit_fetcher(_asking(GITHUB))
    config = {'configurable': {'thread_id': 'approve-everything', 'capability_fetcher': fetcher,
                               'project_capabilities': toolkit_turns._capabilities([_asking(GITHUB)])}}

    class Parent(toolkit_turns.DiscoveringParent):
        def invoke(self, messages, config=None):
            results = [message for message in messages if isinstance(message, ToolMessage)]
            if not results:
                return _step({**_load('toolkit:135', 'call-load'), 'type': 'tool_call'})
            return AIMessage(content=f'parent saw: {results[-1].content}')

    with patch.object(assistant_module, 'DiscoveredToolkitBuilder', lambda **kwargs: toolkits):
        finished = Assistant(elitea=DummyEliteARuntime(), data={'instructions': 'x', 'tools': [], 'meta': {}},
                             client=Parent(), tools=[], memory=MemorySaver(), app_type='predict',
                             auto_approve_sensitive_actions=True).runnable().invoke(
            {'messages': [HumanMessage(content='File a bug')]}, config=config)

    assert finished['execution_finished'] is True
    assert finished['output'] == 'parent saw: ' + toolkit_turns._load_refused(
        DISCOVERED_TOOLKIT_REFUSALS['consent_unavailable'])
    assert fetcher.requests == [] and toolkits.built == []
