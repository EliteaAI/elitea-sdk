"""Skill turns without project_capabilities, and what the model received for each before capability discovery (#6748).

The JSON beside this module was written by ``capture_turn`` on the shipped skill path (elitea-sdk 527ea0d3) and
rewritten for the skill load wording of #7963 and its agent skill search, so a turn with no capability registry can be
compared byte for byte with today.
"""
import json
import pathlib
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from elitea_sdk.runtime.tools.llm import LLMNode

SHIPPED_TURNS = pathlib.Path(__file__).with_name('fixtures_6748_shipped_skill_turns.json')


def _skill(skill_id, name, description, **extra):
    return {'skill_id': skill_id, 'skill_project_id': 7, 'skill_version_id': 100 + skill_id,
            'name': name, 'description': description, 'instructions': f'Body of {name}.', **extra}


ATTACHED = [
    _skill(1, 'pirate-tone', 'Answer in the voice of a pirate.'),
    _skill(2, 'deploy', 'Deploy the service.', disable_model_invocation=True),
]
PROJECT = [
    _skill(10, 'release-notes', 'Draft release notes or a changelog from merged pull requests.'),
    _skill(11, 'sql-review', 'Review SQL queries for injection risk and performance problems.'),
    _skill(12, 'a&b <tag>', 'Uses "quotes" & <markup>.'),
]
RELEASE_REQUEST = 'Please draft release notes for the pull requests we merged this sprint.'
LOADED_HISTORY = [
    HumanMessage(content='earlier'),
    AIMessage(content='', tool_calls=[{'id': 'c1', 'name': 'load_skill', 'args': {'skill': 'release-notes'}}]),
    ToolMessage(content='Skill "release-notes" is now active. Body.', tool_call_id='c1'),
    AIMessage(content='Here are the notes.'),
]

SCENARIOS = {
    'no_skills': {'configurable': {}},
    'attached_only': {'configurable': {'attached_skills': ATTACHED}},
    'project_only': {'configurable': {'project_skills': PROJECT}},
    'attached_and_project': {'configurable': {'attached_skills': ATTACHED, 'project_skills': PROJECT}},
    'tilde_turn': {'configurable': {'project_skills': PROJECT, 'invoked_skills': [PROJECT[1]]}},
    'suggestions_off': {'configurable': {'project_skills': PROJECT, 'skill_search': {'suggestions': False}}},
    'already_loaded': {'configurable': {'project_skills': PROJECT}, 'chat_history': LOADED_HISTORY},
    'bound_tool_named_like_discovery': {
        'configurable': {'project_skills': PROJECT}, 'tool_names': ['search_capabilities'],
    },
}


class RecordingChat(GenericFakeChatModel):
    seen: list = []
    bound_tools: list = []

    def bind_tools(self, tools, **kwargs):
        self.bound_tools.append(list(tools))
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def build_tool(name):
    """A plain chat tool with the given name."""
    return StructuredTool.from_function(func=lambda query: 'ok', name=name, description=f'The {name} tool.')


def build_node(llm, task=RELEASE_REQUEST, chat_history=None, tool_names=()):
    """An LLM node in the pipeline shape the chat uses, with the given chat tools."""
    return LLMNode(client=llm, name='llm', available_tools=[build_tool(name) for name in tool_names],
                   input_mapping={'system': {'type': 'fixed', 'value': 'You help.'},
                                  'task': {'type': 'fixed', 'value': task},
                                  'chat_history': {'type': 'fixed', 'value': chat_history or []}},
                   input_variables=[], output_variables=['messages'], return_type='dict')


def capture_turn(configurable, task=RELEASE_REQUEST, chat_history=None, tool_names=()):
    """The cached prefix, the uncached suffix and the bound tool schemas the model received for one turn."""
    captured = {}
    original = LLMNode._anthropic_system_content

    def recording(system_content, client, dynamic_suffix=''):
        captured['prefix'], captured['suffix'] = system_content, dynamic_suffix
        return original(system_content, client, dynamic_suffix)

    llm = RecordingChat(messages=iter([AIMessage(content='done')]), seen=[], bound_tools=[])
    with patch.object(LLMNode, '_anthropic_system_content', staticmethod(recording)):
        build_node(llm, task, chat_history, tool_names).invoke({'messages': []}, {'configurable': configurable})
    return {
        'prefix': captured.get('prefix'),
        'suffix': captured.get('suffix'),
        'tools': [convert_to_openai_tool(tool) for tool in (llm.bound_tools[-1] if llm.bound_tools else [])],
    }


def capture_scenario(scenario):
    """capture_turn for one entry of SCENARIOS."""
    return capture_turn(scenario['configurable'], chat_history=scenario.get('chat_history'),
                        tool_names=scenario.get('tool_names', ()))


def load_shipped_turns():
    return json.loads(SHIPPED_TURNS.read_text(encoding='utf-8'))


if __name__ == '__main__':
    SHIPPED_TURNS.write_text(
        json.dumps({name: capture_scenario(scenario) for name, scenario in SCENARIOS.items()},
                   ensure_ascii=False, indent=1, sort_keys=True) + '\n',
        encoding='utf-8',
    )
