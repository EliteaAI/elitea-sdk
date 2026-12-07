"""Regression tests for #7902: thinking Claude replies with a bare-string answer.

With streaming, Claude 5.x returns ['', {'type': 'thinking', ...}, '<answer>'] -- the answer is a
bare string, not a {'type': 'text'} block. The shared helper used to return '' for it.
"""
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from elitea_sdk.runtime.langchain.utils import extract_text_from_completion

THINKING = {'type': 'thinking', 'thinking': '', 'signature': 'sig'}


@pytest.mark.parametrize('content, expected', [
    (['', THINKING, '1'], '1'),
    (['', THINKING, '**62**'], '**62**'),
    ([THINKING, {'type': 'text', 'text': '1'}], '1'),
    ([{'type': 'reasoning', 'reasoning': 'x'}, {'type': 'text', 'text': 'ok'}], 'ok'),
    ('plain', 'plain'),
    ([THINKING], ''),
    ('', ''),
])
def test_ai_message_shapes(content, expected):
    assert extract_text_from_completion(AIMessage(content=content)) == expected


def test_thinking_text_never_leaks():
    msg = AIMessage(content=[{'type': 'thinking', 'thinking': 'secret'}, 'answer'])
    assert extract_text_from_completion(msg) == 'answer'


def test_non_message_object_with_list_content():
    obj = SimpleNamespace(content=['', {'type': 'text', 'text': 'a'}, 'b'])
    assert extract_text_from_completion(obj) == 'a\n\nb'


def test_object_without_content_returns_empty():
    assert extract_text_from_completion(object()) == ''


def test_returns_plain_str_not_accessor_subclass():
    # TextAccessor would pickle with a langchain_core reference that pylon_main cannot load.
    out = extract_text_from_completion(AIMessage(content=['', THINKING, '1']))
    assert type(out) is str


def test_multiple_text_blocks_joined_with_blank_line():
    msg = AIMessage(content=[{'type': 'text', 'text': 'Hello.'}, {'type': 'text', 'text': 'World.'}])
    assert extract_text_from_completion(msg) == 'Hello.\n\nWorld.'


def test_empty_typed_text_block_keeps_original_join():
    msg = AIMessage(content=[{'type': 'text', 'text': 'a'}, {'type': 'text', 'text': ''}, {'type': 'text', 'text': 'b'}])
    assert extract_text_from_completion(msg) == 'a\n\n\n\nb'


def test_empty_bare_string_placeholder_skipped():
    assert extract_text_from_completion(AIMessage(content=['', {'type': 'text', 'text': 'a'}, '', 'b'])) == 'a\n\nb'
