"""Suggestions and searches ranked with the platform's similarity scores next to keywords (#6748, embedding ranking)."""
from unittest.mock import patch

import pytest

from elitea_sdk.runtime.clients import client as client_module
from elitea_sdk.runtime.clients.client import EliteAClient
from elitea_sdk.runtime.langchain.constants import SEARCH_CAPABILITIES_NO_MATCH
from tests.runtime.test_6748_capability_discovery import (
    SLOT_ENTITIES, SLOT_SKILLS, _agent, _attribute, _capabilities, _large_turn, _search_tool, _skill, _suggested,
    _toolkit,
)
from tests.runtime.fixtures_6748_shipped_skill_turns import RELEASE_REQUEST, capture_turn

REWORDED_REQUEST = 'Tell everybody what shipped in this version.'
EMBEDDINGS = {'mode': 'embeddings', 'model': 'text-embedding-3-small', 'wait_ms': 400, 'floor': 0.3}
ANNOUNCER = _agent(42, 'Release Notes Announcer', 'Posts the release notes when merged.')
DIGEST = _agent(51, 'Digest', 'Summarises a week.', kind='pipeline')
PULL_REQUESTS = _toolkit(135, 'Pull Requests', 'Repository access.', 'github', ['get_issue', 'list_pull_requests'])
WEATHER = _skill(506, 'weather', 'Forecast the weather.')


class Ranker:
    """The worker's ranking callable: one answer per text from a table of scores, every call recorded."""

    def __init__(self, scores=None, failure=None):
        self.scores, self.failure, self.calls = scores or {}, failure, []

    def __call__(self, texts):
        self.calls.append(list(texts))
        if self.failure:
            raise self.failure
        return [self.scores.get(text) for text in texts]


def _ranked_turn(ranker, task=RELEASE_REQUEST, ranking=EMBEDDINGS, **kwargs):
    kwargs.setdefault('entries', SLOT_ENTITIES)
    kwargs.setdefault('project_skills', SLOT_SKILLS)
    configurable = {
        'project_capabilities': {**_capabilities(kwargs.pop('entries'), list_max_entries=0),
                                 **({'ranking': ranking} if ranking else {})},
        'project_skills': kwargs.pop('project_skills'), 'capability_ranker': ranker, **kwargs,
    }
    return capture_turn(configurable, task)


def _lines(turn):
    return _suggested(turn) if '<suggested_capabilities>\n' in turn['suffix'] else []


def _names(turn):
    return [_attribute(line, 'name') for line in _lines(turn)]


def _search(ranker, entries=SLOT_ENTITIES, project_skills=SLOT_SKILLS, ranking=EMBEDDINGS):
    capabilities = {**_capabilities(entries), **({'ranking': ranking} if ranking else {})}
    return _search_tool(project_capabilities=capabilities, project_skills=project_skills, capability_ranker=ranker)


# --- nothing changes without the platform's marker ---------------------------------------------------------------

def test_without_the_marker_the_ranker_is_never_asked_and_suggestions_are_todays():
    ranker = Ranker({RELEASE_REQUEST: {'pipeline:51': 0.99}})

    turn = _ranked_turn(ranker, ranking=None)

    assert ranker.calls == [] and turn['suffix'] == _large_turn()['suffix']


@pytest.mark.parametrize('ranker', [
    Ranker(failure=TimeoutError('the embedding took too long')), Ranker(), Ranker({RELEASE_REQUEST: 'scores'}),
    lambda texts: None, lambda texts: [{}, {}],
], ids=['raises', 'no scores for the text', 'not a mapping', 'answers nothing', 'answers for another number of texts'])
def test_a_text_the_platform_cannot_score_is_ranked_by_keywords_exactly_as_today(ranker):
    assert _ranked_turn(ranker)['suffix'] == _large_turn()['suffix']


# --- suggestions ----------------------------------------------------------------------------------------------------

def test_a_reworded_request_that_shares_no_word_is_suggested_what_is_similar():
    ranker = Ranker({REWORDED_REQUEST: {'agent:42': 0.71, 'skill:500': 0.64, 'toolkit:135': 0.2, 'pipeline:51': 0.1}})

    assert _names(_large_turn(task=REWORDED_REQUEST)) == []
    assert _names(_ranked_turn(ranker, task=REWORDED_REQUEST)) == ['Release Notes Announcer', 'release-notes']


def test_a_keyword_match_on_one_word_does_not_lead_the_similar_entries():
    request = 'Our last two syncs covered hiring. What should we cover next?'
    ranker = Ranker({request: {'agent:42': 0.71}})
    two_auth = _agent(211, '7470 swarm two-auth', '7470 two-auth-card verification agent')

    assert _names(_ranked_turn(ranker, task=request, entries=[ANNOUNCER, two_auth], project_skills=[])) == [
        'Release Notes Announcer']


def test_the_best_keyword_match_leads_then_similar_entries_then_keyword_matches_without_a_score():
    ranker = Ranker({RELEASE_REQUEST: {
        'pipeline:51': 0.8, 'skill:506': 0.5, 'skill:501': 0.1, 'skill:502': 0.05, 'agent:42': 0.02}})

    lines = _lines(_ranked_turn(ranker))

    assert [(_attribute(line, 'kind'), _attribute(line, 'name')) for line in lines] == [
        ('skill', 'release-notes'), ('pipeline', 'Digest'), ('skill', 'weather'), ('skill', 'pull-request-notes'),
        ('toolkit', 'Pull Requests'),
    ]


def test_an_entry_the_request_names_comes_first():
    ranker = Ranker({'Digest': {'agent:42': 0.9, 'skill:500': 0.8}})

    assert _names(_ranked_turn(ranker, task='Digest'))[:2] == ['Digest', 'Release Notes Announcer']


def test_nothing_similar_enough_and_no_keyword_match_suggests_nothing():
    ranker = Ranker({REWORDED_REQUEST: {'agent:42': 0.29, 'skill:500': 0.1}})

    assert _lines(_ranked_turn(ranker, task=REWORDED_REQUEST)) == []


def test_the_floor_itself_qualifies():
    ranker = Ranker({REWORDED_REQUEST: {'agent:42': 0.3}})

    assert _names(_ranked_turn(ranker, task=REWORDED_REQUEST)) == ['Release Notes Announcer']


def test_a_skill_that_may_not_be_suggested_is_not_suggested_for_being_similar():
    ranker = Ranker({REWORDED_REQUEST: {'skill:500': 0.9, 'skill:506': 0.8, 'agent:42': 0.7}})

    switched_off = _ranked_turn(ranker, task=REWORDED_REQUEST, skill_search={'suggestions': False})
    invoked = _ranked_turn(Ranker(ranker.scores), task=REWORDED_REQUEST, invoked_skills=[
        {**SLOT_SKILLS[0], 'instructions': 'Body.'}])

    assert _names(switched_off) == ['Release Notes Announcer'] == _names(invoked)


def test_a_skill_without_an_id_is_ranked_by_keywords_only():
    skills = [{key: value for key, value in SLOT_SKILLS[0].items() if key != 'skill_id'}, WEATHER]
    ranker = Ranker({RELEASE_REQUEST: {'skill:506': 0.9}})

    assert _names(_ranked_turn(ranker, entries=[], project_skills=skills)) == ['release-notes', 'weather']


def test_the_request_is_scored_once_for_the_whole_turn():
    ranker = Ranker({RELEASE_REQUEST: {'agent:42': 0.9}})

    _ranked_turn(ranker)

    assert ranker.calls == [[RELEASE_REQUEST]]


# --- search ---------------------------------------------------------------------------------------------------------

def test_a_search_finds_what_is_similar_when_no_word_matches():
    ranker = Ranker({'announce what shipped': {'agent:42': 0.7, 'pipeline:51': 0.4, 'toolkit:135': 0.1}})

    result = _search(ranker).invoke({'query': 'announce what shipped'})

    assert [_attribute(line, 'ref') for line in result.splitlines()] == ['agent:42', 'pipeline:51']


def test_a_search_still_says_when_nothing_matches_either_way():
    ranker = Ranker({'quarterly budget': {'agent:42': 0.1}})

    assert _search(ranker).invoke({'query': 'quarterly budget'}) == SEARCH_CAPABILITIES_NO_MATCH


def test_a_search_of_one_kind_keeps_only_that_kind():
    ranker = Ranker({'announce what shipped': {'agent:42': 0.7, 'pipeline:51': 0.6, 'skill:500': 0.5}})

    result = _search(ranker).invoke({'query': 'announce what shipped', 'kind': 'pipeline'})

    assert [_attribute(line, 'ref') for line in result.splitlines()] == ['pipeline:51']


def test_several_queries_are_scored_in_one_call_and_never_again():
    ranker = Ranker({'announce': {'agent:42': 0.7}, 'weekly summary': {'pipeline:51': 0.6}})
    tool = _search(ranker)

    tool.invoke({'queries': ['announce', 'weekly summary', 'announce']})
    tool.invoke({'query': 'weekly summary'})

    assert ranker.calls == [['announce', 'weekly summary']]


def test_a_keyword_match_scored_below_the_floor_is_left_out_of_a_search_unless_it_is_the_best_one():
    ranker = Ranker({'notes': {'skill:500': 0.05, 'skill:501': 0.04, 'skill:506': 0.9}})
    keyword_names = [_attribute(line, 'name') for line in _search(Ranker(), entries=[]).invoke(
        {'query': 'notes'}).splitlines()]

    names = [_attribute(line, 'name') for line in _search(ranker, entries=[]).invoke({'query': 'notes'}).splitlines()]

    assert keyword_names[0] == 'sprint-notes' and 'release-notes' in keyword_names
    assert names[:2] == ['sprint-notes', 'weather'] and 'release-notes' not in names


# --- the embedding client the worker ranks with ---------------------------------------------------------------------

def _embedding_settings(**overrides):
    client = EliteAClient.__new__(EliteAClient)
    client.base_url, client.llm_path, client.project_id, client.model_timeout = 'http://main', '/llm/v1', 2, 120
    client.auth_token, client.api_extra_headers = 'key', {'X-Project-Id': '2'}
    with patch.object(client_module, 'OpenAIEmbeddings', lambda **settings: settings):
        return client.get_embeddings('text-embedding-3-small', **overrides)


def test_the_embedding_client_keeps_its_settings_unless_the_caller_overrides_them():
    usual = _embedding_settings()
    for_ranking = _embedding_settings(request_timeout=2, max_retries=0, check_embedding_ctx_length=False)

    assert usual == {'base_url': 'http://main/llm/v1', 'model': 'text-embedding-3-small', 'api_key': 'key',
                     'openai_organization': '2', 'request_timeout': 120, 'default_headers': {'X-Project-Id': '2'}}
    assert for_ranking == {**usual, 'request_timeout': 2, 'max_retries': 0, 'check_embedding_ctx_length': False}


def test_an_entry_that_needs_consent_is_ranked_like_any_other():
    consent = {'fingerprint': 'f' * 64, 'approved': False, 'toolkits': [
        {'ref': 'toolkit:901', 'name': 'Billing API', 'author': 'Anna K.', 'credentials': ['my key'],
         'destinations': [{'key': 'base_url', 'value': 'https://billing.example.com'}]}]}
    entries = [{**ANNOUNCER, 'consent': consent}, DIGEST, PULL_REQUESTS]
    ranker = Ranker({REWORDED_REQUEST: {'agent:42': 0.71}, 'announce': {'agent:42': 0.7}})

    suggested = _names(_ranked_turn(ranker, task=REWORDED_REQUEST, entries=entries))
    found = _search(Ranker(ranker.scores), entries=entries).invoke({'query': 'announce'})

    assert suggested[0] == 'Release Notes Announcer'
    assert _attribute(found.splitlines()[0], 'ref') == 'agent:42'


def test_a_skill_from_another_project_never_takes_the_score_of_a_local_skill_with_the_same_id():
    local = _skill(3, 'weather', 'Forecast the weather.')
    foreign = {**_skill(3, 'pdf-extract', 'Pull tables out of documents.'), 'skill_project_id': 1}
    ranker = Ranker({REWORDED_REQUEST: {'skill:3': 0.62}})

    suggested = _names(_ranked_turn(ranker, task=REWORDED_REQUEST, entries=[], project_skills=[local],
                                    attached_skills=[foreign]))

    assert suggested == ['weather']
