"""An agent chat with project skills: the agent's own skills come first, project skills are suggested only when the
request shares enough words with them, and a work request nothing fits goes to search_skills (#7963, #7951)."""
from elitea_sdk.runtime.langchain.constants import (
    INSTRUCTION_REFERENCED_HINT,
    SKILL_SUGGESTIONS_AGENT_GROUP,
    SKILL_SUGGESTIONS_PROJECT_GROUP,
)
from elitea_sdk.runtime.tools.skill_tools import SkillRegistry, render_skill_suggestions
from tests.runtime.fixtures_6748_shipped_skill_turns import capture_turn

WORK_REQUEST_TRIGGER = 'asks to write, review, analyse, plan, look up or change something'


def _skill(skill_id, name, description, **extra):
    return {'skill_id': skill_id, 'skill_project_id': 7, 'skill_version_id': 100 + skill_id,
            'name': name, 'description': description, 'instructions': f'Body of {name}.', **extra}


TEAM_BUG_REPORT = _skill(1, 'team-bug-report', "Write a bug report in this team's format.", origin='agent')
POOL = [
    _skill(10, 'jira-bug-report', 'Write a bug report for a Jira issue with steps to reproduce.'),
    _skill(11, 'qa-bug-report', 'Write a QA bug report with severity and steps to reproduce.'),
    _skill(12, 'sql-review', 'Review SQL queries for injection risk and performance problems.'),
    _skill(13, 'weather-reporter', 'Report the current weather for a city.'),
]
BUG_REQUESTS = (
    'Write a bug report: the login button does nothing on Safari.',
    'Please write a bug report for the checkout crash.',
    'Can you report this bug: search returns nothing for quoted terms?',
    'I need a bug report for the export button being disabled.',
)


def _suggested(block):
    return [line.split(':', 1)[0] for line in block.splitlines()[2:-1] if line not in (
        SKILL_SUGGESTIONS_AGENT_GROUP, SKILL_SUGGESTIONS_PROJECT_GROUP)]


def _groups(block):
    lines = block.splitlines()[2:-1]
    if SKILL_SUGGESTIONS_AGENT_GROUP not in lines:
        return [], [line.split(':', 1)[0] for line in lines]
    agent_end = lines.index(SKILL_SUGGESTIONS_PROJECT_GROUP) if SKILL_SUGGESTIONS_PROJECT_GROUP in lines else len(lines)
    return ([line.split(':', 1)[0] for line in lines[1:agent_end]],
            [line.split(':', 1)[0] for line in lines[agent_end + 1:]])


def _render(task, attached=(TEAM_BUG_REPORT,), pool=POOL, excluded=()):
    registry = SkillRegistry.from_sources(list(attached), list(pool))
    return render_skill_suggestions(registry, task, excluded, list(attached))


def test_the_agents_own_skill_comes_first_for_every_request_like_7951s():
    for request in BUG_REQUESTS:
        agent_skills, project_skills = _groups(_render(request))

        assert agent_skills == ['team-bug-report'], request
        assert 'team-bug-report' not in project_skills, request


def test_the_agents_own_skills_are_shown_even_when_the_request_shares_no_word_with_them():
    agent_skills, project_skills = _groups(_render('What is 2 + 2?'))

    assert agent_skills == ['team-bug-report']
    assert project_skills == []


def test_a_project_copy_with_the_agents_skill_name_is_never_suggested_as_a_project_skill():
    copy = _skill(20, 'team-bug-report', 'A project copy of the bug report skill.')
    block = _render(BUG_REQUESTS[0], pool=POOL + [copy])

    assert block.count('team-bug-report') == 1
    assert "team-bug-report: Write a bug report in this team's format." in block


def test_an_agent_skill_already_loaded_or_user_only_is_not_offered_again():
    user_only = _skill(2, 'deploy-runbook', 'Deploy the service to production.', disable_model_invocation=True)
    agent_skills, _project = _groups(_render(BUG_REQUESTS[0], attached=(TEAM_BUG_REPORT, user_only),
                                             excluded=['team-bug-report']))

    assert agent_skills == []


def test_a_project_skill_sharing_one_word_with_the_request_is_not_suggested():
    assert _suggested(_render('What is the weather like?', attached=())) == []


def test_a_project_skill_sharing_two_words_with_the_request_is_suggested():
    assert _suggested(_render('Report the weather in Paris', attached=())) == ['weather-reporter']


def test_a_project_skill_the_request_names_is_suggested_even_with_one_shared_word():
    assert 'sql-review' in _suggested(_render('use sql-review on this', attached=()))


def test_a_suggestible_skill_ranked_below_unsuggestible_ones_is_still_found():
    crowd = [_skill(30 + i, f'deploy-{word}', f'Deploy {word} deploy deploy.') for i, word in enumerate(
        ('alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta'))]
    target = _skill(40, 'deploy-checklist', 'Checklist before a production deploy.')

    assert _suggested(_render('deploy checklist for production', attached=(), pool=crowd + [target])) \
        == ['deploy-checklist']


def test_an_agent_skill_named_in_the_instructions_keeps_its_hint():
    referenced = {**TEAM_BUG_REPORT, 'instruction_referenced': True}

    assert INSTRUCTION_REFERENCED_HINT in _render('What is 2 + 2?', attached=(referenced,))


def test_an_agent_without_skills_of_its_own_gets_project_suggestions_without_groups():
    block = _render(BUG_REQUESTS[0], attached=())

    assert SKILL_SUGGESTIONS_AGENT_GROUP not in block
    assert SKILL_SUGGESTIONS_PROJECT_GROUP not in block
    assert set(_suggested(block)) <= {'jira-bug-report', 'qa-bug-report'}


def test_a_work_request_nothing_fits_is_sent_to_search_skills():
    turn = capture_turn({'attached_skills': [TEAM_BUG_REPORT], 'project_skills': POOL}, task=BUG_REQUESTS[0])

    assert WORK_REQUEST_TRIGGER in turn['suffix']
    assert 'call search_skills first' in turn['suffix']
    assert "this agent's own skills first" in turn['prefix']
    assert "When one of this agent's own skills fits a need, use it for that need rather than a project skill." \
        in turn['prefix']


def test_search_skills_tells_the_model_to_search_again_with_other_words():
    turn = capture_turn({'project_skills': POOL}, task=BUG_REQUESTS[0])
    description = next(tool['function']['description'] for tool in turn['tools']
                       if tool['function']['name'] == 'search_skills')

    assert 'search once more with other words for the same need' in description
    assert 'If nothing matches, answer normally.' not in description


def test_a_tilde_turn_searches_only_for_what_the_started_skill_does_not_cover():
    turn = capture_turn({'project_skills': POOL, 'invoked_skills': [POOL[2]]}, task='~sql-review this query')

    assert 'call search_skills only for a part of the request they do not cover' in turn['suffix']
    assert WORK_REQUEST_TRIGGER not in turn['suffix']
    assert '<suggested_skills>' not in turn['suffix']


def test_a_project_skill_with_a_one_word_name_the_request_names_is_suggested():
    changelog = _skill(50, 'changelog', 'Draft release notes from merged pull requests.')

    assert _suggested(_render('use changelog please', attached=(), pool=[changelog])) == ['changelog']


def test_a_project_skill_far_below_the_best_suggestion_is_left_out():
    best = _skill(60, 'incident-postmortem', 'Write an outage incident postmortem with a timeline, impact and follow-up actions.')
    weak = _skill(61, 'team-calendar', 'Plan team events on the calendar: holidays, offsites, standups, retros and a '
                                       'monthly incident slot, with a timeline of who attends each event.')
    unrelated = [_skill(70 + i, f'filler-{i}', 'Cooking pasta and baking bread.') for i in range(8)]

    assert _suggested(_render('write the outage incident postmortem with a timeline', attached=(),
                              pool=[best, weak] + unrelated)) == ['incident-postmortem']


def test_an_agent_chat_shows_the_agents_own_skills_in_the_suggestions_it_receives():
    turn = capture_turn({'attached_skills': [TEAM_BUG_REPORT], 'project_skills': POOL}, task='What is 2 + 2?')

    assert f"{SKILL_SUGGESTIONS_AGENT_GROUP}\nteam-bug-report: Write a bug report in this team's format." \
        in turn['suffix']
