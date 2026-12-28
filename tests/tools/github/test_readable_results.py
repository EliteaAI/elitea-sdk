"""GitHub tools hand back data the UI can format, never a Python repr (#2030)."""

import json
from types import SimpleNamespace

import pytest

from elitea_sdk.tools.github.github_client import GitHubClient
from elitea_sdk.tools.github.graphql_client_wrapper import GraphQLClientWrapper

MISSING_FIELDS = [{"field": "Priority", "reason": "Option 'P9' not found. Available options: ['P1', 'P2']"}]


def _paginated(items):
    return SimpleNamespace(get_page=lambda page: items if page == 0 else [])


def _comment(body, user="ann"):
    return SimpleNamespace(body=body, user=SimpleNamespace(login=user))


def _commit(message):
    return SimpleNamespace(commit=SimpleNamespace(message=message))


def _get_pull_request(monkeypatch, comments, commits):
    pull = SimpleNamespace(
        title="Fix login", body="Body", html_url="https://example.test/pull/1", state="open",
        head=SimpleNamespace(ref="fix/login"), base=SimpleNamespace(ref="main"),
        get_issue_comments=lambda: _paginated(comments), get_commits=lambda: _paginated(commits),
    )
    repo = SimpleNamespace(get_pull=lambda number: pull)
    monkeypatch.setattr(GitHubClient, "_get_repo", lambda self, repo_name=None: repo)
    return GitHubClient.model_construct().get_pull_request("1")


class TestGetPullRequest:
    def test_comments_and_commits_are_structured(self, monkeypatch):
        result = _get_pull_request(monkeypatch, [_comment("it's\n\"fine\"")], [_commit("fix: x\n\nbody")])

        assert result["comments"] == [{"body": "it's\n\"fine\"", "user": "ann"}]
        assert result["commits"] == [{"message": "fix: x\n\nbody"}]

    def test_no_comments_or_commits_are_empty_lists(self, monkeypatch):
        result = _get_pull_request(monkeypatch, [], [])

        assert (result["comments"], result["commits"]) == ([], [])

    def test_comments_that_fit_the_budget_are_all_kept(self, monkeypatch):
        result = _get_pull_request(monkeypatch, [_comment("word " * 80) for _ in range(11)], [_commit("fix")])

        assert len(result["comments"]) == 11
        assert result["commits"] == [{"message": "fix"}]

    def test_items_over_the_budget_are_left_out(self, monkeypatch):
        comments = [_comment("word " * 900) for _ in range(3)]
        commits = [_commit("word " * 900), _commit("fix")]

        result = _get_pull_request(monkeypatch, comments, commits)

        assert len(result["comments"]) == 2
        assert result["commits"] == []


class TestProjectIssueFields:
    @pytest.fixture
    def wrapper(self, monkeypatch):
        issue = {"item_id": "I", "issue_item_id": "II", "item_labels": [], "item_assignees": []}
        project = {"project": {"number": 1, "items": {"nodes": []}}, "projectId": "P"}
        stubs = {
            "get_project": project,
            "_get_repo_extra_info": ("R", [], []),
            "create_draft_issue": "D",
            "convert_draft_issue": (7, "I", "II"),
            "_find_issue_in_project": issue,
            "update_issue": None,
            "update_issue_fields": ["Status"],
        }
        for name, value in stubs.items():
            monkeypatch.setattr(GraphQLClientWrapper, name, lambda self, *args, _value=value, **kwargs: _value)
        return GraphQLClientWrapper.model_construct()

    @pytest.mark.parametrize("missing_fields", [[], MISSING_FIELDS])
    @pytest.mark.parametrize("action", ["created", "updated"])
    def test_field_lists_are_json(self, wrapper, monkeypatch, action, missing_fields):
        monkeypatch.setattr(
            GraphQLClientWrapper, "get_project_fields", lambda self, *args, **kwargs: ([{"id": "F"}], missing_fields)
        )
        arguments = {"board_repo": "o/r", "project_title": "Board", "title": "T", "body": "B", "fields": {"Status": "Done"}}

        if action == "created":
            result = wrapper.create_issue_on_project(**arguments)
        else:
            result = wrapper.update_issue_on_project(issue_number="7", **arguments)

        expected = f"The issue with number '7' has been {action}.\nResponse on update fields: [\"Status\"]"
        if missing_fields:
            expected += f",\nExcept for the fields: {json.dumps(missing_fields)}"
        assert result == f"{expected}."
