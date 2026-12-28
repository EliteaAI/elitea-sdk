"""#8105: who changed a wiki page and when, read from the history of its file in the wiki's repository."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from azure.devops.exceptions import AzureDevOpsServiceError
from langchain_core.tools import ToolException

from elitea_sdk.tools.ado.wiki.ado_wrapper import AzureDevOpsApiWrapper


def _commit(n, day):
    return SimpleNamespace(commit_id=f"c{n}", comment=f"Updated {n}", author=SimpleNamespace(
        name=f"User {n}", email=f"u{n}@x", date=datetime(2026, 12, day, 10, 15, tzinfo=timezone.utc)))


@pytest.fixture
def wiki():
    page = SimpleNamespace(id=12, path="/Guide/Setup", git_item_path="/Guide/Setup.md", url="u")
    api = AzureDevOpsApiWrapper.model_construct(
        organization_url="https://dev.azure.com/x", project="p", default_wiki_identifier="p.wiki")
    api._client = MagicMock()
    api._client.get_page.return_value = api._client.get_page_by_id.return_value = SimpleNamespace(eTag="e", page=page)
    repos = MagicMock(active_branch="wikiMaster")
    repos._get_commits.return_value = [_commit(2, 20), _commit(1, 3)]
    api._get_repos_wrapper = lambda _wiki: repos
    for name, value in (("repos", repos), ("page", page)):
        object.__setattr__(api, name, value)
    return api


def test_each_revision_has_its_own_author_and_date_newest_first(wiki):
    result = wiki.get_wiki_page_revisions(page_path="/Guide/Setup")

    assert result == {
        "page": {"id": 12, "path": "/Guide/Setup", "git_item_path": "/Guide/Setup.md"},
        "revisions": [
            {"version": "c2", "author": "User 2", "email": "u2@x", "date": "2026-12-20T10:15:00+00:00", "message": "Updated 2"},
            {"version": "c1", "author": "User 1", "email": "u1@x", "date": "2026-12-03T10:15:00+00:00", "message": "Updated 1"},
        ],
    }
    wiki.repos._get_commits.assert_called_once_with("/Guide/Setup.md", "wikiMaster", 10)


def test_the_id_wins_over_the_path(wiki):
    wiki.get_wiki_page_revisions(page_path="/Other", page_id=12, top=1)

    assert wiki._client.get_page_by_id.call_args.kwargs["id"] == 12
    wiki._client.get_page.assert_not_called()
    assert wiki.repos._get_commits.call_args.args[2] == 1


def test_a_code_wiki_is_read_on_its_published_branch(wiki):
    wiki.repos.active_branch = "release"
    wiki.page.git_item_path = "/docs/Guide/Setup.md"
    wiki.get_wiki_page_revisions(page_id=12)

    assert wiki.repos._get_commits.call_args.args[:2] == ("/docs/Guide/Setup.md", "release")


def test_a_page_without_history(wiki):
    wiki.repos._get_commits.return_value = []
    assert wiki.get_wiki_page_revisions(page_id=12)["revisions"] == []


@pytest.mark.parametrize("path", [None, "/", "/Guide"])
def test_a_page_without_its_own_file_does_not_show_the_history_of_others(wiki, path):
    wiki.page.path, wiki.page.git_item_path = path or "/Folder", path
    with pytest.raises(ToolException, match="has no revisions of its own"):
        wiki.get_wiki_page_revisions(page_path="/")
    wiki.repos._get_commits.assert_not_called()


def test_a_missing_page_says_so(wiki):
    wiki._client.get_page.side_effect = AzureDevOpsServiceError(MagicMock(
        message="Wiki page '/No' could not be found. Ensure that the path of the page is correct and the page exists.", inner_exception=None))
    with pytest.raises(ToolException, match="'/No' not found"):
        wiki.get_wiki_page_revisions(page_path="/No")
    wiki.repos._get_commits.assert_not_called()


@pytest.mark.parametrize("where", ["repository", "commits"])
def test_a_token_without_code_read_gets_a_clear_message(wiki, where):
    if where == "repository":
        wiki._get_repos_wrapper = lambda _wiki: None
        wiki._repos_wrapper_error = lambda _wiki: "TF401019: no permission"
    else:
        wiki.repos._get_commits.side_effect = ToolException("TF401019: no permission")
    with pytest.raises(ToolException, match=r"TF401019.*Code \(Read\)"):
        wiki.get_wiki_page_revisions(page_id=12)


def test_the_tool_is_offered_as_a_read_tool(wiki):
    tool = next(t for t in wiki.get_available_tools() if t["name"] == "get_wiki_page_revisions")
    schema = tool["args_schema"]
    assert schema(page_id=1).top == 10
    for bad in (0, 101):
        with pytest.raises(ValueError):
            schema(page_id=1, top=bad)
