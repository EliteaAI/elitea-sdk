"""GitHub toolkit failures raise with the GitHub error attached, so a rejected credential is recognisable (#7832)."""
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from github import BadCredentialsException, GithubException
from langchain_core.tools import ToolException

from elitea_sdk.runtime.tool_outcome import credential_rejected
from elitea_sdk.tools.github.github_client import GitHubClient
from elitea_sdk.tools.github.graphql_client_wrapper import GraphQLClientWrapper


PATCH = (
    "diff --git a/new.txt b/new.txt\n"
    "new file mode 100644\n"
    "--- /dev/null\n"
    "+++ b/new.txt\n"
    "@@ -0,0 +1 @@\n"
    "+hello\n"
)
EDIT_QUERY = "f.txt\nOLD <<<<\na\n>>>> OLD\nNEW <<<<\nb\n>>>> NEW"


def _unauthorized():
    """The error PyGithub raises for a revoked token."""
    return GithubException(401, {"message": "Bad credentials"})


def _not_found():
    """The error PyGithub raises for a missing resource."""
    return GithubException(404, {"message": "Not Found"})


class RaisingRepo:
    """A repository whose every API call fails with the given error."""

    full_name = "o/r"
    default_branch = "main"

    def __init__(self, error):
        self.error = error

    def __getattr__(self, name):
        """Any repository method raises the configured error."""
        def call(*args, **kwargs):
            """Fail like the GitHub API would."""
            raise self.error
        return call


class FakeElitea:
    """The platform client: serves the patch file and artifacts."""

    def __init__(self, artifact_error=None):
        self.artifact_error = artifact_error

    def download_artifact(self, bucket_name, file_name):
        """The patch file content."""
        return PATCH

    def artifact(self, bucket):
        """An artifact client whose download fails with the configured error."""
        error = self.artifact_error

        def get_raw_content_by_filepath(filepath):
            """Fail like the artifact service would."""
            raise error
        return SimpleNamespace(get_raw_content_by_filepath=get_raw_content_by_filepath)


def _client(error, repo_unreachable=False, elitea=None):
    """A client whose GitHub calls fail with error, either at repository access or at the call itself."""
    repo = RaisingRepo(error)

    def get_repo(name):
        """The repository, or the error when the repository itself cannot be read."""
        if repo_unreachable:
            raise error
        return repo

    def search_issues(query):
        """Fail like the search API would."""
        raise error

    api = SimpleNamespace(get_repo=get_repo, search_issues=search_issues)
    return GitHubClient.model_construct(
        github_repository="o/r", active_branch="feature", github_base_branch="main",
        github_api=api, elitea=elitea or FakeElitea(),
    )


SITES = {
    "get_files_from_directory": lambda c: c.get_files_from_directory("src"),
    "list_files_in_main_branch": lambda c: c.list_files_in_main_branch(),
    "list_files_in_bot_branch": lambda c: c.list_files_in_bot_branch(),
    "get_issue": lambda c: c.get_issue(1),
    "get_commits": lambda c: c.get_commits(),
    "get_commit_changes": lambda c: c.get_commit_changes("abc"),
    "get_commits_diff": lambda c: c.get_commits_diff("abc", "def"),
    "get_pull_request": lambda c: c.get_pull_request(1),
    "list_pull_request_diffs": lambda c: c.list_pull_request_diffs(1),
    "create_branch": lambda c: c.create_branch("topic"),
    "delete_branch": lambda c: c.delete_branch("topic"),
    "create_file": lambda c: c.create_file("f.txt", "feature", file_contents="x"),
    "update_file": lambda c: c.update_file(EDIT_QUERY, "feature"),
    "delete_file": lambda c: c.delete_file("f.txt", "feature"),
    "search_issues": lambda c: c.search_issues("bug"),
    "create_issue": lambda c: c.create_issue("title"),
    "update_issue": lambda c: c.update_issue(1, title="title"),
    "list_branches_in_repo": lambda c: c.list_branches_in_repo(),
    "set_active_branch": lambda c: c.set_active_branch("topic"),
    "trigger_workflow": lambda c: c.trigger_workflow("build.yml", "main"),
    "get_workflow_status": lambda c: c.get_workflow_status("123"),
    "get_workflow_runs": lambda c: c.get_workflow_runs(),
    "get_workflow_logs": lambda c: c.get_workflow_logs("123"),
    "comment_on_issue": lambda c: c.comment_on_issue("1", "hi"),
    "create_pull_request": lambda c: c.create_pull_request("t", "b", "topic"),
    "get_issues": lambda c: c.get_issues(),
    "list_open_pull_requests": lambda c: c.list_open_pull_requests(),
    "apply_git_patch": lambda c: c.apply_git_patch(PATCH, "feature"),
    "apply_git_patch_from_file": lambda c: c.apply_git_patch_from_file("bucket", "fix.patch", "feature"),
}
SITES_FAILING_AT_THE_CALL = sorted(set(SITES) - {"apply_git_patch", "apply_git_patch_from_file", "search_issues"})
SITES_SOFT_ON_404 = {"delete_branch"}


@pytest.mark.parametrize("site", sorted(set(SITES) - {"search_issues"}))
def test_unreachable_repository_with_revoked_token_raises_a_rejected_credential(site):
    with pytest.raises(ToolException) as raised:
        SITES[site](_client(_unauthorized(), repo_unreachable=True))
    assert credential_rejected(raised.value)


@pytest.mark.parametrize("site", SITES_FAILING_AT_THE_CALL + ["search_issues"])
def test_call_with_revoked_token_raises_a_rejected_credential(site):
    with pytest.raises(ToolException) as raised:
        SITES[site](_client(_unauthorized()))
    assert credential_rejected(raised.value)


@pytest.mark.parametrize("site", ["get_issue", "get_commits", "trigger_workflow", "set_active_branch"])
def test_bad_credentials_exception_is_a_rejected_credential(site):
    with pytest.raises(ToolException) as raised:
        SITES[site](_client(BadCredentialsException(401, {"message": "Bad credentials"})))
    assert credential_rejected(raised.value)


@pytest.mark.parametrize("site", sorted(set(SITES_FAILING_AT_THE_CALL + ["search_issues"]) - SITES_SOFT_ON_404))
def test_missing_resource_raises_but_is_not_a_rejected_credential(site):
    with pytest.raises(ToolException) as raised:
        SITES[site](_client(_not_found()))
    assert not credential_rejected(raised.value)


def test_delete_branch_on_a_missing_branch_still_reports_it_not_found():
    assert _client(_not_found()).delete_branch("topic") == "Branch 'topic' not found in the repository."


def test_delete_branch_refused_by_github_raises_its_reason():
    refusal = GithubException(422, {"message": "Reference update failed"})
    with pytest.raises(ToolException, match="Cannot delete branch 'topic': Reference update failed"):
        _client(refusal).delete_branch("topic")


def test_patch_from_file_with_revoked_token_raises_once_without_reprefixing():
    with pytest.raises(ToolException) as raised:
        SITES["apply_git_patch_from_file"](_client(_unauthorized(), repo_unreachable=True))
    assert str(raised.value).startswith("Unable to apply git patch due to error:")
    assert "Unable to download patch file" not in str(raised.value)
    assert credential_rejected(raised.value)


def test_patch_from_file_that_cannot_be_downloaded_raises():
    elitea = FakeElitea()
    elitea.download_artifact = MagicMock(side_effect=_unauthorized())
    with pytest.raises(ToolException, match="^Unable to download patch file:") as raised:
        _client(_not_found(), elitea=elitea).apply_git_patch_from_file("bucket", "fix.patch", "feature")
    assert credential_rejected(raised.value)


def test_set_active_branch_with_revoked_token_raises_instead_of_not_found():
    client = _client(_unauthorized())
    with pytest.raises(ToolException) as raised:
        client.set_active_branch("topic")
    assert "not found" not in str(raised.value)
    assert str(raised.value).startswith("Failed to set active branch:")
    assert raised.value.__cause__.status == 401
    assert credential_rejected(raised.value)
    assert client.active_branch == "feature"


def test_set_active_branch_on_a_missing_branch_raises_not_found_once():
    with pytest.raises(ToolException) as raised:
        _client(_not_found()).set_active_branch("topic")
    assert str(raised.value) == "Branch 'topic' not found in repository o/r"


def test_create_branch_refused_by_github_raises_without_reprefixing():
    with pytest.raises(ToolException) as raised:
        _client(_unauthorized()).create_branch("topic")
    assert str(raised.value).startswith("Failed to create branch:")
    assert credential_rejected(raised.value)


def test_create_branch_ref_refused_raises_the_inner_message_once():
    error = _unauthorized()
    repo = RaisingRepo(error)
    repo.get_branch = lambda name: SimpleNamespace(commit=SimpleNamespace(sha="abc"))
    client = _client(error)
    client.github_api.get_repo = lambda name: repo
    with pytest.raises(ToolException) as raised:
        client.create_branch("topic")
    assert str(raised.value).startswith("Unable to create branch due to error:")
    assert "Failed to create branch" not in str(raised.value)
    assert credential_rejected(raised.value)


def test_create_file_from_unreadable_artifact_raises_the_inner_message_once():
    client = _client(_not_found(), elitea=FakeElitea(artifact_error=_unauthorized()))
    with pytest.raises(ToolException) as raised:
        client.create_file("f.txt", "feature", filepath="/bucket/a.bin")
    assert str(raised.value).startswith("Failed to retrieve artifact '/bucket/a.bin':")
    assert "Unable to create file" not in str(raised.value)
    assert credential_rejected(raised.value)


def test_delete_file_raises_the_inner_message_once():
    with pytest.raises(ToolException) as raised:
        _client(_unauthorized()).delete_file("f.txt", "feature")
    assert str(raised.value).startswith("File f.txt not found. Error:")
    assert "Unable to delete file" not in str(raised.value)
    assert credential_rejected(raised.value)


@pytest.mark.parametrize("site", ["trigger_workflow", "get_workflow_runs"])
def test_unknown_workflow_raises_the_inner_message_once(site):
    repo = RaisingRepo(_not_found())
    repo.get_workflows = lambda: []
    client = _client(_not_found())
    client.github_api.get_repo = lambda name: repo
    kwargs = {"trigger_workflow": dict(workflow_id="nope.yml", ref="main"),
              "get_workflow_runs": dict(workflow_id="nope.yml")}[site]
    with pytest.raises(ToolException) as raised:
        getattr(client, site)(**kwargs)
    assert str(raised.value) == "Workflow with ID or filename 'nope.yml' not found in repository o/r"


def test_loader_without_the_code_parser_raises(monkeypatch):
    client = _client(_not_found())
    monkeypatch.setattr(GitHubClient, "_get_files", lambda self, *args, **kwargs: [])
    monkeypatch.setitem(sys.modules, "elitea_sdk.tools.chunkers.code.codeparser", None)
    with pytest.raises(ToolException, match="^Error processing code files:"):
        client.loader(branch="feature")


def _graphql(*responses):
    """A GraphQL client whose requester answers or raises each call in turn."""
    requester = MagicMock()
    requester.base_url = "https://api.github.com"
    requester.requestJsonAndCheck.side_effect = list(responses)
    return GraphQLClientWrapper(github_graphql_instance=requester)


def _project_page(items, has_next_page):
    """One GraphQL response carrying a project and a page of its items."""
    return ({}, {"data": {"repository": {"projectV2": {
        "id": "P1", "title": "Board", "url": "https://github.com/o/projects/1", "fields": {"nodes": []},
        "items": {"nodes": items, "pageInfo": {"hasNextPage": has_next_page, "endCursor": "c1"}},
    }}}})


GRAPHQL_SITES = {
    "update_issue": lambda g: g.update_issue("I1", "title", "body"),
    "list_project_issues": lambda g: g.list_project_issues("o/r"),
    "search_project_issues": lambda g: g.search_project_issues("o/r", "status:todo"),
    "list_project_views": lambda g: g.list_project_views("o/r", 1),
    "get_project_items_by_view": lambda g: g.get_project_items_by_view("o/r", 1, 1),
}


@pytest.mark.parametrize("site", sorted(GRAPHQL_SITES))
def test_graphql_tool_with_revoked_token_raises_a_rejected_credential(site):
    with pytest.raises(ToolException) as raised:
        GRAPHQL_SITES[site](_graphql(_unauthorized()))
    assert str(raised.value).startswith("GitHub GraphQL request failed:")
    assert credential_rejected(raised.value)


@pytest.mark.parametrize("site", sorted(GRAPHQL_SITES))
def test_graphql_tool_with_server_error_raises_but_is_not_a_rejected_credential(site):
    with pytest.raises(ToolException) as raised:
        GRAPHQL_SITES[site](_graphql(GithubException(502, {"message": "Bad Gateway"})))
    assert not credential_rejected(raised.value)


@pytest.mark.parametrize("site", ["list_project_views", "get_project_items_by_view"])
def test_graphql_tool_with_malformed_repository_raises(site):
    with pytest.raises(ToolException, match="^Invalid repository format:"):
        getattr(_graphql(), site)("no-slash", 1, *([1] if site == "get_project_items_by_view" else []))


def test_list_project_issues_with_malformed_repository_raises():
    with pytest.raises(ToolException, match="^An error occurred while listing project issues:"):
        _graphql().list_project_issues("no-slash")


def test_search_project_issues_with_an_unexpected_failure_raises(monkeypatch):
    graphql = _graphql()
    monkeypatch.setattr(GraphQLClientWrapper, "_search_project_issues_internal", MagicMock(side_effect=KeyError("data")))
    with pytest.raises(ToolException, match="^An error occurred while searching project issues:"):
        graphql.search_project_issues("o/r", "status:todo")


def test_list_project_issues_keeps_the_first_page_when_a_later_page_fails():
    items = [{"id": f"item{i}", "type": "ISSUE"} for i in range(100)]
    graphql = _graphql(_project_page([], False), _project_page(items, True),
                       GithubException(502, {"message": "Bad Gateway"}))
    result = graphql.list_project_issues("o/r", items_count=150)
    assert [item["id"] for item in result["items"]] == [item["id"] for item in items]
    assert "Bad Gateway" in result["error_details"]


def test_project_items_by_view_returns_its_partial_result_when_a_later_page_fails():
    items = [{"id": f"item{i}", "type": "ISSUE"} for i in range(100)]
    view_page = ({}, {"data": {"node": {
        "title": "Board", "url": "u", "view": {"id": "V1", "name": "All", "number": 1, "filter": None},
        "items": {"nodes": items, "pageInfo": {"hasNextPage": True, "endCursor": "c1"}, "totalCount": 150},
    }}})
    graphql = _graphql(view_page, GithubException(502, {"message": "Bad Gateway"}))
    result = graphql._get_project_items_by_view_internal("P1", items_count=150, filter_by={"view": {"number": 1}})
    assert result["projectTitle"] == "Board" and result["targetView"]["name"] == "All"
    assert "Bad Gateway" in result["error_details"]


def test_project_items_by_view_with_revoked_token_on_the_first_page_raises():
    with pytest.raises(ToolException) as raised:
        _graphql(_unauthorized())._get_project_items_by_view_internal("P1", filter_by={"view": {"number": 1}})
    assert credential_rejected(raised.value)


FIELDS = [{"field_type": "DATE", "field_title": "Start", "field_id": "F1", "field_value": "2026-01-01"},
          {"field_type": "DATE", "field_title": "End", "field_id": "F2", "field_value": "2026-02-01"}]


def test_update_issue_fields_reports_its_updated_fields():
    graphql = _graphql(({}, {"data": {"ok": True}}), ({}, {"data": {"ok": True}}))
    assert graphql.update_issue_fields("P1", "I1", "C1", FIELDS, []) == ["Start", "End"]


def test_a_failed_field_request_is_reported_not_dropped():
    graphql = _graphql(GithubException(502, {"message": "Bad Gateway"}), ({}, {"data": {"ok": True}}))
    result = graphql.update_issue_fields("P1", "I1", "C1", FIELDS, [])
    assert result.startswith("Error occurred: GitHub GraphQL request failed:") and "502" in result


def test_workflow_logs_fallback_is_still_a_partial_result():
    job = SimpleNamespace(id=1, name="build", status="completed", conclusion="failure", html_url="u", steps=[],
                          logs_url=MagicMock(side_effect=RuntimeError("blob gone")))
    run = SimpleNamespace(id=5, status="completed", conclusion="failure", html_url="u", head_branch="main",
                          head_sha="abc", logs_url="https://api.github.com/logs", jobs=lambda: [job])
    repo = RaisingRepo(_not_found())
    repo.get_workflow_run = lambda run_id: run
    client = _client(_not_found())
    client.github_api.get_repo = lambda name: repo
    result = client.get_workflow_logs("5", include_logs=True)
    assert result["job_details"][0]["log_error"] == "blob gone"
    assert "note" in result
