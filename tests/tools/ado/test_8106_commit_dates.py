"""get_commits gives each commit its own date (#8106)."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from azure.devops.v7_0.git.git_client import GitClient
from azure.devops.v7_0.git.models import GitCommitRef, GitUserDate

from elitea_sdk.tools.ado.repos.repos_wrapper import ReposApiWrapper


def test_each_commit_has_its_own_date():
    client = MagicMock(spec=GitClient)
    repository = MagicMock(id="alpha-id", default_branch="refs/heads/main")
    repository.name = "alpha"
    client.get_repository.return_value = repository
    dates = [datetime(2026, 12, 20, 9, 30, tzinfo=timezone.utc), datetime(2026, 11, 3, 18, 5, tzinfo=timezone.utc)]
    client.get_commits.return_value = [
        GitCommitRef(commit_id=str(number), author=GitUserDate(name="Alex Smith", date=date), comment="change")
        for number, date in enumerate(dates)
    ]
    with patch("elitea_sdk.tools.ado.repos.repos_wrapper.GitClient", return_value=client):
        wrapper = ReposApiWrapper(
            llm=MagicMock(), organization_url="https://dev.azure.com/org", project="Digital",
            token="fake-token", repository_id="alpha", base_branch="main", active_branch="main",
        )

    assert [commit["createdAt"] for commit in wrapper.get_commits()] == [str(date) for date in dates]
