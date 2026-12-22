"""add_pull_request_tags sends one label call per tag and reports what was added before a failure."""

from unittest.mock import MagicMock, patch

import pytest
from azure.devops.v7_0.git.git_client import GitClient
from langchain_core.tools import ToolException
from pydantic import ValidationError

from elitea_sdk.tools.ado.repos.repos_wrapper import ReposApiWrapper


@pytest.fixture
def client():
    client = MagicMock(spec=GitClient)
    repository = MagicMock(id="alpha-id", default_branch="refs/heads/main")
    repository.name = "alpha"
    client.get_repository.return_value = repository
    return client


@pytest.fixture
def wrapper(client):
    with patch("elitea_sdk.tools.ado.repos.repos_wrapper.GitClient", return_value=client):
        return ReposApiWrapper(
            llm=MagicMock(), organization_url="https://dev.azure.com/org", project="Digital",
            token="fake-token", repository_id="alpha", base_branch="main", active_branch="main",
        )


def test_each_tag_is_one_call_on_the_pull_request(wrapper, client):
    result = wrapper.run("add_pull_request_tags", pull_request_id=12, tags=["backend", " needs review "])

    calls = [call.kwargs for call in client.create_pull_request_label.call_args_list]
    assert [call.pop("label").name for call in calls] == ["backend", "needs review"]
    assert calls == [
        {"repository_id": wrapper.repository_id, "pull_request_id": 12, "project": "Digital"}
    ] * 2
    assert result == "Added tags to pull request 12: backend, needs review"


@pytest.mark.parametrize("tags", [[], ["backend", "  "]])
def test_blank_tags_are_refused_before_any_call(wrapper, client, tags):
    with pytest.raises(ToolException, match="no tag can be blank"):
        wrapper.add_pull_request_tags(12, tags)
    client.create_pull_request_label.assert_not_called()


def test_failure_names_the_failed_tag_and_the_added_ones(wrapper, client):
    client.create_pull_request_label.side_effect = [MagicMock(), Exception("TF401027: no permission")]

    with pytest.raises(ToolException) as error:
        wrapper.add_pull_request_tags(12, ["backend", "urgent", "later"])

    assert "'urgent'" in str(error.value) and "TF401027" in str(error.value)
    assert str(error.value).endswith("before the error: backend")
    assert client.create_pull_request_label.call_count == 2


def test_tool_is_offered_as_a_write_tool_with_a_non_empty_tag_list(wrapper):
    tool = next(t for t in wrapper.get_available_tools() if t["name"] == "add_pull_request_tags")

    assert tool["group"] == "write"
    with pytest.raises(ValidationError):
        tool["args_schema"](pull_request_id=12, tags=[])
