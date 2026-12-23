"""append_file and overwrite_file change an existing file without the caller sending its old content."""

from unittest.mock import MagicMock, patch

import pytest
from azure.devops.v7_0.git.git_client import GitClient
from langchain_core.tools import ToolException
from pydantic import ValidationError

from elitea_sdk.tools.ado.repos.repos_wrapper import ReposApiWrapper

TOOLS = ["append_file", "overwrite_file"]


@pytest.fixture
def client():
    client = MagicMock(spec=GitClient)
    repository = MagicMock(id="alpha-id", default_branch="refs/heads/main")
    repository.name = "alpha"
    client.get_repository.return_value = repository
    client.get_branch.return_value.commit.commit_id = "head"
    client.get_item_content.return_value = iter([b"old line"])
    return client


@pytest.fixture
def wrapper(client):
    with patch("elitea_sdk.tools.ado.repos.repos_wrapper.GitClient", return_value=client):
        return ReposApiWrapper(
            llm=MagicMock(), organization_url="https://dev.azure.com/org", project="Digital",
            token="fake-token", repository_id="alpha", base_branch="main", active_branch="main",
        )


def _run(wrapper, tool, content="new", branch_name="dev"):
    return wrapper.run(tool, branch_name=branch_name, file_path="notes.md", content=content)


def _pushed(client):
    push = client.create_push.call_args.kwargs["push"]
    [change] = push.commits[0].changes
    assert change["changeType"] == "edit" and change["item"] == {"path": "notes.md"}
    assert push.ref_updates[0].name == "refs/heads/dev"
    return change["newContent"]["content"], push.ref_updates[0].old_object_id


@pytest.mark.parametrize("stored, expected", [
    ([b"old line"], "old line\nnew"),
    ([b"old line\n"], "old line\nnew"),
    ([b"a\r\n"], "a\r\nnew"),
    ([b""], "new"),
    (["\u0436".encode()[:1], "\u0436".encode()[1:]], "\u0436\nnew"),  # a character split between two chunks
])
def test_append_keeps_the_file_and_starts_on_a_new_line(wrapper, client, stored, expected):
    client.get_item_content.return_value = iter(stored)

    assert _run(wrapper, "append_file") == "Appended to file notes.md"
    assert _pushed(client)[0] == expected


def test_append_reads_and_pushes_the_same_commit_and_not_a_cached_copy(wrapper, client):
    wrapper._file_content_cache[("Digital", "alpha", "notes.md", "dev")] = "stale"
    client.get_branch.side_effect = [MagicMock(commit=MagicMock(commit_id="read")),
                                     MagicMock(commit=MagicMock(commit_id="someone else pushed"))]

    _run(wrapper, "append_file")

    assert client.get_item_content.call_args.kwargs["version_descriptor"].version == "read"
    assert _pushed(client) == ("old line\nnew", "read")


@pytest.mark.parametrize("tool", TOOLS)
def test_a_parallel_call_cannot_move_the_write_to_another_branch(wrapper, client, tool):
    commit = client.get_branch.return_value

    def parallel_call_resets_the_branch(**_):
        wrapper.active_branch = "main"
        return commit

    client.get_branch.side_effect = parallel_call_resets_the_branch
    _run(wrapper, tool)

    assert client.get_branch.call_args.kwargs["name"] == "dev"
    assert _pushed(client)  # to refs/heads/dev


def test_append_refuses_a_file_that_is_not_text(wrapper, client):
    client.get_item_content.return_value = iter([b"\x89PNG\xff"])
    with pytest.raises(ToolException, match="not a UTF-8 text file"):
        _run(wrapper, "append_file")
    client.create_push.assert_not_called()


def test_append_to_a_missing_file_changes_nothing(wrapper, client):
    client.get_item_content.side_effect = Exception("TF401174: item could not be found")
    with pytest.raises(ToolException, match="TF401174"):
        _run(wrapper, "append_file")
    client.create_push.assert_not_called()


def test_overwrite_replaces_everything_without_reading(wrapper, client):
    assert _run(wrapper, "overwrite_file") == "Overwrote file notes.md"
    assert _pushed(client) == ("new", "head")
    client.get_item_content.assert_not_called()


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("branch_name", ["main", ""])
def test_the_base_branch_is_protected(wrapper, client, tool, branch_name):
    assert "protected" in _run(wrapper, tool, branch_name=branch_name)
    client.create_push.assert_not_called()


@pytest.mark.parametrize("tool", TOOLS)
def test_empty_content_is_refused(wrapper, client, tool):
    schema = next(t for t in wrapper.get_available_tools() if t["name"] == tool)
    assert schema["group"] == "write"
    with pytest.raises(ValidationError):
        schema["args_schema"](branch_name="dev", file_path="notes.md", content="")
    with pytest.raises(ToolException, match="empty"):
        _run(wrapper, tool, content="")
    client.create_push.assert_not_called()
