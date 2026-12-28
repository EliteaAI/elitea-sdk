"""#8098: parallel calls of one ADO Repos toolkit each work on the repository and branch they name."""

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pytest
from azure.devops.v7_0.git.git_client import GitClient

from elitea_sdk.tools.ado.repos.repos_wrapper import ReposApiWrapper

WRITES = {
    "append_file": {"content": "new"},
    "overwrite_file": {"content": "new"},
    "create_file": {"file_contents": "new"},
    "update_file": {"update_query": "OLD <<<<\nold\n>>>> OLD\nNEW <<<<\nnew\n>>>> NEW"},
    "delete_file": {},
}


class _Ado:
    """A simulated ADO client. The first request of each call waits for its turn, so two calls overlap."""

    def __init__(self):
        self.pushes = []
        self.reads = []
        self.gates = {}  # repository -> (its call has started, its call may go on)
        self.client = client = MagicMock(spec=GitClient)
        client.get_repository.side_effect = self._repository
        client.get_branches.side_effect = lambda **kwargs: self._pause(kwargs) or [
            self._branch(name) for name in ("main", "dev", "trunk")]
        client.get_branch.side_effect = lambda **kwargs: self._pause(kwargs) or self._branch(kwargs["name"])
        client.get_item.side_effect = self._no_such_item
        client.get_item_content.side_effect = lambda **kwargs: self._pause(kwargs) or iter([b"old"])
        client.get_item_text.side_effect = self._text
        client.create_push.side_effect = self._push

    @staticmethod
    def _repository(repository_id, *_args, **_kwargs):
        repository = MagicMock(id=repository_id, default_branch="refs/heads/main")
        repository.name = repository_id
        return repository

    @staticmethod
    def _branch(name):
        branch = MagicMock(commit=MagicMock(commit_id=f"head of {name}"))
        branch.name = name
        return branch

    def _pause(self, kwargs):
        started, go_on = self.gates.get(kwargs["repository_id"], (None, None))
        if started and not started.is_set():
            started.set()
            assert go_on.wait(10)

    def _no_such_item(self, **kwargs):
        self._pause(kwargs)
        raise Exception("not found")

    def _text(self, **kwargs):
        self._pause(kwargs)
        self.reads.append((kwargs["repository_id"], kwargs["path"], kwargs["version_descriptor"].version))
        return iter([b"old"])

    def _push(self, push, repository_id, **_kwargs):
        [change] = push.commits[0].changes
        self.pushes.append((repository_id, change["item"]["path"], push.ref_updates[0].name.removeprefix("refs/heads/")))


@pytest.fixture
def ado():
    return _Ado()


@pytest.fixture
def wrapper(ado):
    with patch("elitea_sdk.tools.ado.repos.repos_wrapper.GitClient", return_value=ado.client):
        wrapper = ReposApiWrapper(
            llm=MagicMock(), organization_url="https://dev.azure.com/org", project="Digital", token="fake-token",
            repositories=["alpha", "beta"], base_branch="main", active_branch="main",
        )
    for repository in ("alpha", "beta"):  # looked up now, so that a call pauses inside its tool and not before it
        wrapper.run("list_branches_in_repo", repository_id=repository)
    return wrapper


def _write(wrapper, tool, repository, branch="dev"):
    return wrapper.run(tool, repository_id=repository, branch_name=branch, file_path=f"{repository}.md", **WRITES[tool])


def _overlap(ado, alpha, beta):
    """Start `alpha`, then `beta`, finish `alpha`, then `beta`; each call works on the repository of its name."""
    ado.gates = {name: (threading.Event(), threading.Event()) for name in ("alpha", "beta")}
    with ThreadPoolExecutor(2) as pool:
        try:
            calls = []
            for name, call in (("alpha", alpha), ("beta", beta)):
                calls.append(pool.submit(call))
                assert ado.gates[name][0].wait(10)
            results = []
            for name, running in zip(("alpha", "beta"), calls):
                ado.gates[name][1].set()
                results.append(running.result(10))
        finally:
            for _started, go_on in ado.gates.values():
                go_on.set()
    ado.gates = {}
    return results


@pytest.mark.parametrize("tool", WRITES)
def test_a_read_of_another_repository_does_not_move_the_write(wrapper, ado, tool):
    _overlap(ado, lambda: _write(wrapper, tool, "alpha"),
             lambda: wrapper.run("read_file", repository_id="beta", branch="trunk", file_path="beta.md"))

    assert ado.pushes == [("alpha", "alpha.md", "dev")]
    assert ado.reads[-1] == ("beta", "beta.md", "trunk")


@pytest.mark.parametrize("tool", WRITES)
def test_two_writes_go_to_their_own_repository(wrapper, ado, tool):
    _overlap(ado, lambda: _write(wrapper, tool, "alpha"), lambda: _write(wrapper, tool, "beta", branch="trunk"))

    assert ado.pushes == [("alpha", "alpha.md", "dev"), ("beta", "beta.md", "trunk")]


def test_the_base_branch_check_uses_the_repository_of_its_own_call(wrapper, ado):
    wrapper._repo_state[("Digital", "beta")] = {
        "searchable_name": "beta", "base_branch": "trunk", "active_branch": "trunk"}

    refusals = _overlap(ado, lambda: wrapper.run("read_file", repository_id="alpha", branch="dev", file_path="a.md"),
                        lambda: _write(wrapper, "append_file", "beta", branch="main"))
    assert refusals[1] == "Appended to file beta.md"  # main is the base branch of alpha only
    assert ado.pushes == [("beta", "beta.md", "main")]
    assert "protected" in _write(wrapper, "append_file", "beta", branch="trunk")
    assert "protected" in _write(wrapper, "append_file", "alpha", branch="main")


def test_a_branch_set_during_another_call_holds_for_later_calls_of_that_repository_only(wrapper, ado):
    _overlap(ado, lambda: _write(wrapper, "append_file", "alpha"),
             lambda: wrapper.run("set_active_branch", repository_id="beta", branch_name="trunk"))
    ado.client.get_items.return_value = []

    versions = {}
    for repository in ("alpha", "beta"):
        wrapper.run("list_files", repository_id=repository)
        versions[repository] = ado.client.get_items.call_args.kwargs["version_descriptor"].version

    assert ado.pushes == [("alpha", "alpha.md", "dev")]
    assert versions == {"alpha": "main", "beta": "trunk"}


def test_a_call_leaves_the_toolkit_unbound(wrapper):
    _write(wrapper, "append_file", "alpha")
    assert (wrapper.repository_id, wrapper.active_branch, wrapper.base_branch) == (None, "main", "main")
