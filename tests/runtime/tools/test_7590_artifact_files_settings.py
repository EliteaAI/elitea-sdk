"""The platform's Artifact Files settings (admin configuration) decide whether the tool is offered and its maximum
(elitea_issues#7590). They reach the runtime as markers in the internal tools list."""
from pathlib import Path

import pytest

from elitea_sdk.runtime.tools.artifact_files import (
    ARTIFACT_FILES_DISABLED_MARKER,
    ARTIFACT_FILES_MAX_MARKER_PREFIX,
    apply_artifact_files_markers,
)

MODE_FLAGS = frozenset({'lazy_tools_mode', 'code_mode'})


def _apply(tools, **kwargs):
    return apply_artifact_files_markers(tools, mode_flags=MODE_FLAGS, **kwargs)


def test_marker_names_match_what_elitea_core_sends():
    # elitea_core is a pylon plugin: a top-level checkout in a developer workspace, or under a pylon's plugins folder
    workspace = Path(__file__).resolve().parents[4]
    candidates = [path for path in (
        workspace / 'elitea_core' / 'utils' / 'artifact_files_utils.py',
        *workspace.glob('centry/pylon_*/plugins/elitea_core/utils/artifact_files_utils.py'),
    ) if path.exists()]
    if not candidates:
        pytest.skip('the elitea_core plugin is not checked out next to elitea-sdk')
    core = candidates[0].read_text()
    assert f"DISABLED_MARKER = '{ARTIFACT_FILES_DISABLED_MARKER}'" in core
    assert f"MAX_MARKER_PREFIX = '{ARTIFACT_FILES_MAX_MARKER_PREFIX}'" in core


def test_on_by_default_with_nothing_configured():
    assert _apply([]) == (['artifact_files'], None)
    assert _apply(None) == (['artifact_files'], None)


def test_other_tools_are_kept_and_not_duplicated():
    assert _apply(['ask_user', 'artifact_files']) == (['ask_user', 'artifact_files'], None)


def test_disabled_marker_turns_it_off_and_is_never_a_tool():
    assert _apply(['ask_user', ARTIFACT_FILES_DISABLED_MARKER]) == (['ask_user'], None)


def test_disabled_removes_a_tool_an_agent_listed_itself():
    assert _apply(['artifact_files', ARTIFACT_FILES_DISABLED_MARKER]) == ([], None)


def test_max_marker_is_the_cap_and_never_a_tool():
    assert _apply(['ask_user', 'artifact_files_max:7']) == (['ask_user', 'artifact_files'], 7)


def test_malformed_or_zero_max_does_not_break_the_run():
    assert _apply(['artifact_files_max:abc']) == (['artifact_files'], None)
    assert _apply(['artifact_files_max:0']) == (['artifact_files'], 1)


def test_mode_flags_are_not_tools():
    assert _apply(['lazy_tools_mode', 'code_mode', 'planner']) == (['planner', 'artifact_files'], None)


def test_pipelines_never_get_it():
    assert _apply(['planner'], is_pipeline=True) == (['planner'], None)


def test_artifact_files_tool_is_bound_directly_in_code_mode():
    pytest.importorskip('tree_sitter')  # code_mode pulls the chunkers in
    from langchain_core.tools import StructuredTool

    from elitea_sdk.runtime.tools.code_mode import DIRECT_BIND_INTERNAL_TOOLS, is_direct_bind_tool

    tool = StructuredTool.from_function(
        func=lambda: '', name='open_artifact_files', description='x',
        metadata={'toolkit_name': 'artifact_files'},
    )
    assert 'artifact_files' in DIRECT_BIND_INTERNAL_TOOLS
    assert is_direct_bind_tool(tool)


def test_a_nested_agent_does_not_get_the_tool():
    # Its tile payload never reaches the chat
    assert _apply([], is_nested=True) == ([], None)


def test_a_run_without_a_client_does_not_get_the_tool():
    assert _apply([], has_client=False) == ([], None)


def test_the_tool_can_still_be_asked_for_explicitly_by_a_top_level_run():
    assert _apply(['artifact_files']) == (['artifact_files'], None)


class _ChildClient:
    """Stands in for the platform client: records whether the child was built as a nested agent"""
    def __init__(self):
        self.nested_during_build = None

    def application(self, **kwargs):
        from elitea_sdk.runtime.toolkits.tools import _NESTED_AGENT_BUILD
        self.nested_during_build = _NESTED_AGENT_BUILD.get()
        return 'child'


def test_an_agent_built_as_another_agents_tool_is_marked_nested_and_the_mark_is_cleared():
    from elitea_sdk.runtime.toolkits.tools import _NESTED_AGENT_BUILD
    from elitea_sdk.runtime.tools.application import Application

    client = _ChildClient()
    tool = Application(name='child', description='d', client=client, args_runnable={'application_id': 1})
    assert _NESTED_AGENT_BUILD.get() is False
    assert tool._build_child({'application_id': 1}, {}) == 'child'
    assert client.nested_during_build is True
    assert _NESTED_AGENT_BUILD.get() is False  # a top-level run after it is not nested


def test_the_mark_is_cleared_when_the_child_build_fails():
    from elitea_sdk.runtime.toolkits.tools import _NESTED_AGENT_BUILD
    from elitea_sdk.runtime.tools.application import Application
    from langchain_core.tools import ToolException

    class Failing(_ChildClient):
        def application(self, **kwargs):
            raise RuntimeError('boom')

    tool = Application(name='child', description='d', client=Failing(), args_runnable={'application_id': 1})
    with pytest.raises(ToolException):
        tool._build_child({'application_id': 1}, {})
    assert _NESTED_AGENT_BUILD.get() is False
