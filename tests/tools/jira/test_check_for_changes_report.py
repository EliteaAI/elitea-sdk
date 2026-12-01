"""The report of the Jira change check: status, counts, listed issues and the scope of the index."""
import pytest

from elitea_sdk.tools import index_change_check as check

from .test_check_for_changes import MARCH, build_world, checked, index

EMPTY_GROUPS = {"added": [], "changed": [], "removed": []}


@pytest.fixture(params=["2", "3"], ids=["v2", "v3"])
def world(request, monkeypatch):
    return build_world(monkeypatch, request.param)


def counts_of(report):
    return {name: report["counts"][name] for name in ("added", "changed", "removed")}


class TestUpToDate:

    def test_an_index_equal_to_the_source_reports_up_to_date_with_zero_changes(self, world):
        toolkit, _, _ = world
        index(toolkit)

        report = checked(toolkit)

        assert report["status"] == check.STATUS_UP_TO_DATE
        assert counts_of(report) == {"added": 0, "changed": 0, "removed": 0}
        assert report["items"] == EMPTY_GROUPS
        assert report["listing_complete"] is True

    def test_two_checks_in_a_row_give_the_same_report(self, world):
        toolkit, _, store = world
        index(toolkit)
        rows_before = dict(store.rows)

        first = checked(toolkit)
        second = checked(toolkit)

        assert first == second
        assert second["status"] == check.STATUS_UP_TO_DATE
        assert store.rows == rows_before

    def test_an_index_with_a_saved_jql_that_still_matches_reports_up_to_date(self, world):
        toolkit, _, _ = world
        index(toolkit, jql="project = AAA")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_UP_TO_DATE
        assert counts_of(report) == {"added": 0, "changed": 0, "removed": 0}


class TestAdded:

    def test_a_new_issue_is_added_and_the_recommendation_is_add_only(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(104, "AAA-4")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_ADD_ONLY
        assert counts_of(report) == {"added": 1, "changed": 0, "removed": 0}
        assert report["items"] == {"added": ["AAA-4"], "changed": [], "removed": []}

    def test_several_new_issues_are_all_added_and_the_old_ones_stay_unchanged(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(104, "AAA-4")
        jira.put(105, "AAA-5")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_ADD_ONLY
        assert counts_of(report) == {"added": 2, "changed": 0, "removed": 0}
        assert sorted(report["items"]["added"]) == ["AAA-4", "AAA-5"]
        assert report["counts"]["unchanged"] == 3

    def test_a_new_issue_in_an_empty_index_is_added(self, monkeypatch):
        toolkit, jira, _ = build_world(monkeypatch)
        jira.issues.clear()
        index(toolkit)
        jira.put(201, "AAA-9")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_ADD_ONLY
        assert report["items"]["added"] == ["AAA-9"]


class TestChanged:

    def test_an_edited_issue_is_changed_and_the_recommendation_is_a_clean_reindex(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(101, "AAA-1", updated=MARCH, summary="edited summary")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_NEEDS_CLEAN_REINDEX
        assert counts_of(report) == {"added": 0, "changed": 1, "removed": 0}
        assert report["items"] == {"added": [], "changed": ["AAA-1"], "removed": []}

    def test_an_update_of_a_field_that_is_not_indexed_is_changed(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(102, "AAA-2", updated=MARCH, customfield_10000="not a field of the index")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_NEEDS_CLEAN_REINDEX
        assert report["items"]["changed"] == ["AAA-2"]

    def test_the_same_instant_in_another_offset_is_not_changed(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(103, "AAA-3", updated="2026-01-01T13:00:00.000+0300")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_UP_TO_DATE
        assert counts_of(report) == {"added": 0, "changed": 0, "removed": 0}

    def test_an_edit_next_to_a_new_issue_needs_a_clean_reindex(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(101, "AAA-1", updated=MARCH)
        jira.put(104, "AAA-4")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_NEEDS_CLEAN_REINDEX
        assert counts_of(report) == {"added": 1, "changed": 1, "removed": 0}


class TestScopeOfTheIndex:

    def test_an_issue_the_saved_jql_never_selects_is_not_added(self, world):
        toolkit, jira, _ = world
        index(toolkit, jql="project = AAA")
        jira.put(201, "BBB-1")
        jira.put(202, "BBB-2", updated=MARCH)

        report = checked(toolkit)

        assert report["status"] == check.STATUS_UP_TO_DATE
        assert counts_of(report) == {"added": 0, "changed": 0, "removed": 0}
        assert report["items"] == EMPTY_GROUPS

    def test_a_new_issue_inside_the_saved_jql_is_added_and_one_outside_is_not(self, world):
        toolkit, jira, _ = world
        index(toolkit, jql="project = AAA")
        jira.put(104, "AAA-4")
        jira.put(201, "BBB-1")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_ADD_ONLY
        assert report["items"] == {"added": ["AAA-4"], "changed": [], "removed": []}

    def test_the_listing_asks_for_the_saved_jql_only(self, world):
        toolkit, jira, _ = world
        index(toolkit, jql="project = AAA")
        jira.calls.clear()

        checked(toolkit)

        assert {call["jql"] for call in jira.calls} == {"project = AAA"}

    def test_an_index_without_a_saved_jql_counts_a_new_issue_of_any_project(self, world):
        toolkit, jira, _ = world
        index(toolkit)
        jira.put(201, "BBB-1")

        report = checked(toolkit)

        assert report["status"] == check.STATUS_ADD_ONLY
        assert report["items"]["added"] == ["BBB-1"]

    def test_an_issue_past_the_saved_cap_is_not_added(self, world):
        toolkit, _, _ = world
        index(toolkit, max_total_issues=2)

        report = checked(toolkit)

        assert counts_of(report)["added"] == 0
        assert report["items"]["added"] == []
        assert report["status"] == check.STATUS_INCOMPLETE
