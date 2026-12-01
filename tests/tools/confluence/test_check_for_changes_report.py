"""The report of `check_for_changes` on a Confluence index: what it calls added, changed and removed.

Each test indexes a faked source with a real `_base_loader` run, changes the source, then checks.
Lives outside tests/tools/index/ because CI skips that directory.
"""
import pytest

from tests.tools.confluence.test_check_for_changes import (
    LATER, SPACE, WHEN, FakeConfluence, check_after, counts, edit, page)

CLOUD_LATER = "2024-04-01T08:00:00.000Z"

# One scope shape each: a new page enters the scope by the way that scope lists its pages
NEW_PAGE_IN_SCOPE = [
    (SPACE, lambda client: client.pages.update({"3": page(3)})),
    ({"label": "l"}, lambda client: (client.pages.update({"3": page(3)}), client.labelled.append("3"))),
    ({"cql": "type=page"}, lambda client: (client.pages.update({"3": page(3)}), client.found_by_cql.append("3"))),
]
NEW_PAGE_IDS = ["space", "label", "cql"]


@pytest.mark.parametrize("config, change", NEW_PAGE_IN_SCOPE, ids=NEW_PAGE_IDS)
def test_new_page_is_reported_added_and_the_advice_is_add_only(monkeypatch, config, change):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), change, config=config)

    assert counts(report) == ("add_only", 1, 0, 0, 2)
    assert report["items"] == {"added": ["Page 3"], "changed": [], "removed": []}
    assert report["listing_complete"] is True


def test_several_new_pages_are_all_counted_added_and_the_advice_stays_add_only(monkeypatch):
    def add_three(client):
        client.pages.update({str(n): page(n, CLOUD_LATER) for n in (3, 4, 5)})

    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), add_three)

    assert counts(report) == ("add_only", 3, 0, 0, 2)
    assert sorted(report["items"]["added"]) == ["Page 3", "Page 4", "Page 5"]


def test_new_page_in_an_empty_index_is_the_only_added_page(monkeypatch):
    report = check_after(monkeypatch, FakeConfluence(), lambda client: client.pages.update({"1": page(1)}))

    assert counts(report) == ("add_only", 1, 0, 0, 0)
    assert report["items"]["added"] == ["Page 1"]


@pytest.mark.parametrize("fields", [
    {"version": {"when": LATER}},
    {"version": {"when": CLOUD_LATER}},
    {"version": {"when": LATER}, "title": "New title"},
], ids=["server-version", "cloud-version", "title-and-version"])
def test_edited_page_is_reported_changed_and_the_advice_is_a_clean_reindex(monkeypatch, fields):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), edit("2", **fields))

    assert counts(report) == ("needs_clean_reindex", 0, 1, 0, 1)
    assert len(report["items"]["changed"]) == 1
    assert report["items"]["added"] == []
    assert report["items"]["removed"] == []


def test_edited_page_is_listed_once_under_its_current_title(monkeypatch):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)),
                         edit("2", version={"when": LATER}, title="Renamed page"))

    assert report["items"]["changed"] == ["Renamed page"]


def test_edit_and_new_page_in_one_check_give_a_clean_reindex_with_both_counts(monkeypatch):
    def edit_and_add(client):
        client.pages["2"]["version"] = {"when": LATER}
        client.pages["3"] = page(3)

    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), edit_and_add)

    assert counts(report) == ("needs_clean_reindex", 1, 1, 0, 1)
    assert report["items"]["added"] == ["Page 3"]


@pytest.mark.parametrize("config, change", [
    (SPACE, lambda client: client.pages.pop("2")),
    ({"label": "l"}, lambda client: client.labelled.remove("2")),
    ({"cql": "type=page"}, lambda client: client.found_by_cql.remove("2")),
    ({"page_ids": ["1", "2"]}, lambda client: client.pages.pop("2")),
], ids=["deleted-page", "left-label", "left-cql", "deleted-saved-page-id"])
def test_page_gone_from_the_source_or_the_scope_is_reported_removed(monkeypatch, config, change):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), change, config=config)

    assert counts(report) == ("needs_clean_reindex", 0, 0, 1, 1)
    assert report["items"] == {"added": [], "changed": [], "removed": ["Page 2"]}


def test_page_with_a_new_title_is_one_changed_page_and_not_a_removal_with_an_addition(monkeypatch):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)),
                         edit("2", version={"when": LATER}, title="Other name"))

    assert report["counts"]["added"] == 0
    assert report["counts"]["removed"] == 0
    assert report["counts"]["changed"] == 1


def test_deleted_page_and_new_page_in_one_check_are_removed_and_added(monkeypatch):
    def swap(client):
        client.pages.pop("2")
        client.pages["3"] = page(3)

    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), swap)

    assert counts(report) == ("needs_clean_reindex", 1, 0, 1, 1)
    assert report["items"] == {"added": ["Page 3"], "changed": [], "removed": ["Page 2"]}


def test_several_deleted_pages_are_all_counted_removed(monkeypatch):
    def delete_two(client):
        client.pages.pop("2")
        client.pages.pop("3")

    report = check_after(monkeypatch, FakeConfluence(page(1), page(2), page(3)), delete_two)

    assert counts(report) == ("needs_clean_reindex", 0, 0, 2, 1)
    assert sorted(report["items"]["removed"]) == ["Page 2", "Page 3"]


def test_unchecked_row_check_takes_the_index_configuration_of_the_base_class():
    from elitea_sdk.tools.confluence.api_wrapper import ConfluenceAPIWrapper

    wrapper = ConfluenceAPIWrapper.model_construct()

    row = {"metadata": {"id": "1"}}

    assert wrapper._is_unchecked_row(row, {"space": "T"}) == wrapper._is_unchecked_row(row)
