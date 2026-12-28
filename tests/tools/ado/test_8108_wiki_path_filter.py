"""#8108: a long run of pages skipped by path_contains must not use one stack frame per page."""
import logging
import sys

import pytest

from tests.tools.ado.test_7767_wiki_attachment_pages import _Adapter, _load, index  # noqa: F401

MANY = sys.getrecursionlimit() * 3


@pytest.fixture(autouse=True)
def runs_may_be_discarded(monkeypatch):
    monkeypatch.setattr(_Adapter, "discard_run", lambda self, *_a, **_kw: None)


@pytest.mark.parametrize("workers", [1, 5])
@pytest.mark.parametrize("position", ["first", "last"])
def test_a_page_among_thousands_of_skipped_ones_is_loaded(workers, position):
    skipped = {f"/Other/{n}": "x" for n in range(MANY)}
    wanted = {"/Some-Folder/Page": "text"}
    pages = {**wanted, **skipped} if position == "first" else {**skipped, **wanted}

    paths, _, stats = _load(pages, path_contains="Some Folder/Page", workers=workers)

    assert paths == ["/Some-Folder/Page"]
    assert stats.total_fetched == MANY + 1 and stats.total_skipped == MANY
    assert stats.source_warnings == []


def test_many_skipped_attachment_pages_do_not_fail_either():
    pages = {"/Home": "no links", **{f"/.attachments/{n}.md": "x" for n in range(MANY)}}
    paths, _, stats = _load(pages, include_attachments=True, path_contains="home")

    assert paths == ["/Home"] and stats.total_skipped == MANY


@pytest.mark.parametrize("indexed_before", [False, True])
def test_a_filter_that_matches_nothing_says_so(index, indexed_before):  # noqa: F811
    if indexed_before:
        index()
    _, result = index(path_contains="no such page")

    assert "No page path contains 'no such page'" in result["message"]


def test_no_warning_without_a_filter_or_when_the_matching_page_fails(index):  # noqa: F811
    assert "No page path" not in str(index()[1])

    def refuse(**_):
        raise RuntimeError("503")
    index.wiki._client.get_page_by_id = refuse
    assert "No page path" not in str(index(path_contains="home", clean_index=True)[1])


def test_the_traceback_of_a_failed_run_is_logged(index, caplog):  # noqa: F811
    def broken(_wid):
        raise RuntimeError("maximum recursion depth exceeded")
    index.wiki._iter_wiki_pages = broken
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError):
        index()
    assert any(r.exc_info and "docs" in r.getMessage() for r in caplog.records)
