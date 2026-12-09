"""`check_for_changes` on a Confluence index.

The stored rows come from a real `_base_loader` run on a faked client, so each "up_to_date" result
shows that the check lists and marks pages the way the index run does.
Lives outside tests/tools/index/ because CI skips that directory.
"""
import copy
import json
import re
from types import SimpleNamespace

import pytest
from atlassian.errors import ApiError
from langchain_core.tools import ToolException
from requests import HTTPError, Response, Timeout

from elitea_sdk.runtime.langchain.interfaces import llm_processor
from elitea_sdk.runtime.tools.vectorstore_base import VectorStoreWrapperBase
from elitea_sdk.tools.confluence.api_wrapper import ConfluenceAPIWrapper
from elitea_sdk.tools.non_code_indexer_toolkit import NonCodeIndexerToolkit

BASE_URL = "https://example.test/wiki"
SPACE = {"space_key": "S"}
WHEN = "2024-03-05T10:00:00.000+02:00"
LATER = "2024-04-01T10:00:00.000+02:00"
CLOUD_LATER = "2024-04-01T08:00:00.000Z"


def restrictions(users=(), groups=()):
    return {"read": {"restrictions": {"user": {"results": list(users)}, "group": {"results": list(groups)}}}}


def page(number, when=WHEN, text="text", status="current", **limits):
    return {"id": str(number), "title": f"Page {number}", "status": status, "version": {"when": when},
            "body": {"view": {"value": f"<p>{text}</p>"}}, "_links": {"webui": f"/p/{number}"},
            "restrictions": restrictions(**limits)}


def http_error(status):
    response = Response()
    response.status_code = status
    return HTTPError("refused", response=response)


class FakeConfluence:
    """The client calls of the index run and of the check, served from a dict of pages."""
    url = BASE_URL

    def __init__(self, *pages):
        self.pages = {item["id"]: item for item in pages}
        self.labelled = list(self.pages)
        self.found_by_cql = list(self.pages)
        self.missed_by_search, self.expands_restrictions, self.server_limit = set(), True, 100
        self.unlisted = set()  # pages that the space, label and CQL listings leave out
        self.more_labels = set()  # pages whose labels the read by id returns only in part
        self.attachments, self.errors, self.calls, self.cursors = {}, {}, [], {}

    def _record(self, method, subject=None, **arguments):
        self.calls.append((method, arguments))
        for key in (method, (method, subject)):
            if key in self.errors:
                raise self.errors[key]

    def _view(self, page_id, expand):
        view = copy.deepcopy(self.pages[page_id])
        if "body" not in expand:
            del view["body"]
        if not self.expands_restrictions:
            del view["restrictions"]
        if "space" in expand.split(","):
            view.setdefault("space", {"key": "S"})
        if "metadata.labels" in expand:
            labels = [{"name": "l"}] if page_id in self.labelled else []
            links = {"next": "more"} if page_id in self.more_labels else {}
            view["metadata"] = {"labels": {"results": labels, "_links": links}}
        return view

    def get_all_pages_from_space(self, space, start=0, limit=50, status=None, expand=None):
        self._record("space", status=status, expand=expand)
        listed = [i for i in self.pages if i not in self.unlisted]
        return [self._view(i, expand) for i in listed[start:start + min(limit, self.server_limit)]]

    def get_all_pages_by_label(self, label, start=0, limit=50):
        self._record("label", label=label)
        return [{"id": i} for i in [i for i in self.labelled if i not in self.unlisted][start:start + limit]]

    def get(self, url, params=None):
        params, start = self.cursors[url] if params is None else (params, 0)
        self._record("search", **params)
        cql = params["cql"]
        asked = re.match(r'id="(\w+)" AND ', cql)
        if asked:  # the search that asks whether a CQL filter still covers one page
            self._record("confirm", asked[1])
            return {"results": [{"id": asked[1]}] if asked[1] in self.found_by_cql else [], "_links": {}}
        ids = re.findall(r'"(\w+)"', cql) if cql.startswith("id in") else self.found_by_cql
        left_out = self.missed_by_search if cql.startswith("id in") else self.unlisted
        ids = [i for i in ids if i in self.pages and i not in left_out]
        end = start + min(params["limit"], self.server_limit)
        links = {}
        if end < len(ids):
            links["next"] = f"next-{len(self.cursors)}"
            self.cursors[links["next"]] = (params, end)
        return {"results": [self._view(i, params["expand"]) for i in ids[start:end]], "_links": links}

    def get_page_by_id(self, page_id, expand=None, status=None):
        self._record("page", page_id, expand=expand)
        # A read that names no status answers for a current page only
        if page_id not in self.pages or (status != "any" and self.pages[page_id]["status"] != "current"):
            raise ApiError("no content", reason=http_error(404))
        return self._view(page_id, expand)

    def get_all_restrictions_for_content(self, page_id):
        self._record("restrictions", page_id)
        return self.pages[page_id]["restrictions"]

    def get_attachments_from_content(self, page_id):
        self._record("attachments", page_id)
        return {"results": [{"id": i, "title": title, "_links": {"download": f"/d/{i}"}}
                            for i, title in self.attachments.get(page_id, [])]}

    def history(self, attachment_id):
        return {}

    def request(self, method=None, path=None, advanced_mode=False):
        return SimpleNamespace(status_code=200, content=b"x")


def make_wrapper(client, **fields):
    return ConfluenceAPIWrapper.model_construct(
        client=client, base_url=BASE_URL, llm=None, number_of_retries=2, min_retry_seconds=0,
        max_retry_seconds=0, **fields)


def index_documents(wrapper, config):
    """The base documents of one index run, with the dependents the run records on them."""
    wrapper._init_indexing_stats()
    for document in wrapper._base_loader(**config):
        list(wrapper._collect_dependencies_serial(iter([document])))
        yield document


def index_rows(wrapper, config):
    rows = {}
    for document in index_documents(wrapper, config):
        metadata = {key: value for key, value in document.metadata.items() if not key.startswith("_")}
        dependents = [i for i in metadata.get("dependent_docs", "").split(";") if i]
        rows[metadata["id"]] = {"metadata": metadata, "dependent_docs": dependents}
    return rows


def run_check(monkeypatch, client, config, rows, unindexed=None):
    meta = {"metadata": {"index_configuration": json.dumps(config), "unindexed_items": json.dumps(unindexed or {})}}
    monkeypatch.setattr(VectorStoreWrapperBase, "_ensure_vectorstore_initialized", lambda self: None)
    monkeypatch.setattr(VectorStoreWrapperBase, "get_index_meta", lambda self, name: meta)
    # The parent holds the stored-row read, so the Confluence override still runs
    monkeypatch.setattr(NonCodeIndexerToolkit, "_get_indexed_data", lambda self, name: rows)
    return make_wrapper(client).check_for_changes("idx")


def check_after(monkeypatch, client, change=None, config=SPACE, saved=None):
    """Index the source, change it, then run the check on a fresh wrapper."""
    rows = index_rows(make_wrapper(client), config)
    if change:
        change(client)
    client.calls.clear()
    return run_check(monkeypatch, client, saved or config, rows)


def counts(report):
    found = report["counts"]
    return report["status"], found["added"], found["changed"], found["removed"], found["unchanged"]


def test_confluence_offers_the_change_check_tool():
    assert "check_for_changes" in [tool["name"] for tool in make_wrapper(FakeConfluence()).get_available_tools()]


def saved_configuration():
    """Every key an index run saves: the `index_data` arguments with their defaults."""
    parameters = make_wrapper(FakeConfluence())._index_tool_params()
    defaults = {name: field.default for name, (_, field) in parameters.items()}
    return {**defaults, **SPACE, "index_name": "idx", "clean_index": False, "progress_step": 10, "chunking_config": {}}


@pytest.mark.parametrize("config", [SPACE, saved_configuration()], ids=["minimal", "saved"])
@pytest.mark.parametrize("when", [WHEN, "2024-03-05T08:00:00.000Z"], ids=["server", "cloud"])
def test_unchanged_space_is_up_to_date(monkeypatch, when, config):
    report = check_after(monkeypatch, FakeConfluence(page(1, when), page(2, when)), config=config)

    assert counts(report) == ("up_to_date", 0, 0, 0, 2)


@pytest.mark.parametrize("stored, listed, same", [
    ("2024-03-05T10:00:00.000+02:00", "2024-03-05T08:00:00.000Z", True),
    ("2024-03-05T10:00:00.000+02:00", "2024-03-05T10:00:00.000Z", False),
    ("2024-03-05T10:00:00", "2024-03-05T10:00:00", True),
    ("2024-03-05T10:00:00", "2024-03-05T10:00:00Z", False),
    ("not a date", "not a date", True),
    (None, "", True),
    ("0001-01-01T00:00:00+02:00", "0001-01-01T00:00:00+02:00", True),
])
def test_marker_compares_the_instant_of_a_version(stored, listed, same):
    wrapper = make_wrapper(FakeConfluence())

    assert (wrapper._stored_marker({"updated_on": stored}) == wrapper._stored_marker({"updated_on": listed})) is same


@pytest.mark.parametrize("include_attachments", [False, True])
def test_page_recorded_as_unindexed_is_not_added(monkeypatch, include_attachments):
    client = FakeConfluence(page(1), page(2, text=""))
    client.attachments = {"2": [("att2", "b.txt")]}
    config = {**SPACE, "include_attachments": include_attachments}
    wrapper = make_wrapper(client)
    rows = index_rows(wrapper, config)
    # What the base records for a page that ends with no chunk
    document = list(index_documents(wrapper, config))[1]
    del rows["2"]

    report = run_check(monkeypatch, client, config, rows, {"2": wrapper._document_marker(document)})

    assert counts(report) == ("up_to_date", 0, 0, 0, 1)
    assert report["counts"]["not_indexed"] == 1


def edit(number, **fields):
    return lambda client: client.pages[number].update(fields)


@pytest.mark.parametrize("change, expected", [
    (lambda client: client.pages.update({"3": page(3)}), ("add_only", 1, 0, 0, 2)),
    (edit("2", version={"when": LATER}), ("needs_clean_reindex", 0, 1, 0, 1)),
    (edit("2", version={"when": LATER}, title="New title"), ("needs_clean_reindex", 0, 1, 0, 1)),
    (edit("2", metadata={"labels": {"results": [{"name": "new"}]}}), ("up_to_date", 0, 0, 0, 2)),
], ids=["new-page", "new-version", "title-edit", "label-only"])
def test_source_change_is_classified(monkeypatch, change, expected):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), change)

    assert counts(report) == expected


@pytest.mark.parametrize("config, change", [
    (SPACE, lambda client: client.pages.pop("2")),
    ({"label": "l"}, lambda client: client.labelled.remove("2")),
    ({"cql": "type=page"}, lambda client: client.found_by_cql.remove("2")),
    ({"page_ids": ["1", "2"]}, lambda client: client.pages.pop("2")),
], ids=["deleted", "left-label", "left-cql", "deleted-page-id"])
def test_page_that_left_the_scope_is_removed(monkeypatch, config, change):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), change, config=config)

    assert counts(report) == ("needs_clean_reindex", 0, 0, 1, 1)
    assert report["items"]["removed"] == ["Page 2"]


def test_first_check_reports_every_page_added(monkeypatch):
    report = run_check(monkeypatch, FakeConfluence(page(1), {**page(2), "title": ""}), SPACE, {})

    assert counts(report) == ("add_only", 2, 0, 0, 0)
    assert report["items"]["added"] == ["Page 1", "Untitled"]


def test_scope_change_reports_out_of_scope_pages_removed(monkeypatch):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)),
                         config={"page_ids": ["1", "2"]}, saved={"page_ids": ["1"]})

    assert counts(report) == ("needs_clean_reindex", 0, 0, 1, 1)


@pytest.mark.parametrize("config, change", [
    (SPACE, lambda client: client.pages.update({"3": page(3)})),
    ({"label": "l"}, lambda client: (client.pages.update({"3": page(3)}), client.labelled.append("3"))),
    ({"cql": "type=page"}, lambda client: (client.pages.update({"3": page(3)}), client.found_by_cql.append("3"))),
], ids=["space", "label", "cql"])
def test_new_page_is_added_in_each_scope_and_listed_by_title(monkeypatch, config, change):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), change, config=config)

    assert counts(report) == ("add_only", 1, 0, 0, 2)
    assert report["items"] == {"added": ["Page 3"], "changed": [], "removed": []}
    assert report["listing_complete"] is True


def test_several_new_pages_are_all_counted_added(monkeypatch):
    def add_three(client):
        client.pages.update({str(n): page(n, CLOUD_LATER) for n in (3, 4, 5)})

    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), add_three)

    assert counts(report) == ("add_only", 3, 0, 0, 2)
    assert sorted(report["items"]["added"]) == ["Page 3", "Page 4", "Page 5"]


def test_cloud_style_version_instant_marks_the_page_changed(monkeypatch):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), edit("2", version={"when": CLOUD_LATER}))

    assert counts(report) == ("needs_clean_reindex", 0, 1, 0, 1)


def test_renamed_and_edited_page_is_listed_once_as_changed_under_its_new_title(monkeypatch):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)),
                         edit("2", version={"when": LATER}, title="Renamed page"))

    assert report["items"] == {"added": [], "changed": ["Renamed page"], "removed": []}


def test_edit_and_new_page_in_one_check_give_a_clean_reindex_with_both_counts(monkeypatch):
    def edit_and_add(client):
        client.pages["2"]["version"] = {"when": LATER}
        client.pages["3"] = page(3)

    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), edit_and_add)

    assert counts(report) == ("needs_clean_reindex", 1, 1, 0, 1)
    assert report["items"]["added"] == ["Page 3"]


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


def test_unlisted_page_without_a_verdict_is_kept_and_adds_one_gap():
    client = FakeConfluence(page(1), page(2))
    wrapper = make_wrapper(client)
    # Only the listing ran, so no unlisted page has been asked about
    listing = wrapper._list_source_items(SPACE)

    assert wrapper._is_unchecked_row({"metadata": {"id": "9"}}) is True
    assert wrapper._is_unchecked_row({"metadata": {"id": "8"}}) is True
    assert wrapper._is_unchecked_row({"metadata": {"id": "1"}}) is False
    assert len(listing.gaps) == 1
    assert [call for call, _ in client.calls].count("page") == 0


ID_SEARCH = {"cql": 'id in ("1","2","3")', "includeArchivedSpaces": True}


@pytest.mark.parametrize("config, methods, last_call", [
    (SPACE, ["space"], {"status": "current"}),
    ({**SPACE, "include_archived_content": True}, ["space"], {"status": "any"}),
    ({**SPACE, "label": "l"}, ["search"],
     {"cql": 'space="S" AND ((type=page AND label="l"))', "includeArchivedSpaces": False}),
    ({"cql": "type=page"}, ["search"], {"cql": "type=page", "includeArchivedSpaces": False}),
    ({"label": "l"}, ["label", "search"], ID_SEARCH),
    ({"page_ids": ["3", "1", "3"]}, ["page"],
     {"expand": "version,restrictions.read.restrictions.user,restrictions.read.restrictions.group"}),
    ({"label": "l", "page_ids": ["3"]}, ["label", "page", "search"], ID_SEARCH),
], ids=["space", "space-archived", "space-label", "cql", "label", "page-ids", "label-page-ids"])
def test_each_scope_is_listed_like_the_index_run_without_bodies(monkeypatch, config, methods, last_call):
    client = FakeConfluence(page(1), page(2), page(3))

    report = check_after(monkeypatch, client, config=config)

    assert report["status"] == "up_to_date" and report["counts"]["unchanged"] >= 2
    called = list(dict.fromkeys(method for method, _ in client.calls))
    assert called == methods
    assert not any("body" in arguments.get("expand", "") for _, arguments in client.calls)
    sent = {name: client.calls[-1][1][name] for name in last_call}
    assert sent == last_call


@pytest.mark.parametrize("config", [SPACE, {"cql": "type=page"}, {"label": "l"}],
                         ids=["offset", "cursor", "id-lookup"])
def test_listing_follows_pages_cut_short_by_the_server(monkeypatch, config):
    client = FakeConfluence(page(1), page(2), page(3))
    client.server_limit = 2

    assert counts(check_after(monkeypatch, client, config=config)) == ("up_to_date", 0, 0, 0, 3)


def test_id_lookup_splits_the_ids_into_batches(monkeypatch):
    client = FakeConfluence(*[page(number) for number in range(101)])

    report = check_after(monkeypatch, client, config={"label": "l"})

    assert counts(report) == ("up_to_date", 0, 0, 0, 101)
    batches = [arguments["cql"].count(",") + 1 for method, arguments in client.calls if method == "search"]
    assert batches == [100, 1]


def test_page_the_search_misses_is_read_by_id(monkeypatch):
    client = FakeConfluence(page(1), page(2))
    client.missed_by_search = {"2"}

    report = check_after(monkeypatch, client, config={"label": "l"})

    assert counts(report) == ("up_to_date", 0, 0, 0, 2)
    called = [method for method, _ in client.calls]
    # The label listing ends on an empty answer, so it is called twice
    assert called == ["label", "label", "search", "page"]


def test_saved_page_ids_are_read_by_id_and_never_searched(monkeypatch):
    client = FakeConfluence(page(1), page(2))
    # A search can still return a page that is gone, and can miss a page that is there
    client.missed_by_search = {"1", "2"}

    report = check_after(monkeypatch, client, lambda source: source.pages.pop("2"),
                         config={"page_ids": ["1", "2", "1"]})

    assert counts(report) == ("needs_clean_reindex", 0, 0, 1, 1)
    called = [method for method, _ in client.calls]
    # One read for each saved id, then one more for the indexed page that the listing lacks
    assert called == ["page", "page", "page"]


@pytest.mark.parametrize("config", [{"label": "l"}, {"label": "l", "page_ids": ["9"]}],
                         ids=["label-only", "label-and-saved-id"])
def test_label_id_that_answers_404_is_a_listing_gap(monkeypatch, config):
    client = FakeConfluence(page(1))
    client.labelled.append("9")

    report = run_check(monkeypatch, client, config, {})

    assert report["status"] == "incomplete" and report["items"]["added"] == ["Page 1"]
    assert report["warnings"] == ["the label listing failed, so its pages are missing"]


def test_id_lookup_ends_when_the_server_repeats_the_next_link(monkeypatch):
    client = FakeConfluence(page(1), page(2))
    answer = client.get

    def repeat_the_next_link(url, params=None):
        client.cursors.setdefault("again", (params, 0))
        if len(client.calls) > 5:
            raise http_error(500)
        return {**answer(url, params), "_links": {"next": "again"}}

    client.get = repeat_the_next_link

    report = run_check(monkeypatch, client, {"label": "l"}, {})

    assert report["status"] == "add_only" and report["counts"]["added"] == 2
    searches = [method for method, _ in client.calls].count("search")
    assert searches == 2


@pytest.mark.parametrize("config", [{**SPACE, "max_pages": None}, {**SPACE, "content_format": None}],
                         ids=["max-pages", "content-format"])
def test_saved_null_setting_uses_its_default(monkeypatch, config):
    report = check_after(monkeypatch, FakeConfluence(page(1), page(2)), config=config)

    assert counts(report) == ("up_to_date", 0, 0, 0, 2)


@pytest.mark.parametrize("expanded", [True, False], ids=["expanded", "fallback"])
def test_restricted_and_non_current_pages_are_left_out(monkeypatch, expanded):
    client = FakeConfluence(page(1), page(2, users=["u"]), page(3, groups=["g"]), page(4, status="archived"))
    client.expands_restrictions = expanded

    report = run_check(monkeypatch, client, SPACE, {})

    assert report["items"]["added"] == ["Page 1"] and report["status"] == "add_only"
    assert run_check(monkeypatch, client, {**SPACE, "include_restricted_content": True}, {})["counts"]["added"] == 4


@pytest.mark.parametrize("expanded", [True, False], ids=["readers-not-a-list", "not-expanded"])
def test_failed_restriction_call_is_a_gap_and_the_page_is_not_listed(monkeypatch, expanded):
    client = FakeConfluence(page(1), page(2))
    client.expands_restrictions = expanded
    client.pages["2"]["restrictions"]["read"]["restrictions"]["user"]["results"] = None
    client.errors[("restrictions", "2")] = http_error(429)

    report = run_check(monkeypatch, client, SPACE, {})

    assert report["status"] == "incomplete" and report["items"]["added"] == ["Page 1"]
    assert report["warnings"][0] == "the restriction check failed for 1 page(s), so they are not listed"


ATTACHED = {**SPACE, "include_attachments": True, "skip_extensions": ["*.png"]}


@pytest.mark.parametrize("now, expected", [
    ([("a1", "a.txt")], ("up_to_date", 0, 0, 0, 2)),
    ([("a1", "a.txt"), ("a2", "b.txt")], ("needs_clean_reindex", 0, 1, 0, 1)),
    ([("a2", "a.txt")], ("needs_clean_reindex", 0, 1, 0, 1)),
    ([], ("needs_clean_reindex", 0, 1, 0, 1)),
    ([("a1", "a.txt"), ("a3", "c.PNG")], ("up_to_date", 0, 0, 0, 2)),
], ids=["same", "added", "replaced", "all-removed", "filtered-out"])
def test_attachment_set_change_marks_the_page_changed(monkeypatch, now, expected):
    client = FakeConfluence(page(1), page(2))
    client.attachments = {"1": [("a1", "a.txt")]}

    report = check_after(monkeypatch, client, lambda source: source.attachments.update({"1": now}), config=ATTACHED)

    assert counts(report) == expected


@pytest.mark.parametrize("change, expected", [
    (None, ("incomplete", 0, 0, 0, 2)),
    (edit("1", version={"when": LATER}), ("needs_clean_reindex", 0, 1, 0, 1)),
])
def test_failed_attachment_call_is_a_gap_and_the_page_is_compared_by_version(monkeypatch, change, expected):
    client = FakeConfluence(page(1), page(2))
    client.attachments = {"1": [("a1", "a.txt")]}

    def fail(source):
        source.errors[("attachments", "1")] = http_error(403)
        if change:
            change(source)

    report = check_after(monkeypatch, client, fail, config=ATTACHED)

    assert counts(report) == expected
    assert report["warnings"][0] == "the attachment check failed for 1 page(s), so their version alone is compared"
    assert [method for method, _ in client.calls].count("attachments") == 3


@pytest.mark.parametrize("max_pages, status", [(4, "up_to_date"), (3, "incomplete"), (2, "incomplete")])
def test_page_cap_reached_reports_incomplete(monkeypatch, max_pages, status):
    client = FakeConfluence(page(1), page(2), page(3))
    config = {**SPACE, "max_pages": max_pages}

    assert check_after(monkeypatch, client, config=config)["status"] == status
    listing = make_wrapper(client)._list_source_items(config)
    expected = [] if status == "up_to_date" else [f"the listing reached the limit of {max_pages} pages (max_pages)"]
    assert listing.attest_blockers == listing.gaps == expected


@pytest.mark.parametrize("config, failing", [
    (SPACE, "space"),
    ({"cql": "type=page"}, "search"),
    ({"label": "l"}, "label"),
    ({"label": "l"}, "search"),
    ({"page_ids": ["9"]}, "page"),
])
def test_rate_limit_after_retries_reports_incomplete(monkeypatch, config, failing):
    client = FakeConfluence(page(1))
    client.errors[failing] = http_error(429)

    report = run_check(monkeypatch, client, config, {})

    assert report["status"] == "incomplete" and "listing failed" in report["warnings"][0]
    assert [method for method, _ in client.calls].count(failing) == 2


def test_label_with_cql_and_no_space_reports_one_gap(monkeypatch):
    report = run_check(monkeypatch, FakeConfluence(page(1)), {"label": "l", "cql": "type=page"}, {})

    assert report["status"] == "incomplete"
    assert report["warnings"] == ["the label listing failed, so its pages are missing"]


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("config, failing", [(SPACE, "space"), ({"page_ids": ["9"]}, "page")])
def test_refused_listing_raises_with_the_status(monkeypatch, status, config, failing):
    client = FakeConfluence()
    client.errors[failing] = http_error(status)

    with pytest.raises(ToolException, match=f"HTTP {status}") as raised:
        run_check(monkeypatch, client, config, {})

    refusal = (raised.value.status_code, raised.value.body)
    assert refusal == (status, "")


def test_check_without_a_scope_raises_the_index_run_message(monkeypatch):
    with pytest.raises(ToolException, match="Specify at least one of Space Key"):
        run_check(monkeypatch, FakeConfluence(), {"max_pages": 5}, {})


def test_listing_reads_no_body_and_keeps_stored_metadata(monkeypatch):
    client = FakeConfluence(page(1))
    client.attachments = {"1": [("a1", "a.txt")]}
    rows = index_rows(make_wrapper(client), ATTACHED)
    before = copy.deepcopy(rows)
    wrapper = make_wrapper(client)
    state = (dict(wrapper.__dict__), dict(wrapper.__pydantic_private__ or {}))
    client.calls.clear()

    wrapper._list_source_items(ATTACHED)
    run_check(monkeypatch, client, ATTACHED, rows)

    state_after = (dict(wrapper.__dict__), dict(wrapper.__pydantic_private__ or {}))
    assert state_after == state
    assert set(rows["1"]["metadata"]) == {"id", "title", "source", "when", "updated_on", "dependent_docs"}
    assert rows == before
    assert client.calls[0][1]["expand"] == (
        "version,restrictions.read.restrictions.user,restrictions.read.restrictions.group")


def test_scope_keys_hold_only_what_decides_the_page_set():
    wrapper = make_wrapper(FakeConfluence())
    saved = {"space_key": " 'S' ", "page_ids": [2, "1"], "label": "", "cql": "  type=page ",
             "include_restricted_content": False, "include_archived_content": True,
             "include_attachments": True, "limit": 3, "content_format": "view"}

    assert wrapper._run_scope_keys(saved) == {
        "space": "S", "page_ids": ["1", "2"], "label": None, "cql": "type=page",
        "include_restricted_content": None, "include_archived_content": True, "max_pages": 1000}
    assert make_wrapper(FakeConfluence(), space="T")._run_scope_keys({"max_pages": None})["space"] == "T"


@pytest.mark.parametrize("staging", [False, True], ids=["plain", "staged"])
@pytest.mark.parametrize("case, meta_existed, scope, previous_runs, pages, attested", [
    ("first-run", False, None, 0, 2, True),
    ("same-scope", True, "same", 1, 2, True),
    ("page-cap", False, None, 0, 3, False),
    ("empty-first-run", False, None, 0, 0, True),
    ("empty-after-a-run", True, "same", 1, 0, False),
    ("changed-scope", True, {"space": "other"}, 1, 2, False),
    ("no-stored-scope", True, None, 1, 2, False),
])
def test_index_run_attests_only_a_listing_that_proves_removals(
        case, meta_existed, scope, previous_runs, pages, attested, staging):
    wrapper = make_wrapper(FakeConfluence(*[page(number) for number in range(pages)]))
    config = {**SPACE, "max_pages": 3}
    current = wrapper._run_scope_keys(config)
    run = SimpleNamespace(loader_attested=False, meta_existed=meta_existed, run_scope=current,
                          last_run_scope=current if scope == "same" else scope)
    wrapper._index_run = run
    wrapper._index_meta_config = {"previous_runs": previous_runs}
    wrapper.vector_adapter = SimpleNamespace(supports_run_staging=staging)

    list(wrapper._base_loader(**config))

    assert run.loader_attested is attested
    assert ConfluenceAPIWrapper.loader_attests_completion is True


def test_index_run_that_fails_after_the_first_page_attests_nothing():
    client = FakeConfluence(page(1), page(2))
    client.errors[("restrictions", "2")] = http_error(429)
    wrapper = make_wrapper(client)
    wrapper._index_run = SimpleNamespace(loader_attested=False, meta_existed=False, run_scope=None, last_run_scope=None)
    documents = wrapper._base_loader(**SPACE)
    next(documents)

    with pytest.raises(HTTPError):
        list(documents)

    assert wrapper._index_run.loader_attested is False


def loaded_ids(wrapper, config):
    return [document.metadata["id"] for document in wrapper._base_loader(**config)]


def rerun_of_the_same_scope(wrapper, config):
    """Puts the wrapper into a second index run of an unchanged saved scope."""
    scope = wrapper._run_scope_keys(config)
    wrapper._index_run = SimpleNamespace(loader_attested=False, meta_existed=True, run_scope=scope,
                                         last_run_scope=scope)
    wrapper._index_meta_config = {"previous_runs": 1}
    return wrapper._index_run


def test_index_run_skips_a_saved_page_id_that_answers_404(caplog):
    client = FakeConfluence(page(1))
    config = {"page_ids": ["9", "1"]}
    wrapper = make_wrapper(client)
    run = rerun_of_the_same_scope(wrapper, config)

    assert loaded_ids(wrapper, config) == ["1"]
    # One call for the missing id, then the existence read and the load of the page that is there
    assert [method for method, _ in client.calls].count("page") == 3
    skips = [record.getMessage() for record in caplog.records if "answers 404" in record.getMessage()]
    assert skips == ["A saved Confluence page id answers 404, so the index run skips it"]
    # A staging adapter removes the rows of an unlisted page only after this attest
    assert run.loader_attested is True


@pytest.mark.parametrize("config", [{"label": "l", "page_ids": ["9"]}, {"cql": "type=page", "page_ids": ["9"]}],
                         ids=["label", "cql"])
def test_index_run_keeps_the_other_filters_when_every_saved_id_is_gone(config):
    assert loaded_ids(make_wrapper(FakeConfluence(page(1))), config) == ["1"]


def test_index_run_with_only_gone_page_ids_loads_nothing_and_attests_nothing_after_a_run():
    config = {"page_ids": ["8", "9"]}
    wrapper = make_wrapper(FakeConfluence(page(1)))
    run = rerun_of_the_same_scope(wrapper, config)

    assert loaded_ids(wrapper, config) == []
    assert run.loader_attested is False


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_index_run_fails_on_any_other_answer_for_a_saved_page_id(status):
    client = FakeConfluence(page(1), page(2))
    client.errors[("page", "2")] = http_error(status)
    config = {"page_ids": ["1", "2"]}
    wrapper = make_wrapper(client)
    run = rerun_of_the_same_scope(wrapper, config)

    with pytest.raises(HTTPError) as raised:
        loaded_ids(wrapper, config)

    assert raised.value.response.status_code == status
    assert run.loader_attested is False


def test_index_run_does_not_skip_a_saved_page_id_with_an_empty_answer(caplog):
    client = FakeConfluence()
    # The client library returns None for a successful answer without a body
    client.get_page_by_id = lambda page_id, expand=None: None

    wrapper = make_wrapper(client)

    with pytest.raises(Exception):
        loaded_ids(wrapper, {"page_ids": ["1"]})

    assert "answers 404" not in caplog.text
    assert "1" not in wrapper._run_loader[1].skipped_page_ids


def test_index_run_fails_on_a_404_for_a_page_that_only_the_label_names():
    client = FakeConfluence(page(1))
    client.labelled.append("9")

    with pytest.raises(ApiError):
        loaded_ids(make_wrapper(client), {"label": "l", "page_ids": ["1"]})


class IndexRunAdapter:
    """The adapter calls of `index_data` runs; `deleted` holds the row ids a run asks to remove."""

    def __init__(self, staging, rows):
        self.supports_run_staging, self.rows = staging, rows
        self.meta, self.deleted, self.cleaned = None, [], 0

    def get_indexed_data(self, wrapper, index_name):
        return self.rows

    def ensure_index_runs_table(self, wrapper):
        pass

    def register_index_run(self, *args, **kwargs):
        return True, None

    def claim_adoptable_run(self, *args, **kwargs):
        return None

    def sweep_stale_index_runs(self, *args, **kwargs):
        return []

    def heartbeat_index_run(self, *args, **kwargs):
        pass

    def get_pending_run_ids(self, *args, **kwargs):
        return []

    def update_index_meta_keys(self, wrapper, meta_id, run_id, patch):
        self.meta["metadata"].update(patch)
        return 1

    def promote_run(self, wrapper, index_name, run_id, superseded_ids, orphan_ids, damaged_ids):
        self.deleted.extend(superseded_ids + orphan_ids)
        return "promoted"

    def discard_run(self, *args, **kwargs):
        return "discarded"


def index_wrapper(monkeypatch, client, staging=True, rows=None):
    """A wrapper whose `index_data` runs for real, except that no document is embedded."""
    adapter = IndexRunAdapter(staging, rows or {})

    def write_meta(vectorstore=None, documents=None, ids=None):
        adapter.meta = {"id": "meta", "metadata": dict(documents[0].metadata)}
        return ["meta"]

    def consume(self, documents, total, chunking_tool, chunking_config, index_name=None, result=None):
        result["count"] = result["docs_count"] = len(list(documents))

    def clean(self, index_name):
        adapter.cleaned += 1
        adapter.rows = {}

    monkeypatch.setattr(llm_processor, "add_documents", write_meta)
    monkeypatch.setattr(VectorStoreWrapperBase, "_ensure_vectorstore_initialized", lambda self: None)
    monkeypatch.setattr(VectorStoreWrapperBase, "get_index_meta", lambda self, name: adapter.meta)
    monkeypatch.setattr(VectorStoreWrapperBase, "get_indexed_count", lambda self, name: 0)
    for name, replacement in (
            ("_save_index_generator", consume), ("_clean_index", clean),
            ("_is_scheduled_run", lambda self: False), ("_log_tool_event", lambda self, *a, **kw: None),
            ("_emit_index_event", lambda self, *a, **kw: None)):
        monkeypatch.setattr(ConfluenceAPIWrapper, name, replacement)
    wrapper = make_wrapper(client)
    object.__setattr__(wrapper, "vector_adapter", adapter)
    object.__setattr__(wrapper, "vectorstore", SimpleNamespace(delete=lambda ids: adapter.deleted.extend(ids)))
    return wrapper, adapter


def row(key, parent=-1, dependents=()):
    return {"metadata": {"id": key, "updated_on": WHEN}, "id": f"row-{key}", "all_chunks": [f"row-{key}"],
            "dependent_docs": list(dependents), "parent_id": parent}


def rows_with_attachments():
    return {
        # Listed
        "1": row("1", dependents=["moved"]),
        # Gone; one of its attachments is now listed by page 1
        "2": row("2", dependents=["att2", "moved"]),
        "att2": row("att2", parent="2"),
        "moved": row("moved", parent="2"),
        # The page row is gone already, and so is the page
        "att7": row("att7", parent="7"),
        # The listing misses it, and a search for it still finds it
        "3": row("3", dependents=["att3"]),
        "att3": row("att3", parent="3"),
        # Out of the listing, and the read by id fails
        "4": row("4", dependents=["att4"]),
        "att4": row("att4", parent="4"),
        # The page is there and the filter no longer matches it
        "5": row("5", dependents=["att5"]),
        "att5": row("att5", parent="5"),
        # No page row, but the filter still matches the page
        "att8": row("att8", parent="8"),
    }


def narrowed_source(status=429):
    """Pages 1, 3, 4, 5 and 8 exist and the listing returns page 1 alone.

    The filter no longer matches page 5, and the read of page 4 fails.
    """
    client = FakeConfluence(page(1), page(3), page(4), page(5), page(8))
    client.found_by_cql = ["1", "3", "8"]
    client.unlisted = {"3", "8"}
    client.errors[("page", "4")] = http_error(status)
    return client


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_staged_run_removes_only_pages_confirmed_as_left_and_their_attachments(monkeypatch, status):
    wrapper, adapter = index_wrapper(monkeypatch, narrowed_source(status), rows=rows_with_attachments())

    result = wrapper.index_data(index_name="idx", cql="type=page")

    assert result["status"] == "ok"
    removed = sorted(adapter.deleted)
    assert removed == ["row-2", "row-5", "row-att2", "row-att5", "row-att7"]
    assert unconfirmed_warnings(result["report"]) == kept_unconfirmed(1)


@pytest.mark.parametrize("clean_index", [False, True], ids=["incremental", "clean"])
def test_plain_adapter_run_removes_no_single_row(monkeypatch, clean_index):
    """Pins the accepted limit that a plain adapter run removes no single row; it does not exercise
    _collect_orphan_candidates.
    """
    client = narrowed_source()
    wrapper, adapter = index_wrapper(monkeypatch, client, staging=False, rows=rows_with_attachments())

    wrapper.index_data(index_name="idx", cql="type=page", clean_index=clean_index)

    assert adapter.deleted == []
    assert adapter.cleaned == int(clean_index)
    reads = [method for method, _ in client.calls].count("page")
    assert reads == 0


def test_run_that_hits_the_page_cap_removes_nothing_and_reads_no_unlisted_page(monkeypatch):
    client = narrowed_source()
    wrapper, adapter = index_wrapper(monkeypatch, client, rows=rows_with_attachments())

    result = wrapper.index_data(index_name="idx", cql="type=page", max_pages=1)

    assert adapter.deleted == []
    assert any(warning.startswith("Kept 4 previously indexed") for warning in result["report"]["warnings"])
    reads = [method for method, _ in client.calls].count("page")
    assert reads == 0


def test_staged_run_removes_a_skipped_saved_page_with_its_attachments(monkeypatch):
    rows = {"1": row("1"), "9": row("9", dependents=["att9"]), "att9": row("att9", parent="9")}
    wrapper, adapter = index_wrapper(monkeypatch, FakeConfluence(page(1)), rows=rows)

    wrapper.index_data(index_name="idx", page_ids=["1", "9"])

    removed = sorted(adapter.deleted)
    assert removed == ["row-9", "row-att9"]


def skip_warnings(report):
    return [warning for warning in report.get("warnings", []) if warning.startswith("Skipped saved page IDs")]


@pytest.mark.parametrize("staging", [False, True], ids=["plain", "staged"])
def test_run_report_names_every_skipped_page_id(monkeypatch, staging):
    gone = [str(number) for number in range(901, 908)]
    wrapper, adapter = index_wrapper(monkeypatch, FakeConfluence(page(1)), staging)

    result = wrapper.index_data(index_name="idx", page_ids=["1", *gone, "901"])

    expected = [f"Skipped saved page IDs that Confluence answers with 404 (not found): {', '.join(gone)}."]
    assert result["status"] == "ok"
    assert skip_warnings(result["report"]) == expected
    assert skip_warnings(json.loads(adapter.meta["metadata"]["report"])) == expected
    assert "page ID 901 (answered 404)" in result["message"]
    totals = result["report"]["totals"]
    assert (totals["skipped"], totals["failed"]) == (len(gone), 0)


@pytest.mark.parametrize("staging", [False, True], ids=["plain", "staged"])
def test_failed_run_still_names_the_skipped_page_ids(monkeypatch, staging):
    client = FakeConfluence(page(2))
    client.errors[("page", "2")] = http_error(500)
    wrapper, adapter = index_wrapper(monkeypatch, client, staging)
    # The first id is skipped before the second one fails the run
    with pytest.raises(HTTPError):
        wrapper.index_data(index_name="idx", page_ids=["9", "2"])

    report = json.loads(adapter.meta["metadata"]["report"])
    assert skip_warnings(report) == ["Skipped saved page IDs that Confluence answers with 404 (not found): 9."]
    assert "page ID 9 (answered 404)" in json.dumps(report["categories"])


@pytest.mark.parametrize("fails_before_loading", [False, True], ids=["clean-run", "early-failure"])
def test_later_run_does_not_repeat_the_skipped_ids_of_an_earlier_run(monkeypatch, fails_before_loading):
    wrapper, adapter = index_wrapper(monkeypatch, FakeConfluence(page(1)))
    wrapper.index_data(index_name="idx", page_ids=["1", "9"])

    if fails_before_loading:
        def refuse(self, params):
            raise ToolException("refused")

        monkeypatch.setattr(ConfluenceAPIWrapper, "_index_loader", refuse)
        with pytest.raises(ToolException):
            wrapper.index_data(index_name="idx", page_ids=["1"])
    else:
        wrapper.index_data(index_name="idx", page_ids=["1"])

    report = json.loads(adapter.meta["metadata"]["report"])
    assert skip_warnings(report) == []
    assert "answered 404" not in json.dumps(report)


RESTRICTED = {"restrictions": restrictions(users=["u"])}
ARCHIVED_ON = {"include_archived_content": True}
BY_CQL, BY_LABEL = {"cql": "type=page"}, {"label": "l"}
UNCHECKED_WARNING = ("Some indexed pages are not in the listing and are not confirmed as gone, "
                     "so they are not counted as removed.")
UNCONFIRMED_GAP = ("Some pages that the listing lacks could not be confirmed as removed, "
                   "because a Confluence call failed or its answer was incomplete.")


def unconfirmed_warnings(report):
    return [warning for warning in report.get("warnings", []) if warning.startswith("Pages that could not")]


def kept_unconfirmed(count):
    return [f"Pages that could not be confirmed as removed, because a Confluence call failed "
            f"or its answer was incomplete: {count}. The index keeps them."]


def second_page(unlisted=True, **fields):
    """Page 2 gets `fields`; the listings leave it out unless `unlisted` is off."""
    def change(client):
        client.pages["2"].update(fields)
        if unlisted:
            client.unlisted.add("2")

    return change


def changes(*steps):
    def change(client):
        for step in steps:
            step(client)

    return change


def unlabel(client):
    client.labelled.remove("2")


def leave_cql(client):
    client.found_by_cql.remove("2")


def not_expanded(client):
    client.expands_restrictions = False


def fail(method, error):
    return lambda client: client.errors.update({(method, "2"): error})


def check_then_run(monkeypatch, client, config, clean_index):
    """The report of a check, and the removed rows and the result of a staged index run of the same source."""
    rows = {key: row(key) for key in ("1", "2")}
    report = run_check(monkeypatch, client, config, rows)
    wrapper, adapter = index_wrapper(monkeypatch, client, rows=rows)
    result = wrapper.index_data(index_name="idx", clean_index=clean_index, **config)
    assert result["status"] == "ok"
    return report, adapter.deleted, result


@pytest.mark.parametrize("clean_index", [False, True], ids=["normal-run", "clean-index"])
@pytest.mark.parametrize("config, change", [
    (SPACE, lambda client: client.pages.pop("2")),
    (SPACE, second_page(space={"key": "T"})),
    (BY_LABEL, unlabel),
    (BY_CQL, leave_cql),
    ({**SPACE, "cql": "type=page"}, leave_cql),
    ({**BY_LABEL, "page_ids": ["1"]}, unlabel),
    ({**BY_CQL, "page_ids": ["1"]}, leave_cql),
    (SPACE, second_page(**RESTRICTED)),
    (SPACE, changes(second_page(**RESTRICTED), not_expanded)),
    ({**SPACE, **ARCHIVED_ON}, second_page(status="archived", **RESTRICTED)),
    (SPACE, second_page(status="archived")),
    (SPACE, second_page(status="trashed")),
    ({**SPACE, "include_restricted_content": True}, second_page(status="archived")),
    (SPACE, changes(second_page(space={"key": "T"}), not_expanded, fail("restrictions", http_error(429)))),
    ({**SPACE, **ARCHIVED_ON}, lambda client: client.pages.pop("2")),
    # A run without restricted content keeps current pages only
    ({**SPACE, **ARCHIVED_ON}, second_page(status="trashed")),
    # Only the space listing holds a trashed page
    ({**BY_CQL, **ARCHIVED_ON, "include_restricted_content": True}, second_page(status="trashed")),
    ({"page_ids": ["1", "2"], **ARCHIVED_ON, "include_restricted_content": True}, second_page(status="trashed")),
], ids=["deleted", "left-space", "left-label", "left-cql", "left-space-cql",
        "left-label-not-a-saved-id", "left-cql-not-a-saved-id", "restricted", "restricted-not-expanded",
        "restricted-archived-allowed",
        "archived", "trashed", "archived-restricted-allowed", "left-space-restriction-unknown",
        "deleted-archived-allowed", "trashed-archived-allowed", "trashed-archived-cql",
        "trashed-archived-saved-id"])
def test_page_confirmed_as_left_is_removed_by_the_check_and_the_run(monkeypatch, config, change, clean_index):
    client = FakeConfluence(page(1), page(2))
    change(client)

    report, removed, result = check_then_run(monkeypatch, client, config, clean_index)

    assert counts(report) == ("needs_clean_reindex", 0, 0, 1, 1)
    assert removed == ["row-2"]
    assert unconfirmed_warnings(result["report"]) == []


@pytest.mark.parametrize("clean_index", [False, True], ids=["normal-run", "clean-index"])
@pytest.mark.parametrize("config, change", [
    (SPACE, second_page()),
    ({"space_key": "s"}, second_page()),
    (BY_LABEL, second_page()),
    ({"label": "L"}, second_page()),
    (BY_LABEL, changes(second_page(), unlabel, lambda client: client.more_labels.add("2"))),
    (BY_CQL, second_page()),
    ({**SPACE, "include_restricted_content": True}, second_page(**RESTRICTED)),
    ({**SPACE, **ARCHIVED_ON}, second_page(status="archived")),
    ({**SPACE, **ARCHIVED_ON, "include_restricted_content": True}, second_page(status="trashed")),
    ({**BY_CQL, **ARCHIVED_ON}, changes(second_page(status="archived"), leave_cql)),
    (BY_CQL, changes(second_page(), lambda client: confirm_answers(client, {"results": None}))),
    ({"page_ids": ["1", "2"], **ARCHIVED_ON}, second_page(status="archived")),
], ids=["space", "space-key-case", "label", "label-case", "label-list-in-part", "cql",
        "restricted-allowed", "archived-allowed", "trashed-allowed", "archived-cql-allowed",
        "search-answer-with-null-results", "archived-saved-id-allowed"])
def test_unlisted_page_that_the_filters_still_cover_is_kept(monkeypatch, config, change, clean_index):
    client = FakeConfluence(page(1), page(2))
    change(client)

    report, removed, result = check_then_run(monkeypatch, client, config, clean_index)

    assert counts(report) == ("up_to_date", 0, 0, 0, 1)
    assert report["warnings"] == [UNCHECKED_WARNING]
    assert removed == []
    assert unconfirmed_warnings(result["report"]) == []


@pytest.mark.parametrize("clean_index", [False, True], ids=["normal-run", "clean-index"])
@pytest.mark.parametrize("config, change", [
    (SPACE, second_page(space={})),
    (BY_CQL, changes(second_page(), lambda client: confirm_answers(client, {}))),
], ids=["space-not-in-answer", "search-answer-without-results"])
def test_page_with_an_incomplete_confirming_answer_is_kept_and_reported(monkeypatch, config, change, clean_index):
    client = FakeConfluence(page(1), page(2))
    change(client)

    report, removed, result = check_then_run(monkeypatch, client, config, clean_index)

    assert counts(report) == ("incomplete", 0, 0, 0, 1)
    assert UNCONFIRMED_GAP in report["warnings"]
    assert removed == []
    assert unconfirmed_warnings(result["report"]) == kept_unconfirmed(1)


def confirm_answers(client, body):
    """Make the search that is limited to one page answer `body`."""
    answer = client.get

    def get(url, params=None):
        found = answer(url, params)
        return body if params and params["cql"].startswith('id="') else found

    client.get = get


@pytest.mark.parametrize("clean_index", [False, True], ids=["normal-run", "clean-index"])
@pytest.mark.parametrize("error", [http_error(401), http_error(403), http_error(429), http_error(500), Timeout()],
                         ids=["401", "403", "429", "500", "timeout"])
@pytest.mark.parametrize("config, call, prepare", [
    (SPACE, "page", second_page()),
    # Each of the next two answers would show that the page left, if the failed call were read as one
    (BY_CQL, "confirm", leave_cql),
    (SPACE, "restrictions", changes(second_page(**RESTRICTED), not_expanded)),
], ids=["read", "cql-search", "restriction-check"])
def test_page_whose_confirming_call_fails_is_kept_and_reported(monkeypatch, config, call, prepare, error, clean_index):
    client = FakeConfluence(page(1), page(2))
    prepare(client)
    fail(call, error)(client)

    report, removed, result = check_then_run(monkeypatch, client, config, clean_index)

    assert counts(report) == ("incomplete", 0, 0, 0, 1)
    assert report["warnings"].count(UNCONFIRMED_GAP) == 1
    assert UNCHECKED_WARNING in report["warnings"]
    assert removed == []
    assert unconfirmed_warnings(result["report"]) == kept_unconfirmed(1)
    assert kept_unconfirmed(1)[0] in result["message"]
    assert call in [method for method, _ in client.calls]


def test_unconfirmed_pages_are_counted_once_per_check_and_forgotten_by_the_next_run(monkeypatch):
    client = FakeConfluence(page(1), page(2), page(3))
    rows = {key: row(key) for key in ("1", "2", "3")}
    client.unlisted.update(["2", "3"])
    client.errors["page"] = http_error(429)

    report = run_check(monkeypatch, client, SPACE, rows)
    wrapper, adapter = index_wrapper(monkeypatch, client, rows=rows)
    failed = wrapper.index_data(index_name="idx", **SPACE)
    client.errors.clear()
    later = wrapper.index_data(index_name="idx", **SPACE)

    assert report["status"] == "incomplete"
    assert report["warnings"].count(UNCONFIRMED_GAP) == 1
    assert unconfirmed_warnings(failed["report"]) == kept_unconfirmed(2)
    assert unconfirmed_warnings(later["report"]) == []
    assert unconfirmed_warnings(json.loads(adapter.meta["metadata"]["report"])) == []


def test_one_unconfirmed_page_holds_back_every_removal_of_the_check_only(monkeypatch):
    client = FakeConfluence(page(1), page(3))
    rows = {key: row(key) for key in ("1", "2", "3")}
    client.unlisted.add("3")
    client.errors[("page", "3")] = http_error(429)

    report = run_check(monkeypatch, client, SPACE, rows)
    wrapper, adapter = index_wrapper(monkeypatch, client, rows=rows)
    result = wrapper.index_data(index_name="idx", **SPACE)

    assert counts(report) == ("incomplete", 0, 0, 0, 1)
    assert adapter.deleted == ["row-2"]
    assert unconfirmed_warnings(result["report"]) == kept_unconfirmed(1)


@pytest.mark.parametrize("condition", [
    'text ~ "sort order by date"',
    "text ~ 'sort order by date'",
    'text ~ "a \\" order by date"',
    'title ~ "order by" AND type=page',
], ids=["double-quoted", "single-quoted", "escaped-quote", "quoted-before-other-clause"])
@pytest.mark.parametrize("order_by", ["", " order by created", ' ORDER BY "created" desc'],
                         ids=["no-order", "order", "quoted-order-field"])
def test_order_by_inside_a_quoted_value_stays_in_the_condition(condition, order_by):
    client = FakeConfluence(page(2))
    loader = make_wrapper(client)._index_loader({"cql": condition + order_by})
    scoped = make_wrapper(client)._index_loader({**SPACE, "cql": condition + order_by})

    loader.filters_cover(page(2))

    asked = [arguments["cql"] for method, arguments in client.calls if method == "search"]
    assert asked == [f'id="2" AND ({condition})']
    assert scoped.cql == f'space="S" AND (({condition})){order_by}'


def test_confirming_search_is_limited_to_the_page_and_drops_the_order_clause(monkeypatch):
    client = FakeConfluence(page(1), page(2))
    leave_cql(client)

    run_check(monkeypatch, client, {**SPACE, "cql": "type=page order by created"}, {"2": row("2")})

    asked = [arguments for method, arguments in client.calls if method == "search"][-1]
    assert asked == {"cql": 'id="2" AND (space="S" AND ((type=page)))', "limit": 1, "includeArchivedSpaces": False}


def test_saved_page_id_covers_its_own_page_without_a_search():
    client = FakeConfluence(page(2), page(3))
    loader = make_wrapper(client)._index_loader({"page_ids": ["2"]})

    assert loader.filters_cover(page(2)) is True
    assert loader.filters_cover(page(3)) is False
    assert client.calls == []


def test_staged_run_keeps_a_saved_page_that_answers_404_once_and_then_exists(monkeypatch):
    client = FakeConfluence(page(1), page(2))
    read = client.get_page_by_id
    answered = []

    def missing_once(page_id, expand=None):
        if page_id == "2" and not answered:
            answered.append(page_id)
            raise ApiError("no content", reason=http_error(404))
        return read(page_id, expand=expand)

    client.get_page_by_id = missing_once
    wrapper, adapter = index_wrapper(monkeypatch, client, rows={"1": row("1"), "2": row("2")})

    wrapper.index_data(index_name="idx", page_ids=["1", "2"])

    assert answered == ["2"]
    assert adapter.deleted == []


@pytest.mark.parametrize("config, change", [
    ({**SPACE, "max_pages": 1}, lambda client: None),
    (SPACE, lambda client: client.unlisted.update(client.pages)),
], ids=["page-cap", "empty-listing"])
def test_check_with_an_untrusted_listing_reads_no_unlisted_page(monkeypatch, config, change):
    client = FakeConfluence(page(1), page(2))
    change(client)

    report = run_check(monkeypatch, client, config, {"1": row("1"), "2": row("2")})

    assert report["status"] == "incomplete" and report["counts"]["removed"] == 0
    assert "page" not in [method for method, _ in client.calls]


def test_check_follows_the_settings_of_the_last_run_when_a_run_changes_them(monkeypatch):
    by_cql = {"cql": "type=page"}
    client = FakeConfluence(page(1001))
    wrapper, adapter = index_wrapper(monkeypatch, client)
    stored = {}
    # The index run keeps no rows here, so the rows of each stage come from the same loader
    monkeypatch.setattr(NonCodeIndexerToolkit, "_get_indexed_data", lambda self, name: stored)

    def check_now():
        return make_wrapper(client).check_for_changes("idx-demo")

    def store_the_rows_of_a_run():
        stored.clear()
        stored.update(index_rows(make_wrapper(client), by_cql))

    assert wrapper.index_data(index_name="idx-demo", page_ids=["1001"])["status"] == "ok"
    assert wrapper.index_data(index_name="idx-demo", **by_cql)["status"] == "ok"
    store_the_rows_of_a_run()
    client.pages["1002"] = page(1002)
    client.found_by_cql.append("1002")

    added = check_now()

    assert counts(added) == ("add_only", 1, 0, 0, 1)
    assert added["items"]["added"] == ["Page 1002"]

    assert wrapper.index_data(index_name="idx-demo", **by_cql)["status"] == "ok"
    store_the_rows_of_a_run()
    current = check_now()

    assert counts(current) == ("up_to_date", 0, 0, 0, 2)
    assert "saved scope differs" not in current["reason"]

    client.pages.pop("1002")
    client.found_by_cql.remove("1002")
    client.pages["1003"] = page(1003)
    client.found_by_cql.append("1003")
    recreated = check_now()

    assert counts(recreated) == ("needs_clean_reindex", 1, 0, 1, 1)
    assert recreated["items"] == {"added": ["Page 1003"], "changed": [], "removed": ["Page 1002"]}
    assert adapter.meta["metadata"]["index_configuration"] == {"index_name": "idx-demo", **by_cql}
