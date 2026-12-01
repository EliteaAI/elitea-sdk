"""
Tests for `_jql_get_tickets` pagination.

Regression coverage for the bug where indexing capped at 100 issues regardless of
`max_total_issues`. Root causes:
  1. `maxResults` was set to the total limit; Jira caps it per-request (~100).
  2. The break check `len(issues) < limit` exited after the first page.
  3. The v3 `/search/jql` endpoint requires `nextPageToken` pagination, not `startAt`.
"""
import copy
import json
import time
from unittest.mock import Mock

import pytest
import requests
from atlassian import Jira
from atlassian.errors import ApiError
from requests.exceptions import HTTPError

from elitea_sdk.tools.jira.api_wrapper import JiraApiWrapper


PAGE_SIZE = 100


class _FakeClient:
    """Records each call's params (deep-copied) so later mutations don't leak in."""

    def __init__(self, url: str):
        self._url = url
        self.calls: list[dict] = []
        self.resource_url = Mock(return_value=url)

    def get(self, url, params=None):
        # Snapshot params at call time — `_jql_get_tickets` mutates the same dict
        self.calls.append(copy.deepcopy(params or {}))
        return self._respond(self.calls[-1])

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def _respond(self, params: dict):  # overridden by subclasses
        raise NotImplementedError


def _page(first: int, end: int, **marks) -> dict:
    return {"issues": [{"id": str(i), "key": f"PROJ-{i}"} for i in range(first, end)], **marks}


class _FakeV2Client(_FakeClient):
    def __init__(self, total_issues: int, with_total: bool = False):
        super().__init__("https://jira.example/rest/api/2/search")
        self._total = total_issues
        self._with_total = with_total

    def _respond(self, params: dict):
        start = int(params.get("startAt", 0))
        page_size = int(params.get("maxResults", PAGE_SIZE))
        end = min(start + page_size, self._total)
        marks = {"total": self._total} if self._with_total else {}
        return _page(start, end, **marks)


class _FakeV3Client(_FakeClient):
    def __init__(self, total_issues: int):
        super().__init__("https://jira.example/rest/api/3/search/jql")
        self._total = total_issues

    def _respond(self, params: dict):
        page_size = int(params.get("maxResults", PAGE_SIZE))
        token = params.get("nextPageToken")
        start = int(token) if token else 0
        end = min(start + page_size, self._total)
        is_last = end >= self._total
        response = _page(start, end, isLast=is_last)
        if not is_last:
            response["nextPageToken"] = str(end)
        return response


def _make_wrapper(api_version: str) -> JiraApiWrapper:
    """Build a JiraApiWrapper without running validators (no real connection)."""
    return JiraApiWrapper.model_construct(api_version=api_version)


def _make_v2_client(total_issues: int) -> _FakeV2Client:
    return _FakeV2Client(total_issues)


def _make_v3_client(total_issues: int) -> _FakeV3Client:
    return _FakeV3Client(total_issues)


class TestJqlPaginationV2:
    """Legacy v2 `/search` endpoint with startAt-based pagination."""

    def test_fetches_more_than_one_page_when_limit_above_page_size(self):
        wrapper = _make_wrapper(api_version="2")
        client = _make_v2_client(total_issues=350)

        batches = list(wrapper._jql_get_tickets(client, jql="project = X", limit=1000))
        issues = [issue for batch in batches for issue in batch]

        assert len(issues) == 350, "Should fetch all matching issues, not stop after one 100-issue page"
        assert client.call_count >= 4

    def test_honors_total_limit_across_pages(self):
        wrapper = _make_wrapper(api_version="2")
        client = _make_v2_client(total_issues=500)

        batches = list(wrapper._jql_get_tickets(client, jql="project = X", limit=250))
        issues = [issue for batch in batches for issue in batch]

        assert len(issues) == 250

    def test_per_request_max_results_capped_at_page_size(self):
        wrapper = _make_wrapper(api_version="2")
        client = _make_v2_client(total_issues=350)

        list(wrapper._jql_get_tickets(client, jql="project = X", limit=1000))

        for params in client.calls:
            assert int(params["maxResults"]) <= PAGE_SIZE, (
                f"maxResults={params['maxResults']} exceeds Jira's per-request cap"
            )

    def test_stops_when_short_page_returned(self):
        wrapper = _make_wrapper(api_version="2")
        client = _make_v2_client(total_issues=150)

        batches = list(wrapper._jql_get_tickets(client, jql="project = X", limit=1000))
        issues = [issue for batch in batches for issue in batch]

        assert len(issues) == 150
        assert client.call_count == 2

    def test_empty_result_set(self):
        wrapper = _make_wrapper(api_version="2")
        client = _make_v2_client(total_issues=0)

        batches = list(wrapper._jql_get_tickets(client, jql="project = EMPTY", limit=1000))

        assert batches == []
        assert client.call_count == 1

    def test_limit_smaller_than_page_size(self):
        wrapper = _make_wrapper(api_version="2")
        client = _make_v2_client(total_issues=500)

        batches = list(wrapper._jql_get_tickets(client, jql="project = X", limit=25))
        issues = [issue for batch in batches for issue in batch]

        assert len(issues) == 25
        # Page size must shrink to match the smaller limit
        assert int(client.calls[0]["maxResults"]) == 25

    def test_trims_final_page_to_match_limit_exactly(self):
        wrapper = _make_wrapper(api_version="2")
        client = _make_v2_client(total_issues=500)

        batches = list(wrapper._jql_get_tickets(client, jql="project = X", limit=150))
        issues = [issue for batch in batches for issue in batch]

        assert len(issues) == 150


class TestSearchUsingJql:
    """`search_using_jql` must paginate and honor the per-call `limit`."""

    def _make_wrapper_with_client(self, api_version: str, total_issues: int):
        """Build a wrapper wired to a fake client (skipping toolkit __init__)."""
        wrapper = _make_wrapper(api_version=api_version)
        wrapper.limit = 5  # toolkit default — must be overridden by per-call limit
        client = _make_v2_client(total_issues) if api_version == "2" else _make_v3_client(total_issues)
        # Inject a fake client.url for `_parse_issues`'s `issue_url` formatting
        client.url = "https://jira.example/"
        wrapper._client = client
        # Bypass `_get_client` (which would re-validate connection) by patching it
        wrapper._get_client = lambda: client
        return wrapper, client

    def test_returns_more_than_one_page_when_limit_exceeds_page_size(self):
        wrapper, client = self._make_wrapper_with_client(api_version="2", total_issues=350)

        result = wrapper.search_using_jql(jql="project = X", limit=300)

        assert len(result) == 300
        # Multiple pages were fetched
        assert client.call_count >= 3

    def test_per_call_limit_overrides_toolkit_default(self):
        # toolkit-level self.limit=5 — without an override the old code returned only 5
        wrapper, client = self._make_wrapper_with_client(api_version="2", total_issues=200)

        result = wrapper.search_using_jql(jql="project = X", limit=150)

        assert len(result) == 150

    def test_falls_back_to_toolkit_limit_when_unspecified(self):
        wrapper, client = self._make_wrapper_with_client(api_version="2", total_issues=200)

        result = wrapper.search_using_jql(jql="project = X")

        # toolkit default is 5 — backward-compatible behavior
        assert len(result) == 5

    def test_empty_results(self):
        wrapper, client = self._make_wrapper_with_client(api_version="2", total_issues=0)

        result = wrapper.search_using_jql(jql="project = EMPTY", limit=1500)

        assert result == []

    def test_v3_endpoint_paginates_via_token(self):
        wrapper, client = self._make_wrapper_with_client(api_version="3", total_issues=250)

        result = wrapper.search_using_jql(jql="project = X", limit=250)

        assert len(result) == 250
        # First call has no token; subsequent calls use nextPageToken
        assert "nextPageToken" not in client.calls[0]
        assert all("nextPageToken" in c for c in client.calls[1:])


class TestJqlPaginationV3:
    """v3 `/search/jql` endpoint with nextPageToken-based pagination."""

    def test_uses_next_page_token_not_start_at(self):
        wrapper = _make_wrapper(api_version="3")
        client = _make_v3_client(total_issues=250)

        batches = list(wrapper._jql_get_tickets(client, jql="project = X", limit=1000))
        issues = [issue for batch in batches for issue in batch]

        assert len(issues) == 250
        # First call has no token; subsequent calls must use nextPageToken (not startAt)
        assert len(client.calls) >= 3
        assert "nextPageToken" not in client.calls[0]
        assert "startAt" not in client.calls[0]
        for params in client.calls[1:]:
            assert "nextPageToken" in params
            assert "startAt" not in params, "v3 endpoint must not use startAt"

    def test_stops_on_is_last_flag(self):
        wrapper = _make_wrapper(api_version="3")
        client = _make_v3_client(total_issues=200)

        batches = list(wrapper._jql_get_tickets(client, jql="project = X", limit=1000))
        issues = [issue for batch in batches for issue in batch]

        assert len(issues) == 200
        assert client.call_count == 2

    def test_honors_total_limit(self):
        wrapper = _make_wrapper(api_version="3")
        client = _make_v3_client(total_issues=500)

        batches = list(wrapper._jql_get_tickets(client, jql="project = X", limit=150))
        issues = [issue for batch in batches for issue in batch]

        assert len(issues) == 150


class _ScriptedClient(_FakeClient):
    """Answers each call with the next scripted answer; an exception is raised instead."""

    def __init__(self, *answers):
        super().__init__("https://jira.example/search")
        self._answers = list(answers)

    def _respond(self, params: dict):
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _search(api_version: str, client, limit: int = 1000):
    """The gaps the paging reports and the issues it yields."""
    gaps: list[str] = []
    batches = _make_wrapper(api_version)._jql_get_tickets(
        client, jql="project = X", limit=limit, on_listing_gap=gaps.append)
    return gaps, [issue for batch in batches for issue in batch]


class TestJqlListingGaps:
    """The paging says when it cannot prove that it returned every matching issue."""

    @pytest.mark.parametrize("api_version, answers", [
        ("3", [_page(0, 3, isLast=True)]),
        ("3", [_page(0, 100, nextPageToken="a"), _page(100, 100, isLast=True)]),
        ("3", [_page(0, 0, isLast=True)]),
        ("2", [_page(0, 3, total=3)]),
        ("2", [_page(0, 100, total=100), _page(100, 100, total=100)]),
        ("2", [_page(0, 0, total=0)]),
    ], ids=["v3-last", "v3-empty-last-page", "v3-no-result", "v2-short-page", "v2-full-last-page", "v2-no-result"])
    def test_a_search_with_a_clear_end_reports_no_gap(self, api_version, answers):
        gaps, _ = _search(api_version, _ScriptedClient(*answers))

        assert gaps == []

    @pytest.mark.parametrize("api_version, answers, reason", [
        ("3", [_page(0, 3)], "without a last-page mark"),
        ("3", [_page(0, 3, isLast="false")], "without a last-page mark"),
        ("3", [_page(0, 100, nextPageToken="a"), _page(100, 100, nextPageToken="b")], "without a last-page mark"),
        ("3", [None], "no answer"),
        ("3", [{}], "no answer"),
        ("3", [_page(0, 2, nextPageToken="a"), _page(1, 3, isLast=True)], "same issue on two result pages"),
        ("2", [_page(0, 100, total=150), None], "no answer"),
        ("2", [_page(0, 100, total=150), _page(100, 100, total=150)], "100 of 150"),
        ("2", [_page(0, 40, total=150)], "40 of 150"),
        ("2", [_page(0, 3)], "does not give the total"),
        ("2", [_page(0, 100, total=100), _page(99, 100, total=100)], "same issue on two result pages"),
        ("2", [_page(0, 100, total=150), _page(100, 149, total=149)], "total number of issues changed"),
    ], ids=["v3-no-mark", "v3-text-mark", "v3-empty-page", "v3-none", "v3-empty-dict", "v3-repeat", "v2-none",
            "v2-empty-page", "v2-short-page", "v2-no-total", "v2-repeat", "v2-total-changed"])
    def test_a_search_without_a_clear_end_reports_one_gap(self, api_version, answers, reason):
        gaps, _ = _search(api_version, _ScriptedClient(*answers))

        assert len(gaps) == 1
        assert reason in gaps[0]

    def test_an_issue_that_leaves_a_read_page_while_paging_is_a_gap(self):
        # Issue 5 leaves after page one, so issue 100 moves onto the page that was already read.
        client = _ScriptedClient(_page(0, 100, total=250), _page(101, 201, total=249), _page(201, 250, total=249))

        gaps, issues = _search("2", client)

        assert len(issues) == 249
        assert len(gaps) == 1

    @pytest.mark.parametrize("api_version, answer", [
        ("3", _page(0, 3, nextPageToken="x")),
        ("3", _page(0, 4, isLast=True)),
        ("2", _page(0, 3, total=5)),
    ], ids=["v3-more-pages", "v3-cut-last-page", "v2-more-issues"])
    def test_a_search_that_reaches_the_limit_reports_one_gap_with_its_value(self, api_version, answer):
        gaps, issues = _search(api_version, _ScriptedClient(answer), limit=3)

        assert len(issues) == 3
        assert gaps == ["the limit of 3 issues (max_total_issues) was reached"]

    @pytest.mark.parametrize("api_version, answer", [
        ("3", _page(0, 3, isLast=True)),
        ("2", _page(0, 3, total=3)),
    ], ids=["v3", "v2"])
    def test_a_result_equal_to_the_limit_with_a_clear_end_reports_no_gap(self, api_version, answer):
        gaps, issues = _search(api_version, _ScriptedClient(answer), limit=3)

        assert len(issues) == 3
        assert gaps == []

    def test_more_than_one_page_with_totals_reports_no_gap(self):
        gaps, issues = _search("2", _FakeV2Client(total_issues=250, with_total=True))

        assert len(issues) == 250
        assert gaps == []

    @pytest.mark.parametrize("answer", ["<html>sign in</html>", [{"id": "1"}]], ids=["text", "list"])
    def test_an_answer_that_is_not_a_json_object_is_an_error(self, answer):
        with pytest.raises(ValueError, match="not a JSON object"):
            _search("3", _ScriptedClient(answer))

    def test_an_api_error_is_still_a_value_error(self):
        with pytest.raises(ValueError, match="Failed to fetch issues from Jira"):
            _search("3", _ScriptedClient(ApiError("refused")))


def _http_error(status: int) -> HTTPError:
    return HTTPError(f"HTTP {status}", response=Mock(status_code=status))


@pytest.fixture
def waits(monkeypatch):
    seconds: list = []
    monkeypatch.setattr(time, "sleep", seconds.append)
    return seconds


class TestJqlRateLimit:

    def test_a_429_without_retry_after_waits_longer_each_time_and_pages_on(self, waits):
        client = _ScriptedClient(_page(0, 100, nextPageToken="a"), _http_error(429), _http_error(429),
                                 _http_error(429), _page(100, 103, isLast=True))

        gaps, issues = _search("3", client)

        assert waits == [2, 4, 8]
        assert len(issues) == 103
        assert gaps == []
        assert [call.get("nextPageToken") for call in client.calls] == [None, "a", "a", "a", "a"]

    def test_a_fourth_429_raises_the_http_error(self, waits):
        last = _http_error(429)
        client = _ScriptedClient(_http_error(429), _http_error(429), _http_error(429), last)

        with pytest.raises(HTTPError) as raised:
            _search("3", client)

        assert raised.value is last
        assert waits == [2, 4, 8]
        assert client.call_count == 4

    @pytest.mark.parametrize("error", [_http_error(401), _http_error(503), HTTPError("no response")],
                             ids=["401", "503", "no-response"])
    def test_another_http_error_raises_without_a_wait(self, waits, error):
        client = _ScriptedClient(error)

        with pytest.raises(HTTPError):
            _search("3", client)

        assert waits == []
        assert client.call_count == 1

    def test_a_429_with_retry_after_waits_the_header_seconds(self, waits, monkeypatch):
        def answer(status: int, body: dict, headers: dict) -> requests.Response:
            response = requests.Response()
            response.status_code = status
            response.headers.update(headers)
            response._content = json.dumps(body).encode("utf-8")
            return response

        answers = [answer(429, {}, {"Retry-After": "5"}), answer(200, _page(0, 1, isLast=True), {})]
        session = requests.Session()
        monkeypatch.setattr(session, "request", lambda **kwargs: answers.pop(0))

        gaps, issues = _search("3", Jira(url="https://jira.example", session=session))

        assert waits == [5]
        assert len(issues) == 1
        assert gaps == []
