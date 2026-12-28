"""#8078: a page that cannot be read must not hide the other pages of a Confluence search or label listing."""
import pytest
import requests
from atlassian.errors import ApiError
from langchain_community.document_loaders.confluence import ContentFormat
from langchain_core.tools import ToolException

from elitea_sdk.tools.confluence.api_wrapper import ConfluenceAPIWrapper

NO_ANSWER = requests.ReadTimeout('no answer')
CONNECTION_RESET = requests.ConnectionError('reset')


def http_error(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f'stub {status}', response=response)


def make_page(page_id, space='SP'):
    return {'id': str(page_id), 'title': f'T{page_id}', 'space': {'key': space}, 'version': {'when': 'x'},
            'body': {'view': {'value': f'<p>b{page_id}</p>'}}, '_links': {'webui': f'/p{page_id}'}}


class FakeConfluence:
    """Lists pages in batches and reads them one by one.

    `failures` maps a page id to the error of every read, or to a list with the errors of its first reads.
    `direct_reads_gone` answers 410 to direct reads; `moved` pages turn out to be in another space when read.
    """

    def __init__(self, pages, failures=None, direct_reads_gone=False, moved=()):
        self.pages = [make_page(i) for i in range(1, pages + 1)] if isinstance(pages, int) else pages
        self.failures = {str(page_id): failure for page_id, failure in (failures or {}).items()}
        self.direct_reads_gone = direct_reads_gone
        self.moved = {str(page_id) for page_id in moved}
        self.listings, self.reads, self.reads_through_search = [], [], []

    def _read(self, page_id):
        failure = self.failures.get(page_id)
        if isinstance(failure, list):
            failure = failure.pop(0) if failure else None
        if failure:
            raise failure
        page = next(page for page in self.pages if page['id'] == page_id)
        return {**page, 'space': {'key': 'OTHER'}} if page_id in self.moved else page

    def get_page_by_id(self, page_id, expand=None):
        self.reads.append((page_id, expand))
        if self.direct_reads_gone:
            raise http_error(410)
        return self._read(page_id)

    def get(self, url, params=None):
        if params and params['cql'].startswith('id="'):
            page_id = params['cql'][4:-1]
            self.reads_through_search.append((params['cql'], params['expand']))
            return {'results': [self._read(page_id)] if any(p['id'] == page_id for p in self.pages) else []}
        self.listings.append((url, params))
        if params:
            self.limit = params['limit']
        start = 0 if params else int(url.split('=')[1])
        end = start + self.limit
        batch = [{key: value for key, value in page.items() if key != 'body'} for page in self.pages[start:end]]
        return {'results': batch, '_links': {'next': f'next?at={end}'} if end < len(self.pages) else {}}

    @property
    def pages_read(self):
        return list(dict.fromkeys(int(page_id) for page_id, _ in self.reads))


def make_wrapper(client, space=None, tries=2, limit=5):
    return ConfluenceAPIWrapper.model_construct(
        client=client, space=space, base_url='https://site.example', llm=None, limit=limit, max_pages=10,
        api_version='1', number_of_retries=tries, min_retry_seconds=0, max_retry_seconds=0,
        content_format=ContentFormat.VIEW, labels=[])


def readable(result):
    return [int(page['page_id']) for page in result if 'error' not in page]


def unreadable(result):
    return [int(page['page_id']) for page in result if 'error' in page]


def ids(first, last):
    return list(range(first, last + 1))


CONTENT_TOOLS = [
    pytest.param(lambda wrapper: wrapper.search_pages('q'), id='search_pages'),
    pytest.param(lambda wrapper: wrapper.search_by_title('q'), id='search_by_title'),
    pytest.param(lambda wrapper: wrapper.get_pages_with_label('l'), id='get_pages_with_label'),
]


@pytest.mark.parametrize('call', CONTENT_TOOLS)
def test_all_pages_come_back_in_order(call):
    client = FakeConfluence(9)
    wrapper = make_wrapper(client)
    result = call(wrapper)
    assert readable(result) == ids(1, 9) and not unreadable(result)
    assert result[0] == {'content': 'b1', 'page_id': '1', 'page_title': 'T1',
                         'page_url': wrapper._build_page_url('/p1')}
    assert len(client.listings) == 2
    assert client.reads == [(str(i), 'body.view,version,space') for i in ids(1, 9)]


@pytest.mark.parametrize('call', CONTENT_TOOLS)
@pytest.mark.parametrize('broken', [1, 3, 5, 9])
@pytest.mark.parametrize('failure', [http_error(500), http_error(504), http_error(404), http_error(403),
                                     ApiError('x'), NO_ANSWER, CONNECTION_RESET], ids=repr)
def test_an_unreadable_page_is_named_and_costs_only_itself(call, broken, failure):
    result = call(make_wrapper(FakeConfluence(9, {broken: failure})))
    assert readable(result) == [i for i in ids(1, 9) if i != broken]
    entry = next(page for page in result if 'error' in page)
    assert (entry['page_id'], entry['page_title'], entry['content']) == (str(broken), f'T{broken}', '')
    assert entry['page_url'].endswith(f'/p{broken}') and str(failure) in entry['error']


@pytest.mark.parametrize('failure', [http_error(503), http_error(429), NO_ANSWER, CONNECTION_RESET], ids=repr)
def test_a_passing_failure_is_retried(failure):
    client = FakeConfluence(5, {2: [failure]})
    assert readable(make_wrapper(client).search_pages('q')) == ids(1, 5)
    assert [page_id for page_id, _ in client.reads].count('2') == 2


@pytest.mark.parametrize('call', CONTENT_TOOLS)
@pytest.mark.parametrize('failure', [http_error(500), http_error(401), NO_ANSWER], ids=repr)
def test_nothing_readable_fails_the_tool(call, failure):
    with pytest.raises(ToolException, match='Found 4 pages but could not read any') as raised:
        call(make_wrapper(FakeConfluence(4, dict.fromkeys(ids(1, 4), failure))))
    assert raised.value.__cause__ is failure


@pytest.mark.parametrize('failures, seconds_per_read, expected', [
    ({}, 100, ids(1, 9)),
    ({3: NO_ANSWER}, 150, [1, 2]),
    ({3: NO_ANSWER, 4: NO_ANSWER}, 90, [1, 2, 5]),
])
def test_no_page_is_started_400_seconds_into_a_failing_search(monkeypatch, failures, seconds_per_read, expected):
    clock = [0]
    monkeypatch.setattr('elitea_sdk.tools.confluence.api_wrapper.time.monotonic', lambda: clock[0])
    client = FakeConfluence(9, failures)
    read = client._read

    def slow_read(page_id):
        clock[0] += seconds_per_read
        return read(page_id)

    client._read = slow_read
    result = make_wrapper(client, tries=1).search_pages('q')
    assert readable(result) == expected
    assert len(result) == 9
    assert client.pages_read == sorted({*expected, *failures})
    if failures:
        assert 'took too long' in result[-1]['error']


@pytest.mark.parametrize('limit, call, expected', [
    (5, CONTENT_TOOLS[0].values[0], 10),
    (7, CONTENT_TOOLS[0].values[0], 14),
    (50, CONTENT_TOOLS[0].values[0], 50),
    (7, CONTENT_TOOLS[2].values[0], 10),
    (50, CONTENT_TOOLS[2].values[0], 10),
], ids=['search-5', 'search-7', 'search-50', 'label-7', 'label-50'])
def test_page_limits(limit, call, expected):
    client = FakeConfluence(60)
    assert readable(call(make_wrapper(client, limit=limit))) == ids(1, expected)
    assert client.pages_read == ids(1, expected)


@pytest.mark.parametrize('call', CONTENT_TOOLS)
def test_failed_pages_do_not_cause_more_listing(call):
    client = FakeConfluence(60, dict.fromkeys(ids(2, 60), http_error(500)))
    call(make_wrapper(client))
    assert len(client.listings) == 2 and client.pages_read == ids(1, 10)


def test_skipped_pages_do_not_cause_more_listing():
    client = FakeConfluence([make_page(i, 'OTHER' if i == 1 else 'SP') for i in ids(1, 30)])
    assert readable(make_wrapper(client, space='SP').search_pages('q')) == ids(2, 10)
    assert len(client.listings) == 2


def test_a_site_without_direct_reads_is_read_through_search():
    client = FakeConfluence(3, {2: http_error(500)}, direct_reads_gone=True)
    result = make_wrapper(client).search_pages('q')
    assert readable(result) == [1, 3] and unreadable(result) == [2]
    assert client.reads_through_search[0] == ('id="1"', 'body.view,version,space')


def test_read_page_by_id_on_a_site_without_direct_reads():
    client = FakeConfluence(3, direct_reads_gone=True)
    wrapper = make_wrapper(client)
    assert wrapper.read_page_by_id('2') == 'b2'
    assert 'stub 410' in wrapper.read_page_by_id('9')
    wrapper.read_page_by_id('1" or type="page')
    assert client.reads_through_search[-1][0] == r'id="1\" or type=\"page"'


def test_read_page_by_id_reports_only_its_own_failure():
    client = FakeConfluence(2, {1: http_error(500), 2: http_error(403)})
    wrapper = make_wrapper(client, tries=3)
    wrapper.read_page_by_id('1')
    assert len(client.reads) == 3 and not client.reads_through_search
    message = wrapper.read_page_by_id('2')
    assert 'ID 2: stub 403' in message and 'ID 1' not in message


@pytest.mark.parametrize('limit', [5, 7])
def test_listing_by_label_opens_no_pages(limit):
    client = FakeConfluence(30, dict.fromkeys(ids(1, 30), http_error(500)))
    listed = make_wrapper(client, limit=limit).list_pages_with_label('l')
    assert listed == [{'id': str(i), 'title': f'T{i}'} for i in ids(1, 10)] and not client.reads


def test_pages_outside_the_toolkit_space_are_dropped():
    client = FakeConfluence([make_page(1), make_page(2, 'OTHER'), make_page(3)], moved=[3])
    wrapper = make_wrapper(client, space='SP')
    assert readable(wrapper.search_pages('q')) == [1] and client.pages_read == [1, 3]
    assert [page['id'] for page in wrapper.list_pages_with_label('l')] == ['1', '3']
    with pytest.raises(ToolException):
        wrapper.read_page_by_id('3')


@pytest.mark.parametrize('call', [
    lambda wrapper, text: wrapper.search_pages(text),
    lambda wrapper, text: wrapper.get_pages_with_label(text),
    lambda wrapper, text: wrapper.list_pages_with_label(text),
], ids=['search_pages', 'get_pages_with_label', 'list_pages_with_label'])
def test_input_cannot_leave_the_space_filter(call):
    client = FakeConfluence(0)
    call(make_wrapper(client, space='SP'), 'z") or (space="OTHER')
    cql = client.listings[0][1]['cql']
    assert cql.startswith('(type=page and space="SP") and (') and r'\") or (space=\"OTHER' in cql


def test_no_match():
    wrapper = make_wrapper(FakeConfluence(0))
    assert 'Unable to find anything' in wrapper.search_pages('q')
    assert wrapper.get_pages_with_label('l') == [] == wrapper.list_pages_with_label('l')


def test_a_failed_listing_is_visible():
    client = FakeConfluence(3)

    def fail(*args, **kwargs):
        raise http_error(500)

    client.get = fail
    with pytest.raises(requests.HTTPError):
        make_wrapper(client).search_pages('q')


def test_a_repeated_page_is_read_once_and_repeating_batches_end():
    assert readable(make_wrapper(FakeConfluence([make_page(1), make_page(1), make_page(2)])).search_pages('q')) == [1, 2]
    client = FakeConfluence(1)
    client.get = lambda *args, **kwargs: {'results': [make_page(1)], '_links': {'next': 'next?at=0'}}
    assert readable(make_wrapper(client).search_pages('q')) == [1]
