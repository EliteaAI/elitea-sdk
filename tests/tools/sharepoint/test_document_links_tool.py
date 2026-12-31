"""The get_document_links tool, run through the toolkit with only the HTTP boundary faked."""

import io
import json
import time
from unittest.mock import MagicMock
from urllib.parse import unquote

import pytest
import requests
from langchain_core.tools import ToolException
from office365.runtime.auth.token_response import TokenResponse
from office365.runtime.client_request_exception import ClientRequestException
from office365.sharepoint.client_context import ClientContext
from pydantic import ValidationError

from elitea_sdk.runtime.credential_slots import GovernedCredentialError
from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired
from elitea_sdk.tools.sharepoint import SharepointToolkit, api_wrapper, document_links, library_links
from elitea_sdk.tools.sharepoint.authorization_helper import SharepointAuthorizationHelper
from elitea_sdk.tools.sharepoint.graph_wrapper import SharepointGraphWrapper
from elitea_sdk.tools.sharepoint.rest_wrapper import SharepointRestWrapper

from .test_document_links import OTHER, PAGE, _build

SITE = 'https://example.sharepoint.com/sites/Docs'
GRAPH = 'https://graph.microsoft.com/v1.0'
DOCX = _build('docx', [('Design', PAGE)])
DOCX_LINKS = [{'url': PAGE, 'page': None, 'sheet': None, 'kind': 'hyperlink'}]


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Body:
    """The raw stream of a response: each read gives one piece and takes some time."""

    def __init__(self, content, clock, seconds=0):
        self.content, self.clock, self.seconds, self.reads = content, clock, seconds, 0

    def read(self, size=None):
        chunk, self.content = self.content[:1024], self.content[1024:]
        if chunk:
            self.clock.now += self.seconds
            self.reads += 1
        return chunk

    def close(self):
        pass


def _response(url, status=200, body=b'', headers=None):
    response = requests.Response()
    response.status_code, response.url, response.reason = status, url, 'reason'
    response.raw = body if isinstance(body, Body) else io.BytesIO(body)
    response.headers.update(headers or {})
    return response


class Graph:
    """Graph as `requests.get` sees it. A file is bytes, a Body, (body, headers), a status, an error or a call."""

    def __init__(self):
        self.files, self.urls, self.waits, self.lookups = {}, [], [], []
        self.drives = [{'id': 'd1', 'name': 'Documents', 'webUrl': f'{SITE}/Shared%20Documents'}]

    def get(self, url, **kwargs):
        if not url.endswith(':/content'):
            self.lookups.append(url)
            answers = {f'{GRAPH}/sites/example.sharepoint.com:/sites/Docs': {'id': 'site'},
                       f'{GRAPH}/sites/site/drives': {'value': self.drives},
                       f'{GRAPH}/sites/site/drive': {'id': 'd1'}}
            response = _response(url)
            response.json = lambda: answers[url]
            return response
        self.urls.append(url)
        self.waits.append(kwargs['timeout'])
        served = self.files[unquote(url.split('/root:/', 1)[1][:-len(':/content')])]
        if callable(served):
            served = served()
        if isinstance(served, Exception):
            raise served
        if isinstance(served, int):
            return _response(url, served)
        body, headers = served if isinstance(served, tuple) else (served, None)
        return _response(url, body=body, headers=headers)


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(time, 'monotonic', clock)
    return clock


@pytest.fixture
def graph(monkeypatch, clock):
    served = Graph()
    monkeypatch.setattr(requests, 'get', served.get)
    return served


def _path(name):
    return f'/drives/d1/root:/{name}'


def _toolkit(selected, credential=None):
    config = {'site_url': SITE, **(credential or {'client_id': 'id', 'client_secret': 'secret'})}
    toolkit = SharepointToolkit.get_toolkit(selected_tools=selected, sharepoint_configuration=config, site_url=SITE,
                                            toolkit_name='sp', llm=MagicMock())
    return {tool.name: tool for tool in toolkit.get_tools()}


def _tool(backend=None):
    tools = _toolkit(['get_document_links'])
    assert 'get_document_links' in tools
    tool = tools['get_document_links']
    tool.api_wrapper._backend = backend or SharepointGraphWrapper(SITE, 'tok', ['Files.Read'])
    return tool


def _read(paths, backend=None):
    return _tool(backend).invoke({'paths': paths})


def _errors(result):
    return [document['error'] for document in result['documents']]


def _after_parsing(monkeypatch, step):
    """Runs `step(deadline)` once the first file has been parsed."""
    real, pending = document_links.read_document_links, [step]

    def parse(name, content, deadline):
        result = real(name, content, deadline)
        if pending:
            pending.pop()(deadline)
        return result

    monkeypatch.setattr(document_links, 'read_document_links', parse)


def test_links_are_returned_for_each_path_in_the_order_given(graph):
    graph.files = {'Team Docs/план.docx': DOCX, 'b.xlsx': _build('xlsx', [('Other', OTHER)])}
    paths = [_path('Team Docs/план.docx'), _path('b.xlsx')]

    assert _read(paths) == {'documents': [
        {'path': paths[0], 'links': DOCX_LINKS, 'truncated': False, 'error': None},
        {'path': paths[1], 'links': [{'url': OTHER, 'page': None, 'sheet': 'Links', 'kind': 'hyperlink'}],
         'truncated': False, 'error': None},
    ], 'unread': []}
    assert graph.urls[0] == f'{GRAPH}/drives/d1/root:/Team%20Docs/%D0%BF%D0%BB%D0%B0%D0%BD.docx:/content'


def test_a_server_relative_path_is_read_from_its_library(graph):
    graph.files = {'plans/a.docx': DOCX}
    path = '/sites/Docs/Shared Documents/plans/a.docx'

    assert _read([path])['documents'] == [{'path': path, 'links': DOCX_LINKS, 'truncated': False, 'error': None}]


def test_a_path_found_in_several_libraries_is_read_from_the_default_one(graph):
    graph.files = {'a.docx': DOCX}
    backend = SharepointGraphWrapper(SITE, 'tok', ['Files.Read'])
    backend._resolve_drive_and_folder = lambda path: [('other', 'a.docx'), ('d1', 'a.docx')]
    backend._resolve_drive_id = lambda: 'd1'

    assert _errors(_read(['a.docx'], backend)) == [None]
    assert graph.urls == [f'{GRAPH}/drives/d1/root:/a.docx:/content']


def test_slow_file_is_an_error_and_the_rest_is_unread(graph, clock):
    graph.files = {'slow.docx': Body(DOCX, clock, seconds=200)}
    paths = [_path('slow.docx'), _path('a.docx'), _path('b.docx')]

    assert _read(paths) == {
        'documents': [{'path': paths[0], 'links': [], 'truncated': False, 'error': 'too_slow'}],
        'unread': paths[1:]}
    assert len(graph.urls) == 1


def test_a_first_file_still_being_parsed_at_the_deadline_is_too_slow(graph, clock, monkeypatch):
    graph.files = {'a.docx': DOCX}
    real = document_links.read_document_links

    def parse_late(name, content, deadline):
        clock.now = deadline
        return real(name, content, deadline)

    monkeypatch.setattr(document_links, 'read_document_links', parse_late)

    assert _errors(_read([_path('a.docx')])) == ['too_slow']


@pytest.mark.parametrize('stage', ['download', 'parse'])
def test_a_later_file_that_runs_out_of_time_is_unread_with_the_files_after_it(graph, clock, monkeypatch, stage):
    graph.files = {'a.docx': DOCX, 'slow.docx': Body(DOCX, clock, seconds=200 if stage == 'download' else 0)}
    if stage == 'parse':
        real = document_links.read_document_links

        def parse_late(name, content, deadline):
            if name.endswith('slow.docx'):
                clock.now = deadline
            return real(name, content, deadline)

        monkeypatch.setattr(document_links, 'read_document_links', parse_late)
    paths = [_path('a.docx'), _path('slow.docx'), _path('c.docx')]

    result = _read(paths)

    assert [document['path'] for document in result['documents']] == paths[:1]
    assert _errors(result) == [None]
    assert result['unread'] == paths[1:]


def test_files_not_started_before_the_deadline_are_unread(graph, clock, monkeypatch):
    graph.files = {'a.docx': DOCX}
    _after_parsing(monkeypatch, lambda deadline: setattr(clock, 'now', deadline))
    paths = [_path('a.docx'), _path('b.docx'), _path('c.txt')]

    result = _read(paths)

    assert _errors(result) == [None]
    assert result['unread'] == paths[1:]
    assert len(graph.urls) == 1


@pytest.mark.parametrize('failure, code', [
    (403, 'denied'), (404, 'not_found'), (500, 'failed'), (requests.ReadTimeout(), 'failed')])
def test_a_failed_download_is_an_error_code_and_the_next_file_is_read(graph, failure, code):
    graph.files = {'a.docx': failure, 'b.docx': DOCX}

    result = _read([_path('a.docx'), _path('b.docx')])

    assert result['documents'][0] == {'path': _path('a.docx'), 'links': [], 'truncated': False, 'error': code}
    assert result['documents'][1]['links'] == DOCX_LINKS


def test_the_log_of_a_failed_download_has_no_path_or_address(graph, caplog):
    graph.files = {'hidden.docx': requests.ConnectionError(f'no route to {SITE}/hidden.docx')}

    assert _errors(_read([_path('hidden.docx')])) == ['failed']

    messages = [record.getMessage() for record in caplog.records if record.name == api_wrapper.__name__]
    assert messages and not any('hidden' in message or 'example' in message for message in messages)


def test_a_request_still_waiting_at_the_deadline_is_too_slow(graph, clock):
    def wait_out():
        clock.now += 300
        return requests.ReadTimeout()

    graph.files = {'a.docx': wait_out}

    assert _errors(_read([_path('a.docx')])) == ['too_slow']


@pytest.mark.parametrize('left, wait', [(5, 5), (0.25, 1)])
def test_a_request_waits_no_longer_than_the_time_that_is_left(graph, clock, monkeypatch, left, wait):
    graph.files = {'a.docx': DOCX, 'b.docx': DOCX}
    _after_parsing(monkeypatch, lambda deadline: setattr(clock, 'now', deadline - left))

    _read([_path('a.docx'), _path('b.docx')])

    assert graph.waits == [60, wait]


@pytest.mark.parametrize('declared', [True, False])
def test_a_file_over_the_size_limit_is_too_large(graph, clock, monkeypatch, declared):
    monkeypatch.setattr(document_links, 'MAX_FILE_BYTES', len(DOCX))
    body = Body(DOCX + b'x', clock)
    graph.files = {'big.docx': (body, {'Content-Length': str(len(DOCX) + 1)} if declared else {}), 'a.docx': DOCX}

    result = _read([_path('big.docx'), _path('a.docx')])

    assert _errors(result) == ['too_large', None]
    assert bool(body.reads) is not declared


def test_a_type_that_has_no_reader_is_not_downloaded(graph):
    graph.files = {'A.DOCX': DOCX}

    result = _read([_path('notes.txt'), _path('README'), _path('A.DOCX')])

    assert _errors(result) == ['unsupported', 'unsupported', None]
    assert len(graph.urls) == 1


@pytest.mark.parametrize('endpoint, raised', [
    (None, requests.HTTPError), ('https://login.example.com/oauth2', McpAuthorizationRequired)])
def test_a_rejected_sign_in_ends_the_call(graph, endpoint, raised):
    graph.files = {'a.docx': DOCX, 'b.docx': 401}
    backend = SharepointGraphWrapper(SITE, 'tok', ['Files.Read'], oauth_discovery_endpoint=endpoint)

    with pytest.raises(raised):
        _read([_path('a.docx'), _path('b.docx')], backend)


def test_a_refused_governed_credential_ends_the_call(graph):
    graph.files = {'a.docx': GovernedCredentialError('slot_unresolved')}

    with pytest.raises(GovernedCredentialError):
        _read([_path('a.docx')])


@pytest.mark.parametrize('paths', [[], ['a.txt'] * 21, 'a.docx', [1], None])
def test_a_wrong_number_or_kind_of_paths_is_refused(graph, paths):
    tool = _tool()

    with pytest.raises(ValidationError):
        tool.invoke({'paths': paths})
    with pytest.raises(ToolException, match='1 to 20'):
        tool.api_wrapper.get_document_links(paths)
    assert not graph.urls


def test_twenty_paths_are_accepted_and_a_repeated_path_is_reported_each_time(graph):
    assert _errors(_read([_path('a.txt')] * 20)) == ['unsupported'] * 20


def test_the_link_tool_is_left_out_unless_selected():
    names = set(_toolkit([]))
    assert 'read_document' in names and 'get_document_links' not in names

    selected = SharepointToolkit.toolkit_config_schema().model_json_schema()['properties']['selected_tools']
    assert 'get_document_links' in selected['opt_in_tools']
    assert 'get_document_links' in selected['args_schemas']


class Sharepoint:
    """The SharePoint REST service as the office365 session sees it."""

    def __init__(self):
        self.content, self.status, self.downloads, self.waits = DOCX, 200, 0, []
        self.authorizations = []
        # (status, content) of the first download only
        self.first = None

    @staticmethod
    def _json(url, data):
        return _response(url, headers={'Content-Type': 'application/json;odata=verbose'},
                         body=json.dumps({'d': data}).encode())

    def get(self, url, **kwargs):
        self.waits.append(kwargs.get('timeout'))
        self.authorizations.append(kwargs.get('headers', {}).get('Authorization'))
        if '$value' not in url:
            return self._json(url, {'ServerRelativePath': {'DecodedUrl': '/sites/Docs/a.docx'}})
        self.downloads += 1
        status, content = self.first or (self.status, self.content)
        self.first = None
        return _response(url, status, content)

    def post(self, url, **kwargs):
        """The form digest office365 asks for before a file operation."""
        digest = {'FormDigestValue': 'digest', 'FormDigestTimeoutSeconds': 1800}
        return self._json(url, {'GetContextWebInformation': digest})


@pytest.fixture
def sharepoint(monkeypatch, clock):
    served = Sharepoint()
    monkeypatch.setattr(requests.Session, 'get', lambda session, url, **kwargs: served.get(url, **kwargs))
    monkeypatch.setattr(requests.Session, 'post', lambda session, url, **kwargs: served.post(url, **kwargs))
    return served


def _rest(client_id=None):
    client = ClientContext(SITE).with_access_token(lambda: TokenResponse(access_token='tok', token_type='Bearer'))
    return SharepointRestWrapper(client, SITE, client_id=client_id, client_secret=client_id and 'secret')


REST_PATH = '/sites/Docs/Shared Documents/a.docx'


def test_a_file_is_streamed_from_the_rest_service(sharepoint):
    result = _read([REST_PATH], _rest())

    assert result['documents'] == [{'path': REST_PATH, 'links': DOCX_LINKS, 'truncated': False, 'error': None}]
    assert sharepoint.waits == [60, 60]


def test_a_token_with_no_scopes_is_sent_to_the_rest_service_as_a_bearer_token(sharepoint):
    tool = _toolkit(['get_document_links'], {'token': 'own-token'})['get_document_links']

    assert tool.invoke({'paths': [REST_PATH]})['documents'][0]['links'] == DOCX_LINKS
    assert set(sharepoint.authorizations) == {'Bearer own-token'}


@pytest.mark.parametrize('status, code', [(403, 'denied'), (404, 'not_found'), (500, 'failed')])
def test_a_status_of_the_rest_service_is_an_error_code(sharepoint, status, code):
    sharepoint.status = status

    assert _errors(_read([REST_PATH], _rest())) == [code]


@pytest.mark.parametrize('first, code', [((404, DOCX), 'not_found'), ((200, DOCX), 'too_large')])
def test_a_file_after_a_refused_rest_download_is_still_read(sharepoint, monkeypatch, first, code):
    if code == 'too_large':
        first = (200, DOCX + bytes(len(DOCX)))
        monkeypatch.setattr(document_links, 'MAX_FILE_BYTES', len(DOCX))
    sharepoint.first = first

    result = _read([REST_PATH, REST_PATH], _rest())

    assert _errors(result) == [code, None]
    assert result['documents'][1]['links'] == DOCX_LINKS


def test_a_rejected_rest_sign_in_ends_the_call(sharepoint):
    sharepoint.status = 401

    with pytest.raises(ClientRequestException):
        _read([REST_PATH], _rest())


def test_an_app_credential_reads_through_graph_when_the_rest_service_refuses(sharepoint, graph, monkeypatch):
    sharepoint.status = 403
    graph.files = {'a.docx': DOCX}
    monkeypatch.setattr(SharepointAuthorizationHelper, 'generate_token_and_site_id',
                        lambda self, site_url: ('graph-tok', 'site'))

    assert _read([REST_PATH], _rest('app'))['documents'][0]['links'] == DOCX_LINKS


def test_the_rest_status_is_kept_when_graph_has_no_token(sharepoint, monkeypatch):
    sharepoint.status = 403

    def no_token(self, site_url):
        raise RuntimeError('no token')

    monkeypatch.setattr(SharepointAuthorizationHelper, 'generate_token_and_site_id', no_token)

    assert _errors(_read([REST_PATH], _rest('app'))) == ['denied']


def test_a_rest_file_over_the_size_limit_is_not_downloaded_again(sharepoint, monkeypatch):
    monkeypatch.setattr(document_links, 'MAX_FILE_BYTES', len(DOCX) - 1)

    assert _errors(_read([REST_PATH], _rest('app'))) == ['too_large']
    assert sharepoint.downloads == 1


def _count_tokens(monkeypatch, fails=False):
    asked = []

    def token(self, site_url):
        asked.append(site_url)
        if fails:
            raise RuntimeError('no token')
        return 'graph-tok', 'site'

    monkeypatch.setattr(SharepointAuthorizationHelper, 'generate_token_and_site_id', token)
    return asked


@pytest.mark.parametrize('backend', ['graph', 'rest'])
@pytest.mark.parametrize('path', [
    '/drives/other/root:/a.docx', '/drives/d1/root:/../a.docx', '/drives/d1/root:/x/%2e%2e/a.docx',
    '/drives/d1/root:/x%2F..%2Fa.docx', '/drives/../root:/a.docx', '/sites/Docs/Shared Documents/../a.docx',
    '/sites/Docs/Shared Documents/%2E%2E/a.docx'])
def test_a_path_outside_the_libraries_of_the_site_is_denied_with_no_download(
        sharepoint, graph, monkeypatch, path, backend):
    sharepoint.status = 403
    graph.files = {'a.docx': DOCX}
    _count_tokens(monkeypatch)

    assert _errors(_read([path], _rest('app') if backend == 'rest' else None)) == ['denied']
    assert graph.urls == []


def test_a_list_of_libraries_that_is_refused_gives_no_download(graph):
    graph.files = {'a.docx': DOCX}
    backend = SharepointGraphWrapper(SITE, 'tok', ['Files.Read'])

    def refused():
        _response(f'{GRAPH}/sites/site/drives', 403).raise_for_status()

    backend._site_drive_ids = refused

    assert _errors(_read([_path('a.docx')], backend)) == ['denied']
    assert graph.urls == []


def test_the_libraries_of_the_site_are_listed_once_for_a_call(graph):
    graph.files = {'a.docx': DOCX}

    assert _errors(_read([_path('a.docx')] * 2)) == [None, None]
    assert graph.lookups.count(f'{GRAPH}/sites/site/drives') == 1


def test_only_the_folder_of_a_listed_path_is_decoded_for_the_request(graph):
    graph.files = {'Team Docs/a..%20b.docx': DOCX}

    assert _errors(_read([_path('Team%20Docs/a..%20b.docx')])) == [None]
    assert graph.urls == [f'{GRAPH}/drives/d1/root:/Team%20Docs/a..%2520b.docx:/content']


def test_a_twice_encoded_dot_segment_is_never_decoded_into_one(graph):
    graph.files = {'%2e%2e/a.docx': DOCX}

    result = _read([_path('%252e%252e/a.docx'), '/sites/Docs/Shared Documents/%252e%252e/a.docx'])

    assert _errors(result) == [None, None]
    assert graph.urls == [f'{GRAPH}/drives/d1/root:/%252e%252e/a.docx:/content'] * 2


@pytest.mark.parametrize('fails, errors', [(False, [None, None]), (True, ['not_found', 'denied'])])
def test_refused_files_of_one_call_ask_for_one_token(sharepoint, graph, monkeypatch, fails, errors):
    sharepoint.first, sharepoint.status = (404, DOCX), 403
    graph.files = {'a.docx': DOCX}
    asked = _count_tokens(monkeypatch, fails)
    tool = _tool(_rest('app'))

    assert _errors(tool.invoke({'paths': [REST_PATH, REST_PATH]})) == errors
    assert len(asked) == 1
    assert graph.lookups.count(f'{GRAPH}/sites/example.sharepoint.com:/sites/Docs') == (0 if fails else 1)

    tool.invoke({'paths': [REST_PATH]})
    assert len(asked) == 2


def test_the_url_files_of_one_library_call_ask_for_one_token(sharepoint, graph, monkeypatch):
    sharepoint.status = 403
    graph.files = {'a.docx': DOCX}
    asked = _count_tokens(monkeypatch)
    monkeypatch.setattr(library_links, 'read_library_links', lambda backend, download, *narrowing: [
        download(REST_PATH, time.monotonic() + 60) for _ in range(2)])
    api = _toolkit(['get_library_links'])['get_library_links'].api_wrapper
    api._backend = _rest('app')

    assert api.get_library_links() == [DOCX, DOCX]
    assert len(asked) == 1
