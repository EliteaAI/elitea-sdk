"""The get_library_links tool, run through the toolkit with only the HTTP boundary faked."""

import json
import re
import time
from urllib.parse import unquote

import pytest
import requests
from langchain_core.tools import ToolException

from elitea_sdk.runtime.credential_slots import GovernedCredentialError
from elitea_sdk.runtime.tool_outcome import ToolErrorClass, classify_tool_error, credential_rejected
from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired
from elitea_sdk.tools.sharepoint import SharepointToolkit, api_wrapper
from elitea_sdk.tools.sharepoint.authorization_helper import SharepointAuthorizationHelper
from elitea_sdk.tools.sharepoint.graph_wrapper import SharepointGraphWrapper

from .test_document_links_tool import GRAPH, SITE, _response, _rest, _toolkit, clock  # noqa: F401

WIKI = 'https://wiki.example.com/display/TEAM/Plan'
JIRA = 'https://jira.example.com/browse/AB-1'
PAGE = 'https://docs.example.com/план'
OTHER = 'https://other.example.com/a%20b?x=1#part'
ROW_FORM = f'{SITE}/_layouts/15/listform.aspx?PageType=4&ListId=L0&ID='
NOTHING = {'links': [], 'errors': [], 'truncated': []}


def _shortcut(url, encoding='utf-8'):
    return f'[InternetShortcut]\r\nURL={url}\r\n'.encode(encoding)


def _row(url, number=1):
    return {'id': str(number), 'URL': {'Url': url, 'Description': 'text'}}


def _link(url, kind, origin_name, origin_url):
    return {'url': url, 'kind': kind, 'origin_name': origin_name, 'origin_url': origin_url}


def _quick_links(*urls):
    links = [{'key': f'items[{number}].link', 'value': url} for number, url in enumerate(urls)]
    return {'data': {'serverProcessedContent': {'links': links}}}


def _text_part(html):
    return {'innerHtml': html}


def _layout(*parts):
    return {'horizontalSections': [{'columns': [{'webparts': list(parts)}]}]}


class Site:
    """One site as Graph serves it. `refuse` and `seconds` are keyed by a regular expression of the URL."""

    def __init__(self, clock):
        self.clock = clock
        self.lists = []  # (title, template, rows)
        self.files = {}  # name -> content, a status or an error
        self.pages = []  # (title, parts)
        self.folders = []  # raw items of the library root, beside the files
        self.next_page = None  # the link to a second page of a folder listing
        self.drives = [{'id': 'd1', 'name': 'Documents', 'webUrl': f'{SITE}/Shared%20Documents'}]
        self.refuse, self.seconds, self.urls = {}, {}, []
        self.page_size = None  # rows per page of the lists and of their items; None is one page

    def file_url(self, name):
        return f'{SITE}/Shared%20Documents/{name}'

    def page_url(self, number):
        return f'{SITE}/SitePages/P{number}.aspx'

    def get(self, url, **kwargs):
        self.urls.append(url)
        for pattern, seconds in self.seconds.items():
            if re.search(pattern, url):
                self.clock.now += seconds
        for pattern, status in self.refuse.items():
            if re.search(pattern, url):
                if isinstance(status, Exception):
                    raise status
                return _response(url, status)
        if url.endswith(':/content'):
            served = self.files[unquote(url.split('/root:/', 1)[1][:-len(':/content')])]
            if isinstance(served, Exception):
                raise served
            return _response(url, served) if isinstance(served, int) else _response(url, body=served)
        return _response(url, body=json.dumps(self._json(url)).encode(),
                         headers={'Content-Type': 'application/json'})

    def _json(self, url):
        path = url[len(GRAPH):].split('?')[0]
        if path == '/sites/example.sharepoint.com:/sites/Docs':
            return {'id': 'site'}
        if path == '/sites/site/lists':
            return self._page(url, [{'id': f'L{number}', 'displayName': title, 'list': {'template': template}}
                                    for number, (title, template, _) in enumerate(self.lists)])
        if path.endswith('/items'):
            return self._page(url, [{'fields': row} for row in self.lists[int(path.split('/')[-2][1:])][2]])
        if path == '/sites/site/drive':
            return {'id': 'd1'}
        if re.fullmatch(r'/drives/[^/]+/root:/[^:]+', path):
            return {'id': 'folder', 'folder': {}}
        if path == '/sites/site/drives':
            return {'value': self.drives}
        if path.endswith('/children'):
            more = {'@odata.nextLink': self.next_page} if self.next_page else {}
            return {**more, 'value': [{'id': f'f{number}', 'name': name, 'file': {}, 'webUrl': self.file_url(name),
                               'parentReference': {'path': '/drives/d1/root:'}}
                              for number, name in enumerate(self.files)] + self.folders}
        if path == '/sites/site/pages/microsoft.graph.sitePage':
            return {'value': [{'id': f'P{number}', 'name': f'P{number}.aspx', 'title': title,
                               'webUrl': f'SitePages/P{number}.aspx'}
                              for number, (title, _) in enumerate(self.pages)]}
        number = int(re.fullmatch(r'/sites/site/pages/P(\d+)/microsoft\.graph\.sitePage', path)[1])
        return {'canvasLayout': _layout(*self.pages[number][1])}

    def _page(self, url, values):
        if not self.page_size:
            return {'value': values}
        skip = re.search(r'[?&]skip=(\d+)', url)
        end = (int(skip[1]) if skip else 0) + self.page_size
        more = {'@odata.nextLink': f"{url.split('?')[0]}?skip={end}"} if end < len(values) else {}
        return {**more, 'value': values[end - self.page_size:end]}


@pytest.fixture
def site(monkeypatch, clock):
    served = Site(clock)
    monkeypatch.setattr(requests, 'get', served.get)
    return served


def _tool(backend=None):
    tools = _toolkit(['get_library_links'])
    assert 'get_library_links' in tools
    tool = tools['get_library_links']
    tool.api_wrapper._backend = backend or SharepointGraphWrapper(SITE, 'tok', ['Files.Read'])
    return tool


def _links(backend=None, **args):
    return _tool(backend).invoke(args)


def _urls(result):
    return [link['url'] for link in result['links']]


def _one_of_each(site):
    site.lists = [('Tasks', 'genericList', [_row(OTHER)]), ('Team links', 'links', [_row(WIKI, 7)])]
    site.files = {'Jira.url': _shortcut(JIRA), 'note.docx': b'not read'}
    site.pages = [('Главная', [_quick_links(PAGE)])]


def test_link_items_url_files_and_site_pages_are_returned(site):
    _one_of_each(site)

    assert _links() == {'links': [
        _link(WIKI, 'link_item', 'Team links', ROW_FORM.replace('L0', 'L1') + '7'),
        _link(JIRA, 'url_file', 'Jira.url', site.file_url('Jira.url')),
        _link(PAGE, 'site_page', 'Главная', site.page_url(0)),
    ], 'errors': [], 'truncated': []}


def test_a_site_with_no_link_list_url_file_or_page_gives_nothing(site):
    site.lists = [('Tasks', 'genericList', [_row(WIKI)]), ('Empty links', 'links', [])]

    assert _links() == NOTHING


def test_a_link_list_row_that_is_no_web_link_is_left_out(site):
    rows = [_row('mailto:a@example.com'), _row('#top'), _row('file://host/a'), {'id': '4', 'URL': None},
            {'id': '5'}, _row(f'  {WIKI}  ', 6), _row(WIKI, 8)]
    site.lists = [('Team links', 'links', rows)]

    result = _links()

    assert result['links'] == [_link(WIKI, 'link_item', 'Team links', f'{ROW_FORM}6'),
                               _link(WIKI, 'link_item', 'Team links', f'{ROW_FORM}8')]
    assert result['errors'] == []


def test_a_link_list_row_without_an_id_has_no_origin_url(site):
    site.lists = [('Team links', 'links', [{'URL': WIKI}])]

    assert _links()['links'] == [_link(WIKI, 'link_item', 'Team links', None)]


def test_a_named_library_that_the_site_does_not_have_is_an_error_of_the_part(site):
    site.files = {'a.url': _shortcut(JIRA)}

    result = _links(form_name='Gone')

    assert result == {'links': [], 'errors': [{'part': 'url_files', 'reason': 'failed'}], 'truncated': []}


def test_a_link_list_of_only_mail_links_is_not_an_error(site):
    site.lists = [('Team links', 'links', [_row('mailto:a@example.com')])]

    assert _links() == NOTHING


def test_a_link_list_whose_rows_hold_no_url_is_an_error(site):
    site.lists = [('Team links', 'links', [{'id': '1', 'Title': 'a'}, {'id': '2', 'URL': {}}])]

    assert _links() == {'links': [], 'errors': [{'part': 'link_lists', 'reason': 'failed'}], 'truncated': []}


def test_one_refused_link_list_is_an_error_of_the_part_that_has_other_links(site):
    site.lists = [('Secret', 'links', [_row(OTHER)]), ('Team links', 'links', [_row(WIKI)])]
    site.refuse = {'/lists/L0/items': 403}

    result = _links()

    assert _urls(result) == [WIKI]
    assert result['errors'] == [{'part': 'link_lists', 'reason': 'denied'}]
    assert result['truncated'] == ['link_lists']


def test_link_list_rows_are_read_up_to_the_limit(site):
    rows = [_row(f'{WIKI}/{number}', number) for number in range(5001)]
    site.lists = [('Big', 'links', rows), ('Next', 'links', [_row(OTHER)])]

    result = _links()

    assert len(result['links']) == 5000
    assert result['links'][-1]['url'] == f'{WIKI}/4999'
    assert (result['errors'], result['truncated']) == ([], ['link_lists'])
    assert not any('/lists/L1/items' in url for url in site.urls)


@pytest.mark.parametrize('content, url', [
    (_shortcut(PAGE, 'utf-8-sig'), PAGE),
    (_shortcut(PAGE, 'utf-16'), PAGE),
    (_shortcut(OTHER), OTHER),
    (b'[DEFAULT]\nBASEURL=https://base.example.com\n[internetshortcut]\n url = ' + WIKI.encode(), WIKI),
    (b'[InternetShortcut]\nIconFile=x\n', None),
    (b'[Other]\nURL=https://wiki.example.com\n', None),
    (_shortcut('file://host/a'), None),
    (_shortcut('https://[broken'), None),
    (b'', None),
    (b'\x00\xff\xfe\x81', None),
])
def test_the_url_of_an_internet_shortcut_is_read(site, content, url):
    site.files = {'a.url': content}

    result = _links()

    assert _urls(result) == ([url] if url else [])
    assert (result['errors'], result['truncated']) == ([], [])


def test_more_url_files_than_a_listing_gives_by_default_are_read(site):
    site.files = {f'{number}.URL': _shortcut(f'{WIKI}/{number}') for number in range(120)}

    result = _links()

    assert len(result['links']) == 120
    assert result['truncated'] == []


def test_url_files_are_read_up_to_the_limit(site):
    site.files = {f'{number}.url': _shortcut(f'{WIKI}/{number}') for number in range(501)}

    result = _links()

    assert len(result['links']) == 500
    assert (result['errors'], result['truncated']) == ([], ['url_files'])


@pytest.mark.parametrize('status, reason', [(403, 'denied'), (404, 'not_found'), (500, 'failed')])
def test_url_files_that_are_all_refused_are_an_error_of_the_part(site, status, reason):
    _one_of_each(site)
    site.files = {'a.url': status, 'b.url': status}

    result = _links()

    assert _urls(result) == [WIKI, PAGE]
    assert (result['errors'], result['truncated']) == ([{'part': 'url_files', 'reason': reason}], [])


def test_one_refused_url_file_is_an_error_of_the_part_that_has_other_links(site):
    site.files = {'a.url': 403, 'b.url': _shortcut(JIRA)}

    result = _links()

    assert _urls(result) == [JIRA]
    assert result['errors'] == [{'part': 'url_files', 'reason': 'denied'}]
    assert result['truncated'] == ['url_files']


def test_url_files_are_taken_from_the_named_library_only(site):
    site.drives.append({'id': 'd2', 'name': 'Archive', 'webUrl': f'{SITE}/Archive'})
    site.files = {'a.url': _shortcut(JIRA)}

    result = _links(form_name='Shared Documents')

    assert _urls(result) == [JIRA]
    assert not any('/drives/d2/' in url for url in site.urls)


def test_url_files_are_taken_from_the_named_folder_only(site):
    site.files = {'a.url': _shortcut(JIRA)}

    result = _links(folder_name='Team Docs', form_name='Shared Documents')

    assert _urls(result) == [JIRA]
    assert f'{GRAPH}/drives/d1/root:/Team%20Docs:/children' in site.urls


def test_links_of_every_kind_of_web_part_are_read(site):
    html = (f'<a href="{WIKI}">w</a><a href="#top">t</a><a href="P0.aspx#self">s</a>'
            '<a href="P1.aspx">next</a><a href="mailto:a@example.com">m</a><a href="https://[broken">b</a>')
    site.pages = [('Home', [_text_part(html), _quick_links(OTHER, WIKI, '/sites/Docs/Shared Documents/x.docx', '')]),
                  ('Next', [_quick_links(JIRA)])]

    result = _links()

    home, following = site.page_url(0), site.page_url(1)
    assert result['links'] == [
        _link(WIKI, 'site_page', 'Home', home),
        _link(following, 'site_page', 'Home', home),
        _link(OTHER, 'site_page', 'Home', home),
        _link('https://example.sharepoint.com/sites/Docs/Shared Documents/x.docx', 'site_page', 'Home', home),
        _link(JIRA, 'site_page', 'Next', following),
    ]
    assert (result['errors'], result['truncated']) == ([], [])


def test_links_of_one_page_are_read_up_to_the_limit(site):
    site.pages = [('Home', [_quick_links(*[f'{WIKI}/{number}' for number in range(201)])])]

    result = _links()

    assert len(result['links']) == 200
    assert result['truncated'] == ['site_pages']


def test_pages_are_read_up_to_the_limit(site):
    site.pages = [(f'{number}', [_quick_links(f'{WIKI}/{number}')]) for number in range(501)]

    result = _links()

    assert len(result['links']) == 500
    assert (result['errors'], result['truncated']) == ([], ['site_pages'])


def test_one_refused_page_is_an_error_of_the_part_that_has_other_links(site):
    site.pages = [('Secret', [_quick_links(OTHER)]), ('Home', [_quick_links(WIKI)])]
    site.refuse = {'/pages/P0/': 403}

    result = _links()

    assert _urls(result) == [WIKI]
    assert result['errors'] == [{'part': 'site_pages', 'reason': 'denied'}]
    assert result['truncated'] == ['site_pages']


@pytest.mark.parametrize('pattern, part', [
    (r'/sites/site/lists$', 'link_lists'), (r'/children$', 'url_files'), (r'/pages/', 'site_pages')])
def test_a_refused_part_is_an_error_and_the_others_are_returned(site, pattern, part):
    _one_of_each(site)
    site.refuse = {pattern: 403}

    result = _links()

    assert result['errors'] == [{'part': part, 'reason': 'denied'}]
    assert len(result['links']) == 2 and result['truncated'] == []


@pytest.mark.parametrize('endpoint, raised', [
    (None, (requests.HTTPError, ToolException)), ('https://login.example.com/oauth2', McpAuthorizationRequired)])
@pytest.mark.parametrize('pattern', [r'/sites/site/lists$', r'/lists/L1/items', r'/children$', r':/content$',
                                     r'/sites/site/pages/microsoft', r'/pages/P0/'])
def test_a_rejected_sign_in_ends_the_call(site, pattern, endpoint, raised):
    _one_of_each(site)
    site.refuse = {pattern: 401}
    backend = SharepointGraphWrapper(SITE, 'tok', ['Files.Read'], oauth_discovery_endpoint=endpoint)

    with pytest.raises(raised, match=None if endpoint else '401'):
        _links(backend)


def test_a_governed_credential_refusal_ends_the_call(site):
    site.files = {'a.url': GovernedCredentialError('not allowed')}

    with pytest.raises(GovernedCredentialError):
        _links()


@pytest.mark.parametrize('slow, part', [
    (r'/sites/site/lists$', 'link_lists'), (r'/children$', 'url_files'), (r'/pages/microsoft', 'site_pages')])
def test_a_part_with_nothing_read_in_time_is_an_error(site, slow, part):
    _one_of_each(site)
    site.seconds = {slow: 101}

    result = _links()

    assert result['errors'] == [{'part': part, 'reason': 'too_slow'}]
    assert len(result['links']) == 2 and result['truncated'] == []


@pytest.mark.parametrize('slow, seconds, part', [
    (r'/lists/L0/items', 101, 'link_lists'), (r':/content$', 60, 'url_files'), (r'/pages/P0/', 101, 'site_pages')])
def test_a_part_cut_by_time_returns_what_it_has(site, slow, seconds, part):
    site.lists = [('A', 'links', [_row(WIKI)]), ('B', 'links', [_row(OTHER)])]
    site.files = {'a.url': _shortcut(JIRA), 'b.url': _shortcut(OTHER)}
    site.pages = [('A', [_quick_links(PAGE)]), ('B', [_quick_links(OTHER)])]
    site.seconds = {slow: seconds}

    result = _links()

    assert result['errors'] == [{'part': part, 'reason': 'too_slow'}]
    assert result['truncated'] == [part]
    assert len(result['links']) == 5


def test_a_time_cut_after_a_list_with_no_web_link_is_an_error_of_the_part(site):
    site.lists = [('Mail', 'links', [_row('mailto:a@example.com')]), ('Team links', 'links', [_row(WIKI)])]
    site.seconds = {'/lists/L0/items': 101}

    result = _links()

    assert result == {'links': [], 'errors': [{'part': 'link_lists', 'reason': 'too_slow'}],
                      'truncated': ['link_lists']}


@pytest.mark.parametrize('files, urls, truncated', [
    ({'a.url': _shortcut(JIRA)}, [JIRA], ['url_files']),
    ({'note.docx': b''}, [], []),
    ({}, [], []),
])
def test_a_folder_that_could_not_be_listed_is_an_error_of_the_part(site, files, urls, truncated):
    site.files = files
    site.folders = [{'name': 'Closed', 'folder': {}}]

    result = _links()

    assert _urls(result) == urls
    assert result['errors'] == [{'part': 'url_files', 'reason': 'failed'}]
    assert result['truncated'] == truncated


def test_a_listing_stopped_at_the_file_limit_is_cut_and_no_error(site, monkeypatch):
    monkeypatch.setattr(api_wrapper, 'DEFAULT_LIMIT_FILES', 2)
    site.files = {f'{number}.url': _shortcut(f'{WIKI}/{number}') for number in range(3)}

    result = _links()

    assert len(result['links']) == 2
    assert (result['errors'], result['truncated']) == ([], ['url_files'])


def test_a_listing_is_given_up_when_the_time_of_its_part_has_passed(site):
    site.files = {'a.docx': b'', 'b.url': _shortcut(JIRA)}
    site.seconds = {'/children$': 101}

    result = _links()

    assert result['errors'] == [{'part': 'url_files', 'reason': 'too_slow'}]
    assert not any(url.endswith(':/content') for url in site.urls)


def test_the_tool_is_left_out_unless_it_is_selected():
    selected = SharepointToolkit.toolkit_config_schema().model_json_schema()['properties']['selected_tools']

    assert 'get_library_links' in selected['opt_in_tools']
    assert set(selected['args_schemas']['get_library_links']['properties']) == {'folder_name', 'form_name'}
    assert 'get_library_links' not in _toolkit([])
    assert list(_toolkit(['get_library_links'])) == ['get_library_links']
    assert len(_toolkit(['get_library_links'])['get_library_links'].description) < 1000


class Sharepoint:
    """The REST service of one site, as the session of the office365 client sees it."""

    def __init__(self, files, rows):
        self.files, self.rows = files, rows  # files: name -> content; rows: the items of the link list
        self.urls = []
        self.closed_folder = False  # the library has a subfolder that refuses to be listed
        self.libraries = [('Shared_x0020_Documents', 'Documents')]
        self.refused = {}  # part of a listing URL -> status
        self.lists_status = None  # the answer to a request for the lists of the site

    def get(self, url, **kwargs):
        self.urls.append(unquote(url).lower())
        path = unquote(url).lower()
        for part, status in self.refused.items():
            if part in path and not path.endswith('$value'):
                return _response(url, status)
        if self.lists_status and re.search(r'/web/lists(\?|$)', path) and 'basetemplate' not in path:
            return _response(url, self.lists_status)
        if '/shared documents/closed' in path:
            return _response(url, 403)
        if path.endswith('$value'):
            name = re.search(r'/shared documents/([^\')]+)', unquote(url), re.IGNORECASE)[1]
            return _response(url, body=self.files[name])
        if '/items' in path:
            return self._json(url, {'results': self.rows})
        if 'getbytitle' in path:
            return self._json(url, {'Title': 'Team links', 'Id': 'L0', 'BaseTemplate': 103})
        if 'basetemplate eq 101' in path:
            return self._json(url, {'results': [{'EntityTypeName': name, 'Title': title}
                                                for name, title in self.libraries]})
        if re.search(r'/lists(\?|$)', path):
            return self._json(url, {'results': [{'Title': 'Team links', 'Id': 'L0', 'BaseTemplate': 103}]})
        if re.search(r'/folders(\?|$)', path):
            closed = {'Name': 'Closed', 'ServerRelativeUrl': '/sites/Docs/Shared Documents/Closed'}
            return self._json(url, {'results': [closed] if self.closed_folder else []})
        if re.search(r'/files(\?|$)', path):
            return self._json(url, {'results': [self._file(name) for name in self.files]})
        return self._json(url, {'ServerRelativePath': {'DecodedUrl': '/sites/Docs/a.url'}})

    def post(self, url, **kwargs):
        return self._json(url, {'GetContextWebInformation': {'FormDigestValue': 'digest',
                                                            'FormDigestTimeoutSeconds': 1800}})

    @staticmethod
    def _file(name):
        return {'Name': name, 'ServerRelativeUrl': f'/sites/Docs/Shared Documents/{name}', 'LinkingUrl': '',
                'TimeCreated': '2026-01-01T00:00:00Z', 'TimeLastModified': '2026-01-01T00:00:00Z', 'UniqueId': name}

    @staticmethod
    def _json(url, data):
        return _response(url, headers={'Content-Type': 'application/json;odata=verbose'},
                         body=json.dumps({'d': data}).encode())


def _serve_rest(monkeypatch, files, rows=()):
    served = Sharepoint(files, list(rows))
    monkeypatch.setattr(requests.Session, 'get', lambda session, url, **kwargs: served.get(url, **kwargs))
    monkeypatch.setattr(requests.Session, 'post', lambda session, url, **kwargs: served.post(url, **kwargs))
    return served


def test_no_second_listing_is_started_when_the_time_of_its_part_has_passed(site, monkeypatch):
    monkeypatch.setattr(SharepointAuthorizationHelper, 'generate_token_and_site_id',
                        lambda self, site_url: ('graph-tok', 'site'))
    rest = _serve_rest(monkeypatch, {'b.url': _shortcut(JIRA)})
    site.files = {'a.docx': b''}
    site.seconds = {'/children': 101}

    result = _links(_rest('app'), folder_name='Team Docs')

    assert result['errors'] == [{'part': 'url_files', 'reason': 'too_slow'}]
    assert not any('basetemplate eq 101' in url for url in rest.urls)


def test_the_three_kinds_are_read_with_app_credentials(site, monkeypatch):
    monkeypatch.setattr(SharepointAuthorizationHelper, 'generate_token_and_site_id',
                        lambda self, site_url: ('graph-tok', 'site'))
    row = {'Id': 3, 'URL': {'__metadata': {'type': 'SP.FieldUrlValue'}, 'Url': WIKI, 'Description': 'w'}}
    files = {f'{number}.docx': b'' for number in range(501)}
    files['Jira.url'] = _shortcut(JIRA)
    _serve_rest(monkeypatch, files, [row])
    site.pages = [('Home', [_quick_links(PAGE)])]

    result = _links(_rest('app'))

    assert result == {'links': [
        _link(WIKI, 'link_item', 'Team links', f'{ROW_FORM}3'),
        _link(JIRA, 'url_file', 'Jira.url', 'https://example.sharepoint.com/sites/Docs/Shared%20Documents/Jira.url'),
        _link(PAGE, 'site_page', 'Home', site.page_url(0)),
    ], 'errors': [], 'truncated': []}


def test_a_rest_listing_cut_before_the_name_filter_is_reported(site, monkeypatch):
    monkeypatch.setattr(api_wrapper, 'DEFAULT_LIMIT_FILES', 3)
    _serve_rest(monkeypatch, {'a.url': _shortcut(JIRA), 'b.docx': b'', 'c.docx': b'', 'd.url': _shortcut(WIKI)})

    result = _links(_rest())

    assert _urls(result) == [JIRA]
    assert result['truncated'] == ['url_files']


def _url_files_outcome(result):
    return ([error for error in result['errors'] if error['part'] == 'url_files'],
            'url_files' in result['truncated'])


def _serve_rest_app(monkeypatch, files):
    monkeypatch.setattr(SharepointAuthorizationHelper, 'generate_token_and_site_id',
                        lambda self, site_url: ('graph-tok', 'site'))
    return _serve_rest(monkeypatch, files)


def test_a_rest_folder_that_could_not_be_read_is_an_error_of_the_part(site, monkeypatch):
    _serve_rest(monkeypatch, {'a.url': _shortcut(JIRA)}).closed_folder = True

    result = _links(_rest())

    assert _urls(result) == [JIRA]
    assert _url_files_outcome(result) == ([{'part': 'url_files', 'reason': 'failed'}], True)


@pytest.mark.parametrize('files, urls', [({'a.url': _shortcut(JIRA)}, [JIRA]), ({}, [])])
def test_a_listing_that_fell_back_to_rest_is_no_error_and_no_cut(site, monkeypatch, files, urls):
    _serve_rest_app(monkeypatch, files)
    site.refuse = {r'/sites/site/drives$': 404}

    result = _links(_rest('app'), folder_name='Team Docs')

    assert _urls(result) == urls
    assert _url_files_outcome(result) == ([], False)


@pytest.mark.parametrize('files, urls', [({'a.url': _shortcut(JIRA)}, [JIRA]), ({}, [])])
def test_a_folder_missed_by_a_replaced_listing_is_no_error(site, monkeypatch, files, urls):
    _serve_rest_app(monkeypatch, files)
    site.drives.append({'id': 'd2', 'name': 'Archive', 'webUrl': f'{SITE}/Archive'})
    site.refuse = {'/drives/d1/root': 404, '/drives/d2/root': ValueError('no listing')}

    result = _links(_rest('app'), folder_name='Team Docs')

    assert _urls(result) == urls
    assert _url_files_outcome(result) == ([], False)


def test_files_of_a_replaced_listing_do_not_count_towards_the_file_limit(site, monkeypatch):
    monkeypatch.setattr(api_wrapper, 'DEFAULT_LIMIT_FILES', 3)
    _serve_rest_app(monkeypatch, {'a.url': _shortcut(JIRA), 'b.docx': b''})
    site.files = {'a.docx': b'', 'b.docx': b''}
    site.drives.append({'id': 'd2', 'name': 'Archive', 'webUrl': f'{SITE}/Archive'})
    site.refuse = {'/drives/d2/root': ValueError('no listing')}

    result = _links(_rest('app'), folder_name='Team Docs')

    assert _urls(result) == [JIRA]
    assert _url_files_outcome(result) == ([], False)


NOT_HERE = ': the folder is not in this library'


@pytest.fixture(params=['graph', 'rest'])
def listing(request):
    return request.param


def _two_libraries(site, monkeypatch, listing, files):
    """The libraries Documents and Archive, listed by Graph or by REST, with `files` in Documents/Team Docs."""
    # Graph names a file under its folder, the REST fake names every file under the library
    folder = 'Team Docs/' if listing == 'graph' else ''
    rest = _serve_rest_app(monkeypatch, {f'{folder}{name}': content for name, content in files.items()})
    rest.libraries.append(('Archive', 'Archive'))
    site.files = {name: b'' for name in files}
    site.drives.append({'id': 'd2', 'name': 'Archive', 'webUrl': f'{SITE}/Archive'})
    if listing == 'rest':
        site.refuse[r'/sites/site/drives$'] = 404
    return rest


def _refuse_archive_folder(site, rest, listing, status=404):
    if listing == 'graph':
        site.refuse['/drives/d2/root:'] = status
    else:
        rest.refused['archive/team docs'] = status


@pytest.mark.parametrize('files, urls', [({'a.url': _shortcut(JIRA)}, [JIRA]), ({'note.docx': b''}, [])])
def test_a_folder_in_one_of_two_libraries_is_no_error(site, monkeypatch, listing, files, urls):
    _refuse_archive_folder(site, _two_libraries(site, monkeypatch, listing, files), listing)

    result = _links(_rest('app'), folder_name='Team Docs')

    assert _url_files_outcome(result) == ([], False)
    assert _urls(result) == urls


def test_a_folder_in_no_library_is_an_error_of_the_part(site, monkeypatch, listing):
    rest = _two_libraries(site, monkeypatch, listing, {})
    _refuse_archive_folder(site, rest, listing)
    if listing == 'graph':
        site.refuse['/drives/d1/root:'] = 404
    else:
        rest.refused['shared documents/team docs'] = 404

    result = _links(_rest('app'), folder_name='Team Docs')

    assert _url_files_outcome(result) == ([{'part': 'url_files', 'reason': 'failed'}], False)


def test_a_folder_refused_in_one_library_is_an_error_of_the_part(site, monkeypatch, listing):
    rest = _two_libraries(site, monkeypatch, listing, {'a.url': _shortcut(JIRA)})
    _refuse_archive_folder(site, rest, listing, 403)

    result = _links(_rest('app'), folder_name='Team Docs')

    assert _urls(result) == [JIRA]
    assert _url_files_outcome(result) == ([{'part': 'url_files', 'reason': 'failed'}], True)


def test_a_subfolder_that_is_not_found_is_an_error_of_the_part(site, monkeypatch, listing):
    rest = _two_libraries(site, monkeypatch, listing, {'a.url': _shortcut(JIRA)})
    _refuse_archive_folder(site, rest, listing)
    if listing == 'graph':
        site.folders = [{'id': 'c', 'name': 'Closed', 'folder': {}}]
        site.refuse['/Closed:/children'] = 404
    else:
        rest.closed_folder = True
        rest.refused['documents/closed'] = 404

    result = _links(_rest('app'), folder_name='Team Docs')

    assert _urls(result) == [JIRA]
    assert _url_files_outcome(result) == ([{'part': 'url_files', 'reason': 'failed'}], True)


def test_a_named_library_without_the_folder_is_an_error_of_the_part(site, monkeypatch):
    rest = _two_libraries(site, monkeypatch, 'rest', {'a.url': _shortcut(JIRA)})
    # A name can be the title of one library and the URL name of another, so two libraries are listed
    rest.libraries = [('Shared_x0020_Documents', 'Archive'), ('Archive', 'Old')]
    rest.refused['archive/team docs'] = 404

    result = _links(_rest('app'), folder_name='Team Docs', form_name='Archive')

    assert _urls(result) == [JIRA]
    assert _url_files_outcome(result) == ([{'part': 'url_files', 'reason': 'failed'}], True)


def test_other_callers_still_see_a_gap_for_a_library_without_the_folder(site, monkeypatch, listing):
    _refuse_archive_folder(site, _two_libraries(site, monkeypatch, listing, {}), listing)
    gaps = []

    _rest('app').get_files_list('Team Docs', 100, on_listing_gap=gaps.append)

    expected = {'graph': [f'a folder page could not be read{NOT_HERE}'],
                'rest': ['the listing fell back from Graph to REST', f'a folder could not be read{NOT_HERE}']}
    assert gaps == expected[listing]


def test_a_library_root_that_is_not_found_is_a_plain_gap(site, monkeypatch, listing):
    rest = _two_libraries(site, monkeypatch, listing, {})
    gaps = []

    if listing == 'graph':
        site.refuse['/drives/d2/root/children'] = 404
        _rest('app')._graph_helper().get_files_list(SITE, on_listing_gap=gaps.append)
    else:
        rest.refused['archive'] = 404
        _rest('app').get_files_list(limit_files=100, on_listing_gap=gaps.append)

    assert gaps == [{'graph': 'a folder page could not be read', 'rest': 'a folder could not be read'}[listing]]


def test_a_later_page_that_is_not_found_is_a_plain_gap(site, monkeypatch):
    _two_libraries(site, monkeypatch, 'graph', {})
    site.drives = site.drives[:1]
    site.next_page = f'{GRAPH}/next-page'
    site.refuse['/next-page'] = 404
    gaps = []

    _rest('app').get_files_list('Team Docs', 100, on_listing_gap=gaps.append)

    assert gaps == ['a folder page could not be read']


def test_site_pages_need_graph_access(site, monkeypatch):
    _serve_rest(monkeypatch, {'a.url': _shortcut(JIRA)})

    result = _links(_rest())

    assert _urls(result) == [JIRA]
    assert {'part': 'site_pages', 'reason': 'failed'} in result['errors']


def _no_graph_token(monkeypatch):
    def refuse(self, site_url):
        raise RuntimeError('no app secret')

    monkeypatch.setattr(SharepointAuthorizationHelper, 'generate_token_and_site_id', refuse)


PAGE_LINK_ONLY = [_link(PAGE, 'site_page', 'Home', f'{SITE}/SitePages/P0.aspx')]


@pytest.mark.parametrize('status', [401, 403])
def test_an_empty_link_list_read_by_graph_after_rest_refused_is_no_error(site, monkeypatch, status):
    _serve_rest_app(monkeypatch, {}).refused['/items'] = status
    site.lists = [('Team links', 'links', [])]
    site.pages = [('Home', [_quick_links(PAGE)])]

    result = _links(_rest('app'))

    assert result == {'links': PAGE_LINK_ONLY, 'errors': [], 'truncated': []}


@pytest.mark.parametrize('status', [401, 403])
def test_no_list_found_by_graph_after_rest_refused_is_no_error(site, monkeypatch, status):
    _serve_rest_app(monkeypatch, {}).lists_status = status
    site.pages = [('Home', [_quick_links(PAGE)])]

    result = _links(_rest('app'))

    assert result == {'links': PAGE_LINK_ONLY, 'errors': [], 'truncated': []}


@pytest.mark.parametrize('refused, pattern', [('items', r'/lists/L0/items'), ('lists', r'/sites/site/lists$')])
def test_a_list_refused_by_rest_and_graph_is_an_error_of_the_part_only(site, monkeypatch, refused, pattern):
    rest = _serve_rest_app(monkeypatch, {})
    if refused == 'items':
        rest.refused['/items'] = 401
    else:
        rest.lists_status = 401
    site.lists = [('Team links', 'links', [_row(WIKI)])]
    site.pages = [('Home', [_quick_links(PAGE)])]
    site.refuse = {pattern: 403}

    result = _links(_rest('app'))

    assert result == {'links': PAGE_LINK_ONLY, 'errors': [{'part': 'link_lists', 'reason': 'failed'}],
                      'truncated': []}


@pytest.mark.parametrize('refused', ['items', 'lists', 'listing'])
def test_a_refused_sign_in_without_an_app_secret_ends_the_call(site, monkeypatch, refused):
    rest = _serve_rest(monkeypatch, {'a.url': _shortcut(JIRA)})
    _no_graph_token(monkeypatch)
    if refused == 'items':
        rest.refused['/items'] = 401
    elif refused == 'lists':
        rest.lists_status = 401
    else:
        rest.refused['basetemplate eq 101'] = 401

    with pytest.raises(ToolException, match='401'):
        _links(_rest())


def test_the_list_read_still_reports_an_empty_graph_answer_as_an_error(site, monkeypatch):
    _serve_rest_app(monkeypatch, {}).refused['/items'] = 401
    site.lists = [('Team links', 'links', [])]

    with pytest.raises(ToolException, match='List appears empty or inaccessible'):
        _rest('app').read_list('Team links')


def test_the_lists_read_still_reports_an_empty_graph_answer_as_an_error(site, monkeypatch):
    _serve_rest_app(monkeypatch, {}).lists_status = 401

    with pytest.raises(ToolException, match='No lists found or inaccessible'):
        _rest('app').get_lists()


def test_a_listing_refused_by_rest_and_graph_is_an_error_of_the_part_only(site, monkeypatch):
    _serve_rest_app(monkeypatch, {}).refused['basetemplate eq 101'] = 401
    site.pages = [('Home', [_quick_links(PAGE)])]
    site.refuse = {r'/sites/site/drives$': 403}

    result = _links(_rest('app'))

    assert result == {'links': PAGE_LINK_ONLY, 'errors': [{'part': 'url_files', 'reason': 'failed'}],
                      'truncated': []}


_LIST_TOOLS = [
    ('get_lists', r'/sites/site/lists$', lambda backend: backend.get_lists()),
    ('read_list', r'/lists/L0/items', lambda backend: backend.read_list('Team links')),
    ('get_files_list', r'/sites/site/drives$', lambda backend: backend.get_files_list()),
]


def _refuse_on_rest(rest):
    rest.lists_status = 401
    rest.refused.update({'/items': 401, 'basetemplate eq 101': 401})


@pytest.mark.parametrize('tool, pattern, call', _LIST_TOOLS, ids=[case[0] for case in _LIST_TOOLS])
def test_a_graph_timeout_after_rest_refused_is_classified_by_the_graph_failure(site, monkeypatch, tool, pattern, call):
    _refuse_on_rest(_serve_rest_app(monkeypatch, {}))
    monkeypatch.setattr(time, 'sleep', lambda seconds: None)  # a listing request is sent again after a timeout
    site.lists = [('Team links', 'links', [_row(WIKI)])]
    site.refuse = {pattern: requests.ReadTimeout('no answer')}

    with pytest.raises(ToolException) as raised:
        call(_rest('app'))

    assert classify_tool_error(raised.value) is ToolErrorClass.INFRASTRUCTURE
    assert not credential_rejected(raised.value)


@pytest.mark.parametrize('tool, pattern, call', _LIST_TOOLS, ids=[case[0] for case in _LIST_TOOLS])
def test_a_rest_401_without_an_app_secret_is_a_rejected_credential(site, monkeypatch, tool, pattern, call):
    _refuse_on_rest(_serve_rest(monkeypatch, {}))
    _no_graph_token(monkeypatch)

    with pytest.raises(ToolException) as raised:
        call(_rest())

    assert credential_rejected(raised.value)


def test_a_listing_that_fell_back_to_graph_reports_the_files_it_skipped(site, monkeypatch):
    _serve_rest_app(monkeypatch, {}).refused['basetemplate eq 101'] = 500
    site.files = {'note.docx': b'', 'a.url': _shortcut(JIRA)}
    skipped = []

    files = _rest('app').get_files_list(limit_files=100, include_extensions=['.url'], on_file_skipped=skipped.append)

    assert [file['Name'] for file in files] == ['a.url']
    assert skipped == ['note.docx']


def _rest_refuses_lists_and_items(monkeypatch):
    rest = _serve_rest_app(monkeypatch, {})
    rest.lists_status = 403
    rest.refused['/items'] = 403
    return _rest('app')


@pytest.fixture(params=['delegated', 'app'])
def list_backend(request, site, monkeypatch):
    return None if request.param == 'delegated' else _rest_refuses_lists_and_items(monkeypatch)


def test_link_lists_and_rows_on_later_pages_are_read(site, list_backend):
    site.lists = [('Tasks', 'genericList', []), ('Docs', 'documentLibrary', []),
                  ('Team links', 'links', [_row(WIKI, 1), _row(JIRA, 2), _row(PAGE, 3)])]
    site.page_size = 1

    result = _links(list_backend)

    assert _urls(result) == [WIKI, JIRA, PAGE]
    assert not any(error['part'] == 'link_lists' for error in result['errors'])


@pytest.mark.parametrize('pattern', [r'/sites/site/lists\?skip=', r'/lists/L1/items\?skip='])
def test_a_failed_next_page_of_a_list_read_is_an_error_of_the_part(site, list_backend, pattern):
    site.lists = [('Tasks', 'genericList', []), ('Team links', 'links', [_row(WIKI, 1), _row(JIRA, 2)])]
    site.page_size = 1
    site.refuse = {pattern: 500}

    result = _links(list_backend)

    assert _urls(result) == []
    assert {'part': 'link_lists', 'reason': 'failed'} in result['errors']


def _helper():
    return SharepointAuthorizationHelper(tenant='example', client_id='id', client_secret='secret', scope='',
                                         token_json='')


def test_the_app_credential_item_read_stops_at_the_limit(site, monkeypatch):
    _serve_rest_app(monkeypatch, {})
    site.lists = [('Big', 'links', [{'number': number} for number in range(7)])]
    site.page_size = 2

    rows = _helper().get_list_items(SITE, 'Big', 3)

    assert [row['number'] for row in rows] == [0, 1, 2]
    pages = [url for url in site.urls if '/items' in url]
    assert len(pages) == 2 and pages[0].endswith('$top=3')


def test_the_app_credential_item_read_asks_for_no_page_over_the_graph_maximum(site, monkeypatch):
    _serve_rest_app(monkeypatch, {})
    site.lists = [('Big', 'links', [])]

    assert _helper().get_list_items(SITE, 'Big', 5000) == []
    assert site.urls[-1].endswith('$top=999')


def test_every_request_of_the_app_credential_list_reads_has_a_time_limit(monkeypatch):
    waits = []
    site_url = f'{GRAPH}/sites/example.sharepoint.com:/sites/Docs'

    def answer(url, body):
        return _response(url, body=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})

    def get(url, **kwargs):
        waits.append((url, kwargs.get('timeout')))
        if 'openid-configuration' in url:
            return answer(url, {'token_endpoint': 'https://login.example.com/token'})
        if url == site_url:
            return answer(url, {'id': 'site'})
        more = {} if 'skip=' in url else {'@odata.nextLink': f"{url.split('?')[0]}?skip=1"}
        if '/items' in url:
            return answer(url, {**more, 'value': [{'fields': {'a': 1}}]})
        if url.split('?')[0].endswith('/lists'):
            return answer(url, {**more, 'value': [{'id': 'L0', 'displayName': 'Team links', 'list': {}}]})
        # the realm request of the sign-in
        return _response(url, 401, headers={'WWW-Authenticate': 'Bearer realm="example"'})

    def post(url, **kwargs):
        waits.append((url, kwargs.get('timeout')))
        return answer(url, {'access_token': 'graph-tok'})

    monkeypatch.setattr(requests, 'get', get)
    monkeypatch.setattr(requests, 'post', post)

    _helper().get_lists(SITE)
    _helper().get_list_items(SITE, 'Team links', 10)

    assert [url for url, wait in waits if not wait] == []
    assert sum(url.endswith('/token') for url, _ in waits) == 2
    later = [url.split('?')[0] for url, _ in waits if 'skip=1' in url]
    assert any(url.endswith('/lists') for url in later) and any(url.endswith('/items') for url in later)


def _two_drives_with_the_folder(site, refused):
    site.files = {'a.url': _shortcut(JIRA)}
    site.drives.append({'id': 'd2', 'name': 'Archive', 'webUrl': f'{SITE}/Archive'})
    site.refuse = {rf'/drives/{drive}/root:/Team%20Docs$': status for drive, status in refused.items()}


@pytest.mark.parametrize('status', [429, 500, 503])
def test_a_library_that_cannot_be_probed_for_the_folder_is_an_error_of_the_part(site, status):
    _two_drives_with_the_folder(site, {'d2': status})

    result = _links(folder_name='Team Docs')

    assert _urls(result) == [JIRA]
    assert _url_files_outcome(result) == ([{'part': 'url_files', 'reason': 'failed'}], True)


def test_no_library_that_can_be_probed_is_an_error_of_the_part(site):
    _two_drives_with_the_folder(site, {'d1': 429, 'd2': 429})

    result = _links(folder_name='Team Docs')

    assert _url_files_outcome(result)[0] == [{'part': 'url_files', 'reason': 'failed'}]


@pytest.mark.parametrize('status', [403, 404])
def test_a_library_without_the_folder_or_closed_to_the_probe_is_no_error(site, status):
    _two_drives_with_the_folder(site, {'d2': status})

    result = _links(folder_name='Team Docs')

    assert _urls(result) == [JIRA]
    assert _url_files_outcome(result) == ([], False)
