"""Artifact files reach the chat as clickable Canvas references, never as raw content (elitea_issues#7590)."""
import json
from unittest.mock import MagicMock

import pytest

from elitea_sdk.runtime.tools.artifact_files import (
    ARTIFACT_FILES_PAYLOAD_TYPE,
    DEFAULT_LIMIT,
    CANVAS_EXTENSIONS,
    CANVAS_FILENAMES,
    MAX_CANVAS_BYTES,
    LIST_PAGE_SIZE,
    MAX_BUCKETS_SCANNED,
    MAX_PAGES_PER_BUCKET,
    MAX_LIMIT,
    ArtifactFilesTool,
    canvas_types,
)


def _file(key, size=100, modified='2026-01-01T00:00:00Z'):
    return {'key': key, 'size': size, 'lastModified': modified}


def _tool(buckets=None, listings=None, head=None):
    client = MagicMock()
    client.list_buckets.return_value = {'buckets': buckets if buckets is not None else ['docs']}
    client.list_artifacts_s3.side_effect = lambda bucket, prefix=None, delimiter=None, max_keys=None, continuation_token=None: (
        (listings or {}).get(bucket, {'contents': []}))
    client.head_artifact_s3.return_value = head if head is not None else {'exists': True, 'size': 10}
    return ArtifactFilesTool(elitea_client=client), client


_STUBBED_MODULES = []


@pytest.fixture(scope='module', autouse=True)
def _remove_stubbed_modules():
    """The stand-ins for missing third-party modules never outlive this file, so other tests see the real state."""
    import sys
    before = set(sys.modules)
    yield
    for name in [m for m in sys.modules if m not in before and (m in _STUBBED_MODULES or m.startswith('elitea_sdk'))]:
        sys.modules.pop(name, None)
    for name in _STUBBED_MODULES:
        sys.modules.pop(name, None)


def _import_real_client():
    """EliteAClient with only the third-party modules this environment lacks stubbed; its own S3 code stays real."""
    import importlib
    import sys
    from unittest.mock import MagicMock

    for _ in range(400):
        try:
            return importlib.import_module('elitea_sdk.runtime.clients.client').EliteAClient
        except ModuleNotFoundError as e:
            missing = e.name
            if not missing or missing.startswith('elitea_sdk'):
                raise
            for name in {missing.split('.')[0], missing}:
                if name not in sys.modules:
                    sys.modules[name] = MagicMock(name=name)
                    _STUBBED_MODULES.append(name)
            for name in [m for m in sys.modules if m.startswith('elitea_sdk.runtime.clients.client')]:
                sys.modules.pop(name, None)
    raise RuntimeError('could not import the SDK client')


def _real_client_tool(head_status=200, list_status=200):
    """A tool over the real SDK client code (not a mock of its results): only the HTTP layer is faked, so a
    response's status and body travel through head_artifact_s3 / list_artifacts_s3 / _handle_s3_error as in production."""
    import requests
    EliteAClient = _import_real_client()

    def response(status, body=None, headers=None):
        r = requests.Response()
        r.status_code = status
        r.headers.update(headers or {})
        r._content = json.dumps(body).encode() if body is not None else b''
        return r

    client = EliteAClient.__new__(EliteAClient)
    client.s3_url = 'http://platform/s3'
    client.project_id = 1
    client.headers = {}
    denied = {'error': {'code': 'AccessDenied', 'message': 'Access denied to this bucket'}}

    def request(method, url, **kwargs):
        if method == 'head':
            return response(head_status, headers={'Content-Length': '10'} if head_status < 400 else None)
        return response(list_status, denied if list_status >= 400 else {'contents': []})

    client._request = request
    return ArtifactFilesTool(elitea_client=client)


def _run(tool, **kwargs):
    return json.loads(tool._run(**kwargs))


class TestList:
    def test_returns_structured_refs_not_content(self):
        tool, _ = _tool(listings={'docs': {'contents': [_file('report.html', 2048)]}})
        result = _run(tool, mode='list')
        assert result['type'] == ARTIFACT_FILES_PAYLOAD_TYPE
        assert result['files'] == [{
            'bucket': 'docs', 'path': 'report.html', 'name': 'report.html', 'extension': 'html', 'size': 2048,
            'modified': '2026-01-01T00:00:00Z', 'canvas_compatible': True, 'download_only': False,
        }]

    def test_default_limit_and_truncation_counts(self):
        files = [_file(f'f{i}.md', modified=f'2026-01-{i + 1:02d}T00:00:00Z') for i in range(10)]
        tool, _ = _tool(listings={'docs': {'contents': files}})
        result = _run(tool)
        assert (result['shown'], result['total'], result['truncated']) == (DEFAULT_LIMIT, 10, True)
        assert result['files'][0]['name'] == 'f9.md'  # newest first

    def test_limit_is_capped_at_the_maximum(self):
        tool, _ = _tool(listings={'docs': {'contents': [_file(f'f{i}.md') for i in range(MAX_LIMIT + 5)]}})
        assert _run(tool, limit=1000)['shown'] == MAX_LIMIT
        assert _run(tool, limit=0)['shown'] == DEFAULT_LIMIT

    def test_the_platform_maximum_from_admin_configuration_is_the_cap(self):
        tool, client = _tool(listings={'docs': {'contents': [_file(f'f{i}.md') for i in range(30)]}})
        capped = ArtifactFilesTool(elitea_client=client, max_files=7)
        result = _run(capped, limit=1000)
        assert (result['shown'], result['total'], result['truncated']) == (7, 30, True)

    def test_a_maximum_above_the_default_lets_the_model_ask_for_more(self):
        _, client = _tool(listings={'docs': {'contents': [_file(f'f{i}.md') for i in range(30)]}})
        assert _run(ArtifactFilesTool(elitea_client=client, max_files=30), limit=25)['shown'] == 25

    def test_a_maximum_below_the_default_also_caps_the_default_limit(self):
        _, client = _tool(listings={'docs': {'contents': [_file(f'f{i}.md') for i in range(30)]}})
        assert _run(ArtifactFilesTool(elitea_client=client, max_files=2))['shown'] == 2

    def test_no_truncation_when_everything_fits(self):
        tool, _ = _tool(listings={'docs': {'contents': [_file('a.md'), _file('b.md')]}})
        assert _run(tool)['truncated'] is False

    def test_incompatible_files_are_marked_download_only_and_sorted_last(self):
        tool, _ = _tool(listings={'docs': {'contents': [
            _file('archive.zip', modified='2026-02-01T00:00:00Z'),
            _file('notes.txt', modified='2026-01-01T00:00:00Z'),
        ]}})
        files = _run(tool)['files']
        assert [f['name'] for f in files] == ['notes.txt', 'archive.zip']
        assert files[1]['download_only'] is True and files[1]['canvas_compatible'] is False
        assert 'unsupported_reason' in files[1]

    def test_oversized_file_is_download_only(self):
        tool, _ = _tool(listings={'docs': {'contents': [_file('big.json', MAX_CANVAS_BYTES + 1)]}})
        assert _run(tool)['files'][0]['download_only'] is True

    def test_folders_and_name_filter(self):
        tool, _ = _tool(listings={'docs': {'contents': [_file('dir/'), _file('Sales.csv'), _file('other.csv')]}})
        result = _run(tool, name_contains='sales')
        assert [f['name'] for f in result['files']] == ['Sales.csv']

    def test_searches_every_accessible_bucket(self):
        tool, client = _tool(buckets=['a', 'b'], listings={
            'a': {'contents': [_file('one.md')]}, 'b': {'contents': [_file('two.md')]}})
        result = _run(tool)
        assert {f['bucket'] for f in result['files']} == {'a', 'b'}
        assert client.list_artifacts_s3.call_count == 2

    def test_folder_is_passed_as_prefix_with_recursive_listing(self):
        tool, client = _tool(listings={'docs': {'contents': []}})
        _run(tool, bucket_name='docs', folder='reports')
        client.list_artifacts_s3.assert_called_once_with('docs', prefix='reports', delimiter=None,
                                                         max_keys=LIST_PAGE_SIZE, continuation_token=None)


class TestBucketListing:
    """A bucket listing that fails is reported, never shown as 'no files' (the real client's answers travel through)"""

    @pytest.mark.parametrize('status,code', [(403, 'permission_denied'), (401, 'permission_denied'), (500, 'list_failed')])
    def test_a_failed_bucket_listing_is_an_error_not_an_empty_list(self, status, code):
        tool, client = _tool()
        client.list_buckets.return_value = {'error': 'The buckets could not be listed', 'code': f'HTTP_{status}'}
        result = _run(tool)
        assert result['error_code'] == code and 'files' not in result

    def test_the_real_client_reports_a_refused_bucket_listing(self):
        import requests
        EliteAClient = _import_real_client()
        client = EliteAClient.__new__(EliteAClient)
        client.bucket_url = 'http://platform/buckets'
        client.headers = {}
        response = requests.Response()
        response.status_code = 403
        client._request = lambda *a, **k: response
        assert client.list_buckets() == {'error': 'The buckets could not be listed', 'code': 'HTTP_403'}

    def test_the_real_client_lists_bucket_names(self):
        import requests
        EliteAClient = _import_real_client()
        client = EliteAClient.__new__(EliteAClient)
        client.bucket_url = 'http://platform/buckets'
        client.headers = {}
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({'rows': [{'name': 'docs'}, {'name': ''}, {'name': 'logs'}]}).encode()
        client._request = lambda *a, **k: response
        assert client.list_buckets() == {'buckets': ['docs', 'logs']}


class TestLargeBuckets:
    """The listing is in key order, so the newest file or a name match can be beyond the first page"""

    @staticmethod
    def _paged(pages):
        calls = []

        def list_s3(bucket, prefix=None, delimiter=None, max_keys=None, continuation_token=None):
            calls.append(continuation_token)
            index = int(continuation_token or 0)
            return {'contents': pages[index], 'isTruncated': index + 1 < len(pages),
                    **({'nextContinuationToken': str(index + 1)} if index + 1 < len(pages) else {})}

        tool, client = _tool()
        client.list_artifacts_s3.side_effect = list_s3
        return tool, calls

    def test_the_newest_file_on_a_later_page_is_found(self):
        tool, calls = self._paged([[_file('a.md', modified='2026-01-01T00:00:00Z')],
                                   [_file('z_report.md', modified='2026-12-01T00:00:00Z')]])
        result = _run(tool, limit=1)
        assert result['files'][0]['name'] == 'z_report.md' and calls == [None, '1']

    def test_a_name_match_on_a_later_page_is_found(self):
        tool, _ = self._paged([[_file('a.md')], [_file('z_report.md')]])
        assert [f['name'] for f in _run(tool, name_contains='z_report')['files']] == ['z_report.md']

    def test_reading_stops_at_the_page_bound_and_says_the_list_is_partial(self):
        pages = [[_file(f'p{i}.md')] for i in range(MAX_PAGES_PER_BUCKET + 3)]
        tool, calls = self._paged(pages)
        result = _run(tool, limit=100)
        assert len(calls) == MAX_PAGES_PER_BUCKET
        assert result['listing_incomplete'] is True and result['truncated'] is True

    def test_a_complete_listing_is_not_partial(self):
        tool, _ = self._paged([[_file('a.md')], [_file('b.md')]])
        result = _run(tool, limit=100)
        assert result['listing_incomplete'] is False and result['truncated'] is False and result['total'] == 2

    def test_a_failing_later_page_keeps_the_files_already_read(self):
        tool, client = _tool()
        client.list_artifacts_s3.side_effect = [
            {'contents': [_file('a.md')], 'isTruncated': True, 'nextContinuationToken': '1'},
            {'error': 'S3 error', 'code': 'InternalError'},
        ]
        result = _run(tool, limit=100)
        assert [f['name'] for f in result['files']] == ['a.md'] and result['listing_incomplete'] is True

    def test_more_buckets_than_scanned_is_partial(self):
        buckets = [f'b{i}' for i in range(MAX_BUCKETS_SCANNED + 1)]
        tool, client = _tool(buckets=buckets)
        assert _run(tool)['listing_incomplete'] is True
        assert client.list_artifacts_s3.call_count == MAX_BUCKETS_SCANNED


class TestFileSize:
    @pytest.mark.parametrize('size,expected', [('5242880', 5242880), (' 12 ', 12), (None, 0), ('n/a', 0), (-5, 0)])
    def test_the_size_is_read_whatever_its_type(self, size, expected):
        tool, _ = _tool(listings={'docs': {'contents': [_file('data.json', size=size)]}})
        assert _run(tool)['files'][0]['size'] == expected

    def test_a_large_file_sent_as_a_string_is_not_canvas_compatible(self):
        tool, _ = _tool(listings={'docs': {'contents': [_file('big.json', size='5242880')]}})
        ref = _run(tool)['files'][0]
        assert ref['canvas_compatible'] is False and ref['download_only'] is True


class TestAccessControl:
    DENIED = {'error': "Permission denied for 'docs'", 'code': 'AccessDenied'}

    def test_denied_named_bucket_is_an_explicit_permission_error(self):
        tool, _ = _tool(listings={'docs': self.DENIED})
        result = _run(tool, bucket_name='docs')
        assert result['error_code'] == 'permission_denied' and 'permission' in result['error']
        assert 'files' not in result

    def test_denied_bucket_is_skipped_when_searching_all(self):
        tool, _ = _tool(buckets=['secret', 'open'], listings={
            'secret': self.DENIED, 'open': {'contents': [_file('ok.md')]}})
        assert [f['bucket'] for f in _run(tool)['files']] == ['open']

    def test_everything_denied_is_an_error_not_an_empty_list(self):
        tool, _ = _tool(buckets=['secret'], listings={'secret': self.DENIED})
        assert _run(tool)['error_code'] == 'permission_denied'

    def test_no_files_without_denial_is_an_empty_list(self):
        tool, _ = _tool(listings={'docs': {'contents': []}})
        result = _run(tool)
        assert result['files'] == [] and 'error' not in result

    def test_other_listing_error_on_named_bucket_is_reported(self):
        tool, _ = _tool(listings={'docs': {'error': "Bucket 'docs' does not exist", 'code': 'NoSuchBucket'}})
        assert _run(tool, bucket_name='docs')['error_code'] == 'NoSuchBucket'

    def test_open_denied(self):
        tool, _ = _tool(head={'error': "Permission denied for 'a.md'", 'code': 'AccessDenied'})
        assert _run(tool, mode='open', bucket_name='docs', filename='a.md')['error_code'] == 'permission_denied'

    @pytest.mark.parametrize('status', [401, 403])
    def test_open_denied_as_the_real_client_reports_a_head_response(self, status):
        # A HEAD response has no body to carry an S3 error code, so the client reports only the bare status
        tool = _real_client_tool(head_status=status)
        result = _run(tool, mode='open', bucket_name='docs', filename='secret/a.md')
        assert result['error_code'] == 'permission_denied'
        assert 'permission' in result['error'] and 'secret/a.md' in result['error']
        assert result['open_canvas'] is False

    def test_open_missing_as_the_real_client_reports_a_head_response(self):
        result = _run(_real_client_tool(head_status=404), mode='open', bucket_name='docs', filename='gone.md')
        assert result['error_code'] == 'not_found' and result['open_canvas'] is False

    def test_a_denied_open_still_returns_the_file_with_the_error_on_it(self):
        tool = _real_client_tool(head_status=403)
        result = _run(tool, mode='open', bucket_name='docs', filename='secret/a.md')
        assert [(f['bucket'], f['path'], f['download_only']) for f in result['files']] == [
            ('docs', 'secret/a.md', True)]
        assert result['files'][0]['error_code'] == 'permission_denied'
        assert 'permission' in result['files'][0]['error']

    def test_list_denied_as_the_real_client_reports_a_json_error(self):
        tool = _real_client_tool(list_status=403)
        result = _run(tool, bucket_name='docs')
        assert result['error_code'] == 'permission_denied' and 'files' not in result


class TestOpen:
    def test_open_compatible_file_asks_the_ui_to_open_canvas(self):
        tool, client = _tool(head={'exists': True, 'size': 50, 'lastModified': 'Mon'})
        result = _run(tool, mode='open', bucket_name='docs', filename='/reports/summary.html')
        assert result['open_canvas'] is True
        assert result['files'][0]['path'] == 'reports/summary.html'
        client.head_artifact_s3.assert_called_once_with('docs', 'reports/summary.html')

    def test_open_missing_file(self):
        tool, _ = _tool(head={'exists': False})
        result = _run(tool, mode='open', bucket_name='docs', filename='gone.md')
        assert result['error_code'] == 'not_found'
        assert result['files'][0]['error_code'] == 'not_found' and result['files'][0]['download_only'] is True

    def test_open_unsupported_file_does_not_open_canvas(self):
        tool, _ = _tool(head={'exists': True, 'size': 5})
        result = _run(tool, mode='open', bucket_name='docs', filename='data.zip')
        assert result['open_canvas'] is False and result['error_code'] == 'unsupported_type'
        assert result['files'][0]['download_only'] is True
        assert result['files'][0]['error_code'] == 'unsupported_type'
        assert result['files'][0]['error'] == result['error']

    @pytest.mark.parametrize('kwargs', [{'bucket_name': 'docs'}, {'filename': 'a.md'}, {}])
    def test_open_needs_bucket_and_filename(self, kwargs):
        tool, client = _tool()
        assert _run(tool, mode='open', **kwargs)['error_code'] == 'invalid_arguments'
        client.head_artifact_s3.assert_not_called()


class TestRobustness:
    def test_client_exception_becomes_a_readable_error(self):
        tool, client = _tool()
        client.list_buckets.side_effect = RuntimeError('boom')
        assert _run(tool)['error_code'] == 'list_failed'

    def test_the_exception_text_never_reaches_the_model(self):
        tool, client = _tool()
        client.list_buckets.side_effect = RuntimeError('GET https://platform.example/api?token=secret failed')
        result = tool._run(mode='list')
        assert 'platform.example' not in result and 'secret' not in result

    def test_the_async_run_does_not_block_the_event_loop(self):
        import asyncio
        import threading
        tool, client = _tool()
        threads = []
        client.list_buckets.side_effect = lambda: threads.append(threading.current_thread()) or {'buckets': []}
        asyncio.run(tool._arun(mode='list'))
        assert threads and threads[0] is not threading.main_thread()

    def test_without_a_client_the_tool_reports_unavailable(self):
        assert _run(ArtifactFilesTool(), mode='list')['error_code'] == 'unavailable'

    def test_tool_is_named_for_the_model(self):
        assert ArtifactFilesTool.model_fields['name'].default == 'open_artifact_files'


class TestCompatibleTypes:
    def test_the_list_returns_the_definition_of_compatible(self):
        tool, _ = _tool(listings={'docs': {'contents': [_file('a.md')]}})
        types = _run(tool)['canvas_types']
        assert types['max_bytes'] == 2 * 1024 * 1024
        assert {'html', 'md', 'json', 'py', 'png', 'docx'} <= set(types['extensions'])
        assert 'dockerfile' in types['filenames']
        assert types == canvas_types()

    @pytest.mark.parametrize('name', ['a.html', 'x.PY', 'logo.svg', 'Dockerfile', 'sub/Makefile', '.gitignore',
                                      'cfg.rdf', 'deploy.k8s', 'notes.adoc', 'data.avif'])
    def test_everything_the_canvas_can_open_is_compatible(self, name):
        tool, _ = _tool(listings={'docs': {'contents': [_file(name)]}})
        assert _run(tool)['files'][0]['canvas_compatible'] is True

    @pytest.mark.parametrize('name', ['a.zip', 'a.pdf', 'a.xlsx', 'movie.mp4', 'noext', 'trailingdot.'])
    def test_everything_else_is_download_only_with_a_reason(self, name):
        tool, _ = _tool(listings={'docs': {'contents': [_file(name)]}})
        ref = _run(tool)['files'][0]
        assert ref['canvas_compatible'] is False and ref['download_only'] is True and ref['unsupported_reason']

    def test_the_size_limit_is_what_the_canvas_can_preview(self):
        tool, _ = _tool(listings={'docs': {'contents': [
            _file('fits.md', size=MAX_CANVAS_BYTES), _file('big.md', size=MAX_CANVAS_BYTES + 1)]}})
        by_name = {f['name']: f for f in _run(tool)['files']}
        assert by_name['fits.md']['canvas_compatible'] is True
        assert by_name['big.md']['canvas_compatible'] is False and '2 MB' in by_name['big.md']['unsupported_reason']

    def test_a_large_docx_is_still_compatible_as_in_the_canvas(self):
        tool, _ = _tool(listings={'docs': {'contents': [_file('report.docx', size=MAX_CANVAS_BYTES * 5)]}})
        assert _run(tool)['files'][0]['canvas_compatible'] is True

    def test_the_list_is_in_step_with_the_ui(self):
        from pathlib import Path
        source = next(iter(Path(__file__).resolve().parents[4].glob('EliteaUI/src/utils/filePreview.js')), None)
        if source is None:
            pytest.skip('the EliteaUI repository is not checked out next to elitea-sdk')
        text = source.read_text()
        import re
        body = text[text.index('export const PREVIEWABLE_EXTENSIONS'):]
        body = body[:body.index('];')]
        ui_extensions = set(re.findall(r"^\s*'([^']+)',", body, re.M))
        special = text[text.index('const specialFiles = ['):]
        ui_filenames = set(re.findall(r"^\s*'([^']+)',", special[:special.index('];')], re.M))
        assert ui_extensions == set(CANVAS_EXTENSIONS)
        assert ui_filenames == set(CANVAS_FILENAMES)
