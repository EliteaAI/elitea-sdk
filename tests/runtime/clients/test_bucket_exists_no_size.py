"""bucket_exists only compares names, so it asks the list endpoint to skip the per-bucket size walk."""
from types import SimpleNamespace

import pytest

from elitea_sdk.runtime.clients.client import EliteAClient
from elitea_sdk.runtime.clients.sandbox_client import SandboxClient


class _Resp:
    status_code = 200
    text = ''

    def json(self):
        return {'rows': [{'name': 'reports'}, {'name': 'alpha'}]}


@pytest.mark.parametrize('cls', [EliteAClient, SandboxClient])
def test_bucket_exists_requests_the_listing_without_sizes(cls):
    seen = {}

    def fake_request(method, url, **kwargs):
        seen.update(method=method, url=url, **kwargs)
        return _Resp()

    stub = SimpleNamespace(bucket_url='http://x/api/v2/artifacts/buckets/3', headers={}, _request=fake_request,
                           _process_requst=lambda r: r.json())

    assert cls.bucket_exists(stub, 'alpha') is True
    assert cls.bucket_exists(stub, 'missing') is False
    assert seen['params'] == {'with_size': 'false'}
