"""#7987: every toolkit wrapper keeps the client it built from its own settings.

The wrappers built their client in a classmethod validator and set it on the class, so the last
toolkit built replaced the client of every other one. Each case builds two wrappers with different
settings, with the client class mocked, and checks that each keeps its own client.
"""
import importlib
import pathlib
import re
from unittest.mock import MagicMock

import pytest

TOOLS = pathlib.Path(__file__).resolve().parents[2] / 'elitea_sdk' / 'tools'

# module, wrapper class, mocked client names in the module, settings A, settings B, client attrs
CASES = [
    ('testrail.api_wrapper', 'TestrailAPIWrapper', ['TestRailAPI'],
     dict(url='https://a.testrail.io', email='a@x', password='pa'),
     dict(url='https://b.testrail.io', email='b@x', password='pb'), ['_client']),
    ('rally.api_wrapper', 'RallyApiWrapper', ['Rally'],
     dict(server='a.rally.com', api_key='ka'), dict(server='b.rally.com', api_key='kb'), ['_client']),
    ('zephyr.api_wrapper', 'ZephyrV1ApiWrapper', ['Zephyr'],
     dict(base_url='https://a', username='u', password='pa'),
     dict(base_url='https://b', username='u', password='pb'), ['_client']),
    ('zephyr_enterprise.api_wrapper', 'ZephyrApiWrapper', ['ZephyrClient'],
     dict(base_url='https://a', token='ta'), dict(base_url='https://b', token='tb'), ['_client']),
    ('zephyr_essential.api_wrapper', 'ZephyrEssentialApiWrapper', ['ZephyrEssentialAPI'],
     dict(base_url='https://a', token='ta'), dict(base_url='https://b', token='tb'), ['_client']),
    ('zephyr_squad.api_wrapper', 'ZephyrSquadApiWrapper', ['ZephyrSquadCloud'],
     dict(account_id='a', access_key='ka', secret_key='sa'),
     dict(account_id='b', access_key='kb', secret_key='sb'), ['_client']),
    ('elastic.api_wrapper', 'ELITEAElasticApiWrapper', ['Elasticsearch'],
     dict(url='https://a:9200'), dict(url='https://b:9200'), ['_client']),
    ('google_places.api_wrapper', 'GooglePlacesAPIWrapper', ['googlemaps'],
     dict(api_key='ka'), dict(api_key='kb'), ['_client']),
    ('report_portal.api_wrapper', 'ReportPortalApiWrapper', ['RPClient'],
     dict(endpoint='https://a', api_key='ka', project='p'),
     dict(endpoint='https://b', api_key='kb', project='p'), ['_client']),
    ('figma.api_wrapper', 'FigmaApiWrapper', ['EliteAFigmaPy'],
     dict(token='ta'), dict(token='tb'), ['_client']),
    ('cloud.aws.api_wrapper', 'AWSToolConfig', ['boto3'],
     dict(region='eu-west-1', access_key_id='a', secret_access_key='sa'),
     dict(region='us-east-1', access_key_id='b', secret_access_key='sb'), ['_client']),
    ('cloud.azure.api_wrapper', 'AzureApiWrapper', ['ClientSecretCredential', 'ResourceManagementClient'],
     dict(subscription_id='sa', tenant_id='t', client_id='c', client_secret='x'),
     dict(subscription_id='sb', tenant_id='t', client_id='c', client_secret='y'), ['_client', '_credentials']),
    ('cloud.k8s.api_wrapper', 'KubernetesApiWrapper', ['client'],
     dict(url='https://a:6443', token='ta'), dict(url='https://b:6443', token='tb'), ['_client']),
    ('advanced_jira_mining.data_mining_wrapper', 'AdvancedJiraMiningWrapper', [],
     dict(jira_base_url='https://a.atlassian.net', confluence_base_url='https://a', model_type='m', jira_token='ta'),
     dict(jira_base_url='https://b.atlassian.net', confluence_base_url='https://b', model_type='m', jira_token='tb'),
     ['_client']),
    ('azure_ai.search.api_wrapper', 'AzureSearchApiWrapper', ['SearchClient', 'AzureKeyCredential'],
     dict(api_key='ka', endpoint='https://a', index_name='i'),
     dict(api_key='kb', endpoint='https://b', index_name='i'), ['_client']),
    ('code.sonar.api_wrapper', 'SonarApiWrapper', [],
     dict(url='https://a', sonar_token='ta', sonar_project_name='p'),
     dict(url='https://b', sonar_token='tb', sonar_project_name='p'), ['_client']),
    ('custom_open_api.api_wrapper', 'OpenApiWrapper', [],
     dict(spec='{}', api_key='ka'), dict(spec='{}', api_key='kb'), ['_client']),
]


def _new_mock(*_a, **_k):
    return MagicMock()


@pytest.mark.parametrize('module, cls_name, mocked, a, b, attrs', CASES, ids=[c[0].split('.')[0] + '.' + c[1] for c in CASES])
def test_two_wrappers_with_different_settings_keep_their_own_clients(monkeypatch, module, cls_name, mocked, a, b, attrs):
    mod = importlib.import_module(f'elitea_sdk.tools.{module}')
    for name in mocked:
        mock = MagicMock(side_effect=_new_mock)
        # module-style clients (boto3.client, googlemaps.Client, k8s client.CoreV1Api) return a new mock per call
        mock.client.side_effect = mock.Client.side_effect = mock.CoreV1Api.side_effect = _new_mock
        monkeypatch.setattr(mod, name, mock)
    if module.startswith('advanced_jira_mining'):
        import atlassian
        monkeypatch.setattr(atlassian, 'Jira', MagicMock(side_effect=_new_mock))
    wrapper_cls = getattr(mod, cls_name)

    if 'llm' in wrapper_cls.model_fields:
        a, b = {'llm': None, **a}, {'llm': None, **b}

    first = wrapper_cls(**a)
    second = wrapper_cls(**b)

    for attr in attrs:
        assert getattr(first, attr) is not None
        assert getattr(first, attr) is not getattr(second, attr), f'{cls_name}.{attr} is shared'


CLASS_LEVEL_CLIENT = re.compile(r'\bcls\._\w*(client|Client|credentials|llm)\w*\s*=')


def test_no_wrapper_sets_a_client_on_its_class():
    offenders = [f'{p.relative_to(TOOLS)}:{n}' for p in TOOLS.rglob('*.py')
                 for n, line in enumerate(p.read_text(errors='ignore').splitlines(), 1)
                 if CLASS_LEVEL_CLIENT.search(line)]
    assert not offenders, f'client set on the class, shared by every instance: {offenders}'
