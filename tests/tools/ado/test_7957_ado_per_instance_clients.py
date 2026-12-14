"""#7957: two ADO Boards / Wiki toolkits for different organizations keep their own clients.

The clients used to be assigned on the class, so the last wrapper built replaced the clients of
every other one and requests went to the wrong organization.
"""
from unittest.mock import MagicMock, patch

import pytest

from elitea_sdk.tools.ado.wiki import ado_wrapper as wiki_module
from elitea_sdk.tools.ado.work_item import ado_wrapper as boards_module

ORG_A = "https://dev.azure.com/orga"
ORG_B = "https://dev.azure.com/orgb"


def _fake_connection(base_url, creds):
    """A Connection stand-in whose clients remember the organization they were made for."""
    def client(kind):
        return MagicMock(name=f"{kind}@{base_url}", base_url=base_url)

    factory = MagicMock()
    for attr in ("clients", "clients_v7_1"):
        clients = getattr(factory, attr)
        clients.get_work_item_tracking_client.side_effect = lambda: client("wit")
        clients.get_wiki_client.side_effect = lambda: client("wiki")
        clients.get_core_client.side_effect = lambda: client("core")
    factory.base_url = base_url
    factory.creds = creds
    return factory


def _build(module, org, token):
    with patch.object(module, "Connection", side_effect=_fake_connection) as connection:
        wrapper = module.AzureDevOpsApiWrapper(organization_url=org, project="P", token=token, llm=None)
    return wrapper, connection


CASES = [
    pytest.param(boards_module, ("_client", "_wiki_client", "_core_client"), id="boards"),
    pytest.param(wiki_module, ("_client", "_core_client"), id="wiki"),
]


@pytest.mark.parametrize("module, attrs", CASES)
def test_two_organizations_keep_their_own_clients(module, attrs):
    a, _ = _build(module, ORG_A, "token-a")
    b, _ = _build(module, ORG_B, "token-b")

    for attr in attrs:
        client_a, client_b = getattr(a, attr), getattr(b, attr)
        assert client_a is not client_b, attr
        assert client_a.base_url == ORG_A, attr
        assert client_b.base_url == ORG_B, attr
        # Nothing left on the class for the next instance to inherit or overwrite
        assert attr not in vars(module.AzureDevOpsApiWrapper) or not isinstance(
            vars(module.AzureDevOpsApiWrapper)[attr], MagicMock), attr


@pytest.mark.parametrize("module, attrs", CASES)
def test_connection_uses_the_plain_token(module, attrs):
    _, connection = _build(module, ORG_A + "/", "token-a")

    kwargs = connection.call_args.kwargs
    assert kwargs["base_url"] == ORG_A
    assert kwargs["creds"].password == "token-a"


@pytest.mark.parametrize("module, attrs", CASES)
@pytest.mark.parametrize("error, expected", [
    ("401 Unauthorized", "Authentication failed"),
    ("Token has expired", "expired or is invalid"),
    ("404 not found", "Organization or project not found"),
    ("boom", "Azure DevOps connection failed: boom"),
])
def test_connection_errors_keep_their_messages(module, attrs, error, expected):
    with patch.object(module, "Connection", side_effect=Exception(error)):
        with pytest.raises(ValueError, match=expected):
            module.AzureDevOpsApiWrapper(organization_url=ORG_A, project="P", token="t", llm=None)
