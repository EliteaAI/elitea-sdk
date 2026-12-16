"""#7494: the sign-in prompt of Outlook, Teams and SharePoint names the credential's project, so a chat sign-in is saved there."""
from unittest.mock import patch

import pytest

from elitea_sdk.configurations.outlook import OutlookConfiguration
from elitea_sdk.configurations.sharepoint import SharepointConfiguration
from elitea_sdk.configurations.teams import TeamsConfiguration

ENDPOINT = "https://login.microsoftonline.com/contoso"
DISCOVERY = {"authorization_endpoint": f"{ENDPOINT}/oauth2/v2.0/authorize",
             "token_endpoint": f"{ENDPOINT}/oauth2/v2.0/token"}
MODELS = [
    (TeamsConfiguration, ["Chat.Read"], {}),
    (OutlookConfiguration, ["Mail.Read"], {}),
    (SharepointConfiguration, ["Sites.Read.All"], {"site_url": "https://contoso.sharepoint.com/sites/qa"}),
]


def _metadata(model, scopes, extra, **ids):
    with patch("elitea_sdk.runtime.utils.mcp_oauth.fetch_oauth_authorization_server_metadata",
               return_value=DISCOVERY):
        error = model._build_mcp_authorization_required(
            message="sign in", oauth_discovery_endpoint=ENDPOINT, scopes=scopes, **extra, **ids)
    return error.resource_metadata


@pytest.mark.parametrize("model, scopes, extra", MODELS)
def test_prompt_names_credential_and_project(model, scopes, extra):
    meta = _metadata(model, scopes, extra, configuration_uuid="u-1", configuration_project_id=7)
    assert meta["configuration_uuid"] == "u-1"
    assert meta["configuration_project_id"] == 7


@pytest.mark.parametrize("model, scopes, extra", MODELS)
def test_prompt_without_project_stays_as_before(model, scopes, extra):
    meta = _metadata(model, scopes, extra, configuration_uuid="u-1")
    assert "configuration_project_id" not in meta
