"""The short portal host reaches the real site, while the typed URL keeps its token and its sign-in prompt."""
from unittest.mock import MagicMock, patch

import pytest

from elitea_sdk.tools.sharepoint import SharepointToolkit
from elitea_sdk.tools.sharepoint.site_profiles import EPAM_POLICY

SHORT = "https://policy.epam.com"
CRED = {"client_id": "c", "client_secret": "s"}
OAUTH = {**CRED, "oauth_discovery_endpoint": "https://login.microsoftonline.com/tenant/v2.0"}


def build(credential=CRED, **toolkit):
    with patch("elitea_sdk.tools.sharepoint.SharepointApiWrapper") as cls:
        cls.return_value = MagicMock(site_url="x", get_available_tools=MagicMock(return_value=[]))
        SharepointToolkit.get_toolkit(selected_tools=[], sharepoint_configuration=credential, **toolkit)
    return cls.call_args.kwargs


@pytest.mark.parametrize("typed", [SHORT, f"{SHORT}/", SHORT.upper()])
def test_the_short_host_is_read_from_the_portal_site(typed):
    assert build(site_url=typed)["site_url"] == EPAM_POLICY.site_url


@pytest.mark.parametrize("typed", [f"{SHORT}/sites/other", "http://policy.epam.com", "https://policy.epam.com.evil.io"])
def test_any_other_url_stays_as_typed(typed):
    assert build(site_url=typed)["site_url"] == typed


def test_the_token_stored_under_the_typed_url_is_found():
    kwargs = build(OAUTH, site_url=SHORT, tokens={SHORT: {"access_token": "t"}})

    assert kwargs["token"] == "t" and kwargs["site_url"] == EPAM_POLICY.site_url


def test_the_token_stored_under_the_real_site_url_is_found_for_the_typed_short_host():
    real = EPAM_POLICY.site_url
    kwargs = build(OAUTH, site_url=SHORT, tokens={real: {"access_token": "t2"}})

    assert kwargs["token"] == "t2" and kwargs["site_url"] == real


def test_the_typed_url_token_wins_over_the_real_site_url_token():
    tokens = {SHORT: {"access_token": "typed"}, EPAM_POLICY.site_url: {"access_token": "real"}}

    assert build(OAUTH, site_url=SHORT, tokens=tokens)["token"] == "typed"


def test_the_sign_in_prompt_names_the_typed_url():
    with pytest.raises(Exception) as raised:
        build(OAUTH, site_url=SHORT, tokens={})

    assert f"SharePoint site {SHORT} requires" in str(raised.value)
