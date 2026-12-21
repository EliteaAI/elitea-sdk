"""#7923: GitHub "Sign in with GitHub" - the platform's access token, a 401 renews it through the platform.

Scenario context: Main keeps the GitHub App user refresh token. A run gets only an access token in
`tokens["<uuid>:<provider>"]`. GitHub user tokens live 8 h, so a long run can see a 401; the toolkit then asks
the platform for a fresh token (never the refresh token) and replays the call once.
"""
from unittest.mock import MagicMock

import pytest
from github.GithubException import GithubException
from langchain_core.tools import ToolException

from elitea_sdk.configurations.github import GithubConfiguration
from elitea_sdk.tools.github import _with_injected_login
from elitea_sdk.tools.github.github_client import RenewingToken, install_github_refresh

SIGNED_IN = {"oauth_app_id": "app", "configuration_uuid": "u-1", "base_url": "https://api.github.com",
             "refresh_token": "never-in-a-run", "client_secret": "nope", "access_token": "stale-pat"}


def test_schema_declares_the_github_providers_and_the_sign_in_subsection():
    meta = GithubConfiguration.model_json_schema()["metadata"]
    assert meta["oauth"]["providers"] == ["github", "github_enterprise", "github_app", "github_enterprise_app"]
    # D12: OAuth Apps pick scopes with defaults; GitHub Apps take none
    assert set(meta["oauth"]["scopes"]) == {"github", "github_enterprise"}
    assert meta["oauth"]["scopes"]["github"]["default"] == ["repo", "read:org", "read:user"]
    names = [s["name"] for s in meta["sections"]["auth"]["subsections"]]
    assert names[-1] == "Sign in with GitHub" and "Token" in names


def test_injected_token_replaces_other_auth_and_drops_login_secrets():
    config = _with_injected_login({**SIGNED_IN, "username": "u", "password": "p"},
                                  {"u-1:github": {"access_token": "ghu_fresh"}})
    assert config["access_token"] == "ghu_fresh"
    assert config["username"] is None and config["password"] is None
    assert "refresh_token" not in config and "client_secret" not in config


def test_not_signed_in_raises_a_clear_error():
    with pytest.raises(ToolException, match="Sign in with GitHub"):
        _with_injected_login(dict(SIGNED_IN), {})


def test_token_credentials_are_left_alone():
    pat = {"access_token": "ghp_x", "base_url": "https://api.github.com"}
    assert _with_injected_login(pat, {}) is pat


def test_check_connection_signed_in_without_a_token_says_sign_in():
    assert "Sign in with GitHub" in GithubConfiguration.check_connection(
        {"oauth_app_id": "app", "base_url": "https://api.github.com"})


class FakeRequester:
    """Stands in for PyGithub's Requester: first call answers 401, later calls succeed."""

    def __init__(self, auth, failures=1):
        self.auth, self.failures, self.seen = auth, failures, []

    def requestJsonAndCheck(self, verb, url, **kwargs):
        self.seen.append(self.auth.token)
        if self.failures:
            self.failures -= 1
            raise GithubException(401, {"message": "Bad credentials"}, None)
        return {}, {"ok": True}

    requestMultipartAndCheck = requestBlobAndCheck = requestJsonAndCheck


def test_a_401_renews_the_token_and_replays_once():
    auth = RenewingToken("ghu_old")
    requester = FakeRequester(auth)
    fetch = MagicMock(return_value="ghu_new")
    install_github_refresh(requester, auth, fetch)
    assert requester.requestJsonAndCheck("GET", "/user") == ({}, {"ok": True})
    assert requester.seen == ["ghu_old", "ghu_new"]
    fetch.assert_called_once_with("ghu_old")


def test_a_failed_renewal_asks_the_user_to_sign_in_again():
    # D12: a GitHub OAuth App token never expires, so the platform has nothing to renew it with (revoked)
    auth = RenewingToken("gho_revoked")
    requester = FakeRequester(auth)
    install_github_refresh(requester, auth, MagicMock(return_value=None))
    with pytest.raises(ToolException, match="sign in again"):
        requester.requestJsonAndCheck("GET", "/user")
    assert requester.seen == ["gho_revoked"]


def test_a_second_401_after_renewal_is_raised_not_looped():
    auth = RenewingToken("ghu_old")
    requester = FakeRequester(auth, failures=2)
    install_github_refresh(requester, auth, MagicMock(return_value="ghu_new"))
    with pytest.raises(GithubException):
        requester.requestJsonAndCheck("GET", "/user")
    assert requester.seen == ["ghu_old", "ghu_new"]


def test_other_errors_never_renew():
    auth = RenewingToken("ghu_old")
    requester = FakeRequester(auth, failures=0)
    requester.requestJsonAndCheck = MagicMock(side_effect=GithubException(404, {}, None))
    fetch = MagicMock()
    install_github_refresh(requester, auth, fetch)
    with pytest.raises(GithubException):
        requester.requestJsonAndCheck("GET", "/repos/x")
    fetch.assert_not_called()


def test_signed_in_client_is_per_run_and_renews_real_requester(monkeypatch):
    from elitea_sdk.tools.github.github_client import GitHubClient
    from elitea_sdk.tools.github.schemas import GitHubAuthConfig, GitHubRepoConfig

    REPO = GitHubRepoConfig(active_branch="main", github_base_branch="main")
    refresher = MagicMock(return_value="ghu_new")
    elitea = MagicMock(stored_login_refresher=refresher)
    auth = GitHubAuthConfig(github_access_token="ghu_old", github_base_url="https://api.github.com",
                            configuration_uuid="u-1")
    client = GitHubClient(auth_config=auth, repo_config=REPO, elitea=elitea)
    requester = client.github_api._Github__requester
    assert isinstance(requester.auth, RenewingToken)
    other = GitHubClient(auth_config=auth, repo_config=REPO, elitea=elitea)
    assert other.github_api is not client.github_api  # never shared through the client registry
    assert requester.auth.renew(lambda rejected: "ghu_new") and client._get_access_token() == "ghu_new"
