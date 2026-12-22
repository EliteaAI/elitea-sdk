"""#7924: "Sign in with GitLab" - the run gets the platform's access token; a 401 renews it through the platform.

Scenario context (measured 2026-12-21 on gitlab.com and GitLab CE 19.7): access tokens live 2 h and a refresh
revokes the old access token at once. Main keeps the refresh token; a run gets only an access token in
`tokens["<uuid>:<provider>"]`. A long run can see a 401: the client asks the platform for a fresh token and
replays the request once, on the GitLab host only. A real local HTTP server plays GitLab here, so the whole
python-gitlab -> requests session -> refresh hook path is exercised.
"""
import importlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from langchain_core.tools import ToolException

from elitea_sdk.configurations.gitlab import GitlabConfiguration
from elitea_sdk.tools.gitlab.auth import gitlab_client, with_injected_login
from elitea_sdk.tools.gitlab_org.api_wrapper import GitLabWorkspaceAPIWrapper

SIGNED_IN = {"oauth_app_id": "app", "configuration_uuid": "u-1", "url": "https://gitlab.com",
             "refresh_token": "never-in-a-run", "client_secret": "nope", "private_token": "old-pat"}


def test_schema_declares_the_gitlab_providers_and_the_sign_in_subsection():
    meta = GitlabConfiguration.model_json_schema()["metadata"]
    assert meta["oauth"]["providers"] == ["gitlab", "gitlab_self_managed"]
    assert meta["oauth"]["scopes"]["gitlab"]["default"] == ["api", "read_user"]
    names = [s["name"] for s in meta["sections"]["auth"]["subsections"]]
    assert names == ["GitLab private token", "Sign in with GitLab"]


def test_a_credential_needs_a_token_or_a_sign_in():
    GitlabConfiguration(url="https://gitlab.com", private_token="glpat")
    GitlabConfiguration(url="https://gitlab.com", oauth_app_id="app")
    with pytest.raises(ValueError, match="Sign in with GitLab"):
        GitlabConfiguration(url="https://gitlab.com")


def test_injected_token_replaces_the_pat_and_drops_login_secrets():
    config = with_injected_login(dict(SIGNED_IN), {"u-1:gitlab": {"access_token": "glo_fresh"}})
    assert config["oauth_token"] == "glo_fresh" and config["private_token"] is None
    assert "refresh_token" not in config and "client_secret" not in config


def test_not_signed_in_raises_a_clear_error():
    with pytest.raises(ToolException, match="Sign in with GitLab"):
        with_injected_login(dict(SIGNED_IN), {})


def test_pat_credentials_are_left_alone():
    pat = {"url": "https://gitlab.com", "private_token": "glpat"}
    assert with_injected_login(pat, {}) is pat


def test_check_connection_signed_in_without_a_token_says_sign_in():
    assert "Sign in with GitLab" in GitlabConfiguration.check_connection(
        {"oauth_app_id": "app", "url": "https://gitlab.com"})


class FakeGitLab(BaseHTTPRequestHandler):
    """Accepts only the token in `valid`; records each request's Authorization header."""
    valid, seen = "fresh", []

    def do_GET(self):
        auth = self.headers.get("Authorization", "")
        FakeGitLab.seen.append((self.path, auth, self.headers.get("PRIVATE-TOKEN")))
        ok = auth == f"Bearer {FakeGitLab.valid}" or self.headers.get("PRIVATE-TOKEN") == "glpat"
        body = {"id": 1, "username": "plageat"} if ok else {"message": "401 Unauthorized"}
        data = json.dumps(body).encode()
        self.send_response(200 if ok else 401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(autouse=True)
def real_gitlab(monkeypatch):
    # test_gitlab_org_repository_access.py swaps sys.modules['gitlab'] for a MagicMock at import time
    if not hasattr(sys.modules.get('gitlab'), '__file__'):
        for name in [n for n in sys.modules if n == 'gitlab' or n.startswith('gitlab.')]:
            monkeypatch.delitem(sys.modules, name)
        importlib.import_module('gitlab')


@pytest.fixture
def gitlab_url():
    FakeGitLab.valid, FakeGitLab.seen = "fresh", []
    server = HTTPServer(("127.0.0.1", 0), FakeGitLab)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def _platform(answer):
    asked = []
    return asked, SimpleNamespace(stored_login_refresher=lambda uuid, rejected: (asked.append((uuid, rejected)), answer)[1])


def test_an_expired_token_is_renewed_once_and_the_call_replayed(gitlab_url):
    asked, platform = _platform("fresh")
    client = gitlab_client(gitlab_url, None, "stale", elitea=platform, configuration_uuid="u-1")
    assert client.user.username == "plageat"
    assert asked == [("u-1", "stale")]
    assert [a for _, a, _ in FakeGitLab.seen] == ["Bearer stale", "Bearer fresh"]
    # Later calls keep the renewed token
    client.auth()
    assert FakeGitLab.seen[-1][1] == "Bearer fresh"


def test_a_failed_renewal_asks_to_sign_in_again(gitlab_url):
    _, platform = _platform(None)
    with pytest.raises(ToolException, match="sign in again"):
        gitlab_client(gitlab_url, None, "stale", elitea=platform, configuration_uuid="u-1")


def test_a_later_call_whose_renewal_fails_asks_to_sign_in_again(gitlab_url):
    # Sign-in works at start; the login is revoked mid-run, so a later 401 cannot be renewed
    answers = iter(["fresh", None])
    platform = SimpleNamespace(stored_login_refresher=lambda uuid, rejected: next(answers))
    client = gitlab_client(gitlab_url, None, "stale", elitea=platform, configuration_uuid="u-1")
    client.session.headers["Authorization"] = "Bearer stale"
    with pytest.raises(ToolException, match="sign in again"):
        client.auth()


def test_a_private_token_client_never_sends_a_bearer(gitlab_url):
    client = gitlab_client(gitlab_url, "glpat", None)
    assert client.user.username == "plageat"
    assert FakeGitLab.seen == [("/api/v4/user", "", "glpat")]


def test_the_org_toolkit_uses_the_signed_in_client(gitlab_url):
    _, platform = _platform("fresh")
    wrapper = GitLabWorkspaceAPIWrapper(url=gitlab_url, oauth_token="stale", configuration_uuid="u-1", elitea=platform)
    assert wrapper.client.user.username == "plageat"


class RateLimited(BaseHTTPRequestHandler):
    """gitlab.com answers rate-limited callers with 429 and Retry-After: 3600 (seen live 2026-12-21).

    `answers` is consumed per request; when it runs out the server answers 200 with a user.
    """
    answers = []

    def do_GET(self):
        retry_after = RateLimited.answers.pop(0) if RateLimited.answers else None
        data = b"" if retry_after else json.dumps({"id": 1, "username": "plageat"}).encode()
        self.send_response(429 if retry_after else 200)
        if retry_after:
            self.send_header("Retry-After", retry_after)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.mark.parametrize("pat,oauth", [("glpat", None), (None, "glo")])
def test_a_rate_limit_fails_fast_instead_of_sleeping_an_hour(pat, oauth):
    import time
    RateLimited.answers = ["3600"]
    server = HTTPServer(("127.0.0.1", 0), RateLimited)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    started = time.time()
    try:
        with pytest.raises(ToolException, match="rate limit"):
            gitlab_client(f"http://127.0.0.1:{server.server_port}", pat, oauth)
    finally:
        server.shutdown()
    assert time.time() - started < 5


def test_a_short_rate_limit_wait_is_kept_and_the_call_retried_once():
    # Review 2026-12-21: a PAT run used to survive a 429 with Retry-After: 1; it still must
    RateLimited.answers = ["1"]
    server = HTTPServer(("127.0.0.1", 0), RateLimited)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert gitlab_client(f"http://127.0.0.1:{server.server_port}", "glpat", None).user.username == "plageat"
        RateLimited.answers = ["1", "1"]
        with pytest.raises(ToolException, match="rate limit"):
            gitlab_client(f"http://127.0.0.1:{server.server_port}", "glpat", None)
    finally:
        server.shutdown()
