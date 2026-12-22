"""#7925: "Sign in with Bitbucket" - the run gets the platform's access token; a dead one is renewed by the platform.

Scenario context (measured 2026-12-22 on Bitbucket Cloud and Data Center 9.4.21): access tokens live 2 h / 1 h and
refresh tokens rotate; on Data Center a refresh kills the old access token at once. Data Center answers 401 both to a
dead token and to a known user without permission; only the second answer names the user in X-AUSERNAME. A real local
HTTP server plays Bitbucket, so the whole atlassian-python-api -> requests session -> hooks path is exercised.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from langchain_core.tools import ToolException

from elitea_sdk.configurations.bitbucket import BitbucketConfiguration
from elitea_sdk.tools.bitbucket import cloud_api_wrapper, get_tools
from elitea_sdk.tools.bitbucket.api_wrapper import BitbucketAPIWrapper
from elitea_sdk.tools.bitbucket.auth import bitbucket_session, with_injected_login

SIGNED_IN = {"oauth_app_id": "app", "configuration_uuid": "u-1", "url": "https://api.bitbucket.org",
             "refresh_token": "never-in-a-run", "client_secret": "nope", "username": "old", "password": "old"}


class FakeBitbucket(BaseHTTPRequestHandler):
    """Accepts only `valid`; `script` holds (status, headers, delay) answers used before the normal ones."""
    valid, seen, script = "fresh", [], []

    def _answer(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        auth = self.headers.get("Authorization", "")
        FakeBitbucket.seen.append((self.command, self.path, auth))
        status, headers, delay = FakeBitbucket.script.pop(0) if FakeBitbucket.script else (200, {}, 0)
        time.sleep(delay)
        if status == 200 and auth.startswith("Bearer") and auth != f"Bearer {FakeBitbucket.valid}":
            status = 401
        body = {"values": [{"displayId": "main", "id": "c1"}], "isLastPage": True, "id": 7, "version": 4} if status == 200 \
            else {"errors": [{"message": f"error {status}"}]}
        data = json.dumps(body).encode()
        self.send_response(status)
        for name, value in {**headers, "Content-Type": "application/json", "Content-Length": len(data)}.items():
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_PUT = _answer

    def log_message(self, *args):
        pass


@pytest.fixture
def url():
    FakeBitbucket.valid, FakeBitbucket.seen, FakeBitbucket.script = "fresh", [], []
    server = HTTPServer(("127.0.0.1", 0), FakeBitbucket)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
def waits(monkeypatch):
    slept = []
    monkeypatch.setattr("elitea_sdk.tools.bitbucket.auth.time", SimpleNamespace(sleep=slept.append))
    monkeypatch.setattr("atlassian.rest_client.time", SimpleNamespace(sleep=slept.append))
    return slept


def _toolkit(url, answer="fresh", **kwargs):
    asked = []
    platform = SimpleNamespace(stored_login_refresher=lambda uuid, token: (asked.append((uuid, token)), answer)[1])
    auth = kwargs or {"oauth_token": "stale", "configuration_uuid": "u-1"}
    return asked, BitbucketAPIWrapper(url=url, project="P", repository="r", cloud=False, elitea=platform, llm=None, **auth)


def test_schema_declares_the_providers_and_the_sign_in_option():
    meta = BitbucketConfiguration.model_json_schema()["metadata"]
    assert meta["oauth"]["providers"] == ["bitbucket_cloud", "atlassian_dc"]
    assert meta["oauth"]["scopes"]["atlassian_dc"]["default"] == ["REPO_WRITE"]
    names = [s["name"] for s in meta["sections"]["auth"]["subsections"]]
    assert names == ["Username & Password", "Sign in with Bitbucket"]


def test_a_credential_needs_a_password_or_a_sign_in():
    BitbucketConfiguration(url="https://b.test", username="u", password="p")
    BitbucketConfiguration(url="https://b.test", oauth_app_id="app")
    for partial in ({}, {"username": "u"}, {"password": "p"}):
        with pytest.raises(ValueError, match="Sign in with Bitbucket"):
            BitbucketConfiguration(url="https://b.test", **partial)


def test_the_injected_token_replaces_the_password_and_drops_login_secrets():
    config = with_injected_login(dict(SIGNED_IN), {"u-1:bitbucket_cloud": {"access_token": "at"}})
    assert config["oauth_token"] == "at" and config["username"] is None and config["password"] is None
    assert "refresh_token" not in config and "client_secret" not in config
    with pytest.raises(ToolException, match="not signed in"):
        with_injected_login(dict(SIGNED_IN), {})
    password = {"url": "https://b.test", "username": "u", "password": "p"}
    assert with_injected_login(password, {}) is password


def test_a_run_builds_the_toolkit_from_the_payload_main_sends(url):
    # Live run 2026-12-22: the expanded credential carries username/password as None and the wrapper refused them
    config = {"url": url, "username": None, "password": None, "oauth_app_id": "app", "configuration_uuid": "u-1",
              "saved_login": True}
    tools = get_tools({"toolkit_name": "bb", "settings": {
        "project": "P", "repository": "r", "branch": "main", "selected_tools": ["list_branches_in_repo"],
        "bitbucket_configuration": config, "tokens": {"u-1:atlassian_dc": {"access_token": "fresh"}}}})
    assert "main" in tools[0].invoke({})
    assert {auth for _, _, auth in FakeBitbucket.seen} == {"Bearer fresh"}


def test_connection_check_uses_the_access_token(url):
    signed_in = {"oauth_app_id": "app", "url": url}
    assert "Not signed in" in BitbucketConfiguration.check_connection(signed_in)
    assert BitbucketConfiguration.check_connection({**signed_in, "access_token": "fresh"}) is None
    assert "sign in again" in BitbucketConfiguration.check_connection({**signed_in, "access_token": "dead"})


def test_a_dead_token_is_renewed_once_and_the_call_replayed(url):
    asked, toolkit = _toolkit(url)
    assert "main" in toolkit.list_branches_in_repo()
    assert asked == [("u-1", "stale")]
    assert [auth for _, _, auth in FakeBitbucket.seen] == ["Bearer stale", "Bearer fresh"]


def test_a_failed_renewal_asks_to_sign_in_again(url):
    _, toolkit = _toolkit(url, answer=None)
    with pytest.raises(ToolException, match="sign in again"):
        toolkit.list_branches_in_repo()


def test_a_missing_permission_neither_renews_the_login_nor_blames_it(url):
    asked, toolkit = _toolkit(url, oauth_token="fresh", configuration_uuid="u-1")
    FakeBitbucket.script = [(401, {"X-AUSERNAME": "jane"}, 0)]
    with pytest.raises(ToolException) as error:
        toolkit.list_branches_in_repo()
    assert asked == [] and "sign in again" not in str(error.value)


def test_a_password_toolkit_sends_basic_auth_and_never_renews(url):
    asked, toolkit = _toolkit(url, username="u", password="p")
    FakeBitbucket.script = [(401, {}, 0)]
    with pytest.raises(ToolException) as error:
        toolkit.list_branches_in_repo()
    assert asked == [] and "sign in" not in str(error.value)
    assert FakeBitbucket.seen[0][2].startswith("Basic ")


PASSWORD = {"username": "u", "password": "p"}


@pytest.mark.parametrize("auth", [PASSWORD, {"oauth_token": "fresh", "configuration_uuid": "u-1"}])
def test_an_hour_long_retry_after_fails_at_once(url, waits, auth):
    _, toolkit = _toolkit(url, **auth)
    FakeBitbucket.script = [(429, {"Retry-After": "3600"}, 0)]
    with pytest.raises(ToolException, match="rate limit"):
        toolkit._bitbucket.create_pull_request("{}")
    assert waits == [] and len(FakeBitbucket.seen) == 1


def test_a_short_rate_limit_repeats_only_the_refused_request(url, waits):
    # A file update reads the last commit, then writes: a refused write must not start again from the read
    _, toolkit = _toolkit(url, **PASSWORD)
    FakeBitbucket.script = [(200, {}, 0), (429, {"Retry-After": "3"}, 0)]
    toolkit._bitbucket._write_file("a.txt", "new", "main", "msg")
    assert [method for method, _, _ in FakeBitbucket.seen] == ["GET", "PUT", "PUT"]
    assert waits == [3]


def test_the_waits_grow_and_end(url, waits):
    # The 429 body has no "rate limit" wording: the status code decides (review 2026-12-22)
    _, toolkit = _toolkit(url, **PASSWORD)
    FakeBitbucket.script = [(429, {}, 0)] * 6
    with pytest.raises(ToolException, match="rate limit"):
        toolkit.list_branches_in_repo()
    assert waits == [1, 2, 4, 8, 10] and len(FakeBitbucket.seen) == 6


def test_a_rate_limited_existence_check_never_overwrites_the_file(url, waits):
    _, toolkit = _toolkit(url, **PASSWORD)
    FakeBitbucket.script = [(429, {"Retry-After": "3600"}, 0)]
    with pytest.raises(ToolException, match="rate limit"):
        toolkit.create_file("README.md", "new", "main")
    assert [method for method, _, _ in FakeBitbucket.seen] == ["GET"]


def test_a_rate_limit_while_opening_a_cloud_repository_is_survived(url, waits):
    # The repository lookup runs in the constructor, outside every retried method
    FakeBitbucket.script = [(429, {"Retry-After": "1"}, 0)]
    session = bitbucket_session(url)
    assert session.get(f"{url}/2.0/workspaces/w").status_code == 200
    with pytest.raises(ToolException) as error:  # the fake server has no Cloud links, so only the 429 matters here
        FakeBitbucket.script = [(429, {"Retry-After": "3600"}, 0)]
        cloud_api_wrapper.BitbucketCloudApi(url, "w", "r", "u", "p")
    assert "rate limit" in str(error.value) and waits == [1]


def test_the_wait_cap_does_not_cut_a_slow_request(url):
    # The 10 s limit is only for sleeping after a 429; a slow merge or PR call keeps the library's 75 s timeout
    _, toolkit = _toolkit(url, username="u", password="p")
    FakeBitbucket.script = [(200, {}, 12)]
    assert toolkit._bitbucket.create_pull_request("{}")["id"] == 7


@pytest.mark.parametrize("path,recursive,expected", [
    (None, True, ["README.md", "docs/sub/deep.txt", "docs/top.txt"]),
    (None, False, ["README.md"]),
    ("docs", True, ["docs/sub/deep.txt", "docs/top.txt"]),
    ("/docs/", False, ["docs/top.txt"]),
])
def test_data_center_files_are_listed_with_full_paths(url, monkeypatch, path, recursive, expected):
    # Data Center 9.4.21 answers with plain strings, relative to the requested folder
    _, toolkit = _toolkit(url, **PASSWORD)
    answers = {"": ["README.md", "docs/sub/deep.txt", "docs/top.txt"], "docs": ["sub/deep.txt", "top.txt"]}
    monkeypatch.setattr(toolkit._bitbucket.api_client, "get_file_list", lambda sub_folder, **kw: iter(answers[sub_folder]))
    assert toolkit._get_files(path, "main", recursive) == expected


def test_data_center_declines_the_current_version_then_comments(url):
    # Data Center answers 409 to a decline without the pull request's current version
    _, toolkit = _toolkit(url, **PASSWORD)
    toolkit.close_pull_request("7", message="bye")
    calls = [(method, path.split("/pull-requests/")[1]) for method, path, _ in FakeBitbucket.seen]
    assert calls == [("GET", "7"), ("POST", "7/decline?version=4"), ("POST", "7/comments")]
