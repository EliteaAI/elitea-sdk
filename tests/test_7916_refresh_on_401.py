"""#7916: a toolkit that gets a 401 asks the platform for a newer token once, then retries once.

The fetcher stands in for the run's `stored_login_refresher` (the worker -> Main RPC). Outside a platform run (local
CLI) there is no refresher and the 401 is returned as it is.
"""

import http.server
import logging
import threading

import pytest
import requests

from elitea_sdk.tools.utils.auth_refresh import (
    TokenHolder, install_session_refresh, platform_token_fetcher, refresh_on_401, token_fp,
)



@pytest.fixture
def server():
    """A local endpoint answering a scripted status per request and recording the Authorization headers."""
    state = {"statuses": [], "auth": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            if self.headers.get("Transfer-Encoding") == "chunked":
                while True:
                    size = int(self.rfile.readline().strip(), 16)
                    self.rfile.read(size + 2)
                    if not size:
                        break
            elif length:
                self.rfile.read(length)
            self.do_GET()

        def do_GET(self):  # noqa: N802
            state["auth"].append(self.headers.get("Authorization"))
            status = state["statuses"].pop(0) if state["statuses"] else 401
            body = b'{"name": "admin"}' if status == 200 else b"{}"
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_address[1]}/rest/api/2/myself"
    yield state
    httpd.shutdown()


class Resp:
    def __init__(self, status):
        self.status_code, self.closed = status, False

    def close(self):
        self.closed = True


class Fetch:
    def __init__(self, *tokens):
        self.tokens, self.asked = list(tokens), []

    def __call__(self, rejected):
        self.asked.append(rejected)
        return self.tokens.pop(0) if self.tokens else None


def test_a_401_is_retried_once_with_the_renewed_token():
    sent, fetch = [], Fetch("new")
    statuses = iter([401, 200])
    holder = TokenHolder("old")
    response = refresh_on_401(lambda t: sent.append(t) or Resp(next(statuses)), holder, fetch)
    assert response.status_code == 200 and sent == ["old", "new"] and holder.token == "new"
    assert fetch.asked == ["old"]


def test_a_second_401_is_not_retried_again():
    sent, fetch = [], Fetch("new", "newer")
    holder = TokenHolder("old")
    response = refresh_on_401(lambda t: sent.append(t) or Resp(401), holder, fetch)
    assert response.status_code == 401 and sent == ["old", "new"] and len(fetch.asked) == 1


@pytest.mark.parametrize("fetch", [None, Fetch(), Fetch("old"), lambda r: (_ for _ in ()).throw(RuntimeError())])
def test_without_a_newer_token_the_401_stays(fetch):
    sent = []
    response = refresh_on_401(lambda t: sent.append(t) or Resp(401), TokenHolder("old"), fetch)
    assert response.status_code == 401 and sent == ["old"]


def test_other_statuses_never_ask():
    fetch = Fetch("new")
    refresh_on_401(lambda t: Resp(403), TokenHolder("old"), fetch)
    assert fetch.asked == []


def test_no_refresher_outside_a_platform_run():
    assert platform_token_fetcher(object(), "uuid-j") is None

    class Client:
        stored_login_refresher = staticmethod(lambda uuid, rejected: f"{uuid}:{rejected}:new")

    assert platform_token_fetcher(Client(), None) is None
    assert platform_token_fetcher(Client(), "uuid-j")("old") == "uuid-j:old:new"


def test_a_session_toolkit_replays_the_request_with_the_new_bearer(server):
    server["statuses"] = [401, 200]
    session = requests.Session()
    session.headers["Authorization"] = "Bearer old"
    holder, fetch = TokenHolder("old"), Fetch("new")
    install_session_refresh(session, holder, fetch)
    response = session.get(server["url"], timeout=5)
    assert response.status_code == 200 and response.json() == {"name": "admin"}
    assert server["auth"] == ["Bearer old", "Bearer new"]
    assert session.headers["Authorization"] == "Bearer new"   # the next call starts with the new token


def test_a_session_replay_that_fails_again_is_not_looped(server):
    session = requests.Session()
    holder, fetch = TokenHolder("old"), Fetch("new", "newer", "newest")
    install_session_refresh(session, holder, fetch)
    assert session.get(server["url"], timeout=5).status_code == 401
    assert len(server["auth"]) == 2 and len(fetch.asked) == 1


def test_tokens_stay_out_of_reprs_and_logs(caplog):
    caplog.set_level(logging.DEBUG)
    holder = TokenHolder("secret-token-value")
    refresh_on_401(lambda t: Resp(401), holder, Fetch("renewed-token-value"))
    assert "secret-token-value" not in repr(holder) and "renewed" not in repr(holder)
    assert "token-value" not in caplog.text
    assert len(token_fp("x")) == 16 and token_fp("x") != "x"


def test_a_streamed_upload_body_is_not_replayed(server):
    """A generator body is spent after the first send: the 401 is returned, not a corrupt replay."""
    server["statuses"] = [401, 200]
    session, fetch = requests.Session(), Fetch("new")
    install_session_refresh(session, TokenHolder("old"), fetch)
    response = session.post(server["url"], data=(chunk for chunk in [b"a", b"b"]), timeout=5)
    assert response.status_code == 401 and fetch.asked == [] and len(server["auth"]) == 1
