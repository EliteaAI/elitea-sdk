"""#7926: "Sign in with Figma" - the run gets the platform's access token; a dead one is renewed by the platform.

Scenario context (probed 2026-12-22): Figma answers a dead token with 401 on /v1/me, but with 403 {"err": "Invalid
token"} on file endpoints; a missing permission is a 403 with another text. A refresh kills the user's previous token
of the same app, so parallel page loads must share one renewal. A local HTTP server plays Figma.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from langchain_core.tools import ToolException

from elitea_sdk.configurations.figma import FigmaConfiguration
from elitea_sdk.tools.figma import api_wrapper, figma_client, get_tools
from elitea_sdk.tools.figma.auth import FOLDERS_SCOPE_NEEDED, SIGN_IN_AGAIN, with_injected_login
from elitea_sdk.tools.figma.figma_client import EliteAFigmaPy

SIGNED_IN = {"oauth_app_id": "app", "configuration_uuid": "u-1", "refresh_token": "never-in-a-run",
             "client_secret": "nope", "token": None, "saved_login": True}


class FakeFigma(BaseHTTPRequestHandler):
    """Accepts only `valid`; `forbidden` answers a live token with a permission error."""
    valid, forbidden, seen, limits, stall = "fresh", False, [], [], 0

    def _answer(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        auth = self.headers.get("Authorization") or self.headers.get("X-Figma-Token")
        FakeFigma.seen.append((self.command, self.path, auth))
        time.sleep(FakeFigma.stall)
        limit = FakeFigma.limits.pop(0) if FakeFigma.limits else None
        if limit is not None:
            status, body = 429, {"status": 429, "err": "Rate limit exceeded"}
        elif auth not in (f"Bearer {FakeFigma.valid}", "pat"):
            status, body = 403, {"status": 403, "err": "Invalid token"}
        elif FakeFigma.forbidden:
            status, body = 403, {"status": 403, "err": "Invalid scope"}
        else:
            status, body = 200, {"nodes": {"1:2": {"document": {}}}, "id": "c1",
                            "projects": [{"id": "p", "name": "P"}], "folders": [{"id": "p", "name": "P"}], "files": []}
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        for name, value in (limit or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _answer

    def log_message(self, *args):
        pass


@pytest.fixture
def figma(monkeypatch):
    FakeFigma.valid, FakeFigma.forbidden, FakeFigma.seen = "fresh", False, []
    FakeFigma.limits, FakeFigma.stall = [], 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeFigma)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    original = EliteAFigmaPy.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.api_uri = f"http://127.0.0.1:{server.server_port}/v1/"
    monkeypatch.setattr(EliteAFigmaPy, "__init__", init)
    yield FakeFigma
    server.shutdown()


def _wrapper(answer="fresh", token="stale"):
    asked = []
    platform = SimpleNamespace(stored_login_refresher=lambda uuid, t: (asked.append((uuid, t)), answer)[1])
    return asked, api_wrapper.FigmaApiWrapper(oauth2=token, configuration_uuid="u-1", elitea=platform, llm=None)


def test_schema_offers_the_sign_in_and_keeps_folders_off():
    meta = FigmaConfiguration.model_json_schema()["metadata"]
    scopes = meta["oauth"]["scopes"]["figma"]
    assert "folders:read" in [o["value"] for o in scopes["checkbox_options"]]
    assert "folders:read" not in scopes["default"]
    assert [s["name"] for s in meta["sections"]["auth"]["subsections"]] == ["Token", "Sign in with Figma"]


def test_the_injected_token_replaces_the_personal_one_and_drops_login_secrets():
    config = with_injected_login({**SIGNED_IN, "token": "old"}, {"u-1:figma": {"access_token": "at"}})
    assert config["oauth2"] == "at" and config["token"] is None
    assert "refresh_token" not in config and "client_secret" not in config
    with pytest.raises(ToolException, match="not signed in"):
        with_injected_login(dict(SIGNED_IN), {})
    personal = {"token": "pat"}
    assert with_injected_login(personal, {}) is personal


@pytest.mark.parametrize("config,tokens,auth", [
    (SIGNED_IN, {"u-1:figma": {"access_token": "fresh"}}, "Bearer fresh"), ({"token": "pat"}, None, "pat")])
def test_a_run_builds_the_toolkit_from_the_payload_main_sends(figma, config, tokens, auth):
    tools = get_tools({"toolkit_name": "f", "settings": {
        "selected_tools": ["get_file_nodes"], "figma_configuration": dict(config), "tokens": tokens}})
    assert "1:2" in tools[0].invoke({"file_key": "K", "ids": "1:2"})
    assert [a for _, _, a in figma.seen] == [auth]


@pytest.mark.parametrize("auth,paths", [
    ({"oauth2": "fresh"}, ["/v2/teams/T/folders", "/v2/folders/P/files"]),
    ({"token": "pat"}, ["/v1/teams/T/projects", "/v1/projects/P/files"])])
def test_project_tools_use_the_endpoints_the_token_may_call(figma, auth, paths):
    # New Figma apps are offered folders:read only (2026-12-22), which does not open the v1 projects endpoints
    wrapper = api_wrapper.FigmaApiWrapper(llm=None, **auth)
    assert json.loads(wrapper.get_team_projects("T")) == {"projects": [{"id": "p", "name": "P"}]}
    assert json.loads(wrapper.get_project_files("P")) == {"files": []}
    assert [path for _, path, _ in figma.seen] == paths


def test_a_dead_token_is_renewed_once_and_the_call_replayed(figma):
    asked, wrapper = _wrapper()
    wrapper.post_file_comment("K", "hello")
    wrapper.get_file_nodes("K", "1:2")
    assert asked == [("u-1", "stale")]
    assert [a for _, _, a in figma.seen] == ["Bearer stale", "Bearer fresh", "Bearer fresh"]


def test_parallel_calls_never_report_the_renewed_token_as_rejected(figma):
    asked, wrapper = _wrapper()
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda _: wrapper._get_file_nodes("K", "1:2"), range(20)))
    # Main serves its cached token for a repeated "stale"; a rejected "fresh" would make it refresh again
    assert {token for _, token in asked} == {"stale"}


def test_a_failed_renewal_asks_to_sign_in_again(figma):
    _, wrapper = _wrapper(answer=None)
    with pytest.raises(ToolException, match="sign in again"):
        wrapper.get_file_nodes("K", "1:2")
    assert api_wrapper._handle_figma_error(ToolException(f"Error: {SIGN_IN_AGAIN}")) == SIGN_IN_AGAIN


def test_a_missing_permission_neither_renews_the_login_nor_blames_it(figma):
    asked, wrapper = _wrapper(token="fresh")
    figma.forbidden = True
    with pytest.raises(ToolException, match="Invalid scope"):
        wrapper.get_file_nodes("K", "1:2")
    assert asked == []


def test_a_missing_folders_scope_says_what_to_do(figma):
    asked, wrapper = _wrapper(token="fresh")
    figma.forbidden = True
    for call in (lambda: wrapper.get_team_projects("T"), lambda: wrapper.get_project_files("P")):
        with pytest.raises(ToolException) as error:
            call()
        assert FOLDERS_SCOPE_NEEDED in str(error.value)
    assert asked == []


@pytest.fixture
def waits(monkeypatch):
    slept = []
    monkeypatch.setattr(figma_client, "time", SimpleNamespace(sleep=slept.append, monotonic=time.monotonic))
    return slept


def test_a_short_rate_limit_wait_is_taken_once(figma, waits):
    figma.limits = [{"Retry-After": "7"}]
    assert "1:2" in api_wrapper.FigmaApiWrapper(token="pat", llm=None).get_file_nodes("K", "1:2")
    assert waits == [7] and len(figma.seen) == 2


@pytest.mark.parametrize("headers, says", [
    ({"Retry-After": "396749", "X-Figma-Upgrade-Link": "https://www.figma.com/pricing"},
     ["about 5 days", "seat", "https://www.figma.com/pricing"]),
    ({"Retry-After": "7200"}, ["about 2 hours"]), ({}, ["Try again later"])])
def test_a_long_rate_limit_stops_at_once_and_says_when(figma, waits, headers, says):
    # Forum reports (2025-2026): Retry-After of 4-5 days, also on paid plans
    figma.limits = [headers] * 5
    wrapper = api_wrapper.FigmaApiWrapper(token="pat", llm=None)
    with pytest.raises(ToolException) as error:
        wrapper.get_file_nodes("K", "1:2")
    assert all(text in str(error.value) for text in says)
    assert waits == [] and len(figma.seen) == 1


def test_page_and_image_loading_do_not_repeat_a_long_rate_limit(figma, waits):
    figma.limits = [{"Retry-After": "396749"}] * 9
    wrapper = api_wrapper.FigmaApiWrapper(token="pat", llm=None)
    with pytest.raises(ToolException, match="about 5 days"):
        wrapper._get_file_images_with_scale("K", ["1:2", "1:3"], 1.0)
    assert len(figma.seen) == 1
    with pytest.raises(ToolException, match="about 5 days"):
        wrapper.analyze_file("https://www.figma.com/design/KEY1/Name")


FRAME = {"id": "1:2", "name": "Hero", "type": "FRAME", "children": [],
         "absoluteBoundingBox": {"x": 0, "y": 0, "width": 100, "height": 100}}
PAGES = [{"id": f"{n}:1", "name": f"Page {n}", "type": "CANVAS", "children": [FRAME]} for n in (1, 2)]


def _limited_after(monkeypatch, allowed):
    """Figma answers the endpoints in `allowed`, then refuses for days (a budget used up in the middle of a tool)."""
    calls = []

    def request(method, url, **kwargs):
        calls.append(url)
        if not any(part in url for part in allowed):
            return SimpleNamespace(status_code=429, headers={"Retry-After": "396749"}, text="", close=lambda: None)
        body = {"name": "F", "document": {"children": PAGES}, "components": {}, "lastModified": "", "thumbnailUrl": "",
                "schemaVersion": 0, "styles": {}, "nodes": {p["id"]: {"document": p} for p in PAGES}}
        return SimpleNamespace(status_code=200, headers={}, text=json.dumps(body))
    monkeypatch.setattr(figma_client.requests, "request", request)
    return calls


@pytest.mark.parametrize("tool, allowed, max_calls", [
    ("get_file_structure_toon", ["geometry=depth"], 2), ("analyze_file", ["geometry=depth"], 2),
    ("analyze_file", ["geometry=depth", "/nodes"], 3)])
def test_a_limit_in_the_middle_of_a_tool_is_reported_not_hidden(monkeypatch, waits, tool, allowed, max_calls):
    # Without this the tool answered with empty pages or without images, and asked Figma again for every page
    calls = _limited_after(monkeypatch, allowed)
    wrapper = api_wrapper.FigmaApiWrapper(token="pat", llm=None)
    with pytest.raises(ToolException, match="about 5 days"):
        getattr(wrapper, tool)(url="https://www.figma.com/design/KEY1/Name")
    assert len(calls) <= max_calls


def test_a_limit_while_indexing_fails_the_file(monkeypatch, waits):
    _limited_after(monkeypatch, ["geometry=depth", "/nodes"])
    wrapper = api_wrapper.FigmaApiWrapper(token="pat", llm=None)
    document = api_wrapper.Document(page_content="", metadata={"id": "KEY1", "name": "F"})
    with pytest.raises(ToolException, match="about 5 days"):
        list(wrapper._process_document(document))


@pytest.mark.parametrize("auth", [{"token": "pat"}, {"oauth2": "fresh"}])
def test_a_stalled_request_ends_with_a_clear_error(figma, monkeypatch, auth):
    from elitea_sdk.tools.utils.retry import is_volume_error_retriable
    monkeypatch.setattr(figma_client, "REQUEST_TIMEOUT", (1, 0.2))
    figma.stall = 1
    with pytest.raises(ToolException, match="Figma API timeout") as error:
        api_wrapper.FigmaApiWrapper(llm=None, **auth)._get_file_nodes("K", "1:2")
    assert len(figma.seen) == 1  # an answer that never came is not asked for again: a comment could be posted twice
    assert is_volume_error_retriable(error.value)  # the page loader still splits a request that was too large


@pytest.mark.parametrize("stalls, answered", [(1, True), (2, False)])
def test_a_connection_that_stalls_while_opening_is_tried_once_more(monkeypatch, stalls, answered):
    # Measured 2026-12-22: about 1 in 10 TLS handshakes with api.figma.com stalls; no request was sent by then
    import socket
    monkeypatch.setattr(figma_client, "REQUEST_TIMEOUT", (0.3, 5))
    listener, seen = socket.create_server(("127.0.0.1", 0)), []

    def accept():
        while len(seen) < 2:
            seen.append(listener.accept()[0])   # never answers the TLS handshake
    threading.Thread(target=accept, daemon=True).start()
    original, calls = figma_client.requests.request, []

    def request(method, url, **kwargs):
        calls.append(method)
        if len(calls) > stalls:
            return SimpleNamespace(status_code=200, text='{"id": "c1"}')
        return original(method, f"https://127.0.0.1:{listener.getsockname()[1]}/", **kwargs)
    monkeypatch.setattr(figma_client.requests, "request", request)
    client = EliteAFigmaPy(token="pat")
    if answered:
        assert client.post_comment("K", "hello") == {"id": "c1"}
    else:
        with pytest.raises(ToolException, match="Figma API timeout"):
            client.post_comment("K", "hello")
    assert len(calls) == 2


def test_connection_check_uses_the_access_token(monkeypatch):
    sent = []

    def get(url, headers, timeout):
        sent.append(headers)
        return SimpleNamespace(status_code=200 if headers["Authorization"] == "Bearer fresh" else 401)
    monkeypatch.setattr("elitea_sdk.configurations.figma.requests.get", get)
    assert "Not signed in" in FigmaConfiguration.check_connection({"oauth_app_id": "app"})
    assert FigmaConfiguration.check_connection({"oauth_app_id": "app", "access_token": "fresh"}) is None
    assert "sign in again" in FigmaConfiguration.check_connection({"oauth_app_id": "app", "access_token": "dead"})
    assert len(sent) == 2
