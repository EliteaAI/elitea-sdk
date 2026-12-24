"""#8104: with `internal_hosts` given, the MCP client reaches public addresses and the listed hosts only."""
import asyncio
import socket

import httpx
import pytest

from elitea_sdk.runtime.utils import mcp_address_check, mcp_oauth
from elitea_sdk.runtime.utils.mcp_address_check import connect_to_public_addresses_only, is_public_address
from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired, McpEndpointError
from elitea_sdk.runtime.utils.mcp_tools_discovery import discover_mcp_tools
from tests.runtime.utils.mcp_rig_server import RunningRig


@pytest.fixture(scope="module")
def rig():
    with RunningRig() as running:
        yield running


@pytest.fixture(autouse=True)
def direct_connections(monkeypatch, rig):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    rig.requests.clear()


@pytest.mark.parametrize("address, public", [
    ("8.8.8.8", True), ("2606:4700:4700::1111", True), ("::ffff:8.8.8.8", True), ("64:ff9b::808:808", True),
    ("127.0.0.1", False), ("10.1.2.3", False), ("172.18.0.5", False), ("192.168.1.1", False),
    ("169.254.169.254", False), ("100.64.0.1", False), ("0.0.0.0", False), ("224.0.0.1", False),
    ("::1", False), ("::", False), ("fd00::1", False), ("fe80::1%en0", False), ("::ffff:10.0.0.1", False),
    ("64:ff9b::a9fe:a9fe", False), ("2002:7f00:1::", False), ("::7f00:1", False), ("ff02::1", False),
])
def test_is_public_address(address, public):
    assert is_public_address(address) is public


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "2130706433", "0x7f.1", "[::1]"])
def test_an_internal_server_is_not_contacted(rig, host):
    port = rig.base_url.rsplit(":", 1)[1]
    with pytest.raises(McpEndpointError, match="is internal, so it was not contacted"):
        discover_mcp_tools(f"http://{host}:{port}/mcp/", internal_hosts=[])
    assert rig.requests == []


@pytest.mark.parametrize("path", ["/mcp/", "/events"])
def test_an_allowed_internal_host_is_used(rig, path):
    assert [tool["name"] for tool in discover_mcp_tools(rig.base_url + path, internal_hosts=[" 127.0.0.1"])] == ["echo"]


def test_without_the_argument_nothing_changes(rig):
    assert [tool["name"] for tool in discover_mcp_tools(f"{rig.base_url}/mcp/")] == ["echo"]


def test_a_sign_in_challenge_does_not_fetch_what_the_server_points_to(rig, monkeypatch):
    monkeypatch.setattr(mcp_oauth.requests, "get", lambda *a, **k: pytest.fail("metadata was fetched"))
    with pytest.raises(McpAuthorizationRequired):
        discover_mcp_tools(f"{rig.base_url}/big401/mcp", internal_hosts=["127.0.0.1"])
    assert {path for _, path in rig.requests} == {"/big401/mcp"}


def _client(internal_hosts):
    return connect_to_public_addresses_only(httpx.AsyncClient(follow_redirects=True), internal_hosts)


def test_a_redirect_to_an_internal_host_is_refused(rig):
    async def run():
        async with _client(["127.0.0.1"]) as client:
            # /sso/mcp redirects to another port of 127.0.0.1; only the second hop is not allowed
            hops = []

            async def rename(response):
                hops.append(response.status_code)
                response.headers["location"] = response.headers["location"].replace("127.0.0.1", "localhost")
            client.event_hooks["response"].append(rename)
            with pytest.raises(McpEndpointError, match="localhost is internal"):
                await client.get(f"{rig.base_url}/sso/mcp")
            return hops
    assert asyncio.run(run()) == [302]


def test_a_name_is_looked_up_once_and_that_address_is_used(monkeypatch):
    answers, tried = iter(["8.8.8.8", "127.0.0.1"]), []

    async def getaddrinfo(self, host, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (next(answers), 0))]

    class Backend(mcp_address_check.httpcore.AsyncNetworkBackend):
        async def connect_tcp(self, host, port, **kwargs):
            tried.append(host)
            raise mcp_address_check.httpcore.ConnectError("stop here")

    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", getaddrinfo)

    async def run():
        async with _client([]) as client:
            client._transport._pool._network_backend._backend = Backend()
            with pytest.raises(httpx.ConnectError, match="stop here"):
                await client.get("http://rebind.example.com/mcp")
    asyncio.run(run())
    assert tried == ["8.8.8.8"] and next(answers) == "127.0.0.1"


def test_the_connection_goes_to_the_checked_address_and_tries_the_next_one():
    tried = []

    class Backend(mcp_address_check.httpcore.AsyncNetworkBackend):
        async def connect_tcp(self, host, port, **kwargs):
            tried.append(host)
            if len(tried) == 1:
                raise mcp_address_check.httpcore.ConnectError("down")
            return "stream"

    async def addresses(host):
        return ["8.8.8.8", "8.8.4.4"]

    async def run():
        backend = mcp_address_check._PinnedBackend(Backend(), frozenset())
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(mcp_address_check, "_public_addresses", addresses)
            return await backend.connect_tcp("mcp.example.com", 443)
    assert asyncio.run(run()) == "stream"
    assert tried == ["8.8.8.8", "8.8.4.4"]


def test_an_unknown_host_fails_as_a_connection_error():
    async def run():
        async with _client([]) as client:
            await client.get("http://no-such-host.invalid/mcp")
    with pytest.raises(httpx.ConnectError, match="Could not resolve"):
        asyncio.run(run())


class Proxy:
    """An HTTP proxy that notes the tunnels asked for; every tunnel leads to the rig."""

    def __init__(self, rig, status=b"200 OK"):
        self.targets, self.headers, self.port, self.status = [], [], int(rig.base_url.rsplit(":", 1)[1]), status

    async def __aenter__(self):
        self.server = await asyncio.start_server(self.serve, "127.0.0.1", 0)
        self.url = f"http://user:pass@127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *exc):
        self.server.close()

    async def serve(self, reader, writer):
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        self.targets.append(" ".join(head.split()[:2]))
        self.headers.append(head.lower())
        writer.write(b"HTTP/1.1 " + self.status + b"\r\n\r\n")
        if not self.status.startswith(b"200"):
            return writer.close()
        onward, back = await asyncio.open_connection("127.0.0.1", self.port)

        async def pipe(source, sink):
            while data := await source.read(65536):
                sink.write(data)
            sink.close()
        await asyncio.gather(pipe(reader, back), pipe(onward, writer))


def _through_proxy(rig, monkeypatch, url, internal_hosts=(), answers=("8.8.8.8",), status=b"200 OK"):
    async def run():
        async with Proxy(rig, status) as proxy:
            monkeypatch.setenv("HTTP_PROXY", proxy.url)
            async with _client(internal_hosts) as client:
                async def addresses(host):
                    return list(answers)
                if answers:
                    monkeypatch.setattr(mcp_address_check, "_public_addresses", addresses)
                try:
                    return (await client.get(url)).status_code, proxy
                except (McpEndpointError, httpx.ProxyError) as error:
                    return error, proxy
    return asyncio.run(run())


def test_a_proxy_gets_the_checked_address_and_its_own_login(rig, monkeypatch):
    status, proxy = _through_proxy(rig, monkeypatch, "http://mcp.example.com/html/mcp")
    assert (status, proxy.targets) == (200, ["CONNECT 8.8.8.8:80"])
    assert "proxy-authorization: basic dxnlcjpwyxnz" in proxy.headers[0]


def test_an_internal_name_does_not_reach_the_proxy(rig, monkeypatch):
    error, proxy = _through_proxy(rig, monkeypatch, "http://localhost/html/mcp", answers=())
    assert "is internal" in str(error) and proxy.targets == []


def test_an_allowed_internal_host_goes_to_the_proxy_by_name(rig, monkeypatch):
    status, proxy = _through_proxy(rig, monkeypatch, "http://mcp.corp:8080/html/mcp", ["mcp.corp"])
    assert (status, proxy.targets) == (200, ["CONNECT mcp.corp:8080"])


def test_a_proxy_that_refuses_is_said_after_every_address_was_tried(rig, monkeypatch):
    error, proxy = _through_proxy(rig, monkeypatch, "http://mcp.example.com/", answers=("8.8.8.8", "2606:4700::1"),
                                  status=b"403 Forbidden")
    assert "refused the connection (403)" in str(error)
    assert proxy.targets == ["CONNECT 8.8.8.8:80", "CONNECT [2606:4700::1]:80"]


def test_a_proxy_that_cannot_be_pinned_is_refused():
    client = httpx.AsyncClient(mounts={"all://": httpx.AsyncHTTPTransport()})
    with pytest.raises(McpEndpointError, match="SOCKS"):
        connect_to_public_addresses_only(client, [])
