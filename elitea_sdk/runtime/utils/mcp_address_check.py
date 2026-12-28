"""Connects an MCP client to public addresses only (#8104)."""
import asyncio
import ipaddress
import socket
from typing import FrozenSet, Iterable, List, Optional

import httpcore
import httpx

from .mcp_oauth import McpEndpointError

NAT64 = ipaddress.ip_network('64:ff9b::/96')
PUBLIC_IPV6 = ipaddress.ip_network('2000::/3')


def is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address.split('%')[0])
    if ip.version == 6:
        embedded = ip.ipv4_mapped or (ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF) if ip in NAT64 else None)
        if embedded is None:
            return ip.is_global and ip in PUBLIC_IPV6 and not ip.sixtofour and not ip.teredo
        ip = embedded
    return ip.is_global and not ip.is_multicast


class _PinnedBackend(httpcore.AsyncNetworkBackend):
    """Connects to the address that was checked, so a name cannot resolve to another one in between."""

    def __init__(self, backend: httpcore.AsyncNetworkBackend, allowed: FrozenSet[str],
                 proxy: Optional[httpcore.AsyncHTTPProxy] = None):
        self._backend = backend
        self._allowed = allowed
        self._proxy = proxy

    async def connect_tcp(self, host, port, **kwargs):
        connect = self._backend.connect_tcp if self._proxy is None else self._connect_through_proxy
        if host.lower() in self._allowed:
            return await connect(host, port, **kwargs)
        error = None
        for address in await _public_addresses(host):
            try:
                return await connect(address, port, **kwargs)
            except (httpcore.ConnectError, httpcore.ConnectTimeout, httpcore.ProxyError) as failed:
                error = failed
        raise error

    async def _connect_through_proxy(self, address, port, timeout=None, **_kwargs):
        """A tunnel to the checked address: given the name, the proxy would look it up again."""
        url, target = self._proxy._proxy_url, f"[{address}]:{port}" if ":" in address else f"{address}:{port}"
        connection = httpcore.AsyncHTTPConnection(
            origin=url.origin, ssl_context=self._proxy._proxy_ssl_context, network_backend=self._backend)
        try:
            response = await connection.handle_async_request(httpcore.Request(
                method=b"CONNECT",
                url=httpcore.URL(scheme=url.scheme, host=url.host, port=url.port, target=target.encode()),
                headers=[(b"Host", target.encode()), *self._proxy._proxy_headers],
                extensions={"timeout": dict.fromkeys(("connect", "read", "write"), timeout)},
            ))
            if not 200 <= response.status < 300:
                raise httpcore.ProxyError(f"The proxy refused the connection ({response.status})")
        except BaseException:
            await connection.aclose()
            raise
        return response.extensions["network_stream"]

    async def sleep(self, seconds: float) -> None:
        await self._backend.sleep(seconds)


async def _public_addresses(host: str) -> List[str]:
    try:
        found = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as error:
        raise httpcore.ConnectError(f"Could not resolve {host}") from error
    addresses = list(dict.fromkeys(entry[4][0] for entry in found))
    if not addresses or not all(is_public_address(address) for address in addresses):
        raise McpEndpointError(
            f"The MCP server address {host} is internal, so it was not contacted. "
            "An administrator can add this host to the allowed internal MCP hosts."
        )
    return addresses


def connect_to_public_addresses_only(client: httpx.AsyncClient, internal_hosts: Iterable[str]) -> httpx.AsyncClient:
    """Refuse every host with a non-public address, on each redirect hop too, except `internal_hosts`."""
    allowed = frozenset(str(host).strip().lower() for host in internal_hosts)
    # Private attributes of httpx and httpcore: a change there raises here or on connect, and nothing is contacted
    # pylint: disable=protected-access
    pool = client._transport._pool
    pool._network_backend = _PinnedBackend(pool._network_backend, allowed)
    for transport in client._mounts.values():   # the proxies of the environment; None: a NO_PROXY entry
        if transport is None:
            continue
        proxy = transport._pool
        if not isinstance(proxy, httpcore.AsyncHTTPProxy):
            raise McpEndpointError("The address of an MCP server cannot be checked through a SOCKS proxy.")
        transport._pool = httpcore.AsyncConnectionPool(
            ssl_context=proxy._ssl_context, network_backend=_PinnedBackend(proxy._network_backend, allowed, proxy))
    return client
