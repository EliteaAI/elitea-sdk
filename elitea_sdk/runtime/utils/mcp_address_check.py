"""Connects an MCP client to public addresses only (#8104)."""
import asyncio
import ipaddress
import socket
from typing import FrozenSet, Iterable, List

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

    def __init__(self, backend: httpcore.AsyncNetworkBackend, allowed: FrozenSet[str]):
        self._backend = backend
        self._allowed = allowed

    async def connect_tcp(self, host, port, **kwargs):
        if host.lower() in self._allowed:
            return await self._backend.connect_tcp(host, port, **kwargs)
        error = None
        for address in await _public_addresses(host):
            try:
                return await self._backend.connect_tcp(address, port, **kwargs)
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as failed:
                error = failed
        raise error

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

    async def check(request: httpx.Request) -> None:   # also covers a request that goes through a proxy
        if request.url.host.lower() not in allowed:
            try:
                await _public_addresses(request.url.host)
            except httpcore.ConnectError as error:
                raise httpx.ConnectError(str(error), request=request) from error

    client.event_hooks["request"].append(check)
    # Private httpx attributes: a change there raises here, and nothing is contacted
    pool = client._transport._pool  # pylint: disable=W0212
    pool._network_backend = _PinnedBackend(pool._network_backend, allowed)  # pylint: disable=W0212
    return client
