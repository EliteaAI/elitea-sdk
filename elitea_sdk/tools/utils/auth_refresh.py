"""Retry once with a platform-renewed token after a 401 (#7916); the toolkit never holds the refresh token."""

import hashlib
from typing import Callable, Optional

import requests

TokenFetcher = Callable[[str], Optional[str]]


def token_fp(token: Optional[str]) -> str:
    """Fingerprint of a token, as the platform compares it; never reversible."""
    return hashlib.sha256((token or "").encode()).hexdigest()[:16]


class TokenHolder:
    """The toolkit's current access token; updated in place when the platform renews it."""

    def __init__(self, token: Optional[str]):
        self.token = token

    def __repr__(self):
        return "TokenHolder(***)"


def platform_token_fetcher(client, configuration_uuid: Optional[str]) -> Optional[TokenFetcher]:
    """`fetch(rejected_token) -> new token | None` through the run's refresher; None outside a platform run."""
    refresher = getattr(client, "stored_login_refresher", None)
    if refresher is None or not configuration_uuid:
        return None
    return lambda rejected: refresher(configuration_uuid, rejected)


def renew(holder: TokenHolder, fetch: Optional[TokenFetcher]) -> bool:
    """Ask once for a token other than the rejected one; True when the holder now has it."""
    if fetch is None:
        return False
    try:
        fresh = fetch(holder.token)
    except Exception:  # pylint: disable=W0718
        return False
    if not fresh or fresh == holder.token:
        return False
    holder.token = fresh
    return True


def refresh_on_401(send: Callable[[str], requests.Response], holder: TokenHolder,
                   fetch: Optional[TokenFetcher]) -> requests.Response:
    """`send(token)`; on a 401 renew the token through the platform and send once more."""
    response = send(holder.token)
    if response.status_code != 401 or not renew(holder, fetch):
        return response
    response.close()
    return send(holder.token)


def install_session_refresh(session: requests.Session, holder: TokenHolder, fetch: Optional[TokenFetcher],
                            scheme: str = "Bearer") -> None:
    """For toolkits on a `requests.Session` (Atlassian, ...): a 401 renews the bearer and replays the request once."""
    if fetch is None:
        return

    def on_response(response, *args, **kwargs):
        request = response.request
        if response.status_code != 401 or getattr(request, "_elitea_refreshed", False):
            return response
        if request.body is not None and not isinstance(request.body, (bytes, str)):
            return response   # a streamed body is spent: it cannot be sent again
        if not renew(holder, fetch):
            return response
        session.headers["Authorization"] = f"{scheme} {holder.token}"
        retry = request.copy()
        retry.headers["Authorization"] = f"{scheme} {holder.token}"
        retry._elitea_refreshed = True  # pylint: disable=W0212
        if not kwargs.get("stream"):
            response.content  # pylint: disable=W0104  # drain, so the connection is reusable
        response.close()
        replay = {k: kwargs[k] for k in ("timeout", "verify", "cert", "proxies", "stream") if k in kwargs}
        return session.send(retry, **replay)

    session.hooks.setdefault("response", []).append(on_response)
