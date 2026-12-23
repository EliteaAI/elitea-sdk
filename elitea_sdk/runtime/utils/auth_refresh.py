"""Retry once with a platform-renewed token after a 401 (#7916); the toolkit never holds the refresh token."""

import hashlib
from typing import Callable, Optional

import requests

TokenFetcher = Callable[[Optional[str]], Optional[str]]


def token_fp(token: Optional[str]) -> str:
    """Fingerprint of a token, as the platform compares it; never reversible."""
    return hashlib.sha256((token or "").encode()).hexdigest()[:16]


def platform_token_fetcher(client, configuration_uuid: Optional[str], **extra) -> Optional[TokenFetcher]:
    """`fetch(rejected_token) -> new token | None` through the run's refresher; None outside a platform run."""
    refresher = getattr(client, "stored_login_refresher", None)
    if refresher is None or not configuration_uuid:
        return None

    def fetch(rejected: Optional[str]) -> Optional[str]:
        try:
            return refresher(configuration_uuid, rejected, **extra)
        except Exception:  # pylint: disable=W0718  # a failed renewal keeps the 401
            return None
    return fetch


def renewed(token: Optional[str], fetch: Optional[TokenFetcher]) -> Optional[str]:
    """A token other than the rejected one, or None."""
    fresh = fetch(token) if fetch is not None else None
    return fresh if fresh and fresh != token else None


def refresh_on_401(send: Callable[[str], requests.Response], get_token: Callable[[], str],
                   set_token: Callable[[str], None], fetch: Optional[TokenFetcher],
                   rejected: Callable[[requests.Response], bool] = lambda r: r.status_code == 401) -> requests.Response:
    """`send(token)`; on a 401 renew the token through the platform and send once more.
    `rejected(response)` names a dead token for APIs that do not answer 401 (Figma, #7926)."""
    token = get_token()
    response = send(token)
    if not rejected(response):
        return response
    fresh = renewed(token, fetch)
    if fresh is None:
        return response
    set_token(fresh)
    response.close()
    return send(fresh)

# Login secrets a toolkit drops from its runtime settings (#7918): the platform refreshes, the run never does
RUNTIME_HIDDEN_LOGIN_FIELDS = ("refresh_token", "client_secret", "oauth_token_endpoint")


def drop_login_secrets(payload: dict, settings_key: str) -> None:
    """Remove the login secrets from a toolkit payload, including the nested credential settings."""
    nested = payload.get(settings_key)
    if isinstance(nested, dict):
        payload[settings_key] = {k: v for k, v in nested.items() if k not in RUNTIME_HIDDEN_LOGIN_FIELDS}
    for field in RUNTIME_HIDDEN_LOGIN_FIELDS:
        payload.pop(field, None)


def _origin(url: str) -> tuple:
    from urllib.parse import urlsplit
    parts = urlsplit(url or "")
    return parts.scheme.lower(), (parts.hostname or "").lower(), parts.port


def same_origin(url: str, api_base: str) -> bool:
    return _origin(url) == _origin(api_base)


def install_session_refresh(session: requests.Session, api_base: str, fetch: Optional[TokenFetcher],
                            allowed: Optional[Callable[[str], bool]] = None,
                            rejected: Optional[Callable[[requests.Response], bool]] = None) -> None:
    """A 401 from `api_base`'s origin renews the session's Bearer token and replays the request once (#7920).
    `allowed(url)` widens the hosts that get it (#7922); `rejected(response)` skips a "no permission" 401 (#7925)."""
    if fetch is None:
        return
    origin = _origin(api_base)
    if allowed is None:
        allowed = lambda url: _origin(url) == origin  # noqa: E731

    def on_response(response, *args, **kwargs):
        request = response.request
        if response.status_code != 401 or getattr(request, "_elitea_refreshed", False):
            return response
        if rejected is not None and not rejected(response):
            return response
        # Only the API host gets the renewed token: never a redirect target or another site
        if not allowed(request.url):
            return response
        if request.body is not None and not isinstance(request.body, (bytes, str)):
            return response  # a streamed body is spent and cannot be replayed
        current = (session.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
        fresh = renewed(current, fetch)
        if fresh is None:
            return response
        session.headers["Authorization"] = f"Bearer {fresh}"
        retry = request.copy()
        retry.headers["Authorization"] = f"Bearer {fresh}"
        retry._elitea_refreshed = True  # pylint: disable=W0212
        if not kwargs.get("stream"):
            response.content  # pylint: disable=W0104  # drain so the connection is reusable
        response.close()
        replay = {k: kwargs[k] for k in ("timeout", "verify", "cert", "proxies", "stream") if k in kwargs}
        return session.send(retry, **replay)

    session.hooks.setdefault("response", []).append(on_response)


def injected_token(tokens: Optional[dict], configuration_uuid: Optional[str]) -> Optional[str]:
    """The access token Main injected for this credential (key `<uuid>:<provider>`), or None."""
    if not tokens or not configuration_uuid:
        return None
    prefix = f"{configuration_uuid}:"
    for key, value in tokens.items():
        if isinstance(key, str) and key.startswith(prefix):
            token = value.get("access_token") if isinstance(value, dict) else value
            if token:
                return token
    return None
