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
                   set_token: Callable[[str], None], fetch: Optional[TokenFetcher]) -> requests.Response:
    """`send(token)`; on a 401 renew the token through the platform and send once more."""
    token = get_token()
    response = send(token)
    if response.status_code != 401:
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
