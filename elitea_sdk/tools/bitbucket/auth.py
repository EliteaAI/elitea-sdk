"""Sessions of the Bitbucket clients: bounded rate-limit waits and the platform-held sign-in (#7925)."""
import time
from typing import Optional

import requests
from langchain_core.tools import ToolException

from ...runtime.utils.auth_refresh import RUNTIME_HIDDEN_LOGIN_FIELDS, injected_token, install_session_refresh, \
    platform_token_fetcher, same_origin

SIGN_IN_AGAIN = "Bitbucket: your sign-in was revoked or expired. Open the credential and sign in again."
NOT_SIGNED_IN = "Bitbucket: not signed in. Open the credential and use Sign in with Bitbucket."
MAX_RATE_LIMIT_WAIT = 10
RATE_LIMIT_WAITS = (1, 2, 4, 8, MAX_RATE_LIMIT_WAIT)


class RateLimitExceeded(ToolException):
    """Bitbucket still refuses after the bounded waits; an outer retry must not start them again."""


def with_injected_login(config, tokens):
    """Sign in with Bitbucket: the platform's access token replaces the username and password for this run."""
    if not isinstance(config, dict) or not config.get('oauth_app_id'):
        return config
    config = {k: v for k, v in config.items() if k not in RUNTIME_HIDDEN_LOGIN_FIELDS}
    access_token = injected_token(tokens, config.get('configuration_uuid'))
    if not access_token:
        raise ToolException(NOT_SIGNED_IN)
    config.update(username=None, password=None, oauth_token=access_token)
    return config


def token_rejected(response: requests.Response) -> bool:
    """A 401 for a dead token; Data Center also answers 401 to a known user who lacks permission."""
    return response.status_code == 401 and not response.headers.get('X-AUSERNAME')


def _retry_after(response: requests.Response) -> float:
    try:
        return float(response.headers.get('Retry-After') or 0)
    except ValueError:
        return 0


class BitbucketSession(requests.Session):
    """Repeats only the rate-limited request; the library would sleep any Retry-After, even an hour."""

    def send(self, request, **kwargs):
        for backoff in (*RATE_LIMIT_WAITS, None):
            response = super().send(request, **kwargs)
            if response.status_code != 429:
                return response
            asked = _retry_after(response)
            response.close()
            if backoff is None or asked > MAX_RATE_LIMIT_WAIT:
                break
            time.sleep(max(backoff, asked))
        raise RateLimitExceeded("Bitbucket API rate limit exceeded. Please wait a few minutes before trying again.")


def bitbucket_session(url: str, oauth_token: Optional[str] = None, elitea=None,
                      configuration_uuid: Optional[str] = None) -> requests.Session:
    """A session for one client; a signed-in one renews its token on a 401 and replays the call once."""
    session = BitbucketSession()
    if oauth_token:
        session.headers['Authorization'] = f'Bearer {oauth_token}'
        install_session_refresh(session, url, platform_token_fetcher(elitea, configuration_uuid),
                                rejected=token_rejected)

        def ask_to_sign_in(response, *args, **kwargs):
            # Reached with a 401 only when the token could not be renewed
            if token_rejected(response) and same_origin(response.request.url, url):
                raise ToolException(SIGN_IN_AGAIN)
            return response
        session.hooks['response'].append(ask_to_sign_in)
    return session
