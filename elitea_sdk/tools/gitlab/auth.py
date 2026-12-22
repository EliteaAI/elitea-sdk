"""GitLab client for a private token or a platform-held sign-in (#7924)."""
import time
from typing import Optional

from langchain_core.tools import ToolException

from ...runtime.utils.auth_refresh import RUNTIME_HIDDEN_LOGIN_FIELDS, injected_token, install_session_refresh, \
    platform_token_fetcher

SIGN_IN_AGAIN = "GitLab: your sign-in was revoked or expired. Open the credential and sign in again."
# python-gitlab sleeps the whole Retry-After on a 429 (gitlab.com sends 3600 s); only short waits are kept
REQUEST_TIMEOUT = 60
MAX_RATE_LIMIT_WAIT = 10


def _bound_rate_limit_waits(client, signed_in: bool = False) -> None:
    import gitlab
    original, seen = client.http_request, {}
    client.session.hooks.setdefault('response', []).append(
        lambda response, *a, **k: seen.__setitem__('retry_after', response.headers.get('Retry-After')))

    def http_request(*args, **kwargs):
        kwargs.setdefault('obey_rate_limit', False)
        for attempt in range(2):
            try:
                return original(*args, **kwargs)
            except gitlab.exceptions.GitlabAuthenticationError as e:
                # Reached only after the refresh hook could not renew the token
                if signed_in:
                    raise ToolException(SIGN_IN_AGAIN) from e
                raise
            except gitlab.exceptions.GitlabHttpError as e:
                if e.response_code != 429:
                    raise
                wait = _seconds(seen.get('retry_after'))
                if attempt or wait is None or wait > MAX_RATE_LIMIT_WAIT:
                    raise ToolException("GitLab rate limit reached; try again later.") from e
                time.sleep(wait)
    client.http_request = http_request


def _seconds(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def with_injected_login(config, tokens):
    """Sign in with GitLab: the platform's access token replaces the private token for this run."""
    if not isinstance(config, dict) or not config.get('oauth_app_id'):
        return config
    config = {k: v for k, v in config.items() if k not in RUNTIME_HIDDEN_LOGIN_FIELDS}
    access_token = injected_token(tokens, config.get('configuration_uuid'))
    if not access_token:
        raise ToolException("GitLab: not signed in. Open the credential and use Sign in with GitLab.")
    config.update(private_token=None, oauth_token=access_token)
    return config


def gitlab_client(url: str, private_token: Optional[str], oauth_token: Optional[str], elitea=None,
                  configuration_uuid: Optional[str] = None):
    """An authenticated python-gitlab client; a signed-in one renews its token on a 401 and replays once."""
    try:
        import gitlab
    except ImportError as e:
        raise ImportError("python-gitlab is not installed. Please install it with `pip install python-gitlab`") from e
    if not oauth_token:
        client = gitlab.Gitlab(url=url, private_token=private_token, keep_base_url=True, timeout=REQUEST_TIMEOUT)
        _bound_rate_limit_waits(client)
        client.auth()
        return client
    # The Bearer header lives on the session (not python-gitlab's auth object) so the refresh hook can swap it
    client = gitlab.Gitlab(url=url, keep_base_url=True, timeout=REQUEST_TIMEOUT)
    client.session.headers['Authorization'] = f'Bearer {oauth_token}'
    install_session_refresh(client.session, url, platform_token_fetcher(elitea, configuration_uuid))
    _bound_rate_limit_waits(client, signed_in=True)
    client.auth()
    return client
