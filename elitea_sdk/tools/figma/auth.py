"""Sign in with Figma: the platform keeps the login and renews the run's token (#7926)."""
import requests
from langchain_core.tools import ToolException

from ...runtime.utils.auth_refresh import RUNTIME_HIDDEN_LOGIN_FIELDS, injected_token

# The platform does not say whether a renewal failed for good or only this time (Figma timeouts were seen live)
SIGN_IN_AGAIN = ("Figma: the access token could not be renewed. Try again in a minute; if it keeps failing, "
                 "open the credential and sign in again.")
FOLDERS_SCOPE_NEEDED = ("Figma: this needs the folders:read scope, available only to private Figma apps. "
                        "Ask your administrator, or use a personal token.")
NOT_SIGNED_IN = "Figma: not signed in. Open the credential and use Sign in with Figma."


def with_injected_login(config, tokens):
    """Sign in with Figma: the platform's access token replaces the personal token for this run."""
    if not isinstance(config, dict) or not config.get('oauth_app_id'):
        return config
    config = {k: v for k, v in config.items() if k not in RUNTIME_HIDDEN_LOGIN_FIELDS}
    access_token = injected_token(tokens, config.get('configuration_uuid'))
    if not access_token:
        raise ToolException(NOT_SIGNED_IN)
    config.update(token=None, oauth2=access_token)
    return config


def token_rejected(response: requests.Response) -> bool:
    """File endpoints answer a dead token with 403 "Invalid token"; any other 403 is a missing permission."""
    if response.status_code == 401:
        return True
    if response.status_code != 403:
        return False
    try:
        body = response.json()
    except ValueError:
        return False
    error = str(body.get('err') or body.get('message') or '').lower() if isinstance(body, dict) else ''
    return 'invalid token' in error or 'token expired' in error
