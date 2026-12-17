from typing import Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from .atlassian_oauth import JIRA_OAUTH, cloud_id_field
from .oauth_app_mode import OAUTH_APP_ID_FIELD, SavedLogin, saved_login_field
from .utils import (
    _hosting_to_cloud,
    _resolve_jira_version_candidates,
    _validate_atlassian_hosting_selection,
    _ATLASSIAN_HOSTING_TOOLTIP as _HOSTING_TOOLTIP,
)  # re-exported for back-compat

__all__ = ['JiraConfiguration', '_hosting_to_cloud']

# Tooltip descriptions for Jira credential fields
_JIRA_HOSTING_TOOLTIP = (
    "Select the hosting type of your Jira instance.\n\n"
    "• **Auto** (default) — detects automatically from the Base URL\n"
    "• **Cloud** — for Atlassian-hosted instances (*.atlassian.net)\n"
    "• **Server** — for self-hosted or Data Center deployments"
)

_JIRA_BASE_URL_TOOLTIP = (
    "Enter the base URL of your Jira instance without the /jira suffix.\n\n"
    "• Cloud example: `https://yourcompany.atlassian.net`\n"
    "• Server example: `https://jira.yourcompany.com`\n\n"
    "**⚠️ Experiencing \"Permission Denied\" errors on your company's self-hosted Jira?**\n\n"
    "If your organization uses a shared Jira Server with floating license management "
    "(common in large enterprises), your API token may stop working after a period of "
    "inactivity (~30 min). This happens because idle licenses get automatically reassigned "
    "to other active users — it is not an ELITEA bug.\n\n"
    "**How to fix it:** Open your Jira instance in a browser and log in to reclaim your "
    "active license. The toolkit should work again immediately after.\n\n"
    "**For stable automation:** Ask your Jira administrator to assign a dedicated service "
    "account with a permanent license for automation use."
)

_JIRA_API_KEY_TOOLTIP = (
    "The value to enter here depends on your selected Auth method:\n\n"
    "**Basic auth** → enter your API Token\n"
    "• Generate one at: https://id.atlassian.com/manage-profile/security/api-tokens (Jira Cloud)\n"
    "• Or generate a Personal Access Token in your Jira profile settings (Jira Server/DC)\n\n"
    "**Bearer auth** → enter your Personal Access Token (PAT) directly\n"
    "• Generate in Jira: Profile → Personal Access Tokens\n"
    "• Username field is not required when using Bearer.\n\n"
    "⚠️ Treat this value as a password — never share it."
)

_JIRA_TOKEN_TOOLTIP = (
    "Enter your Personal Access Token (PAT) for Bearer authentication.\n\n"
    "• Generate in Jira: Profile → Personal Access Tokens\n"
    "• Username field is not required when using Bearer.\n\n"
    "⚠️ Treat this value as a password — never share it."
)

_JIRA_USERNAME_TOOLTIP = (
    "Your Jira account email or username. Required for Basic authentication only.\n\n"
    "• **Cloud:** use your full email (e.g., john.smith@yourcompany.com)\n"
    "• **Server:** use your Jira login username (e.g., john_smith)\n\n"
    "Not required when using Bearer token authentication."
)


def _pick_failure_to_report(responses):
    """Choose which failed version probe the user should be told about.

    A 403 names a cause; a 404 only says the probed version is absent, so it
    ranks last. Ties keep probe order.

    Do not collapse this into an ``or`` chain: ``requests.Response`` is falsy for
    every error status, so each match would be discarded as it was found.
    """
    forbidden = [r for r in responses if r.status_code == 403]
    if forbidden:
        return forbidden[0]

    informative = [r for r in responses if r.status_code != 404]
    if informative:
        return informative[0]

    return responses[0]


class JiraConfiguration(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "metadata": {
                "label": "Jira",
                "icon_url": "jira.svg",
                "sections": {
                    "auth": {
                        "required": True,
                        "subsections": [
                            {
                                "name": "Basic",
                                "key_fields": ["api_key"],
                                "fields": ["username", "api_key"]
                            },
                            {
                                "name": "Bearer",
                                "key_fields": ["token"],
                                "fields": ["token"]
                            },
                            # #7919: offered only when the project has an Atlassian app; the platform keeps the login
                            {
                                "name": "Sign in with Atlassian",
                                "key_fields": ["oauth_app_id"],
                                "fields": ["oauth_app_id"]
                            }
                        ]
                    },
                },
                "section": "credentials",
                "type": "jira",
                "oauth": JIRA_OAUTH,
                "categories": ["project management"],
                "extra_categories": ["jira", "issue tracking", "project management", "agile"],
            }
        }
    )
    hosting: Optional[Literal['Auto', 'Cloud', 'Server']] = Field(
        description=_JIRA_HOSTING_TOOLTIP,
        default='Auto'
    )
    base_url: str = Field(
        description=_JIRA_BASE_URL_TOOLTIP,
        json_schema_extra={"placeholder": "e.g. https://yourcompany.atlassian.net or https://jira.yourcompany.com"}
    )
    username: Optional[str] = Field(
        description=_JIRA_USERNAME_TOOLTIP,
        default="",
        json_schema_extra={"placeholder": "e.g. john.smith@yourcompany.com"}
    )
    api_key: Optional[SecretStr] = Field(
        description=_JIRA_API_KEY_TOOLTIP,
        default=None
    )
    token: Optional[SecretStr] = Field(
        description=_JIRA_TOKEN_TOOLTIP,
        default=None
    )
    # The platform keeps the login and rotates it (#7916)
    oauth_app_id: Optional[str] = OAUTH_APP_ID_FIELD
    refresh_token: Optional[SecretStr] = Field(
        default=None, description="Refresh token of the signed-in user (set by Sign in)",
        json_schema_extra={"hidden": True},
    )
    saved_login: SavedLogin = saved_login_field()
    cloud_id: Optional[str] = cloud_id_field()

    @staticmethod
    def check_connection(settings: dict) -> str | None:
        """
        Check Jira connection using provided settings.
        Returns None if connection is successful, error message otherwise.

        Tests authentication by calling the /myself endpoint of the REST API
        version the credential's hosting resolves to, which returns information
        about the currently authenticated user.

        Callers holding toolkit-level settings may also pass ``api_version`` to
        pin the version the toolkit will use.
        """
        import requests
        from requests.auth import HTTPBasicAuth

        # Extract and validate settings
        base_url_input = settings.get('base_url', '')
        base_url = base_url_input.strip() if isinstance(base_url_input, str) else ''
        username = settings.get('username')
        api_key = settings.get('api_key')
        token = settings.get('token')
        # Sign in with Atlassian: Main redeemed the saved login for this check (#7920)
        access_token = settings.get('access_token')
        if access_token and settings.get('oauth_app_id'):
            token, username, api_key = access_token, None, None

        # Validate base URL
        if not base_url:
            return "Base URL is required"
        
        if not base_url.startswith(('http://', 'https://')):
            return "Base URL must start with http:// or https://"

        parsed = urlparse(base_url)
        if not parsed.netloc:
            return "Jira URL is invalid"

        base_url = base_url.rstrip('/')

        host = (parsed.hostname or '').lower()
        path = (parsed.path or '').rstrip('/')

        hosting_validation_error = _validate_atlassian_hosting_selection(
            settings.get('hosting'),
            base_url,
            'Jira',
        )
        if hosting_validation_error:
            return hosting_validation_error

        # Normalised base URL: exactly what the user typed, minus trailing slash
        base_url = f"{parsed.scheme}://{parsed.netloc}{path}" if path and path != '/' \
            else f"{parsed.scheme}://{parsed.netloc}"

        # Validate authentication - at least one method must be provided
        has_basic_auth = bool(username and api_key)
        has_token = bool(token and str(token).strip())

        if not (has_basic_auth or has_token):
            if settings.get('oauth_app_id'):
                return "Not signed in: use Sign in with Atlassian on this credential"
            return "Authentication required: Provide either username + API key, or bearer token"


        # Setup authentication headers
        headers = {'Accept': 'application/json'}
        auth = None

        if has_token:
            # Bearer token authentication
            token_value = token.get_secret_value() if hasattr(token, 'get_secret_value') else token
            headers['Authorization'] = f'Bearer {token_value}'
        elif has_basic_auth:
            # Basic authentication
            api_key_value = api_key.get_secret_value() if hasattr(api_key, 'get_secret_value') else api_key
            auth = HTTPBasicAuth(username, api_key_value)

        # ── Validate against the Jira REST API ──
        # We try the URL *exactly as entered* by the user.
        # If it 404s we probe shorter prefixes to discover where the API
        # actually lives, but we still return an error — we never silently
        # "fix" the URL on the user's behalf.

        candidates = _resolve_jira_version_candidates(
            settings.get('hosting'), base_url, settings.get('api_version'),
        )
        # Version from the site URL first; a Cloud OAuth token then goes through api.atlassian.com (#7920)
        if access_token and settings.get('oauth_app_id') and settings.get('cloud_id'):
            from .atlassian_oauth import oauth_api_base
            base_url = oauth_api_base('jira', base_url, settings.get('cloud_id'))
        responses = []
        reported = None

        try:
            for api_version in candidates:
                api_endpoint = f"{base_url}/rest/api/{api_version}/myself"
                response = requests.get(
                    api_endpoint,
                    headers=headers,
                    auth=auth,
                    timeout=10,
                )
                responses.append(response)

                if response.status_code == 200:
                    content_type = response.headers.get('Content-Type', '')
                    if 'application/json' not in content_type:
                        return (
                            "Invalid Jira base URL: server returned a non-JSON response. "
                            "Please use the base URL (e.g. 'https://yourinstance.atlassian.net') "
                            "without any extra path."
                        )
                    if api_version != candidates[0]:
                        # Only the check falls back, so success here would defer the
                        # failure to the first tool call. Hosting is not the remedy:
                        # the value matching this result is the one
                        # _validate_atlassian_hosting_selection refuses.
                        return (
                            f"Connected using REST API v{api_version}, but this Base URL "
                            f"resolves to v{candidates[0]} — the version the toolkit will "
                            "use, and the one this instance rejected. "
                            f"Set the toolkit's API Version to {api_version}."
                        )
                    return None  # Success — the URL is correct

                if response.status_code == 401:
                    if has_token:
                        return "Authentication failed: Invalid bearer token"
                    return "Authentication failed: Invalid username or API key"

                # A version mismatch shows up as one of these; anything else is a
                # real server-side answer that another version would repeat.
                if response.status_code not in (400, 403, 404):
                    reported = response
                    break

            if reported is None:
                reported = _pick_failure_to_report(responses)
            response = reported

            tried = ", ".join(f"v{version}" for version in candidates[:len(responses)])
            versions = "" if len(responses) == 1 else f" (tried API {tried})"

            if response.status_code == 403:
                return (
                    "Access forbidden: Your account has insufficient permissions "
                    f"to access Jira API{versions}"
                )

            if response.status_code == 404:
                # The exact URL didn't work.  Try to discover the correct
                # base URL so we can give the user a helpful suggestion.
                suggested = JiraConfiguration._discover_jira_base_url(
                    parsed, host, path, headers, auth, candidates[0],
                )
                if suggested:
                    return (
                        f"Jira API not found at the URL you entered. "
                        f"Did you mean '{suggested}'?{versions}"
                    )
                return (
                    "Jira API endpoint not found (404): Verify your base URL "
                    "(e.g. 'https://yourinstance.atlassian.net' or "
                    f"'https://company.com/jira').{versions}"
                )

            # Any other status code — extract detail and report
            error_detail = ""
            try:
                error_json = response.json()
                if 'errorMessages' in error_json and error_json['errorMessages']:
                    error_detail = ": " + ", ".join(error_json['errorMessages'])
                elif 'message' in error_json:
                    error_detail = f": {error_json['message']}"
            except Exception:
                pass
            return f"Connection failed with status {response.status_code}{error_detail}{versions}"

        except requests.exceptions.SSLError:
            return "SSL certificate verification failed: Check your Jira URL or network settings"
        except requests.exceptions.ConnectionError:
            return "Connection error: Unable to reach Jira server - check URL and network connectivity"
        except requests.exceptions.Timeout:
            return "Connection timeout: Jira server did not respond within 10 seconds"
        except requests.exceptions.MissingSchema:
            return "Invalid URL format: URL must include protocol (http:// or https://)"
        except requests.exceptions.InvalidURL:
            return "Invalid URL format: Please check your Jira base URL"
        except Exception as e:
            return f"Unexpected error: {str(e)}"

    # ------------------------------------------------------------------ #
    #  Helper: probe shorter URL prefixes to suggest the correct base URL #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _discover_jira_base_url(parsed, host, path, headers, auth, api_version='2'):
        """Try progressively shorter path prefixes to find a working Jira
        REST API root.  Returns the discovered base URL string, or *None*
        if nothing works.

        For Cloud hosts (*.atlassian.net) the API always lives at the root,
        so we only need to check there.
        For Server/DC, the API may sit behind a context path such as ``/jira``.
        """
        import requests

        candidates: list[str] = []

        if host.endswith('.atlassian.net'):
            candidates.append(f"{parsed.scheme}://{parsed.netloc}")
        else:
            if path and path != '/':
                segments = [s for s in path.split('/') if s]
                # Trim one segment at a time (skip the full path — we already
                # tried that in the caller)
                for i in range(len(segments) - 1, 0, -1):
                    candidates.append(
                        f"{parsed.scheme}://{parsed.netloc}/{'/'.join(segments[:i])}"
                    )
            candidates.append(f"{parsed.scheme}://{parsed.netloc}")

        # De-duplicate while preserving order
        candidates = list(dict.fromkeys(candidates))

        for candidate in candidates:
            try:
                resp = requests.get(
                    f"{candidate}/rest/api/{api_version}/myself",
                    headers=headers,
                    auth=auth,
                    timeout=10,
                )
                if resp.status_code == 200:
                    content_type = resp.headers.get('Content-Type', '')
                    if 'application/json' in content_type:
                        return candidate
            except requests.exceptions.RequestException:
                continue

        return None
