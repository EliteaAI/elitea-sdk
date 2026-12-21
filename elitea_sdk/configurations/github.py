from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from .oauth_app_mode import OAUTH_APP_ID_FIELD, SavedLogin, saved_login_field

def _option(value: str, description: str) -> dict:
    return {'value': value, 'label': value, 'description': description}


# OAuth App scopes (D12); GitHub App providers take none, access comes from the App installation
_GITHUB_SCOPES = {
    'checkbox_options': [
        _option('repo', 'Full access to public and private repositories, issues and pull requests'),
        _option('read:org', 'Read organization and team membership'),
        _option('read:user', 'Read the signed-in user profile'),
        _option('workflow', 'Update GitHub Actions workflow files'),
        _option('public_repo', 'Access to public repositories only'),
    ],
    'default': ['repo', 'read:org', 'read:user'],
}

GITHUB_OAUTH = {
    'providers': ['github', 'github_enterprise', 'github_app', 'github_enterprise_app'],
    'scopes': {'github': _GITHUB_SCOPES, 'github_enterprise': _GITHUB_SCOPES},
    'login_fields': ['account'],
}


class GithubConfiguration(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "metadata": {
                "label": "GitHub",
                "icon_url": None,
                "sections": {
                    "auth": {
                        "required": False,
                        "subsections": [
                            {
                                "name": "Token",
                                "fields": ["access_token"]
                            },
                            {
                                "name": "Password",
                                "fields": ["username", "password"]
                            },
                            {
                                "name": "App private key",
                                "fields": ["app_id", "app_private_key"]
                            },
                            # Offered only when the project has a GitHub app; the platform keeps the login
                            {
                                "name": "Sign in with GitHub",
                                "key_fields": ["oauth_app_id"],
                                "fields": ["oauth_app_id"]
                            }
                        ]
                    },
                },
                "section": "credentials",
                "type": "github",
                "oauth": GITHUB_OAUTH,
                "categories": ["code repositories"],
                "extra_categories": ["github", "git", "repository", "code", "version control"],
            }
        }
    )

    # prefill_value: UI hint for pre-filling required fields.
    # Unlike 'default', this keeps the field truly required in Pydantic validation
    # while allowing UI to show a sensible initial value. The API schema stays
    # Pydantic-compliant (field is in 'required' array, no 'default' attribute).
    base_url: str = Field(
        description="Base API URL",
        json_schema_extra={"prefill_value": "https://api.github.com"}
    )
    app_id: Optional[str] = Field(description="Github APP ID", default=None)
    app_private_key: Optional[SecretStr] = Field(description="Github APP private key", default=None)

    access_token: Optional[SecretStr] = Field(description="Github Access Token", default=None)

    username: Optional[str] = Field(description="Github Username", default=None)
    password: Optional[SecretStr] = Field(description="Github Password", default=None)

    # The platform keeps the login and rotates it (#7923)
    oauth_app_id: Optional[str] = OAUTH_APP_ID_FIELD
    refresh_token: Optional[SecretStr] = Field(
        default=None, description="Refresh token of the signed-in user (set by Sign in)",
        json_schema_extra={"hidden": True},
    )
    saved_login: SavedLogin = saved_login_field()

    @model_validator(mode='before')
    @classmethod
    def validate_auth_sections(cls, data):
        if not isinstance(data, dict):
            return data

        has_token = bool(data.get('access_token') and str(data.get('access_token')).strip())
        has_password = bool(
            data.get('username') and str(data.get('username')).strip() and
            data.get('password') and str(data.get('password')).strip()
        )
        has_app_key = bool(
            data.get('app_id') and str(data.get('app_id')).strip() and
            data.get('app_private_key') and str(data.get('app_private_key')).strip()
        )

        # If any method is partially configured, raise exception
        if (
                (data.get('username') and not data.get('password')) or
                (data.get('password') and not data.get('username')) or
                (data.get('app_id') and not data.get('app_private_key')) or
                (data.get('app_private_key') and not data.get('app_id'))
        ):
            raise ValueError(
                "Authentication is misconfigured: both username and password, or both app_id and app_private_key, must be provided together."
            )

        # If all are missing, allow anonymous
        if not (has_token or has_password or has_app_key):
            return data

        # If any method is fully configured
        if has_token or has_password or has_app_key:
            return data

        raise ValueError(
            "Authentication is misconfigured: provide either Token (access_token), "
            "Password (username + password), App private key (app_id + app_private_key), "
            "or leave all blank for anonymous access."
        )


    @staticmethod
    def check_connection(settings: dict) -> str | None:
        """
        Check GitHub connection using provided settings.
        Returns None if connection is successful, error message otherwise.
        """
        import requests
        from requests.auth import HTTPBasicAuth
        import jwt
        import time

        base_url = (settings.get('base_url') or 'https://api.github.com').strip().rstrip('/')
        access_token = settings.get('access_token')
        # Sign in with GitHub: Main redeemed the saved login for this check (#7923)
        if settings.get('oauth_app_id'):
            if not access_token:
                return "Not signed in: use Sign in with GitHub on this credential"
            settings = {**settings, 'username': None, 'password': None, 'app_id': None, 'app_private_key': None}
        username = settings.get('username')
        password = settings.get('password')
        app_id = settings.get('app_id')
        app_private_key = settings.get('app_private_key')

        # Check for partial auth configuration (one field provided but not the other)
        if (username and not password) or (password and not username):
            return "Authentication misconfigured: both username and password must be provided together"
        if (app_id and not app_private_key) or (app_private_key and not app_id):
            return "Authentication misconfigured: both app_id and app_private_key must be provided together"

        # if all auth methods are None or empty, allow anonymous access
        if not any([access_token, (username and password), (app_id and app_private_key)]):
            return None

        headers = {'Accept': 'application/vnd.github.v3+json'}
        auth = None

        try:
            # Determine authentication method
            if access_token:
                headers['Authorization'] = f'token {access_token}'
                response = requests.get(f'{base_url}/user', headers=headers, timeout=10)
            elif username and password:
                auth = HTTPBasicAuth(username, password)
                response = requests.get(f'{base_url}/user', headers=headers, auth=auth, timeout=10)
            elif app_id and app_private_key:
                from elitea_sdk.tools.utils import normalize_pem_key

                app_private_key = normalize_pem_key(app_private_key)

                # Generate JWT for GitHub App authentication
                payload = {
                    'iat': int(time.time()),
                    'exp': int(time.time()) + 600,  # 10 minutes
                    'iss': app_id
                }
                jwt_token = jwt.encode(payload, app_private_key, algorithm='RS256')
                headers['Authorization'] = f'Bearer {jwt_token}'

                # GitHub App JWT tokens must use /app endpoint, not /user
                # The /user endpoint requires user-level authentication
                response = requests.get(f'{base_url}/app', headers=headers, timeout=10)

                if response.status_code == 200:
                    # /app returning 200 proves credentials are valid
                    return None
                elif response.status_code == 401:
                    return "Authentication failed: Invalid GitHub App credentials (app_id or private_key)"
                elif response.status_code == 403:
                    return "Access forbidden: Check your GitHub App permissions"
                elif response.status_code == 404:
                    return "GitHub API endpoint not found"
                else:
                    return f"Connection failed with status {response.status_code}: {response.text}"

            if response.status_code == 200:
                return None
            elif response.status_code == 401:
                return "Authentication failed: Invalid credentials"
            elif response.status_code == 403:
                return "Access forbidden: Check your permissions"
            elif response.status_code == 404:
                return "GitHub API endpoint not found"
            else:
                return f"Connection failed with status {response.status_code}: {response.text}"

        except requests.exceptions.ConnectionError:
            return "Connection error: Unable to reach GitHub API"
        except requests.exceptions.Timeout:
            return "Connection timeout: GitHub API did not respond in time"
        except jwt.InvalidKeyError:
            return "Invalid private key format for GitHub App authentication"
        except Exception as e:
            return f"Unexpected error: {str(e)}"