from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from .oauth_app_mode import OAUTH_APP_ID_FIELD, SavedLogin, saved_login_field


def _option(value: str, description: str) -> dict:
    return {'value': value, 'label': value, 'description': description}


_GITLAB_SCOPES = {
    'checkbox_options': [
        _option('api', 'Read and write access to the API: repositories, merge requests, issues'),
        _option('read_api', 'Read-only access to the API'),
        _option('read_repository', 'Read repositories over Git'),
        _option('write_repository', 'Push to repositories over Git'),
        _option('read_user', 'Read the signed-in user profile'),
    ],
    'default': ['api', 'read_user'],
}

GITLAB_OAUTH = {
    'providers': ['gitlab', 'gitlab_self_managed'],
    'scopes': {'gitlab': _GITLAB_SCOPES, 'gitlab_self_managed': _GITLAB_SCOPES},
    'login_fields': ['account'],
}


class GitlabConfiguration(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "metadata": {
                "label": "GitLab",
                "icon_url": None,
                "sections": {
                    "auth": {
                        "required": True,
                        "subsections": [
                            {
                                "name": "GitLab private token",
                                "fields": ["private_token"]
                            },
                            # Offered only when the project has a GitLab app; the platform keeps the login
                            {
                                "name": "Sign in with GitLab",
                                "key_fields": ["oauth_app_id"],
                                "fields": ["oauth_app_id"]
                            }
                        ]
                    }
                },
                "section": "credentials",
                "type": "gitlab",
                "oauth": GITLAB_OAUTH,
                "categories": ["code repositories"],
                "extra_categories": ["gitlab", "git", "repository", "code", "version control"],
            }
        }
    )
    url: str = Field(description="GitLab URL")
    private_token: Optional[SecretStr] = Field(default=None, description="GitLab private token")

    # Sign in with GitLab (#7924): the platform keeps the login and rotates it
    oauth_app_id: Optional[str] = OAUTH_APP_ID_FIELD
    refresh_token: Optional[SecretStr] = Field(
        default=None, description="Refresh token of the signed-in user (set by Sign in)",
        json_schema_extra={"hidden": True},
    )
    saved_login: SavedLogin = saved_login_field()

    @model_validator(mode='after')
    def require_auth(self):
        if not self.oauth_app_id and not (self.private_token and self.private_token.get_secret_value().strip()):
            raise ValueError("Enter a GitLab private token or use Sign in with GitLab")
        return self

    @staticmethod
    def check_connection(settings: dict) -> str | None:
        """
        Check the connection to GitLab.
        
        Args:
            settings: Dictionary containing GitLab configuration
                - url: GitLab instance URL (required)
                - private_token: GitLab private token for authentication (required)
        
        Returns:
            None if connection successful, error message string if failed
        """
        import requests
        from urllib.parse import urlparse
        
        # Validate url
        url = settings.get("url", "").strip()
        if not url:
            return "GitLab URL is required"
        
        parsed_url = urlparse(url)
        if parsed_url.scheme not in {"http", "https"}:
            return "GitLab URL must start with http:// or https://"

        if not parsed_url.netloc:
            return "GitLab URL is invalid"

        # Reject non-base URLs (project/file links), and require a clean base URL.
        # Expected format: <http/https>://<domain>[/]
        if parsed_url.query or parsed_url.fragment or (parsed_url.path not in {"", "/"}):
            base_suggestion = f"{parsed_url.scheme}://{parsed_url.netloc}/"
            return f"GitLab URL must be a base URL like {base_suggestion}"

        # Normalize URL - ensure no trailing slash
        url = f"{parsed_url.scheme}://{parsed_url.netloc}"
        
        if settings.get("oauth_app_id"):
            # Sign in with GitLab: Main redeemed the saved login for this check (#7924)
            if not settings.get("access_token"):
                return "Not signed in: use Sign in with GitLab on this credential"
            headers = {"Authorization": f"Bearer {settings['access_token']}"}
        else:
            private_token = settings.get("private_token")
            if not private_token:
                return "GitLab private token is required"
            token_value = private_token.get_secret_value() if hasattr(private_token, 'get_secret_value') else private_token
            if not token_value or not str(token_value).strip():
                return "GitLab private token cannot be empty"
            headers = {"PRIVATE-TOKEN": str(token_value).strip()}

        test_url = f"{url}/api/v4/user"
        
        try:
            response = requests.get(
                test_url,
                headers=headers,
                timeout=10
            )
            
            # Check response status
            if response.status_code == 200:
                # Successfully connected and authenticated
                return None
            elif response.status_code == 401:
                return "Authentication failed: sign in again" if settings.get("oauth_app_id") \
                    else "Authentication failed: invalid private token"
            elif response.status_code == 403:
                return "Access forbidden: token lacks required permissions"
            elif response.status_code == 404:
                return "GitLab API endpoint not found: verify the GitLab URL"
            else:
                return f"GitLab API returned status code {response.status_code}"

        except requests.exceptions.SSLError as e:
            if 'Hostname mismatch' in str(e):
                return "GitLab API endpoint not found: verify the GitLab URL"
            return f"SSL certificate verification failed: {str(e)}"
        except requests.exceptions.ConnectionError as e:
            return f"Cannot connect to GitLab at {url}: {str(e)}"
        except requests.exceptions.Timeout:
            return f"Connection to GitLab at {url} timed out"
        except requests.exceptions.RequestException as e:
            return f"Error connecting to GitLab: {str(e)}"
        except Exception as e:
            return f"Unexpected error: {str(e)}"
