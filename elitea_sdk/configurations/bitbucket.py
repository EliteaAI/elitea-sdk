from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from .oauth_app_mode import OAUTH_APP_ID_FIELD, SavedLogin, saved_login_field
from .utils import url_host_matches_domain


def _option(value: str, description: str) -> dict:
    return {'value': value, 'label': value, 'description': description}


# Bitbucket Cloud takes its scopes from the OAuth client in the workspace settings, so none are listed for it
BITBUCKET_OAUTH = {
    'providers': ['bitbucket_cloud', 'atlassian_dc'],
    'scopes': {
        'atlassian_dc': {
            'checkbox_options': [
                _option('REPO_READ', 'View repositories; create and comment on pull requests'),
                _option('REPO_WRITE', 'Push code and merge pull requests (includes REPO_READ)'),
                _option('REPO_ADMIN', 'Change repository settings and permissions (includes REPO_WRITE)'),
                _option('PROJECT_ADMIN', 'Create repositories, change project settings (includes REPO_ADMIN)'),
            ],
            'default': ['REPO_WRITE'],
        },
    },
    'login_fields': ['account'],
}


class BitbucketConfiguration(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "metadata": {
                "label": "Bitbucket",
                "icon_url": "bitbucket-icon.svg",
                "sections": {
                    "auth": {
                        "required": True,
                        "subsections": [
                            {
                                "name": "Username & Password",
                                "fields": ["username", "password"]
                            },
                            # Offered only when the project has a Bitbucket app; the platform keeps the login
                            {
                                "name": "Sign in with Bitbucket",
                                "key_fields": ["oauth_app_id"],
                                "fields": ["oauth_app_id"]
                            }
                        ]
                    },
                },
                "section": "credentials",
                "type": "bitbucket",
                "oauth": BITBUCKET_OAUTH,
                "categories": ["code repositories"],
                "extra_categories": ["bitbucket", "git", "repository", "code", "version control"],
            }
        }
    )
    url: str = Field(description="Bitbucket URL")
    username: Optional[str] = Field(default=None, description="Bitbucket Username")
    password: Optional[SecretStr] = Field(default=None, description="Bitbucket Password/App Password")

    # Sign in with Bitbucket (#7925): the platform keeps the login and rotates it
    oauth_app_id: Optional[str] = OAUTH_APP_ID_FIELD
    refresh_token: Optional[SecretStr] = Field(
        default=None, description="Refresh token of the signed-in user (set by Sign in)",
        json_schema_extra={"hidden": True},
    )
    saved_login: SavedLogin = saved_login_field()

    @model_validator(mode='after')
    def require_auth(self):
        has_password = self.password and self.password.get_secret_value().strip()
        if not self.oauth_app_id and not ((self.username or '').strip() and has_password):
            raise ValueError("Enter a Bitbucket username and password or use Sign in with Bitbucket")
        return self

    @staticmethod
    def check_connection(settings: dict) -> str | None:
        """
        Check the connection to Bitbucket.
        
        Args:
            settings: Dictionary containing Bitbucket configuration
                - url: Bitbucket instance URL (required)
                - username: Bitbucket username (required)
                - password: Password or App Password (required)
                - oauth_app_id, access_token: a signed-in credential, instead of username and password
        
        Returns:
            None if connection successful, error message string if failed
        """
        import requests
        from requests.auth import HTTPBasicAuth
        
        # Validate url
        url = settings.get("url", "").strip()
        if not url:
            return "Bitbucket URL is required"
        
        # Normalize URL - remove trailing slashes
        url = url.rstrip("/")
        
        # Basic URL validation
        if not url.startswith(("http://", "https://")):
            return "Bitbucket URL must start with http:// or https://"
        
        signed_in = bool(settings.get("oauth_app_id"))
        if signed_in:
            # Sign in with Bitbucket: Main redeemed the saved login for this check (#7925)
            if not settings.get("access_token"):
                return "Not signed in: use Sign in with Bitbucket on this credential"
            request_auth = {"headers": {"Authorization": f"Bearer {settings['access_token']}"}}
        else:
            username = (settings.get("username") or "").strip()
            if not username:
                return "Bitbucket username is required"

            password = settings.get("password")
            if not password:
                return "Bitbucket password is required"

            # Extract password value if it's a SecretStr
            password_value = password.get_secret_value() if hasattr(password, 'get_secret_value') else password

            if not password_value or not str(password_value).strip():
                return "Bitbucket password cannot be empty"
            request_auth = {"auth": HTTPBasicAuth(username, str(password_value).strip())}
        
        # Detect if this is Bitbucket Cloud or Server/Data Center.
        # Host-based match (api.bitbucket.org is a subdomain of bitbucket.org,
        # so a single domain check covers both the web and API hosts).
        is_cloud = url_host_matches_domain(url, "bitbucket.org")
        is_correct_bitbucket_domain = "bitbucket" in url.lower()
        
        if is_cloud:
            # Bitbucket Cloud: Use API v2.0
            # Endpoint: /2.0/user - returns current authenticated user
            test_url = f"{url}/2.0/user"
        elif signed_in:
            # The user name is not known here; a dead token gets a 401 on any resource
            test_url = f"{url}/rest/api/1.0/projects?limit=1"
        else:
            # Bitbucket Server/Data Center: Use API v1.0
            # Endpoint: /rest/api/1.0/users/{username}
            test_url = f"{url}/rest/api/1.0/users/{username}"
        
        try:
            response = requests.get(
                test_url,
                **request_auth,
                timeout=10
            )
            
            # Check response status
            if response.status_code == 200:
                # Successfully connected and authenticated
                return None
            elif response.status_code == 401:
                return "Authentication failed: sign in again" if signed_in \
                    else "Authentication failed: invalid username or password"
            elif response.status_code == 403:
                return "Access forbidden: check user permissions"
            elif response.status_code == 404:
                if not is_correct_bitbucket_domain:
                    return f"Url you provided is incorrect. Please provide correct server or cloud bitbucket url."
                if is_cloud:
                    return "Bitbucket API endpoint not found: please provide the correct bitbucket cloud URL"
                else:
                    return "Bitbucket API endpoint not found: please provide the correct bitbucket server URL"
            else:
                return f"Bitbucket API returned status code {response.status_code}"

        except requests.exceptions.SSLError as e:
            return f"SSL certificate verification failed: {str(e)}"
        except requests.exceptions.ConnectionError:
            return f"Cannot connect to Bitbucket at {url if not is_cloud else 'api.bitbucket.org'}: connection refused"
        except requests.exceptions.Timeout:
            return f"Connection to Bitbucket at {url if not is_cloud else 'api.bitbucket.org'} timed out"
        except requests.exceptions.RequestException as e:
            return f"Error connecting to Bitbucket: {str(e)}"
        except Exception as e:
            return f"Unexpected error: {str(e)}"
