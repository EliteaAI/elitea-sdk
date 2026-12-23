from json import JSONDecodeError
from typing import Optional

import requests
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from .oauth_app_mode import OAUTH_APP_ID_FIELD, SavedLogin, saved_login_field


def _option(value: str, description: str) -> dict:
    return {'value': value, 'label': value, 'description': description}


FIGMA_OAUTH = {
    'providers': ['figma'],
    'scopes': {
        'figma': {
            'checkbox_options': [
                _option('current_user:read', 'Read the name and email of the signed-in user. Needed by Test connection'),
                _option('file_content:read', 'Read files, nodes and rendered images'),
                _option('file_versions:read', 'Read the version history of files'),
                _option('file_comments:read', 'Read comments'),
                _option('file_comments:write', 'Post comments'),
                # Figma never grants the folder endpoints to a public app, so this stays off by default
                _option('folders:read', 'List team projects (folders) and their files. Private Figma apps only'),
            ],
            'default': ['current_user:read', 'file_content:read', 'file_versions:read', 'file_comments:read',
                        'file_comments:write'],
        },
    },
    'login_fields': ['account'],
}


def _parse_error_response(response: requests.Response) -> Optional[str]:
    """
    Parse error response from Figma API to extract detailed error message.

    Args:
        response: Response object from requests

    Returns:
        Detailed error message if found, None otherwise
    """
    try:
        json_response = response.json()
        error = json_response.get("err") or json_response.get("error")
        if error and 'Invalid token' in str(error):
            return "Invalid token. Please verify the Figma token and try again."
    except (JSONDecodeError, KeyError, AttributeError):
        pass
    return None


class FigmaConfiguration(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "metadata": {
                "label": "Figma",
                "icon_url": "figma-icon.svg",
                "sections": {
                    "auth": {
                        "required": True,
                        "subsections": [
                            {
                                "name": "Token",
                                "fields": ["token"]
                            },
                            # Offered only when the project has a Figma app; the platform keeps the login
                            {
                                "name": "Sign in with Figma",
                                "key_fields": ["oauth_app_id"],
                                "fields": ["oauth_app_id"]
                            }
                        ]
                    }
                },
                "section": "credentials",
                "type": "figma",
                "oauth": FIGMA_OAUTH,
                "categories": ["other"],
                "extra_categories": ["figma", "design", "ui/ux", "prototyping", "collaboration"],
            }
        }
    )
    token: Optional[SecretStr] = Field(description="Figma Token", json_schema_extra={"secret": True}, default=None)

    # Sign in with Figma (#7926): the platform keeps the login and refreshes it
    oauth_app_id: Optional[str] = OAUTH_APP_ID_FIELD
    refresh_token: Optional[SecretStr] = Field(
        default=None, description="Refresh token of the signed-in user (set by Sign in)",
        json_schema_extra={"hidden": True},
    )
    saved_login: SavedLogin = saved_login_field()

    @staticmethod
    def check_connection(settings: dict) -> str | None:
        """
        Test the connection to Figma API.

        Args:
            settings: Dictionary with 'token', or 'oauth_app_id' and 'access_token' of a signed-in credential

        Returns:
            None if connection is successful, error message string otherwise
        """
        signed_in = bool(settings.get("oauth_app_id"))
        # Signed in: Main redeemed the saved login for this check
        token = settings.get("access_token") if signed_in else settings.get("token")
        if signed_in and not token:
            return "Not signed in: use Sign in with Figma on this credential"
        if token is None:
            return "Token is required"

        # Extract secret value if it's a SecretStr
        if hasattr(token, "get_secret_value"):
            token = token.get_secret_value()

        # Validate token is not empty
        if not token or not token.strip():
            return "Token cannot be empty"

        # Figma API endpoint
        base_url = "https://api.figma.com"
        endpoint = f"{base_url}/v1/me"

        try:
            response = requests.get(
                endpoint,
                headers={"Authorization": f"Bearer {token}"} if signed_in else {"X-Figma-Token": token},
                timeout=10,
            )

            if response.status_code == 200:
                return None  # Connection successful
            elif signed_in and response.status_code == 401:
                return "Authentication failed: sign in again"
            elif response.status_code == 401:
                detailed_error = _parse_error_response(response)
                return detailed_error if detailed_error else "Invalid token"
            elif response.status_code == 403:
                detailed_error = _parse_error_response(response)
                return detailed_error if detailed_error else "Access forbidden - token may lack required permissions"
            else:
                return f"Connection failed with status {response.status_code}"

        except requests.exceptions.Timeout:
            return "Connection timeout - Figma API is not responding"
        except requests.exceptions.ConnectionError:
            return "Connection error - unable to reach Figma API"
        except requests.exceptions.RequestException as e:
            return f"Request failed: {str(e)}"
        except Exception as e:
            return f"Unexpected error: {str(e)}"
