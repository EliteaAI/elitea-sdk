import requests
import logging
from typing import Optional, List, Dict
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from .microsoft_graph_scopes import SCOPES_NOTE, normalize_scopes, scopes_field_extra
from .oauth_app_mode import OAUTH_APP_ID_FIELD, SavedLogin, require_app_client, saved_login_field

log = logging.getLogger(__name__)

# Permissions offered as checkboxes, in display order (Microsoft Graph delegated permissions).
OUTLOOK_SCOPE_DESCRIPTIONS: Dict[str, str] = {
    "Mail.Read": "Read your mail: list, get, search and check new messages, read threads, list folders.",
    "Mail.ReadWrite": (
        "Change your mail: mark as read, move and delete messages. send_mail and reply_to_message "
        "also use it to return the sent message ID."
    ),
    "Mail.Send": "Send mail as you: send_mail and reply_to_message.",
    "Mail.Read.Shared": "Read mail in mailboxes shared with you (when Mailbox is another person's address).",
    "Mail.ReadWrite.Shared": "Change mail in mailboxes shared with you (mark as read, move, delete).",
    "Mail.Send.Shared": "Send mail on behalf of a shared mailbox.",
}
OUTLOOK_SCOPES = list(OUTLOOK_SCOPE_DESCRIPTIONS)
OUTLOOK_DEFAULT_SCOPES = ["Mail.Read"]


def normalize_outlook_scopes(value) -> List[str]:
    """Allowed Outlook permissions from a stored value (list or string); default when empty."""
    return normalize_scopes(value, OUTLOOK_SCOPES, OUTLOOK_DEFAULT_SCOPES, source="Outlook")


class OutlookConfiguration(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "metadata": {
                "label": "Outlook",
                "icon_url": "outlook.svg",
                "sections": {
                    "auth": {
                        "required": True,
                        "subsections": [
                            {
                                "name": "Default app",
                                "key_fields": ["oauth_app_id"],
                                "fields": ["oauth_app_id"]
                            },
                            {
                                "name": "Custom app",
                                "key_fields": ["client_id"],
                                "fields": ["client_id", "client_secret", "oauth_discovery_endpoint", "scopes",
                                           "auto_refresh_token"]
                            }
                        ]
                    }
                },
                "section": "credentials",
                "type": "outlook",
                "categories": ["office"],
                "extra_categories": ["outlook", "microsoft", "email", "mail"],
            }
        }
    )

    oauth_app_id: Optional[str] = OAUTH_APP_ID_FIELD
    client_id: Optional[str] = Field(default=None, description="Azure AD Application (client) ID")
    client_secret: Optional[SecretStr] = Field(default=None, description="Azure AD Client Secret")
    mailbox: Optional[str] = Field(
        default=None,
        description=(
            "Leave empty to use your own mailbox. Set only to open a shared mailbox you have Full Access to "
            "(needs the Mail.Read.Shared scope, plus Mail.ReadWrite.Shared / Mail.Send.Shared to change or send). "
            "A distribution list is not a mailbox: its mail is already in your inbox, so leave this empty"
        )
    )

    oauth_discovery_endpoint: Optional[str] = Field(
        default=None,
        description="OAuth Discovery Endpoint. Format: https://login.microsoftonline.com/{tenant_id}"
    )
    scopes: Optional[List[str]] = Field(
        default=list(OUTLOOK_DEFAULT_SCOPES),
        description=SCOPES_NOTE,
        json_schema_extra=scopes_field_extra(OUTLOOK_SCOPE_DESCRIPTIONS),
    )
    auto_refresh_token: Optional[bool] = Field(
        default=True,
        description="Automatically refresh the access token using the offline_access scope."
    )
    # Set by the Login button on the toolkit page; lets scheduled runs work without a browser login
    refresh_token: Optional[SecretStr] = Field(
        default=None, description="Refresh token of the signed-in user (set by Login)",
        json_schema_extra={"hidden": True},
    )
    saved_login: SavedLogin = saved_login_field()

    @field_validator("oauth_discovery_endpoint")
    @classmethod
    def _entra_authority_only(cls, value):
        # The client secret and the stored login are posted to this authority's token endpoint
        from ..runtime.utils.mcp_oauth import is_entra_url
        if value and not is_entra_url(value):
            raise ValueError("Must be https://login.microsoftonline.com/<tenant_id>")
        return value

    @model_validator(mode="after")
    def _app_or_client(self):
        require_app_client(self)
        return self

    @field_validator("scopes", mode="before")
    @classmethod
    def _normalize_scopes(cls, value):
        return normalize_outlook_scopes(value)

    @staticmethod
    def check_connection(settings: dict) -> str | None:
        """Test the connection to Microsoft Graph Mail API.

        Uses delegated OAuth flow - verifies the access token by calling
        the mailFolders endpoint of the configured mailbox (/me when none is set).

        Returns:
            None if connection is successful, error message string otherwise.

        Raises:
            McpAuthorizationRequired: when token is absent or invalid/expired.
        """
        safe_settings = {
            k: "***" if k in ("client_secret", "access_token", "refresh_token") else v
            for k, v in settings.items()
        }
        log.debug(f"Checking Outlook connection with settings: {safe_settings}")

        oauth_discovery_endpoint = settings.get("oauth_discovery_endpoint")
        if not oauth_discovery_endpoint:
            return "OAuth discovery endpoint is required for Outlook"

        return OutlookConfiguration._check_connection_delegated(settings, oauth_discovery_endpoint)

    @staticmethod
    def _check_connection_delegated(settings: dict, oauth_discovery_endpoint: str) -> str | None:
        """Delegated flow - verify access token via Graph API."""
        scopes = settings.get("scopes")
        configuration_uuid = settings.get("configuration_uuid")
        oauth_app_id = settings.get("oauth_app_id")
        # Default app mode: the client ID is public and needed for the sign-in URL
        app_client_id = settings.get("client_id") if oauth_app_id else None
        # #7918: Main resolves the saved login and passes only the access token
        access_token = settings.get("access_token")
        if hasattr(access_token, "get_secret_value"):
            access_token = access_token.get_secret_value()

        if not access_token:
            raise OutlookConfiguration._build_mcp_authorization_required(
                message="Outlook requires OAuth authorization. Please complete the OAuth flow to obtain an access token.",
                oauth_discovery_endpoint=oauth_discovery_endpoint,
                scopes=scopes,
                configuration_uuid=configuration_uuid,
                oauth_app_id=oauth_app_id,
                client_id=app_client_id,
                auto_refresh_token=settings.get("auto_refresh_token"),
            )

        return OutlookConfiguration._call_graph_api(
            access_token, oauth_discovery_endpoint, scopes, configuration_uuid,
            mailbox=(settings.get("mailbox") or "").strip() or None,
            oauth_app_id=oauth_app_id, client_id=app_client_id,
            auto_refresh_token=settings.get("auto_refresh_token"),
        )

    @staticmethod
    def _call_graph_api(
        access_token: str,
        oauth_discovery_endpoint: str,
        scopes: Optional[List[str]] = None,
        configuration_uuid: Optional[str] = None,
        mailbox: Optional[str] = None,
        oauth_app_id: Optional[str] = None,
        client_id: Optional[str] = None,
        auto_refresh_token: Optional[bool] = None,
    ) -> str | None:
        """Health-check access token using Microsoft Graph Mail API."""
        try:
            user_path = f"users/{mailbox}" if mailbox else "me"
            graph_url = f"https://graph.microsoft.com/v1.0/{user_path}/mailFolders?$top=1"
            resp = requests.get(
                graph_url,
                headers={"Authorization": f"Bearer {access_token}"},
                timeout=10,
            )

            if resp.status_code == 200:
                return None
            elif resp.status_code == 401:
                api_message = OutlookConfiguration._extract_api_error_message(resp)
                raise OutlookConfiguration._build_mcp_authorization_required(
                    message=f"Outlook access token is invalid or expired: {api_message}. Please re-authorize.",
                    oauth_discovery_endpoint=oauth_discovery_endpoint,
                    scopes=scopes,
                    status=401,
                    configuration_uuid=configuration_uuid,
                    oauth_app_id=oauth_app_id,
                    client_id=client_id,
                    auto_refresh_token=auto_refresh_token,
                )
            elif resp.status_code == 403:
                if mailbox:
                    return (f"Access to mailbox '{mailbox}' is forbidden - you need Full Access to it "
                            "and the Mail.Read.Shared scope. Tick it in the credential scopes and sign in again.")
                return (
                    "Access forbidden - the token lacks the Microsoft Graph permission Mail.Read. "
                    "Tick it in the credential scopes and sign in again."
                )
            elif resp.status_code == 404 and mailbox:
                return (f"'{mailbox}' is not a mailbox you can open. A distribution list or group has no "
                        "mailbox of its own (its mail arrives in your inbox): leave the mailbox field empty")
            else:
                return f"Microsoft Graph API request failed with status {resp.status_code}"

        except requests.exceptions.Timeout:
            return "Connection timeout - Microsoft Graph is not responding"
        except requests.exceptions.ConnectionError:
            return "Connection error - unable to reach Microsoft Graph"
        except requests.exceptions.RequestException as exc:
            return f"Request failed: {str(exc)}"
        except Exception as exc:
            if type(exc).__name__ == "McpAuthorizationRequired":
                raise
            log.error(f"Error calling Microsoft Graph API: {exc}")
            return f"Unexpected error: {str(exc)}"

    @staticmethod
    def _extract_api_error_message(response) -> str:
        """Extract human-readable error message from Graph API response."""
        try:
            body = response.json()
            if "error" in body and isinstance(body["error"], dict):
                return body["error"].get("message") or str(body["error"])
            if "message" in body:
                return body["message"]
            return str(body)
        except Exception:
            return response.text or "unknown error"

    @staticmethod
    def _build_mcp_authorization_required(
        message: str,
        oauth_discovery_endpoint: str,
        scopes: Optional[List[str]],
        status: Optional[int] = None,
        configuration_uuid: Optional[str] = None,
        configuration_project_id: Optional[int] = None,
        toolkit_id: Optional[int] = None,
        toolkit_name: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[SecretStr | str] = None,
        oauth_app_id: Optional[str] = None,
        auto_refresh_token: Optional[bool] = None,
    ) -> "McpAuthorizationRequired":
        """Build McpAuthorizationRequired exception for OAuth flow."""
        from ..runtime.utils.mcp_oauth import (
            McpAuthorizationRequired,
            fetch_oauth_authorization_server_metadata,
        )

        from .oauth_app_mode import sign_in_scopes
        effective_scopes = sign_in_scopes(normalize_outlook_scopes(scopes), auto_refresh_token)

        base_discovery = oauth_discovery_endpoint.rstrip("/")
        azure_v2_endpoint = f"{base_discovery}/v2.0/.well-known/openid-configuration"

        openid_meta = fetch_oauth_authorization_server_metadata(
            base_discovery,
            extra_endpoints=[azure_v2_endpoint],
        )

        resource_metadata_url = azure_v2_endpoint

        authorization_endpoint = (openid_meta or {}).get(
            "authorization_endpoint",
            f"{base_discovery}/v2.0/oauth2/authorize",
        )
        token_endpoint = (openid_meta or {}).get(
            "token_endpoint",
            f"{base_discovery}/v2.0/oauth2/token",
        )
        jwks_uri = (openid_meta or {}).get("jwks_uri")
        issuer = (openid_meta or {}).get("issuer", base_discovery)
        scopes_supported = list((openid_meta or {}).get("scopes_supported") or [])

        if effective_scopes:
            for s in effective_scopes:
                if s not in scopes_supported:
                    scopes_supported.append(s)

        www_authenticate = (
            f'Bearer error="unauthorized_client", '
            f'error_description="No access token was provided", '
            f'resource_metadata="{resource_metadata_url}", '
            f'authorization_uri="{authorization_endpoint}"'
        )

        oauth_authorization_server: Dict = {
            "issuer": issuer,
            "authorization_endpoint": authorization_endpoint,
            "token_endpoint": token_endpoint,
        }
        if jwks_uri:
            oauth_authorization_server["jwks_uri"] = jwks_uri
        if scopes_supported:
            oauth_authorization_server["scopes_supported"] = scopes_supported
        if openid_meta:
            for key in ("response_types_supported", "claims_supported",
                        "id_token_signing_alg_values_supported"):
                if key in openid_meta:
                    oauth_authorization_server[key] = openid_meta[key]

        resource_metadata: Dict = {
            "resource_name": "Outlook",
            "resource": "https://graph.microsoft.com/Mail",
            "authorization_servers": [base_discovery],
            "bearer_methods_supported": ["header"],
            "oauth_authorization_server": oauth_authorization_server,
        }
        if effective_scopes:
            resource_metadata["scopes_supported"] = effective_scopes
        if configuration_uuid:
            resource_metadata["configuration_uuid"] = configuration_uuid
            if configuration_project_id:
                resource_metadata["configuration_project_id"] = configuration_project_id
        if toolkit_id is not None:
            resource_metadata["toolkit_id"] = toolkit_id

        provided_settings: Dict = {}
        if client_id:
            provided_settings["mcp_client_id"] = client_id
        if client_secret:
            secret_value = (
                client_secret.get_secret_value()
                if hasattr(client_secret, "get_secret_value")
                else str(client_secret)
            )
            if secret_value:
                from ..runtime.utils.utils import mask_secret
                provided_settings["mcp_client_secret"] = mask_secret(secret_value)
        if effective_scopes:
            provided_settings["scopes"] = effective_scopes
        if oauth_app_id:
            # Default app mode: the platform holds the secret; sign-in sends this reference instead
            provided_settings["oauth_app_id"] = oauth_app_id
            provided_settings["credential_type"] = "outlook"
            provided_settings["has_mcp_client_secret"] = True
        if provided_settings:
            resource_metadata["provided_settings"] = provided_settings

        auth_error = McpAuthorizationRequired(
            message=message,
            server_url="https://graph.microsoft.com",
            resource_metadata_url=resource_metadata_url,
            www_authenticate=www_authenticate,
            resource_metadata=resource_metadata,
            status=status,
            tool_name="Outlook",
            toolkit_type="outlook",
            toolkit_name=toolkit_name,
        )
        if toolkit_id is not None:
            auth_error.toolkit_id = toolkit_id
        return auth_error
