import logging
import re
from typing import Optional
from urllib.parse import quote, urlencode, urlparse

import requests
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from .oauth_app_mode import SavedLogin, saved_login_field

log = logging.getLogger(__name__)

API_PATH = "/api/data/v9.2/"
_TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,99}$")


class DataverseError(Exception):
    """Dataverse auth or request failure with a message safe to show to the user."""


class DataverseLoginRequired(DataverseError):
    """The stored refresh token is missing, expired or revoked: the user must sign in again."""


class DataverseConfiguration(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "metadata": {
                "label": "Dataverse (OneCRM)",
                "icon_url": "dataverse.svg",
                "section": "credentials",
                "type": "dataverse",
                "categories": ["other"],
                "extra_categories": ["dataverse", "dynamics", "crm", "onecrm", "microsoft"],
            }
        }
    )
    url: str = Field(description="Dataverse environment URL, e.g. https://onecrmepam.crm4.dynamics.com")
    tenant_id: str = Field(description="Entra tenant ID (GUID) or verified domain")
    client_id: str = Field(description="Entra app (client) ID")
    # Required unless the platform holds a saved login: expansion then keeps the secret in Main (#7918)
    client_secret: Optional[SecretStr] = Field(default=None, description="Entra app client secret")
    # Set by the Login button on the toolkit page, never typed by the user; stored in the vault like other secrets
    refresh_token: Optional[SecretStr] = Field(
        default=None, description="Refresh token of the signed-in user (set by Login)",
        json_schema_extra={"hidden": True},
    )

    saved_login: SavedLogin = saved_login_field()

    @model_validator(mode="after")
    def _secret_unless_saved_login(self):
        if not self.saved_login and not _secret(self.client_secret):
            raise ValueError("Enter client_secret")
        return self

    @staticmethod
    def check_connection(settings: dict) -> str | None:
        """Call WhoAmI with the token the platform issued; asks the UI to run the Login flow when there is none."""
        if not _secret(settings.get("access_token")):
            raise build_login_required(settings, "Sign in to Dataverse to connect this credential.")
        try:
            dataverse_get(settings, "WhoAmI")
        except DataverseLoginRequired as e:
            raise build_login_required(settings, str(e)) from None
        except DataverseError as e:
            return str(e)
        return None


def normalize_org_url(url) -> str:
    url = (url or "").strip().rstrip("/")
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        raise DataverseError("Dataverse URL is not valid") from None
    host = (parsed.hostname or "").lower()
    if (parsed.scheme != "https" or not host.endswith(".dynamics.com") or parsed.path
            or parsed.username or port not in (None, 443)):
        raise DataverseError("Dataverse URL must look like https://<org>.crm.dynamics.com")
    return f"https://{host}"


def _secret(value) -> str:
    return value.get_secret_value() if hasattr(value, "get_secret_value") else (value or "")


def get_access_token(settings: dict) -> str:
    """The access token the platform injected for the stored login (#7918: the run never refreshes it)."""
    token = _secret(settings.get("access_token"))
    if not token:
        raise DataverseLoginRequired("Not logged in to Dataverse: use the Login button on the credential.")
    return token


def dataverse_get(settings: dict, path: str, params: Optional[dict] = None) -> dict:
    return _dataverse_request(settings, "GET", path, params=params)


def dataverse_patch(settings: dict, path: str, fields: dict) -> dict:
    """Update the given columns of an existing record; If-Match: * stops PATCH from creating a new one."""
    return _dataverse_request(settings, "PATCH", path, json_body=fields, extra_headers={
        "If-Match": "*",
        "Prefer": "return=representation",
    })


def dataverse_post(settings: dict, entity_set: str, fields: dict) -> dict:
    """Create a record; Dataverse replies 204 with the new record's URL in OData-EntityId."""
    return _dataverse_request(settings, "POST", entity_set, json_body=fields)


def _send(settings: dict, method: str, url: str, token: str, json_body, extra_headers) -> requests.Response:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "OData-MaxVersion": "4.0",
        "OData-Version": "4.0",
        "Prefer": 'odata.include-annotations="OData.Community.Display.V1.FormattedValue"',
        **(extra_headers or {}),
    }
    try:
        return requests.request(method, url, headers=headers, json=json_body, timeout=30)
    except requests.RequestException as e:
        raise DataverseError(f"Could not reach Dataverse ({type(e).__name__})") from None


def _dataverse_request(settings: dict, method: str, path: str, params: Optional[dict] = None,
                       json_body: Optional[dict] = None, extra_headers: Optional[dict] = None) -> dict:
    org = normalize_org_url(settings.get("url"))
    url = f"{org}{API_PATH}{path}"
    if params:
        url += "?" + urlencode(params, quote_via=quote)
    token = get_access_token(settings)
    resp = _send(settings, method, url, token, json_body, extra_headers)
    # The injected token may expire mid-run: the platform renews it (#7916), the run holds no refresh token
    fetch = settings.get("token_fetcher")
    from ..runtime.utils.auth_refresh import renewed
    fresh = renewed(token, fetch) if resp.status_code == 401 and fetch else None
    if fresh:
        settings["access_token"] = fresh
        if callable(settings.get("on_token")):
            settings["on_token"](fresh)
        resp = _send(settings, method, url, fresh, json_body, extra_headers)
    if resp.status_code == 200:
        return resp.json()
    if resp.status_code == 204:
        entity_id = (getattr(resp, "headers", None) or {}).get("OData-EntityId")
        return {"@odata.entityid": entity_id} if entity_id else {}
    if resp.status_code == 401:
        raise DataverseError("Dataverse rejected the access token")
    if resp.status_code == 403:
        raise DataverseError("Your Dataverse user has no permission for this operation")
    if resp.status_code == 404:
        raise DataverseError("Record or table not found")
    if resp.status_code == 412 and method == "PATCH":
        raise DataverseError("Record not found (updates never create new records)")
    if resp.status_code == 429:
        raise DataverseError("Dataverse rate limit reached, try again later")
    try:
        detail = resp.json().get("error", {}).get("message", "")
    except ValueError:
        detail = resp.text
    raise DataverseError(f"Dataverse returned HTTP {resp.status_code}: {detail[:300]}")


def build_login_required(settings: dict, message: str):
    """McpAuthorizationRequired carrying the Entra endpoints, so the UI opens its Login popup."""
    from ..runtime.utils.mcp_oauth import McpAuthorizationRequired

    try:
        org = normalize_org_url(settings.get("url"))
    except DataverseError as e:
        return e
    tenant = (settings.get("tenant_id") or "").strip()
    if not _TENANT_RE.match(tenant):
        return DataverseError("tenant_id must be a tenant GUID or domain name")
    authority = f"https://login.microsoftonline.com/{tenant}"
    scopes = [f"{org}/user_impersonation", "offline_access"]
    resource_metadata = {
        "resource_name": "Dataverse",
        "resource": org,
        "authorization_servers": [authority],
        "bearer_methods_supported": ["header"],
        "oauth_authorization_server": {
            "issuer": f"{authority}/v2.0",
            "authorization_endpoint": f"{authority}/oauth2/v2.0/authorize",
            "token_endpoint": f"{authority}/oauth2/v2.0/token",
            "scopes_supported": scopes,
        },
        "scopes_supported": scopes,
    }
    if settings.get("configuration_uuid"):
        resource_metadata["configuration_uuid"] = settings["configuration_uuid"]
        # The chat saves the login on the credential, which lives in this project
        if settings.get("configuration_project_id"):
            resource_metadata["configuration_project_id"] = settings["configuration_project_id"]
    client_id = (settings.get("client_id") or "").strip()
    if client_id:
        resource_metadata["provided_settings"] = {"mcp_client_id": client_id, "scopes": scopes,
                                                  "credential_type": "dataverse"}
    return McpAuthorizationRequired(
        message=message,
        server_url=authority,
        resource_metadata_url=f"{authority}/v2.0/.well-known/openid-configuration",
        resource_metadata=resource_metadata,
        tool_name="Dataverse",
        toolkit_type="dataverse",
    )


def entra_authority(settings: dict) -> str:
    """Authority the platform keys injected tokens by, same as the Login flow's server_url."""
    return f"https://login.microsoftonline.com/{(settings.get('tenant_id') or '').strip()}"
