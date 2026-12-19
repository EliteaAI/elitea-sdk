import re
import requests
import logging
from typing import Optional, List, Tuple, Dict
from urllib.parse import urlparse
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from .microsoft_graph_scopes import SCOPES_NOTE, normalize_scopes, scopes_field_extra
from .oauth_app_mode import OAUTH_APP_ID_FIELD, SavedLogin, require_app_client, saved_login_field

log = logging.getLogger(__name__)

# Permissions offered as checkboxes, in display order (Microsoft Graph delegated permissions). The delegated
# (Default app / Custom app) toolkit works through Microsoft Graph only; App-only does not use them.
SHAREPOINT_SCOPE_DESCRIPTIONS: Dict[str, str] = {
    "Sites.Read.All": (
        "Read sites, lists, files in site libraries, and site pages and news: get_lists, read_list, "
        "get_list_columns, get_files_list, read_document, get_site_pages, read_site_page, connection test."
    ),
    "Sites.ReadWrite.All": "Add list items and upload files to sites: create_list_item, upload_file, move_file, graph_request (writes).",
    "Files.Read.All": "Read files you can open, including OneDrive: get_files_list, read_document.",
    "Files.ReadWrite.All": (
        "Open sharing links and file URLs, upload files: read_file_from_sharing_link, read_file_from_url, "
        "upload_file. Microsoft offers no read-only permission for sharing links."
    ),
    "Notes.Read.All": (
        "Read site OneNote notebooks, sections, pages and attachments: onenote_get_*, onenote_read_*, "
        "onenote_list_attachments."
    ),
    "Notes.ReadWrite.All": (
        "Create, change and delete OneNote notebooks, sections and pages: onenote_create_*, "
        "onenote_update_page, onenote_replace_page_content, onenote_delete_page."
    ),
}
SHAREPOINT_SCOPES = list(SHAREPOINT_SCOPE_DESCRIPTIONS)
# Read-only, like Teams and Outlook: the reading, OneNote and indexing tools work; writes and sharing links need
# the ReadWrite permissions ticked
SHAREPOINT_DEFAULT_SCOPES = ["Sites.Read.All", "Files.Read.All", "Notes.Read.All"]


def normalize_sharepoint_scopes(value) -> List[str]:
    """Allowed SharePoint permissions from a stored value (list or string); default when empty."""
    return normalize_scopes(value, SHAREPOINT_SCOPES, SHAREPOINT_DEFAULT_SCOPES, source="SharePoint")

# A credential that acts with the signed-in person's Microsoft sign-in (C-1009 #6756): it holds no secret; the platform
# mints a Graph token on the person's behalf when a governed run starts and puts it in ``access_token``
ENTRA_DELEGATED = "entra_delegated"
DELEGATION_UNSUPPORTED_CALLER = "DENIED_DELEGATION_UNSUPPORTED_CALLER"
DELEGATION_UNSUPPORTED = (
    "DENIED_DELEGATION_UNSUPPORTED_CALLER: this SharePoint credential acts with your Microsoft sign-in, which only "
    "works in runs you start yourself from Elitea."
)

# Stands in for the site while a credential is signed in without one (#7197)
GRAPH_RESOURCE = "https://graph.microsoft.com"


class SharepointConfiguration(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "metadata": {
                "label": "SharePoint",
                "icon_url": "sharepoint.svg",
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
                                "key_fields": ["oauth_discovery_endpoint"],
                                "fields": ["client_id", "client_secret", "oauth_discovery_endpoint", "scopes",
                                           "auto_refresh_token"]
                            },
                            {
                                "name": "App-only",
                                "key_fields": ["client_id"],
                                "fields": ["client_id", "client_secret"]
                            }
                        ]
                    }
                },
                "section": "credentials",
                "type": "sharepoint",
                "categories": ["office"],
                "extra_categories": ["sharepoint", "microsoft", "documents", "collaboration"],
            }
        }
    )
    # Client credentials (shared by both app_auth and delegated flows); an admin app (#7149) or the person's Microsoft
    # sign-in (auth_mode entra_delegated, #6756) stands in for them
    oauth_app_id: Optional[str] = OAUTH_APP_ID_FIELD
    client_id: Optional[str] = Field(default=None, description="SharePoint Client ID")
    client_secret: Optional[SecretStr] = Field(default=None, description="SharePoint Client Secret")
    # Deprecated (#7197): the site belongs to the toolkit, so one credential can serve many sites. Kept optional and
    # hidden so credentials (and toolkits) saved before keep working: the toolkit falls back to it.
    site_url: Optional[str] = Field(
        default=None,
        description="Deprecated: set the Site URL on the toolkit instead",
        json_schema_extra={"hidden": True},
    )

    # Additional fields for delegated/OAuth flows
    oauth_discovery_endpoint: Optional[str] = Field(default=None, description="OAuth Discovery Endpoint. Usually in format: https://login.microsoftonline.com/{tenant_id}")
    scopes: Optional[List[str]] = Field(
        default=list(SHAREPOINT_DEFAULT_SCOPES),
        description=SCOPES_NOTE,
        json_schema_extra=scopes_field_extra(SHAREPOINT_SCOPE_DESCRIPTIONS),
    )
    auto_refresh_token: Optional[bool] = Field(
        default=False,
        description="Automatically refresh the access token using the offline_access scope. "
                    "When enabled, the OAuth authorization request will include offline_access, "
                    "allowing the system to silently renew the access token without user interaction."
    )
    # Not a value of scopes: it is a permission of the SharePoint API, which no Graph token request may name
    read_site_navigation: Optional[bool] = Field(
        default=False,
        title="Read site navigation (SharePoint permission AllSites.Read)",
        description="Used when an index includes site pages: the site navigation sets the sections. The app "
                    "registration needs the delegated SharePoint permission AllSites.Read with consent, "
                    "and the sign-in needs a refresh token."
    )
    # Set by the Login button on the toolkit page; lets scheduled runs work without a browser login
    refresh_token: Optional[SecretStr] = Field(
        default=None, description="Refresh token of the signed-in user (set by Login)",
        json_schema_extra={"hidden": True},
    )
    saved_login: SavedLogin = saved_login_field()

    # Set by the platform, never typed: the kind of a governed delegated credential and the token released for a run
    auth_mode: Optional[str] = Field(default=None, json_schema_extra={"hidden": True},
                                     description="entra_delegated: acts with the signed-in person's Microsoft sign-in")
    access_token: Optional[SecretStr] = Field(default=None, json_schema_extra={"hidden": True},
                                              description="Graph token released for one run (entra_delegated only)")

    @model_validator(mode="after")
    def _app_or_client(self):
        if self.auth_mode not in (None, ENTRA_DELEGATED):
            raise ValueError("auth_mode: only entra_delegated")
        if self.auth_mode == ENTRA_DELEGATED:
            if self.client_secret is not None or self.refresh_token is not None:
                raise ValueError("a credential that acts with the Microsoft sign-in holds no secret")
        else:
            require_app_client(self)   # #7149: an admin app, or a Custom app's own client
        return self

    @field_validator("oauth_discovery_endpoint")
    @classmethod
    def _entra_authority_only(cls, value):
        # The client secret and the stored login are posted to this authority's token endpoint
        from ..runtime.utils.mcp_oauth import is_entra_url
        if value and not is_entra_url(value):
            raise ValueError("Must be https://login.microsoftonline.com/<tenant_id>")
        return value

    @field_validator("scopes", mode="before")
    @classmethod
    def _normalize_scopes(cls, value):
        return normalize_sharepoint_scopes(value)

    @staticmethod
    def check_connection(settings: dict) -> str | None:
        """
        Test the connection to SharePoint API.

        Two authentication flows are supported, selected by the presence of
        ``oauth_discovery_endpoint``:

        **SharePoint ACS / app-only** (no ``oauth_discovery_endpoint``):
            Uses ``office365-rest-python-client`` with ``ClientCredential``
            (the same path as the toolkit).  No Azure AD tenant discovery is
            needed — the library handles ACS token acquisition internally.

        **Delegated flow** (``oauth_discovery_endpoint`` present):
            Verifies the existing ``access_token`` via Microsoft Graph Sites
            API.  If the token is absent or expired, ``McpAuthorizationRequired``
            is raised so the caller can restart the OAuth dance.

        Args:
            settings: Dictionary that may contain:
                - site_url (optional, deprecated: since #7197 the site is set on the toolkit; without it
                  only the credentials themselves are checked)
                - oauth_discovery_endpoint: activates the delegated flow
                - access_token: pre-obtained OAuth bearer token (delegated flow)
                - client_id / client_secret: app credentials

        Returns:
            None if connection is successful, error message string otherwise.

        Raises:
            McpAuthorizationRequired: delegated flow only, when token is absent
                or invalid/expired.
        """
        safe_settings = {k: "***" if k in ("client_secret", "access_token", "refresh_token") else v for k, v in settings.items()}
        log.debug(f"Checking SharePoint connection with settings: {safe_settings}")
        if settings.get("auth_mode") == ENTRA_DELEGATED:
            # checked by the platform when the credential is probed: no secret here to test
            return None if settings.get("access_token") else DELEGATION_UNSUPPORTED
        oauth_discovery_endpoint = settings.get("oauth_discovery_endpoint")
        if oauth_discovery_endpoint:
            log.info("Using delegated flow (oauth_discovery_endpoint present)")
            return SharepointConfiguration._check_connection_delegated(settings, oauth_discovery_endpoint)
        log.info("Using SharePoint ACS app-only flow (client_id + client_secret)")
        return SharepointConfiguration._check_connection_client_credentials(settings)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _site_absent(settings: dict) -> bool:
        """True when the credential carries no site (the normal case since #7197)."""
        site_url = settings.get("site_url")
        return site_url is None or (isinstance(site_url, str) and not site_url.strip())

    @staticmethod
    def _validate_site_url(settings: dict) -> Tuple[Optional[str], Optional[str]]:
        """Validate and normalise ``site_url`` from settings.

        Returns:
            ``(site_url, None)`` on success or ``(None, error_message)`` on failure.
        """
        site_url = settings.get("site_url")
        if site_url is None or site_url == "":
            return None, ("Site URL cannot be empty" if site_url == "" else "Site URL is required")
        if not isinstance(site_url, str):
            return None, "Site URL must be a string"
        site_url = site_url.strip()
        if not site_url:
            return None, "Site URL cannot be empty"
        if not site_url.startswith(("http://", "https://")):
            return None, "Site URL must start with http:// or https://"
        return site_url.rstrip("/"), None

    @staticmethod
    def _extract_api_error_message(response) -> str:
        """Extract a human-readable error message from a SharePoint / Graph API error response.

        SharePoint can return the error in two shapes:
            ``{'code': '...', 'message': '...', 'innerError': {...}}``
            ``{'error': {'code': '...', 'message': '...', 'innerError': {...}}}``
        Falls back to the raw response text when the body cannot be parsed.
        """
        try:
            body = response.json()
            # Graph-style: top-level 'error' wrapper
            if "error" in body and isinstance(body["error"], dict):
                return body["error"].get("message") or str(body["error"])
            # SharePoint-style: 'message' at top level
            if "message" in body:
                return body["message"]
            return str(body)
        except Exception:
            return response.text or "unknown error"

    @staticmethod
    def _build_mcp_authorization_required(
        message: str,
        site_url: str,
        oauth_discovery_endpoint: str,
        scopes: Optional[List[str]],
        status: Optional[int] = None,
        configuration_uuid: Optional[str] = None,
        configuration_project_id: Optional[int] = None,
        auto_refresh_token: Optional[bool] = None,
        toolkit_id: Optional[int] = None,
        toolkit_name: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[SecretStr | str] = None,
        oauth_app_id: Optional[str] = None,
    ) -> "McpAuthorizationRequired":
        """Build a ``McpAuthorizationRequired`` exception with the same rich metadata
        shape that the MCP OAuth flow produces, so upstream handlers can treat
        SharePoint delegated auth identically to MCP server auth.

        Delegates discovery to ``fetch_oauth_authorization_server_metadata`` from
        ``mcp_oauth.py``, passing the Azure AD v2.0 URL as an ``extra_endpoint``
        so it is tried first before the standard candidates — no duplicated fetch
        logic in this file.
        """
        log.debug(f"build_mcp_authorization_request for {message}, site_url={site_url}, oauth_discovery_endpoint={oauth_discovery_endpoint}, scopes={scopes}")
        from ..runtime.utils.mcp_oauth import (
            McpAuthorizationRequired,
            fetch_oauth_authorization_server_metadata,
        )

        # offline_access makes Azure AD return a refresh_token; it's left out only when token refresh
        # is switched off explicitly (#7415). A missing setting keeps it, as since #170.
        from .oauth_app_mode import sign_in_scopes
        effective_scopes = sign_in_scopes(scopes, auto_refresh_token)

        base_discovery = oauth_discovery_endpoint.rstrip("/")
        # Azure AD v2.0 well-known URL — injected as an extra candidate so the
        # shared helper tries it first, then falls back to the standard ones.
        azure_v2_endpoint = f"{base_discovery}/v2.0/.well-known/openid-configuration"

        openid_meta = fetch_oauth_authorization_server_metadata(
            base_discovery,
            extra_endpoints=[azure_v2_endpoint],
        )

        # resource_metadata_url points to whichever endpoint actually responded,
        # or to the v2.0 URL as a sensible default when discovery fails.
        resource_metadata_url = azure_v2_endpoint
        log.debug(f"Fetched OpenID metadata for SharePoint OAuth discovery (keys): {sorted((openid_meta or {}).keys())}")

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
            f'error_description="No access token was provided in this request", '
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
            "resource_name": "SharePoint",
            "resource": site_url,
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
            provided_settings["credential_type"] = "sharepoint"
            provided_settings["has_mcp_client_secret"] = True
        if provided_settings:
            resource_metadata["provided_settings"] = provided_settings
        log.debug(f"SharePoint resource_metadata (keys): {sorted(resource_metadata.keys())}")
        auth_error = McpAuthorizationRequired(
            message=message,
            server_url=site_url,
            resource_metadata_url=resource_metadata_url,
            www_authenticate=www_authenticate,
            resource_metadata=resource_metadata,
            status=status,
            tool_name=site_url,
            toolkit_type="sharepoint",
            toolkit_name=toolkit_name,
        )
        if toolkit_id is not None:
            auth_error.toolkit_id = toolkit_id
        return auth_error

    @staticmethod
    def _call_graph_api(site_url: str, access_token: str, oauth_discovery_endpoint: Optional[str], scopes: Optional[List[str]] = None, configuration_uuid: Optional[str] = None, oauth_app_id: Optional[str] = None, client_id: Optional[str] = None) -> str | None:
        """Health-check an access token using the Microsoft Graph API.

        Used by both the delegated flow (Azure AD delegated tokens) and the
        app-only flow (Graph-scoped client-credentials tokens).

        When ``oauth_discovery_endpoint`` is supplied (delegated flow), a 401
        raises ``McpAuthorizationRequired`` so the caller can restart the OAuth
        dance.  When it is ``None`` (app-only flow) a 401 returns a plain error
        string — no re-authorization dance is needed.

        Args:
            site_url: Normalised SharePoint site URL.
            access_token: Bearer token to verify.
            oauth_discovery_endpoint: Azure AD base URL for delegated flow, or
                ``None`` for the app-only flow.
            scopes: OAuth scopes forwarded into McpAuthorizationRequired metadata.

        Returns:
            ``None`` on success, error message string otherwise.

        Raises:
            McpAuthorizationRequired: delegated flow only, when token is invalid
                or expired (401).
        """
        try:
            parsed = urlparse(site_url)
            hostname = parsed.netloc
            path = parsed.path or "/"

            graph_url = f"https://graph.microsoft.com/v1.0/sites/{hostname}:{path}"
            resp = requests.get(
                graph_url,
                headers={"Authorization": f"Bearer {access_token}"},
                timeout=10,
            )

            if resp.status_code == 200:
                return None
            elif resp.status_code == 401:
                api_message = SharepointConfiguration._extract_api_error_message(resp)
                if not oauth_discovery_endpoint:
                    # App-only flow — return plain error, no re-auth dance.
                    return (
                        f"SharePoint access token was rejected by Microsoft Graph: {api_message}. "
                        "Please verify that the Azure AD app has the required Graph permissions "
                        "(e.g. Sites.Read.All) and that admin consent has been granted."
                    )
                # Delegated flow — import deferred so running the file directly as
                # __main__ doesn't fail on the relative import on the happy path.
                from ..runtime.utils.mcp_oauth import McpAuthorizationRequired  # noqa: PLC0415
                raise SharepointConfiguration._build_mcp_authorization_required(
                    message=(
                        f"SharePoint delegated access token is invalid or expired: {api_message}. "
                        "Please re-authorize to obtain a fresh access token."
                    ),
                    site_url=site_url,
                    oauth_discovery_endpoint=oauth_discovery_endpoint,
                    scopes=scopes,
                    status=401,
                    configuration_uuid=configuration_uuid,
                    oauth_app_id=oauth_app_id,
                    client_id=client_id,
                )
            elif resp.status_code == 403:
                return "Access forbidden - token lacks required Microsoft Graph permissions for this site"
            elif resp.status_code == 404:
                return f"Site not found in Microsoft Graph: {site_url}"
            else:
                return f"Microsoft Graph API request failed with status {resp.status_code}"

        except requests.exceptions.Timeout:
            return "Connection timeout - Microsoft Graph is not responding"
        except requests.exceptions.ConnectionError:
            return "Connection error - unable to reach Microsoft Graph"
        except requests.exceptions.RequestException as exc:
            return f"Request failed: {str(exc)}"
        except Exception as exc:
            # Re-raise McpAuthorizationRequired (delegated flow).
            # Checked by name to avoid a top-level import that would break
            # running this file directly as __main__.
            if type(exc).__name__ == "McpAuthorizationRequired":
                raise
            log.error(f"Error calling Microsoft Graph API: {exc}")
            return f"Unexpected error: {str(exc)}"

    @staticmethod
    def _call_sharepoint_api(site_url: str, access_token: str) -> str | None:
        """Call ``<site_url>/_api/web`` with *access_token*.

        Used exclusively by the **client-credentials flow**.  ACS tokens obtained
        via the legacy client-credentials grant are SharePoint tokens (not Graph
        tokens) and must be verified against the SharePoint REST endpoint.

        On HTTP 401 a plain error string is returned — this flow does not use
        delegated OAuth, so ``McpAuthorizationRequired`` is never raised here.
        """
        try:
            resp = requests.get(
                f"{site_url}/_api/web",
                headers={"Authorization": f"Bearer {access_token}"},
                timeout=10,
            )
            if resp.status_code == 200:
                return None
            elif resp.status_code == 401:
                api_message = SharepointConfiguration._extract_api_error_message(resp)
                return (
                    f"SharePoint access token is invalid or expired: {api_message}. "
                    "Please check your client credentials and try again."
                )
            elif resp.status_code == 403:
                return "Access forbidden - client may lack required permissions for this site"
            elif resp.status_code == 404:
                return f"Site not found or not accessible: {site_url}"
            else:
                return f"SharePoint API request failed with status {resp.status_code}"
        except requests.exceptions.Timeout:
            return "Connection timeout - SharePoint is not responding"
        except requests.exceptions.ConnectionError:
            return "Connection error - unable to reach SharePoint"
        except requests.exceptions.RequestException as e:
            return f"Request failed: {str(e)}"

    @staticmethod
    def _check_connection_delegated(settings: dict, oauth_discovery_endpoint: str) -> str | None:
        """Delegated flow.

        Uses the ``access_token`` from *settings* to probe the site via the
        Microsoft Graph API (the correct endpoint for Azure AD delegated tokens).

        Raises ``McpAuthorizationRequired`` when:
        - no ``access_token`` is present (authorization dance not yet started), or
        - the token is invalid / expired (401 from Graph API).

        In both cases the exception carries the same rich metadata shape as a
        real MCP OAuth challenge, including ``resource_metadata``,
        ``www_authenticate``, and ``resource_metadata_url``, so upstream
        handlers need no special-casing for SharePoint.
        """
        if SharepointConfiguration._site_absent(settings):
            site_url, err = GRAPH_RESOURCE, None   # no site to probe: only the sign-in itself can be checked
        else:
            site_url, err = SharepointConfiguration._validate_site_url(settings)
        if err:
            return err

        scopes = settings.get("scopes")
        configuration_uuid = settings.get("configuration_uuid")
        oauth_app_id = settings.get("oauth_app_id")
        # Default app mode: the client ID is public and needed for the sign-in URL
        app_client_id = settings.get("client_id") if oauth_app_id else None
        auto_refresh_token = settings.get("auto_refresh_token")
        # #7918: Main resolves the saved login and passes only the access token
        access_token = settings.get("access_token")
        if hasattr(access_token, "get_secret_value"):
            access_token = access_token.get_secret_value()
        if not access_token:
            raise SharepointConfiguration._build_mcp_authorization_required(
                message=(
                    f"SharePoint site {site_url} requires OAuth authorization. "
                    "Please complete the OAuth flow to obtain an access token."
                ),
                site_url=site_url,
                oauth_discovery_endpoint=oauth_discovery_endpoint,
                scopes=scopes,
                configuration_uuid=configuration_uuid,
                auto_refresh_token=auto_refresh_token,
                oauth_app_id=oauth_app_id,
                client_id=app_client_id,
            )

        if site_url == GRAPH_RESOURCE:
            return None   # signed in; which site is probed is decided by each toolkit
        # Use Graph API for health-check — delegated tokens are Graph tokens
        return SharepointConfiguration._call_graph_api(
            site_url, access_token, oauth_discovery_endpoint, scopes, configuration_uuid,
            oauth_app_id=oauth_app_id, client_id=app_client_id,
        )

    @staticmethod
    def _check_connection_client_credentials(settings: dict) -> str | None:
        """SharePoint app-only flow with Graph API fallback.

        Tries ``office365-rest-python-client`` with ``ClientCredential`` first
        (legacy ACS path).  When that fails — e.g. because the tenant has ACS
        disabled (``DisableCustomAppAuthentication = True``) or the app is an
        Azure AD registration rather than a SharePoint ACS principal — falls back
        to the Azure AD ``client_credentials`` grant scoped to
        ``https://graph.microsoft.com/.default``, identical to the fallback used
        by the toolkit tools themselves.
        """
        client_id = settings.get("client_id")
        if client_id is None or client_id == "":
            return "Client ID cannot be empty" if client_id == "" else "Client ID is required"
        if not isinstance(client_id, str):
            return "Client ID must be a string"
        client_id = client_id.strip()
        if not client_id:
            return "Client ID cannot be empty"

        client_secret = settings.get("client_secret")
        if client_secret is None:
            return "Client secret is required"
        if hasattr(client_secret, "get_secret_value"):
            client_secret = client_secret.get_secret_value()
        if not client_secret or not client_secret.strip():
            return "Client secret cannot be empty"

        if SharepointConfiguration._site_absent(settings):
            return None   # client id and secret are present; there is no site to try them on (#7197)
        site_url, err = SharepointConfiguration._validate_site_url(settings)
        if err:
            return err

        acs_error = None
        try:
            from office365.runtime.auth.client_credential import ClientCredential
            from office365.sharepoint.client_context import ClientContext

            credentials = ClientCredential(client_id, client_secret)
            ctx = ClientContext(site_url).with_credentials(credentials)
            ctx.load(ctx.web)
            ctx.execute_query()
            return None

        except ImportError:
            acs_error = "office365-rest-python-client is not installed"
        except Exception as e:
            acs_error = e
            log.warning(
                "SharePoint ACS connection check failed: %s. Trying Graph API fallback.", e)

        # Graph API fallback — same path the toolkit tools use when ACS fails.
        try:
            from urllib.parse import urlparse
            from ..tools.sharepoint.authorization_helper import SharepointAuthorizationHelper

            parsed = urlparse(site_url)
            tenant = parsed.hostname.split('.')[0] if parsed.hostname else ""
            helper = SharepointAuthorizationHelper(
                client_id=client_id,
                client_secret=client_secret,
                tenant=tenant,
                scope="",
                token_json="",
            )
            helper.generate_token_and_site_id(site_url)
            log.info("SharePoint Graph API fallback connection check succeeded.")
            return None

        except Exception as graph_e:
            log.error("Graph API fallback connection check failed: %s", graph_e)
            error_msg = str(acs_error)
            error_lower = error_msg.lower()
            if "401" in error_msg or "unauthorized" in error_lower:
                return (
                    "Authentication failed - invalid client ID or client secret. "
                    "Verify the app is registered in Azure AD with the correct Graph permissions."
                )
            if "403" in error_msg or "forbidden" in error_lower:
                return (
                    "Access denied - the app does not have permission to access this site. "
                    "Ensure the Azure AD app has been granted the required Graph permissions "
                    "(e.g. Sites.Read.All) and that admin consent has been granted."
                )
            if "timeout" in error_lower:
                return "Connection timeout - SharePoint is not responding"
            if "connection" in error_lower or "name or service not known" in error_lower:
                return "Connection error - unable to reach SharePoint"
            return f"SharePoint connection failed: {acs_error} | Graph API fallback: {graph_e}"
