import logging
from typing import List, Literal, Optional
from urllib.parse import urlparse

from langchain_core.tools import BaseToolkit, BaseTool, ToolException
from pydantic import create_model, BaseModel, ConfigDict, Field

from .api_wrapper import SharepointApiWrapper, SharepointIndexReader
from .site_profiles import portal_site_url
from ..base.tool import BaseAction
from ..elitea_base import filter_missconfigured_index_tools
from ...configurations.pgvector import PgVectorConfiguration
from ...configurations.sharepoint import DELEGATION_UNSUPPORTED_CALLER, ENTRA_DELEGATED, SharepointConfiguration
from ...runtime.credential_slots import GovernedCredentialError
from ..common_tooltips import get_credentials_tooltip, PGVECTOR_CONFIGURATION_TOOLTIP, EMBEDDING_MODEL_TOOLTIP
from ...runtime.utils.constants import TOOLKIT_NAME_META, TOOL_NAME_META, TOOLKIT_TYPE_META
from ...runtime.utils.auth_refresh import drop_login_secrets

logger = logging.getLogger(__name__)

name = "sharepoint"

SITE_PATH_ERROR = (
    "SharePoint site_path must be relative and start with 'sites/' or 'teams/', "
    "for example 'sites/my-site' or 'teams/my-team'."
)


GRAPH_DEFAULT_SCOPE = "https://graph.microsoft.com/.default"
_NOT_FOR_DELEGATED = ('oauth_app_id', 'client_id', 'client_secret', 'refresh_token', 'oauth_token_endpoint', 'oauth_discovery_endpoint',
                      'tokens', 'access_token', 'auth_mode')


# Tools that read the vector store only. `check_for_changes` is not one of them: it lists the SharePoint source.
SHAREPOINT_INDEX_READ_TOOLS = frozenset(
    ('list_indexes', 'search_index', 'stepback_search_index', 'stepback_summary_index'))


# Left out of a new toolkit and of one that selects no tools, which otherwise gets every tool (#8012): graph_request
# can delete and share files, so somebody has to switch it on. get_document_links and get_library_links are made for
# an application that names the tool it calls, so they add nothing to the tools of an agent.
SHAREPOINT_OPT_IN_TOOLS = ('graph_request', 'get_document_links', 'get_library_links')


def _selects_only_index_read_tools(selected_tools) -> bool:
    """True for a non-empty list made only of index read tool names (an empty list means every tool)."""
    return (isinstance(selected_tools, list) and bool(selected_tools)
            and all(isinstance(name, str) and name in SHAREPOINT_INDEX_READ_TOOLS for name in selected_tools))


def _tool_description(head: str, doc: str, tail: str) -> str:
    """At most 1000 characters; only the docstring is shortened, so the site, notice and toolkit lines stay whole."""
    return f"{head}{doc[:max(0, 1000 - len(head) - len(tail))]}{tail}"


def _saved_login_notice(sp_config: dict, wrapper: SharepointApiWrapper) -> str:
    """The sentence every tool description carries when a rejected sign-in falls back to the saved login."""
    if sp_config.get('saved_login') and wrapper.continues_with_saved_login:
        return "If your chat sign-in expires during a run, the toolkit continues with the credential's saved login.\n"
    return ""


def _delegated_payload(wrapper_payload: dict, sp_config: dict) -> dict:
    """The wrapper of a credential that acts with the person's Microsoft sign-in (C-1009 #6756): the Graph token the
    platform released for this run is the bearer, and nothing else is used — no browser token, no client credentials,
    no refresh. Without a released token (an ungoverned run, an API caller) the toolkit refuses: it never falls back."""
    token = sp_config.get('access_token')
    token = token.get_secret_value() if hasattr(token, 'get_secret_value') else token
    if not isinstance(token, str) or not token:
        # coded, so the run ends with the readable refusal card instead of a generic failure
        raise GovernedCredentialError(DELEGATION_UNSUPPORTED_CALLER)
    payload = {key: value for key, value in wrapper_payload.items() if key not in _NOT_FOR_DELEGATED}
    payload.update(token=token, scopes=[GRAPH_DEFAULT_SCOPE])
    return payload


def _resolve_sharepoint_site_url(sp_config: dict, site_path: Optional[str]) -> dict:
    """Return a SharePoint config with site_url resolved from site_path when provided."""
    resolved_config = dict(sp_config)
    if site_path is None:
        return resolved_config

    normalized_path = site_path.strip().strip('/')
    if not normalized_path:
        return resolved_config

    parsed_path = urlparse(normalized_path)
    if parsed_path.scheme or parsed_path.netloc:
        raise ToolException(SITE_PATH_ERROR)

    path_parts = normalized_path.split('/', 1)
    if len(path_parts) != 2 or path_parts[0] not in {'sites', 'teams'} or not path_parts[1].strip('/'):
        raise ToolException(SITE_PATH_ERROR)

    site_url = resolved_config.get('site_url', '').rstrip('/')
    parsed_site_url = urlparse(site_url)
    tenant_url = f"{parsed_site_url.scheme}://{parsed_site_url.netloc}"
    resolved_config['site_url'] = f"{tenant_url}/{normalized_path}"
    # the config can hold credentials (even in the URL), so the line names only the path
    logger.debug("[SP site_path] Resolved site_url for path %s", normalized_path)
    return resolved_config


SITE_URL_REQUIRED = "SharePoint Site URL is required: set it in the toolkit configuration."


def _with_toolkit_site_url(sp_config: dict, site_url: Optional[str]) -> dict:
    """The site belongs to the toolkit (#7197). A credential saved before may still carry one: it is the fallback for a
    toolkit that has none yet, so nothing stops working before its site is moved over."""
    resolved = dict(sp_config)
    toolkit_site = site_url.strip() if isinstance(site_url, str) else ''
    if toolkit_site:
        resolved['site_url'] = toolkit_site
    elif not (resolved.get('site_url') or '').strip():
        raise ToolException(SITE_URL_REQUIRED)
    return resolved


def get_tools(tool):
    return (SharepointToolkit()
            .get_toolkit(
        selected_tools=tool['settings'].get('selected_tools', []),
        sharepoint_configuration=tool['settings']['sharepoint_configuration'],
        site_url=tool['settings'].get('site_url'),
        site_path=tool['settings'].get('site_path'),
        tokens = tool['settings'].get('tokens', {}),
        toolkit_name=tool.get('toolkit_name'),
        toolkit_id=tool.get('id'),
        llm=tool['settings'].get('llm'),
        elitea=tool['settings'].get('elitea', None),
        # indexer settings
        pgvector_configuration=tool['settings'].get('pgvector_configuration', {}),
        embedding_model=tool['settings'].get('embedding_model'),
        collection_name=str(tool['toolkit_name']),
        vectorstore_type="PGVector")
            .get_tools())


class SharepointToolkit(BaseToolkit):
    tools: List[BaseTool] = []

    @staticmethod
    def toolkit_config_schema() -> BaseModel:
        available_tools = SharepointApiWrapper.model_construct().get_available_tools()
        selected_tools = {x['name']: x['args_schema'].schema() for x in available_tools}
        tool_groups = {x['name']: x['group'] for x in available_tools if x.get('group')}
        return create_model(
            name,
            sharepoint_configuration=(SharepointConfiguration, Field(description=get_credentials_tooltip("SharePoint"), json_schema_extra={'configuration_types': ['sharepoint']})),
            selected_tools=(List[Literal[tuple(selected_tools)]], Field(default=[], json_schema_extra={
                'args_schemas': selected_tools, 'tool_groups': tool_groups, 'opt_in_tools': list(SHAREPOINT_OPT_IN_TOOLS)})),
            site_url=(str, Field(description="SharePoint Site URL, e.g. https://tenant.sharepoint.com/sites/site-name")),
            site_path=(Optional[str], Field(
                default=None,
                description=(
                    "SharePoint site path relative to the tenant URL of the Site URL. "
                    "Use when the Site URL is only the tenant URL. "
                    "Examples: sites/site-name or teams/team-name. "
                    "Leave empty when the Site URL already includes the site path."
                ),
            )),
            # indexer settings
            pgvector_configuration=(Optional[PgVectorConfiguration], Field(default=None,
                                                                           description=PGVECTOR_CONFIGURATION_TOOLTIP,
                                                                           json_schema_extra={'configuration_types': ['pgvector']})),
            # embedder settings
            embedding_model=(Optional[str], Field(default=None, description=EMBEDDING_MODEL_TOOLTIP, json_schema_extra={'configuration_model': 'embedding'})),
            __config__=ConfigDict(json_schema_extra={
                'metadata': {
                    "label": "Sharepoint", "icon_url": "sharepoint.svg",
                    "categories": ["office"],
                    "extra_categories": ["microsoft", "cloud storage", "team collaboration", "content management"]
        }})
        )

    @classmethod
    @filter_missconfigured_index_tools
    def get_toolkit(cls, selected_tools: list[str] | None = None, toolkit_name: Optional[str] = None, **kwargs):
        if selected_tools is None:
            selected_tools = []

        # Extract toolkit_id from kwargs before constructing wrapper_payload
        toolkit_id = kwargs.get('toolkit_id')

        # Resolve site URL: the toolkit's site_url (credential's only as a fallback), then the toolkit site_path.
        sp_config = _resolve_sharepoint_site_url(
            _with_toolkit_site_url(kwargs.get('sharepoint_configuration', {}), kwargs.get('site_url')),
            kwargs.get('site_path'),
        )

        wrapper_payload = {
            **kwargs,
            **(kwargs.get('pgvector_configuration') or {}),
            **sp_config,
            'toolkit_name': toolkit_name,
        }

        # handle OAuth flow: specific for Sharepoint (dependent on oauth_discovery_endpoint), can be extended to other tools in the future if needed
        logger.debug(f"[SP OAuth] tokens keys={list(kwargs.get('tokens', {}).keys())}, sp_config site_url={sp_config.get('site_url')}, oauth_endpoint={sp_config.get('oauth_discovery_endpoint')}, config_uuid={sp_config.get('configuration_uuid')}")
        if sp_config.get('auth_mode') == ENTRA_DELEGATED:   # C-1009 #6756: the bearer the platform released
            wrapper_payload = _delegated_payload(wrapper_payload, sp_config)
        elif kwargs.get('tokens') and sp_config.get('oauth_discovery_endpoint'):
            logger.debug(f"Sharepoint configuration includes OAuth discovery endpoint and tokens are provided. Attempting to retrieve access token.")
            # Try credential-specific key first ("<configuration_uuid>:<oauth_discovery_endpoint>").
            # The frontend stores tokens under this composite key so that two SharePoint
            # credentials sharing the same oauth_discovery_endpoint (same Azure AD tenant)
            # keep their OAuth sessions isolated; then the plain endpoint (legacy sessions).
            # Only a token issued to this credential's client counts: it may have moved to an admin app (#7149)
            from ...configurations.oauth_app_mode import token_for_credential
            token = token_for_credential(kwargs['tokens'], sp_config)
            # Fallback to site_url key: the frontend may store the token under the
            # SharePoint site URL when tokenStorageKey is not explicitly overridden
            # (e.g. when the auth modal opens without a pre-configured storage key).
            if token is None:
                site_url_key = sp_config.get('site_url', '')
                if site_url_key:
                    # The 401 prompt of the wrapper names the real site, so a re-sign-in stores the token
                    # under that URL, not under the short portal host the user typed. It is the fresher
                    # one, so it comes first; an older token under the typed URL is the fallback
                    token = kwargs['tokens'].get(portal_site_url(site_url_key))
                    if token is None:
                        token = kwargs['tokens'].get(site_url_key)
            if token is not None:
                wrapper_payload['token'] = token.get('access_token') if isinstance(token, dict) else token
                # Delegated tokens from mcp_tokens are always Azure AD Graph tokens.
                # Ensure 'scopes' is non-empty so validate_toolkit selects
                # SharepointGraphWrapper (token + scopes path) rather than
                # SharepointRestWrapper (token-only path), which does not use the
                # delegated token for Graph calls and falls back to app-only auth.
                if not wrapper_payload.get('scopes'):
                    wrapper_payload['scopes'] = ['https://graph.microsoft.com/.default']

        # Proactive OAuth guard: if delegated flow is configured but no token was resolved,
        # raise McpAuthorizationRequired immediately so Chat/agents surface a clean login
        # prompt instead of failing deep inside a tool call with a cryptic error.
        wrapper_class = SharepointApiWrapper
        needs_sign_in = (sp_config.get('auth_mode') != ENTRA_DELEGATED and sp_config.get('oauth_discovery_endpoint')
                         and not wrapper_payload.get('token'))
        if needs_sign_in and _selects_only_index_read_tools(selected_tools):
            # The index lives in the vector store: reading it needs no SharePoint call, so no sign-in
            wrapper_class = SharepointIndexReader
            needs_sign_in = False
        if needs_sign_in:
            logger.debug("SharePoint OAuth mode active but no token found — raising McpAuthorizationRequired.")
            exc = SharepointConfiguration._build_mcp_authorization_required(
                message=(
                    f"SharePoint site {sp_config.get('site_url', '')} requires OAuth authorization. "
                    "Please log in to continue."
                ),
                site_url=sp_config.get('site_url', ''),
                oauth_discovery_endpoint=sp_config['oauth_discovery_endpoint'],
                scopes=sp_config.get('scopes'),
                configuration_uuid=sp_config.get('configuration_uuid'),
                configuration_project_id=sp_config.get('configuration_project_id'),
                auto_refresh_token=sp_config.get('auto_refresh_token'),
                toolkit_id=toolkit_id,
                toolkit_name=toolkit_name,
                client_id=sp_config.get('client_id'),
                # An admin-managed app's secret stays server-side: not even a masked copy
                client_secret=None if sp_config.get('oauth_app_id') else sp_config.get('client_secret'),
                oauth_app_id=sp_config.get('oauth_app_id'),
            )
            raise exc

        # After the checks above: the token lookup and the sign-in prompt keep the URL the user typed, while
        # every request goes to the real site
        if 'site_url' in wrapper_payload:
            wrapper_payload['site_url'] = portal_site_url(wrapper_payload['site_url'])
        # #7918: a signed-in run gets only the access token; app-only auth still needs its client secret
        if wrapper_payload.get('token') or sp_config.get('saved_login') or sp_config.get('oauth_discovery_endpoint'):
            drop_login_secrets(wrapper_payload, 'sharepoint_configuration')
        else:
            wrapper_payload.pop('refresh_token', None)
        sharepoint_api_wrapper = wrapper_class(**wrapper_payload)
        available_tools = sharepoint_api_wrapper.get_available_tools()
        saved_login_notice = _saved_login_notice(sp_config, sharepoint_api_wrapper)
        tools = []
        for tool in available_tools:
            if selected_tools:
                if tool["name"] not in selected_tools:
                    continue
            elif tool["name"] in SHAREPOINT_OPT_IN_TOOLS:
                continue
            description = _tool_description(f"Sharepoint {sharepoint_api_wrapper.site_url}\n{saved_login_notice}",
                                            tool['description'] or "",
                                            f"\nToolkit: {toolkit_name}" if toolkit_name else "")
            tools.append(BaseAction(
                api_wrapper=sharepoint_api_wrapper,
                name=tool["name"],
                description=description,
                args_schema=tool["args_schema"],
                metadata={TOOLKIT_NAME_META: toolkit_name, TOOLKIT_TYPE_META: name, TOOL_NAME_META: tool["name"]} if toolkit_name else {TOOL_NAME_META: tool["name"]}
            ))
        return cls(tools=tools)

    def get_tools(self):
        return self.tools
