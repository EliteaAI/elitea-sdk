from typing import List, Literal, Optional

import requests
from langchain_community.agent_toolkits.base import BaseToolkit
from langchain_core.tools import BaseTool
from pydantic import create_model, BaseModel, ConfigDict, Field

from .api_wrapper import ConfluenceAPIWrapper
from ..base.tool import BaseAction
from ..elitea_base import filter_missconfigured_index_tools
from ..utils import parse_list, check_connection_response
from ...configurations.confluence import ConfluenceConfiguration, _hosting_to_cloud
from ..common_tooltips import get_credentials_tooltip, PGVECTOR_CONFIGURATION_TOOLTIP, EMBEDDING_MODEL_TOOLTIP
from ...configurations.pgvector import PgVectorConfiguration
from langchain_core.tools import ToolException
from ...configurations.atlassian_oauth import oauth_api_base
from ...runtime.utils.auth_refresh import RUNTIME_HIDDEN_LOGIN_FIELDS, injected_token
from ...runtime.utils.constants import TOOLKIT_NAME_META, TOOL_NAME_META, TOOLKIT_TYPE_META

name = "confluence"

def get_toolkit(tool):
    settings = tool['settings']
    confluence_configuration = settings['confluence_configuration']

    # Resolve cloud from credential hosting first, then fall back to toolkit-level cloud
    # (toolkit-level cloud takes precedence during the transition period)
    toolkit_cloud = settings.get('cloud')
    if toolkit_cloud is not None:
        cloud = toolkit_cloud
    else:
        hosting = confluence_configuration.get('hosting', 'Auto') if isinstance(confluence_configuration, dict) else getattr(confluence_configuration, 'hosting', 'Auto')
        base_url = confluence_configuration.get('base_url') if isinstance(confluence_configuration, dict) else getattr(confluence_configuration, 'base_url', None)
        cloud = _hosting_to_cloud(hosting, base_url)

    confluence_configuration = _with_injected_login(confluence_configuration, settings.get('tokens'))
    return ConfluenceToolkit().get_toolkit(
        selected_tools=settings.get('selected_tools', []),
        space=settings.get('space_key', settings.get('space', None)),
        cloud=cloud,
        api_version=settings.get('api_version', 'Auto'),
        confluence_configuration=confluence_configuration,
        limit=settings.get('limit', 5),
        labels=parse_list(settings.get('labels', None)),
        custom_headers=settings.get('custom_headers', {}),
        additional_fields=settings.get('additional_fields', []),
        verify_ssl=settings.get('verify_ssl', True),
        elitea=settings.get('elitea'),
        llm=settings.get('llm', None),
        toolkit_name=tool.get('toolkit_name'),
        # indexer settings
        pgvector_configuration=settings.get('pgvector_configuration', {}),
        collection_name=str(tool['toolkit_name']),
        doctype='doc',
        embedding_model=settings.get('embedding_model'),
        vectorstore_type="PGVector"
    )

def _with_injected_login(config, tokens):
    """Sign in with Atlassian (#7921): the platform's access token as Bearer, Cloud via api.atlassian.com."""
    if not isinstance(config, dict) or not config.get('oauth_app_id'):
        return config
    config = {k: v for k, v in config.items() if k not in RUNTIME_HIDDEN_LOGIN_FIELDS}
    access_token = injected_token(tokens, config.get('configuration_uuid'))
    if not access_token:
        raise ToolException("Confluence: not signed in. Open the credential and use Sign in with Atlassian.")
    config.update(token=access_token, username=None, api_key=None,
                  oauth_api_base=oauth_api_base('confluence', config.get('base_url'), config.get('cloud_id')))
    return config


def get_tools(tool):
    return get_toolkit(tool).get_tools()


class ConfluenceToolkit(BaseToolkit):
    tools: List[BaseTool] = []

    @staticmethod
    def toolkit_config_schema() -> BaseModel:
        available_tools = ConfluenceAPIWrapper.model_construct().get_available_tools()
        selected_tools = {x['name']: x['args_schema'].schema() for x in available_tools}
        tool_groups = {x['name']: x['group'] for x in available_tools if x.get('group')}

        @check_connection_response
        def check_connection(self):
            # Normalize base URL and construct API endpoint
            normalized_url = self.base_url.rstrip('/')
            cloud = getattr(self, 'cloud', True)

            # For cloud instances, ensure /wiki is present in the API path
            # Self-hosted instances may use different paths (e.g., /confluence)
            if cloud:
                # Check if base_url already includes /wiki
                if normalized_url.endswith('/wiki'):
                    url = normalized_url + '/rest/api/user/current'
                else:
                    url = normalized_url + '/wiki/rest/api/user/current'
            else:
                # For self-hosted, append /rest/api/user/current directly
                url = normalized_url + '/rest/api/user/current'

            headers = {'Accept': 'application/json'}
            auth = None
            confluence_config = self.confluence_configuration or {}
            token = confluence_config.get('token')
            username = confluence_config.get('username')
            api_key = confluence_config.get('api_key')

            if confluence_config.get('oauth_app_id'):
                token = confluence_config.get('access_token') or token
                if confluence_config.get('cloud_id'):
                    url = oauth_api_base('confluence', normalized_url, confluence_config.get('cloud_id')) + '/rest/api/user/current'
            if token:
                headers['Authorization'] = f'Bearer {token}'
            elif username and api_key:
                auth = (username, api_key)
            else:
                raise ValueError('Confluence connection requires either token or username+api_key')
            response = requests.get(url, headers=headers, auth=auth, timeout=5, verify=getattr(self, 'verify_ssl', True))
            return response

        model = create_model(
            name,
            space_key=(Optional[str], Field(
                description="Optional. Enter the Confluence space key, not its display name, to restrict this "
                            "toolkit to one space. Leave empty to allow access to all spaces available to the "
                            "configured Confluence account. Agents, pipelines, and indexes can select a space "
                            "within this scope. You can find the key in the space URL, for example "
                            "/spaces/KEY/ or /display/KEY/.",
                default=None
            )),
            api_version=(Literal['Auto', '1', '2'], Field(
                description="REST API version used to create pages and by execute_generic_confluence. "
                        "The other tools still use v1.\n\n"
                        "• **Auto** (default) — automatically selected based on the Hosting setting "
                        "in the linked credential (Cloud → V2, Server → V1)\n"
                        "• **V2** — Confluence Cloud REST API v2 (`/wiki/api/v2`). Cloud-only; "
                        "uses storage / atlas_doc_format body representation and cursor-based pagination\n"
                        "• **V1** — Legacy Confluence REST API v1 (`/rest/api`). Required for "
                        "Confluence Server / Data Center. Do not use it on Cloud: Atlassian is removing it there, and "
                        "removed endpoints answer HTTP 410\n\n"
                        "⚠️ Confluence does not provide a public API v3. Selecting v2 against a "
                        "Server/Data Center instance will fail.",
                default="Auto"
            )),
            limit=(int, Field(
                description="Maximum number of pages to retrieve per individual API request.\n"
                            "Controls the page size of each call — does not limit the total number of pages retrieved.\n"
                            "(Default: 5)",
                default=5, gt=0
            )),
            labels=(Optional[str], Field(
                description="Filter content retrieval to pages that have specific Confluence labels.\n"
                            "Comma-separated list, no spaces around commas.\n"
                            "Example: `meeting-notes,documentation,project-alpha`\n"
                            "(Optional — leave empty to retrieve all content without label filtering)",
                default=None,
                examples="elitea,elitea;another-label"
            )),
            max_pages=(int, Field(
                description="Maximum total number of pages to retrieve across all paginated requests.\n"
                            "Prevents excessive data retrieval for large Confluence spaces.\n"
                            "(Default: 10)",
                default=10, gt=0
            )),
            number_of_retries=(int, Field(
                description="How many times the toolkit should automatically retry a failed API request "
                            "before reporting an error.\n"
                            "Useful for handling transient network issues or temporary Confluence unavailability.\n"
                            "(Default: 2)",
                default=2, ge=0
            )),
            min_retry_seconds=(int, Field(
                description="Minimum number of seconds to wait before attempting a retry after a failure.\n"
                            "Acts as the lower bound of the retry backoff interval.\n"
                            "(Default: 10)",
                default=10, ge=0
            )),
            max_retry_seconds=(int, Field(
                description="Maximum number of seconds to wait between retry attempts.\n"
                            "Acts as the upper bound of the retry backoff interval.\n"
                            "Retries will not wait longer than this value regardless of attempt number.\n"
                            "(Default: 60)",
                default=60, ge=0
            )),
            # optional field for custom headers as dictionary
            custom_headers=(Optional[dict], Field(
                description="Optional additional HTTP headers to include with every API request.\n"
                            "Useful for custom authentication, routing, or proxy requirements.\n"
                            "Must be valid JSON format.\n"
                            "Example: `{\"X-Custom-Header\": \"value\", \"X-Tenant-ID\": \"my-org\"}`\n"
                            "(Optional — leave empty if not required)",
                default={}
            )),
            confluence_configuration=(ConfluenceConfiguration, Field(description=get_credentials_tooltip("Confluence"), json_schema_extra={'configuration_types': ['confluence']})),
            pgvector_configuration=(Optional[PgVectorConfiguration], Field(default = None,
                                                                           description=PGVECTOR_CONFIGURATION_TOOLTIP,
                                                                           json_schema_extra={'configuration_types': ['pgvector']})),
            # embedder settings
            embedding_model=(Optional[str], Field(default=None, description=EMBEDDING_MODEL_TOOLTIP, json_schema_extra={'configuration_model': 'embedding'})),

            selected_tools=(List[Literal[tuple(selected_tools)]],
                            Field(default=[], json_schema_extra={'args_schemas': selected_tools, 'tool_groups': tool_groups})),
            __config__=ConfigDict(json_schema_extra={
                'metadata': {
                    "label": "Confluence",
                    "icon_url": None,
                    "categories": ["documentation"],
                    "extra_categories": ["confluence", "wiki", "knowledge base", "documentation", "atlassian"]
                }
            })
        )
        model.check_connection = check_connection
        return model

    @classmethod
    @filter_missconfigured_index_tools
    def get_toolkit(cls, selected_tools: list[str] | None = None, toolkit_name: Optional[str] = None, **kwargs):
        if selected_tools is None:
            selected_tools = []
        wrapper_payload = {
            **kwargs,
            # TODO use confluence_configuration fields
            **kwargs['confluence_configuration'],
            **(kwargs.get('pgvector_configuration') or {}),
        }
        confluence_api_wrapper = ConfluenceAPIWrapper(**wrapper_payload)
        available_tools = confluence_api_wrapper.get_available_tools()
        tools = []
        for tool in available_tools:
            if selected_tools:
                if tool["name"] not in selected_tools:
                    continue
            description = tool["description"]
            if toolkit_name:
                description = f"Toolkit: {toolkit_name}\n{description}"
            if confluence_api_wrapper.space:
                description = f"Confluence space: {confluence_api_wrapper.space} (toolkit is restricted to this space)\n{description}"
            description = description[:1000]
            tools.append(BaseAction(
                api_wrapper=confluence_api_wrapper,
                name=tool["name"],
                description=description,
                args_schema=tool["args_schema"],
                metadata={TOOLKIT_NAME_META: toolkit_name, TOOLKIT_TYPE_META: name, TOOL_NAME_META: tool["name"]} if toolkit_name else {TOOL_NAME_META: tool["name"]}
            ))
        return cls(tools=tools)

    def get_tools(self):
        return self.tools
