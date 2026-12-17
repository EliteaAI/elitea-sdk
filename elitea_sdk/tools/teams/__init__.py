"""Microsoft Teams toolkit for elitea-sdk.

Provides chat and channel messaging via Microsoft Graph API with OAuth authentication.
"""

import logging
from typing import List, Literal, Optional

from langchain_core.tools import BaseToolkit, BaseTool
from pydantic import BaseModel, ConfigDict, Field, create_model

from .api_wrapper import TeamsApiWrapper
from ..base.tool import BaseAction
from ...configurations.teams import TeamsConfiguration
from ..common_tooltips import get_credentials_tooltip
from ...runtime.utils.auth_refresh import drop_login_secrets

logger = logging.getLogger(__name__)

__all__ = ["TeamsApiWrapper", "TeamsToolkit", "get_tools"]

name = "teams"


def get_tools(tool):
    """Entry point for toolkit loading from tools/__init__.py"""
    return (TeamsToolkit()
            .get_toolkit(
        selected_tools=tool['settings'].get('selected_tools', []),
        teams_configuration=tool['settings'].get('teams_configuration', {}),
        tokens=tool['settings'].get('tokens', {}),
        toolkit_name=tool.get('toolkit_name'),
        toolkit_id=tool.get('id'),
        llm=tool['settings'].get('llm'),
        elitea=tool['settings'].get('elitea', None),
    )
            .get_tools())


class TeamsToolkit(BaseToolkit):
    """Microsoft Teams toolkit for chat and channel messaging via Microsoft Graph API."""

    tools: List[BaseTool] = []

    @staticmethod
    def toolkit_config_schema() -> BaseModel:
        """Return the configuration schema for this toolkit."""
        available_tools = TeamsApiWrapper.model_construct().get_available_tools()
        selected_tools = {x['name']: x['args_schema'].model_json_schema() if x.get('args_schema') else {} for x in available_tools}
        tool_groups = {x['name']: x['group'] for x in available_tools if x.get('group')}

        return create_model(
            name,
            teams_configuration=(
                TeamsConfiguration,
                Field(
                    description=get_credentials_tooltip("Teams"),
                    json_schema_extra={'configuration_types': ['teams']}
                )
            ),
            selected_tools=(
                List[Literal[tuple(selected_tools)]],
                Field(default=[], json_schema_extra={'args_schemas': selected_tools, 'tool_groups': tool_groups})
            ),
            __config__=ConfigDict(json_schema_extra={
                'metadata': {
                    "label": "Teams",
                    "icon_url": "teams.svg",
                    "categories": ["office"],
                    "extra_categories": ["microsoft", "teams", "chat", "messaging", "communication"]
                }
            })
        )

    @classmethod
    def get_toolkit(
        cls,
        selected_tools: Optional[List[str]] = None,
        toolkit_name: Optional[str] = None,
        **kwargs
    ):
        """Create and return a TeamsToolkit instance."""
        if selected_tools is None:
            selected_tools = []

        toolkit_id = kwargs.get('toolkit_id')

        teams_config = kwargs.get('teams_configuration', {})

        wrapper_payload = {
            **kwargs,
            **teams_config,
            'toolkit_name': toolkit_name,
        }

        if kwargs.get('tokens') and teams_config.get('oauth_discovery_endpoint'):
            logger.debug("Teams configuration includes OAuth discovery endpoint")

            # Only a token issued to this credential's client (it may have moved to an admin app)
            from ...configurations.oauth_app_mode import token_for_credential
            token_data = token_for_credential(kwargs['tokens'], teams_config)

            if token_data:
                if isinstance(token_data, dict):
                    wrapper_payload['token'] = token_data.get('access_token')
                else:
                    wrapper_payload['token'] = token_data

        # Proactive OAuth guard (same as SharePoint / Outlook): surface a clean login
        # prompt instead of failing deep inside a tool call.
        if teams_config.get('oauth_discovery_endpoint') and not wrapper_payload.get('token'):
            logger.debug("Teams OAuth mode active but no token found — raising McpAuthorizationRequired.")
            raise TeamsConfiguration._build_mcp_authorization_required(
                message=(
                    "Teams requires OAuth authorization. "
                    "Please complete the OAuth flow to obtain an access token."
                ),
                oauth_discovery_endpoint=teams_config['oauth_discovery_endpoint'],
                scopes=teams_config.get('scopes'),
                configuration_uuid=teams_config.get('configuration_uuid'),
                configuration_project_id=teams_config.get('configuration_project_id'),
                toolkit_id=toolkit_id,
                toolkit_name=toolkit_name,
                client_id=teams_config.get('client_id'),
                # An admin-managed app's secret stays server-side: not even a masked copy
                client_secret=None if teams_config.get('oauth_app_id') else teams_config.get('client_secret'),
                oauth_app_id=teams_config.get('oauth_app_id'),
                auto_refresh_token=teams_config.get('auto_refresh_token'),
            )

        # #7918: the login stays in the platform; only the access token reaches the run
        drop_login_secrets(wrapper_payload, 'teams_configuration')
        wrapper = TeamsApiWrapper(**wrapper_payload)

        available_tools_list = wrapper.get_available_tools()

        if selected_tools:
            selected_set = set(selected_tools)
            available_tools_list = [t for t in available_tools_list if t["name"] in selected_set]

        tools = []
        for tool_info in available_tools_list:
            tool = BaseAction(
                api_wrapper=wrapper,
                name=tool_info["name"],
                description=tool_info["description"],
                args_schema=tool_info.get("args_schema"),
            )
            tools.append(tool)

        return cls(tools=tools)

    def get_tools(self) -> List[BaseTool]:
        """Return list of tools in this toolkit."""
        return self.tools
