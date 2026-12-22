from typing import Dict, List, Literal, Optional

from requests.auth import HTTPBasicAuth

from .api_wrapper import BitbucketAPIWrapper
from .auth import NOT_SIGNED_IN, with_injected_login
from langchain_core.tools import BaseToolkit
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, ConfigDict, create_model

from ..base.tool import BaseAction
from ..elitea_base import filter_missconfigured_index_tools
from ..utils import clean_string, get_max_toolkit_length, check_connection_response, normalize_base_url
from ...configurations.bitbucket import BitbucketConfiguration
from ...configurations.utils import url_host_matches_domain
from ...configurations.pgvector import PgVectorConfiguration
from ..common_tooltips import get_credentials_tooltip, PGVECTOR_CONFIGURATION_TOOLTIP, EMBEDDING_MODEL_TOOLTIP
import requests
from ...runtime.utils.constants import TOOLKIT_NAME_META, TOOL_NAME_META, TOOLKIT_TYPE_META


name = "bitbucket"


def get_toolkit(tool):
    return EliteABitbucketToolkit.get_toolkit(
        selected_tools=tool['settings'].get('selected_tools', []),
        project=tool['settings'].get('project'),
        repository=tool['settings'].get('repository'),
        bitbucket_configuration=with_injected_login(tool['settings']['bitbucket_configuration'],
                                                    tool['settings'].get('tokens')),
        branch=tool['settings'].get('branch') or 'main',
        cloud=tool['settings'].get('cloud'),
        llm=tool['settings'].get('llm', None),
        elitea=tool['settings'].get('elitea', None),
        pgvector_configuration=tool['settings'].get('pgvector_configuration', {}),
        collection_name=str(tool['toolkit_name']),
        doctype='code',
        embedding_model=tool['settings'].get('embedding_model'),
        toolkit_name=tool.get('toolkit_name')
    )

def get_tools(tool):
    return get_toolkit(tool).get_tools()


class EliteABitbucketToolkit(BaseToolkit):
    tools: List[BaseTool] = []

    @staticmethod
    def toolkit_config_schema() -> BaseModel:
        available_tools = BitbucketAPIWrapper.model_construct().get_available_tools()
        selected_tools = {x['name']: x['args_schema'].schema() for x in available_tools}
        tool_groups = {x['name']: x['group'] for x in available_tools if x.get('group')}
        m = create_model(
            name,
            project=(Optional[str], Field(default=None, description=(
                "Default project key/workspace; each call may name another"))),
            repository=(Optional[str], Field(default=None, description=(
                "Default repository; each call may name another"))),
            branch=(str, Field(description="Main branch", default="main")),
            cloud=(Optional[bool], Field(description="Hosting Option", default=None)),
            bitbucket_configuration=(BitbucketConfiguration, Field(description=get_credentials_tooltip("Bitbucket"), json_schema_extra={'configuration_types': ['bitbucket']})),
            pgvector_configuration=(Optional[PgVectorConfiguration], Field(default=None, description=PGVECTOR_CONFIGURATION_TOOLTIP, json_schema_extra={'configuration_types': ['pgvector']})),
            # embedder settings
            embedding_model=(Optional[str], Field(default=None, description=EMBEDDING_MODEL_TOOLTIP, json_schema_extra={'configuration_model': 'embedding'})),
            selected_tools=(List[Literal[tuple(selected_tools)]], Field(default=[], json_schema_extra={'args_schemas': selected_tools, 'tool_groups': tool_groups})),
            __config__=ConfigDict(json_schema_extra=
            {
                'metadata':
                    {
                        "label": "Bitbucket", "icon_url": "bitbucket-icon.svg",
                        "categories": ["code repositories"],
                        "extra_categories": ["bitbucket", "git", "repository", "code", "version control"],
                    }
            })
        )

        @check_connection_response
        def check_connection(self):
            bitbucket_config = self.bitbucket_configuration or {}
            url = normalize_base_url(bitbucket_config.get('url', ''))
            if bitbucket_config.get('oauth_app_id'):
                if not bitbucket_config.get('access_token'):
                    raise ValueError(NOT_SIGNED_IN)
                request_auth = {'headers': {'Authorization': f"Bearer {bitbucket_config['access_token']}"}}
            else:
                request_auth = {'auth': HTTPBasicAuth(bitbucket_config.get('username', ''),
                                                      bitbucket_config.get('password', ''))}

            cloud = self.cloud
            if cloud is None:
                cloud = url_host_matches_domain(url, "bitbucket.org")
            # Without a default repository the credentials are checked at account level.
            if self.project and self.repository:
                request_url = (f"{url}/2.0/repositories/{self.project}/{self.repository}" if cloud
                               else f"{url}/rest/api/1.0/projects/{self.project}/repos/{self.repository}")
            else:
                request_url = f"{url}/2.0/user" if cloud else f"{url}/rest/api/1.0/projects"
            response = requests.get(request_url, **request_auth)
            return response

        m.check_connection = check_connection
        return m

    @classmethod
    @filter_missconfigured_index_tools
    def get_toolkit(cls, selected_tools: list[str] | None = None, toolkit_name: Optional[str] = None, **kwargs):
        if selected_tools is None:
            selected_tools = []
        bitbucket_configuration = kwargs.get('bitbucket_configuration') or {}
        if kwargs.get('cloud') is None:
            # The url lives in the configuration, not in the toolkit settings.
            url = bitbucket_configuration.get('url') or kwargs.get('url')
            kwargs['cloud'] = url_host_matches_domain(url, "bitbucket.org")
        wrapper_payload = {
            **kwargs,
            # TODO use bitbucket_configuration fields
            **bitbucket_configuration,
            **(kwargs.get('pgvector_configuration') or {}),
        }
        bitbucket_api_wrapper = BitbucketAPIWrapper(**wrapper_payload)
        available_tools: List[Dict] = bitbucket_api_wrapper.get_available_tools()
        tools = []
        for tool in available_tools:
            if selected_tools:
                if tool['name'] not in selected_tools:
                    continue
            description = tool["description"]
            if bitbucket_api_wrapper.repository:
                description += f"\nrepo: {bitbucket_api_wrapper.repository}"
            if toolkit_name:
                description = f"{description}\nToolkit: {toolkit_name}"
            description = description[:1000]
            tools.append(BaseAction(
                api_wrapper=bitbucket_api_wrapper,
                name=tool["name"],
                description=description,
                args_schema=tool["args_schema"],
                metadata={TOOLKIT_NAME_META: toolkit_name, TOOLKIT_TYPE_META: name, TOOL_NAME_META: tool["name"]} if toolkit_name else {TOOL_NAME_META: tool["name"]}
            ))
        return cls(tools=tools)

    def get_tools(self):
        return self.tools
