from typing import Annotated, List, Literal, Optional

from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import BaseModel, BeforeValidator, Field, create_model

import requests

from ...elitea_base import filter_missconfigured_index_tools
from ....configurations.ado import AdoConfiguration
from ....configurations.pgvector import PgVectorConfiguration
from ...common_tooltips import get_credentials_tooltip, PGVECTOR_CONFIGURATION_TOOLTIP, EMBEDDING_MODEL_TOOLTIP
from ...base.tool import BaseAction
from .repos_wrapper import ReposApiWrapper, normalize_repositories
from ..utils import ado_runtime_config, check_organization_access
from ...utils import check_connection_response, normalize_base_url
from ....runtime.utils.constants import TOOLKIT_NAME_META, TOOL_NAME_META, TOOLKIT_TYPE_META

name = "ado_repos"


def get_toolkit(tool) -> BaseToolkit:
    return AzureDevOpsReposToolkit().get_toolkit(
        selected_tools=tool['settings'].get('selected_tools', []),
        ado_configuration=ado_runtime_config(tool['settings']['ado_configuration'], tool['settings'].get('tokens')),
        project=tool['settings'].get('project'),
        repository_id=tool['settings'].get('repository_id'),
        limit=tool['settings'].get('limit', 5),
        base_branch=tool['settings'].get('base_branch', "main"),
        active_branch=tool['settings'].get('active_branch', "main"),
        toolkit_name=tool.get('toolkit_name', ''),
        pgvector_configuration=tool['settings'].get('pgvector_configuration', {}),
        embedding_model=tool['settings'].get('embedding_model'),
        collection_name=tool['toolkit_name'],
        elitea=tool['settings'].get('elitea', None),
        llm=tool['settings'].get('llm', None),
    )

def get_tools(tool):
    return get_toolkit(tool).get_tools()

class AzureDevOpsReposToolkit(BaseToolkit):
    tools: List[BaseTool] = []

    @staticmethod
    def toolkit_config_schema() -> BaseModel:
        available_tools = ReposApiWrapper.model_construct().get_available_tools()
        selected_tools = {x['name']: x['args_schema'].schema() for x in available_tools}
        tool_groups = {x['name']: x['group'] for x in available_tools if x.get('group')}
        m = create_model(
            name,
            ado_configuration=(AdoConfiguration, Field(description=get_credentials_tooltip("Azure DevOps"), default=None,
                                                       json_schema_extra={'configuration_types': ['ado']})),
            project=(Optional[str], Field(default=None, description="Default ADO project; leave empty to let each tool call name the project")),
            # BeforeValidator keeps configurations saved as a single string valid
            repository_id=(Annotated[List[str], BeforeValidator(normalize_repositories)], Field(
                default_factory=list,
                title="Repositories",
                description="One or several repositories of the project, as IDs or names "
                            "separated by commas (for example: my-service, my-service-tests). "
                            "The agent can target any of them in a single tool call and uses the "
                            "first one when a call does not name a repository. Leave the field "
                            "empty to allow every repository of the project.",
            )),
            base_branch=(Optional[str], Field(default="main", title="Base branch", description="ADO base branch (e.g., main)")),
            active_branch=(Optional[str], Field(default="main", title="Active branch", description="ADO active branch (e.g., main)")),

            # indexer settings
            pgvector_configuration=(Optional[PgVectorConfiguration], Field(default=None, description=PGVECTOR_CONFIGURATION_TOOLTIP, json_schema_extra={'configuration_types': ['pgvector']})),
            # embedder settings
            embedding_model=(Optional[str], Field(default=None, description=EMBEDDING_MODEL_TOOLTIP, json_schema_extra={'configuration_model': 'embedding'})),

            selected_tools=(List[Literal[tuple(selected_tools)]], Field(default=[], json_schema_extra={'args_schemas': selected_tools, 'tool_groups': tool_groups})),
            __config__={
                'json_schema_extra': {
                    'metadata': {
                        "label": "ADO repos",
                        "icon_url": "ado-repos-icon.svg",
                        "categories": ["code repositories"],
                        "extra_categories": ["code", "repository", "version control"],
                        "sections": {
                            "auth": {
                                "required": True,
                                "subsections": [
                                    {
                                        "name": "Token",
                                        "fields": ["token"]
                                    }
                                ]
                            }
                        },
                        "configuration_group": {
                            "name": "ado",
                        }
                    }
                }
            }
        )

        @check_connection_response
        def check_connection(self):
            ado_config = self.ado_configuration
            if not ado_config:
                raise ValueError("ADO configuration is required")
            project = self.project
            token = ado_config.token.get_secret_value() if ado_config.token else ""
            if not project:
                return check_organization_access(normalize_base_url(ado_config.organization_url), token)
            # Without a configured repository the project repository list still proves access
            repository_path = f'/{self.repository_id[0]}' if self.repository_id else ''
            response = requests.get(
                f'{normalize_base_url(ado_config.organization_url)}/{project}/_apis/git/repositories{repository_path}?api-version=7.0',
                headers={'Authorization': f'Bearer {token}'},
                timeout=5
            )
            return response

        m.check_connection = check_connection
        return m

    @classmethod
    @filter_missconfigured_index_tools
    def get_toolkit(cls, selected_tools: list[str] | None = None, toolkit_name: Optional[str] = None, **kwargs):
        from os import environ

        if not environ.get("AZURE_DEVOPS_CACHE_DIR", None):
            environ["AZURE_DEVOPS_CACHE_DIR"] = "/tmp/.azure-devops"
        if selected_tools is None:
            selected_tools = []

        wrapper_payload = {
            **kwargs,
            **kwargs['ado_configuration'],
            **(kwargs.get('pgvector_configuration') or {}),
        }
        azure_devops_repos_wrapper = ReposApiWrapper(**wrapper_payload)
        available_tools = azure_devops_repos_wrapper.get_available_tools()
        instance_info = f"\nADO instance: {azure_devops_repos_wrapper.organization_url}/{azure_devops_repos_wrapper.project or ''}"
        repositories = azure_devops_repos_wrapper.repositories
        if repositories:
            instance_info += f"\nRepositories: {', '.join(repositories)}"
            if len(repositories) > 1:
                instance_info += f" (default: {repositories[0]})"
        tools = []
        for tool in available_tools:
            if selected_tools:
                if tool["name"] not in selected_tools:
                    continue
            description = tool["description"] + instance_info
            if toolkit_name:
                description = f"{description}\nToolkit: {toolkit_name}"
            description = description[:1000]
            tools.append(
                BaseAction(
                    api_wrapper=azure_devops_repos_wrapper,
                    name=tool["name"],
                    description=description,
                    args_schema=tool["args_schema"],
                    metadata={TOOLKIT_NAME_META: toolkit_name, TOOLKIT_TYPE_META: name, TOOL_NAME_META: tool["name"]} if toolkit_name else {TOOL_NAME_META: tool["name"]}
                )
            )
        return cls(tools=tools)

    def get_tools(self):
        return self.tools
