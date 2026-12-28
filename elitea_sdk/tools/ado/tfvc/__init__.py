from typing import List, Literal, Optional

import requests
from langchain_core.tools import BaseTool, BaseToolkit, ToolException
from pydantic import BaseModel, Field, create_model

from .tfvc_wrapper import TfvcApiWrapper, server_path
from ..utils import ado_runtime_config, check_organization_access, normalize_project, toolkit_check_token
from ...base.tool import BaseAction
from ...common_tooltips import get_credentials_tooltip
from ...utils import check_connection_response, normalize_base_url
from ....configurations.ado import AdoConfiguration
from ....runtime.utils.constants import TOOL_NAME_META, TOOLKIT_NAME_META, TOOLKIT_TYPE_META

name = "ado_tfvc"


def get_tools(tool):
    settings = tool['settings']
    return AzureDevOpsTfvcToolkit.get_toolkit(
        selected_tools=settings.get('selected_tools', []),
        ado_configuration=ado_runtime_config(settings['ado_configuration'], settings.get('tokens')),
        project=settings.get('project'),
        root_path=settings.get('root_path'),
        elitea=settings.get('elitea'),
        toolkit_name=tool.get('toolkit_name', ''),
    ).get_tools()


class AzureDevOpsTfvcToolkit(BaseToolkit):
    tools: List[BaseTool] = []

    @staticmethod
    def toolkit_config_schema() -> BaseModel:
        available_tools = TfvcApiWrapper.model_construct().get_available_tools()
        selected_tools = {x['name']: x['args_schema'].model_json_schema() for x in available_tools}
        tool_groups = {x['name']: x['group'] for x in available_tools if x.get('group')}
        m = create_model(
            name,
            ado_configuration=(AdoConfiguration, Field(description=get_credentials_tooltip("Azure DevOps"), json_schema_extra={'configuration_types': ['ado']})),
            project=(Optional[str], Field(default=None, description="Default ADO project; leave empty to let each tool call name the project")),
            root_path=(Optional[str], Field(default=None, description="Server path the tools are limited to, e.g. $/Project/Main. The whole project when empty.")),
            selected_tools=(List[Literal[tuple(selected_tools)]],
                            Field(default=[], json_schema_extra={'args_schemas': selected_tools, 'tool_groups': tool_groups})),
            __config__={
                'json_schema_extra': {
                    'metadata': {
                        "label": "ADO TFVC",
                        "icon_url": "ado-repos-icon.svg",
                        "categories": ["code repositories"],
                        "extra_categories": ["code", "repository", "version control", "tfvc", "tfs"],
                        "configuration_group": {"name": "ado"},
                    }
                }
            }
        )

        def check_connection(self):
            if not self.ado_configuration:
                raise ValueError("ADO configuration is required")
            url = normalize_base_url(self.ado_configuration.organization_url)
            token = toolkit_check_token(self.ado_configuration)
            project, root_path = normalize_project(self.project), normalize_project(self.root_path)
            if not project and not root_path:
                return check_connection_response(check_organization_access)(url, token)
            try:
                scope = server_path(root_path or f"$/{project}")
            except ToolException as e:
                return str(e)
            missing = f"No TFVC content in {f'root path {scope}' if root_path else f'project {project}'}"
            answer = {}

            @check_connection_response
            def request():
                answer['response'] = requests.get(
                    f"{url}/_apis/tfvc/items",
                    params={"scopePath": scope, "recursionLevel": "None", "api-version": "7.0"},
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=5,
                )
                return answer['response']

            error = request()
            response = answer.get('response')
            if response is not None and response.status_code in (400, 404):
                return missing
            if error is None and not response.json().get("value"):
                return missing
            return error

        m.check_connection = check_connection
        return m

    @classmethod
    def get_toolkit(cls, selected_tools: list[str] | None = None, toolkit_name: Optional[str] = None, **kwargs):
        wrapper = TfvcApiWrapper(**{**kwargs, **kwargs['ado_configuration']})
        metadata = {TOOLKIT_NAME_META: toolkit_name, TOOLKIT_TYPE_META: name} if toolkit_name else {}
        tools = []
        for tool in wrapper.get_available_tools():
            if selected_tools and tool["name"] not in selected_tools:
                continue
            description = f"{tool['description']}\nADO instance: {wrapper.organization_url}/{wrapper.project or ''}"
            if toolkit_name:
                description = f"{description}\nToolkit: {toolkit_name}"
            tools.append(BaseAction(
                api_wrapper=wrapper,
                name=tool["name"],
                description=description[:1000],
                args_schema=tool["args_schema"],
                metadata={**metadata, TOOL_NAME_META: tool["name"]},
            ))
        return cls(tools=tools)

    def get_tools(self):
        return self.tools
