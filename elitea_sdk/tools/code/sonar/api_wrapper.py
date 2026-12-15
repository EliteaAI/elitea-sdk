import json
import traceback
from json import JSONDecodeError
from typing import Any, Optional, Dict

import requests
from langchain_core.tools import ToolException
from pydantic import create_model, Field, PrivateAttr, model_validator, SecretStr

from ...elitea_base import BaseToolApiWrapper
from ...utils import normalize_base_url
from ...utils.tool_groups import tool_group, with_tool_groups


class SonarApiWrapper(BaseToolApiWrapper):
    url: str
    sonar_token: SecretStr
    sonar_project_name: str
    _client: Optional[requests.Session] = PrivateAttr()

    @model_validator(mode='before')
    @classmethod
    def validate_toolkit(cls, values):
        url = normalize_base_url(values.get('url'))
        sonar_token = values.get('sonar_token')
        sonar_project_name = values.get('sonar_project_name')
        if not url or not sonar_token or not sonar_project_name:
            raise ValueError("SonarQube credentials are not provided properly.")
        values['url'] = url
        return values

    @model_validator(mode='after')
    def connect_client(self):
        """Build this instance's SonarQube session; on the class, the last toolkit built would replace the client of every other one (#7987)."""
        self._client = requests.Session()
        self._client.auth = (self.sonar_token.get_secret_value(), '')
        return self

    @tool_group('read')
    def get_sonar_data(self, relative_url: str, params: str = None) -> str:
        """
        SonarQube Tool for interacting with the SonarQube REST API.
        Required parameter: The relative URI for SONAR REST API.
        URI must start with a forward slash and '/api/issues/search..'.
        Do not include query parameters in the URL, they must be provided separately in 'params'.
        """
        payload_params = self.parse_payload_params(params)
        payload_params['componentKeys'] = self.sonar_project_name
        response = self._client.get(
            url=f"{self.url}/{relative_url.lstrip('/')}",
            params=payload_params
        )
        response.raise_for_status()
        return response.json()

    @staticmethod
    def parse_payload_params(params: Optional[str] = None) -> Dict[str, Any]:
        if params:
            try:
                return json.loads(params)
            except JSONDecodeError:
                stacktrace = traceback.format_exc()
                raise ToolException(f"Sonar tool exception. Passed params are not valid JSON. {stacktrace}")
        return {}

    @with_tool_groups
    def get_available_tools(self):
        return [
            {
                "name": "get_sonar_data",
                "description": self.get_sonar_data.__doc__,
                "args_schema": create_model(
                    "SonarToolInput",
                    relative_url=(str, Field(description="The relative URI for SONAR REST API.")),
                    params=(Optional[str], Field(default=None, description="Optional JSON of parameters to be sent in request body or query params."))
                ),
                "ref": self.get_sonar_data,
            }
        ]