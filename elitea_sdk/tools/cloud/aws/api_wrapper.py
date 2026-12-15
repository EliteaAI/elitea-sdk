from typing import Optional, Dict, Any, Union

import boto3
from botocore.config import Config
from pydantic import Field, PrivateAttr, create_model, model_validator, SecretStr

from ...elitea_base import BaseToolApiWrapper
from ...utils.tool_groups import tool_group, with_tool_groups


class AWSToolConfig(BaseToolApiWrapper):
    region: str
    access_key_id: Optional[str] = None
    secret_access_key: Optional[SecretStr] = None
    _client: Optional[boto3.client] = PrivateAttr()

    @model_validator(mode='before')
    @classmethod
    def validate_toolkit(cls, values):
        return values

    @model_validator(mode='after')
    def connect_client(self):
        """Build this instance's AWS client; on the class, the last toolkit built would replace the client of every other one (#7987)."""
        self._client = boto3.client(
            'service',
            aws_access_key_id=self.access_key_id,
            aws_secret_access_key=(self.secret_access_key.get_secret_value() if self.secret_access_key else None),
            config=Config(region_name=self.region)
        )
        return self

    @tool_group('execute')
    def execute_aws(self, query: Union[str, Dict[str, Any]]):
        """Execute AWS service method based on the provided query"""
        loaded = self.json_query_load(query)
        if 'service' in loaded:
            api_instance = self._client(service=loaded["service"])
            return getattr(api_instance, loaded["method_name"])(**loaded["method_arguments"])

    def json_query_load(self, query: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        if isinstance(query, str):
            import json
            return json.loads(query)
        return query

    @with_tool_groups
    def get_available_tools(self):
        return [
            {
                "name": "execute_aws",
                "ref": self.execute_aws,
                "description": self.execute_aws.__doc__,
                "args_schema": create_model(
                    "AWSExecuteModel",
                    query=(Union[str, Dict[str, Any]], Field(description="Query to execute AWS service method"))
                ),
            }
        ]