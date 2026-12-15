from typing import Any, Optional, Dict, Union

import requests
from azure.identity import ClientSecretCredential
from azure.mgmt.resource import ResourceManagementClient
from pydantic import model_validator, create_model, Field, PrivateAttr, SecretStr

from ...elitea_base import BaseToolApiWrapper
from ...utils.tool_groups import tool_group, with_tool_groups

ERROR_PREFIX = 'Error:'

class AzureApiWrapper(BaseToolApiWrapper):
    subscription_id: str
    tenant_id: str
    client_id: str
    client_secret: SecretStr
    _credentials: Optional[ClientSecretCredential] = PrivateAttr()
    _client: Optional[ResourceManagementClient] = PrivateAttr()

    @model_validator(mode='before')
    @classmethod
    def validate_toolkit(cls, values):
        return values

    @model_validator(mode='after')
    def connect_client(self):
        """Build this instance's Azure credentials and client; on the class, the last toolkit built would replace the client of every other one (#7987)."""
        self._credentials = ClientSecretCredential(tenant_id=self.tenant_id, client_id=self.client_id,
                                                   client_secret=self.client_secret.get_secret_value())
        self._client = ResourceManagementClient(self._credentials, self.subscription_id)
        return self

    @tool_group('execute')
    def execute(self, method: str, url: str, optional_args: Optional[Union[str, Dict[str, Any]]] = None):
        """ Executes an HTTP request to the Azure Resource Management REST API """
        request_args = self.json_query_load(optional_args)
        if url:
            if self.bad_domain(url):
                return self.bad_domain(url)
        else:
            return f"{ERROR_PREFIX} No url provided."
        token = self._credentials.get_token('https://management.azure.com/.default')
        headers = {
            'Authorization': 'Bearer ' + token.token,
        }
        if request_args is not None and 'headers' in request_args:
            request_args['headers'].update(headers)
        else:
            if request_args is None:
                request_args = {}
            request_args['headers'] = headers
        try:
            response = requests.request(method=method, url=url, **request_args)
            if response.status_code < 400:
                return str(response.text)
            else:
                return f"{ERROR_PREFIX} {response.status_code}, {response.text}"
        except Exception:
            return f"{ERROR_PREFIX} request failed"

    @tool_group('read')
    def azure_integration_healthcheck(self):
        """ Tests the integration with Azure by trying to access the resource groups with the provided credentials """
        try:
            resource_groups_url = f'https://management.azure.com/subscriptions/{self.subscription_id}/resourcegroups?api-version=2021-04-01'
            response = self.execute('GET', resource_groups_url)
            if response.startswith(ERROR_PREFIX):
                return False, response
        except Exception as e:
            return False, str(e)
        return True, ''

    @with_tool_groups
    def get_available_tools(self):
        return [
            {
                "name": "execute",
                "description": self.execute.__doc__,
                "args_schema": create_model(
                    "ExecuteModel",
                    method=(str, Field(description="The HTTP method to use for the request (GET, POST, PUT, DELETE, etc.). Required parameter.")),
                    url=(str, Field(description="Required parameter: always has FQDN part and protocol for Azure Resource Management REST API.")),
                    optional_args=(Optional[Union[str, Dict[str, Any]]], Field(description="Optional, valid json ONLY! No comments allowed. JSON object to be sent in request with possible keys: 'data', 'headers', 'files'.", default=None)),
                ),
                "ref": self.execute,
            },
            {
                "name": "azure_integration_healthcheck",
                "description": self.azure_integration_healthcheck.__doc__,
                "args_schema": create_model(
                    "AzureIntegrationHealthcheckModel",
                ),
                "ref": self.azure_integration_healthcheck,
            }
        ]