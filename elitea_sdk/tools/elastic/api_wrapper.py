import json
from typing import Any, Optional

from pydantic import BaseModel, create_model, Field, model_validator, PrivateAttr

from ..elitea_base import BaseToolApiWrapper
from ..utils.tool_groups import tool_group, with_tool_groups

try:
    from elasticsearch import Elasticsearch
except ImportError:
    Elasticsearch = None

class ElasticConfig(BaseModel):
    url: str
    api_key: Optional[tuple[str, str]] = None

class ELITEAElasticApiWrapper(BaseToolApiWrapper):
    url: str
    api_key: Optional[tuple[str, str]] = None
    _client: Optional[Elasticsearch] = PrivateAttr()

    @model_validator(mode='before')
    @classmethod
    def validate_toolkit(cls, values):
        if Elasticsearch is None:
            raise ImportError(
                "'elasticsearch' package is not installed. Please install it using `pip install elasticsearch`."
            )
        return values

    @model_validator(mode='after')
    def connect_client(self):
        """Build this instance's Elasticsearch client; on the class, the last toolkit built would replace the client of every other one (#7987)."""
        auth = {'api_key': self.api_key} if self.api_key else {}
        self._client = Elasticsearch(self.url, **auth, verify_certs=False, ssl_show_warn=False)
        return self

    @tool_group('read')
    def search_elastic_index(self, index: str, query: str):
        """Search a specific data in the specific index in Elastic."""
        mapping = json.loads(query)
        response = self._client.search(index=index, body=mapping)
        return response

    @with_tool_groups
    def get_available_tools(self):
        return [
            {
                "name": "search_elastic_index",
                "ref": self.search_elastic_index,
                "description": self.search_elastic_index.__doc__,
                "args_schema": create_model(
                    "SearchElasticIndexModel",
                    index=(str, Field(description="Name of the Elastic index to apply the query")),
                    query=(str, Field(description="Query to Elastic API in the form of a Query DSL"))
                ),
            }
        ]