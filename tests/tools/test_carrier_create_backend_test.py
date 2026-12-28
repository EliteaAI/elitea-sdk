"""Creating a Carrier backend test reports what the server actually answered."""

import json

import pytest
import requests
from langchain_core.tools import ToolException

from elitea_sdk.tools.carrier.api_wrapper import CarrierAPIWrapper
from elitea_sdk.tools.carrier.backend_tests_tool import CreateBackendTestTool

TEST_INPUT = {
    "test_name": "demo",
    "test_type": "capacity",
    "env_type": "dev",
    "entrypoint": "plan.jmx",
    "custom_cmd": "-n",
    "runner": "JMeter_v5.6.3",
    "source": {"name": "git_https", "repo": "https://example.test/repo.git", "branch": "main"},
    "test_parameters": [{"name": "VUSERS", "default": "5"}],
    "email_integration": {},
}


@pytest.fixture
def create_test(monkeypatch):
    """Run the tool against a Carrier server that gives one canned answer."""
    def run(status, body):
        response = requests.Response()
        response.status_code = status
        response._content = body.encode()
        monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
        monkeypatch.setattr(CarrierAPIWrapper, "get_integrations", lambda self, name: [])
        wrapper = CarrierAPIWrapper(
            url="https://carrier.test", organization="org", private_token="token", project_id="1",
        )
        return CreateBackendTestTool(api_wrapper=wrapper).invoke(TEST_INPUT)
    return run


def test_created_test_is_returned_as_json_text(create_test):
    created = {"id": 42, "name": "demo", "is_active": True, "owner": None}

    result = create_test(201, json.dumps(created))

    assert json.loads(result) == {"message": "Test created successfully", "test": created}


@pytest.mark.parametrize("status, body", [
    pytest.param(400, '{"error": "Test name already exists"}', id="rejected-with-json"),
    pytest.param(502, "<h1>Bad Gateway</h1>", id="rejected-with-html"),
    pytest.param(200, "<h1>Sign in</h1>", id="accepted-status-without-json"),
])
def test_failed_creation_raises_the_server_answer(create_test, status, body):
    with pytest.raises(ToolException) as failure:
        create_test(status, body)

    message = str(failure.value)
    assert message == f"Failed to create the test (HTTP {status}): {body}"
