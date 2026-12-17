"""Dataverse (OneCRM) toolkit: platform-issued token auth, URL/argument guards and error mapping.

Since #7918 the run gets only an access token from the platform and asks the platform again on a 401;
it never calls Entra. `requests.post` (Entra) is faked to prove that, `requests.request` is the Web API.
"""
import pytest
from langchain_core.tools import ToolException

from elitea_sdk.configurations import dataverse as dv
from elitea_sdk.configurations.dataverse import DataverseConfiguration, DataverseError, normalize_org_url
from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired
from elitea_sdk.tools.dataverse import DataverseToolkit

ORG = "https://onecrmepam.crm4.dynamics.com"
RECORD_ID = "4bc255b0-be02-467c-9f6e-bdcff31242db"
SETTINGS = {
    "url": ORG, "tenant_id": "b41b72d0-4e9f-4c26-8a69-f949f367c91d",
    "client_id": "client-1", "client_secret": "secret-1", "access_token": "at-1",
}


class FakeResponse:
    def __init__(self, status, body=None, text=""):
        self.status_code = status
        self.ok = 200 <= status < 300
        self._body = body
        self.text = text

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


@pytest.fixture
def http(monkeypatch):
    """Records token and API calls; tests set .token_response / .api_responses."""
    class State:
        token_calls = []
        api_calls = []
        token_response = FakeResponse(200, {"access_token": "at-1", "expires_in": 3600, "refresh_token": "r2"})
        api_responses = []

    def fake_post(url, data=None, headers=None, timeout=None):
        State.token_calls.append({"url": url, "data": data})
        return State.token_response

    def fake_request(method, url, headers=None, json=None, timeout=None):
        State.api_calls.append({"method": method, "url": url, "headers": headers, "json": json})
        return State.api_responses.pop(0) if State.api_responses else FakeResponse(200, {"UserId": "u-1"})

    monkeypatch.setattr("elitea_sdk.runtime.utils.mcp_oauth.requests.post", fake_post)
    monkeypatch.setattr(dv.requests, "request", fake_request)
    yield State
    assert State.token_calls == []   # the run never redeems a refresh token itself


def tools(settings=None):
    kit = DataverseToolkit.get_toolkit(dataverse_configuration=dict(settings or SETTINGS), toolkit_name="crm")
    return {t.name: t for t in kit.get_tools()}


def test_check_connection_calls_who_am_i_with_the_issued_token(http):
    assert DataverseConfiguration.check_connection(SETTINGS) is None
    assert http.api_calls[0]["url"] == f"{ORG}/api/data/v9.2/WhoAmI"
    assert http.api_calls[0]["headers"]["Authorization"] == "Bearer at-1"


def test_the_toolkit_gets_no_refresh_token_or_client_secret(http):
    # #7918 AC: the runtime settings carry only the access token
    wrapper = tools({**SETTINGS, "refresh_token": "refresh-1"})["who_am_i"].api_wrapper
    assert not hasattr(wrapper, "refresh_token") or getattr(wrapper, "refresh_token", None) is None
    assert getattr(wrapper, "client_secret", None) is None
    assert "refresh-1" not in repr(wrapper.model_dump()) and "secret-1" not in repr(wrapper.model_dump())


def test_missing_token_requests_login_with_entra_endpoints(http):
    with pytest.raises(McpAuthorizationRequired) as exc:
        DataverseConfiguration.check_connection({**SETTINGS, "access_token": None, "configuration_uuid": "uuid-1"})
    meta = exc.value.resource_metadata
    authority = f"https://login.microsoftonline.com/{SETTINGS['tenant_id']}"
    assert meta["authorization_servers"] == [authority]
    assert meta["oauth_authorization_server"]["token_endpoint"] == f"{authority}/oauth2/v2.0/token"
    assert meta["oauth_authorization_server"]["authorization_endpoint"] == f"{authority}/oauth2/v2.0/authorize"
    assert meta["scopes_supported"] == [f"{ORG}/user_impersonation", "offline_access"]
    assert meta["configuration_uuid"] == "uuid-1"
    assert meta["provided_settings"]["mcp_client_id"] == "client-1"
    # The credential and toolkit pages have no toolkit id, so their window keeps sending the form secret
    assert "mcp_client_secret" not in meta["provided_settings"]
    assert meta["provided_settings"]["credential_type"] == "dataverse"
    assert "secret-1" not in str(exc.value.to_dict())


LOGGED_OUT = {**SETTINGS, "access_token": None, "configuration_uuid": "uuid-1"}


def _sign_in_signal(settings, toolkit_id):
    tool = tools(settings)["who_am_i"]
    tool.api_wrapper.toolkit_id = toolkit_id
    with pytest.raises(McpAuthorizationRequired) as exc:
        tool.run({})
    return exc.value.resource_metadata["provided_settings"]


def test_chat_sign_in_reads_the_stored_secret_by_toolkit_id(http):
    # Fully masked: the window skips the secret field and the proxy resolves the secret from the toolkit row
    settings = _sign_in_signal(LOGGED_OUT, 4711)
    assert settings["mcp_client_secret"] == "****"
    assert settings["credential_type"] == "dataverse"


def test_sign_in_without_a_toolkit_row_lets_the_window_ask_for_the_secret(http):
    # Standalone runs have no toolkit id, so the proxy has no row to read the secret from
    assert "mcp_client_secret" not in _sign_in_signal(LOGGED_OUT, None)


def test_tool_call_without_login_asks_for_a_sign_in(http):
    with pytest.raises(McpAuthorizationRequired, match="Login button") as exc:
        tools(LOGGED_OUT)["who_am_i"].run({})
    authority = f"https://login.microsoftonline.com/{SETTINGS['tenant_id']}"
    assert exc.value.server_url == authority
    assert exc.value.resource_metadata["oauth_authorization_server"]["token_endpoint"] == f"{authority}/oauth2/v2.0/token"
    assert exc.value.resource_metadata["configuration_uuid"] == "uuid-1"
    assert http.token_calls == [] and http.api_calls == []


def test_sign_in_signal_of_a_tool_call_leaves_the_tool_name_to_the_runner(http):
    with pytest.raises(McpAuthorizationRequired) as exc:
        tools(LOGGED_OUT)["who_am_i"].run({})
    assert exc.value.tool_name is None
    assert exc.value.toolkit_type == "dataverse"


def test_sign_in_signal_carries_the_toolkit_id_the_loader_sets(http):
    from elitea_sdk.tools import _inject_toolkit_id
    kit = DataverseToolkit.get_toolkit(dataverse_configuration=dict(LOGGED_OUT), toolkit_name="crm")
    loaded = kit.get_tools()
    _inject_toolkit_id({"id": 77, "type": "dataverse"}, loaded)
    with pytest.raises(McpAuthorizationRequired) as exc:
        {t.name: t for t in loaded}["who_am_i"].run({})
    assert exc.value.toolkit_id == 77
    assert exc.value.to_dict()["toolkit_id"] == 77


def test_sign_in_signal_without_a_toolkit_id_leaves_it_empty(http):
    with pytest.raises(McpAuthorizationRequired) as exc:
        tools(LOGGED_OUT)["who_am_i"].run({})
    assert exc.value.toolkit_id is None


def test_update_record_without_login_asks_for_a_sign_in(http):
    with pytest.raises(McpAuthorizationRequired):
        tools(LOGGED_OUT)["update_record"].run({"entity_set": "accounts", "record_id": RECORD_ID,
                                                 "fields": {"name": "x"}})
    assert http.api_calls == []


def test_tool_call_without_login_and_with_a_bad_tenant_stays_a_plain_error(http):
    with pytest.raises(ToolException, match="tenant_id") as exc:
        tools({**LOGGED_OUT, "tenant_id": "evil/../x"})["who_am_i"].run({})
    assert not isinstance(exc.value, McpAuthorizationRequired)


@pytest.mark.parametrize("url", [
    "http://onecrmepam.crm4.dynamics.com",
    "https://evil.example.com",
    "https://onecrmepam.crm4.dynamics.com.evil.com",
    "https://onecrmepam.crm4.dynamics.com/api",
    "https://user@onecrmepam.crm4.dynamics.com",
    "https://onecrmepam.crm4.dynamics.com:8443",
])
def test_non_dataverse_urls_are_rejected_before_any_token_request(http, url):
    assert "must look like" in DataverseConfiguration.check_connection({**SETTINGS, "url": url})
    assert http.api_calls == []


def test_url_is_normalized():
    assert normalize_org_url(" https://OneCRMepam.crm4.dynamics.com/ ") == ORG


def test_get_record_builds_select_url(http):
    http.api_responses = [FakeResponse(200, {"name": "Deal", "statecode": 0})]
    result = tools()["get_record"].run({"entity_set": "opportunities", "record_id": "{%s}" % RECORD_ID,
                                         "select": "name, statecode"})
    assert result == {"name": "Deal", "statecode": 0}
    assert http.api_calls[0]["url"] == f"{ORG}/api/data/v9.2/opportunities({RECORD_ID})?%24select=name%2Cstatecode"


@pytest.mark.parametrize("args, message", [
    ({"entity_set": "opportunities", "record_id": "x"}, "GUID"),
    ({"entity_set": "opportunities?$x=1", "record_id": RECORD_ID}, "entity set"),
    ({"entity_set": "opportunities", "record_id": RECORD_ID, "select": "name;drop"}, "select"),
])
def test_get_record_rejects_bad_arguments_without_calling_dataverse(http, args, message):
    with pytest.raises(ToolException, match=message):
        tools()["get_record"].run(args)
    assert http.api_calls == []


def test_query_records_caps_top_and_reports_more(http):
    http.api_responses = [FakeResponse(200, {"value": [{"name": str(i)} for i in range(4)]})]
    result = tools()["query_records"].run({"entity_set": "opportunities", "filter": "statecode eq 0",
                                            "orderby": "createdon desc", "top": 3})
    assert result == {"records": [{"name": "0"}, {"name": "1"}, {"name": "2"}], "count": 3, "more_available": True}
    url = http.api_calls[0]["url"]
    assert "%24top=4" in url and "%24filter=statecode%20eq%200" in url and "%24orderby=createdon%20desc" in url


def test_query_records_last_page(http):
    http.api_responses = [FakeResponse(200, {"value": [{"name": "only"}]})]
    result = tools()["query_records"].run({"entity_set": "accounts", "top": 5})
    assert result["count"] == 1 and result["more_available"] is False


@pytest.mark.parametrize("status, message", [
    (401, "rejected the access token"),
    (403, "no permission"),
    (404, "not found"),
    (429, "rate limit"),
])
def test_dataverse_http_errors_map_to_tool_errors(http, status, message):
    http.api_responses = [FakeResponse(status, {"error": {"message": "x"}})]
    with pytest.raises(ToolException, match=message):
        tools()["who_am_i"].run({})


def test_dataverse_error_body_is_surfaced(http):
    http.api_responses = [FakeResponse(400, {"error": {"message": "Could not find a property named 'nme'"}})]
    with pytest.raises(ToolException, match="property named 'nme'"):
        tools()["query_records"].run({"entity_set": "opportunities", "select": "nme"})


def test_selected_tools_filter_and_metadata():
    kit = DataverseToolkit.get_toolkit(dataverse_configuration=SETTINGS, toolkit_name="crm",
                                       selected_tools=["get_record"])
    [tool] = kit.get_tools()
    assert tool.name == "get_record"
    assert tool.metadata["toolkit_type"] == "dataverse"
    assert tool.description.startswith("Toolkit: crm\n")


def test_config_schema_exposes_configuration_and_tools():
    schema = DataverseToolkit.toolkit_config_schema().model_json_schema()
    assert set(schema["properties"]) == {"dataverse_configuration", "selected_tools"}
    fields = DataverseConfiguration.model_json_schema()["properties"]
    # Optional since #7918 (a saved login keeps it in Main), still a password field
    assert {"format": "password", "type": "string", "writeOnly": True} in fields["client_secret"]["anyOf"]
    assert fields["saved_login"]["hidden"] is True
    # Stored in the vault (password format) but never rendered: only the Login flow sets it
    assert fields["refresh_token"]["hidden"] is True
    assert {"format": "password", "type": "string", "writeOnly": True} in fields["refresh_token"]["anyOf"]
    assert "refresh_token" not in DataverseConfiguration.model_json_schema().get("required", [])


def test_update_record_patches_existing_record_only(http):
    # If-Match: * makes Dataverse refuse the PATCH instead of upserting a brand-new record.
    http.api_responses = [FakeResponse(200, {"epam_description": "New text", "epam_name": "Deal"})]
    result = tools()["update_record"].run({"entity_set": "epam_engagements", "record_id": RECORD_ID,
                                            "fields": {"epam_description": "New text"}})
    call = http.api_calls[0]
    assert call["method"] == "PATCH"
    assert call["url"] == f"{ORG}/api/data/v9.2/epam_engagements({RECORD_ID})"
    assert call["json"] == {"epam_description": "New text"}
    assert call["headers"]["If-Match"] == "*"
    assert call["headers"]["Prefer"] == "return=representation"
    assert result == {"message": f"Updated 1 column(s) on epam_engagements({RECORD_ID})",
                      "record": {"epam_description": "New text"}}


def test_update_record_accepts_no_content_reply(http):
    http.api_responses = [FakeResponse(204)]
    result = tools()["update_record"].run({"entity_set": "accounts", "record_id": RECORD_ID,
                                            "fields": {"description": None}})
    assert result["record"] == {}


def test_update_record_on_missing_record_never_creates_one(http):
    http.api_responses = [FakeResponse(412, {"error": {"message": "precondition failed"}})]
    with pytest.raises(ToolException, match="never create"):
        tools()["update_record"].run({"entity_set": "accounts", "record_id": RECORD_ID, "fields": {"name": "x"}})


@pytest.mark.parametrize("fields, message", [
    ({}, "non-empty"),
    ({"_parentaccountid_value": "x"}, "not a column logical name"),
    ({"parentaccountid@odata.bind": "/accounts(1)"}, "must be '/<entity_set>"),
    ({"parentaccountid@odata.bind": "https://evil/accounts(%s)" % RECORD_ID}, "must be '/<entity_set>"),
    ({"name; drop": "x"}, "not a column logical name"),
    ({"statecode": 1}, "cannot be updated"),
    ({"OwnerId": "x"}, "cannot be updated"),
    ({"description": {"nested": 1}}, "plain value"),
    ({f"c{i}": i for i in range(21)}, "At most 20"),
])
def test_update_record_rejects_unsupported_fields_without_calling_dataverse(http, fields, message):
    with pytest.raises(ToolException, match=message):
        tools()["update_record"].run({"entity_set": "accounts", "record_id": RECORD_ID, "fields": fields})
    assert http.api_calls == []


def test_update_record_is_in_write_group():
    groups = DataverseToolkit.toolkit_config_schema().model_json_schema()["properties"]["selected_tools"]["tool_groups"]
    assert groups["update_record"] == "write"
    assert groups["get_record"] == "read"
    assert groups["describe_entity"] == "read"


def test_update_record_sets_lookup_and_choice_columns(http):
    # Lookups go through @odata.bind with a relative /<entity set>(<guid>) reference; choices by option value.
    http.api_responses = [FakeResponse(204)]
    tools()["update_record"].run({"entity_set": "epam_engagements", "record_id": RECORD_ID, "fields": {
        "epam_accountid@odata.bind": f"/accounts({RECORD_ID})",
        "epam_prioritycode": 895450001,
        "epam_servicescode": "895450000,895450002",
    }})
    assert http.api_calls[0]["json"] == {
        "epam_accountid@odata.bind": f"/accounts({RECORD_ID})",
        "epam_prioritycode": 895450001,
        "epam_servicescode": "895450000,895450002",
    }


def _metadata_responses():
    attributes = {"value": [
        {"LogicalName": "epam_description", "AttributeTypeName": {"Value": "MemoType"}, "IsValidForUpdate": True,
         "DisplayName": {"UserLocalizedLabel": {"Label": "Description"}}, "RequiredLevel": {"Value": "None"}},
        {"LogicalName": "epam_prioritycode", "AttributeTypeName": {"Value": "PicklistType"}, "IsValidForUpdate": True,
         "DisplayName": {"UserLocalizedLabel": {"Label": "Priority"}}, "RequiredLevel": {"Value": "ApplicationRequired"}},
        {"LogicalName": "epam_accountid", "AttributeTypeName": {"Value": "LookupType"}, "IsValidForUpdate": True,
         "DisplayName": {"UserLocalizedLabel": {"Label": "Account"}}, "RequiredLevel": {"Value": "None"}},
        {"LogicalName": "epam_accountidname", "AttributeTypeName": {"Value": "StringType"}, "IsValidForUpdate": True,
         "AttributeOf": "epam_accountid"},
        {"LogicalName": "createdon", "AttributeTypeName": {"Value": "DateTimeType"}, "IsValidForUpdate": True},
        {"LogicalName": "epam_number", "AttributeTypeName": {"Value": "StringType"}, "IsValidForUpdate": False},
        {"LogicalName": "owningbusinessunit", "AttributeTypeName": {"Value": "LookupType"}, "IsValidForCreate": True,
         "IsValidForUpdate": True},
        {"LogicalName": "epam_parentid", "AttributeTypeName": {"Value": "StringType"}, "IsValidForCreate": True,
         "IsValidForUpdate": False},
    ]}
    picklists = {"value": [{"LogicalName": "epam_prioritycode", "OptionSet": {"Options": [
        {"Value": 895450001, "Label": {"UserLocalizedLabel": {"Label": "P1 - High"}}}]}}]}
    relations = {"value": [{"ReferencingAttribute": "epam_accountid",
                            "ReferencingEntityNavigationPropertyName": "epam_accountid", "ReferencedEntity": "account"}]}
    return [
        FakeResponse(200, {"value": [{"LogicalName": "epam_engagement"}]}),
        FakeResponse(200, attributes),
        FakeResponse(200, picklists),
        FakeResponse(200, relations),
        FakeResponse(200, {"value": [{"LogicalName": "account", "EntitySetName": "accounts"}]}),
    ]


def test_describe_entity_lists_updatable_columns_with_options_and_bind_keys(http):
    http.api_responses = _metadata_responses()
    result = tools()["describe_entity"].run({"entity_set": "epam_engagements", "search": "e"})
    cols = {c["name"]: c for c in result["columns"]}
    # Read-only, system and helper (AttributeOf) columns are hidden
    assert set(cols) == {"epam_description", "epam_prioritycode", "epam_accountid"}
    assert cols["epam_prioritycode"]["required"] is True
    assert cols["epam_prioritycode"]["options"] == [{"value": 895450001, "label": "P1 - High"}]
    assert cols["epam_accountid"]["bind_targets"] == [
        {"key": "epam_accountid@odata.bind", "value_format": "/accounts(<guid>)", "table": "account"}]
    assert "note" not in result
    assert "EntitySetName eq 'epam_engagements'" in http.api_calls[0]["url"].replace("%20", " ").replace("%27", "'")


def test_describe_entity_without_search_skips_option_lists(http):
    responses = _metadata_responses()
    http.api_responses = [responses[0], responses[1], responses[3], responses[4]]
    result = tools()["describe_entity"].run({"entity_set": "epam_engagements"})
    assert "options" not in {c["name"]: c for c in result["columns"]}["epam_prioritycode"]
    assert "search" in result["note"]
    assert not any("PicklistAttributeMetadata" in c["url"] for c in http.api_calls)


def test_describe_entity_unknown_table(http):
    http.api_responses = [FakeResponse(200, {"value": []})]
    with pytest.raises(ToolException, match="No table"):
        tools()["describe_entity"].run({"entity_set": "nope"})


def test_platform_injected_token_is_used_without_refresh(http):
    # Scheduled runs get an access token from the platform under <uuid>:<authority>; no refresh call.
    settings = {**SETTINGS, "configuration_uuid": "uuid-1"}
    key = f"uuid-1:https://login.microsoftonline.com/{SETTINGS['tenant_id']}"
    kit = DataverseToolkit.get_toolkit(dataverse_configuration=settings, toolkit_name="crm",
                                       tokens={key: {"access_token": "injected-at"}})
    {t.name: t for t in kit.get_tools()}["who_am_i"].run({})
    assert http.token_calls == []
    assert http.api_calls[0]["headers"]["Authorization"] == "Bearer injected-at"


def test_token_for_another_credential_is_ignored(http):
    settings = {**SETTINGS, "access_token": None, "configuration_uuid": "uuid-1"}
    kit = DataverseToolkit.get_toolkit(dataverse_configuration=settings, toolkit_name="crm",
                                       tokens={"uuid-2:https://login.microsoftonline.com/x": {"access_token": "other"}})
    with pytest.raises(McpAuthorizationRequired):
        {t.name: t for t in kit.get_tools()}["who_am_i"].run({})
    assert http.api_calls == []


def test_get_tools_passes_runtime_tokens_through(monkeypatch):
    from elitea_sdk.tools import dataverse as dataverse_module
    captured = {}

    def spy(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(dataverse_module.DataverseToolkit, "get_toolkit", staticmethod(spy))
    with pytest.raises(RuntimeError, match="stop"):
        dataverse_module.get_tools({"settings": {"dataverse_configuration": SETTINGS, "tokens": {"k": "v"}}})
    assert captured["tokens"] == {"k": "v"}


class _Client:
    """The run's platform client: `stored_login_refresher` is what the indexer attaches (#7916)."""

    def __init__(self, answer):
        self.answer, self.asked = answer, []

    def stored_login_refresher(self, uuid, rejected):
        self.asked.append((uuid, rejected))
        return self.answer


def _platform_tools(client, settings=None):
    kit = DataverseToolkit.get_toolkit(dataverse_configuration=dict(settings or {**SETTINGS, "access_token": None,
                                                                                  "configuration_uuid": "uuid-1"}),
                                       toolkit_name="crm", elitea=client,
                                       tokens={f"uuid-1:https://login.microsoftonline.com/{SETTINGS['tenant_id']}":
                                               {"access_token": "stale"}})
    return {t.name: t for t in kit.get_tools()}


def test_expired_injected_token_is_renewed_by_the_platform_once(http):
    # The platform cache can hand out a token with ~2 minutes left; a long run must not die on it.
    http.api_responses = [FakeResponse(401, {}), FakeResponse(200, {"UserId": "u-1"})]
    client = _Client("fresh-at")
    _platform_tools(client)["who_am_i"].run({})
    assert client.asked == [("uuid-1", "stale")]
    assert [c["headers"]["Authorization"] for c in http.api_calls] == ["Bearer stale", "Bearer fresh-at"]


def test_the_renewed_token_is_kept_for_the_next_call(http):
    # Without it every later call would start with the expired token: a 401 and another platform ask each time
    http.api_responses = [FakeResponse(401, {}), FakeResponse(200, {"UserId": "u-1"}), FakeResponse(200, {"UserId": "u-1"})]
    client = _Client("fresh-at")
    tools = _platform_tools(client)
    tools["who_am_i"].run({})
    tools["who_am_i"].run({})
    assert client.asked == [("uuid-1", "stale")]
    assert [c["headers"]["Authorization"] for c in http.api_calls] == ["Bearer stale", "Bearer fresh-at", "Bearer fresh-at"]


@pytest.mark.parametrize("client", [None, _Client(None), _Client("stale")])
def test_a_401_the_platform_cannot_renew_is_reported(http, client):
    http.api_responses = [FakeResponse(401, {})]
    with pytest.raises(ToolException, match="rejected"):
        _platform_tools(client)["who_am_i"].run({})
    assert len(http.api_calls) == 1


ENGAGEMENT_ID = "42d69bb0-e9ce-f111-a05c-7c1e52204a69"
CONTRIBUTOR_FIELDS = {
    "epam_contributornameid_epam_aaduser@odata.bind": f"/epam_aadusers({RECORD_ID})",
    "epam_contributorroleid@odata.bind": f"/epam_contributorroles({RECORD_ID})",
    "epam_regardingid_epam_engagement@odata.bind": f"/epam_engagements({ENGAGEMENT_ID})",
}


def test_create_record_posts_to_the_table_and_returns_new_id(http):
    # Dataverse answers a create with 204 and the new row's URL in OData-EntityId.
    created = "0d7e3c08-39e7-f111-84e9-000d3ab87221"
    reply = FakeResponse(204)
    reply.headers = {"OData-EntityId": f"{ORG}/api/data/v9.2/epam_contributors({created})"}
    http.api_responses = [reply]
    result = tools()["create_record"].run({"entity_set": "epam_contributors", "fields": CONTRIBUTOR_FIELDS})
    call = http.api_calls[0]
    assert call["method"] == "POST"
    assert call["url"] == f"{ORG}/api/data/v9.2/epam_contributors"
    assert call["json"] == CONTRIBUTOR_FIELDS
    assert "If-Match" not in call["headers"]
    assert result == {"message": f"Created a record in epam_contributors with id {created}", "record_id": created}


def test_create_record_without_entity_id_header_still_succeeds(http):
    http.api_responses = [FakeResponse(204)]
    result = tools()["create_record"].run({"entity_set": "epam_contributors", "fields": {"epam_description": "x"}})
    assert result["record_id"] is None


def test_create_record_reports_dataverse_errors(http):
    http.api_responses = [FakeResponse(400, {"error": {"message": "Required field missing"}})]
    with pytest.raises(ToolException, match="Required field missing"):
        tools()["create_record"].run({"entity_set": "epam_contributors", "fields": {"epam_description": "x"}})


def test_create_record_without_login_asks_for_a_sign_in(http):
    with pytest.raises(McpAuthorizationRequired):
        tools(LOGGED_OUT)["create_record"].run({"entity_set": "epam_contributors", "fields": CONTRIBUTOR_FIELDS})
    assert http.api_calls == []


@pytest.mark.parametrize("entity_set, fields, message", [
    ("epam_contributors", {}, "non-empty"),
    ("epam_contributors", {"ownerid": "x"}, "cannot be updated"),
    ("epam_contributors", {"epam_regardingid_epam_engagement@odata.bind": "https://evil/x"}, "must be '/<entity_set>"),
    ("epam_contributors(1)", {"epam_description": "x"}, ""),
])
def test_create_record_rejects_bad_input_without_calling_dataverse(http, entity_set, fields, message):
    with pytest.raises(ToolException, match=message):
        tools()["create_record"].run({"entity_set": entity_set, "fields": fields})
    assert http.api_calls == []



def test_deactivate_record_only_sets_statecode_on_existing_record(http):
    # Only statecode is sent so Dataverse picks the table's default inactive status reason.
    http.api_responses = [FakeResponse(200, {"statecode": 1, "statuscode": 2})]
    result = tools()["deactivate_record"].run({"entity_set": "epam_contributors", "record_id": "{%s}" % RECORD_ID})
    call = http.api_calls[0]
    assert call["method"] == "PATCH"
    assert call["url"] == f"{ORG}/api/data/v9.2/epam_contributors({RECORD_ID})"
    assert call["json"] == {"statecode": 1}
    assert call["headers"]["If-Match"] == "*"
    assert result == {"message": f"Deactivated epam_contributors({RECORD_ID})"}


@pytest.mark.parametrize("status, message", [(412, "never create"), (403, "no permission")])
def test_deactivate_record_reports_dataverse_errors(http, status, message):
    http.api_responses = [FakeResponse(status, {"error": {"message": "x"}})]
    with pytest.raises(ToolException, match=message):
        tools()["deactivate_record"].run({"entity_set": "epam_contributors", "record_id": RECORD_ID})


def test_deactivate_record_without_login_asks_for_a_sign_in(http):
    with pytest.raises(McpAuthorizationRequired):
        tools(LOGGED_OUT)["deactivate_record"].run({"entity_set": "epam_contributors", "record_id": RECORD_ID})
    assert http.api_calls == []


@pytest.mark.parametrize("entity_set, record_id", [
    ("epam_contributors", "not-a-guid"),
    ("epam_contributors", f"{RECORD_ID})/x("),
    ("epam_contributors(1)", RECORD_ID),
])
def test_deactivate_record_rejects_bad_input_without_calling_dataverse(http, entity_set, record_id):
    with pytest.raises(ToolException):
        tools()["deactivate_record"].run({"entity_set": entity_set, "record_id": record_id})
    assert http.api_calls == []


def test_create_record_duplicate_key_shows_dataverse_message(http):
    # A 412 on POST is a duplicate alternate key, not the PATCH "record not found" case.
    http.api_responses = [FakeResponse(412, {"error": {"message": "A duplicate record cannot be created."}})]
    with pytest.raises(ToolException, match="duplicate record") as e:
        tools()["create_record"].run({"entity_set": "epam_contributors", "fields": CONTRIBUTOR_FIELDS})
    assert "never create" not in str(e.value)


@pytest.mark.parametrize("key", ["ownerid@odata.bind", "OwnerId@odata.bind", "owninguser@odata.bind",
                                 "owningbusinessunit@odata.bind", "createdby@odata.bind", "ownerid_team@odata.bind"])
@pytest.mark.parametrize("tool, extra", [("create_record", {}), ("update_record", {"record_id": RECORD_ID})])
def test_ownership_cannot_be_set_through_bind_keys(http, key, tool, extra):
    fields = {key: f"/systemusers({RECORD_ID})"}
    with pytest.raises(ToolException, match="cannot be updated"):
        tools()[tool].run({"entity_set": "epam_contributors", "fields": fields, **extra})
    assert http.api_calls == []


def test_contributor_of_another_person_can_still_be_bound(http):
    # Only record ownership is blocked; the contributor and role lookups work for any user.
    other = "11111111-2222-4333-8444-555555555555"
    http.api_responses = [FakeResponse(204)]
    fields = {**CONTRIBUTOR_FIELDS, "epam_contributornameid_epam_aaduser@odata.bind": f"/epam_aadusers({other})",
              "epam_crmuserid@odata.bind": f"/systemusers({other})"}
    tools()["create_record"].run({"entity_set": "epam_contributors", "fields": fields})
    assert http.api_calls[0]["json"] == fields


@pytest.mark.parametrize("entity_set", ["epam_contributors", "accounts", "any_company_child_rows"])
def test_deactivate_record_is_table_agnostic(http, entity_set):
    # The toolkit is generic Dataverse: no company-specific table list.
    http.api_responses = [FakeResponse(200, {})]
    tools()["deactivate_record"].run({"entity_set": entity_set, "record_id": RECORD_ID})
    assert http.api_calls[0]["url"] == f"{ORG}/api/data/v9.2/{entity_set}({RECORD_ID})"
    assert http.api_calls[0]["json"] == {"statecode": 1}


def test_describe_entity_for_create_lists_create_only_columns(http):
    responses = _metadata_responses()
    http.api_responses = [responses[0], responses[1], responses[3], responses[4]]
    result = tools()["describe_entity"].run({"entity_set": "epam_engagements", "for_create": True})
    names = {c["name"] for c in result["columns"]}
    assert "epam_parentid" in names
    assert "owningbusinessunit" not in names  # ownership is refused by create_record, so it is not offered
    assert "epam_description" not in names
    updatable = tools()["describe_entity"]
    http.api_responses = [responses[0], responses[1], responses[3], responses[4]]
    assert "epam_parentid" not in {c["name"] for c in updatable.run({"entity_set": "epam_engagements"})["columns"]}


def test_activate_record_only_sets_statecode_on_existing_record(http):
    # Mirror of deactivate: only statecode=0 so Dataverse picks the default active status reason.
    http.api_responses = [FakeResponse(200, {"statecode": 0, "statuscode": 1})]
    result = tools()["activate_record"].run({"entity_set": "epam_contributors", "record_id": "{%s}" % RECORD_ID})
    call = http.api_calls[0]
    assert call["method"] == "PATCH"
    assert call["url"] == f"{ORG}/api/data/v9.2/epam_contributors({RECORD_ID})"
    assert call["json"] == {"statecode": 0}
    assert call["headers"]["If-Match"] == "*"
    assert result == {"message": f"Activated epam_contributors({RECORD_ID})"}


@pytest.mark.parametrize("status, message", [(412, "never create"), (403, "no permission")])
def test_activate_record_reports_dataverse_errors(http, status, message):
    http.api_responses = [FakeResponse(status, {"error": {"message": "x"}})]
    with pytest.raises(ToolException, match=message):
        tools()["activate_record"].run({"entity_set": "epam_contributors", "record_id": RECORD_ID})


def test_activate_record_without_login_asks_for_a_sign_in(http):
    with pytest.raises(McpAuthorizationRequired):
        tools(LOGGED_OUT)["activate_record"].run({"entity_set": "epam_contributors", "record_id": RECORD_ID})
    assert http.api_calls == []


@pytest.mark.parametrize("entity_set, record_id", [
    ("epam_contributors", "not-a-guid"),
    ("epam_contributors(1)", RECORD_ID),
])
def test_activate_record_rejects_bad_input_without_calling_dataverse(http, entity_set, record_id):
    with pytest.raises(ToolException):
        tools()["activate_record"].run({"entity_set": entity_set, "record_id": record_id})
    assert http.api_calls == []


def test_activate_record_is_a_write_tool():
    kit = DataverseToolkit.toolkit_config_schema().model_json_schema()
    groups = kit["properties"]["selected_tools"]["tool_groups"]
    assert groups["activate_record"] == "write"


# --- #7918 follow-up: Main validates the expanded settings against the toolkit schema before a Test run ---------

EXPANDED_WITH_LOGIN = {"url": "https://onecrm.crm4.dynamics.com", "tenant_id": "t-1", "client_id": "c-1",
                       "saved_login": True, "configuration_uuid": "uuid-1", "configuration_project_id": 596}


def test_the_expanded_settings_of_a_signed_in_credential_pass_the_toolkit_schema():
    # Expansion drops client_secret once a login is saved; the schema refused it, so Main fell back to the bare
    # reference and the Test page said "Missing required fields: url, tenant_id, client_id, client_secret"
    schema = DataverseToolkit.toolkit_config_schema()
    assert schema.model_validate({"dataverse_configuration": EXPANDED_WITH_LOGIN})


@pytest.mark.parametrize("saved_login", [None, False])
def test_a_credential_without_a_saved_login_still_needs_its_secret(saved_login):
    with pytest.raises(ValueError, match="client_secret"):
        DataverseConfiguration.model_validate({**EXPANDED_WITH_LOGIN, "saved_login": saved_login})
    assert DataverseConfiguration.model_validate({**EXPANDED_WITH_LOGIN, "saved_login": saved_login,
                                                  "client_secret": "s"})
