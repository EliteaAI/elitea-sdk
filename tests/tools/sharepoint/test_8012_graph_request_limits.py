"""#8012: graph_request is switched on by hand and stays on the toolkit's site."""
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.tools import ToolException

from elitea_sdk.tools.sharepoint import SharepointToolkit
from elitea_sdk.tools.sharepoint.graph_wrapper import SharepointGraphWrapper

SITE = "t.sharepoint.com,1A,2B"
FILE = "/drives/{drive_id}/items/F"


def _call(method, path, **kwargs):
    """The URL Graph would be asked for; ToolException when nothing was sent."""
    wrapper = SharepointGraphWrapper("https://t.sharepoint.com/sites/S", "tok", [])
    wrapper._resolve_site_id = lambda: SITE
    wrapper._resolve_drive_id = lambda: "b!Main"
    wrapper._list_drives = lambda: [{"id": "b!Main"}, {"id": "b!Second"}]
    answer = MagicMock(status_code=200, ok=True, content=b"{}", text="{}")
    with patch("requests.request", return_value=answer) as sent:
        try:
            wrapper.graph_request(method, path, **kwargs)
        except ToolException:
            sent.assert_not_called()
            raise
    return sent.call_args[0][1].removeprefix("https://graph.microsoft.com/v1.0")


@pytest.mark.parametrize("path, sent", [
    ("/sites/{site_id}", f"/sites/{SITE}"),
    ("/sites/{site_id}/lists/Tasks/items/1/fields", f"/sites/{SITE}/lists/Tasks/items/1/fields"),
    ("/sites/{site_id}/drive/root/children", f"/sites/{SITE}/drive/root/children"),
    ("/sites/{site_id}/drives", f"/sites/{SITE}/drives"),
    ("/sites/{site_id}/pages", f"/sites/{SITE}/pages"),
    ("/drives/{drive_id}/root:/in box/a%20b.docx:/content", "/drives/b!Main/root:/in box/a%20b.docx:/content"),
    ("/drives/b!Second/root/search(q='x')", "/drives/b!Second/root/search(q='x')"),
    (FILE + "?$select=id", "/drives/b!Main/items/F?$select=id"),
])
def test_paths_on_the_site_are_sent(path, sent):
    assert _call("GET", path) == sent


@pytest.mark.parametrize("path", [
    "/me", "/me/drive/root/children", "/users/u/drive", "/shares/x/driveItem", "/groups/g/drive", "/$batch",
    "/search/query", "/subscriptions", "/", "/drives", "/drives/b!Other/root", "/sites/other/drive", "/sites?search=x",
    "/sites/t.sharepoint.com:/sites/Other", "/sites/{site_id}:/sites/Other:/drive",
    "/sites/{site_id}/getByPath(path='/sites/Other')", "/sites/{site_id}/sites/sub", "/sites/{site_id}/termStore",
    "/sites/{site_id}/drives/b!Other/root", "/sites/{site_id}/lists/L/subscriptions", "/sites/{site_id}/permissions",
    "/drives/{drive_id}/sharedWithMe", "/drives/{drive_id}/search(q='x')", "/drives/{drive_id}/list/drive",
    "/drives/{drive_id}/%2e%2e/%2e%2e/me", "/%2e%2e/beta/me", "/drives/{drive_id}/%252e%252e/x",
    "/drives/{drive_id}/root%2f..%2f..%2f..%2fme", "/drives/{drive_id}\\..\\..\\me", "/drives/{drive_id}/root:/a%5c..%5cb",
    FILE + "/createdByUser/drive", FILE + "?$expand=createdByUser", FILE + "?$expand=%63reatedByUser",
    "/sites/{site_id}?$expand=sites", "/sites/{site_id}?expand=lists,sites($select=id)",
])
def test_paths_that_could_leave_the_site_are_refused(path):
    with pytest.raises(ToolException):
        _call("GET", path)


@pytest.mark.parametrize("path, expand", [(FILE, "lastModifiedByUser"), ("/sites/{site_id}", "sites")])
def test_an_outward_link_in_params_is_refused(path, expand):
    with pytest.raises(ToolException, match="link"):
        _call("GET", path, params={"$expand": expand})


@pytest.mark.parametrize("parent", [
    {"id": "T"}, {"driveId": "b!Second", "id": "T"}, {"path": "/drives/b!Second/root:/archive"},
])
def test_a_move_or_copy_inside_the_site_is_sent(parent):
    assert _call("PATCH", FILE, body={"parentReference": parent, "name": "n.txt"})
    assert _call("POST", FILE + "/copy", body={"parentReference": parent})


@pytest.mark.parametrize("body", [
    {"parentReference": {"driveId": "b!Other", "id": "T"}},
    {"ParentReference": {"DriveId": "b!Other", "id": "T"}},
    {"parentReference": {"path": "/drives/b!Other/root:/x"}},
    {"parentReference": {"path": "/me/drive/root:/x"}},
    {"parentReference": {"path": "/drives/b!Second/%2e%2e/b!Other/root:"}},
    {"parentReference": {"id": "T", "sharepointIds": {"siteId": "other"}}},
    {"parentReference": "/drives/b!Other"},
    {"name": "x", "remoteItem": {"id": "R"}},
    {"@microsoft.graph.sourceUrl": "https://example.com/f", "name": "x", "file": {}},
    {"items": [{"parentReference": {"driveId": "b!Other"}}]},
])
def test_a_body_that_names_another_place_is_refused(body):
    with pytest.raises(ToolException):
        _call("POST", FILE + "/copy", body=body)


def test_list_fields_may_have_any_name():
    assert _call("PATCH", "/sites/{site_id}/lists/L/items/1/fields", body={"driveId": "x", "siteId": "y"})


def _tool_names(selected_tools):
    config = {"site_url": "https://t.sharepoint.com/sites/S", "client_id": "id", "client_secret": "secret"}
    toolkit = SharepointToolkit.get_toolkit(
        selected_tools=selected_tools, sharepoint_configuration=config, site_url=config["site_url"], toolkit_name="sp",
        llm=MagicMock())
    return {tool.name for tool in toolkit.get_tools()}


def test_a_toolkit_without_a_selection_has_every_tool_but_graph_request():
    names = _tool_names([])
    assert "graph_request" not in names and {"move_file", "read_document"} <= names


def test_a_selected_graph_request_is_offered():
    assert _tool_names(["graph_request", "read_list"]) == {"graph_request", "read_list"}


def test_the_schema_tells_the_ui_which_tools_to_leave_unticked():
    selected = SharepointToolkit.toolkit_config_schema().model_json_schema()["properties"]["selected_tools"]
    assert selected["opt_in_tools"] == ["graph_request"]
    assert "graph_request" in selected["args_schemas"]
