from unittest.mock import MagicMock, patch

import pytest
from langchain_core.tools import ToolException

from elitea_sdk.tools.sharepoint.graph_wrapper import SharepointGraphWrapper


def _w():
    w = SharepointGraphWrapper("https://t.sharepoint.com/sites/S", "tok", [])
    w._resolve_site_id = lambda: "SITE"
    w._resolve_drive_id = lambda: "DRIVE"
    return w


@pytest.mark.parametrize("method,path", [
    ("TRACE", "/me"), ("GET", "https://evil.com/x"), ("GET", "//evil.com"),
    ("GET", "me"), ("GET", "/a/../b"),
])
def test_graph_request_rejects_bad_input(method, path):
    with pytest.raises(ToolException):
        _w().graph_request(method, path)


def test_graph_request_fills_placeholders():
    resp = MagicMock(status_code=200, ok=True, content=b"{}")
    resp.json.return_value = {"ok": 1}
    with patch("requests.request", return_value=resp) as r:
        assert _w().graph_request("get", "/drives/{drive_id}/root") == {"ok": 1}
    assert r.call_args[0] == ("GET", "https://graph.microsoft.com/v1.0/drives/DRIVE/root")


def test_move_file_patches_parent_reference():
    w = _w()
    w._resolve_item = MagicMock(side_effect=[("D", {"id": "F", "file": {}}), ("D", {"id": "T", "folder": {}})])
    w.graph_request = MagicMock(return_value={"id": "F", "name": "n.txt", "parentReference": {"path": "/p"}})
    out = w.move_file("/sites/S/Docs/a/n.txt", "/sites/S/Docs/b")
    w.graph_request.assert_called_once_with(
        "PATCH", "/drives/D/items/F",
        params={"@microsoft.graph.conflictBehavior": "fail"}, body={"parentReference": {"id": "T"}})
    assert out["path"] == "/p/n.txt"


def test_move_file_rejects_cross_drive():
    w = _w()
    w._resolve_item = MagicMock(side_effect=[("D1", {"id": "F", "file": {}}), ("D2", {"id": "T", "folder": {}})])
    with pytest.raises(ToolException):
        w.move_file("/a", "/b")
