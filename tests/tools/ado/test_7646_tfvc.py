"""#7646: the ADO TFVC toolkit against a small in-memory TFVC server that sits below the Azure client."""
import base64
import codecs
import json
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs

import pytest
import requests
from azure.devops.exceptions import AzureDevOpsClientRequestError
from langchain_core.tools import ToolException

from elitea_sdk.tools import AVAILABLE_TOOLS
from elitea_sdk.tools.ado.tfvc import AzureDevOpsTfvcToolkit
from elitea_sdk.tools.ado.tfvc.tfvc_wrapper import CHANGESETS_LOCATION_ID, TfvcApiWrapper, is_under, server_path

FILE = "$/P/Main/Program.cs"
ITEMS = "ba9fc436-9a38-4578-89d6-e4f3241f5040"


class Server:
    """Answers the client's `_send`, so the client's own (de)serialization runs."""

    def __init__(self):
        self.files = {FILE: (5, b"line one\nline two\n", 65001)}
        self.changesets, self.sent, self.requests, self.before_check_in, self.refuse = {}, [], [], None, None

    def send(self, http_method, location_id, route_values=None, query_parameters=None, content=None,
             accept_media_type="application/json", **_):
        # The URL is built from the values as they are, so anything not escaped is read the way a server reads it
        url = "&".join(f"{key}={value}" for key, value in (query_parameters or {}).items())
        query, route = {key: values[-1] for key, values in parse_qs(url).items()}, route_values or {}
        self.requests.append((http_method, query))
        if http_method == "POST":
            return self._answer(self._check_in(json.loads(json.dumps(content))))
        if location_id == ITEMS:
            return self._items(query, accept_media_type)
        if location_id == CHANGESETS_LOCATION_ID and "id" not in route:
            return self._answer({"count": 1, "value": [self.changesets[key] for key in sorted(self.changesets, reverse=True)]})
        changeset = self.changesets.get(int(route["id"]))
        if changeset is None:
            raise AzureDevOpsClientRequestError("TF14019: The changeset does not exist.")
        if location_id == CHANGESETS_LOCATION_ID:
            return self._answer({key: value for key, value in changeset.items() if key != "changes"})
        start = int(query["$skip"])
        page = changeset["changes"][start:start + int(query["$top"])]
        return self._answer({"count": len(page), "value": page})

    def _items(self, query, accept):
        if "scopePath" in query:
            scope = query["scopePath"]
            return self._answer({"count": 1, "value": [{"path": scope, "isFolder": True, "version": 1}] + [
                {"path": path, "version": found[0]} for path, found in self.files.items() if path.startswith(scope)]})
        if query["path"] not in self.files:
            raise AzureDevOpsClientRequestError(f"TF401174: The item {query['path']} could not be found.")
        version, raw, encoding = self.files[query["path"]]
        if accept == "application/octet-stream":
            return raw
        return self._answer({"path": query["path"], "version": version, "contentMetadata": {"encoding": encoding}})

    def _check_in(self, body):
        if self.before_check_in:
            self.before_check_in()
        if self.refuse:
            raise AzureDevOpsClientRequestError(self.refuse)
        [change] = body["changes"]
        path, current = change["item"]["path"], self.files.get(change["item"]["path"])
        if change["changeType"] == "edit" and change["item"]["version"] != current[0]:
            raise AzureDevOpsClientRequestError("The item is not the latest version.")
        assert change["newContent"]["contentType"] == "base64Encoded" and "policyOverride" not in body
        self.files[path] = (9, base64.b64decode(change["newContent"]["content"]), change["item"]["contentMetadata"]["encoding"])
        self.sent.append(body)
        return {"changesetId": 9}

    @staticmethod
    def _answer(data):
        response = requests.Response()
        response.status_code, response._content = 200, json.dumps(data).encode()
        response.headers["content-type"] = "application/json"
        return response


@pytest.fixture
def server():
    return Server()


@pytest.fixture
def tfvc(server):
    return _wrapper(server)


def _wrapper(server, **settings):
    api = TfvcApiWrapper(**{"organization_url": "https://dev.azure.com/x/", "project": "P", "token": "t", **settings})
    api._client._send = server.send
    api._client._client = SimpleNamespace(stream_download=lambda raw, callback: iter([raw]))
    return api


def edit(old, new):
    return f"OLD <<<<\n{old}\n>>>> OLD\nNEW <<<<\n{new}\n>>>> NEW"


def changeset(number, *changes, **extra):
    return {"changesetId": number, "author": {"displayName": "Ann"}, "createdDate": "2026-12-20T10:15:00Z",
            "comment": f"c{number}", "changes": [{"changeType": kind, "item": {"path": path}} for path, kind in changes], **extra}


# --- paths

@pytest.mark.parametrize("given,full", [
    ("$/P/Main/a.cs", "$/P/Main/a.cs"), ("a.cs", "$/P/Main/a.cs"), ("/sub/a.cs", "$/P/Main/sub/a.cs"),
    ("$\\P\\Main\\a.cs", "$/P/Main/a.cs"), ("$/p/MAIN/a.cs", "$/p/MAIN/a.cs"), ("$//P//Main/a.cs", "$/P/Main/a.cs"),
])
def test_paths_are_resolved_under_the_root_path(server, given, full):
    assert _wrapper(server, root_path="$/P/Main")._path(given) == full


@pytest.mark.parametrize("path", [
    "$/P/Mainframe/a.cs", "$/Q/a.cs", "$/P", "$/", "$/P/Main/../a.cs", "../a.cs", "a/..\\../b", "$/P/Main/*.cs", "a.cs;C5"])
@pytest.mark.parametrize("tool,args", [
    ("read_file", {}), ("list_items", {}), ("create_file", {"content": "x", "comment": "c"}),
    ("update_file", {"update_query": edit("a", "b"), "comment": "c"}), ("list_changesets", {})])
def test_every_tool_refuses_a_path_outside_the_root_before_any_request(server, tool, args, path):
    api = _wrapper(server, root_path="$/P/Main")
    with pytest.raises(ToolException, match="outside the toolkit's root path|Invalid path"):
        api.run(tool, **{"item_path" if tool == "list_changesets" else "path": path}, **args)
    assert server.requests == []


def test_a_project_cannot_climb_out_of_the_root(server):
    with pytest.raises(ToolException, match="Invalid path"):
        _wrapper(server).run("list_items", project="P/../..")
    with pytest.raises(ToolException, match="outside"):
        _wrapper(server, root_path="$/P/Main").run("read_file", path="$/Q/a.cs", project="Q")


def test_each_call_may_name_another_project_when_no_root_is_set(server):
    server.files["$/Q/a.txt"] = (1, b"q", 65001)
    assert _wrapper(server).run("read_file", path="a.txt", project="Q") == "q"
    assert server_path("$") == "$/" and is_under("$/P", "$/")


# --- reading

def test_read_a_file_a_part_of_it_and_an_old_version(tfvc, server):
    assert tfvc.read_file(FILE) == "line one\nline two\n"
    assert tfvc.read_file(FILE, offset=2) == "line two\n" and tfvc.read_file(FILE, limit=1) == "line one\n"
    server.requests.clear()
    tfvc.read_file(FILE, version=3)
    assert [query["versionDescriptor.version"] for _, query in server.requests] == ["3", "3"]


def test_a_missing_file_a_folder_and_another_error(tfvc, server):
    with pytest.raises(ToolException, match=r"^File not found: \$/P/no.txt$"):
        tfvc.read_file("no.txt")
    tfvc._client.get_item = lambda *_a, **_k: SimpleNamespace(is_folder=True)
    with pytest.raises(ToolException, match="is a folder"):
        tfvc.read_file("Main")

    def denied(*_a, **_k):
        raise AzureDevOpsClientRequestError("TF50309: no permission")
    tfvc._client.get_item = denied
    with pytest.raises(ToolException, match="TF50309"):
        tfvc.create_file("new.txt", "x", "c")
    assert server.sent == []


@pytest.mark.parametrize("raw,encoding", [(b"\x00\x01", -1), (b"\x89PNG\x00", 65001), (b"\xff\xff\xff", 65001)])
def test_a_binary_file_is_not_shown_and_not_edited(tfvc, server, raw, encoding):
    server.files[FILE] = (5, raw, encoding)
    assert tfvc.read_file(FILE) == "Binary file, not shown"
    with pytest.raises(ToolException, match="binary"):
        tfvc.update_file(FILE, edit("a", "b"), "c")


def test_list_items(tfvc):
    assert tfvc.list_items() == {"path": "$/P", "truncated": False, "items": [{"path": FILE, "type": "file", "version": 5}]}


# --- changesets

def test_changesets_newest_first_with_every_filter(tfvc, server):
    server.changesets = {n: changeset(n) for n in (1, 2)}
    found = tfvc.list_changesets("Main", author="Ann", from_date="2026-01-01", to_date="2026-12-31", from_id=1, to_id=9, top=2)
    assert [c["changeset_id"] for c in found] == [2, 1]
    assert found[0]["author"] == "Ann" and found[0]["created_date"].startswith("2026-12-20T10:15")
    assert found[0]["url"] == "https://dev.azure.com/x/P/_versionControl/changeset/2"
    query = server.requests[-1][1]
    assert {key.split(".")[-1]: value for key, value in query.items()} == {
        "$top": "2", "$orderby": "id desc", "itemPath": "$/P/Main", "author": "Ann", "fromDate": "2026-01-01",
        "toDate": "2026-12-31", "fromId": "1", "toId": "9"}


def test_a_filter_cannot_add_a_parameter_to_the_request(server):
    api = _wrapper(server, root_path="$/P/Main")
    api.list_changesets("a&searchCriteria.itemPath=$/Q", author="x&searchCriteria.itemPath=$/Q")
    query = server.requests[-1][1]
    assert query["searchCriteria.itemPath"] == "$/P/Main/a&searchCriteria.itemPath=$/Q"
    assert query["searchCriteria.author"] == "x&searchCriteria.itemPath=$/Q"


def test_a_changeset_with_its_files_types_and_work_items(tfvc, server):
    server.changesets[7] = changeset(
        7, *[(f"$/P/{n}.txt", "add") for n in range(150)], ("$/P/b", "edit, rename"), workItems=[{"id": 4, "title": "Bug"}])
    found = tfvc.get_changeset(7)
    assert len(found["changes"]) == 151 and found["changes"][-1] == {"path": "$/P/b", "change_type": "edit, rename"}
    assert found["work_items"] == [{"id": 4, "title": "Bug"}]
    assert (found["changes_truncated"], found["changes_outside_root_path"]) == (False, 0)
    with pytest.raises(ToolException, match="^Changeset 8 not found$"):
        tfvc.get_changeset(8)


def test_a_changeset_shows_no_file_outside_the_root(server):
    api = _wrapper(server, root_path="$/P/Main")
    server.changesets = {1: changeset(1, (FILE, "edit"), ("$/Q/secret", "edit")), 2: changeset(2, ("$/Q/secret", "edit"))}
    assert api.get_changeset(1)["changes"] == [{"path": FILE, "change_type": "edit"}]
    assert api.get_changeset(1)["changes_outside_root_path"] == 1
    with pytest.raises(ToolException, match="no files under") as error:
        api.get_changeset(2)
    assert "secret" not in str(error.value)


# --- writing

def test_create_a_file(tfvc, server):
    result = tfvc.create_file("Main/new.txt", "héllo", "Add it", work_item_ids=[4])
    assert server.files["$/P/Main/new.txt"][1:] == ("héllo".encode(), 65001)
    [body] = server.sent
    assert body["comment"] == "Add it (via Elitea)" and body["workItems"] == [{"id": 4}]
    assert body["changes"][0]["changeType"] == "add" and "version" not in body["changes"][0]["item"]
    assert result["changeset"] == {"changeset_id": 9, "url": "https://dev.azure.com/x/P/_versionControl/changeset/9"}


def test_an_existing_file_is_not_created_again(tfvc, server):
    with pytest.raises(ToolException, match="already exists.*Use update_file"):
        tfvc.create_file(FILE, "x", "c")
    assert server.sent == []


@pytest.mark.parametrize("codec,mark,encoding", [
    ("utf-8", b"", 65001), ("utf-8", codecs.BOM_UTF8, 65001), ("utf-16-le", codecs.BOM_UTF16_LE, 1200),
    ("utf-16-be", codecs.BOM_UTF16_BE, 1201), ("cp1252", b"", 1252)])
@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_an_edit_keeps_the_encoding_the_mark_and_the_line_endings(tfvc, server, codec, mark, encoding, ending):
    lines = ["é one", "two", "three", ""]
    server.files[FILE] = (5, mark + ending.join(lines).encode(codec), encoding)
    tfvc.update_file(FILE, edit("é one\ntwo", "é one\n2\n2b"), "c")
    assert server.files[FILE] == (9, mark + ending.join(["é one", "2", "2b", "three", ""]).encode(codec), encoding)
    assert server.sent[0]["changes"][0]["item"]["version"] == 5


def test_mixed_line_endings_outside_the_edit_are_kept(tfvc, server):
    server.files[FILE] = (5, b"a\r\nb\nc\r\n", 65001)
    tfvc.update_file(FILE, edit("b", "B"), "c")
    assert server.files[FILE][1] == b"a\r\nB\nc\r\n"


@pytest.mark.parametrize("query,message", [
    (edit("absent", "x"), "OLD block not found"), ("no markers", "No OLD/NEW blocks"), (edit("line one", "line one"), "do not change")])
def test_an_edit_that_does_not_apply_checks_nothing_in(tfvc, server, query, message):
    with pytest.raises(ToolException, match=message):
        tfvc.update_file(FILE, query, "c")
    assert server.sent == []


def test_text_the_encoding_cannot_store_is_refused(tfvc, server):
    server.files[FILE] = (5, b"one", 1252)
    with pytest.raises(ToolException, match="cannot store"):
        tfvc.update_file(FILE, edit("one", "你好"), "c")
    assert server.sent == []


def test_a_newer_check_in_is_not_overwritten(tfvc, server):
    server.before_check_in = lambda: server.files.update({FILE: (6, b"theirs", 65001)})
    with pytest.raises(ToolException, match="changed by someone else.*Read the file again"):
        tfvc.update_file(FILE, edit("line one", "mine"), "c")
    assert server.files[FILE] == (6, b"theirs", 65001)


def test_a_check_in_policy_message_is_passed_on(tfvc, server):
    server.refuse = "TF10141: No files checked in: a work item is required."
    for call in (lambda: tfvc.update_file(FILE, edit("line one", "x"), "c"), lambda: tfvc.create_file("n.txt", "x", "c")):
        with pytest.raises(ToolException, match="TF10141.*work item is required"):
            call()


# --- toolkit

def test_the_toolkit_is_registered_and_builds_its_tools():
    tools = AVAILABLE_TOOLS["ado_tfvc"]["get_tools"]({"toolkit_name": "T", "settings": {
        "ado_configuration": {"organization_url": "https://dev.azure.com/x", "token": "t"}, "project": "P",
        "selected_tools": ["read_file", "update_file"]}})
    assert [tool.name for tool in tools] == ["read_file", "update_file"]
    metadata = AzureDevOpsTfvcToolkit.toolkit_config_schema().model_json_schema()["properties"]["selected_tools"]
    assert metadata["tool_groups"] == {**dict.fromkeys(["list_items", "read_file", "list_changesets", "get_changeset"], "read"),
                                       "create_file": "write", "update_file": "write"}


@pytest.mark.parametrize("status,body,expected", [
    (200, {"value": [{"path": "$/P"}]}, None), (200, {"value": []}, "No TFVC content in project P"),
    (404, {}, "No TFVC content in project P"), (401, {}, "Authentication Failed")])
def test_check_connection(status, body, expected):
    schema = AzureDevOpsTfvcToolkit.toolkit_config_schema()
    toolkit = schema(ado_configuration={"organization_url": "https://dev.azure.com/x", "token": "t"}, project="P")
    with patch("elitea_sdk.tools.ado.tfvc.requests.get",
               return_value=SimpleNamespace(status_code=status, json=lambda: body)) as get:
        assert toolkit.check_connection() == expected
    assert get.call_args.kwargs["params"]["scopePath"] == "$/P"
