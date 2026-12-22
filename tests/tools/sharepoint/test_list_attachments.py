"""#7753: the SharePoint toolkit lists and reads the files attached to list items.

Microsoft Graph has no API for them, so the tools use SharePoint REST with a token of the site's host. The tests
drive the real facade and backends over a fake HTTP session and assert what each tool returns.
"""

import json
import os
import tempfile
from urllib.parse import unquote

import pytest
import requests
from langchain_core.tools import ToolException

from elitea_sdk.tools.sharepoint import SharepointToolkit, _saved_login_notice
from elitea_sdk.tools.sharepoint import list_attachments
from elitea_sdk.tools.sharepoint.api_wrapper import SharepointApiWrapper
from elitea_sdk.tools.sharepoint.list_attachments import AttachmentReader, MAX_LIST_REQUESTS
from elitea_sdk.tools.sharepoint.rest_wrapper import SharepointRestWrapper
from elitea_sdk.tools.utils.http_utils import FileSizeLimitExceeded, write_response_to_tempfile
from elitea_sdk.runtime.langchain.constants import DEFAULT_MAX_OUTPUT_CHARS
from elitea_sdk.runtime.utils.trace_limits import estimate_chars

SITE = "https://contoso.sharepoint.com/sites/team"
BASE = f"{SITE}/_api/web/lists/getbytitle(@t)"


class Resp:
    def __init__(self, status=200, body=b"", headers=None):
        self.status_code = status
        self.body = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
        self.headers = headers or {}
        self.closed = False
        self.read = False

    def iter_content(self, chunk_size=8192):
        self.read = True
        for start in range(0, len(self.body), chunk_size):
            yield self.body[start:start + chunk_size]

    def close(self):
        self.closed = True


class Session:
    """Answers each GET with the next response queued for the first matching URL fragment."""

    def __init__(self, routes):
        self.routes = [(fragment, list(answers)) for fragment, answers in routes]
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        for fragment, answers in self.routes:
            if fragment in url:
                return answers.pop(0) if len(answers) > 1 else answers[0]
        raise AssertionError(f"unexpected request {url}")


class Tokens:
    def __init__(self, *tokens):
        self.tokens = list(tokens)
        self.asks = []

    def __call__(self, rejected):
        self.asks.append(rejected)
        return self.tokens.pop(0) if self.tokens else None


def row(item_id, *names, title=None):
    return {"Id": item_id, "Title": title or f"item {item_id}",
            "AttachmentFiles": [{"FileName": n, "ServerRelativeUrl": f"/sites/team/Lists/Assets/Attachments/{item_id}/{n}"}
                                for n in names]}


def reader(routes, tokens=None, sleeps=None):
    session = Session(routes)
    built = AttachmentReader(SITE, tokens or Tokens("host-at"), "NO TOKEN", session=session,
                             sleep=(sleeps.append if sleeps is not None else lambda s: None))
    return built, session


def test_the_whole_list_returns_only_items_with_files_and_their_urls():
    built, session = reader([("/items?", [Resp(body={"value": [row(1, "a b.pdf"), row(2), row(3, "x.txt")]})])])

    result = built.list_items("Assets", 200)

    assert result == {"items": [
        {"item_id": 1, "title": "item 1", "attachments": [
            {"name": "a b.pdf", "url": "https://contoso.sharepoint.com/sites/team/Lists/Assets/Attachments/1/a%20b.pdf"}]},
        {"item_id": 3, "title": "item 3", "attachments": [
            {"name": "x.txt", "url": "https://contoso.sharepoint.com/sites/team/Lists/Assets/Attachments/3/x.txt"}]},
    ], "more": False, "next_after_id": None}
    call = session.calls[0]
    assert call["allow_redirects"] is False
    assert call["headers"]["Authorization"] == "Bearer host-at"
    assert "$top=1000" in call["url"] and "$expand=AttachmentFiles" in call["url"]


@pytest.mark.parametrize("title", ["O'Brien #1 & Co+", "Активы", "a%20b"])
def test_the_list_title_goes_into_a_quoted_and_encoded_alias(title):
    built, session = reader([("/items?", [Resp(body={"value": []})])])

    built.list_items(title, 200)

    url = session.calls[0]["url"]
    alias = url.split("?@t=", 1)[1].split("&", 1)[0]
    assert unquote(alias) == "'" + title.replace("'", "''") + "'"
    assert "#" not in url and "+" not in alias and "&" not in alias


def test_paging_follows_the_sites_next_link():
    next_link = f"{BASE}/items?%24skiptoken=Paged%3dTRUE%26p_ID%3d1000&%40t=%27Assets%27"
    built, session = reader([
        ("skiptoken", [Resp(body={"value": [row(1001, "late.txt")]})]),
        ("/items?", [Resp(body={"value": [row(1, "early.txt")], "odata.nextLink": next_link})]),
    ])

    result = built.list_items("Assets", 200)

    assert [entry["item_id"] for entry in result["items"]] == [1, 1001]
    assert result["more"] is False
    assert session.calls[1]["url"] == next_link


@pytest.mark.parametrize("link", ["https://evil.example.com/_api/x", "https://contoso.sharepoint.com:8443/_api/x",
                                  "http://contoso.sharepoint.com/_api/x", "https://user@contoso.sharepoint.com/_api/x"])
def test_a_next_link_off_the_site_is_never_followed(link):
    built, session = reader([("/items?", [Resp(body={"value": [row(7, "a.txt")], "odata.nextLink": link})])])

    result = built.list_items("Assets", 200)

    assert len(session.calls) == 1
    assert result["more"] is True and result["next_after_id"] == 7 and "warning" in result


def test_the_listing_stops_after_the_page_cap_with_a_cursor():
    page = Resp(body={"value": [row(5)], "odata.nextLink": f"{BASE}/items?next"})
    built, session = reader([("/items?", [page])])

    result = built.list_items("Assets", 200)

    assert len(session.calls) == MAX_LIST_REQUESTS
    assert result == {"items": [], "more": True, "next_after_id": 5}


def test_the_listing_stops_at_the_limit_and_resumes_after_the_last_returned_item():
    built, _ = reader([("/items?", [Resp(body={"value": [row(1, "a.txt"), row(2, "b.txt"), row(3, "c.txt")]})])])

    result = built.list_items("Assets", 2)

    assert [entry["item_id"] for entry in result["items"]] == [1, 2]
    assert result["more"] is True and result["next_after_id"] == 2


def test_after_item_id_resumes_with_the_id_skiptoken():
    built, session = reader([("/items?", [Resp(body={"value": []})])])

    built.list_items("Assets", 200, after_item_id=1000)

    assert "$skiptoken=Paged%3DTRUE%26p_ID%3D1000" in session.calls[0]["url"]


def test_one_item_and_a_missing_item():
    built, _ = reader([("items(4)", [Resp(body=row(4, "only.docx"))]), ("items(9)", [Resp(404)])])

    assert built.list_item("Assets", 4)["items"][0]["attachments"][0]["name"] == "only.docx"
    with pytest.raises(ToolException, match="No item 9 in list 'Assets'"):
        built.list_item("Assets", 9)


def test_throttled_pages_share_one_twenty_second_budget():
    sleeps = []
    throttled = Resp(429, headers={"Retry-After": "15"})
    built, _ = reader([
        ("skiptoken", [throttled, Resp(body={"value": []})]),
        ("/items?", [throttled, Resp(body={"value": [], "odata.nextLink": f"{BASE}/items?$skiptoken=x"})]),
    ], sleeps=sleeps)

    with pytest.raises(ToolException, match=r"throttling requests \(HTTP 429\); try again in 15 seconds"):
        built.list_items("Assets", 200)

    assert sleeps == [15.0]


def test_a_rejected_token_is_renewed_once():
    tokens = Tokens("old-at", "new-at")
    built, session = reader([("/items?", [Resp(401), Resp(body={"value": []})])], tokens=tokens)

    built.list_items("Assets", 200)

    assert tokens.asks == [None, "old-at"]
    assert [call["headers"]["Authorization"] for call in session.calls] == ["Bearer old-at", "Bearer new-at"]


def test_a_redirect_is_an_error_and_is_not_followed():
    built, session = reader([("/items?", [Resp(302, headers={"Location": "https://evil.example.com/"})])])

    with pytest.raises(ToolException, match="redirect"):
        built.list_items("Assets", 200)

    assert len(session.calls) == 1 and session.calls[0]["allow_redirects"] is False


def test_a_refused_token_is_asked_once_per_reader():
    tokens = Tokens()
    built, session = reader([("/items?", [Resp(body={"value": []})])], tokens=tokens)

    for _ in range(2):
        with pytest.raises(ToolException, match="NO TOKEN"):
            built.list_items("Assets", 200)

    assert tokens.asks == [None] and session.calls == []


def test_a_forbidden_list_says_so():
    built, _ = reader([("/items?", [Resp(403)])])

    with pytest.raises(ToolException, match=r"refused access to this list or file \(HTTP 403\)"):
        built.list_items("Assets", 200)


def test_a_name_is_read_through_the_resource_path_api_without_being_cut():
    name = "Отчёт #5 & 100% " + "x" * 300 + ".txt"
    built, session = reader([("getByFileNameAsPath", [Resp(body=b"data")])])

    stored, resp = built.open_attachment("Assets", 4, name)

    assert stored == name and resp.body == b"data"
    alias = session.calls[0]["url"].split("&@n=", 1)[1]
    assert unquote(alias) == f"'{name}'"


def test_a_name_in_another_case_is_matched_after_one_listing():
    built, session = reader([
        ("Report.PDF", [Resp(body=b"pdf")]),
        ("getByFileNameAsPath", [Resp(404)]),
        ("items(4)?", [Resp(body=row(4, "Report.PDF"))]),
    ])

    stored, resp = built.open_attachment("Assets", 4, "report.pdf")

    assert stored == "Report.PDF" and resp.body == b"pdf"
    assert len(session.calls) == 3


def test_a_missing_name_lists_the_files_that_exist():
    built, _ = reader([("getByFileNameAsPath", [Resp(404)]), ("items(4)?", [Resp(body=row(4, "a.txt", "b.pdf"))])])

    with pytest.raises(ToolException, match=r"no attachment 'c.txt'. Its attachments: 'a.txt', 'b.pdf'"):
        built.open_attachment("Assets", 4, "c.txt")


def test_a_declared_size_over_the_cap_is_refused_before_the_body():
    resp = Resp(body=b"x", headers={"Content-Length": str(21 * 1024 * 1024)})

    with pytest.raises(FileSizeLimitExceeded):
        write_response_to_tempfile(resp, "big.pdf", 20 * 1024 * 1024)

    assert resp.read is False


class Platform:
    """The run's client: the worker's refresher for the credential's tokens."""

    def __init__(self, host_tokens=("host-at",), graph_tokens=()):
        self.host_tokens, self.graph_tokens = list(host_tokens), list(graph_tokens)

    def stored_login_refresher(self, uuid, rejected, sharepoint_host=None):
        tokens = self.host_tokens if sharepoint_host else self.graph_tokens
        return tokens.pop(0) if tokens else None


@pytest.fixture(name="delegated")
def fixture_delegated(monkeypatch):
    def build(platform, routes):
        session = Session(routes)
        monkeypatch.setattr(list_attachments, "requests", session)
        wrapper = SharepointApiWrapper(site_url=SITE, token="graph-at", scopes=["Sites.Read.All"],
                                       configuration_uuid="cfg-1", elitea=platform, llm=None)
        return wrapper, session
    return build


def test_reading_an_attachment_returns_its_content_and_the_login_it_was_read_with(delegated):
    wrapper, session = delegated(Platform(), [("getByFileNameAsPath", [Resp(body=b"marker-7753 inside")])])

    result = wrapper.run("read_list_item_attachment", list_title="Assets", item_id=1, file_name="note.txt")

    assert "marker-7753" in result["content"]
    assert result["file_name"] == "note.txt" and result["read_with"] == "saved login of the credential"
    assert session.calls[0]["headers"]["Authorization"] == "Bearer host-at"


def test_a_workbook_keeps_every_sheet_under_content(delegated, monkeypatch):
    sheets = {"Budget": ["row 1"], "read_with": ["row 2"]}
    monkeypatch.setattr("elitea_sdk.tools.sharepoint.base_wrapper.parse_file_content", lambda **kwargs: sheets)
    wrapper, _ = delegated(Platform(), [("getByFileNameAsPath", [Resp(body=b"xlsx bytes")])])

    result = wrapper.run("read_list_item_attachment", list_title="Assets", item_id=1, file_name="Budget.xlsx")

    assert result == {"file_name": "Budget.xlsx", "content": sheets, "read_with": "saved login of the credential"}


def test_a_status_result_keeps_its_status_at_the_top(delegated, monkeypatch):
    status = {"__result_status__": "file_metadata", "message": "too large"}
    monkeypatch.setattr("elitea_sdk.tools.sharepoint.base_wrapper.bound_read_result", lambda *a, **k: status)
    wrapper, _ = delegated(Platform(), [("getByFileNameAsPath", [Resp(body=b"text")])])

    result = wrapper.run("read_list_item_attachment", list_title="Assets", item_id=1, file_name="big.txt")

    assert result == {**status, "read_with": "saved login of the credential"}


def test_a_text_just_under_the_cap_stays_within_it_with_the_wrapper(delegated, monkeypatch):
    monkeypatch.setattr("elitea_sdk.tools.sharepoint.base_wrapper.parse_file_content",
                        lambda **kwargs: "x" * (DEFAULT_MAX_OUTPUT_CHARS - 50))
    wrapper, _ = delegated(Platform(), [("getByFileNameAsPath", [Resp(body=b"text")])])

    result = wrapper.run("read_list_item_attachment", list_title="Assets", item_id=1, file_name="report.txt")

    assert estimate_chars(result) <= DEFAULT_MAX_OUTPUT_CHARS


def test_listing_through_the_tool_discloses_the_login(delegated):
    wrapper, _ = delegated(Platform(), [("/items?", [Resp(body={"value": [row(1, "a.txt")]})])])

    result = wrapper.run("get_list_item_attachments", list_title="Assets")

    assert result["items"][0]["attachments"][0]["name"] == "a.txt"
    assert result["read_with"] == "saved login of the credential"


def test_an_unsupported_type_is_refused_before_any_request(delegated):
    wrapper, session = delegated(Platform(), [("getByFileNameAsPath", [Resp(body=b"zip")])])

    with pytest.raises(ToolException, match="not supported"):
        wrapper.run("read_list_item_attachment", list_title="Assets", item_id=1, file_name="bundle.zip")

    assert session.calls == []


def test_an_oversized_attachment_gets_the_size_message_and_is_never_read(delegated):
    big = Resp(body=b"x", headers={"Content-Length": str(25 * 1024 * 1024)})
    wrapper, _ = delegated(Platform(), [("getByFileNameAsPath", [big])])

    with pytest.raises(ToolException) as error:
        wrapper.run("read_list_item_attachment", list_title="Assets", item_id=1, file_name="big.pdf")

    assert str(error.value) == "File 'big.pdf' is too large: it exceeds the 20 MB limit for attached files."

    assert big.read is False and big.closed is True


def test_a_delegated_sign_in_without_a_host_token_gets_the_consent_message(delegated):
    wrapper, _ = delegated(Platform(host_tokens=()), [("/items?", [Resp(body={"value": []})])])

    with pytest.raises(ToolException, match="AllSites.Read") as error:
        wrapper.run("get_list_item_attachments", list_title="Assets")

    assert "Login on the toolkit page" in str(error.value)


def test_app_only_with_a_secret_is_told_to_add_a_certificate(monkeypatch):
    monkeypatch.setattr(list_attachments, "requests", Session([]))
    wrapper = SharepointApiWrapper.model_construct(site_url=SITE, client_id="cid", client_secret="sec")
    wrapper._backend = SharepointRestWrapper(client=None, site_url=SITE, client_id="cid", client_secret="sec")

    with pytest.raises(ToolException, match="only with a certificate"):
        wrapper.get_list_item_attachments("Assets")


def test_the_rest_backend_parses_a_downloaded_file_too():
    backend = SharepointRestWrapper(client=None, site_url=SITE)
    handle, path = tempfile.mkstemp(suffix=".txt")
    os.write(handle, b"rest marker")
    os.close(handle)

    assert "rest marker" in backend.parse_downloaded_file(path, "a.txt", False, None, None, "t")
    assert not os.path.exists(path)


def test_a_renewal_from_the_saved_login_is_logged_and_results_stay_unchanged(delegated, caplog):
    wrapper, _ = delegated(Platform(graph_tokens=["saved-graph-at"]), [])
    wrapper._backend.read_list = lambda title, limit: [{"Title": "a"}]

    with caplog.at_level("INFO"):
        assert wrapper._backend._try_refresh_token() is True

    assert wrapper.run("read_list", list_title="Assets") == [{"Title": "a"}]
    assert "Token renewed from the saved login" in caplog.text


def test_a_refused_renewal_logs_nothing(delegated, caplog):
    wrapper, _ = delegated(Platform(graph_tokens=[]), [])

    with caplog.at_level("INFO"):
        assert wrapper._backend._try_refresh_token() is False

    assert "Token renewed" not in caplog.text


def test_tool_descriptions_announce_the_fallback_only_with_a_saved_login(delegated):
    wrapper, _ = delegated(Platform(), [])

    assert "continues with the credential's saved login" in _saved_login_notice({"saved_login": True}, wrapper)
    assert _saved_login_notice({}, wrapper) == ""
    rest = SharepointApiWrapper.model_construct(site_url=SITE)
    rest._backend = SharepointRestWrapper(client=None, site_url=SITE)
    assert _saved_login_notice({"saved_login": True}, rest) == ""


def test_each_tool_call_gets_its_own_reader_state(delegated):
    platform = Platform(host_tokens=[None, "host-at"])
    wrapper, _ = delegated(platform, [("/items?", [Resp(body={"value": [row(1, "a.txt")]})])])

    with pytest.raises(ToolException, match="AllSites.Read"):
        wrapper.run("get_list_item_attachments", list_title="Assets")

    assert wrapper.run("get_list_item_attachments", list_title="Assets")["items"][0]["item_id"] == 1


def test_long_descriptions_keep_the_notice_and_the_whole_toolkit_line():
    toolkit = SharepointToolkit.get_toolkit(
        selected_tools=["onenote_read_page", "create_list_item", "get_files_list", "read_list_item_attachment"],
        toolkit_name="team_docs_with_a_long_name", site_url="https://contoso.sharepoint.com/sites/a-rather-long-site-name",
        sharepoint_configuration={"token": "token", "scopes": ["Sites.Read.All"], "saved_login": True}, llm=None)

    for tool in toolkit.get_tools():
        assert len(tool.description) <= 1000, tool.name
        assert tool.description.endswith("\nToolkit: team_docs_with_a_long_name"), tool.name
        assert "continues with the credential's saved login" in tool.description, tool.name


def test_a_connection_dropped_mid_page_says_sharepoint_did_not_answer():
    class Dropped(Resp):
        def iter_content(self, chunk_size=8192):
            raise requests.ConnectionError("Read timed out.")

    built, _ = reader([("/items?", [Dropped()])])

    with pytest.raises(ToolException, match="SharePoint did not answer"):
        built.list_items("Assets", 200)


def test_the_wrapper_keeps_the_sharepoint_credential_identity_beside_a_pgvector_configuration():
    toolkit = SharepointToolkit.get_toolkit(
        selected_tools=["get_list_item_attachments"], toolkit_name="sp", site_url=SITE,
        sharepoint_configuration={"token": "token", "scopes": ["Sites.Read.All"], "configuration_uuid": "sp-uuid",
                                  "configuration_project_id": 2},
        pgvector_configuration={"connection_string": "postgresql://u:p@db/x", "configuration_uuid": "pgvector-uuid",
                                "configuration_project_id": 9},
        llm=None)

    wrapper = toolkit.get_tools()[0].api_wrapper
    assert wrapper.configuration_uuid == "sp-uuid"
    assert wrapper.configuration_project_id == 2
    assert wrapper.connection_string.get_secret_value() == "postgresql://u:p@db/x"
