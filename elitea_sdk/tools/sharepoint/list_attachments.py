"""SharePoint REST reads of list item attachments (#7753): Microsoft Graph has no API for them.

Every request goes to the toolkit's own site with a SharePoint token of the site's host, never follows a redirect,
and shares one throttling budget per tool call.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests
from langchain_core.tools import ToolException

from .graph_retry import TRANSIENT_ERRORS, send_with_retry
from .library_metadata import MAX_RESPONSE_BYTES, REQUEST_TIMEOUT
from .site_page_tools import MAX_LIST_REQUESTS, MAX_THROTTLE_WAIT
from .site_pages import https_parts

logger = logging.getLogger(__name__)

ITEMS_PER_PAGE = 1000
JSON_ACCEPT = "application/json;odata=nometadata"
_ATTACHMENT_FIELDS = ("$select=Id,Title,AttachmentFiles/FileName,AttachmentFiles/ServerRelativeUrl"
                      "&$expand=AttachmentFiles")
READ_WITH = "saved login of the credential"


def _alias(value: str) -> str:
    return quote("'" + value.replace("'", "''") + "'", safe="")


class _NotFound(Exception):
    """SharePoint answered 404."""


class AttachmentReader:
    """Lists and opens the attachments of the toolkit site's list items; one reader serves one tool call."""

    def __init__(self, site_url: str, get_token: Callable[[Optional[str]], Optional[str]], no_token_message: str,
                 session=None, sleep: Optional[Callable[[float], None]] = None):
        parts = https_parts(site_url or "")
        if parts is None:
            raise ToolException("List attachments need an https SharePoint site URL.")
        self._site = site_url.rstrip("/")
        self._host = parts.hostname.lower()
        self._get_token = get_token
        self._no_token_message = no_token_message
        self._session = session or requests
        self._sleep = sleep or time.sleep
        self._token: Optional[str] = None
        self._refused = False
        self._waited = 0.0

    def _sleep_within_budget(self, seconds: float) -> None:
        self._waited += seconds
        self._sleep(seconds)

    def _remaining_wait(self) -> float:
        return max(0.0, MAX_THROTTLE_WAIT - self._waited)

    def _bearer(self) -> str:
        if self._token is None and not self._refused:
            self._token = self._get_token(None)
            self._refused = not self._token
        if self._refused:
            raise ToolException(self._no_token_message)
        return self._token

    def _get(self, url: str, accept: str) -> requests.Response:
        def send():
            return self._session.get(url, timeout=REQUEST_TIMEOUT, allow_redirects=False, stream=True,
                                     headers={"Authorization": f"Bearer {self._bearer()}", "Accept": accept})

        try:
            resp = send_with_retry(send, self._sleep_within_budget, self._remaining_wait())
            if resp.status_code == 401:
                fresh = self._get_token(self._token)
                if fresh and fresh != self._token:
                    resp.close()
                    self._token = fresh
                    resp = send_with_retry(send, self._sleep_within_budget, self._remaining_wait())
        except TRANSIENT_ERRORS as exc:
            logger.warning("[SP-attachments] SharePoint did not answer: %s", type(exc).__name__)
            raise ToolException("SharePoint did not answer; try again shortly.")
        self._check(resp)
        return resp

    @staticmethod
    def _check(resp: requests.Response) -> None:
        status = resp.status_code
        if status < 300:
            return
        resp.close()
        if status == 404:
            raise _NotFound()
        if status in (429, 503, 504):
            wait = (resp.headers or {}).get("Retry-After")
            when = f" in {wait} seconds" if wait and wait.isdigit() else " shortly"
            raise ToolException(f"SharePoint is throttling requests (HTTP {status}); try again{when}.")
        if status == 401:
            raise ToolException("SharePoint refused the sign-in (HTTP 401). Sign in again with Login on the "
                                "toolkit page.")
        if status == 403:
            raise ToolException("SharePoint refused access to this list or file (HTTP 403).")
        if 300 <= status < 400:
            raise ToolException("SharePoint answered with a redirect, which is not followed.")
        logger.warning("[SP-attachments] SharePoint answered HTTP %s", status)
        raise ToolException(f"SharePoint answered HTTP {status}.")

    def _json(self, url: str) -> dict:
        resp = self._get(url, JSON_ACCEPT)
        try:
            declared = (resp.headers or {}).get("Content-Length")
            if declared and declared.isdigit() and int(declared) > MAX_RESPONSE_BYTES:
                raise ToolException("A SharePoint list response is larger than the allowed size.")
            chunks, size = [], 0
            for chunk in resp.iter_content(chunk_size=64 * 1024):
                size += len(chunk)
                if size > MAX_RESPONSE_BYTES:
                    raise ToolException("A SharePoint list response is larger than the allowed size.")
                chunks.append(chunk)
        except TRANSIENT_ERRORS as exc:
            logger.warning("[SP-attachments] SharePoint stopped answering mid-response: %s", type(exc).__name__)
            raise ToolException("SharePoint did not answer; try again shortly.")
        finally:
            resp.close()
        try:
            return json.loads(b"".join(chunks) or b"{}")
        except ValueError:
            raise ToolException("SharePoint returned a response that is not JSON.")

    def _list_base(self) -> str:
        return f"{self._site}/_api/web/lists/getbytitle(@t)"

    def _entry(self, row: dict) -> dict:
        return {
            "item_id": row.get("Id"),
            "title": row.get("Title"),
            "attachments": [
                {"name": att.get("FileName"),
                 "url": f"https://{self._host}{quote(att.get('ServerRelativeUrl') or '', safe='/')}"}
                for att in row.get("AttachmentFiles") or []
            ],
        }

    def _is_own_site_link(self, link: str) -> bool:
        parts = https_parts(link)
        return parts is not None and parts.hostname.lower() == self._host

    def list_item(self, list_title: str, item_id: int) -> dict:
        """The attachments of one item."""
        url = f"{self._list_base()}/items({item_id})?@t={_alias(list_title)}&{_ATTACHMENT_FIELDS}"
        try:
            row = self._json(url)
        except _NotFound:
            raise ToolException(f"No item {item_id} in list '{list_title}' on this site (or no such list).")
        entry = self._entry(row)
        return {"items": [entry] if entry["attachments"] else [], "more": False, "next_after_id": None}

    def list_items(self, list_title: str, limit: int, after_item_id: Optional[int] = None) -> dict:
        """The items that have attachments, in id order, at most ``limit`` of them and ``MAX_LIST_REQUESTS`` pages."""
        url = f"{self._list_base()}/items?@t={_alias(list_title)}&{_ATTACHMENT_FIELDS}&$top={ITEMS_PER_PAGE}"
        if after_item_id:
            url += f"&$skiptoken={quote(f'Paged=TRUE&p_ID={after_item_id}', safe='')}"
        items: List[dict] = []
        last_id = after_item_id
        result: Dict[str, object] = {"items": items, "more": False, "next_after_id": None}
        for _ in range(MAX_LIST_REQUESTS):
            try:
                body = self._json(url)
            except _NotFound:
                raise ToolException(f"List '{list_title}' not found on site.")
            for row in body.get("value") or []:
                last_id = row.get("Id", last_id)
                entry = self._entry(row)
                if not entry["attachments"]:
                    continue
                items.append(entry)
                if len(items) >= limit:
                    result.update(more=True, next_after_id=last_id)
                    return result
            next_link = body.get("odata.nextLink")
            if not next_link:
                return result
            if not self._is_own_site_link(next_link):
                result.update(more=True, next_after_id=last_id,
                              warning="SharePoint pointed the next page outside this site; the listing stopped.")
                return result
            url = next_link
        result.update(more=True, next_after_id=last_id)
        return result

    def open_attachment(self, list_title: str, item_id: int, file_name: str) -> Tuple[str, requests.Response]:
        """(the stored file name, its streamed content); a name in another case is matched after one listing."""
        try:
            return file_name, self._open(list_title, item_id, file_name)
        except _NotFound:
            pass
        names = [att["name"] for entry in self.list_item(list_title, item_id)["items"] for att in entry["attachments"]]
        match = next((name for name in names if name.casefold() == file_name.casefold()), None)
        if match is None:
            listed = ", ".join(repr(name) for name in names) or "none"
            raise ToolException(f"Item {item_id} of list '{list_title}' has no attachment '{file_name}'. "
                                f"Its attachments: {listed}.")
        try:
            return match, self._open(list_title, item_id, match)
        except _NotFound:
            raise ToolException(f"Attachment '{match}' could not be read.")

    def _open(self, list_title: str, item_id: int, file_name: str) -> requests.Response:
        url = (f"{self._list_base()}/items({item_id})/AttachmentFiles/getByFileNameAsPath(DecodedUrl=@n)/$value"
               f"?@t={_alias(list_title)}&@n={_alias(file_name)}")
        return self._get(url, "*/*")
