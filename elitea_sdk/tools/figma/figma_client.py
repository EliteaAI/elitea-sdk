import json
import time
from types import SimpleNamespace
from typing import Any, Dict, Optional, Union

import requests
from FigmaPy import FigmaPy
from FigmaPy.models import ProjectFiles, TeamProjects
from langchain_core.tools import ToolException

from ...runtime.utils.auth_refresh import refresh_on_401
from .auth import FOLDERS_SCOPE_NEEDED, SIGN_IN_AGAIN, token_rejected

# Figma ends oversized requests itself (reported at about 55 s), so 75 s of silence is a stalled connection
REQUEST_TIMEOUT = (10, 75)
# A longer Retry-After (hours or days for View and Collab seats) is reported at once instead of waited for
MAX_RATE_LIMIT_WAIT = 120


def _retry_after(response: requests.Response) -> Optional[float]:
    try:
        return max(0.0, float(response.headers.get("Retry-After")))
    except (TypeError, ValueError):
        return None


def _request(method: str, url: str, **kwargs) -> requests.Response:
    """One repeat for a connection that stalled while opening, common on api.figma.com; nothing was sent by then."""
    started = time.monotonic()
    try:
        return requests.request(method, url, timeout=REQUEST_TIMEOUT, **kwargs)
    except requests.Timeout:
        # A silent answer takes the whole read limit, so an earlier timeout is the connect or TLS phase
        if time.monotonic() - started >= REQUEST_TIMEOUT[1]:
            raise
        return requests.request(method, url, timeout=REQUEST_TIMEOUT, **kwargs)


def _wait_text(seconds: float) -> str:
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            count = round(seconds / size)
            return f"about {count} {unit}{'s' if count != 1 else ''}"
    return "less than a minute"


class FigmaRateLimited(ToolException):
    """Figma refuses for longer than a run can wait; the retry helpers must not repeat the call."""

    def __init__(self, response: requests.Response):
        wait, link = _retry_after(response), response.headers.get("X-Figma-Upgrade-Link")
        super().__init__(
            "Figma rate limit reached. "
            + (f"Figma accepts new requests in {_wait_text(wait)}. " if wait is not None else "Try again later. ")
            + "The limit depends on your Figma seat and on the plan of the team that owns the file."
            + (f" To raise it, see {link}" if link else ""))
        # The marker tools/utils/retry.py reads as final
        self.response = SimpleNamespace(headers={"x-should-retry": "false"})


class EliteAFigmaPy(FigmaPy):
    """A thin wrapper over FigmaPy that exposes HTTP error details via ToolkitException.

    This class overrides ``api_request`` so that:
    - On 2xx responses it returns the parsed JSON body (same as the original).
    - On non-2xx responses it raises ``ToolkitException`` with status code and body
      instead of silently returning ``None``.
    """

    def __init__(self, token, oauth2=False, fetch=None):
        super().__init__(token, oauth2)
        self._fetch = fetch

    def _send(self, send) -> requests.Response:
        if not self.oauth2:
            return send({"X-Figma-Token": f"{self.api_token}", "Content-Type": "application/json"})
        # Worker threads share this client: each renews against the token it sent, so one refresh serves them all
        response = refresh_on_401(
            lambda token: send({"Authorization": f"Bearer {token}", "Content-Type": "application/json"}),
            lambda: self.api_token, lambda token: setattr(self, "api_token", token), self._fetch, token_rejected)
        if token_rejected(response):
            raise ToolException(SIGN_IN_AGAIN)
        return response

    def api_request(self, endpoint: str, method: str = "get", payload: Optional[str] = None,
                    version: str = "v1") -> Dict[str, Any]:
        method = method.lower()

        if payload is None:
            payload = ""

        url = f"{self.api_uri.replace('/v1/', f'/{version}/')}{endpoint}"

        try:
            if method not in ("head", "delete", "get", "options", "post", "put"):
                raise ToolException(f"Unsupported HTTP method: {method}")
            def call() -> requests.Response:
                return self._send(lambda header: _request(method, url, headers=header, data=payload))

            response = call()
            wait = _retry_after(response) if response.status_code == 429 else None
            if wait is not None and wait <= MAX_RATE_LIMIT_WAIT:
                time.sleep(wait)
                response = call()
            if response.status_code == 429:
                raise FigmaRateLimited(response)

            # Happy path: 2xx -> return parsed JSON
            if 200 <= response.status_code < 300:
                try:
                    return json.loads(response.text)
                except json.JSONDecodeError:
                    # Fallback: return raw text wrapped in a dict
                    return {"raw": response.text}

            # Error path: raise with as much context as we can
            try:
                data: Any = response.json()
            except ValueError:
                data = None

            message = response.text or f"HTTP {response.status_code} {response.reason}"

            # Build a detailed error string, since ToolException has no payload kwarg
            details = data or {"status": response.status_code, "message": message}
            raise ToolException(
                f"Figma API error {response.status_code}: {message}. Details: {details}"
            )

        except (requests.HTTPError, requests.exceptions.SSLError, requests.RequestException) as e:
            if isinstance(e, requests.Timeout) or "timed out" in str(e):
                # "timeout" in the text lets the page loader split a request that was too large
                raise ToolException("Figma API timeout: Figma did not answer in time. "
                                    "Try again, or ask for a smaller part of the file.") from e
            # Network / transport-level issues
            raise ToolException(f"Figma API request failed: {e}") from e

    def _folders_request(self, endpoint: str) -> Dict[str, Any]:
        try:
            return self.api_request(endpoint, version="v2")
        except ToolException as e:
            if "invalid scope" in str(e).lower():
                raise ToolException(FOLDERS_SCOPE_NEEDED) from e
            raise

    # New OAuth apps get folders:read, which opens only the v2 folder endpoints; personal tokens keep v1
    def get_team_projects(self, team_id):
        if not self.oauth2:
            return super().get_team_projects(team_id)
        return TeamProjects(self._folders_request(f"teams/{team_id}/folders")["folders"])

    def get_project_files(self, project_id):
        if not self.oauth2:
            return super().get_project_files(project_id)
        return ProjectFiles(self._folders_request(f"folders/{project_id}/files")["files"])

    def post_comment(
        self,
        file_key: str,
        message: str,
        client_meta: Optional[Union[Dict, str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Create a comment on a file. Fixes payload formatting bugs in FigmaPy."""
        payload: Dict[str, Any] = {"message": message}
        if client_meta is not None:
            payload["client_meta"] = client_meta

        return self.api_request(
            f"files/{file_key}/comments",
            method="post",
            payload=json.dumps(payload),
        )
