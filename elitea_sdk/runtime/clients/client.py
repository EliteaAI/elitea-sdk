import functools
import logging
import traceback
from copy import deepcopy

import requests
from urllib.parse import quote, urlparse

from typing import Dict, Iterable, List, Any, Optional, Tuple, Union

from langchain_core.messages import (
    AIMessage, HumanMessage,
    SystemMessage, BaseMessage,
)
from langchain_core.tools import ToolException
from langgraph.store.base import BaseStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_anthropic import ChatAnthropic
from pydantic import ValidationError

from ..langchain.assistant import Assistant as LangChainAssistant
from .artifact import Artifact
from .sandbox_client import in_project
from ..middleware import (
    InputGuardMiddleware,
    LoggingStrategy,
    ProjectContextMiddleware,
    SensitiveToolGuardMiddleware,
    TransformErrorStrategy,
)
from ..middleware.builder import BuilderMiddleware
from ..middleware.sensitive_tool_guard import normalize_auto_approve
from ..utils.mcp_oauth import McpAuthorizationRequired
from ..credential_slots import REASON_CODE_RE, GovernedCredentialError
from ..utils.internal_run_auth import is_run_token_bearer, run_not_live_code
from ..utils.toolkit_identity import is_local_mcp
from ..exceptions import AgentAccessDeniedError, SkillBodyUnavailable, SkillFileUnavailable, budget_exceeded_from
from ..tool_outcome import ToolOutcome, ToolResultStatus, classify_tool_error, retriable_for
from ...tools import get_available_toolkit_models, instantiate_toolkit
from ...tools.base_indexer_toolkit import IndexTools, read_declared_failure
from ...tools.exceptions import ToolkitConfigurationError
from ..middleware.tool_exception_handler import ToolExceptionHandlerMiddleware
from ...configurations import get_class_configurations

logger = logging.getLogger(__name__)

# Consumed by the LLM gateway (runtime_interface_litellm), never forwarded to the provider.
MODEL_PROJECT_HEADER = "X-Elitea-Model-Project-Id"

THINKING_BUDGET_TOKENS = {"low": 2048, "medium": 4096, "high": 9092}
# Per-read httpx timeout: caps the gap between stream chunks, not total duration.
LLM_STREAM_IDLE_TIMEOUT = 300
# Name tokens that predate the stored thinking_type field; consulted only while a
# model row still has that field null (#6819). Delete once every row carries it.
ADAPTIVE_ONLY_NAME_TOKENS = ("opus-4-7", "opus_4_7", "opus-4.7",
                             "opus-4-8", "opus_4_8", "opus-4.8",
                             "sonnet-5", "sonnet_5",
                             "opus-5", "opus_5")


def resolve_thinking_type(model_name: str, configured: Optional[str]) -> str:
    """The Anthropic thinking mode to send: the model row's field, else the legacy name tuple."""
    if configured in ("adaptive", "enabled", "always_on"):
        return configured
    model_name_lower = (model_name or "").lower()
    if any(token in model_name_lower for token in ADAPTIVE_ONLY_NAME_TOKENS):
        return "adaptive"
    return "enabled"


# Canonical app_type values
APP_TYPE_AGENT = "agent"      # Standard LangGraph react agent with tools
APP_TYPE_PIPELINE = "pipeline"  # Graph-based workflow agent
APP_TYPE_PREDICT = "predict"    # Special agent without memory store

# Legacy app_type mappings for backwards compatibility
_APP_TYPE_ALIASES = {
    "react": APP_TYPE_AGENT,
    "openai": APP_TYPE_AGENT,
    "elitea": APP_TYPE_AGENT,
    "llama": APP_TYPE_AGENT,
    "dial": APP_TYPE_AGENT,
    "autogen": APP_TYPE_AGENT,
    # Canonical types map to themselves
    "agent": APP_TYPE_AGENT,
    "pipeline": APP_TYPE_PIPELINE,
    "predict": APP_TYPE_PREDICT,
}


def normalize_app_type(app_type: str) -> str:
    """
    Normalize app_type to canonical value.

    Canonical types:
    - 'agent': Standard LangGraph react agent (replaces react, openai, elitea, llama, dial, autogen)
    - 'pipeline': Graph-based workflow agent
    - 'predict': Special agent without memory store

    Args:
        app_type: Raw app_type string from API or config

    Returns:
        Normalized canonical app_type
    """
    normalized = _APP_TYPE_ALIASES.get(app_type, APP_TYPE_AGENT)
    if app_type and app_type != normalized:
        logger.debug("Normalized app_type to canonical form")
    return normalized


class ApiDetailsRequestError(Exception):
    def __init__(self, *args, status_code: int | None = None, body=None):
        super().__init__(*args)
        self.status_code = status_code
        self.body = body


def _governed_refusal_code(client, response) -> Optional[str]:
    """The reason code of a governed refusal (``{"code", "message"}``, #7229) of a run on its run token, or None for
    any other reply or client (a legacy run keeps its editor-access error)."""
    if not is_run_token_bearer(client):
        return None
    try:
        body = response.json()
    except ValueError:
        return None
    code = body.get('code') if isinstance(body, dict) else None
    return code if isinstance(code, str) and REASON_CODE_RE.match(code) else None


class AuthSessionExpiredError(Exception):
    """ Platform rejected the runtime's auth session (expired or invalidated) """


# Values the Schedules API of elitea_core accepts (models/pd/schedule_list.py)
SCHEDULE_LIST_MAX_LIMIT = 100
SCHEDULE_LIST_FILTERS = frozenset(
    {'entity_type', 'status', 'enabled', 'owner_ids', 'entity_id', 'version_id', 'index_name', 'search', 'sort_by',
     'sort_order'})
SCHEDULE_INDEX_NAME_MAX_LENGTH = 256
SCHEDULE_MAX_ID = 2 ** 31 - 1
SCHEDULE_RUN_STATUSES = frozenset(
    {'running', 'success', 'failed', 'skipped', 'blocked', 'waiting_for_approval'})
SCHEDULE_SORT_BY = frozenset({'name', 'entity_name', 'entity_type', 'next_run', 'last_run', 'enabled'})
SCHEDULE_SORT_ORDER = frozenset({'asc', 'desc'})
SCHEDULE_ENTITY_TYPES = frozenset({'agent', 'pipeline', 'toolkit_index'})
SCHEDULE_TRIGGERS = ('manual', 'test')


def _on_app_load_path(build):
    # The agent being built joins the load path, so a sub-agent cycle back to it (root included) is cut
    @functools.wraps(build)
    def wrapper(self, application_id, application_version_id, *args, **kwargs):
        from ..toolkits.tools import _APP_LOAD_STACK
        try:
            key = (int(application_id), int(application_version_id))
        except (TypeError, ValueError):
            return build(self, application_id, application_version_id, *args, **kwargs)
        stack = _APP_LOAD_STACK.get()
        if key in stack:
            return build(self, application_id, application_version_id, *args, **kwargs)
        token = _APP_LOAD_STACK.set(stack | {key})
        try:
            return build(self, application_id, application_version_id, *args, **kwargs)
        finally:
            _APP_LOAD_STACK.reset(token)
    return wrapper


class EliteAClient:
    def __init__(self,
                 base_url: str,
                 project_id: int,
                 auth_token: str,
                 api_extra_headers: Optional[dict] = None,
                 auth_session: Optional[str] = None,
                 session_cookie_name: Optional[str] = None,
                 **kwargs):

        self.base_url = base_url.rstrip('/')
        # User-facing host for links returned to users/LLMs; base_url may be in-cluster only (#6985)
        self.public_url = (kwargs.get('public_url') or self.base_url).rstrip('/')
        self.api_v2_path = '/api/v2'
        self.llm_path = '/llm/v1'
        self.allm_path = '/llm'
        self.project_id = project_id
        self.auth_token = auth_token
        self.auth_session = auth_session if not auth_token else None
        self.session_cookie_name = session_cookie_name
        self.headers = {}
        if auth_token:
            self.headers["Authorization"] = f"Bearer {auth_token}"
        if api_extra_headers is not None:
            self.headers.update(api_extra_headers)
        # Kept separate so LLM call path (default_headers on ChatOpenAI /
        # ChatAnthropic) can forward identity headers (e.g. X-Project-Id) that
        # the platform proxy uses to bill the correct team.
        self.api_extra_headers = dict(api_extra_headers) if api_extra_headers else {}
        # Injected by the indexer; signs tool spend records with a key the SDK never sees
        self.tool_spend_signer = kwargs.get('tool_spend_signer')
        self.base_app_url = f"{self.base_url}{self.api_v2_path}/elitea_core/application/prompt_lib/"
        self.base_public_app_url = f"{self.base_url}{self.api_v2_path}/elitea_core/public_application/prompt_lib/"
        self.app = f"{self.base_app_url}{self.project_id}"
        self.mcp_tools_list = f"{self.base_url}{self.api_v2_path}/elitea_core/tools_list/{self.project_id}"
        self.mcp_tools_call = f"{self.base_url}{self.api_v2_path}/elitea_core/tools_call/{self.project_id}"
        self.tool_spend_check_url = f"{self.base_url}{self.api_v2_path}/elitea_core/tool_spend_check/prompt_lib/{self.project_id}"
        self.tool_spend_record_url = f"{self.base_url}{self.api_v2_path}/elitea_core/tool_spend_record/prompt_lib/{self.project_id}"
        self.application_versions = f"{self.base_url}{self.api_v2_path}/elitea_core/version/prompt_lib/{self.project_id}"
        self.list_apps_url = f"{self.base_url}{self.api_v2_path}/elitea_core/applications/prompt_lib/{self.project_id}"
        self.list_toolkits_url = f"{self.base_url}{self.api_v2_path}/elitea_core/tools/prompt_lib/{self.project_id}"
        self.toolkit_details_url = f"{self.base_url}{self.api_v2_path}/elitea_core/tool/prompt_lib/{self.project_id}"
        self.secrets_url = f"{self.base_url}{self.api_v2_path}/secrets/secret/{self.project_id}"
        self.skill_details_url = f"{self.base_url}{self.api_v2_path}/elitea_core/skill/prompt_lib"
        self.skill_file_url = f"{self.base_url}{self.api_v2_path}/elitea_core/skill_file/prompt_lib"
        self.artifacts_url = f"{self.base_url}{self.api_v2_path}/artifacts/artifacts/default/{self.project_id}"
        self.artifact_url = f"{self.base_url}{self.api_v2_path}/artifacts/artifact/default/{self.project_id}"
        self.bucket_url = f"{self.base_url}{self.api_v2_path}/artifacts/buckets/{self.project_id}"
        self.models_url = f'{self.base_url}{self.api_v2_path}/configurations/models/{self.project_id}?include_shared=true'
        self.image_generation_url = f"{self.base_url}{self.llm_path}/images/generations"
        self.s3_url = f"{self.base_url}/artifacts/s3"
        self.model_timeout = kwargs.get('model_timeout', 120)
        self.model_image_generation = kwargs.get('model_image_generation')
        # (connect, read) — bounds every outbound call below so a stalled
        # endpoint raises instead of parking the worker forever (#6246).
        self.timeout = kwargs.get('timeout', (5, 30))
        # #6913: sub-agent version details pre-expanded by the platform, keyed "app_id:version_id"
        self.prefetched_version_details: Dict[str, dict] = {}
        self._mcp_toolkits_cache = None
        self._skill_file_cache: Dict[tuple, bytes] = {}
        self._session = requests.Session()
        # No PAT: authenticate exactly like the browser does, with the user's session cookie.
        # Scoped to our own host so a redirect elsewhere never carries the cookie along.
        if self.auth_session and self.session_cookie_name:
            base_url_parts = urlparse(self.base_url)
            self._session.cookies.set(
                self.session_cookie_name, self.auth_session,
                domain=base_url_parts.hostname, secure=base_url_parts.scheme == 'https',
            )

    @property
    def _llm_api_key(self) -> str:
        # openai/anthropic clients reject a missing key outright; the proxy authenticates
        # via the session cookie instead and ignores this placeholder.
        return getattr(self, 'auth_token', None) or 'session'

    @property
    def _llm_cookie_headers(self) -> dict:
        session = getattr(self, 'auth_session', None)
        name = getattr(self, 'session_cookie_name', None)
        if not (session and name):
            return {}
        return {'Cookie': f'{name}={session}'}

    def _request(self, method: str, url: str, **kwargs):
        kwargs.setdefault('timeout', self.timeout)
        response = self._session.request(method, url, **kwargs)
        # Session auth has no silent fallback: surface expiry instead of parsing a login page.
        # 403 alone is NOT expiry — it's also how a legitimate permission denial (e.g. no
        # membership in the target project) is reported, and must reach the caller as such.
        if getattr(self, 'auth_session', None):
            if response.status_code == 401:
                reason = f"HTTP {response.status_code}"
            elif any(r.status_code in (301, 302, 303, 307, 308) for r in response.history):
                reason = f"redirected to {response.url}"
            else:
                reason = None
            if reason is not None:
                raise AuthSessionExpiredError(
                    f"Auth session rejected by {url} ({reason}) — "
                    "the user session is no longer valid"
                )
        return response

    @staticmethod
    def _schedule_response(resp):
        """None on 204, the JSON below 400, else ApiDetailsRequestError with status_code and body."""
        if resp.status_code >= 400:
            try:
                body = resp.json()
            except ValueError:
                body = resp.text
            raise ApiDetailsRequestError(
                f"Schedule request to {resp.url} failed with status {resp.status_code}",
                status_code=resp.status_code, body=body,
            )
        return None if resp.status_code == 204 else resp.json()

    def _schedules_url(self, *parts) -> str:
        """URL of the Schedules resource, with optional path parts such as an id and an action."""
        base = f"{self.base_url}{self.api_v2_path}/elitea_core/schedules/prompt_lib/{self.project_id}"
        return '/'.join([base, *map(str, parts)])

    def _schedule_call(self, method: str, url: str, **kwargs):
        # Unlike the older calls, this passes no verify flag, so the session default keeps TLS certificate checks on.
        return self._schedule_response(
            self._request(method, url, headers=self.headers, **kwargs))

    @staticmethod
    def _check_paging(limit, offset, max_limit=None):
        if (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
                or (max_limit is not None and limit > max_limit)):
            raise ValueError(f"limit must be an int of 1 or more (at most {max_limit}), got {limit!r}")
        if not isinstance(offset, int) or isinstance(offset, bool) or not 0 <= offset <= SCHEDULE_MAX_ID:
            raise ValueError(f"offset must be an int from 0 to {SCHEDULE_MAX_ID}, got {offset!r}")

    def list_schedules(self, limit: int = 20, offset: int = 0, **filters) -> dict:
        """List one page of schedules in the project.

        Args:
            limit: Rows per page, an int from 1 to 100.
            offset: Rows to skip, an int from 0 to 2**31-1.
            **filters: Query filters, for example entity_type, status, enabled,
                owner_ids, entity_id, version_id, index_name, search. A filter set to None is not sent.
                A list or tuple (owner_ids) is sent as a list: the key repeats
                once per item in the query string.

        Returns:
            The API page as a dict.

        Raises:
            ValueError: limit is not an int from 1 to 100, offset is not an int
                of 0 or more, a filter key is unknown, owner_ids is not a list
                of ints, entity_id or version_id is not an int from 1 to 2**31-1,
                index_name is not a string of 1 to 256 characters,
                enabled is not a bool, or sort_by, sort_order, entity_type or status
                is not an allowed value. No request is sent.
            ApiDetailsRequestError: The API answers 400 or more. The error has
                `status_code` and `body` (the parsed JSON, else the text).
        """
        self._check_paging(limit, offset, SCHEDULE_LIST_MAX_LIMIT)
        unknown = sorted(set(filters) - SCHEDULE_LIST_FILTERS)
        if unknown:
            raise ValueError(f"unknown schedule filter {unknown}, allowed: {sorted(SCHEDULE_LIST_FILTERS)}")
        owner_ids = filters.get('owner_ids')
        if owner_ids is not None and (
                not isinstance(owner_ids, (list, tuple))
                or not all(isinstance(i, int) and not isinstance(i, bool) for i in owner_ids)):
            raise ValueError(f"owner_ids must be a list of ints, got {owner_ids!r}")
        for key in ('entity_id', 'version_id'):
            value = filters.get(key)
            if value is not None and not (
                    isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= SCHEDULE_MAX_ID):
                raise ValueError(f"{key} must be an int from 1 to {SCHEDULE_MAX_ID}, got {value!r}")
        index_name = filters.get('index_name')
        if index_name is not None and not (
                isinstance(index_name, str) and 1 <= len(index_name) <= SCHEDULE_INDEX_NAME_MAX_LENGTH):
            raise ValueError(
                f"index_name must be a string of 1 to {SCHEDULE_INDEX_NAME_MAX_LENGTH} characters, got {index_name!r}")
        if filters.get('enabled') is not None and not isinstance(filters['enabled'], bool):
            raise ValueError(f"enabled must be a bool, got {filters['enabled']!r}")
        for key, allowed in (('sort_by', SCHEDULE_SORT_BY), ('sort_order', SCHEDULE_SORT_ORDER),
                             ('entity_type', SCHEDULE_ENTITY_TYPES), ('status', SCHEDULE_RUN_STATUSES)):
            if filters.get(key) is not None and filters[key] not in allowed:
                raise ValueError(f"{key} must be one of {sorted(allowed)}, got {filters[key]!r}")
        params = {'limit': limit, 'offset': offset}
        for key, value in filters.items():
            if value is not None:
                params[key] = list(value) if isinstance(value, (list, tuple)) else value
        return self._schedule_call('get', self._schedules_url(), params=params)

    def get_schedule(self, schedule_id: int) -> dict:
        """Read one schedule.

        Args:
            schedule_id: Id of the schedule.

        Returns:
            The schedule details as a dict.

        Raises:
            ApiDetailsRequestError: The API answers 400 or more, for example
                404 when the schedule does not exist. The error has
                `status_code` and `body`.
        """
        return self._schedule_call('get', self._schedules_url(schedule_id))

    def create_schedule(self, data: dict) -> dict:
        """Create a schedule.

        Args:
            data: The body, sent unchanged. Keys: name, description, entity_type
                (agent, pipeline or toolkit_index), application_id, toolkit_id,
                index_name, version_id, run_mode, prompt, variables, cron,
                timezone, expires_at, approval_rule, enabled (false saves the
                schedule paused; default true), risk_ack (a dict with
                `fingerprint` of a risk 409 and `confirmed_name`, the schedule
                name, to confirm the risk). The API checks them.

        Returns:
            The new schedule details as a dict (the API answers 201).

        Raises:
            ApiDetailsRequestError: The API answers 400 or more. A 400 carries
                the field error in `body`; `status_code` holds the status. A 409
                with `code` risk_confirmation_required or risk_changed holds a
                `fingerprint`: retry with `risk_ack` set. A 409 with `code`
                schedule_blocked cannot be confirmed: `blocking` lists the causes.
        """
        return self._schedule_call('post', self._schedules_url(), json=data)

    def update_schedule(self, schedule_id: int, data: dict) -> dict:
        """Change the fields of a schedule.

        Args:
            schedule_id: Id of the schedule.
            data: The same keys as create_schedule, sent unchanged, including
                `risk_ack`. It must not hold `enabled`: use pause_schedule and
                resume_schedule instead.

        Returns:
            The updated schedule details as a dict.

        Raises:
            ValueError: `data` holds `enabled`. No request is sent.
            ApiDetailsRequestError: The API answers 400 or more. A 400 carries
                the field error in `body`; `status_code` holds the status. A 409
                with `code` risk_confirmation_required, risk_changed or
                schedule_blocked is handled as in create_schedule.
        """
        if 'enabled' in data:
            raise ValueError("update_schedule does not change 'enabled'; "
                             "use pause_schedule or resume_schedule")
        return self._schedule_call('put', self._schedules_url(schedule_id), json=data)

    def delete_schedule(self, schedule_id: int) -> None:
        """Delete a schedule.

        Args:
            schedule_id: Id of the schedule.

        Returns:
            None (the API answers 204).

        Raises:
            ApiDetailsRequestError: The API answers 400 or more. The error has
                `status_code` and `body`.
        """
        return self._schedule_call('delete', self._schedules_url(schedule_id))

    def pause_schedule(self, schedule_id: int) -> dict:
        """Pause a schedule, so it starts no future runs. A run in progress goes on.

        Args:
            schedule_id: Id of the schedule.

        Returns:
            The schedule details as a dict, with `enabled` false.

        Raises:
            ApiDetailsRequestError: The API answers 400 or more. The error has
                `status_code` and `body`.
        """
        return self._schedule_call('post', self._schedules_url(schedule_id, 'pause'))

    def resume_schedule(self, schedule_id: int) -> dict:
        """Resume a paused schedule, so it runs on its timetable again.

        Args:
            schedule_id: Id of the schedule.

        Returns:
            The schedule details as a dict, with `enabled` true.

        Raises:
            ApiDetailsRequestError: The API answers 400 or more, for example
                409 when the schedule has no version, the project reached its
                cap of active schedules, or the check finds a risk
                (`risk_confirmation_required`) or a block (`schedule_blocked`).
                The error has `status_code` and `body`.
        """
        return self._schedule_call('post', self._schedules_url(schedule_id, 'resume'))

    def run_schedule(self, schedule_id: int, trigger: str = 'manual') -> dict:
        """Start one run of a schedule now.

        Args:
            schedule_id: Id of the schedule.
            trigger: 'manual' (Run now, the default) or 'test' (Test run).

        Returns:
            The API answer (202) as a dict with `run_id`.

        Raises:
            ValueError: trigger is not 'manual' or 'test'. No request is sent.
            ApiDetailsRequestError: The API answers 400 or more. A 409 means a
                run is already active: `body` holds `error` and `active_run_id`.
        """
        if trigger not in SCHEDULE_TRIGGERS:
            raise ValueError(f"trigger must be 'manual' or 'test', got {trigger!r}")
        return self._schedule_call('post', self._schedules_url(schedule_id, 'run'),
                                   json={'trigger': trigger})

    def list_schedule_runs(self, schedule_id: int, limit: int = 20, offset: int = 0,
                           status: str | None = None) -> dict:
        """List one page of the runs of a schedule.

        Args:
            schedule_id: Id of the schedule.
            limit: Rows per page, an int of 1 or more. The API lowers a value above its cap.
            offset: Rows to skip, an int of 0 or more.
            status: Only runs with this status. Not sent when None.

        Returns:
            The API page as a dict with `total` and `rows`.

        Raises:
            ValueError: limit or offset is out of range, or status is not a run
                status. No request is sent.
            ApiDetailsRequestError: The API answers 400 or more. The error has
                `status_code` and `body`.
        """
        self._check_paging(limit, offset)
        if status is not None and status not in SCHEDULE_RUN_STATUSES:
            raise ValueError(f"status must be one of {sorted(SCHEDULE_RUN_STATUSES)}, got {status!r}")
        params = {'limit': limit, 'offset': offset}
        if status is not None:
            params['status'] = status
        return self._schedule_call('get', self._schedules_url(schedule_id, 'runs'), params=params)

    def check_schedule(self, data: dict) -> dict:
        """Check a schedule payload before a save.

        Args:
            data: The same keys as create_schedule, sent unchanged.

        Returns:
            The check result as a dict.

        Raises:
            ApiDetailsRequestError: The API answers 400 or more. A 409 with
                `code` risk_confirmation_required or schedule_blocked keeps
                `code`, `fingerprint` and `blocking` in `body`.
        """
        return self._schedule_call('post', self._schedules_url('check'), json=data)

    def get_schedule_run(self, schedule_id: int, run_id: int) -> dict:
        """Read the detail of one run of a schedule.

        Args:
            schedule_id: Id of the schedule.
            run_id: Id of the run.

        Returns:
            The run details as a dict.

        Raises:
            ApiDetailsRequestError: The API answers 400 or more. The error has
                `status_code` and `body`.
        """
        return self._schedule_call('get', self._schedules_url(schedule_id, 'runs', run_id))

    def get_schedule_settings(self) -> dict:
        """Read the schedule settings of the project.

        Returns:
            The settings as a dict.

        Raises:
            ApiDetailsRequestError: The API answers 400 or more. The error has
                `status_code` and `body`.
        """
        return self._schedule_call('get', self._schedules_url('settings'))

    def update_schedule_settings(self, data: dict) -> dict:
        """Change the schedule settings of the project. Only a project admin may do it.

        Args:
            data: The settings to save, sent unchanged.

        Returns:
            The saved settings as a dict.

        Raises:
            ApiDetailsRequestError: The API answers 400 or more, for example
                403 when the caller is not an admin. The error has
                `status_code` and `body`.
        """
        return self._schedule_call('put', self._schedules_url('settings'), json=data)

    def change_schedule_owner(self, schedule_id: int, owner_id: int) -> dict:
        """Give a schedule to another project member. Only a project admin may do it.

        Args:
            schedule_id: Id of the schedule.
            owner_id: User id of the new owner.

        Returns:
            The schedule details as a dict, with the new owner.

        Raises:
            ApiDetailsRequestError: The API answers 400 or more, for example
                400 with `field` owner_id when the user is not a project member,
                or 403 when the caller is not an admin. The error has
                `status_code` and `body`.
        """
        return self._schedule_call('post', self._schedules_url(schedule_id, 'owner'),
                                   json={'owner_id': owner_id})

    def get_mcp_toolkits(self):
        # Static registry; fetched once per client instead of once per nested get_tools call
        if self._mcp_toolkits_cache is not None:
            return deepcopy(self._mcp_toolkits_cache)
        data = self._request('get', self.mcp_tools_list, headers=self.headers, verify=False).json()
        if isinstance(data, list):
            self._mcp_toolkits_cache = deepcopy(data)
        return data

    def get_prefetched_app(self, application_id: int, application_version_id: int) -> Optional[dict]:
        """Copy of the pre-expanded {name, description, version_details} entry, or None on a miss."""
        entry = (self.prefetched_version_details or {}).get(f"{application_id}:{application_version_id}")
        if not isinstance(entry, dict) or not isinstance(entry.get('version_details'), dict):
            return None
        return deepcopy(entry)

    def mcp_tool_call(self, params: dict[str, Any]):
        #
        # This loop iterates over each key-value pair in the arguments dictionary,
        # and if a value is a Pydantic object, it replaces it with its dictionary representation using .dict().
        for arg_name, arg_value in params.get('params', {}).get('arguments', {}).items():
            if isinstance(arg_value, list):
                params['params']['arguments'][arg_name] = [
                    item.dict() if hasattr(item, "dict") and callable(item.dict) else item
                    for item in arg_value
                ]
            elif hasattr(arg_value, "dict") and callable(arg_value.dict):
                params['params']['arguments'][arg_name] = arg_value.dict()
        #
        response = self._request('post', self.mcp_tools_call, headers=self.headers, json=params, verify=False)
        try:
            return response.json()
        except (ValueError, TypeError):
            return response.text

    def check_tool_spend(self, payload: dict, timeout=None) -> dict:
        """Ask the platform whether a paid tool call may run; raises on transport or 5xx."""
        response = self._request('post', self.tool_spend_check_url, headers=self.headers, json=payload,
                                 verify=False, **({'timeout': timeout} if timeout else {}))
        response.raise_for_status()
        return response.json()

    def record_tool_spend(self, payload: dict, timeout=None) -> dict:
        """Record a paid tool call against the permit its check returned; raises on failure."""
        response = self._request('post', self.tool_spend_record_url, headers=self.headers, json=payload,
                                 verify=False, **({'timeout': timeout} if timeout else {}))
        response.raise_for_status()
        return response.json()

    def get_app_details(self, application_id: int, version_name: Optional[str] = None, project_id: Optional[int] = None):
        app = self.app if project_id is None else f"{self.base_app_url}{int(project_id)}"
        url = f"{app}/{application_id}" if version_name is None else f"{app}/{application_id}/{version_name}"
        resp = self._request('get', url, headers=self.headers, verify=False)
        not_live = run_not_live_code(self, resp)
        if not_live:
            raise GovernedCredentialError(not_live)   # the run ended, was revoked or went idle (#7229)
        return resp.json()


    def get_public_app_details(self, application_id: int, version_name: str = None) -> dict:
        """
        Get application details from the public project.

        Uses the public_application endpoint which auto-resolves to the public project.
        This is used when accessing applications from public projects that the current
        user may not have direct access to.

        Args:
            application_id: The ID of the application to fetch
            version_name: Optional specific version name. If not provided, gets latest published.

        Returns:
            dict with application details including 'version_details' for the published version

        Raises:
            ApiDetailsRequestError: If the application is not found or has no published version
        """
        url = f"{self.base_public_app_url}{application_id}"
        if version_name:
            url = f"{url}/{version_name}"

        resp = self._request(
            'get', url, headers=self.headers, params={'runtime': 'true'}, verify=False,
        )
        if resp.ok:
            data = resp.json()
            logger.info(f"[PUBLIC_APP] Successfully fetched public app {application_id}: {data.get('name')}")
            return data

        not_live = run_not_live_code(self, resp)
        if not_live:
            raise GovernedCredentialError(not_live)   # the run ended, was revoked or went idle (#7229)
        if resp.status_code == 403 and is_run_token_bearer(self):
            # a governed run's identity acts in its own project only (#7229): said as such, never a silent drop
            raise GovernedCredentialError("PUBLIC_AGENT_NOT_ADMITTED")
        logger.error(f"[PUBLIC_APP] Failed to fetch public application: {resp.status_code} - {resp.text}. "
                    f"Application ID: {application_id}")
        raise ApiDetailsRequestError(
            f"Failed to fetch public application {application_id}. "
            f"Application may not exist or may not have a published version."
        )

    def toolkit(self, toolkit_id: int):
        url = f"{self.base_url}{self.api_v2_path}/elitea_core/tool/prompt_lib/{self.project_id}/{toolkit_id}"
        response = self._request('get', url, headers=self.headers, verify=False)
        if not response.ok:
            raise ValueError(f"Failed to fetch toolkit {toolkit_id}: {response.text}")
        
        tool_data = response.json()
        if 'settings' not in tool_data:
            tool_data['settings'] = {}
        tool_data['settings']['elitea'] = self
        
        return instantiate_toolkit(tool_data)

    def get_list_of_toolkits(self, query: Optional[str] = None):
        """
        List toolkit instances already configured/saved on the remote platform
        for the current project (mirrors get_list_of_apps for applications).

        Returns a list of {"name": str, "id": int, "type": str} dicts.
        """
        toolkits = []
        limit = 10
        offset = 0
        total_count = None

        while total_count is None or offset < total_count:
            params = {'offset': offset, 'limit': limit}
            if query:
                params['query'] = query
            resp = self._request('get', self.list_toolkits_url, headers=self.headers, params=params, verify=False)

            if resp.ok:
                data = resp.json()
                total_count = data.get('total')
                toolkits.extend([
                    {"name": t['name'], "id": t['id'], "type": t.get('type')}
                    for t in data.get('rows', [])
                ])
                offset += limit
            else:
                break

        return toolkits

    def get_toolkit_details(self, toolkit_id: int, expand: bool = False) -> dict:
        """
        Fetch the raw configuration of a toolkit instance saved on the remote
        platform, without instantiating it. Use this to pre-populate a testing
        UI (e.g. Streamlit) with the toolkit's saved name/type/settings.

        Args:
            toolkit_id: ID of the saved toolkit instance.
            expand: If True, ask the platform to expand credential references
                (e.g. secrets/provider-hub tokens) into their resolved values.
        """
        url = f"{self.toolkit_details_url}/{toolkit_id}"
        params = {'expand': 'true'} if expand else None
        response = self._request('get', url, headers=self.headers, params=params, verify=False)
        if not response.ok:
            raise ValueError(f"Failed to fetch toolkit {toolkit_id}: {response.text}")
        return response.json()

    def get_list_of_apps(self):
        apps = []
        limit = 10
        offset = 0
        total_count = None

        while total_count is None or offset < total_count:
            params = {'offset': offset, 'limit': limit}
            resp = self._request('get', self.list_apps_url, headers=self.headers, params=params, verify=False)

            if resp.ok:
                data = resp.json()
                total_count = data.get('total')
                apps.extend([{"name": app['name'], "id": app['id']} for app in data.get('rows', [])])
                offset += limit
            else:
                break

        return apps

    def get_available_models(self):
        """Get list of available models from the configurations API.

        Returns:
            List of model dictionaries with 'name' and other properties,
            or empty list if request fails.
        """
        resp = self._request('get', self.models_url, headers=self.headers, verify=False)
        if resp.ok:
            data = resp.json()
            # API returns {"items": [...], ...}
            return data.get('items', [])
        return []

    def _project_default_llm(self) -> Optional[Dict[str, Any]]:
        resp = self._request('get', self.models_url, headers=self.headers, verify=False)
        resp.raise_for_status()
        return next((model for model in resp.json().get('items', []) if model.get('default')), None)

    def get_filtered_models(self, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Get filtered list of available models based on flexible criteria.

        Args:
            filters: Dictionary where keys are model field names and values define filter criteria.
                    Supports multiple filter types:

                    String fields (name, display_name, etc.):
                    - Simple string: exact match (case-insensitive)
                    - String with '*': wildcard match (e.g., '*claude*')
                    - Regex pattern object: regex match

                    Boolean fields (low_tier, high_tier, supports_vision, supports_reasoning, default, shared):
                    - True/False: exact match

                    Numeric fields (context_window, max_output_tokens, project_id):
                    - Number: exact match
                    - Dict with '<', '>', '<=', '>=': comparison
                      e.g., {'context_window': {'>=': 200000}}

                    Special filters:
                    - name_contains: partial match in name (case-insensitive)
                    - display_name_contains: partial match in display_name (case-insensitive)

        Returns:
            List of model dictionaries matching all filter criteria.

        Example:
            >>> # Boolean filters
            >>> models = client.get_filtered_models({'low_tier': True})
            >>> models = client.get_filtered_models({'low_tier': True, 'project_id': 1})
            >>>
            >>> # String filters
            >>> models = client.get_filtered_models({'name': 'claude-sonnet-4-5'})
            >>> models = client.get_filtered_models({'name': '*claude*'})
            >>> models = client.get_filtered_models({'display_name': '*Sonnet*'})
            >>>
            >>> # Numeric comparisons
            >>> models = client.get_filtered_models({
            ...     'context_window': {'>=': 200000},
            ...     'max_output_tokens': {'>': 50000}
            ... })
            >>>
            >>> # Mixed filters
            >>> models = client.get_filtered_models({
            ...     'low_tier': True,
            ...     'name': '*claude*',
            ...     'context_window': {'>=': 200000}
            ... })
        """
        import re

        if filters is None:
            filters = {}

        all_models = self.get_available_models()
        if not all_models:
            return []

        filtered = all_models

        for key, value in filters.items():
            if value is None:
                continue

            # Handle special string contains filters
            if key == 'name_contains':
                search_term = value.lower()
                filtered = [m for m in filtered if search_term in m.get('name', '').lower()]
                continue

            if key == 'display_name_contains':
                search_term = value.lower()
                filtered = [m for m in filtered if search_term in m.get('display_name', '').lower()]
                continue

            # Filter models based on field type
            new_filtered = []
            for model in filtered:
                field_value = model.get(key)

                # Handle missing fields
                if field_value is None:
                    continue

                # Boolean fields - exact match
                if isinstance(value, bool):
                    if field_value == value:
                        new_filtered.append(model)

                # Numeric fields with comparison operators
                elif isinstance(value, dict) and any(op in value for op in ['<', '>', '<=', '>=']):
                    if not isinstance(field_value, (int, float)):
                        continue

                    match = True
                    for op, threshold in value.items():
                        if op == '<' and not (field_value < threshold):
                            match = False
                            break
                        elif op == '>' and not (field_value > threshold):
                            match = False
                            break
                        elif op == '<=' and not (field_value <= threshold):
                            match = False
                            break
                        elif op == '>=' and not (field_value >= threshold):
                            match = False
                            break

                    if match:
                        new_filtered.append(model)

                # String fields
                elif isinstance(value, str):
                    if not isinstance(field_value, str):
                        continue

                    # Wildcard pattern matching
                    if '*' in value:
                        pattern = re.escape(value).replace(r'\*', '.*')
                        if re.search(pattern, field_value, re.IGNORECASE):
                            new_filtered.append(model)
                    # Exact match (case-insensitive for strings)
                    elif field_value.lower() == value.lower():
                        new_filtered.append(model)

                # Regex pattern matching
                elif hasattr(value, 'match'):  # regex pattern object
                    if isinstance(field_value, str) and value.search(field_value):
                        new_filtered.append(model)

                # Numeric fields - exact match
                elif isinstance(value, (int, float)):
                    if field_value == value:
                        new_filtered.append(model)

            filtered = new_filtered

        return filtered

    def get_embeddings(self, embedding_model: str, **overrides) -> OpenAIEmbeddings:
        """
        Get an instance of OpenAIEmbeddings configured with the project ID and auth token.

        Returns:
            An instance of OpenAIEmbeddings configured for the project; ``overrides`` replace its settings.
        """
        return OpenAIEmbeddings(**{
            'base_url': f"{self.base_url}{self.llm_path}",
            'model': embedding_model,
            'api_key': self._llm_api_key,
            'openai_organization': str(self.project_id),
            'request_timeout': self.model_timeout,
            # Same identity/attribution headers as the chat path, so embedding usage rows are labelled
            'default_headers': {**(getattr(self, "api_extra_headers", None) or {}), **self._llm_cookie_headers} or None,
            **overrides,
        })

    def _required_provider_max_tokens(self, model_name: str, model_config: dict) -> int:
        """Resolve the configured model maximum for APIs that require a value."""
        configured_limit = model_config.get("max_output_tokens")
        try:
            configured_limit = int(configured_limit)
        except (TypeError, ValueError):
            configured_limit = None
        if configured_limit and configured_limit > 0:
            return configured_limit

        model_project_id = model_config.get("model_project_id")
        for model in self.get_available_models():
            if model.get("name") != model_name:
                continue
            if model_project_id not in (None, "") and model.get("project_id") != model_project_id:
                continue
            try:
                configured_limit = int(model.get("max_output_tokens"))
            except (TypeError, ValueError):
                configured_limit = None
            if configured_limit and configured_limit > 0:
                return configured_limit

        raise ValueError(
            f"Model '{model_name}' requires max_tokens, but its configured "
            "max_output_tokens value is missing or invalid"
        )

    def get_llm(self, model_name: str, model_config: dict):
        """
        Get a ChatOpenAI or ChatAnthropic model instance based on the model name and configuration.

        Args:
            model_name: Name of the model to retrieve
            model_config: Configuration parameters for the model

        Returns:
            An instance of ChatOpenAI or ChatAnthropic configured with the provided parameters.
        """
        selection = model_config.get('selection') or {}
        if selection.get('mode') == 'auto':
            if model_name:
                raise ValueError('Auto conflicts with an explicit model')
            if model_config.get('routing_surface') == 'pipeline':
                raise ValueError('Auto is not available for Pipelines')
            from .routing import AutoChatModel
            return AutoChatModel(owner=self, settings=deepcopy(model_config))
        if not model_name:
            raise ValueError("Model name must be provided")

        # Determine if this is an Anthropic model.
        # openai_compatible=True forces ChatOpenAI even when the model name looks like
        # Anthropic (e.g. Claude served via a LiteLLM OpenAI-passthrough endpoint).
        # ChatAnthropic talks the Anthropic-native /v1/messages dialect; against an
        # OpenAI-passthrough backend the tool_use blocks are dropped in translation
        # (stop_reason=tool_use but content=[] / tool_calls=[]). ChatOpenAI talks the
        # backend's native /chat/completions dialect, so tool calls parse correctly.
        model_name_lower = model_name.lower()
        openai_compat = bool(model_config.get("openai_compatible", False))
        is_anthropic = (not openai_compat) and (
            "anthropic" in model_name_lower or "claude" in model_name_lower
        )

        logger.debug(
            "Creating %s model (model_name_provided=%s)",
            "ChatAnthropic" if is_anthropic else "ChatOpenAI",
            bool(model_name),
        )

        try:
            from tools import this  # pylint: disable=E0401,C0415
            worker_config = this.for_module("indexer_worker").descriptor.config
        except:  # pylint: disable=W0702
            worker_config = {}

        if not isinstance(worker_config, dict):
            worker_config = {}

        use_responses_api = any(
            tag in model_name for tag in worker_config.get("use_responses_api_for", [])
        )
        routing_transport = model_config.get('routing_transport') if model_config.get('routing_pin') else None
        if routing_transport:
            actual_transport = 'anthropic_messages' if is_anthropic else 'chat_completions'
            if routing_transport != actual_transport:
                raise ValueError('Auto model transport differs from its measured contract')
            # A measured Chat Completions preset must not be switched by a
            # worker-wide preference. Manual and older bindings keep their path.
            use_responses_api = False
        routing_reasoning_fields = None
        if model_config.get('routing_pin') and 'routing_reasoning_fields' in model_config:
            effort = model_config.get('reasoning_effort')
            if routing_transport not in {'chat_completions', 'anthropic_messages'} or effort not in (None, 'low', 'medium', 'high'):
                raise ValueError('Invalid Auto measured reasoning contract')
            expected_fields = {}
            if effort is not None:
                expected_fields = ({'reasoning_effort': effort}
                    if routing_transport == 'chat_completions' else {
                        'thinking': {'type': 'adaptive', 'display': 'summarized'},
                        'output_config': {'effort': effort},
                    })
            routing_reasoning_fields = model_config['routing_reasoning_fields']
            if not isinstance(routing_reasoning_fields, dict) or routing_reasoning_fields != expected_fields:
                raise ValueError('Auto reasoning fields differ from its measured contract')
        # Default means no Elitea-defined custom output cap. Optional provider
        # fields are omitted; required APIs resolve the configured model maximum.
        llm_max_tokens = model_config.get("max_tokens", None)
        # Tells the gateway which project's deployment was selected when a project
        # and the public project both define a model with this name.
        model_project_id = model_config.get("model_project_id")
        owner_headers = {MODEL_PROJECT_HEADER: str(model_project_id)} \
            if model_project_id not in (None, "") else {}
        has_custom_output_limit = llm_max_tokens not in (None, -1)
        if not has_custom_output_limit:
            llm_max_tokens = None

        if is_anthropic:
            # ChatAnthropic configuration
            # Anthropic requires max_tokens to be an integer, never None. In
            # Default mode use model capability metadata, not a cross-model cap.
            if llm_max_tokens is None:
                llm_max_tokens = self._required_provider_max_tokens(model_name, model_config)
            target_kwargs = {
                "base_url": f"{self.base_url}{self.allm_path}",
                "model": model_name,
                "api_key": self._llm_api_key,
                "streaming": model_config.get("streaming", True),
                "max_tokens": llm_max_tokens,  # Always an integer now
                "temperature": model_config.get("temperature"),
                "max_retries": model_config.get("max_retries", 3),
                "timeout": model_config.get("stream_idle_timeout", LLM_STREAM_IDLE_TIMEOUT),
                "default_headers": {
                    "openai-organization": str(self.project_id),
                    **({"Authorization": f"Bearer {self.auth_token}"} if getattr(self, 'auth_token', None) else {}),
                    **(getattr(self, "api_extra_headers", None) or {}),
                    **self._llm_cookie_headers,
                    **owner_headers,
                },
            }
            
            if routing_reasoning_fields is not None:
                if routing_reasoning_fields:
                    target_kwargs['thinking'] = deepcopy(routing_reasoning_fields['thinking'])
                    # ChatAnthropic serializes this as output_config.effort.
                    target_kwargs['effort'] = routing_reasoning_fields['output_config']['effort']
                # Measured max_tokens already includes reasoning and visible output.
            elif model_config.get("reasoning_effort"):
                effort = model_config["reasoning_effort"].lower()
                budget = THINKING_BUDGET_TOKENS.get(effort, 4096)
                if resolve_thinking_type(model_name, model_config.get("thinking_type")) == "enabled":
                    target_kwargs['temperature'] = 1
                    target_kwargs['thinking'] = {"type": "enabled", "budget_tokens": budget}
                else:
                    # display="summarized" makes the API return the thinking text with its
                    # signature; the default "omitted" block is rejected when re-sent on the
                    # next tool-loop iteration ("thinking.thinking: Field required").
                    target_kwargs['thinking'] = {"type": "adaptive", "display": "summarized"}
                    target_kwargs['effort'] = effort
                # Thinking counts toward a custom visible-output budget. A provider/model
                # maximum already includes all output, so padding that Default value would exceed it.
                if has_custom_output_limit and not model_config.get("routing_total_output_cap"):
                    target_kwargs["max_tokens"] = budget + target_kwargs["max_tokens"]

            # Add http_client if provided
            if "http_client" in model_config:
                target_kwargs["http_client"] = model_config["http_client"]
            
            if model_config.get('routing_pin'):
                target_kwargs['default_headers']['X-Elitea-Routing-Pin'] = model_config['routing_pin']
                target_kwargs['default_headers']['X-Elitea-Routing-Invocation'] = model_config['routing_invocation_id']
            llm = ChatAnthropic(**target_kwargs)
        else:
            # ChatOpenAI configuration
            target_kwargs = {
                "base_url": f"{self.base_url}{self.llm_path}",
                "model": model_name,
                "api_key": self._llm_api_key,
                "streaming": model_config.get("streaming", True),
                "stream_usage": model_config.get("stream_usage", True),
                "temperature": model_config.get("temperature"),
                "max_retries": model_config.get("max_retries", 3),
                "timeout": model_config.get("stream_idle_timeout", LLM_STREAM_IDLE_TIMEOUT),
                "seed": model_config.get("seed", None),
                "openai_organization": str(self.project_id),
            }
            if llm_max_tokens is not None:
                target_kwargs["max_tokens"] = llm_max_tokens
            extra_headers = {**(getattr(self, "api_extra_headers", None) or {}),
                             **self._llm_cookie_headers,
                             **owner_headers}
            if extra_headers:
                target_kwargs["default_headers"] = dict(extra_headers)

            reasoning_effort = model_config.get("reasoning_effort")
            if routing_reasoning_fields is not None:
                if routing_reasoning_fields:
                    # Preserve the measured wire envelope even when worker-wide
                    # defaults prefer another reasoning API representation.
                    target_kwargs['extra_body'] = deepcopy(routing_reasoning_fields)
            elif reasoning_effort:
                if use_responses_api:
                    # Responses API path (OpenAI native): use reasoning dict to enable
                    # extended thinking summaries and content_blocks
                    target_kwargs["reasoning"] = {
                        "effort": reasoning_effort.lower(),
                        "summary": "auto"
                    }
                else:
                    # Chat Completions API path (default): use top-level reasoning_effort
                    # string — widely supported and does NOT force the Responses API.
                    # Bedrock-hosted OpenAI models need it too: since LiteLLM 1.108 they
                    # reject a nested `reasoning` object. The old `reasoning_in_body_for`
                    # worker setting is ignored for that reason.
                    target_kwargs["reasoning_effort"] = reasoning_effort.lower()

            if use_responses_api:
                target_kwargs["use_responses_api"] = True
            elif routing_transport == 'chat_completions':
                target_kwargs["use_responses_api"] = False

            if model_config.get('routing_pin'):
                target_kwargs.setdefault('default_headers', {})['X-Elitea-Routing-Pin'] = model_config['routing_pin']
                target_kwargs['default_headers']['X-Elitea-Routing-Invocation'] = model_config['routing_invocation_id']
            llm = ChatOpenAI(**target_kwargs)
        # Stamp the openai-compatible signal on the client so downstream nodes
        # (LLMNode block-continuation + structured-output routing) can tell a
        # Claude-via-LiteLLM-passthrough ChatOpenAI apart from a native client.
        # object.__setattr__ bypasses the pydantic field guard on the chat model.
        object.__setattr__(llm, '_elitea_openai_compatible', bool(openai_compat))
        return llm

    def get_low_tier_llm(self, max_tokens: int = 1024, temperature: Optional[float] = None,
                         top_p: Optional[float] = None, additional_filters: Optional[Dict[str, Any]] = None):
        """
        Get a low-tier LLM instance automatically selected from available models.

        Args:
            max_tokens: Maximum number of tokens to generate (default: 1024)
            temperature: Temperature for generation (default: None, i.e. provider default;
                         some low-tier/reasoning models reject an explicit temperature)
            top_p: Top-p sampling parameter (optional)
            additional_filters: Additional filters to apply when selecting the model (optional)
                              e.g., {'supports_vision': True, 'name': '*claude*'}

        Returns:
            An instance of ChatOpenAI or ChatAnthropic configured as a low-tier model or None if no suitable model is available.

        Example:
            >>> # Get a basic low-tier model
            >>> llm = client.get_low_tier_llm()
            >>>
            >>> # Get a low-tier model with custom tokens
            >>> llm = client.get_low_tier_llm(max_tokens=2048)
            >>>
            >>> # Get a low-tier Claude model with vision support
            >>> llm = client.get_low_tier_llm(
            ...     max_tokens=2048,
            ...     additional_filters={'name': '*claude*', 'supports_vision': True}
            ... )
        """
        # Build filters starting with low_tier requirement
        filters = {'low_tier': True}

        # Add any additional filters
        if additional_filters:
            filters.update(additional_filters)

        # Get filtered models
        low_tier_models = self.get_filtered_models(filters)

        if not low_tier_models:
            logger.warning("No low-tier models available matching the specified criteria")
            return None

        # Prefer the project's configured low-tier default (returned by the models API)
        # over the first candidate. Falling back to low_tier_models[0] here selects the
        # alphabetically-first low_tier model, which ignores the configured default.
        selected_model = None
        resp = self._request('get', self.models_url, headers=self.headers, verify=False)
        if resp.ok:
            data = resp.json()
            default_name = data.get('low_tier_default_model_name')
            default_project_id = data.get('low_tier_default_model_project_id')
            if default_name:
                for model in low_tier_models:
                    if model.get('name') != default_name:
                        continue
                    if default_project_id in (None, '') or model.get('project_id') == default_project_id:
                        selected_model = model
                        break
                if selected_model is None:
                    logger.warning(
                        f"Configured low-tier default '{default_name}' not found among available "
                        f"low-tier models; falling back to first candidate"
                    )

        # Fall back to the first available low-tier model when no default is configured/found
        if selected_model is None:
            selected_model = low_tier_models[0]
        model_name = selected_model['name']

        logger.debug(f"Selected low-tier model: {model_name} (display_name: {selected_model.get('display_name', 'N/A')})")

        # Build model configuration. temperature is omitted when None (provider
        # default) since some low-tier/reasoning models reject the field entirely.
        model_config = {
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            model_config["temperature"] = temperature
        if selected_model.get("project_id") not in (None, ""):
            model_config["model_project_id"] = selected_model["project_id"]

        # Add top_p if provided
        if top_p is not None:
            model_config["top_p"] = top_p

        # Return the LLM instance
        try:
            return self.get_llm(model_name, model_config)
        except Exception:
            return None

    def generate_image(self,
                       prompt: str,
                       n: int = 1,
                       size: str = "auto",
                       quality: str = "auto",
                       response_format: str = "b64_json",
                       style: Optional[str] = None) -> dict:

        if not self.model_image_generation:
            raise ValueError("Image generation model is not configured for this client")

        image_generation_data = {
            "prompt": prompt,
            "model": self.model_image_generation,
            "n": n,
            "response_format": response_format,
        }

        # Only add optional parameters if they have meaningful values
        if size and size.lower() != "auto":
            image_generation_data["size"] = size

        if quality and quality.lower() != "auto":
            image_generation_data["quality"] = quality

        if style:
            image_generation_data["style"] = style

        # Standard headers for image generation
        image_headers = self.headers.copy()
        image_headers.update({
            "Content-Type": "application/json",
        })

        logger.info(f"Generating image with model: {self.model_image_generation}, prompt: {prompt[:50]}...")

        try:
            response = self._request(
                'post',
                self.image_generation_url,
                headers=image_headers,
                json=image_generation_data,
                verify=False,
                timeout=self.model_timeout
            )
            response.raise_for_status()
            return response.json()

        except requests.exceptions.HTTPError as e:
            logger.error(f"Image generation failed: {e.response.status_code} - {e.response.text}")
            raise
        except requests.exceptions.RequestException as e:
            logger.error(f"Image generation request failed: {e}")
            raise

    def get_app_version_details(self, application_id: int, application_version_id: int,
                                project_id: Optional[int] = None) -> dict:
        """Get application version details for the client's project, or for ``project_id`` when given (#7719)."""
        url = f"{in_project(self.application_versions, project_id)}/{application_id}/{application_version_id}"
        resp = self._request('patch', url, headers=self.headers, verify=False)
        if resp.ok:
            return resp.json()
        not_live = run_not_live_code(self, resp)
        if not_live:
            raise GovernedCredentialError(not_live)   # the run ended, was revoked or went idle (#7229)
        if resp.status_code == 403:
            governed = _governed_refusal_code(self, resp)
            if governed:
                # Main sealed this run's fetch and refused a credential nothing was decided for (#7229)
                raise GovernedCredentialError(governed)
            # Expanded details carry credentials, so they need editor access; get_tools still skips sub-agents
            raise AgentAccessDeniedError(
                f"Loading agent {application_id}/{application_version_id} requires editor access "
                f"to project {self.project_id} (403)"
            )
        logger.error(f"Failed to fetch application version details: {resp.status_code} - {resp.text}."
                     f" Application ID: {application_id}, Version ID: {application_version_id}, Project ID: {self.project_id}")
        raise ApiDetailsRequestError(f"Failed to fetch application version details for {application_id}/{application_version_id}: {resp.status_code} - {resp.text}")

    def get_skill_body(self, skill_project_id: int, skill_id: int, version_id: Optional[int] = None) -> str:
        url = f"{self.skill_details_url}/{skill_project_id}/{skill_id}"
        params = {'version_id': version_id} if version_id is not None else None
        response = self._request('get', url, headers=self.headers, params=params, verify=False)
        if response.status_code in (403, 404):
            raise SkillBodyUnavailable(
                f"Skill {skill_project_id}/{skill_id} is not accessible ({response.status_code})", denied=True,
            )
        if not response.ok:
            raise SkillBodyUnavailable(f"Skill {skill_project_id}/{skill_id} fetch failed ({response.status_code})")
        try:
            data = response.json()
        except ValueError as e:
            raise SkillBodyUnavailable(f"Skill {skill_project_id}/{skill_id} returned no JSON") from e
        body = ((data or {}).get('version_details') or {}).get('instructions')
        if not isinstance(body, str) or not body.strip():
            raise SkillBodyUnavailable(f"Skill {skill_project_id}/{skill_id} has no instructions", denied=True)
        return body

    def get_skill_file(self, skill_project_id: Optional[int], skill_id: int, version_id: int, path: str) -> bytes:
        """Bytes of one file bundled with a skill version, fetched once per run because a version's files never change."""
        project_id = self.project_id if skill_project_id is None else skill_project_id
        cache_key = (project_id, version_id, path)
        if cache_key in self._skill_file_cache:
            return self._skill_file_cache[cache_key]
        url = f"{self.skill_file_url}/{project_id}/{skill_id}/{version_id}/{quote(path, safe='/')}"
        response = self._request('get', url, headers=self.headers, verify=False)
        if response.status_code in (403, 404):
            raise SkillFileUnavailable(
                f"Skill file {project_id}/{skill_id}/{version_id}/{path} is not accessible ({response.status_code})",
                denied=True,
            )
        if response.status_code == 410:
            raise SkillFileUnavailable(
                f"Skill file {project_id}/{skill_id}/{version_id}/{path} has no stored content (410)", missing=True,
            )
        if not response.ok:
            raise SkillFileUnavailable(
                f"Skill file {project_id}/{skill_id}/{version_id}/{path} fetch failed ({response.status_code})"
            )
        self._skill_file_cache[cache_key] = response.content
        return response.content

    def unsecret(self, secret_name: str):
        from elitea_sdk.runtime.utils.logging import mask_sensitive_value
        url = f"{self.secrets_url}/{secret_name}"
        response = self._request('get', url, headers=self.headers, verify=False)
        data = response.json()
        if data is None:
            logger.warning("Secret '%s' not available from project vault (HTTP %s)", secret_name, response.status_code)
            return None
        logger.debug(f"Unsecret response for '{secret_name}': value={mask_sensitive_value(data.get('value', ''))}")
        return data.get('value', None)

    @staticmethod
    def _with_context_window(llm: Any, context_settings: Optional[dict]) -> Any:
        """A per-request copy of ``llm`` that tells the context floor the request's real window."""
        window = (context_settings or {}).get('effective_window')
        if llm is None or not window or not hasattr(llm, 'model_copy'):
            return llm
        try:
            bound = getattr(llm, 'bound', None)
            if bound is not None and hasattr(bound, 'model_copy'):
                stamped = bound.model_copy()
                object.__setattr__(stamped, '_elitea_context_window', int(window))
                return llm.model_copy(update={'bound': stamped})
            stamped = llm.model_copy()
            object.__setattr__(stamped, '_elitea_context_window', int(window))
            return stamped
        except Exception as e:
            logger.debug(f"Could not stamp context window on LLM: {e}")
            return llm

    def _summarization_llm(self, summary_llm_settings: Optional[dict]):
        """The model picked in the context strategy, else the project's low-tier model."""
        settings = summary_llm_settings or {}
        max_tokens = settings.get('max_tokens') or 4000
        model_name = settings.get('model_name')
        # Building a client never fails for a removed model; the call is what 401s, so check first
        if model_name:
            model_project_id = settings.get('model_project_id')
            available = self.get_available_models()
            # An empty list means the lookup failed; keep the chosen model rather than guess
            if available and not any(
                model.get('name') == model_name
                and (model_project_id in (None, '') or model.get('project_id') == model_project_id)
                for model in available
            ):
                logger.warning(f"Summarization model '{model_name}' is not available, using low-tier model")
                model_name = None
        if model_name:
            model_config = {'max_tokens': max_tokens}
            for key in ('temperature', 'reasoning_effort', 'model_project_id'):
                if settings.get(key) is not None:
                    model_config[key] = settings[key]
            try:
                return self.get_llm(model_name, model_config)
            except Exception as e:
                logger.warning(f"Summarization model '{model_name}' unavailable, using low-tier model: {e}")
        return self.get_low_tier_llm(max_tokens=max_tokens, temperature=settings.get('temperature'))

    def _inject_summarization(
        self, middleware_list: list, context_settings: Optional[dict], conversation_id: Optional[str] = None
    ):
        """
        Inject summarization middleware into the middleware list based on context settings.
        """
        if not context_settings or not conversation_id:
            return

        # Check if context management is enabled (master switch)
        if not context_settings.get('enabled', True):
            return

        enable_summarization = context_settings.get('enable_summarization', True)

        max_context_tokens = context_settings.get('max_context_tokens')
        preserve_recent = context_settings.get('preserve_recent_messages', 5)

        if not max_context_tokens or max_context_tokens <= 0:
            return

        try:
            from ..middleware.summarization import SummarizationMiddleware

            summarization_llm = self._summarization_llm(context_settings.get('summary_llm_settings'))
            if summarization_llm is None:
                logger.warning("No LLM available for summarization, SummarizationMiddleware not injected")
                return

            # Extract callbacks from context_settings for backend integration
            callbacks = context_settings.get('callbacks', {})

            summarization_middleware = SummarizationMiddleware(
                model=summarization_llm,
                trigger=("tokens", max_context_tokens),
                keep=("messages", preserve_recent),
                summary_prompt=context_settings.get('summary_instructions'),
                conversation_id=conversation_id,
                callbacks=callbacks if callbacks else None,
                summarization_enabled=enable_summarization,
                count_overhead_in_trigger=context_settings.get('count_overhead_in_trigger', False),
            )
            middleware_list.append(summarization_middleware)
        except Exception as e:
            logger.warning(f"Failed to auto-inject SummarizationMiddleware: {e}")

    def _inject_context_editing(
        self, middleware_list: list, context_settings: Optional[dict], conversation_id: Optional[str] = None
    ):
        """
        Inject LangChain context editing middleware based on context settings.

        Clears older tool-call outputs once a token threshold is crossed, keeping the
        most recent tool results. Complements summarization without re-summarizing.
        """
        if not context_settings or not conversation_id:
            return

        # Respect the master Context Management switch
        if not context_settings.get('enabled', True):
            return

        if not context_settings.get('enable_context_editing', False):
            return

        try:
            from langchain.agents.middleware import ContextEditingMiddleware, ClearToolUsesEdit
            middleware_list.append(ContextEditingMiddleware(edits=[ClearToolUsesEdit()]))
        except Exception as e:
            logger.warning(f"Failed to auto-inject ContextEditingMiddleware: {e}")

    @staticmethod
    def _inject_project_context(
        middleware_list: list,
        project_context: Optional[dict],
        conversation_id: Optional[str] = None,
    ) -> None:
        """Bind Project Context as one local, always-visible tool when fully configured."""
        if not project_context:
            return
        if any(isinstance(mw, ProjectContextMiddleware) for mw in middleware_list):
            return
        try:
            middleware_list.append(ProjectContextMiddleware(
                project_context=project_context,
                conversation_id=conversation_id,
            ))
        except ValueError as e:
            logger.warning("Skipping invalid on-demand Project Context: %s", e)

    @staticmethod
    def _inject_builder(
        middleware_list: list,
        builder: Optional[dict],
        conversation_id: Optional[str] = None,
        auto_approve_sensitive_actions=False,
    ) -> None:
        """Elitea Builder (#7383): core prompt and HITL cards for the platform's Builder tools."""
        if not builder or any(isinstance(mw, BuilderMiddleware) for mw in middleware_list):
            return
        middleware_list.append(BuilderMiddleware(
            core_prompt=builder.get('core_prompt') or '',
            interactive=builder.get('interactive', True) and auto_approve_sensitive_actions is not True,
            conversation_id=conversation_id,
        ))

    def _inject_input_guard(self, middleware_list: list, conversation_id: Optional[str] = None) -> None:
        """Inject the input guardrail (#6886) when the platform enabled it."""
        try:
            from ..toolkits.security import get_input_guard_policy, has_input_guard_config

            if not has_input_guard_config():
                return

            if any(isinstance(mw, InputGuardMiddleware) for mw in middleware_list):
                return

            middleware_list.insert(0, InputGuardMiddleware(
                policy=get_input_guard_policy(),
                project_id=self.project_id,
                conversation_id=conversation_id,
            ))
        except Exception as e:
            logger.warning(f"Failed to auto-inject InputGuardMiddleware: {e}")

    def _inject_sensitive_tool_guard(
        self,
        middleware_list: list,
        conversation_id: Optional[str] = None,
        auto_approve_sensitive_actions: Union[bool, Iterable[Tuple[str, str]]] = False,
    ) -> None:
        """Inject sensitive tool authorization middleware when configured.

        auto_approve_sensitive_actions: True approves every sensitive action; a list of (toolkit, tool) pairs approves only those pairs.
        """
        approve = normalize_auto_approve(auto_approve_sensitive_actions)
        try:
            from ..toolkits.security import has_sensitive_tools_config

            if not has_sensitive_tools_config():
                return

            if any(isinstance(mw, SensitiveToolGuardMiddleware) for mw in middleware_list):
                return
        except Exception as e:
            logger.warning(f"Failed to auto-inject SensitiveToolGuardMiddleware: {e}")
            return

        middleware_list.append(SensitiveToolGuardMiddleware(
            conversation_id=conversation_id,
            auto_approve=approve,
        ))

    def _inject_tool_exception_handler(
        self,
        middleware_list: list,
        conversation_id: Optional[str],
        llm: Optional[ChatOpenAI],
    ) -> None:
        """Inject the tool exception handler. Unconditional: TEHM owns error shaping for
        every call path, so there is no flag to gate it on."""
        try:
            if any(isinstance(mw, ToolExceptionHandlerMiddleware) for mw in middleware_list):
                return

            error_handler = ToolExceptionHandlerMiddleware(
                strategies=[
                    TransformErrorStrategy(
                        llm_factory=lambda: self.get_low_tier_llm() or llm,
                        return_detailed_errors=False,
                    ),
                    LoggingStrategy()
                ],
                conversation_id=conversation_id
            )
            middleware_list.append(error_handler)
        except Exception as e:
            logger.warning(f"Failed to auto-inject ToolExceptionHandlerMiddleware: {e}")

    @_on_app_load_path
    def application(self, application_id: int, application_version_id: int,
                    tools: Optional[list] = None, chat_history: Optional[List[Any]] = None,
                    app_type=None, memory=None, runtime='langchain',
                    application_variables: Optional[dict] = None,
                    version_details: Optional[dict] = None, store: Optional[BaseStore] = None,
                    llm: Optional[ChatOpenAI] = None, mcp_tokens: Optional[dict] = None,
                    conversation_id: Optional[str] = None, ignored_mcp_servers: Optional[list] = None,
                    is_subgraph: bool = False, middleware: Optional[list] = None,
                    context_settings: Optional[dict] = None,
                    auto_approve_sensitive_actions: Union[bool, Iterable[Tuple[str, str]]] = False,
                    openai_compatible: Optional[bool] = None,
                    child_dispatcher: Optional[Any] = None,
                    independent_parallel_hitl: bool = True,
                    parallel_hitl_max_concurrency: int = 8,
                    user_declined_mcp_servers: Optional[list] = None,
                    project_context: Optional[dict] = None,
                    builder: Optional[dict] = None,
                    routing_instructions: Optional[str] = None):
        auto_approve_sensitive_actions = normalize_auto_approve(auto_approve_sensitive_actions)
        if tools is None:
            tools = []
        if chat_history is None:
            chat_history = []
        if version_details:
            data = version_details
        else:
            try:
                data = self.get_app_version_details(application_id, application_version_id)
            except AgentAccessDeniedError:
                raise
            except ApiDetailsRequestError as e:
                error_msg = f"Failed to fetch application version details for {application_id}/{application_version_id}\nDetails: {e}"
                logger.error(error_msg)
                raise ToolException(error_msg)

        if application_variables:
            for var in data.get('variables', {}):
                if var['name'] in application_variables:
                    var.update(application_variables[var['name']])
        if llm is None:
            max_tokens = data['llm_settings'].get('max_tokens')
            # The explicit param is authoritative — it is always available from the
            # request's llm kwargs, whereas llm_settings is absent when version_details
            # is refetched (e.g. API-endpoint requests), where it would default to False.
            if openai_compatible is None:
                openai_compatible = data['llm_settings'].get('openai_compatible', False)
            llm = self.get_llm(
                model_name=data['llm_settings'].get('model_name'),
                model_config={
                    **({"routing_instructions": routing_instructions} if routing_instructions is not None else {}),
                    "selection": data["llm_settings"].get("selection"),
                    "routing_surface": "pipeline" if data.get("agent_type") == "pipeline" else "agent",
                    "max_tokens": max_tokens,
                    "max_output_tokens": data['llm_settings'].get('max_output_tokens'),
                    "reasoning_effort": data['llm_settings'].get('reasoning_effort'),
                    "temperature": data['llm_settings'].get('temperature'),
                    "model_project_id": data['llm_settings'].get('model_project_id'),
                    "openai_compatible": openai_compatible,
                }
            )
        # Normalize app_type to canonical value (agent, pipeline, or predict)
        if not app_type:
            app_type = data.get("agent_type", "agent")
        app_type = normalize_app_type(app_type)
        saved_llm = data.get('llm_settings') or {}
        if (not saved_llm.get('model_name') and (saved_llm.get('selection') or {}).get('mode') != 'auto'
                and getattr(llm, '_llm_type', None) == 'elitea-auto'):
            from ..exceptions import AutoRoutingChildModelRequired
            raise AutoRoutingChildModelRequired()
        if app_type == APP_TYPE_PIPELINE:
            from .routing import AutoChatModel
            if isinstance(llm, AutoChatModel):
                raise ValueError('Pipelines require their own explicit model; Auto is unavailable')

        # Auto-create middleware based on internal_tools configuration
        # This bridges the UI's internal_tools toggles to the middleware system
        middleware_list = list(middleware) if middleware else []
        # First, so it inspects the history before summarization rewrites it
        self._inject_input_guard(middleware_list, conversation_id)
        internal_tools = data.get('meta', {}).get('internal_tools', [])
        if 'planner' in internal_tools:
            # Create PlanningMiddleware when planner is enabled in internal_tools
            from ..middleware.planning import PlanningMiddleware
            planning_middleware = PlanningMiddleware(
                conversation_id=conversation_id,
                connection_string=None,  # Uses filesystem storage by default
            )
            middleware_list.append(planning_middleware)
            logger.info(f"Auto-created PlanningMiddleware for conversation_id={conversation_id}")

        self._inject_project_context(middleware_list, project_context, conversation_id)
        self._inject_builder(middleware_list, builder, conversation_id, auto_approve_sensitive_actions)

        # Automatically compresses conversation history when threshold is exceeded
        llm = self._with_context_window(llm, context_settings)
        self._inject_summarization(middleware_list, context_settings, conversation_id)

        # Automatically clears stale tool outputs when a token threshold is exceeded
        self._inject_context_editing(middleware_list, context_settings, conversation_id)

        # Inject sensitive tool authorization guard when configured
        self._inject_sensitive_tool_guard(middleware_list, conversation_id, auto_approve_sensitive_actions)

        # add ToolExceptionHandlerMiddleware to handle tool errors with LLM messages
        self._inject_tool_exception_handler(middleware_list, conversation_id, llm)

        # Extract lazy_tools_mode from internal_tools (it's a mode flag, not an actual tool)
        # UI stores it in meta.internal_tools array, not as meta.lazy_tools_mode boolean
        lazy_tools_mode = 'lazy_tools_mode' in internal_tools
        code_mode = 'code_mode' in internal_tools

        # LangChainAssistant constructor calls get_tools() which may raise McpAuthorizationRequired
        # The exception will propagate naturally to the indexer worker's outer handler
        if runtime == 'nonrunnable':
            return LangChainAssistant(self, data, llm, chat_history, app_type,
                                      tools=tools, memory=memory, store=store, mcp_tokens=mcp_tokens,
                                      conversation_id=conversation_id, ignored_mcp_servers=ignored_mcp_servers,
                                      is_subgraph=is_subgraph,
                                      middleware=middleware_list if middleware_list else None,
                                      lazy_tools_mode=lazy_tools_mode,
                                      code_mode=code_mode,
                                      child_dispatcher=child_dispatcher,
                                      independent_parallel_hitl=independent_parallel_hitl,
                                      parallel_hitl_max_concurrency=parallel_hitl_max_concurrency,
                                      user_declined_mcp_servers=user_declined_mcp_servers,
                                      auto_approve_sensitive_actions=auto_approve_sensitive_actions)
        if runtime == 'langchain':
            return LangChainAssistant(self, data, llm,
                                      chat_history, app_type,
                                      tools=tools, memory=memory, store=store, mcp_tokens=mcp_tokens,
                                      conversation_id=conversation_id, ignored_mcp_servers=ignored_mcp_servers,
                                      is_subgraph=is_subgraph,
                                      middleware=middleware_list if middleware_list else None,
                                      lazy_tools_mode=lazy_tools_mode,
                                      code_mode=code_mode,
                                      child_dispatcher=child_dispatcher,
                                      independent_parallel_hitl=independent_parallel_hitl,
                                      parallel_hitl_max_concurrency=parallel_hitl_max_concurrency,
                                      user_declined_mcp_servers=user_declined_mcp_servers,
                                      auto_approve_sensitive_actions=auto_approve_sensitive_actions).runnable()
        elif runtime == 'llama':
            raise NotImplementedError("LLama runtime is not supported")

    def artifact(self, bucket_name):
        return Artifact(self, bucket_name)

    def _process_requst(self, data: requests.Response) -> Dict[str, str]:
        if data.status_code == 403:
            return {"error": "You are not authorized to access this resource"}
        elif data.status_code == 404:
            return {"error": "Resource not found"}
        elif data.status_code != 200:
            return {
                "error": "An error occurred while fetching the resource",
                "content": data.text
            }
        else:
            return data.json()

    def bucket_exists(self, bucket_name):
        try:
            resp = self._process_requst(
                self._request('get', f'{self.bucket_url}', params={'with_size': 'false'}, headers=self.headers, verify=False)
            )
            for each in resp.get('rows', []):
                if each['name'] == bucket_name:
                    return True
            return False
        except:
            return False

    def list_buckets(self) -> dict:
        """Names of the buckets the current user can access in this project.

        Access is enforced server side, so a bucket the user has no permission for is never returned.
        Returns ``{"buckets": [names]}``, or ``{"error": message, "code": "HTTP_<status>"}`` when the request is
        refused or fails, so a denied listing is never mistaken for a project without buckets. A request that
        cannot be sent at all raises.
        """
        response = self._request('get', f'{self.bucket_url}', params={'with_size': 'false'}, headers=self.headers,
                                 verify=False)
        if response.status_code >= 400:
            return {"error": "The buckets could not be listed", "code": f"HTTP_{response.status_code}"}
        try:
            rows = response.json().get('rows', [])
        except (ValueError, TypeError, AttributeError):
            return {"error": "Invalid response from the buckets API", "code": "invalid_response"}
        return {"buckets": [row['name'] for row in rows if row.get('name')]}

    def create_bucket(self, bucket_name, expiration_measure = "months", expiration_value = 1):
        post_data = {
            "name": bucket_name,
            "expiration_measure": expiration_measure,
            "expiration_value": expiration_value
        }
        resp = self._request('post', f'{self.bucket_url}', headers=self.headers, json=post_data, verify=False)
        return self._process_requst(resp)

    def list_artifacts(self, bucket_name: str):
        # Ensure bucket name is lowercase as required by the API
        url = f'{self.artifacts_url}/{bucket_name.lower()}'
        data = self._request('get', url, headers=self.headers, verify=False)
        return self._process_requst(data)

    def create_artifact(self, bucket_name, artifact_name, artifact_data, source: str = 'generated', prompt: str = None):
        # Sanitize filename to prevent regex errors during indexing
        sanitized_name, was_modified = self._sanitize_artifact_name(artifact_name)
        if was_modified:
            logger.warning(f"Artifact filename sanitized: '{artifact_name}' -> '{sanitized_name}'")
        
        url = f'{self.artifacts_url}/{bucket_name.lower()}'
        form_data = {'source': source}
        if prompt:
            form_data['prompt'] = prompt
        data = self._request('post', url, headers=self.headers, files={
            'file': (sanitized_name, artifact_data)
        }, data=form_data, verify=False, timeout=(5, 120))
        return self._process_requst(data)
    
    @staticmethod
    def _parse_content_disposition(header: str) -> str:
        """Parse filename from Content-Disposition header."""
        if not header:
            return ""

        # Try to extract filename from header
        # Format: 'inline; filename="image.png"' or 'attachment; filename="image.png"'
        import re

        # Try filename*= first (RFC 5987 extended format)
        match = re.search(r"filename\*=(?:UTF-8'')?([^;]+)", header)
        if match:
            from urllib.parse import unquote
            return unquote(match.group(1).strip('"\''))

        # Try regular filename=
        match = re.search(r'filename="?([^";]+)"?', header)
        if match:
            return match.group(1).strip('"\'')

        return ""

    def download_artifact_by_filepath(self, filepath: str) -> tuple:
        """
        Download artifact by filepath and return (file_bytes, filename) tuple.
        
        Args:
            filepath: File path in format /{bucket}/{filename}
            
        Returns:
            tuple: (file_bytes, filename) or dict with error
        """
        # Parse filepath to get bucket and filename
        path = filepath.lstrip('/')
        parts = path.split('/', 1)
        if len(parts) != 2:
            return {"error": f"Invalid filepath format: {filepath}. Expected /{{bucket}}/{{filename}}"}
        
        bucket_name, filename = parts[0], parts[1]
        
        # Use the existing download_artifact method
        result = self.download_artifact(bucket_name, filename)
        
        # If it's an error dict, return it as-is
        if isinstance(result, dict) and "error" in result:
            return result
            
        # Return (content, filename) tuple
        return result, filename

    @staticmethod
    def _sanitize_artifact_name(filename: str) -> tuple:
        """Sanitize filename AND all folder path components for safe storage.
        
        SECURITY: Blocks path traversal attempts and sanitizes each path component.
        Uses shared utility function from tools.utils.text_operations.
        
        Example: 'my folder!/../../file (1).txt' -> 'myfolder/file-1.txt'
        """
        from ...tools.utils.text_operations import sanitize_filename
        return sanitize_filename(filename)

    def download_artifact(self, bucket_name, artifact_name):
        url = f'{self.artifact_url}/{bucket_name.lower()}/{artifact_name}'
        data = self._request('get', url, headers=self.headers, verify=False, timeout=(5, 120))
        if data.status_code == 403:
            return {"error": "You are not authorized to access this resource"}
        elif data.status_code == 404:
            return {"error": "Resource not found"}
        elif data.status_code != 200:
            return {
                "error": "An error occurred while fetching the resource",
                "content": data.content
            }
        return data.content

    def delete_artifact(self, bucket_name, artifact_name):
        url = f'{self.artifact_url}/{bucket_name}'
        data = self._request('delete', url, headers=self.headers, verify=False, params={'filename': quote(artifact_name)})
        return self._process_requst(data)

    # =========================================================================
    # S3-Compatible API Methods
    # =========================================================================
    
    # S3 error code to user-friendly message mapping
    S3_ERROR_MESSAGES = {
        'NoSuchBucket': "Bucket '{bucket}' does not exist",
        'NoSuchKey': "File '{key}' not found",
        'AccessDenied': "Permission denied for '{resource}'",
        'BucketNotEmpty': "Bucket '{bucket}' is not empty",
        'InvalidBucketName': "Invalid bucket name '{bucket}'",
        'BucketAlreadyExists': "Bucket '{bucket}' already exists",
        'InvalidArgument': "Invalid argument provided",
    }
    
    def _s3_params(self, **extra) -> dict:
        """Build common S3 query parameters with project_id and JSON format."""
        params = {"project_id": self.project_id, "format": "json"}
        params.update(extra)
        return params
    
    def _handle_s3_error(self, response: requests.Response, bucket: str = None, key: str = None) -> dict:
        """Convert S3 error response to user-friendly error dict."""
        try:
            error_data = response.json()
            error_code = error_data.get('error', {}).get('code', 'Unknown')
        except (ValueError, TypeError):
            error_code = f"HTTP_{response.status_code}"
        
        template = self.S3_ERROR_MESSAGES.get(error_code, f"S3 error: {error_code}")
        resource = key or bucket or 'unknown'
        message = template.format(bucket=bucket or 'unknown', key=key or 'unknown', resource=resource)
        return {"error": message, "code": error_code}
    
    def list_artifacts_s3(self, bucket_name: str, prefix: str = None, delimiter: str = '/', max_keys: int = None,
                          continuation_token: str = None) -> dict:
        """List artifacts via S3 API with optional prefix filtering.
        
        Args:
            bucket_name: S3 bucket name
            prefix: Filter by key prefix (folder path). If provided, lists only files
                   with keys starting with this prefix.
            delimiter: Character to group common prefixes (default '/' for folder listing).
                      Set to None for recursive listing of all files.
            max_keys: Most files the response may hold (S3 ``max-keys``). Omit for the server default.
            continuation_token: ``nextContinuationToken`` of the previous page, to read the next one.
        
        Returns:
            dict: Response with 'contents' (files) and 'commonPrefixes' (subfolders)
                  or 'error' key if failed.
        """
        url = f"{self.s3_url}/{bucket_name.lower()}"
        params = self._s3_params(**{"list-type": "2"})
        if prefix:
            # Ensure prefix ends with / for folder listing
            params["prefix"] = prefix if prefix.endswith('/') else f"{prefix}/"
        if delimiter:
            params["delimiter"] = delimiter
        if max_keys:
            params["max-keys"] = int(max_keys)
        if continuation_token:
            params["continuation-token"] = continuation_token
        
        response = self._request('get', url, headers=self.headers, params=params, verify=False)

        if response.status_code >= 400:
            return self._handle_s3_error(response, bucket=bucket_name)
        
        try:
            return response.json()
        except (ValueError, TypeError):
            return {"error": "Invalid response from S3 API", "content": response.text}
    
    def upload_artifact_s3(self, bucket_name: str, key: str, data: bytes, content_type: str = None) -> dict:
        """Upload artifact via S3 PUT with auto-detected Content-Type.
        
        Sanitizes the key (filename) before upload to prevent regex errors during indexing.
        
        Args:
            bucket_name: S3 bucket name
            key: Full object key including folder path (e.g., 'folder/subfolder/file.txt')
            data: File content as bytes
            content_type: Optional MIME type. If not provided, auto-detected from key.
        
        Returns:
            dict: Response with 'filepath', 'bucket', 'filename', 'sanitized_name', 'was_sanitized' keys or 'error' key.
        """
        from ...tools.utils import detect_mime_type
        
        # Sanitize filename to prevent regex errors during indexing (single source of truth)
        sanitized_key, was_modified = self._sanitize_artifact_name(key)
        if was_modified:
            logger.warning(f"Artifact filename sanitized: '{key}' -> '{sanitized_key}'")
        
        if not content_type:
            content_type = detect_mime_type(data, sanitized_key)
        
        url = f"{self.s3_url}/{bucket_name.lower()}/{quote(sanitized_key, safe='/')}"
        headers = {**self.headers, 'Content-Type': content_type}
        
        response = self._request('put', url, headers=headers, data=data,
                               params=self._s3_params(), verify=False, timeout=(5, 120))
        
        if response.status_code >= 400:
            return self._handle_s3_error(response, bucket=bucket_name, key=sanitized_key)
        
        return {
            "filepath": f"/{bucket_name}/{sanitized_key}",
            "bucket": bucket_name,
            "filename": sanitized_key,
            "size": len(data),
            "sanitized_name": sanitized_key,
            "was_sanitized": was_modified
        }
    
    def download_artifact_s3(self, bucket_name: str, key: str) -> bytes | dict:
        """Download artifact via S3 GET.
        
        Args:
            bucket_name: S3 bucket name
            key: Full object key including folder path
        
        Returns:
            bytes: File content if successful
            dict: Error dict with 'error' key if failed
        """
        url = f"{self.s3_url}/{bucket_name.lower()}/{quote(key, safe='/')}"
        
        response = self._request('get', url, headers=self.headers,
                               params=self._s3_params(), verify=False, timeout=(5, 120))

        if response.status_code >= 400:
            return self._handle_s3_error(response, bucket=bucket_name, key=key)

        return response.content
    
    def delete_artifact_s3(self, bucket_name: str, key: str) -> dict:
        """Delete artifact via S3 DELETE.
        
        Args:
            bucket_name: S3 bucket name
            key: Full object key including folder path
        
        Returns:
            dict: Response with 'success' True or 'error' key.
        """
        url = f"{self.s3_url}/{bucket_name.lower()}/{quote(key, safe='/')}"
        
        response = self._request('delete', url, headers=self.headers,
                                  params=self._s3_params(), verify=False)
        
        if response.status_code >= 400:
            return self._handle_s3_error(response, bucket=bucket_name, key=key)
        
        return {"success": True, "message": f"File '{key}' deleted successfully"}
    
    def head_artifact_s3(self, bucket_name: str, key: str) -> dict:
        """Check if artifact exists and get metadata via S3 HEAD.
        
        Args:
            bucket_name: S3 bucket name
            key: Full object key including folder path
        
        Returns:
            dict: Response with 'exists', 'size', 'lastModified', 'contentType' keys
                  or 'error' key if failed.
        """
        url = f"{self.s3_url}/{bucket_name.lower()}/{quote(key, safe='/')}"
        
        response = self._request('head', url, headers=self.headers,
                                params=self._s3_params(), verify=False)
        
        if response.status_code == 404:
            return {"exists": False}
        
        if response.status_code >= 400:
            return self._handle_s3_error(response, bucket=bucket_name, key=key)
        
        return {
            "exists": True,
            "size": int(response.headers.get('Content-Length', 0)),
            "lastModified": response.headers.get('Last-Modified', ''),
            "contentType": response.headers.get('Content-Type', ''),
            "etag": response.headers.get('ETag', '').strip('"')
        }

    def predict_agent(self, llm: ChatOpenAI, instructions: str = "You are a helpful assistant.",
                      tools: Optional[list] = None, chat_history: Optional[List[Any]] = None,
                      memory=None, runtime='langchain', variables: Optional[list] = None,
                      store: Optional[BaseStore] = None, debug_mode: Optional[bool] = False,
                      mcp_tokens: Optional[dict] = None, conversation_id: Optional[str] = None,
                      ignored_mcp_servers: Optional[list] = None, persona: Optional[str] = "generic",
                      lazy_tools_mode: Optional[bool] = False, internal_tools: Optional[list] = None,
                      code_mode: Optional[bool] = None,
                      context_settings: Optional[dict] = None,
                      step_limit: Optional[int] = None, auto_approve_sensitive_actions: Union[bool, Iterable[Tuple[str, str]]] = False,
                      child_dispatcher: Optional[Any] = None,
                      independent_parallel_hitl: bool = True,
                      parallel_hitl_max_concurrency: int = 8,
                      user_declined_mcp_servers: Optional[list] = None,
                      project_context: Optional[dict] = None,
                      builder: Optional[dict] = None,
                      output_schema: Optional[dict] = None):
        """
        Create a predict-type agent with minimal configuration.

        With ``output_schema`` (EL-7679) the run is one structured answer instead of an agent: see
        :class:`~elitea_sdk.runtime.langchain.structured.StructuredAnswerRunnable`.

        Args:
            llm: The LLM to use
            instructions: System instructions for the agent
            tools: Optional list of tool configurations (not tool instances) to provide to the agent.
                   Tool configs will be processed through get_tools() to create tool instances.
                   Each tool config should have 'type', 'settings', etc.
            chat_history: Optional chat history
            memory: Optional memory/checkpointer
            runtime: Runtime type (default: 'langchain')
            variables: Optional list of variables for the agent
            store: Optional store for memory
            debug_mode: Enable debug mode for cases when assistant can be initialized without tools
            ignored_mcp_servers: Optional list of MCP server URLs to ignore (user chose to continue without auth)
            persona: Default persona for chat: 'generic' or 'qa' (default: 'generic')
            lazy_tools_mode: Enable lazy tools mode to reduce token usage with many toolkits (default: False)
            internal_tools: Optional list of internal tool names (e.g., ['swarm', 'planner']).
                           Enables special modes like swarm for multi-agent collaboration.
            auto_approve_sensitive_actions: True approves every sensitive action; a list of (toolkit, tool) pairs approves only those pairs.
            context_settings: Optional context params
            step_limit: Optional maximum number of tool execution iterations (default: 25).
                       Use to limit or extend how many tool calls the agent can make per turn.

        Returns:
            Runnable agent ready for execution
        """
        if output_schema:
            from ..langchain.structured import StructuredAnswerRunnable  # pylint: disable=C0415
            guard = []
            self._inject_input_guard(guard, conversation_id)
            return StructuredAnswerRunnable(llm=llm, instructions=instructions, schema=output_schema,
                                            input_guard=guard[0] if guard else None)
        auto_approve_sensitive_actions = normalize_auto_approve(auto_approve_sensitive_actions)
        if tools is None:
            tools = []
        if chat_history is None:
            chat_history = []
        if variables is None:
            variables = []
        if internal_tools is None:
            internal_tools = []

        # Create a minimal data structure for predict agent
        # All LLM settings are taken from the passed client instance
        # Note: 'tools' here are tool CONFIGURATIONS, not tool instances
        # They will be converted to tool instances by LangChainAssistant via get_tools()
        agent_data = {
            'instructions': instructions,
            'tools': tools,  # Tool configs that will be processed by get_tools()
            'variables': variables,
            'internal_tools': internal_tools,  # Mode flags like 'swarm' for multi-agent collaboration
            'meta': {'step_limit': step_limit} if step_limit is not None else {},
            'user_declined_mcp_servers': user_declined_mcp_servers or [],
        }

        # Auto-create middleware based on internal_tools parameter
        # This matches the behavior in application() method
        middleware_list = []
        # First, so it inspects the history before summarization rewrites it
        self._inject_input_guard(middleware_list, conversation_id)
        has_planner = 'planner' in internal_tools
        if has_planner:
            from ..middleware.planning import PlanningMiddleware
            planning_middleware = PlanningMiddleware(
                conversation_id=conversation_id,
                connection_string=None,  # Uses filesystem storage by default
            )
            middleware_list.append(planning_middleware)
            logger.info(f"Auto-created PlanningMiddleware for predict agent (conversation_id={conversation_id})")

        self._inject_project_context(middleware_list, project_context, conversation_id)
        self._inject_builder(middleware_list, builder, conversation_id, auto_approve_sensitive_actions)

        # Add ToolExceptionHandlerMiddleware to handle tool errors with LLM messages
        self._inject_tool_exception_handler(middleware_list, conversation_id, llm)

        # Automatically compresses conversation history when a threshold is exceeded
        llm = self._with_context_window(llm, context_settings)
        self._inject_summarization(middleware_list, context_settings, conversation_id)

        # Automatically clears stale tool outputs when a token threshold is exceeded
        self._inject_context_editing(middleware_list, context_settings, conversation_id)

        # Inject sensitive tool authorization guard when configured
        self._inject_sensitive_tool_guard(middleware_list, conversation_id, auto_approve_sensitive_actions)

        # LangChainAssistant constructor calls get_tools() which may raise McpAuthorizationRequired
        # The exception will propagate naturally to the indexer worker's outer handler
        return LangChainAssistant(
            self,
            agent_data,
            llm,
            chat_history,
            "predict",
            memory=memory,
            store=store,
            debug_mode=debug_mode,
            mcp_tokens=mcp_tokens,
            conversation_id=conversation_id,
            ignored_mcp_servers=ignored_mcp_servers,
            persona=persona,
            middleware=middleware_list if middleware_list else None,
            lazy_tools_mode=lazy_tools_mode,
            code_mode=code_mode if code_mode is not None else 'code_mode' in internal_tools,
            child_dispatcher=child_dispatcher,
            independent_parallel_hitl=independent_parallel_hitl,
            parallel_hitl_max_concurrency=parallel_hitl_max_concurrency,
            auto_approve_sensitive_actions=auto_approve_sensitive_actions,
        ).runnable()

    def _validate_toolkit_config(self, toolkit_config: dict) -> dict:
        toolkit_config_type = toolkit_config.get('type') or toolkit_config.get('toolkit_name')
        try:
            available_toolkit_models = None if is_local_mcp(toolkit_config.get('meta')) \
                else get_available_toolkit_models().get(toolkit_config_type)
            toolkit_config_parsed_json = deepcopy(toolkit_config)
            if available_toolkit_models:
                toolkit_class = available_toolkit_models['toolkit_class']
                toolkit_config_model_class = toolkit_class.toolkit_config_schema()
                toolkit_config_validated_settings = toolkit_config_model_class(
                    **toolkit_config.get('settings', {})
                ).model_dump(mode='json')
                toolkit_config_parsed_json['settings'] = toolkit_config_validated_settings
            else:
                logger.warning(f"Toolkit type '{toolkit_config_type}' is skipping model validation")
                toolkit_config_parsed_json['settings'] = toolkit_config.get('settings', {})
            return toolkit_config_parsed_json
        except ToolkitConfigurationError:
            raise
        except ValidationError as e:
            missing = [err['loc'][-1] for err in e.errors() if err['type'] == 'missing']
            msg = f"Missing required fields: {', '.join(missing)}" if missing else f"Toolkit '{toolkit_config_type}' configuration error"
            raise ToolkitConfigurationError(msg, e) from e
        except Exception as e:
            raise ToolkitConfigurationError(f"Toolkit '{toolkit_config_type}' configuration error", e) from e

    def test_toolkit_tool(self, toolkit_config: dict, tool_name: str, tool_params: dict = None,
                          runtime_config: dict = None, llm_model: str = None,
                          llm_config: dict = None, mcp_tokens: dict = None) -> dict:
        """
        Test a single tool from a toolkit with given parameters and runtime callbacks.

        This method initializes a toolkit, calls a specific tool, and supports runtime
        callbacks for event dispatching, enabling tools to send custom events back to
        the platform during execution.

        Args:
            toolkit_config: Configuration dictionary for the toolkit containing:
                - toolkit_name: Name of the toolkit (e.g., 'github', 'jira')
                - settings: Dictionary containing toolkit-specific settings
            tool_name: Name of the specific tool to call
            tool_params: Parameters to pass to the tool (default: empty dict)
            runtime_config: Runtime configuration with callbacks for events, containing:
                - callbacks: List of callback handlers for event processing
                - configurable: Additional configuration parameters
                - tags: Tags for the execution
            llm_model: Name of the LLM model to use (default: the project's default LLM model)
            mcp_tokens: Optional dictionary of MCP OAuth tokens by server URL
            llm_config: Configuration for the LLM containing:
                - max_tokens: Maximum tokens for response (default: 1000)
                - temperature: Temperature for response generation (default: 0.1)
                - top_p: Top-p value for response generation (default: 1.0)

        Returns:
            Dictionary containing:
                - success: Boolean indicating if the operation was successful
                - result: The actual result from the tool (if successful)
                - error: Error message (if unsuccessful)
                - tool_name: Name of the executed tool
                - toolkit_config: Original toolkit configuration
                - events_dispatched: List of custom events dispatched during execution
                - llm_model: LLM model used for the test
                - execution_time_seconds: Time taken to execute the tool in seconds

        Example:
            >>> from langchain_core.callbacks import BaseCallbackHandler
            >>>
            >>> class TestCallback(BaseCallbackHandler):
            ...     def __init__(self):
            ...         self.events = []
            ...     def on_custom_event(self, name, data, **kwargs):
            ...         self.events.append({'name': name, 'data': data})
            >>>
            >>> callback = TestCallback()
            >>> runtime_config = {'callbacks': [callback]}
            >>>
            >>> config = {
            ...     'toolkit_name': 'github',
            ...     'settings': {'github_token': 'your_token'}
            ... }
            >>> result = client.test_toolkit_tool(
            ...     config, 'get_repository_info',
            ...     {'repo_name': 'elitea'}, runtime_config,
            ...     llm_model='gpt-4o-mini',
            ...     llm_config={'temperature': 0.1}
            ... )
        """
        if tool_params is None:
            tool_params = {}
        events_dispatched = []
        is_auto_selection = ((llm_config or {}).get('selection') or {}).get('mode') == 'auto'
        if llm_model is None and not is_auto_selection:
            try:
                default_model = self._project_default_llm()
                missing_model_error = None if default_model else (
                    "No LLM model was provided and no default LLM model is available in this project"
                )
            except Exception as lookup_error:  # pylint: disable=W0703
                missing_model_error = f"Could not look up the project's default LLM model: {lookup_error}"
            if missing_model_error:
                logger.error(missing_model_error)
                return {
                    "success": False,
                    "error": missing_model_error,
                    "debug_error": missing_model_error,
                    "tool_name": tool_name,
                    "toolkit_config": None,
                    "llm_model": None,
                    "events_dispatched": events_dispatched,
                    "execution_time_seconds": 0.0
                }
            llm_model = default_model['name']
            llm_config = {
                **(llm_config or {'max_tokens': 1024}),
                'model_project_id': default_model.get('project_id'),
                'openai_compatible': bool(default_model.get('openai_compatible', False)),
            }
            caller_chose_sampling = (llm_config.get('temperature') is not None
                                     or llm_config.get('reasoning_effort') is not None)
            if not caller_chose_sampling and not default_model.get('supports_reasoning'):
                llm_config['temperature'] = 0.1
        if llm_config is None:
            llm_config = {
                'max_tokens': 1024,
                'temperature': 0.1,
            }

        try:
            toolkit_config_parsed_json = self._validate_toolkit_config(toolkit_config)
        except ToolkitConfigurationError as e:
            logger.error(f"Failed to validate toolkit configuration: {e}")
            return {
                "success": False,
                "error": e.user_message,
                "debug_error": f"Failed to validate toolkit configuration: {e}",
                "tool_name": tool_name,
                "toolkit_config": None,
                "llm_model": llm_model,
                "events_dispatched": events_dispatched,
                "execution_time_seconds": 0.0
            }

        try:
            from ..utils.toolkit_utils import instantiate_toolkit_with_client
            from ..utils.mcp_oauth import McpContext
            from langchain_core.runnables import RunnableConfig
            import time

            logger.info(f"Testing tool '{tool_name}' from toolkit '{toolkit_config.get('toolkit_name')}' with LLM '{llm_model}'")

            # Create RunnableConfig for callback support
            config = None
            callbacks = []

            if runtime_config:
                callbacks = runtime_config.get('callbacks', [])
                if callbacks:
                    config = RunnableConfig(
                        callbacks=callbacks,
                        configurable=runtime_config.get('configurable', {}),
                        tags=runtime_config.get('tags', []),
                        metadata=runtime_config.get('metadata', {})
                    )

            # Create LLM instance using the client's get_llm method
            try:
                llm = self.get_llm(llm_model, llm_config)
                logger.debug(f"Created LLM instance: {llm_model} with config: {llm_config}")
            except Exception as llm_error:
                logger.error(f"Failed to create LLM instance: {str(llm_error)}")
                return {
                    "success": False,
                    "error": f"Failed to create LLM instance '{llm_model}': {str(llm_error)}",
                    "tool_name": tool_name,
                    "toolkit_config": toolkit_config_parsed_json,
                    "llm_model": llm_model,
                    "events_dispatched": events_dispatched,
                    "execution_time_seconds": 0.0
                }

            # Instantiate the toolkit. McpContext(reraise_on_auth_required=True) ensures
            # McpAuthorizationRequired is not silently converted to proxy tools — it
            # propagates to the indexer worker which emits mcp_authorization_required
            # to the frontend.
            try:
                tools = instantiate_toolkit_with_client(
                    toolkit_config, llm, self,
                    mcp_context=McpContext(tokens=mcp_tokens, reraise_on_auth_required=True),
                    use_prefix=False,
                )
            except McpAuthorizationRequired:
                logger.info(f"McpAuthorizationRequired detected, re-raising")
                raise
            except Exception as toolkit_error:
                # For other errors, return error response
                return {
                    "success": False,
                    "error": f"Failed to instantiate toolkit '{toolkit_config.get('toolkit_name')}': {str(toolkit_error)}",
                    "tool_name": tool_name,
                    "toolkit_config": toolkit_config_parsed_json,
                    "llm_model": llm_model,
                    "events_dispatched": events_dispatched,
                    "execution_time_seconds": 0.0
                }

            if not tools:
                return {
                    "success": False,
                    "error": f"Failed to instantiate toolkit '{toolkit_config.get('toolkit_name')}' or no tools found",
                    "tool_name": tool_name,
                    "toolkit_config": toolkit_config_parsed_json,
                    "llm_model": llm_model,
                    "events_dispatched": events_dispatched,
                    "execution_time_seconds": 0.0
                }

            # Find the specific tool with smart name matching
            target_tool = None
            toolkit_name = toolkit_config.get('toolkit_name', '').lower()

            # Helper function to extract base tool name from full name
            def extract_base_tool_name(full_name: str) -> str:
                """Extract base tool name from toolkit___toolname format."""
                if '___' in full_name:
                    return full_name.split('___', 1)[1]
                return full_name

            # Helper function to create full tool name
            def create_full_tool_name(base_name: str, toolkit_name: str) -> str:
                """Create full tool name in toolkit___toolname format."""
                return f"{toolkit_name}___{base_name}"

            # Normalize tool_name to handle both formats
            # If user provides toolkit___toolname, extract just the tool name
            # If user provides just toolname, keep as is
            if '___' in tool_name:
                normalized_tool_name = extract_base_tool_name(tool_name)
                logger.info(f"Extracted base tool name '{normalized_tool_name}' from full name '{tool_name}'")
            else:
                normalized_tool_name = tool_name

            # Try multiple matching strategies
            for tool in tools:
                tool_name_attr = None
                if hasattr(tool, 'name'):
                    tool_name_attr = tool.name
                elif hasattr(tool, 'func') and hasattr(tool.func, '__name__'):
                    tool_name_attr = tool.func.__name__

                if tool_name_attr:
                    # Strategy 1: Exact match with provided name (handles both formats)
                    if tool_name_attr == tool_name:
                        target_tool = tool
                        logger.info(f"Found tool using exact match: '{tool_name_attr}'")
                        break

                    # Strategy 2: Match normalized name with toolkit prefix
                    expected_full_name = create_full_tool_name(normalized_tool_name, toolkit_name)
                    if tool_name_attr == expected_full_name:
                        target_tool = tool
                        logger.info(f"Found tool using toolkit prefix mapping: '{tool_name_attr}' for normalized name '{normalized_tool_name}'")
                        break

                    # Strategy 3: Match base names (extract from both sides)
                    base_tool_name = extract_base_tool_name(tool_name_attr)
                    if base_tool_name == normalized_tool_name:
                        target_tool = tool
                        logger.info(f"Found tool using base name mapping: '{tool_name_attr}' -> '{base_tool_name}' matches '{normalized_tool_name}'")
                        break

                    # Strategy 4: Match provided name with base tool name (reverse lookup)
                    if tool_name_attr == normalized_tool_name:
                        target_tool = tool
                        logger.info(f"Found tool using direct name match: '{tool_name_attr}' matches normalized '{normalized_tool_name}'")
                        break

            if target_tool is None:
                available_tools = []
                base_available_tools = []

                for tool in tools:
                    tool_name_attr = None
                    if hasattr(tool, 'name'):
                        tool_name_attr = tool.name
                    elif hasattr(tool, 'func') and hasattr(tool.func, '__name__'):
                        tool_name_attr = tool.func.__name__

                    if tool_name_attr:
                        available_tools.append(tool_name_attr)

                        # Extract base name for user-friendly error
                        base_name = extract_base_tool_name(tool_name_attr)
                        if base_name not in base_available_tools:
                            base_available_tools.append(base_name)

                # Create comprehensive error message
                error_msg = f"Tool '{tool_name}' not found in toolkit '{toolkit_config.get('toolkit_name')}'.\n"

                # Custom error for index tools
                if toolkit_name in [tool.value for tool in IndexTools]:
                    error_msg += f" Please make sure proper PGVector configuration and embedding model are set in the platform.\n"

                if base_available_tools:
                    error_msg += f" Available tools: {base_available_tools}"
                elif available_tools:
                    error_msg += f" Available tools: {available_tools}"
                else:
                    error_msg += " No tools found in the toolkit."

                # Add helpful hint about naming conventions
                if '___' in tool_name:
                    error_msg += f" Note: Tool names no longer use '___' prefixes. Try using just the base name '{extract_base_tool_name(tool_name)}'."

                return {
                    "success": False,
                    "error": error_msg,
                    "tool_name": tool_name,
                    "toolkit_config": toolkit_config_parsed_json,
                    "llm_model": llm_model,
                    "events_dispatched": events_dispatched,
                    "execution_time_seconds": 0.0
                }

            # Execute the tool with callback support
            try:
                # Log which tool was found and how
                actual_tool_name = getattr(target_tool, 'name', None) or getattr(target_tool.func, '__name__', 'unknown')

                # Determine which matching strategy was used
                if actual_tool_name == tool_name:
                    logger.info(f"Found tool '{tool_name}' using exact match")
                elif actual_tool_name == create_full_tool_name(normalized_tool_name, toolkit_name):
                    logger.info(f"Found tool '{tool_name}' using toolkit prefix mapping ('{actual_tool_name}' for normalized '{normalized_tool_name}')")
                elif extract_base_tool_name(actual_tool_name) == normalized_tool_name:
                    logger.info(f"Found tool '{tool_name}' using base name mapping ('{actual_tool_name}' -> '{extract_base_tool_name(actual_tool_name)}')")
                elif actual_tool_name == normalized_tool_name:
                    logger.info(f"Found tool '{tool_name}' using direct normalized name match ('{actual_tool_name}')")
                else:
                    logger.info(f"Found tool '{tool_name}' using fallback matching ('{actual_tool_name}')")

                logger.info(f"Executing tool '{tool_name}' (internal name: '{actual_tool_name}') with parameters: {sorted((tool_params or {}).keys()) if isinstance(tool_params, dict) else type(tool_params).__name__}")

                # Start timing the tool execution
                start_time = time.time()

                # Different tools might have different invocation patterns
                if hasattr(target_tool, 'invoke'):
                    # Use config for tools that support RunnableConfig
                    if config is not None:
                        result = target_tool.invoke(tool_params, config=config)
                    else:
                        result = target_tool.invoke(tool_params)
                elif hasattr(target_tool, 'run'):
                    result = target_tool.run(tool_params)
                elif callable(target_tool):
                    result = target_tool(**tool_params)
                else:
                    execution_time = time.time() - start_time
                    return {
                        "success": False,
                        "error": f"Tool '{tool_name}' is not callable",
                        "tool_name": tool_name,
                        "toolkit_config": toolkit_config_parsed_json,
                        "llm_model": llm_model,
                        "events_dispatched": events_dispatched,
                        "execution_time_seconds": execution_time
                    }

                # Calculate execution time
                execution_time = time.time() - start_time

                # Extract events from callbacks if they support it
                for callback in callbacks:
                    if hasattr(callback, 'events'):
                        events_dispatched.extend(callback.events)
                    elif hasattr(callback, 'get_events'):
                        events_dispatched.extend(callback.get_events())
                    elif hasattr(callback, 'dispatched_events'):
                        events_dispatched.extend(callback.dispatched_events)

                outcome = {
                    "result": result,
                    "tool_name": tool_name,
                    "toolkit_config": toolkit_config_parsed_json,
                    "llm_model": llm_model,
                    "events_dispatched": events_dispatched,
                    "execution_time_seconds": execution_time
                }
                declared_failure = read_declared_failure(normalized_tool_name, result)

                if declared_failure is not None:
                    logger.info(
                        f"Tool '{tool_name}' reported a failure in {execution_time:.3f} seconds: "
                        f"{declared_failure}"
                    )
                    return {
                        **outcome,
                        "success": False,
                        "error": declared_failure,
                        "debug_error": declared_failure
                    }

                logger.info(f"Tool '{tool_name}' executed successfully in {execution_time:.3f} seconds")

                return {**outcome, "success": True}

            except ToolkitConfigurationError as config_error:
                # FIXME: Consider creating a helper function to return toolkit results 
                execution_time = time.time() - start_time
                return {
                    "success": False,
                    "error": config_error.user_message,
                    "debug_error": str(config_error),
                    "tool_name": tool_name,
                    "toolkit_config": toolkit_config_parsed_json,
                    "llm_model": llm_model,
                    "events_dispatched": events_dispatched,
                    "execution_time_seconds": execution_time
                }
            except Exception as tool_error:
                # A budget block is a policy outcome, not a tool failure. Returned as a
                # dict its type is lost, and the caller can only show the raw provider
                # payload; raised, it keeps the scope the UI needs to explain the block.
                budget_error = budget_exceeded_from(tool_error)
                if budget_error is not None:
                    raise budget_error from tool_error
                #
                # Calculate execution time even for failed executions
                execution_time = time.time() - start_time
                logger.error(f"Error executing tool '{tool_name}' after {execution_time:.3f} seconds: {str(tool_error)}")

                # Still collect events even if tool execution failed
                for callback in callbacks:
                    if hasattr(callback, 'events'):
                        events_dispatched.extend(callback.events)
                    elif hasattr(callback, 'get_events'):
                        events_dispatched.extend(callback.get_events())
                    elif hasattr(callback, 'dispatched_events'):
                        events_dispatched.extend(callback.dispatched_events)

                # Classified, not rewritten: the test panel must keep showing the raw
                # provider error, so only the typed fields are added beside it.
                error_class = classify_tool_error(tool_error)
                outcome = ToolOutcome(
                    status=ToolResultStatus.ERROR,
                    message=str(tool_error),
                    tool_name=tool_name,
                    error_class=error_class,
                    retriable=retriable_for(error_class),
                    exception_type=type(tool_error).__name__,
                    toolkit_type=toolkit_config.get('type') if isinstance(toolkit_config.get('type'), str) else None,
                )
                return {
                    "success": False,
                    "error": f"Tool execution failed: {str(tool_error)}",
                    # The full exception chain goes behind the panel's expandable details,
                    # so the headline above stays a readable message.
                    "debug_error": "".join(traceback.format_exception(tool_error)),
                    **outcome.model_dump(
                        mode='json', include={'error_class', 'retriable', 'exception_type'}
                    ),
                    "tool_name": tool_name,
                    "toolkit_config": toolkit_config_parsed_json,
                    "llm_model": llm_model,
                    "events_dispatched": events_dispatched,
                    "execution_time_seconds": execution_time
                }

        except Exception as e:
            # Re-raise McpAuthorizationRequired to allow proper handling upstream
            if isinstance(e, McpAuthorizationRequired):
                raise
            #
            # Same for a budget block, or the scope raised above would be flattened here
            if budget_exceeded_from(e) is not None:
                raise
            #
            logger.error(f"Error in test_toolkit_tool: {str(e)}")
            return {
                "success": False,
                "error": f"Method execution failed: {str(e)}",
                "tool_name": tool_name,
                "toolkit_config": toolkit_config_parsed_json,
                "llm_model": llm_model if 'llm_model' in locals() else None,
                "events_dispatched": [],
                "execution_time_seconds": 0.0
            }

    def test_config_connection(self, configuration_settings: dict) -> dict:
        """
        Test toolkit connection using the configuration class's check_connection method.

        Resolves the configuration class by toolkit type, calls its static
        check_connection(settings) -> str | None method, and normalizes the result
        into a consistent response dict.

        Args:
            configuration_settings: Configuration dictionary containing:
                - type: Toolkit type key (e.g. 'github', 'jira', 'confluence')
                - settings: Dictionary with toolkit-specific connection settings

        Returns:
            Dictionary containing:
                - success: Boolean indicating if the connection was successful
                - error: Error message string (only present when unsuccessful)
                - toolkit_config: Original toolkit configuration
                - execution_time_seconds: Time taken for the connection check in seconds

        Raises:
            Nothing — all exceptions are caught and returned as success: False.

        Example:
            >>> config = {
            ...     'type': 'jira',
            ...     'settings': {
            ...         'base_url': 'https://myorg.atlassian.net',
            ...         'token': 'my-api-token'
            ...     }
            ... }
            >>> result = client.test_config_connection(config)
            >>> if result['success']:
            ...     print("Connected!")
            ... else:
            ...     print(f"Failed: {result['error']}")
        """
        import time

        toolkit_type = configuration_settings.get('type', '')
        settings = configuration_settings.get('settings') or {}

        if not toolkit_type:
            return {
                "success": False,
                "error": "toolkit_config is missing required 'type' field",
                "toolkit_config": configuration_settings,
                "execution_time_seconds": 0.0
            }

        # Resolve configuration class by toolkit type
        config_classes = get_class_configurations()
        config_class = config_classes.get(toolkit_type)

        if config_class is None or not callable(getattr(config_class, 'check_connection', None)):
            return {
                "success": False,
                "error": f"check_connection not supported for toolkit type '{toolkit_type}'",
                "toolkit_config": configuration_settings,
                "execution_time_seconds": 0.0
            }

        logger.info(f"Testing toolkit connection for type='{toolkit_type}'")
        start_time = time.time()

        try:
            result = config_class.check_connection(settings)
            execution_time = time.time() - start_time

            if result is None:
                # None return value means success
                logger.info(
                    f"Toolkit connection successful for type='{toolkit_type}' in {execution_time:.3f}s"
                )
                return {
                    "success": True,
                    "toolkit_config": configuration_settings,
                    "execution_time_seconds": execution_time
                }
            else:
                # Any non-None return is an error message string
                error_message = str(result)
                logger.warning(
                    f"Toolkit connection failed for type='{toolkit_type}': {error_message}"
                )
                return {
                    "success": False,
                    "error": error_message,
                    "toolkit_config": configuration_settings,
                    "execution_time_seconds": execution_time
                }

        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(
                f"Toolkit connection check raised exception for type='{toolkit_type}': {str(e)}"
            )
            return {
                "success": False,
                "error": f"Connection check failed: {str(e)}",
                "toolkit_config": configuration_settings,
                "execution_time_seconds": execution_time
            }

    def test_mcp_connection(self, toolkit_config: dict, mcp_tokens: dict = None) -> dict:
        """
        Test MCP server connection using protocol-level list_tools.

        This method verifies MCP server connectivity and authentication by calling
        the protocol-level tools/list JSON-RPC method (NOT executing a tool).
        This is ideal for auth checks as it validates the connection without
        requiring any tool execution.

        Args:
            toolkit_config: Configuration dictionary for the MCP toolkit containing:
                - toolkit_name: Name of the toolkit
                - settings: Dictionary with 'url', optional 'headers', 'session_id'
            mcp_tokens: Optional dictionary of MCP OAuth tokens by server URL
                Format: {canonical_url: {access_token: str, session_id: str}}

        Returns:
            Dictionary containing:
                - success: Boolean indicating if the connection was successful
                - tools: List of tool names available on the MCP server (if successful)
                - tools_count: Number of tools discovered
                - server_session_id: Session ID provided by the server (if any)
                - error: Error message (if unsuccessful)
                - toolkit_config: Original toolkit configuration

        Raises:
            McpAuthorizationRequired: If MCP server requires OAuth authorization

        Example:
            >>> config = {
            ...     'toolkit_name': 'my-mcp-server',
            ...     'type': 'mcp',
            ...     'settings': {
            ...         'url': 'https://mcp-server.example.com/mcp',
            ...         'headers': {'X-Custom': 'value'}
            ...     }
            ... }
            >>> result = client.test_mcp_connection(config)
            >>> if result['success']:
            ...     print(f"Connected! Found {result['tools_count']} tools")
        """
        import asyncio
        import time
        # Migration: Use UnifiedMcpClient (wraps langchain-mcp-adapters) instead of custom McpClient
        from ..utils.mcp_adapter import UnifiedMcpClient as McpClient
        from ..utils.mcp_oauth import (
            as_header_mapping,
            canonical_resource,
            drop_unusable_authorization,
            has_authorization_on_the_wire,
            merge_oauth_authorization,
            normalize_mcp_url,
        )

        toolkit_name = toolkit_config.get('toolkit_name', 'unknown')
        settings = toolkit_config.get('settings', {})

        # Extract connection parameters
        url = normalize_mcp_url(settings.get('url'))
        if not url:
            return {
                "success": False,
                "error": "MCP toolkit configuration missing 'url' in settings",
                "toolkit_config": toolkit_config,
                "tools": [],
                "tools_count": 0
            }

        headers = settings.get('headers') or {}
        session_id = settings.get('session_id')
        access_token = None

        if mcp_tokens and url:
            canonical_url = canonical_resource(url)
            token_data = mcp_tokens.get(canonical_url)
            if token_data:
                if isinstance(token_data, dict):
                    access_token = token_data.get('access_token')
                    if not session_id:
                        session_id = token_data.get('session_id')
                else:
                    # Backward compatibility: plain token string
                    access_token = token_data

        # Same precedence as Load Tools and the agent run: a configured credential wins,
        # an unresolved template yields to the token or is not sent at all.
        headers, oauth_token_injected = merge_oauth_authorization(as_header_mapping(headers), access_token)
        if oauth_token_injected:
            logger.info(f"[MCP Auth Check] Applied OAuth token for {canonical_resource(url)}")
        else:
            headers = drop_unusable_authorization(headers)
        configured_auth = has_authorization_on_the_wire(headers, oauth_token_injected)

        logger.info(f"Testing MCP connection to '{toolkit_name}' at {url}")

        start_time = time.time()

        async def _test_connection():
            client = McpClient(
                url=url,
                session_id=session_id,
                headers=headers,
                timeout=60,  # Reasonable timeout for connection test
                configured_auth=configured_auth
            )

            async with client:
                # Initialize MCP protocol session
                await client.initialize()
                logger.info(f"[MCP Auth Check] Session initialized (transport={client.detected_transport})")

                # Call protocol-level list_tools (tools/list JSON-RPC method)
                tools = await client.list_tools()

                return {
                    "tools": tools,
                    "server_session_id": client.server_session_id,
                    "transport": client.detected_transport
                }

        try:
            # Run async operation
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If we're already in an async context, create a new task
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(asyncio.run, _test_connection())
                        result = future.result(timeout=120)
                else:
                    result = loop.run_until_complete(_test_connection())
            except RuntimeError:
                # No event loop, create one
                result = asyncio.run(_test_connection())

            execution_time = time.time() - start_time

            # Extract tool names for the response
            tool_names = [tool.get('name', 'unknown') for tool in result.get('tools', [])]

            logger.info(f"[MCP Auth Check] Connection successful to '{toolkit_name}': {len(tool_names)} tools in {execution_time:.3f}s")

            return {
                "success": True,
                "tools": tool_names,
                "tools_count": len(tool_names),
                "server_session_id": result.get('server_session_id'),
                "transport": result.get('transport'),
                "toolkit_config": toolkit_config,
                "execution_time_seconds": execution_time
            }

        except McpAuthorizationRequired:
            # Re-raise to allow proper handling upstream
            raise
        except Exception as e:
            # Unwrap TaskGroup/ExceptionGroup (Python 3.11+) to get the actual error
            # When asyncio.run() encounters errors, it may wrap them in ExceptionGroup
            actual_exception = e
            if hasattr(e, '__class__') and e.__class__.__name__ in ('ExceptionGroup', 'TaskGroup'):
                if hasattr(e, 'exceptions') and e.exceptions:
                    actual_exception = e.exceptions[0]
                    logger.debug(f"[MCP Auth Check] Unwrapped {e.__class__.__name__} to: {type(actual_exception).__name__}")

            execution_time = time.time() - start_time
            error_message = str(actual_exception)
            logger.error(f"[MCP Auth Check] Connection failed to '{toolkit_name}': {error_message}")
            return {
                "success": False,
                "error": error_message,
                "toolkit_config": toolkit_config,
                "tools": [],
                "tools_count": 0,
                "execution_time_seconds": execution_time
            }
