"""Typed outcome envelope for a single tool call, plus the one tool-error classifier.

Consumers (the LLM, the ToolMessage on the wire, a pipeline node's state) read these
fields instead of each re-deriving them by substring-matching an error string.
"""
import contextvars
import re
import threading
from contextlib import contextmanager
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional, Union

from pydantic import BaseModel

from .utils.constants import TOOLKIT_NAME_META


class ToolResultStatus(str, Enum):
    """str-valued so the enum survives safe_serialize and JSON without conversion."""

    SUCCESS = "success"
    ERROR = "error"
    TRUNCATED = "truncated"


class ToolErrorClass(str, Enum):
    INFRASTRUCTURE = "infrastructure"
    INPUT = "input"
    TOOL_INTERNAL = "tool_internal"
    POLICY = "policy"


class ToolOutcome(BaseModel):
    """What happened to one tool call. Only status and message are ever required."""

    status: ToolResultStatus
    message: str
    tool_name: Optional[str] = None
    error_class: Optional[ToolErrorClass] = None
    retriable: bool = False
    retry_after: Optional[float] = None
    exception_type: Optional[str] = None
    toolkit_type: Optional[str] = None
    truncated: bool = False
    original_size: Optional[int] = None
    credential_rejected: bool = False
    toolkit_id: Optional[Union[int, str]] = None
    toolkit_name: Optional[str] = None


# response_metadata key on an assistant message the SDK writes to report its own failure
# (a failed node, a stopped pipeline, a step limit). The text reads like a normal answer,
# so a consumer that must tell the two apart reads this flag, never the text.
RUN_FAILURE_NOTICE_KEY = 'run_failure_notice'


def run_failure_message(content: str) -> Dict[str, Any]:
    """An assistant message dict that reports a failure, tagged for add_messages to keep."""
    return {"role": "assistant", "content": content, "response_metadata": {RUN_FAILURE_NOTICE_KEY: True}}


# Channel from the middleware that builds an outcome back to the caller that needs it.
# Caller-owned so a stale read is impossible: no sink installed, nothing recorded.
_OUTCOME_SINK: contextvars.ContextVar[Optional[List[ToolOutcome]]] = contextvars.ContextVar(
    '_tool_outcome_sink', default=None,
)


@contextmanager
def outcome_sink() -> Iterator[List[ToolOutcome]]:
    """Collect the outcomes recorded while running the block."""
    sink: List[ToolOutcome] = []
    token = _OUTCOME_SINK.set(sink)
    try:
        yield sink
    finally:
        _OUTCOME_SINK.reset(token)


@contextmanager
def forwarded_outcome_sink() -> Iterator[List[ToolOutcome]]:
    """Collect a block's outcomes for its own reader, then hand them to the enclosing sink so an outer reader still sees them."""
    outer = _OUTCOME_SINK.get()
    try:
        with outcome_sink() as sink:
            yield sink
    finally:
        if outer is not None:
            outer.extend(sink)


_TEMPLATE_ERRORS_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar('_template_errors_only', default=False)


@contextmanager
def template_errors_only() -> Iterator[None]:
    """Word tool errors from the template inside the block, so a program's failing calls never wait on a model rewrite."""
    token = _TEMPLATE_ERRORS_ONLY.set(True)
    try:
        yield
    finally:
        _TEMPLATE_ERRORS_ONLY.reset(token)


def is_template_errors_only() -> bool:
    """True inside template_errors_only."""
    return _TEMPLATE_ERRORS_ONLY.get()


# Holds the first failed tool call of a whole run, until the same tool succeeds later. The holder is one shared mutable dict,
# so thread pools that copy the context and nested sinks all write to the same object.
_RUN_ERROR_FLAG: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    '_tool_run_error_flag', default=None,
)

_MAX_ERROR_REASON_CHARS = 200
_HOLDER_ERROR_KEY = 'error'
HOLDER_CREDENTIAL_KEY = 'credential_rejected'
_HOLDER_CREDENTIAL_LIST_KEY = 'credential_rejections'
_CREDENTIAL_RECORD_LOCK = threading.Lock()


@contextmanager
def run_error_flag() -> Iterator[Dict[str, Any]]:
    """Open a run-level holder. ``holder['error']`` is the first ERROR outcome as
    ``{toolkit, tool, reason}``, or absent when no tool call failed."""
    holder: Dict[str, Any] = {}
    token = _RUN_ERROR_FLAG.set(holder)
    try:
        yield holder
    finally:
        _RUN_ERROR_FLAG.reset(token)


def _short_reason(message: Optional[str]) -> str:
    """One line, capped. A stack trace and anything after it is cut: the reason is shown
    to people and a trace carries file paths."""
    text = str(message or '').split('Traceback (most recent call last)')[0]
    return re.sub(r'\s+', ' ', text).strip()[:_MAX_ERROR_REASON_CHARS]


def note_run_error(outcome: ToolOutcome) -> None:
    holder = _RUN_ERROR_FLAG.get()
    if holder is None or outcome.status is not ToolResultStatus.ERROR:
        return
    # setdefault is one atomic step, so two threads cannot both pass a check and the first error stays
    holder.setdefault(_HOLDER_ERROR_KEY, {
        'toolkit': outcome.toolkit_type or '',
        'toolkit_id': outcome.toolkit_id,
        'tool': outcome.tool_name or '',
        'reason': _short_reason(outcome.message),
    })
    if outcome.credential_rejected:
        _hold_credential_rejection(holder, {
            'toolkit_id': outcome.toolkit_id,
            'toolkit': outcome.toolkit_name or outcome.toolkit_type or '',
            'tool': outcome.tool_name or '',
        })


def _hold_credential_rejection(holder: Dict[str, Any], rejection: Dict[str, Any]) -> None:
    """Keep every toolkit's rejection, so clearing one never hides another; the run reads the first still held."""
    with _CREDENTIAL_RECORD_LOCK:
        holder.setdefault(_HOLDER_CREDENTIAL_LIST_KEY, []).append(rejection)
        holder.setdefault(HOLDER_CREDENTIAL_KEY, rejection)


def _is_other_toolkit(held_id: Optional[Union[int, str]], toolkit_id: Optional[Union[int, str]]) -> bool:
    """Both toolkits are known and they differ: a same-named tool of one toolkit says nothing about the other."""
    return held_id is not None and toolkit_id is not None and str(held_id) != str(toolkit_id)


def _resolve_credential_rejection(holder: Dict[str, Any], tool_name: str, toolkit_id: Optional[Union[int, str]]) -> None:
    """A later success of the same toolkit's tool shows the credential works; another toolkit's never does."""
    with _CREDENTIAL_RECORD_LOCK:
        rejections = holder.get(_HOLDER_CREDENTIAL_LIST_KEY) or []
        remaining = [held for held in rejections if not _is_same_toolkit_tool(held, tool_name, toolkit_id)]
        if len(remaining) == len(rejections):
            return
        if remaining:
            holder[_HOLDER_CREDENTIAL_LIST_KEY] = remaining
            holder[HOLDER_CREDENTIAL_KEY] = remaining[0]
        else:
            holder.pop(_HOLDER_CREDENTIAL_LIST_KEY, None)
            holder.pop(HOLDER_CREDENTIAL_KEY, None)


def _is_same_toolkit_tool(held: Dict[str, Any], tool_name: str, toolkit_id: Optional[Union[int, str]]) -> bool:
    """The held rejection came from this very tool of this very toolkit, both ids known."""
    if held.get('tool') != tool_name or toolkit_id is None or held.get('toolkit_id') is None:
        return False
    return str(held['toolkit_id']) == str(toolkit_id)


def resolve_run_error(tool_name: Optional[str], toolkit_type: Optional[str] = None,
                      toolkit_id: Optional[Union[int, str]] = None) -> None:
    """Drop the held error when the same tool has since succeeded: the agent recovered, so the run did not fail."""
    holder = _RUN_ERROR_FLAG.get()
    if not holder or not tool_name:
        return
    _resolve_credential_rejection(holder, tool_name, toolkit_id)
    held = holder.get(_HOLDER_ERROR_KEY)
    if not held or held.get('tool') != tool_name:
        return
    if toolkit_type and held.get('toolkit') and held['toolkit'] != toolkit_type:
        return
    if _is_other_toolkit(held.get('toolkit_id'), toolkit_id):
        return
    holder.pop(_HOLDER_ERROR_KEY, None)


def record_outcome(outcome: ToolOutcome, *, fails_run: bool = True) -> None:
    """Notes the first error for an open run holder, then appends to the sink if one is open.

    ``fails_run=False`` keeps the error to the node: the pipeline can branch on it, the run status ignores it."""
    if fails_run:
        note_run_error(outcome)
    sink = _OUTCOME_SINK.get()
    if sink is not None:
        sink.append(outcome)


def recorded_outcomes() -> List[ToolOutcome]:
    """What the innermost open sink holds so far, for a reader inside its block.

    The run's callbacks fire inside the tool call (on_tool_end sees the middleware's
    prose as a success), so this is how they learn the call actually failed (#6809).
    """
    return list(_OUTCOME_SINK.get() or ())


# Matched by isinstance. ValueError covers pydantic ValidationError, which subclasses it.
_INFRASTRUCTURE_TYPES = (TimeoutError, ConnectionError)
_INPUT_TYPES = (ValueError, TypeError)
_TOOL_INTERNAL_TYPES = (AttributeError, KeyError, IndexError, NotImplementedError)

# Matched by class name across the MRO, so httpx/openai/requests need not be importable here.
_INFRASTRUCTURE_NAMES = frozenset({
    "ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout",
    "ReadError", "RemoteProtocolError", "ChunkedEncodingError", "SSLError", "ProxyError",
    "Timeout", "TimeoutException", "ConnectionError",
    "APIConnectionError", "APITimeoutError", "InternalServerError",
    "ServiceUnavailable", "GatewayTimeout", "BadGateway",
    # Transient and retrying does help, so these belong here rather than in POLICY.
    # RateLimitExceededException carries status 403, so the name must beat _POLICY_STATUSES.
    "RateLimitError", "TooManyRequests", "RateLimitExceededException",
})
_AUTHENTICATION_NAMES = frozenset({
    "CredentialRejected", "AuthenticationError", "Unauthorized", "BadCredentialsException",
})
_POLICY_NAMES = frozenset({
    "AuthenticationError", "PermissionDeniedError", "PermissionError",
    "Unauthorized", "Forbidden",
})

# Read off the exception when it carries one. Covers a whole family of API errors per
# entry, which per-library class names cannot: PyGithub raised BadCredentialsException
# (401) and went unclassified until this existed.
_STATUS_ATTRS = ("status", "status_code")
_POLICY_STATUSES = frozenset({401, 403})
# 429 spans a rate-limit window (waiting resolves it) and an exhausted plan quota (waiting
# does not); HTTP cannot tell them apart, so the common case wins and retriable stays coarse.
_INFRASTRUCTURE_STATUSES = frozenset({429, 500, 502, 503, 504})

# Last resort, and deliberately narrow: no bare status codes, which appear in ordinary
# payloads (a Jira key like PROJ-400, a byte count) far more often than in real signals.
_INFRASTRUCTURE_PHRASES = (
    "timed out", "timeout", "connection refused", "connection reset",
    "connection aborted", "connection error", "temporarily unavailable",
    "service unavailable", "rate limit", "too many requests",
)
_POLICY_PHRASES = (
    "unauthorized", "forbidden", "permission denied", "access denied",
    "authentication failed", "invalid credentials", "not authorized",
)

_MAX_CHAIN_DEPTH = 3

# Set on the raised exception instance, not a subclass, so provider_worker can
# attach its own machine-readable category without importing elitea_sdk.
PROVIDER_CATEGORY_ATTR = "provider_error_category"


def _attr(obj: object, name: str) -> object:
    """Guarded because these are arbitrary third-party objects: a property that raises
    must not turn a handled tool error into a crash on the error path."""
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def _status_of(exc: BaseException) -> Optional[int]:
    """An HTTP status carried on the exception, or on the response it wrapped."""
    candidates = []
    for holder in (exc, _attr(exc, "response")):
        candidates.extend(_attr(holder, attr) for attr in _STATUS_ATTRS)
    for value in candidates:
        # bool is an int subclass, and a `status=True` flag is not a status code.
        if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
            return value
    return None


def _class_from_status(exc: BaseException) -> Optional[ToolErrorClass]:
    status = _status_of(exc)
    if status in _POLICY_STATUSES:
        return ToolErrorClass.POLICY
    if status in _INFRASTRUCTURE_STATUSES:
        return ToolErrorClass.INFRASTRUCTURE
    # 400/404/422 are deliberately absent: a 404 is as often a permissions artifact
    # (GitHub hides private repos behind it) as it is a bad argument.
    return None


def _class_from_exception(exc: BaseException) -> Optional[ToolErrorClass]:
    # Top rung: the provider's own category, which is a declared field rather than a
    # guess, so it beats every heuristic below. Unmapped falls through deliberately.
    category = _attr(exc, PROVIDER_CATEGORY_ATTR)
    if isinstance(category, str):
        from_category = classify_provider_error_category(category)
        if from_category is not None:
            return from_category

    mro_names = {cls.__name__ for cls in type(exc).__mro__}
    if mro_names & _INFRASTRUCTURE_NAMES:
        return ToolErrorClass.INFRASTRUCTURE
    if mro_names & _POLICY_NAMES:
        return ToolErrorClass.POLICY
    from_status = _class_from_status(exc)
    if from_status is not None:
        return from_status
    if isinstance(exc, _INFRASTRUCTURE_TYPES):
        return ToolErrorClass.INFRASTRUCTURE
    if isinstance(exc, _TOOL_INTERNAL_TYPES):
        return ToolErrorClass.TOOL_INTERNAL
    if isinstance(exc, _INPUT_TYPES):
        return ToolErrorClass.INPUT
    return None


def _chain(exc: BaseException) -> Iterator[BaseException]:
    """The exception, then the causes behind it, nearest first and depth-capped.

    Toolkits overwhelmingly `raise ToolException(f"... {e}")` inside an except block, which
    loses the type from the string but leaves __context__ set even without `from e`.
    """
    current, depth = exc, 0
    while current is not None and depth <= _MAX_CHAIN_DEPTH:
        yield current
        if current.__cause__ is not None:
            current = current.__cause__
        elif current.__suppress_context__:
            # `raise X from None`: the raiser judged the context misleading, and reading it
            # anyway would contradict them — often publishing retriable on a caller error.
            current = None
        else:
            current = current.__context__
        depth += 1


def toolkit_identity(tool: Any) -> Dict[str, Any]:
    """The toolkit row id and owner-chosen name from free-form tool metadata, None where a value has an odd type."""
    metadata = getattr(tool, 'metadata', None)
    metadata = metadata if isinstance(metadata, dict) else {}
    toolkit_id = metadata.get('toolkit_id')
    toolkit_name = metadata.get(TOOLKIT_NAME_META)
    return {
        'toolkit_id': toolkit_id if isinstance(toolkit_id, (int, str)) and not isinstance(toolkit_id, bool) else None,
        'toolkit_name': toolkit_name if isinstance(toolkit_name, str) else None,
    }


def credential_rejected(exc: BaseException) -> bool:
    """The service refused the credential itself, so no call with it can succeed; read from structured signals only."""
    for link in _chain(exc):
        if _attr(link, PROVIDER_CATEGORY_ATTR) == 'authentication_error':
            return True
        if {cls.__name__ for cls in type(link).__mro__} & _AUTHENTICATION_NAMES:
            return True
        if _status_of(link) == 401:
            return True
    return False


def classify_tool_error(exc: BaseException) -> Optional[ToolErrorClass]:
    """Classify a tool failure, or return None when nothing reliable says what it was.

    Shaped after runtime.exceptions.budget_exceeded_from: structured signal first,
    substring matching only as a fallback, and None rather than a guess — an
    unclassified error is strictly better than a wrong label a consumer branches on.
    """
    for link in _chain(exc):
        from_exception = _class_from_exception(link)
        if from_exception is not None:
            return from_exception

    text = str(exc).lower()
    if any(phrase in text for phrase in _POLICY_PHRASES):
        return ToolErrorClass.POLICY
    if any(phrase in text for phrase in _INFRASTRUCTURE_PHRASES):
        return ToolErrorClass.INFRASTRUCTURE
    return None


_QUOTA_EXHAUSTED_NAMES = frozenset({
    "RateLimitExceededException", "TooManyRequests", "RateLimitError",
})


def quota_exhausted(exc: BaseException) -> bool:
    """Whether a source refused because its request quota is spent.

    Deliberately narrower than ToolErrorClass.INFRASTRUCTURE, which also covers timeouts
    and 5xx: those affect one item and the caller should carry on, while a spent quota
    will refuse every remaining item.
    """
    for link in _chain(exc):
        if {cls.__name__ for cls in type(link).__mro__} & _QUOTA_EXHAUSTED_NAMES:
            return True
        status = _status_of(link)
        if status == 429:
            return True
        if status == 403:
            headers = {str(k).lower(): v for k, v in (_attr(link, "headers") or {}).items()}
            if str(headers.get("x-ratelimit-remaining")) == "0":
                return True
    return False


def retriable_for(error_class: Optional[ToolErrorClass]) -> bool:
    """Whether retrying identical input could ever succeed — not whether to retry now.
    Nothing in the SDK acts on this; it is published for consumers outside the epic."""
    return error_class is ToolErrorClass.INFRASTRUCTURE


# Kept identical to provider_worker/utils/failure_signals.py's PROVIDER_CATEGORY_CLASSES
# (see the shared-vocabulary test) — one vocabulary, no cross-plugin import.
_PROVIDER_CATEGORY_CLASSES = {
    "timeout": ToolErrorClass.INFRASTRUCTURE,
    "timeout_error": ToolErrorClass.INFRASTRUCTURE,
    "service_busy": ToolErrorClass.INFRASTRUCTURE,
    "rate_limit": ToolErrorClass.INFRASTRUCTURE,
    "out_of_memory": ToolErrorClass.INFRASTRUCTURE,
    "killed": ToolErrorClass.INFRASTRUCTURE,
    "terminated": ToolErrorClass.INFRASTRUCTURE,
    "deadline_exceeded": ToolErrorClass.INFRASTRUCTURE,
    "backoff_limit_exceeded": ToolErrorClass.INFRASTRUCTURE,
    "scheduling_failed": ToolErrorClass.INFRASTRUCTURE,
    "platform_upload_failed": ToolErrorClass.INFRASTRUCTURE,
    "artifact_error": ToolErrorClass.INFRASTRUCTURE,
    "invalid_input": ToolErrorClass.INPUT,
    "input_error": ToolErrorClass.INPUT,
    "resource_not_found": ToolErrorClass.INPUT,
    "branch_not_found": ToolErrorClass.INPUT,
    "repository_not_found": ToolErrorClass.INPUT,
    "empty_repository": ToolErrorClass.INPUT,
    "runtime_error": ToolErrorClass.TOOL_INTERNAL,
    "training_failed": ToolErrorClass.TOOL_INTERNAL,
    "inference_failed": ToolErrorClass.TOOL_INTERNAL,
    "indexing_failed": ToolErrorClass.TOOL_INTERNAL,
    "authentication_error": ToolErrorClass.POLICY,
}


def classify_provider_error_category(category: Optional[str]) -> Optional[ToolErrorClass]:
    """Map a provider's raw `error_category` string to a `ToolErrorClass`, or None.

    Same contract as `classify_tool_error`: unmapped or absent categories return
    None rather than a guess.
    """
    if category is None:
        return None
    return _PROVIDER_CATEGORY_CLASSES.get(category)

