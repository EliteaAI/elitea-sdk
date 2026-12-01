"""
Reusable retry utilities using tenacity library.

This module provides standardized retry logic for different error types:
- Server errors (5xx, 429 rate limits)
- Volume/network errors (timeouts, connection issues)
- LLM errors (transient API failures)

Usage:
    from elitea_sdk.tools.utils.retry import (
        is_server_error_retriable,
        is_volume_error_retriable,
        is_llm_error_retriable,
        retry_on_server_error,
        retry_on_llm_error,
    )

    @retry_on_server_error(max_attempts=3)
    def my_api_call():
        ...
"""
import logging
from typing import Tuple

from sqlalchemy.exc import DataError, DBAPIError, IntegrityError, OperationalError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_chain,
    wait_fixed,
    retry_if_exception,
    before_sleep_log,
)

logger = logging.getLogger(__name__)

_DETERMINISTIC_DB_ERRORS = (DataError, IntegrityError)


def _is_deterministic_db_error(exception: BaseException) -> bool:
    return isinstance(exception, _DETERMINISTIC_DB_ERRORS)


def _is_recycled_db_connection(exception: BaseException) -> bool:
    return isinstance(exception, DBAPIError) and exception.connection_invalidated


# Prepared-plan failures behind a transaction-pooling PgBouncer. psycopg3 auto-prepares
# at prepare_threshold=5 and the SDK passes no connect_args, so a parameterised statement
# gets server-prepared and can collide. All three recover on retry, but they land on
# classes that LOOK deterministic — 42P05/26000 on ProgrammingError, 0A000 on
# NotSupportedError — so classify on SQLSTATE, never on the exception class.
_TRANSIENT_SQLSTATES = ("42P05", "26000", "0A000")


def _sqlstate(exception: BaseException):
    orig = getattr(exception, "orig", None)
    return getattr(orig, "sqlstate", None) or getattr(
        getattr(orig, "diag", None), "sqlstate", None
    )


def is_transient_db_error(exception: BaseException) -> bool:
    """Retriable failures of a small, self-contained SQL write.

    Deliberately does NOT fall back to substring matching the way
    ``is_server_error_retriable`` does: a rendered statement carries its bound
    parameters, and an index_meta patch legitimately contains values like
    ``"indexed": 500``, which that matcher would read as a retriable 5xx. The
    SQLSTATE tail below is what replaces that fallback — explicit codes, so a new
    transient class has to be added deliberately rather than matched by accident.
    """
    if _is_deterministic_db_error(exception):
        return False
    if isinstance(exception, OperationalError) or _is_recycled_db_connection(exception):
        return True
    return _sqlstate(exception) in _TRANSIENT_SQLSTATES


def _marked_final_by_server(exception: BaseException) -> bool:
    """True when the failed response says the server already retried on its side and the result is final."""
    headers = getattr(getattr(exception, "response", None), "headers", None)
    return headers is not None and headers.get("x-should-retry") == "false"


def is_server_error_retriable(exception: BaseException) -> bool:
    """
    Check if exception is a retriable server error (5xx, 429).

    Handles:
    - httpx.RemoteProtocolError: Connection closed prematurely
    - httpx.HTTPStatusError: HTTP errors with 5xx/429 status
    - openai.APIStatusError: OpenAI API errors with 5xx/429 status
    - openai.APIConnectionError: Connection issues
    - sqlalchemy DBAPIError with a recycled connection: retriable
    - sqlalchemy DataError/IntegrityError: not retriable
    - String-based detection for wrapped exceptions

    Args:
        exception: The exception to check

    Returns:
        True if the error is retriable, False otherwise
    """
    if _marked_final_by_server(exception):
        return False

    try:
        import httpx
        if isinstance(exception, httpx.RemoteProtocolError):
            return True
        if isinstance(exception, httpx.HTTPStatusError):
            status = exception.response.status_code
            return 500 <= status < 600 or status == 429
    except ImportError:
        pass

    try:
        import openai
        if isinstance(exception, openai.APIConnectionError):
            return True
        if isinstance(exception, openai.APIStatusError):
            return 500 <= exception.status_code < 600 or exception.status_code == 429
    except ImportError:
        pass

    if _is_recycled_db_connection(exception):
        return True
    if _is_deterministic_db_error(exception):
        return False

    error_str = str(exception).lower()
    if any(f"{code}" in str(exception) for code in [429, 500, 502, 503, 504]):
        return True
    if "rate limit" in error_str or "too many requests" in error_str:
        return True
    if "internal" in error_str and "error" in error_str:
        return True
    if "service unavailable" in error_str:
        return True
    if "gateway" in error_str and ("timeout" in error_str or "bad" in error_str):
        return True

    return False


def is_volume_error_retriable(exception: BaseException) -> bool:
    """
    Check if error is volume/timeout/network related.

    These errors indicate the request was too large, took too long,
    or failed due to network issues. Used by bisection strategy to
    split large requests into smaller chunks.

    Args:
        exception: The exception to check

    Returns:
        True if the error is volume/network related, False otherwise
    """
    error_str = str(exception).lower()

    volume_patterns = ["timeout", "too large", "request entity too large", "payload too large"]
    if any(p in error_str for p in volume_patterns):
        return True

    network_patterns = [
        "response ended prematurely",
        "chunkedencodingerror",
        "connection reset",
        "connection aborted",
        "connection refused",
        "broken pipe",
        "protocol error",
        "incomplete read",
        "remote disconnected",
    ]
    if any(p in error_str for p in network_patterns):
        return True

    if "400" in str(exception) and ("size" in error_str or "large" in error_str):
        return True
    if "400" in str(exception):
        return True

    return False


def is_llm_error_retriable(exception: BaseException) -> bool:
    """
    Check if LLM error is retriable (5xx, 429, timeout).

    Args:
        exception: The exception to check

    Returns:
        True if the LLM error is retriable, False otherwise
    """
    if _marked_final_by_server(exception):
        return False

    error_str = str(exception).lower()

    if any(f"{code}" in str(exception) for code in [429, 500, 502, 503, 504]):
        return True
    if "internalservererror" in error_str:
        return True
    if "rate limit" in error_str or "too many requests" in error_str:
        return True
    if "timeout" in error_str or "timed out" in error_str:
        return True

    return False


def retry_on_server_error(
    max_attempts: int = 4,
    wait_seconds: Tuple[int, ...] = (1, 4, 10, 30),
    log: logging.Logger = None,
):
    """
    Decorator factory for retrying on server errors (5xx, 429).

    Args:
        max_attempts: Maximum number of attempts (including first try)
        wait_seconds: Tuple of wait times between retries
        log: Logger for retry messages (defaults to module logger)

    Returns:
        A tenacity retry decorator

    Usage:
        @retry_on_server_error(max_attempts=3)
        def my_api_call():
            ...
    """
    _log = log or logger
    wait_times = wait_seconds[: max_attempts - 1] if wait_seconds else (1,)
    return retry(
        retry=retry_if_exception(is_server_error_retriable),
        stop=stop_after_attempt(max_attempts),
        wait=wait_chain(*[wait_fixed(s) for s in wait_times]),
        before_sleep=before_sleep_log(_log, logging.WARNING),
        reraise=True,
    )


def retry_on_llm_error(
    max_attempts: int = 3,
    wait_seconds: Tuple[int, ...] = (1, 4, 10, 30),
    log: logging.Logger = None,
):
    """
    Decorator factory for retrying LLM calls on transient errors.

    Args:
        max_attempts: Maximum number of attempts (including first try)
        wait_seconds: Tuple of wait times between retries
        log: Logger for retry messages (defaults to module logger)

    Returns:
        A tenacity retry decorator

    Usage:
        @retry_on_llm_error(max_attempts=3)
        def my_llm_call():
            ...
    """
    _log = log or logger
    wait_times = wait_seconds[: max_attempts - 1] if wait_seconds else (1,)
    return retry(
        retry=retry_if_exception(is_llm_error_retriable),
        stop=stop_after_attempt(max_attempts),
        wait=wait_chain(*[wait_fixed(s) for s in wait_times]),
        before_sleep=before_sleep_log(_log, logging.WARNING),
        reraise=True,
    )


def retry_on_volume_error(
    max_attempts: int = 3,
    wait_seconds: Tuple[int, ...] = (1, 4, 10, 30),
    log: logging.Logger = None,
):
    """
    Decorator factory for retrying on volume/network errors.

    Args:
        max_attempts: Maximum number of attempts (including first try)
        wait_seconds: Tuple of wait times between retries
        log: Logger for retry messages (defaults to module logger)

    Returns:
        A tenacity retry decorator
    """
    _log = log or logger
    wait_times = wait_seconds[: max_attempts - 1] if wait_seconds else (1,)
    return retry(
        retry=retry_if_exception(is_volume_error_retriable),
        stop=stop_after_attempt(max_attempts),
        wait=wait_chain(*[wait_fixed(s) for s in wait_times]),
        before_sleep=before_sleep_log(_log, logging.WARNING),
        reraise=True,
    )
