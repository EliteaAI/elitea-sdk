from langchain_core.tools import ToolException


class ToolkitConfigurationError(Exception):
    """Raised when toolkit configuration validation fails.

    Attributes:
        user_message: Human-friendly error message for UI display.
    """

    def __init__(self, user_message: str, cause: Exception):
        self.user_message = user_message
        super().__init__(str(cause))


class CredentialRejected(ToolException):
    """Raised by a toolkit whose service refuses its credential without an HTTP 401, so a run can tell a dead key."""
