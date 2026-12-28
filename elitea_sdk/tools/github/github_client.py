from __future__ import annotations
import logging
import json
import re
import fnmatch
import threading
import zipfile
from io import BytesIO
from datetime import datetime, timezone
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Union

import requests
import tiktoken

logger = logging.getLogger(__name__)

from pydantic import BaseModel, Field, create_model, model_validator

from github import Auth, Github, GithubIntegration, GithubRetry, Repository
from github.GithubException import GithubException, RateLimitExceededException
from github.PaginatedList import PaginatedListBase
from github.Requester import Requester
from urllib3.exceptions import MaxRetryError
from github.Consts import DEFAULT_BASE_URL
from langchain_core.tools import ToolException

from ...runtime.tool_outcome import quota_exhausted
from ...runtime.utils.auth_refresh import platform_token_fetcher, renewed

from ..elitea_base import (
    extend_with_file_operations,
    BaseCodeToolApiWrapper,
    EditFileInput,
    GrepFileInput,
    ReadMultipleFilesInput,
)
from ..utils.serialization import serialize_tool_result
from ..utils.tool_groups import tool_group, with_tool_groups
from ..utils import normalize_pem_key
from ..utils.text_operations import apply_line_slice
from ..utils.file_metadata import guard_text_read, capped_read_multiple_files
from ...runtime.utils.trace_limits import estimate_chars, resolve_tool_result_limit

from .schemas import (
    GitHubAuthConfig,
    GitHubRepoConfig,
    RepoOnlyInput,
    ListBranchesInput,
    ListPullRequestsInput,
    BranchName,
    CreateBranchName,
    DeleteBranchName,
    DirectoryPath,
    ReadFile,
    UpdateFile,
    CreateFile,
    DeleteFile,
    GetIssue,
    GetPR,
    CreatePR,
    CommentOnIssue,
    SearchIssues,
    CreateIssue,
    UpdateIssue,
    GetCommits,
    GetCommitChanges,
    GetCommitsDiff,
    ApplyGitPatch,
    ApplyGitPatchFromArtifact,
    TriggerWorkflow,
    GetWorkflowStatus,
    GetWorkflowRuns,
    GetWorkflowLogs,
    GenericGithubAPICall,
    GetMe,
    SearchCode,
    REPO_NAME_DESCRIPTION,
)

# Import prompts for tools
from .tool_prompts import (
    CREATE_FILE_PROMPT,
    CREATE_ISSUE_PROMPT,
    UPDATE_ISSUE_PROMPT,
    DELETE_BRANCH_PROMPT,
    GET_ISSUE_PROMPT,
)

from langchain_community.tools.github.prompt import (
    DELETE_FILE_PROMPT,
    OVERVIEW_EXISTING_FILES_IN_MAIN,
    LIST_BRANCHES_IN_REPO_PROMPT,
    SET_ACTIVE_BRANCH_PROMPT,
    CREATE_BRANCH_PROMPT,
    GET_FILES_FROM_DIRECTORY_PROMPT,
    SEARCH_ISSUES_AND_PRS_PROMPT,
    READ_FILE_PROMPT,
    GET_ISSUES_PROMPT,
    COMMENT_ON_ISSUE_PROMPT,
    LIST_PRS_PROMPT,
    GET_PR_PROMPT,
    LIST_PULL_REQUEST_FILES,
    CREATE_PULL_REQUEST_PROMPT
)

from ..utils.tool_prompts import EDIT_FILE_DESCRIPTION

GITHUB_DOCUMENTED_GET_LIMIT_PER_SECOND = 15
GITHUB_INDEXER_REQUESTS_PER_SECOND = 10
GITHUB_SECONDS_BETWEEN_REQUESTS = 1 / GITHUB_INDEXER_REQUESTS_PER_SECOND
# PyGithub's default retry sleeps until a primary rate limit resets — 2140s measured on an
# anonymous credential — so the outage never becomes an exception anything can classify.
GITHUB_MAX_RATE_LIMIT_SLEEP_SECONDS = 60.0


def _means_ref_is_absent(error) -> bool:
    """A 403 or 401 here is about the request, not the ref; blaming the ref hides it."""
    return getattr(error, "status", None) == 404
GITHUB_DEFAULT_PAGE_SIZE = 30
GITHUB_ISSUE_COMMENTS_LIMIT = GITHUB_DEFAULT_PAGE_SIZE
GENERIC_CALL_LIST_LIMIT = GITHUB_DEFAULT_PAGE_SIZE
# The dispatch endpoint returns 204 with no body; the run it starts shows up a few seconds later.
DISPATCHED_RUN_LOOKUP_ATTEMPTS = 5
DISPATCHED_RUN_LOOKUP_INTERVAL_SECONDS = 2.0
INVALID_RUN_ID_MESSAGE = (
    "run_id must be a numeric workflow run ID (e.g. 43029359437). "
    "Use get_workflow_runs to find run IDs."
)
RUN_NOT_FOUND_HINT = (
    "Check that run_id is a workflow run ID, not a workflow ID. "
    "Use get_workflow_runs to find run IDs."
)


def _parse_run_id(run_id) -> Optional[int]:
    """The numeric run ID, or None when the model passed something else (a name, a URL)."""
    try:
        return int(str(run_id).strip())
    except (TypeError, ValueError):
        return None


def _workflow_run_error(action: str, error: Exception) -> str:
    message = f"An error occurred while {action}: {error}"
    if getattr(error, "status", None) == 404:
        message = f"{message}. {RUN_NOT_FOUND_HINT}"
    return message


def _generic_call_result(response):
    """JSON-friendly data of what a PyGithub method returned.

    Lists are capped; their items' data is the one already fetched, because `raw_data`
    on a lazily-listed object refetches it — one request per item.
    """
    if isinstance(response, (PaginatedListBase, list, tuple)):
        items = []
        truncated = False
        for item in response:
            if len(items) >= GENERIC_CALL_LIST_LIMIT:
                truncated = True
                break
            items.append(getattr(item, "_rawData", item))
        return {"items": items, "count": len(items), "truncated": truncated}
    if hasattr(response, "raw_data"):
        return response.raw_data
    if response is None or isinstance(response, (str, int, float, bool, dict)):
        return response
    return str(response)
GITHUB_TOOLKIT_TYPE = 'github'
GITHUB_ISSUE_COMMENTS_NOTE_RESERVE = 512

_ACTIVE_BRANCHES_LOCK = threading.Lock()
FOREIGN_REPO_CACHE_SIZE = 32
_EMPTY_REPO_PLACEHOLDERS = frozenset({"null", "none", "nil", "undefined", "n/a"})
NO_REPOSITORY_MESSAGE = (
    "No repository specified: pass repo_name='owner/repo', "
    "or configure a repository on the toolkit."
)


class BoundedGithubRetry(GithubRetry):
    """Retries transient failures, but refuses to sleep out a long rate-limit reset.

    PyGithub announces its intended wait by replacing get_backoff_time on the retry it
    returns, which is why that is what gets inspected. The bound is on the WAIT rather than
    the retry count, so a brief secondary-rate pause still retries normally.
    """

    max_rate_limit_sleep_seconds = GITHUB_MAX_RATE_LIMIT_SLEEP_SECONDS

    @classmethod
    def for_reads_only(cls, **kwargs):
        """Retries only the methods that are safe to repeat.

        PyGithub's allowed_methods includes POST. A GitHub App client previously had
        retry=None and retried nothing, so inheriting that would newly let a 502 on
        create_issue or a PR comment produce duplicates.
        """
        return cls(allowed_methods=frozenset({"GET", "HEAD", "OPTIONS", "TRACE"}), **kwargs)

    @staticmethod
    def _intended_wait(retry, response) -> float:
        """How long urllib3 is about to sleep, from whichever source wins.

        A Retry-After header is honoured instead of the backoff, and leaves
        get_backoff_time at 0 — so reading only that misses every secondary rate limit.
        """
        waits = []
        for read in (lambda: retry.get_backoff_time(),
                     lambda: retry.get_retry_after(response)
                     if getattr(retry, "respect_retry_after_header", False) else None):
            try:
                value = read()
            except Exception:  # pylint: disable=W0703
                continue
            if isinstance(value, (int, float)):
                waits.append(float(value))
        return max(waits) if waits else 0.0

    def increment(self, method=None, url=None, response=None, error=None,
                  _pool=None, _stacktrace=None):
        try:
            retry = super().increment(method, url, response, error, _pool, _stacktrace)
        except MaxRetryError:
            # Retries ran out, and by now the body has been read — so this would otherwise
            # surface as an untyped 403 and classify as 'policy', asserting a credential
            # problem that waiting cannot fix. Failing here also pays the wait only once.
            if response is not None and self._is_rate_limited(response):
                raise self._long_wait_error(response, url) from None
            raise
        if response is None:
            return retry
        if not self._is_rate_limited(response):
            # A 5xx carrying Retry-After is a server asking us to wait, not a quota; capping
            # it would skip a legitimate wait and report it as a rate limit.
            return retry
        intended_wait = self._intended_wait(retry, response)
        if intended_wait <= self.max_rate_limit_sleep_seconds:
            return retry
        raise self._long_wait_error(response, url)

    def _long_wait_error(self, response, url):
        """The exception PyGithub would have raised had it judged this non-retryable.

        Built from the body where it is still readable, because a 403 is not necessarily a
        quota and a refusal must not be parked as retriable. super() reads the body only
        when Retry-After is absent, so on the other branch it survives; otherwise the
        headers are all that is left.
        """
        if "Retry-After" in (response.headers or {}):
            try:
                body = json.loads(self.get_content(response, url) or b"{}")
            except Exception:  # pylint: disable=W0703
                body = None
            if isinstance(body, dict) and body:
                return Requester.createException(response.status, response.headers, body)
        return RateLimitExceededException(
            response.status, {"message": "API rate limit exceeded"}, response.headers)

    @staticmethod
    def _is_rate_limited(response) -> bool:
        return getattr(response, "status", None) in (403, 429)


class RenewingToken(Auth.Token):
    """Sign in with GitHub (#7923): a user token the platform may swap for a fresh one after a 401."""

    def renew(self, fetch) -> bool:
        fresh = renewed(self._token, fetch)
        if fresh is None:
            return False
        self._token = fresh
        return True


# File-like bodies (requestMemoryBlobAndCheck) are spent after one send, so they are never replayed
_REPLAYABLE_CALLS = ("requestJsonAndCheck", "requestMultipartAndCheck", "requestBlobAndCheck")


SIGN_IN_AGAIN = "GitHub: your sign-in was revoked or expired. Open the credential and sign in again."


def install_github_refresh(requester, auth: RenewingToken, fetch) -> None:
    """A 401 renews the token through the platform and replays the call once; PyGithub reads auth per request."""
    if fetch is None:
        return
    for name in _REPLAYABLE_CALLS:
        original = getattr(requester, name)

        def call(*args, _original=original, **kwargs):
            try:
                return _original(*args, **kwargs)
            except GithubException as e:
                if e.status != 401:
                    raise
                if not auth.renew(fetch):
                    raise ToolException(SIGN_IN_AGAIN) from e
                return _original(*args, **kwargs)
        setattr(requester, name, call)


class GitHubClient(BaseModel):
    """Client for interacting with the GitHub REST API."""

    # get_me and apply_git_patch_from_file are intentionally unlisted while
    # prototyping, to exercise the unclassified-tool path end to end
    # Config for Pydantic model
    class Config:
        arbitrary_types_allowed = True

    # Public attributes that can be serialized/deserialized
    github_repository: Optional[str] = Field(default=None)
    active_branch: str = Field(default="")
    github_base_branch: str = Field(default="main")
    github_base_url: str = Field(default=DEFAULT_BASE_URL)

    # Using optional variables with None defaults instead of PrivateAttr
    github_api: Optional[Github] = Field(default=None, exclude=True)

    # Adding auth config and repo config as optional fields for initialization
    auth_config: Optional[GitHubAuthConfig] = Field(default=None, exclude=True)
    repo_config: Optional[GitHubRepoConfig] = Field(default=None, exclude=True)
    
    # EliteA instance
    elitea: Optional[Any] = Field(default=None, exclude=True)
    
    # Import file operation methods from BaseCodeToolApiWrapper
    _excluded_file_operations: ClassVar[set] = {'edit_file'}
    read_file_chunk = BaseCodeToolApiWrapper.read_file_chunk
    search_file = BaseCodeToolApiWrapper.search_file
    edit_file = BaseCodeToolApiWrapper.edit_file

    @property
    def github_repo_instance(self) -> Optional[Repository.Repository]:
        if not hasattr(self, "_github_repo_instance") or self._github_repo_instance is None:
            try:
                if self.github_api and self.github_repository:
                    self._github_repo_instance = self.github_api.get_repo(self.github_repository)
                else:
                    self._github_repo_instance = None
            except Exception as e:
                # Only raise when accessed, not during initialization
                raise ToolException(e)
        return self._github_repo_instance

    @model_validator(mode='before')
    def initialize_github_client(cls, values):
        """
        Validate and normalize configuration values.
        Client creation is deferred to model_post_init for registry-based sharing.

        Returns:
            The initialized values dictionary
        """
        if values.get("repo_config"):
            values["github_repository"] = values["repo_config"].github_repository
            values["active_branch"] = values["repo_config"].active_branch
            values["github_base_branch"] = values["repo_config"].github_base_branch

        # If auth_config is provided, update base URL
        if values.get("auth_config"):
            values["github_base_url"] = values["auth_config"].github_base_url or DEFAULT_BASE_URL

        return values

    def model_post_init(self, __context) -> None:
        """Initialize the GitHub client using the shared ClientRegistry."""
        # Skip client initialization if this is a schema discovery call (model_construct)
        # Use getattr for safe access since model_construct() may not set all attributes
        auth_config = getattr(self, 'auth_config', None)
        if not auth_config:
            return

        from ..client_registry import get_client_registry

        # Build auth config dict for registry lookup (used for cache key)
        auth_dict = {
            'github_base_url': self.github_base_url,
            'github_access_token': auth_config.github_access_token,
            'github_username': auth_config.github_username,
            'github_password': auth_config.github_password,
            'github_app_id': auth_config.github_app_id,
            'github_app_private_key': auth_config.github_app_private_key,
        }

        # Factory function to create GitHub client (only called if not cached)
        def create_github_client():
            auth = None
            if auth_config.github_access_token:
                token = auth_config.github_access_token
                if hasattr(token, 'get_secret_value'):
                    token = token.get_secret_value()
                auth = RenewingToken(token) if auth_config.configuration_uuid else Auth.Token(token)
            elif auth_config.github_username and auth_config.github_password:
                password = auth_config.github_password
                if hasattr(password, 'get_secret_value'):
                    password = password.get_secret_value()
                auth = Auth.Login(auth_config.github_username, password)
            elif auth_config.github_app_id and auth_config.github_app_private_key:
                private_key = auth_config.github_app_private_key
                if hasattr(private_key, 'get_secret_value'):
                    private_key = private_key.get_secret_value()
                private_key = normalize_pem_key(private_key)

                auth = Auth.AppAuth(auth_config.github_app_id, private_key)

            # Create GitHub client
            if auth is None:
                return Github(base_url=self.github_base_url,
                              seconds_between_requests=GITHUB_SECONDS_BETWEEN_REQUESTS,
                              retry=BoundedGithubRetry(total=10, raise_on_status=False))
            elif auth_config.github_app_id and auth_config.github_app_private_key:
                gi = GithubIntegration(
                    base_url=self.github_base_url, auth=auth,
                    seconds_between_requests=GITHUB_SECONDS_BETWEEN_REQUESTS,
                    retry=BoundedGithubRetry.for_reads_only(total=10, raise_on_status=False))
                installation = gi.get_installations()[0]
                return installation.get_github_for_installation()
            else:
                client = Github(base_url=self.github_base_url, auth=auth,
                                seconds_between_requests=GITHUB_SECONDS_BETWEEN_REQUESTS,
                                retry=BoundedGithubRetry(total=10, raise_on_status=False))
                if isinstance(auth, RenewingToken):
                    install_github_refresh(client._Github__requester, auth,  # pylint: disable=W0212
                                           platform_token_fetcher(self.elitea, auth_config.configuration_uuid))
                return client

        # The signed-in client binds this run's refresher, so it must not be shared across runs
        if auth_config.configuration_uuid:
            self.github_api = create_github_client()
            return

        # Get shared client from registry (or create new one)
        registry = get_client_registry()
        self.github_api = registry.get_client(
            service_type='github',
            base_url=self.github_base_url,
            auth_config=auth_dict,
            factory=create_github_client
        )

    @staticmethod
    def clean_repository_name(repo_link: str) -> str:
        """
        Clean and format a repository name from various input formats.

        Args:
            repo_link: Repository link or name in various formats

        Returns:
            Cleaned repository name in format "owner/repo"

        Raises:
            ToolException: If the repository name is invalid
        """
        match = re.match(r"^(?:https?://[^/]+/|git@[^:]+:)?([^/]+/[^/]+?)(?:\.git)?$", repo_link)
        if not match:
            raise ToolException("Repository field should be in '<owner>/<repo>' format.")
        return match.group(1)

    @staticmethod
    def _normalize_repo_name(repo_name: Optional[str]) -> Optional[str]:
        """An explicit repository, or None when the caller means "the toolkit's".

        Pipeline nodes make every argument required, so the model fills an unused
        repo_name with an empty string, quotes or a placeholder word.
        """
        if repo_name is None:
            return None
        value = str(repo_name).strip().strip("'\"").strip()
        if not value or value.lower() in _EMPTY_REPO_PLACEHOLDERS:
            return None
        return value

    def _foreign_repo_key(self, repo_name: Optional[str]) -> Optional[str]:
        """The repository a call targets when it is not the configured one, else None.

        Only the configured repository owns the configured branches; any other
        repository falls back to its own default branch.
        """
        explicit = self._normalize_repo_name(repo_name)
        if not explicit:
            return None
        name = self.clean_repository_name(explicit)
        configured = getattr(self, "github_repository", None) or ""
        if configured and name.lower() == configured.lower():
            return None
        return name

    def _resolve_repo_name(self, repo_name: Optional[str] = None) -> str:
        """Runtime repo_name, then the configured repository, then an actionable error."""
        explicit = self._normalize_repo_name(repo_name)
        if explicit:
            return self.clean_repository_name(explicit)
        if getattr(self, "github_repository", None):
            return self.github_repository
        raise ToolException(NO_REPOSITORY_MESSAGE)

    def _get_repo(self, repo_name: Optional[str] = None) -> Repository.Repository:
        """The repository object a call targets. Never stored on the client for foreign repos."""
        foreign = self._foreign_repo_key(repo_name)
        if foreign:
            if not self.github_api:
                raise ToolException("GitHub client is not initialized.")
            # Cached per repository: an index run reads every file of it, and refetching
            # the repository for each read would double the request count.
            key = foreign.lower()
            with _ACTIVE_BRANCHES_LOCK:
                cache = getattr(self, "_foreign_repos", None)
                if cache is None:
                    cache = {}
                    self._foreign_repos = cache
                repo = cache.get(key)
            if repo is None:
                repo = self.github_api.get_repo(foreign)
                with _ACTIVE_BRANCHES_LOCK:
                    if len(cache) >= FOREIGN_REPO_CACHE_SIZE:
                        cache.pop(next(iter(cache)))
                    cache[key] = repo
            return repo
        repo = self.github_repo_instance
        if repo is None:
            raise ToolException(NO_REPOSITORY_MESSAGE)
        return repo

    def _foreign_active_branches(self) -> Dict[str, str]:
        with _ACTIVE_BRANCHES_LOCK:
            branches = getattr(self, "_active_branches_by_repo", None)
            if branches is None:
                branches = {}
                self._active_branches_by_repo = branches
            return branches

    def _active_branch_for(self, repo_name: Optional[str] = None, repo=None) -> str:
        """The working branch of the targeted repository."""
        foreign = self._foreign_repo_key(repo_name)
        if not foreign:
            return self.active_branch or self.github_base_branch
        recorded = self._foreign_active_branches().get(foreign.lower())
        if recorded:
            return recorded
        return (repo or self._get_repo(repo_name)).default_branch

    def _base_branch_for(self, repo_name: Optional[str] = None, repo=None) -> str:
        """The protected base branch of the targeted repository."""
        if not self._foreign_repo_key(repo_name):
            return self.github_base_branch
        return (repo or self._get_repo(repo_name)).default_branch

    def _record_active_branch(self, branch_name: str, repo_name: Optional[str] = None) -> None:
        foreign = self._foreign_repo_key(repo_name)
        if foreign:
            self._foreign_active_branches()[foreign.lower()] = branch_name
        else:
            self.active_branch = branch_name

    def _get_files(self, directory_path: str, ref: str, repo_name: Optional[str] = None) -> List[str]:
        """
        Get all files in a directory recursively using Git Trees API.

        Args:
            directory_path: Path to the directory (empty string for root)
            ref: Branch or commit reference
            repo_name: Optional repository name to override default

        Returns:
            List of file paths
        """
        return list(self._get_files_with_identity(directory_path, ref, repo_name))

    def _get_files_with_identity(self, directory_path: str, ref: str,
                                 repo_name: Optional[str] = None) -> Dict[str, str]:
        """
        Map every file in a directory to its git blob SHA using one Git Trees API call.

        Args:
            directory_path: Path to the directory (empty string for root)
            ref: Branch or commit reference
            repo_name: Optional repository name to override default

        Returns:
            Dict of file path to git blob SHA
        """
        from github import GithubException

        try:
            repo = self._get_repo(repo_name)

            # Get the commit SHA for the ref (branch/tag name)
            try:
                # Try as branch first
                branch = repo.get_branch(ref)
                tree_sha = branch.commit.commit.tree.sha
            except GithubException:
                # Fall back to treating ref as a commit SHA or tag
                try:
                    commit = repo.get_commit(ref)
                    tree_sha = commit.commit.tree.sha
                except GithubException as e:
                    if not _means_ref_is_absent(e):
                        raise
                    raise ToolException(f"Could not resolve ref '{ref}'") from e

            # Fetch entire tree recursively in ONE API call
            # This returns up to 100,000 entries - sufficient for most repos
            tree = repo.get_git_tree(tree_sha, recursive=True)

            # Normalize directory path for filtering
            dir_prefix = directory_path.strip("/") + "/" if directory_path.strip("/") else ""

            # Filter to files only (blob = file, tree = directory)
            files = {}
            for item in tree.tree:
                if item.type == "blob":
                    # If directory_path specified, filter by prefix
                    if dir_prefix:
                        if item.path.startswith(dir_prefix):
                            files[item.path] = item.sha
                    else:
                        files[item.path] = item.sha

            # Check if tree was truncated (>100k files)
            # Use getattr for compatibility with different PyGithub versions
            if getattr(tree, 'truncated', False):
                logger.warning(
                    f"[GitHubClient] Tree was truncated for {repo.full_name}. "
                    f"Returned {len(files)} files but repo may have more."
                )

            return files

        except ToolException:
            raise
        except Exception as e:
            # `from e` is load-bearing: classify_tool_error walks __cause__ to reach the
            # provider's type and status, which is what tells a rate limit from a refusal.
            raise ToolException(f"Could not list the repository files: {e}") from e

    @tool_group('read')
    def get_files_from_directory(self, directory_path: str, repo_name: Optional[str] = None) -> str:
        """
        Recursively fetches files from a directory in the repo.

        Parameters:
            directory_path (str): Path to the directory
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: List of file paths, or an error message.
        """
        branch = self._active_branch_for(repo_name)
        return self._get_files(directory_path, branch, repo_name)

    @tool_group('read')
    def get_issue(self, issue_number: int, comments_offset: Optional[int] = 0,
                  repo_name: Optional[str] = None) -> Union[Dict[str, Any], str]:
        """
        Fetches information about a specific issue, including its comment thread.

        Parameters:
            issue_number (int): Number of the issue to fetch
            comments_offset (Optional[int]): How many comments to skip before the
                returned window, for reading past the first page of a long thread
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            dict: number, title, body, state, url, created_at, updated_at, labels and
                assignees, plus comments (each with body, user, created_at and url) and
                comments_total. comments_note appears whenever comments beyond this
                window remain, naming the offset that reaches the next ones and, when it
                lies further on, the offset that reaches the end of the thread.
                comments_error appears when the comments themselves could not be read.
                Returns an error string on failure.
        """
        try:
            repo = self._get_repo(repo_name)
            issue = repo.get_issue(int(issue_number))
            issue_data = {
                "number": issue.number,
                "title": issue.title,
                "body": issue.body,
                "state": issue.state,
                "url": issue.html_url,
                "created_at": issue.created_at.isoformat(),
                "updated_at": issue.updated_at.isoformat(),
                "labels": [label.name for label in issue.labels],
                "assignees": [assignee.login for assignee in issue.assignees]
            }

            comments_total = issue.comments
            issue_data["comments_total"] = comments_total
            try:
                window_start = max(0, int(comments_offset or 0))
            except (TypeError, ValueError):
                return (f"comments_offset must be a whole number of comments to skip, "
                        f"got {comments_offset!r}")
            budget = (resolve_tool_result_limit(GITHUB_TOOLKIT_TYPE)
                      - estimate_chars(issue_data)
                      - GITHUB_ISSUE_COMMENTS_NOTE_RESERVE)
            comments, oversized_url, thread_ended = [], None, False
            if budget > 0:
                try:
                    comments, oversized_url, thread_ended = self._read_comment_window(
                        issue, window_start, budget)
                except Exception as e:
                    logger.warning("Failed to read comments for issue %s: %s", issue.number, e)
                    issue_data["comments_error"] = str(e)

            issue_data["comments"] = comments
            window_end = window_start + len(comments)
            more_by_count = window_end < comments_total
            if budget <= 0:
                if comments_total > 0:
                    issue_data["comments_note"] = (
                        f"None of this issue's {comments_total} comments were read: its own "
                        f"description fills the result size limit, so no offset will return "
                        f"any. Read them on the issue page instead."
                    )
            elif comments and (more_by_count or not thread_ended):
                counted = f"{comments_total}" if more_by_count else f"at least {window_end}"
                note = (
                    f"Showing comments {window_start + 1}-{window_end} of {counted}. "
                    f"For the next ones call get_issue with comments_offset={window_end}."
                )
                tail_start = comments_total - len(comments)
                if tail_start > window_end:
                    note += f" Nearer the end of the thread, use comments_offset={tail_start}."
                issue_data["comments_note"] = note
            elif oversized_url:
                issue_data["comments_note"] = (
                    f"Comment {window_start + 1} is too large to return with this issue; read "
                    f"it at {oversized_url}. Call get_issue with "
                    f"comments_offset={window_start + 1} for the comments after it."
                )
            elif not comments and "comments_error" not in issue_data and comments_total > 0:
                issue_data["comments_note"] = (
                    f"No comments returned at the offset requested ({window_start}); the issue "
                    f"reports {comments_total}. Retry below {comments_total}."
                )
            return issue_data
        except Exception as e:
            raise ToolException(f"Failed to get issue: {str(e)}") from e

    def _read_comment_window(self, issue, window_start: int,
                             budget: int) -> Tuple[List[Dict[str, Any]], Optional[str], bool]:
        """Project the comments at window_start, stopping once they fill the budget.

        Returns the window, the url of a first comment too large to carry at all, and whether
        the thread ended inside the fetched page.
        """
        comments: List[Dict[str, Any]] = []
        spent = 0
        fetched, ended = self._fetch_comment_window(issue, window_start)
        for comment in fetched:
            projected = {
                "body": comment.body,
                "user": comment.user.login if comment.user else None,
                "created_at": comment.created_at.isoformat() if comment.created_at else None,
                "url": comment.html_url,
            }
            cost = estimate_chars(projected)
            if comments and spent + cost > budget:
                return comments, None, False
            if not comments and cost > budget:
                shortened = self._shorten_comment_body(projected, budget)
                if shortened is None:
                    return comments, projected["url"], False
                projected["body"] = shortened
                return comments + [projected], None, False
            comments.append(projected)
            spent += cost
        return comments, None, ended

    @staticmethod
    def _shorten_comment_body(projected: Dict[str, Any], budget: int) -> Optional[str]:
        """Cut a lone over-budget comment to fit, or None when a cut cannot help."""
        body = projected["body"] or ""
        marker = f"\n\n[truncated: {len(body)} chars, full text at {projected['url']}]"
        room = budget - estimate_chars({**projected, "body": marker})
        if room <= 0:
            return None
        return body[:room] + marker

    @staticmethod
    def _fetch_comment_window(issue, window_start: int) -> Tuple[List[Any], bool]:
        """Return the comments at window_start, plus whether the thread ended inside them.

        The second value is read off page shape rather than the issue's comment count, which
        is a separate API read and goes stale the moment anyone comments.
        """
        page_index, offset_in_page = divmod(window_start, GITHUB_DEFAULT_PAGE_SIZE)
        paginated = issue.get_comments()
        page = paginated.get_page(page_index)
        window = page[offset_in_page:]
        ended = len(page) < GITHUB_DEFAULT_PAGE_SIZE
        if offset_in_page and not ended:
            shortfall = GITHUB_ISSUE_COMMENTS_LIMIT - len(window)
            next_page = paginated.get_page(page_index + 1)
            window = window + next_page[:shortfall]
            ended = len(next_page) <= shortfall
        return window, ended

    @tool_group('read')
    def list_files_in_main_branch(self, repo_name: Optional[str] = None) -> str:
        """
        Fetches all files in the main branch of the repo.

        Parameters:
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: A plaintext report containing the paths and names of the files.
        """
        branch = self._base_branch_for(repo_name)
        return self._get_files("", branch, repo_name)

    @tool_group('read')
    def list_files_in_bot_branch(self, repo_name: Optional[str] = None) -> str:
        """
        Fetches all files in the current working branch.

        Parameters:
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: A plaintext report containing the paths and names of the files.
        """
        branch = self._active_branch_for(repo_name)
        return self._get_files("", branch, repo_name)

    @tool_group('read')
    def get_commits(
            self,
            sha: Optional[str] = None,
            path: Optional[str] = None,
            since: Optional[str] = None,
            until: Optional[str] = None,
            author: Optional[str] = None,
            repo_name: Optional[str] = None,
            max_count: Optional[int] = 30,
    ) -> str:
        """
        Retrieves a list of commits from the repository.

        Parameters:
            sha (Optional[str]): The commit SHA to start listing commits from.
            path (Optional[str]): The file path to filter commits by.
            since (Optional[str]): Only commits after this date (ISO format) will be returned.
            until (Optional[str]): Only commits before this date (ISO format) will be returned.
            author (Optional[str]): The author of the commits.
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'.
            max_count (Optional[int]): Maximum number of commits to return (default: 30).

        Returns:
            str: A list of commit data or an error message.
        """
        try:
            # Prepare the parameters for the API call
            params = {
                "sha": sha,
                "path": path,
                "since": datetime.fromisoformat(since) if since else None,
                "until": datetime.fromisoformat(until) if until else None,
                "author": author if isinstance(author, str) else None,
            }
            # Remove None values from the parameters
            params = {key: value for key, value in params.items() if value}

            # Call the GitHub API to get commits
            repo = self._get_repo(repo_name)
            commits = repo.get_commits(**params)

            # Convert the commits to a list of dictionaries for easier processing
            # Limit the number of commits based on max_count
            commit_list = []
            count = 0
            for commit in commits:
                if count >= max_count:
                    break
                commit_list.append({
                    "sha": commit.sha,
                    "author": commit.commit.author.name,
                    "date": commit.commit.author.date.isoformat(),
                    "message": commit.commit.message,
                    "url": commit.html_url,
                })
                count += 1

            return commit_list

        except Exception as e:
            raise ToolException(f"Unable to retrieve commits due to error: {str(e)}") from e

    @tool_group('read')
    def get_commit_changes(self, sha: str, repo_name: Optional[str] = None) -> str:
        """
        Retrieves the files changed in a specific commit.

        Parameters:
            sha (str): The commit SHA to get changed files for.
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'.

        Returns:
            str: A list of changed files with their status and changes or an error message.
        """
        try:
            # Get the repository
            repo = self._get_repo(repo_name)
            
            # Get the specific commit
            commit = repo.get_commit(sha)
            
            # Extract changed files information
            changed_files = []
            for file in commit.files:
                file_info = {
                    "filename": file.filename,
                    "status": file.status,  # added, modified, removed, renamed
                    "additions": file.additions,
                    "deletions": file.deletions,
                    "changes": file.changes,
                    "patch": file.patch if hasattr(file, 'patch') and file.patch else None,
                    "blob_url": file.blob_url if hasattr(file, 'blob_url') else None,
                    "raw_url": file.raw_url if hasattr(file, 'raw_url') else None
                }
                
                # Add previous filename for renamed files
                if file.status == "renamed" and hasattr(file, 'previous_filename'):
                    file_info["previous_filename"] = file.previous_filename
                    
                changed_files.append(file_info)
            
            result = {
                "commit_sha": commit.sha,
                "commit_message": commit.commit.message,
                "author": commit.commit.author.name,
                "date": commit.commit.author.date.isoformat(),
                "total_files_changed": len(changed_files),
                "total_additions": sum(f["additions"] for f in changed_files),
                "total_deletions": sum(f["deletions"] for f in changed_files),
                "files": changed_files
            }
            
            return result

        except Exception as e:
            raise ToolException(f"Unable to retrieve commit changes due to error: {str(e)}") from e
        
    @tool_group('read')
    def get_commits_diff(self, base_sha: str, head_sha: str, repo_name: Optional[str] = None) -> str:
        """
        Retrieves the diff between two commits.

        Parameters:
            base_sha (str): The base commit SHA to compare from.
            head_sha (str): The head commit SHA to compare to.
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'.

        Returns:
            str: A detailed diff comparison between the two commits or an error message.
        """
        def safe_author_info(commit_obj):
            """Safely extract author info from a commit object, handling None values."""
            author = commit_obj.commit.author
            if author:
                return {
                    "name": author.name or "Unknown",
                    "date": author.date.isoformat() if author.date else None
                }
            # Fallback to GitHub user info if git author is not available
            elif commit_obj.author:
                return {
                    "name": commit_obj.author.login,
                    "date": None
                }
            return {"name": "Unknown", "date": None}

        try:
            # Get the repository
            repo = self._get_repo(repo_name)

            # Get the comparison between the two commits
            comparison = repo.compare(base_sha, head_sha)

            # Get head commit - the GitHub Compare API doesn't return head_commit,
            # so we get it from the commits list or fetch it directly
            if comparison.commits:
                head_commit_obj = comparison.commits[-1]
            else:
                # For identical commits or edge cases, fetch head commit directly
                head_commit_obj = repo.get_commit(head_sha)

            base_author = safe_author_info(comparison.base_commit)
            head_author = safe_author_info(head_commit_obj)

            # Extract comparison information
            diff_info = {
                "base_commit": {
                    "sha": comparison.base_commit.sha,
                    "message": comparison.base_commit.commit.message,
                    "author": base_author["name"],
                    "date": base_author["date"]
                },
                "head_commit": {
                    "sha": head_commit_obj.sha,
                    "message": head_commit_obj.commit.message,
                    "author": head_author["name"],
                    "date": head_author["date"]
                },
                "status": comparison.status,  # ahead, behind, identical, or diverged
                "ahead_by": comparison.ahead_by,
                "behind_by": comparison.behind_by,
                "total_commits": comparison.total_commits,
                "commits": [],
                "files": []
            }

            # Get commits in the comparison
            for commit in comparison.commits:
                author_info = safe_author_info(commit)
                commit_info = {
                    "sha": commit.sha,
                    "message": commit.commit.message,
                    "author": author_info["name"],
                    "date": author_info["date"],
                    "url": commit.html_url
                }
                diff_info["commits"].append(commit_info)
            
            # Get changed files information
            for file in comparison.files:
                file_info = {
                    "filename": file.filename,
                    "status": file.status,  # added, modified, removed, renamed
                    "additions": file.additions,
                    "deletions": file.deletions,
                    "changes": file.changes,
                    "patch": file.patch if hasattr(file, 'patch') and file.patch else None,
                    "blob_url": file.blob_url if hasattr(file, 'blob_url') else None,
                    "raw_url": file.raw_url if hasattr(file, 'raw_url') else None
                }
                
                # Add previous filename for renamed files
                if file.status == "renamed" and hasattr(file, 'previous_filename'):
                    file_info["previous_filename"] = file.previous_filename
                    
                diff_info["files"].append(file_info)
            
            # Add summary statistics
            diff_info["summary"] = {
                "total_files_changed": len(diff_info["files"]),
                "total_additions": sum(f["additions"] for f in diff_info["files"]),
                "total_deletions": sum(f["deletions"] for f in diff_info["files"])
            }
            
            return diff_info

        except Exception as e:
            raise ToolException(f"Unable to retrieve diff between commits due to error: {str(e)}") from e
        
    @tool_group('write')
    def apply_git_patch_from_file(self, bucket_name: str, file_name: str, branch: str, commit_message: Optional[str] = "Apply git patch", repo_name: Optional[str] = None) -> str:
        """Applies a git patch from a file stored in a specified bucket.

        Args:
            bucket_name (str): The name of the bucket where the patch file is stored.
            file_name (str): The name of the patch file to apply.
            branch (str): The branch to apply the patch to.
            commit_message (Optional[str], optional): The commit message for the patch application. Defaults to "Apply git patch".
            repo_name (Optional[str], optional): The name of the repository to apply the patch to. Defaults to None.

        Returns:
            str: A summary of the applied changes or an error message.
        """
        try:
            patch_content = self.elitea.download_artifact(bucket_name, file_name)
            
            if not patch_content:
                return {"error": "Patch file not found", "message": f"Patch file '{file_name}' not found in bucket '{bucket_name}'."}
            
            # Convert bytes to string if necessary
            if isinstance(patch_content, bytes):
                patch_content = patch_content.decode('utf-8')
            elif not isinstance(patch_content, str):
                return {"error": "Invalid patch content", "message": f"Patch file '{file_name}' contains invalid content type."}
            
            # Apply the git patch using the content
            return self.apply_git_patch(patch_content, branch, commit_message, repo_name)
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"Unable to download patch file: {str(e)}") from e

    @tool_group('write')
    def apply_git_patch(self, patch_content: str, branch: str, commit_message: Optional[str] = "Apply git patch", repo_name: Optional[str] = None) -> str:
        """
        Applies a git patch to the repository by parsing the unified diff format and updating files accordingly.

        Parameters:
            patch_content (str): The git patch content in unified diff format
            branch (str): The branch to apply the patch to
            commit_message (Optional[str]): Commit message for the patch application
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: A summary of applied changes or error message
        """
        import re
        
        try:
            repo = self._get_repo(repo_name)
            base_branch = self._base_branch_for(repo_name, repo)

            if branch == base_branch:
                return {
                    "error": "Cannot apply patch",
                    "message": f"You're attempting to commit directly to the {base_branch} branch, which is protected. Please create a new branch and try again."
                }

            # Parse the patch content to extract file changes
            changes = self._parse_git_patch(patch_content)
            
            if not changes:
                return {
                    "error": "No valid changes found",
                    "message": "The patch content does not contain any valid file changes."
                }

            applied_changes = []
            failed_changes = []

            for change in changes:
                try:
                    if change['operation'] == 'create':
                        # Create new file
                        repo.create_file(
                            path=change['file_path'],
                            message=f"{commit_message} - Create {change['file_path']}",
                            content=change['new_content'],
                            branch=branch
                        )
                        applied_changes.append(f"Created: {change['file_path']}")

                    elif change['operation'] == 'delete':
                        # Delete file
                        try:
                            file = repo.get_contents(change['file_path'], ref=branch)
                            repo.delete_file(
                                path=change['file_path'],
                                message=f"{commit_message} - Delete {change['file_path']}",
                                sha=file.sha,
                                branch=branch
                            )
                            applied_changes.append(f"Deleted: {change['file_path']}")
                        except Exception:
                            failed_changes.append(f"Failed to delete {change['file_path']} - file not found")

                    elif change['operation'] == 'modify':
                        # Modify existing file
                        try:
                            file = repo.get_contents(change['file_path'], ref=branch)
                            current_content = file.decoded_content.decode("utf-8")
                            
                            # Apply the patch changes
                            new_content = self._apply_patch_to_content(current_content, change['hunks'])
                            
                            if new_content != current_content:
                                repo.update_file(
                                    path=change['file_path'],
                                    message=f"{commit_message} - Update {change['file_path']}",
                                    content=new_content,
                                    sha=file.sha,
                                    branch=branch
                                )
                                applied_changes.append(f"Modified: {change['file_path']}")
                            else:
                                failed_changes.append(f"No changes applied to {change['file_path']} - patch may not match current content")
                        except Exception as e:
                            failed_changes.append(f"Failed to modify {change['file_path']}: {str(e)}")

                    elif change['operation'] == 'rename':
                        # Handle file rename (delete old, create new)
                        try:
                            # Delete old file
                            old_file = repo.get_contents(change['old_file_path'], ref=branch)
                            old_content = old_file.decoded_content.decode("utf-8")
                            
                            # Apply changes to content if there are any
                            if change.get('hunks'):
                                new_content = self._apply_patch_to_content(old_content, change['hunks'])
                            else:
                                new_content = old_content
                            
                            # Create new file
                            repo.create_file(
                                path=change['file_path'],
                                message=f"{commit_message} - Rename {change['old_file_path']} to {change['file_path']}",
                                content=new_content,
                                branch=branch
                            )
                            
                            # Delete old file
                            repo.delete_file(
                                path=change['old_file_path'],
                                message=f"{commit_message} - Remove old file {change['old_file_path']}",
                                sha=old_file.sha,
                                branch=branch
                            )
                            
                            applied_changes.append(f"Renamed: {change['old_file_path']} → {change['file_path']}")
                        except Exception as e:
                            failed_changes.append(f"Failed to rename {change.get('old_file_path', 'unknown')} to {change['file_path']}: {str(e)}")

                except Exception as e:
                    failed_changes.append(f"Failed to process {change.get('file_path', 'unknown file')}: {str(e)}")

            # Return summary
            result = {
                "success": len(applied_changes) > 0,
                "applied_changes": applied_changes,
                "failed_changes": failed_changes,
                "total_changes": len(changes),
                "successful_changes": len(applied_changes),
                "failed_count": len(failed_changes)
            }

            if failed_changes:
                result["message"] = f"Patch partially applied. {len(applied_changes)} successful, {len(failed_changes)} failed."
            else:
                result["message"] = f"Patch successfully applied. {len(applied_changes)} changes made."

            return result

        except Exception as e:
            raise ToolException(f"Unable to apply git patch due to error: {str(e)}") from e

    def _parse_git_patch(self, patch_content: str) -> List[Dict]:
        """
        Parse git patch content in unified diff format and extract file changes.
        
        Parameters:
            patch_content (str): The patch content to parse
            
        Returns:
            List[Dict]: List of change dictionaries
        """
        import re
        
        changes = []
        lines = patch_content.strip().split('\n')
        i = 0
        
        while i < len(lines):
            line = lines[i]
            
            # Look for diff --git lines
            if line.startswith('diff --git'):
                change = self._parse_file_change(lines, i)
                if change:
                    changes.append(change)
                    i = change.get('next_index', i + 1)
                else:
                    i += 1
            else:
                i += 1
                
        return changes

    def _parse_file_change(self, lines: List[str], start_index: int) -> Optional[Dict]:
        """
        Parse a single file change from patch lines.
        
        Parameters:
            lines (List[str]): All patch lines
            start_index (int): Starting index for this file change
            
        Returns:
            Optional[Dict]: Parsed file change or None if invalid
        """
        import re
        
        if start_index >= len(lines):
            return None
            
        diff_line = lines[start_index]
        
        # Extract file paths from diff line
        match = re.match(r'diff --git a/(.+) b/(.+)', diff_line)
        if not match:
            return None
            
        old_path = match.group(1)
        new_path = match.group(2)
        
        change = {
            'old_file_path': old_path,
            'file_path': new_path,
            'hunks': [],
            'next_index': start_index + 1
        }
        
        i = start_index + 1
        
        # Process header lines (index, ---, +++, etc.)
        while i < len(lines):
            line = lines[i]
            
            if line.startswith('new file mode'):
                change['operation'] = 'create'
            elif line.startswith('deleted file mode'):
                change['operation'] = 'delete'
            elif line.startswith('rename from'):
                change['operation'] = 'rename'
            elif line.startswith('index '):
                pass  # Skip index lines
            elif line.startswith('--- '):
                pass  # Skip old file reference
            elif line.startswith('+++ '):
                pass  # Skip new file reference
            elif line.startswith('@@'):
                # Found a hunk, parse it
                hunk, next_i = self._parse_hunk(lines, i)
                if hunk:
                    change['hunks'].append(hunk)
                i = next_i
                continue
            elif line.startswith('diff --git') or line.startswith('Binary files'):
                # Start of next file or binary file
                break
            elif line.strip() == '':
                pass  # Skip empty lines
            else:
                # Unknown line, continue
                pass
                
            i += 1
            
        # Determine operation if not set
        if 'operation' not in change:
            if old_path == new_path:
                change['operation'] = 'modify'
            else:
                change['operation'] = 'rename'
                
        change['next_index'] = i
        
        # For new files, extract content from hunks
        if change['operation'] == 'create' and change['hunks']:
            content_lines = []
            for hunk in change['hunks']:
                for line in hunk['lines']:
                    if line.startswith('+') and not line.startswith('+++'):
                        content_lines.append(line[1:])  # Remove + prefix
            change['new_content'] = '\n'.join(content_lines)
            
        return change

    def _parse_hunk(self, lines: List[str], start_index: int) -> Tuple[Optional[Dict], int]:
        """
        Parse a single hunk from patch lines.
        
        Parameters:
            lines (List[str]): All patch lines  
            start_index (int): Starting index for this hunk
            
        Returns:
            Tuple[Optional[Dict], int]: Parsed hunk and next index
        """
        import re
        
        if start_index >= len(lines):
            return None, start_index + 1
            
        hunk_header = lines[start_index]
        
        # Parse hunk header: @@ -old_start,old_count +new_start,new_count @@
        match = re.match(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', hunk_header)
        if not match:
            return None, start_index + 1
            
        old_start = int(match.group(1))
        old_count = int(match.group(2)) if match.group(2) else 1
        new_start = int(match.group(3))
        new_count = int(match.group(4)) if match.group(4) else 1
        
        hunk = {
            'old_start': old_start,
            'old_count': old_count,
            'new_start': new_start,
            'new_count': new_count,
            'lines': []
        }
        
        i = start_index + 1
        
        # Collect hunk lines
        while i < len(lines):
            line = lines[i]
            
            if line.startswith('@@') or line.startswith('diff --git') or line.startswith('Binary files'):
                # Start of next hunk or file
                break
            elif line.startswith(' ') or line.startswith('+') or line.startswith('-'):
                # Context, addition, or deletion line
                hunk['lines'].append(line)
            elif line.strip() == '':
                # Empty line in hunk
                hunk['lines'].append(line)
            else:
                # Unknown line, stop parsing this hunk
                break
                
            i += 1
            
        return hunk, i

    def _apply_patch_to_content(self, original_content: str, hunks: List[Dict]) -> str:
        """
        Apply patch hunks to original content.
        
        Parameters:
            original_content (str): Original file content
            hunks (List[Dict]): List of patch hunks
            
        Returns:
            str: Modified content
        """
        if not hunks:
            return original_content
            
        lines = original_content.split('\n')
        result_lines = []
        
        # Sort hunks by line number
        sorted_hunks = sorted(hunks, key=lambda h: h['old_start'])
        
        current_line = 0
        
        for hunk in sorted_hunks:
            if hunk.get('old_count', 1) == 0:
                # Pure addition hunk: old_start is the line after which to insert
                while current_line < hunk['old_start']:
                    if current_line < len(lines):
                        result_lines.append(lines[current_line])
                    current_line += 1
                
                for patch_line in hunk['lines']:
                    if patch_line.startswith('+'):
                        result_lines.append(patch_line[1:])
            else:
                # Add lines before this hunk
                while current_line < hunk['old_start'] - 1:
                    if current_line < len(lines):
                        result_lines.append(lines[current_line])
                    current_line += 1
                
                # Apply hunk changes
                for patch_line in hunk['lines']:
                    if patch_line.startswith(' '):
                        # Context line
                        if current_line < len(lines):
                            result_lines.append(lines[current_line])
                            current_line += 1
                    elif patch_line.startswith('-'):
                        # Deletion - skip original line
                        current_line += 1
                    elif patch_line.startswith('+'):
                        # Addition - add new line
                        result_lines.append(patch_line[1:])
                    
        # Add remaining lines
        while current_line < len(lines):
            result_lines.append(lines[current_line])
            current_line += 1
            
        return '\n'.join(result_lines)

    @tool_group('read')
    def get_pull_request(self, pr_number: str, repo_name: Optional[str] = None) -> str:
        """
        Fetches information about a specific pull request.

        Parameters:
            pr_number (str): Number of the pull request to fetch
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: A dictionary containing information about the pull request.
        """
        max_tokens = 2000
        try:
            repo = self._get_repo(repo_name)
            pull = repo.get_pull(number=int(pr_number))
            total_tokens = 0

            def get_tokens(text: str) -> int:
                return len(tiktoken.get_encoding("cl100k_base").encode(text))

            def add_to_dict(data_dict: Dict[str, Any], key: str, value: Any) -> None:
                nonlocal total_tokens  # Declare total_tokens as nonlocal
                # Convert value to string only for token counting if it's not already a string
                value_str = str(value) if not isinstance(value, str) else value
                tokens = get_tokens(value_str)
                if total_tokens + tokens <= max_tokens:
                    data_dict[key] = value
                    total_tokens += tokens

            response_dict: Dict[str, Any] = {}
            add_to_dict(response_dict, "title", pull.title)
            add_to_dict(response_dict, "number", int(pr_number))  # Ensure number is an integer
            add_to_dict(response_dict, "body", str(pull.body))
            add_to_dict(response_dict, "pr_url", str(pull.html_url))
            add_to_dict(response_dict, "state", pull.state)
            add_to_dict(response_dict, "head", pull.head.ref)
            add_to_dict(response_dict, "base", pull.base.ref)

            comments: List[Dict[str, Any]] = []
            page = 0
            while len(comments) <= 10:
                comments_page = pull.get_issue_comments().get_page(page)
                if len(comments_page) == 0:
                    break
                for comment in comments_page:
                    comment_data = {"body": comment.body, "user": comment.user.login}
                    tokens = get_tokens(serialize_tool_result(comment_data))
                    if total_tokens + tokens > max_tokens:
                        break
                    comments.append(comment_data)
                    total_tokens += tokens
                page += 1
            response_dict["comments"] = comments

            commits: List[Dict[str, Any]] = []
            page = 0
            while len(commits) <= 10:
                commits_page = pull.get_commits().get_page(page)
                if len(commits_page) == 0:
                    break
                for commit in commits_page:
                    commit_data = {"message": commit.commit.message}
                    tokens = get_tokens(serialize_tool_result(commit_data))
                    if total_tokens + tokens > max_tokens:
                        break
                    commits.append(commit_data)
                    total_tokens += tokens
                page += 1
            response_dict["commits"] = commits
            return response_dict
        except Exception as e:
            raise ToolException(f"Failed to get pull request: {str(e)}") from e

    @tool_group('read')
    def list_pull_request_diffs(self, pr_number: int, repo_name: Optional[str] = None) -> str:
        """
        Fetches the files included in a pull request.

        Parameters:
            pr_number (int): Number of the pull request to fetch diffs for
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'. If None, uses the default repository instance.

        Returns:
            str: A JSON string with files and patches included in the pull request.
        """
        try:
            # Grab PR
            repo = self._get_repo(repo_name)
            pr = repo.get_pull(int(pr_number))
            files = pr.get_files()
            data = []
            for file in files:
                path = file.filename
                patch = file.patch
                data.append(
                    {
                        "path": path,
                        "patch": patch,
                        "filename": path,
                        "status": file.status,
                        "additions": file.additions,
                        "deletions": file.deletions,
                        "changes": file.changes
                    }
                )
            return data
        except Exception as e:
            raise ToolException(f"Failed to get pull request diffs: {str(e)}") from e

    @tool_group('write')
    def create_branch(self, proposed_branch_name: str, repo_name: Optional[str] = None) -> str:
        """
        Create a new branch, and set it as the active bot branch.
        Equivalent to `git switch -c proposed_branch_name`
        If the proposed branch already exists, we append _v1 then _v2...
        until a unique name is found.

        Parameters:
            proposed_branch_name (str): Name to use for the new branch
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: A plaintext success message.
        """
        from github import GithubException

        try:
            repo = self._get_repo(repo_name)
            i = 0
            new_branch_name = proposed_branch_name

            base_branch = repo.get_branch(self._active_branch_for(repo_name, repo))

            for i in range(1000):
                try:
                    repo.create_git_ref(
                        ref=f"refs/heads/{new_branch_name}", sha=base_branch.commit.sha
                    )

                    self._record_active_branch(new_branch_name, repo_name)

                    return (
                        f"Branch '{new_branch_name}' created successfully, "
                        f"and set as current active branch of {repo.full_name}."
                    )
                except GithubException as e:
                    if (e.status == 422 and "Reference already exists" in e.data["message"]):
                        if i == 0:
                            new_branch_name = f"{proposed_branch_name}_v1"
                        else:
                            new_branch_name = f"{proposed_branch_name}_v{i+1}"
                    else:
                        raise ToolException(f"Unable to create branch due to error: {str(e)}") from e

            return (
                "Unable to create branch. "
                "At least 1000 branches exist with named derived from "
                f"proposed_branch_name: `{proposed_branch_name}`"
            )
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"Failed to create branch: {str(e)}") from e

    @tool_group('delete')
    def delete_branch(self, branch_name: str, force: bool = False, repo_name: Optional[str] = None) -> str:
        """
        Delete a branch from the GitHub repository.

        Protected branches that cannot be deleted:
        - 'main' and 'master' branches are always protected
        - The configured base branch (github_base_branch) is protected
        - The currently active branch is protected (unless force=True)

        Parameters:
            branch_name (str): Name of the branch to delete
            force (bool): If True, allows deletion of the current active branch
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: A success or error message.
        """
        from github import GithubException

        try:
            repo = self._get_repo(repo_name)
            base_branch = self._base_branch_for(repo_name, repo)
            active_branch = self._active_branch_for(repo_name, repo)

            # Protected branch names that should never be deleted
            protected_branches = {'main', 'master'}

            # Add base branch to protected list
            if base_branch:
                protected_branches.add(base_branch)

            # Check if trying to delete a protected branch
            if branch_name.lower() in {b.lower() for b in protected_branches}:
                return (
                    f"Cannot delete branch '{branch_name}': "
                    f"It is a protected branch (main, master, or base branch). "
                    f"Protected branches: {', '.join(sorted(protected_branches))}"
                )

            # Check if trying to delete the active branch without force
            if branch_name == active_branch and not force:
                return (
                    f"Cannot delete branch '{branch_name}': "
                    f"It is currently the active branch. "
                    f"Use force=True to delete it anyway, or switch to a different branch first."
                )

            # Delete the branch
            ref = repo.get_git_ref(f"heads/{branch_name}")
            ref.delete()

            # If we deleted the active branch, reset to base branch
            if branch_name == active_branch:
                self._record_active_branch(base_branch, repo_name)
                return (
                    f"Branch '{branch_name}' deleted successfully. "
                    f"Active branch has been reset to '{base_branch}'."
                )

            return f"Branch '{branch_name}' deleted successfully."

        except GithubException as e:
            if e.status == 422:
                raise ToolException(f"Cannot delete branch '{branch_name}': {e.data.get('message', str(e))}") from e
            elif e.status == 404:
                return f"Branch '{branch_name}' not found in the repository."
            else:
                raise ToolException(f"Failed to delete branch '{branch_name}': {str(e)}") from e
        except Exception as e:
            raise ToolException(f"Failed to delete branch '{branch_name}': {str(e)}") from e

    @tool_group('write')
    def create_file(self, file_path: str, branch: str, repo_name: Optional[str] = None, file_contents: str = None, filepath: str = None) -> str:
        """
        Creates a new file on the GitHub repo from new content or by copying an existing artifact.
        
        Parameters:
            file_path (str): The path of the file to be created
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'
            file_contents (str): The content of the file to be created (for text/code files)
            filepath (str): File path in format /{bucket}/{filename} to copy (for binary files like images)
            
        Note: Provide EITHER file_contents OR filepath, not both or neither.

        Returns:
            str: A success or failure message
        """
        # Validation: exactly one source must be provided
        if file_contents is None and filepath is None:
            return (
                "Must provide either 'file_contents' (to create new content) or 'filepath' (to copy existing file). "
                "Both parameters cannot be empty."
            )
        
        if file_contents is not None and filepath is not None:
            return (
                "Cannot provide both 'file_contents' and 'filepath'. "
                "Use 'filepath' to copy existing files preserving binary format, "
                "or 'file_contents' to create new content from text/code."
            )
        
        try:
            repo = self._get_repo(repo_name)
            base_branch = self._base_branch_for(repo_name, repo)

            if branch == base_branch:
                return (
                    f"You're attempting to commit directly to the {base_branch} branch, "
                    "which is protected. Please create a new branch and try again."
                )

            try:
                file = repo.get_contents(file_path, ref=branch)
                if file:
                    return f"File {file_path} already exists. Use update_file instead."
            except Exception:
                # expected behavior, file shouldn't exist yet
                pass

            # Determine operation type and get file content
            if filepath:
                # Copy mode: get raw bytes from existing artifact
                if not self.elitea:
                    return "EliteA client not configured. Cannot retrieve artifact content."
                
                try:
                    artifact_client = self.elitea.artifact('__temp__')  # Bucket doesn't matter for download by filepath
                    file_contents, _ = artifact_client.get_raw_content_by_filepath(filepath)
                    # Use the tuple but only need the bytes, filename comes from file_path parameter
                except Exception as e:
                    raise ToolException(f"Failed to retrieve artifact '{filepath}': {str(e)}") from e

            repo.create_file(
                path=file_path,
                message=f"Create {file_path}" + (" (copied from artifact)" if filepath else ""),
                content=file_contents,
                branch=branch,
            )
            return f"Created file {file_path}" + (" (copied from artifact)" if filepath else "")
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"Unable to create file due to error:\n{str(e)}")

    @tool_group('write')
    def update_file(self, file_query: str, branch: str, repo_name: Optional[str] = None, commit_message: Optional[str] = None) -> str:
        """Updates a file with new content using OLD/NEW markers and edit_file.

        Parameters:
            file_query(str): Contains the file path on the first line and the file contents
                wrapped in OLD <<<< and >>>> OLD / NEW <<<< and >>>> NEW markers.
                For example:
                /test/hello.txt
                OLD <<<<
                Hello Earth!
                >>>> OLD
                NEW <<<<
                Hello Mars!
                >>>> NEW
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            A success or failure message
        """
        try:
            base_branch = self._base_branch_for(repo_name)
            if branch == base_branch:
                return (
                    f"You're attempting to commit directly to the {base_branch} branch, "
                    "which is protected. Please create a new branch and try again."
                )

            # Split into lines and find first non-empty line for file_path
            lines = file_query.split("\n")
            first_non_empty_idx = None
            for i, line in enumerate(lines):
                if line.strip():
                    first_non_empty_idx = i
                    break
            
            if first_non_empty_idx is None:
                return (
                    "Invalid file_query format. Expected first non-empty line to be the file path "
                    "followed by OLD/NEW blocks."
                )

            file_path = lines[first_non_empty_idx].strip()
            # Keep all lines after file_path line (preserving empty lines)
            edit_content = "\n".join(lines[first_non_empty_idx + 1:])

            return self.edit_file(
                file_path=file_path,
                file_query=edit_content,
                branch=branch,
                commit_message=commit_message or f"Update {file_path}",
                repo_name=repo_name,
            )
        except Exception as e:
            raise ToolException(f"Unable to update file due to error:\n{str(e)}") from e

    @tool_group('delete')
    def delete_file(self, file_path: str, branch: str, repo_name: Optional[str] = None) -> str:
        """
        Deletes a file from the repository.

        Parameters:
            file_path (str): The path of the file to delete
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: A success or failure message
        """
        try:
            repo = self._get_repo(repo_name)
            base_branch = self._base_branch_for(repo_name, repo)

            if branch == base_branch:
                return (
                    f"You're attempting to commit directly to the {base_branch} branch, "
                    "which is protected. Please create a new branch and try again."
                )

            try:
                file = repo.get_contents(file_path, ref=branch)
                if not file:
                    return f"File {file_path} not found."
            except Exception as e:
                raise ToolException(f"File {file_path} not found. Error: {str(e)}") from e

            repo.delete_file(
                path=file_path,
                message=f"Delete {file_path}",
                sha=file.sha,
                branch=branch,
            )
            return f"Deleted file {file_path}"
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"Unable to delete file due to error:\n{str(e)}") from e

    def validate_search_query(self, query: str) -> bool:
        """
        Validates a search query against expected GitHub search syntax using regular expressions.

        Parameters:
            query (str): The search query to validate.

        Returns:
            bool: True if valid, False otherwise.
        """
        # GitHub search supports complex queries with multiple filters, so we need a more permissive check
        # This pattern allows for common GitHub search syntax including filters, values with dots, etc.
        # We're mainly checking that the query isn't empty and doesn't contain dangerous characters
        if not query or not query.strip():
            return False

        # Check for potentially dangerous inputs (basic validation)
        dangerous_patterns = [
            r'<script', r'javascript:', r'onerror=', r'onclick=',
            r'data:text/html', r'alert\(', r'eval\('
        ]
        return not any(re.search(pattern, query, re.IGNORECASE) for pattern in dangerous_patterns)

    @tool_group('read')
    def search_issues(self, search_query: str, repo_name: Optional[str] = None, max_count: int = 30) -> str:
        """
        Searches for issues in a specific repository or a default initialized repository
        based on a search query using GitHub's search feature.

        Parameters:
            search_query (str): Keywords or query for searching issues and PRs in Github (supports GitHub search syntax).
            repo_name (Optional[str]): Name of the repository to search issues in. If None, use the
                toolkit's repository; without one, the query itself must carry its scope.
            max_count (int): Default is 30. This determines max size of returned list with issues

        Returns:
            str: JSON string containing a list of issues and PRs with their details (id, title, description, status, URL, type)
        """
        try:
            # Handle case when parameters are passed as a dictionary (from kwargs)
            if isinstance(search_query, dict):
                kwargs = search_query
                search_query = kwargs.get('search_query', '')
                repo_name = kwargs.get('repo_name', repo_name)
                max_count = kwargs.get('max_count', max_count)

            if not isinstance(search_query, str):
                return "Invalid search query. Search query must be a string."

            if not self.validate_search_query(search_query):
                return "Invalid search query. Please ensure it matches expected GitHub search syntax."

            # With no repository at all the query runs unscoped, so an org:/user: qualifier
            # in it still works; GitHub search is an account-level operation.
            try:
                target_repo = self._resolve_repo_name(repo_name)
            except ToolException:
                if self._normalize_repo_name(repo_name):
                    raise
                target_repo = None

            query = f"repo:{target_repo} {search_query}" if target_repo else search_query
            search_result = self.github_api.search_issues(query)

            if not search_result.totalCount:
                return "No issues or PRs found matching your query."

            matching_issues = []

            count = min(max_count, search_result.totalCount)
            for issue in search_result[:count]:
                issue_details = {
                    "id": issue.number,
                    "title": issue.title,
                    "description": issue.body,
                    "status": issue.state,
                    "url": issue.html_url,
                    "entity_type": "PR" if issue.pull_request else "Issue"
                }
                matching_issues.append(issue_details)

            return matching_issues
        except Exception as e:
            raise ToolException(f"An error occurred while searching issues:\n{str(e)}") from e

    @tool_group('write')
    def create_issue(self, title: str, body: Optional[str] = None, repo_name: Optional[str] = None,
                     labels: Optional[List[str]] = None, assignees: Optional[List[str]] = None) -> str:
        """
        Creates a new issue in the GitHub repository.

        Parameters:
            title (str): The title of the issue.
            body (Optional[str]): The detailed description of the issue.
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'
            labels (Optional[List[str]]): An optional list of labels to attach to the issue.
            assignees (Optional[List[str]]): An optional list of GitHub usernames to assign the issue to.

        Returns:
            str: A success or failure message along with the URL to the newly created issue.
        """
        try:
            repo = self._get_repo(repo_name)

            if not repo:
                return "GitHub repository instance is not found or not initialized."

            issue = repo.create_issue(
                title=title,
                body=body,
                labels=labels if labels else [],
                assignees=assignees if assignees else []
            )

            return f"Issue created successfully! ID:{issue.number}, URL: {issue.html_url}"
        except Exception as e:
            raise ToolException(f"An error occurred while creating the issue: {str(e)}") from e

    @tool_group('write')
    def update_issue(self, issue_id: int, title: Optional[str] = None,
                     body: Optional[str] = None, labels: Optional[List[str]] = None,
                     assignees: Optional[List[str]] = None, state: Optional[str] = None,
                     repo_name: Optional[str] = None) -> str:
        """
        Updates an existing issue in a specified GitHub repository.

        Parameters:
            issue_id (int): ID of the issue to update.
            title (str): New title of the issue, if updating.
            body (Optional[str]): New detailed description of the issue, if updating.
            labels (Optional[List[str]]): New list of labels to apply to the issue, if updating.
            assignees (Optional[List[str]]): New list of GitHub usernames to assign to the issue, if updating.
            state (Optional[str]): New state of the issue ("open" or "closed"), if updating.
            repo_name (Optional[str]): Name of the repository where the issue exists.

        Returns:
            str: A confirmation message including the updated issue details, or an error message.
        """
        if not issue_id:
            return "Issue ID is required."
        try:
            repo = self._get_repo(repo_name)
            issue = repo.get_issue(number=issue_id)

            if not issue:
                return f"Issue with #{issue_id} has not been found."

            if labels is None or labels == []:
                current_labels = [label.name for label in issue.get_labels()]
                for label in current_labels:
                    issue.remove_from_labels(label)

            if not assignees:
                for assignee in issue.assignees:
                    issue.remove_from_assignees(assignee)

            update_fields = {}
            if title:
                update_fields["title"] = title
            if body:
                update_fields["body"] = body
            if labels:
                update_fields["labels"] = labels
            if assignees:
                update_fields["assignees"] = assignees
            if state:
                update_fields["state"] = state

            issue.edit(**update_fields)

            return f"Issue updated successfully! Updated details: ID: {issue.number}, URL: {issue.html_url}"
        except Exception as e:
            raise ToolException(f"An error occurred while updating the issue: {str(e)}") from e

    def _file_commit_hash(self, file_path: str, branch: str, repo_name: Optional[str] = None) -> str:
        """
        Get the commit hash of a file in a specific branch.
        Parameters:
            file_path(str): the file path
            branch(str): the branch to read the file from
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: The commit hash of the file, or an error message if not found
        """
        try:
            repo = self._get_repo(repo_name)
            file = repo.get_contents(file_path, ref=branch)
            return file.sha
        except Exception as e:
            return f"File not found `{file_path}` on branch `{branch}`. Error: {str(e)}"

    def _read_file(self, file_path: str, branch: str, repo_name: Optional[str] = None, max_retries: int = 3, retry_delay: float = 0.5, **kwargs) -> str:
        """
        Read a file from specified branch with retry logic for eventual consistency.
        
        Parameters:
            file_path(str): the file path
            branch(str): the branch to read the file from
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'
            max_retries (int): Number of retry attempts for consistency (default: 3)
            retry_delay (float): Initial delay between retries in seconds (default: 0.5, exponential backoff)
            **kwargs: Additional parameters (offset, limit, head, tail) - currently ignored,
                     partial read handled client-side by base class methods

        Returns:
            str: The file decoded as a string, or raises ToolException if not found
        """
        import time
        
        repo = self._get_repo(repo_name)
        branch = branch.strip() if branch and branch.strip() else self._active_branch_for(repo_name, repo)
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                file = repo.get_contents(file_path, ref=branch)
                file_content = file.decoded_content.decode("utf-8")
                
                # On retry attempts, log success
                if attempt > 0:
                    logger.debug(f"Successfully read file '{file_path}' on attempt {attempt + 1}")
                
                return file_content
                
            except Exception as e:
                last_exception = e
                if quota_exhausted(e):
                    # Three attempts inside 1.5s cannot outlast a quota that resets hourly.
                    raise
                if attempt < max_retries - 1:
                    # Exponential backoff: 0.5s, 1.0s, 2.0s, ...
                    wait_time = retry_delay * (2 ** attempt)
                    logger.debug(f"Read attempt {attempt + 1}/{max_retries} failed for '{file_path}', retrying in {wait_time}s: {e}")
                    time.sleep(wait_time)
                    continue
        
        # `from` keeps the provider's type reachable; the old wording called every cause,
        # including a refusal, a missing file.
        raise ToolException(
            f"Could not read `{file_path}` on branch `{branch}` after {max_retries} "
            f"attempts: {last_exception}") from last_exception

    @tool_group('read')
    def read_file(self, file_path: str, branch: Optional[str] = None, repo_name: Optional[str] = None,
                  start_line: Optional[int] = None, end_line: Optional[int] = None):
        """
        Read a file from the active branch
        Parameters:
            file_path(str): the file path
            branch (Optional[str]): The branch to read the file from. Defaults to the active branch.
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'
            start_line (Optional[int]): Starting line number (1-indexed, inclusive) for partial read.
            end_line (Optional[int]): Ending line number (1-indexed, inclusive) for partial read.

        Returns:
            The file contents as a string, or a structured content_too_large
            guidance object (dict) if it exceeds the size limit.
        """
        full_content = self._read_file(file_path, branch, repo_name)

        content = full_content
        if start_line is not None or end_line is not None:
            offset = start_line if start_line is not None else 1
            limit = (end_line - offset + 1) if end_line is not None else None
            content = apply_line_slice(content, offset=offset, limit=limit)

        requested = (
            f"start_line={start_line}, end_line={end_line}"
            if (start_line is not None or end_line is not None)
            else "full file read"
        )
        return guard_text_read(content, file_path, requested=requested, full_content=full_content)

    @tool_group('read')
    def read_multiple_files(
        self,
        file_paths: List[str],
        branch: str = None,
        offset: Optional[int] = None,
        limit: Optional[int] = None,
        repo_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Read multiple files in batch, capped both per-file and cumulatively.

        Args:
            file_paths: List of file paths to read
            branch: Branch name (None for active branch)
            offset: Starting line number for all files (1-indexed)
            limit: Number of lines to read from offset for all files

        Returns:
            Dict mapping each file path to its content: a plain string, a
            structured content_too_large object if that file alone exceeds the
            per-file cap, or a short skip notice once the batch's cumulative
            cap is reached (remaining files are not fetched at all).
        """
        # Route through the shared capped batch reader so the cumulative-cap
        # loop lives in one place, not one copy per toolkit.
        def read_file(file_path, **kwargs):
            return self.read_file(file_path, repo_name=repo_name, **kwargs)

        return capped_read_multiple_files(read_file, file_paths, branch=branch, offset=offset, limit=limit)

    def _write_file(
        self,
        file_path: str,
        content: str,
        branch: str = None,
        commit_message: str = None,
        repo_name: Optional[str] = None
    ) -> str:
        """
        Write content to a file (create or update).
        
        Parameters:
            file_path: Path to the file
            content: New file content
            branch: Branch name (uses active branch if None)
            commit_message: Commit message
            repo_name: Name of the repository in format 'owner/repo'
            
        Returns:
            Success message
        """
        try:
            repo = self._get_repo(repo_name)
            branch = branch or self._active_branch_for(repo_name, repo)
            base_branch = self._base_branch_for(repo_name, repo)

            if branch == base_branch:
                raise ToolException(
                    f"Cannot commit directly to the {base_branch} branch. "
                    "Please create a new branch and try again."
                )
            
            # Check if file exists
            try:
                existing_file = repo.get_contents(file_path, ref=branch)
                # File exists, update it
                repo.update_file(
                    path=file_path,
                    message=commit_message or f"Update {file_path}",
                    content=content,
                    branch=branch,
                    sha=existing_file.sha,
                )
                return f"Updated file {file_path}"
            except:
                # File doesn't exist, create it
                repo.create_file(
                    path=file_path,
                    message=commit_message or f"Create {file_path}",
                    content=content,
                    branch=branch,
                )
                return f"Created file {file_path}"
        except Exception as e:
            raise ToolException(f"Unable to write file {file_path}: {str(e)}")

    def loader(self,
               branch: Optional[str] = None,
               whitelist: Optional[List[str]] = None,
               blacklist: Optional[List[str]] = None,
               repo_name: Optional[str] = None) -> str:
        """
        Generates file content from a branch, respecting whitelist and blacklist patterns.

        Parameters:
            branch (Optional[str]): Branch for listing files. Defaults to the current branch if None.
            whitelist (Optional[List[str]]): File extensions or paths to include. Defaults to all files if None.
            blacklist (Optional[List[str]]): File extensions or paths to exclude. Defaults to no exclusions if None.
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: Parsed file content as JSON

        Example:
            # Use 'feature-branch', include '.py' files, exclude 'test_' files
            file_generator = loader(branch='feature-branch', whitelist=['*.py'], blacklist=['*test_*'])

        Notes:
            - Whitelist and blacklist use Unix shell-style wildcards.
            - Files must match the whitelist and not the blacklist to be included.
        """
        branch = branch or self._active_branch_for(repo_name)
        _files = self._get_files("", branch, repo_name)

        def is_whitelisted(file_path: str) -> bool:
            if whitelist:
                return any(fnmatch.fnmatch(file_path, pattern) for pattern in whitelist)
            return True

        def is_blacklisted(file_path: str) -> bool:
            if blacklist:
                return any(fnmatch.fnmatch(file_path, pattern) for pattern in blacklist)
            return False

        def file_content_generator():
            for file in _files:
                if is_whitelisted(file) and not is_blacklisted(file):
                    yield {"file_name": file,
                           "file_content": self._read_file(file, branch=branch, repo_name=repo_name)}

        try:
            from ..chunkers.code.codeparser import parse_code_files_for_db
            return parse_code_files_for_db(file_content_generator())
        except ImportError as e:
            raise ToolException(f"Error processing code files: {str(e)}") from e

    @tool_group('read')
    def list_branches_in_repo(self, repo_name: Optional[str] = None, max_count: Optional[int] = 100) -> str:
        """
        Lists branches in the repository.

        Parameters:
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'
            max_count (Optional[int]): Maximum number of branches to return (default: 100, max: 100)

        Returns:
            str: JSON string containing a list of branches
        """
        try:
            repo = self._get_repo(repo_name)
            branches = repo.get_branches()
            
            # Limit the number of branches based on max_count
            branch_list = []
            count = 0
            for branch in branches:
                if count >= max_count:
                    break
                branch_list.append({"name": branch.name, "protected": branch.protected})
                count += 1
            
            return branch_list
        except Exception as e:
            raise ToolException(f"Failed to list branches: {str(e)}") from e

    @tool_group('write')
    def set_active_branch(self, branch_name: str, repo_name: Optional[str] = None) -> str:
        """
        Sets the active branch for future operations.

        Parameters:
            branch_name (str): Name of the branch to set as active
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: Success message or error
        """
        try:
            repo = self._get_repo(repo_name)
            try:
                repo.get_branch(branch_name)
            except Exception as e:
                if _means_ref_is_absent(e):
                    raise ToolException(f"Branch '{branch_name}' not found in repository {repo.full_name}") from e
                raise ToolException(f"Failed to set active branch: {str(e)}") from e
            # Recorded per repository, so switching one repository leaves the others alone.
            self._record_active_branch(branch_name, repo_name)
            return f"Active branch of {repo.full_name} set to '{branch_name}'"
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"Failed to set active branch: {str(e)}") from e

    @tool_group('execute')
    def trigger_workflow(self, workflow_id: str, ref: str, inputs: Optional[Dict[str, Any]] = None, repo_name: Optional[str] = None) -> str:
        """
        Triggers a GitHub Actions workflow run manually.

        Parameters:
            workflow_id (str): The ID or file name of the workflow to trigger (e.g., 'build.yml', '1234567')
            ref (str): The branch or tag reference to trigger the workflow on (e.g., 'main', 'v1.0.0')
            inputs (Optional[Dict[str, Any]]): Optional inputs for the workflow, as defined in the workflow file
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: A JSON string with the triggered workflow and the started run's run_id. run_id is null when
                the run hasn't appeared yet; get_workflow_runs finds it later.
        """
        try:
            repo = self._get_repo(repo_name)

            # First try to get the workflow by its filename
            try:
                workflow = repo.get_workflow(workflow_id)
            except Exception as e:
                # If that fails, try by ID
                workflow = next((wf for wf in repo.get_workflows() if str(wf.id) == str(workflow_id)), None)
                if workflow is None:
                    raise ToolException(
                        f"Workflow with ID or filename '{workflow_id}' not found in repository {repo.full_name}"
                    ) from e

            triggered_at = datetime.now(timezone.utc).replace(microsecond=0)
            # PyGithub's create_dispatch returns False on a rejected dispatch and drops GitHub's reason
            # (e.g. "No ref found for: ..."); the checked request raises it instead.
            workflow._requester.requestJsonAndCheck(
                "POST", f"{workflow.url}/dispatches", input={"ref": ref, "inputs": inputs or {}}
            )

            run = self._find_dispatched_run(workflow, ref, triggered_at)
            result = {
                "success": True,
                "message": f"Workflow '{workflow.name}' triggered successfully on ref '{ref}'",
                "workflow_id": workflow.id,
                "workflow_name": workflow.name,
                "workflow_url": workflow.html_url,
                "ref": ref,
                "inputs": inputs or {},
                "run_id": run.id if run else None,
                "run_url": run.html_url if run else None,
            }
            if run is None:
                result["note"] = ("The run hasn't appeared yet. Call get_workflow_runs with this workflow_id "
                                  "and branch to find its run_id.")
            return result
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"An error occurred while triggering workflow: {str(e)}") from e

    @staticmethod
    def _find_dispatched_run(workflow, ref: str, triggered_at: datetime):
        """The run a dispatch just started, or None. GitHub's created_at has whole-second precision."""
        import time

        for attempt in range(DISPATCHED_RUN_LOOKUP_ATTEMPTS):
            if attempt:
                time.sleep(DISPATCHED_RUN_LOOKUP_INTERVAL_SECONDS)
            try:
                for run in workflow.get_runs(event="workflow_dispatch", branch=ref):
                    created_at = run.created_at
                    if created_at and created_at.tzinfo is None:
                        created_at = created_at.replace(tzinfo=timezone.utc)
                    if created_at and created_at >= triggered_at:
                        return run
                    break  # newest first: an older run means ours isn't listed yet
            except Exception as e:
                logger.warning(f"[trigger_workflow] Looking up the dispatched run failed: {e}")
                return None
        return None

    @tool_group('read')
    def get_workflow_status(self, run_id: str, repo_name: Optional[str] = None) -> str:
        """
        Gets the status and details of a specific GitHub Actions workflow run.

        Parameters:
            run_id (str): The ID of the workflow run to get status for
            repo_name (Optional[str]): Name of the repository to get workflow status from

        Returns:
            str: A JSON string containing details about the workflow run status
        """
        numeric_run_id = _parse_run_id(run_id)
        if numeric_run_id is None:
            return {"error": True, "message": INVALID_RUN_ID_MESSAGE}
        try:
            repo = self._get_repo(repo_name)

            # Get the workflow run
            run = repo.get_workflow_run(numeric_run_id)

            # Get additional details about the run jobs
            jobs = list(run.jobs())
            job_details = []

            for job in jobs:
                job_details.append({
                    "id": job.id,
                    "name": job.name,
                    "status": job.status,
                    "conclusion": job.conclusion,
                    "started_at": job.started_at.isoformat() if job.started_at else None,
                    "completed_at": job.completed_at.isoformat() if job.completed_at else None,
                    "url": job.html_url
                })

            # Compile the results
            result = {
                "id": run.id,
                "name": run.name,
                "workflow_id": run.workflow_id,
                "event": run.event,
                "status": run.status,
                "conclusion": run.conclusion,
                "created_at": run.created_at.isoformat() if run.created_at else None,
                "updated_at": run.updated_at.isoformat() if run.updated_at else None,
                "head_branch": run.head_branch,
                "head_sha": run.head_sha,
                "jobs": job_details,
                "url": run.html_url
            }

            return result
        except Exception as e:
            raise ToolException(_workflow_run_error("getting workflow status", e)) from e

    @tool_group('read')
    def get_workflow_runs(
        self,
        workflow_id: Optional[str] = None,
        branch: Optional[str] = None,
        status: Optional[str] = None,
        event: Optional[str] = None,
        limit: int = 10,
        repo_name: Optional[str] = None,
    ) -> str:
        """
        Lists recent workflow runs, newest first. Use it to get the run_id for get_workflow_status/get_workflow_logs.

        Parameters:
            workflow_id (Optional[str]): Workflow ID or file name (e.g., 'build.yml'); None = all
            branch (Optional[str]): Only this branch
            status (Optional[str]): Status/conclusion filter (e.g., 'in_progress', 'failure')
            event (Optional[str]): Trigger filter (e.g., 'push')
            limit (int): Max runs (1-100, default 10)
            repo_name (Optional[str]): 'owner/repo'
        """
        try:
            limit = max(1, min(int(limit), 100))
            # The shared lookup names the missing repository instead of failing on None (#7867)
            repo = self._get_repo(repo_name)
            filters = {k: v for k, v in (("branch", branch), ("status", status), ("event", event)) if v}

            if workflow_id:
                try:
                    workflow = repo.get_workflow(workflow_id)
                except Exception as e:
                    workflow = next((wf for wf in repo.get_workflows() if str(wf.id) == str(workflow_id)), None)
                    if workflow is None:
                        raise ToolException(
                            f"Workflow with ID or filename '{workflow_id}' not found in repository {repo.full_name}"
                        ) from e
                paginated = workflow.get_runs(**filters)
            else:
                paginated = repo.get_workflow_runs(**filters)

            runs = []
            for run in paginated:
                if len(runs) >= limit:
                    break
                runs.append({
                    "id": run.id,
                    "name": run.name,
                    "workflow_id": run.workflow_id,
                    "run_number": run.run_number,
                    "event": run.event,
                    "status": run.status,
                    "conclusion": run.conclusion,
                    "created_at": run.created_at.isoformat() if run.created_at else None,
                    "updated_at": run.updated_at.isoformat() if run.updated_at else None,
                    "head_branch": run.head_branch,
                    "head_sha": run.head_sha,
                    "url": run.html_url,
                })

            return {"repository": repo.full_name, "count": len(runs), "runs": runs}
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"An error occurred while getting workflow runs: {str(e)}") from e

    def _get_access_token(self) -> Optional[str]:
        """Get access token from auth_config for direct API calls."""
        auth = getattr(getattr(self.github_api, '_Github__requester', None), 'auth', None)
        if isinstance(auth, RenewingToken):
            return auth.token  # the renewed token, not the one the run started with
        if self.auth_config and self.auth_config.github_access_token:
            token = self.auth_config.github_access_token
            if hasattr(token, 'get_secret_value'):
                return token.get_secret_value()
            return token
        return None

    @tool_group('read')
    def get_workflow_logs(
        self,
        run_id: str,
        repo_name: Optional[str] = None,
        include_logs: bool = False,
        include_artifacts: bool = False,
        failed_only: bool = False
    ) -> str:
        """
        Gets the logs from a GitHub Actions workflow run.

        Parameters:
            run_id (str): The ID of the workflow run to get logs for
            repo_name (Optional[str]): Name of the repository to get workflow logs from
            include_logs (bool): If True, fetches and includes full log content in 'logs' dict.
                If False (default), returns only job metadata (status, steps) without log content.
            include_artifacts (bool): If True, includes list of artifacts from the run.
                Defaults to False.
            failed_only (bool): If True (with include_logs=True), fetches logs only from
                failed jobs to reduce output size. Defaults to False.

        Returns:
            str: A JSON string containing details about the workflow run.
                With include_logs=True: includes full log content in 'logs' dict.
                With include_logs=False: includes only job metadata in 'jobs' list.
        """
        numeric_run_id = _parse_run_id(run_id)
        if numeric_run_id is None:
            return {"error": True, "message": INVALID_RUN_ID_MESSAGE}
        try:
            repo = self._get_repo(repo_name)

            # Get the workflow run
            run = repo.get_workflow_run(numeric_run_id)

            # Base result with run metadata
            result = {
                "run_id": run.id,
                "status": run.status,
                "conclusion": run.conclusion,
                "html_url": run.html_url,
                "head_branch": run.head_branch,
                "head_sha": run.head_sha,
            }

            # Optionally include artifacts
            if include_artifacts:
                artifacts = list(run.get_artifacts())
                result["artifacts"] = [
                    {
                        "id": art.id,
                        "name": art.name,
                        "size_in_bytes": art.size_in_bytes,
                        "archive_download_url": art.archive_download_url,
                        "expired": art.expired,
                    }
                    for art in artifacts
                ]

            # If include_logs is False, return only job metadata (backward-compatible short version)
            if not include_logs:
                jobs = list(run.jobs())
                # Build backward-compatible result (only run_id, status, conclusion, job_details, note)
                short_result = {
                    "run_id": run.id,
                    "status": run.status,
                    "conclusion": run.conclusion,
                    "job_details": [
                        {
                            "job_id": job.id,
                            "job_name": job.name,
                            "status": job.status,
                            "conclusion": job.conclusion,
                            "steps": [
                                {
                                    "name": step.name,
                                    "status": step.status,
                                    "conclusion": step.conclusion,
                                    "number": step.number,
                                    "started_at": step.started_at.isoformat() if step.started_at else None,
                                    "completed_at": step.completed_at.isoformat() if step.completed_at else None,
                                } for step in job.steps
                            ],
                            "logs_url": job.logs_url() if hasattr(job, 'logs_url') else "No direct logs URL available"
                        }
                        for job in jobs
                    ],
                    "note": ("Job and step details only. Call again with include_logs: true to get log content "
                             "(add failed_only: true for failed jobs only).")
                }
                # Add artifacts if requested
                if include_artifacts:
                    short_result["artifacts"] = result.get("artifacts", [])
                return short_result

            # If failed_only, use job-level approach to fetch only failed job logs
            # and filter to only lines containing test results
            if failed_only:
                jobs = list(run.jobs())
                log_contents = {}
                # Pattern to match relevant test output lines
                relevant_pattern = re.compile(
                    r'(tests/[^\s]+::|FAILED|PASSED|ERROR|'
                    r'\[FAIL\]|AssertionError|TimeoutError|'
                    r'=+ FAILURES =+|=+ short test summary)',
                    re.IGNORECASE
                )

                for job in jobs:
                    # Skip non-failed jobs when failed_only is True
                    if job.conclusion != 'failure':
                        continue

                    try:
                        blob_url = job.logs_url()
                        job_resp = requests.get(blob_url, timeout=60)
                        if job_resp.status_code == 200:
                            # Filter to only relevant lines to reduce size
                            filtered_lines = []
                            for line in job_resp.text.split('\n'):
                                if relevant_pattern.search(line):
                                    filtered_lines.append(line)
                            log_contents[f"{job.name}.txt"] = '\n'.join(filtered_lines)
                    except Exception as job_e:
                        logger.warning(f"Failed to fetch logs for job {job.name}: {job_e}")

                result["logs"] = log_contents
                result["failed_jobs_count"] = len(log_contents)
                return result

            # Get access token for direct API calls to run-level logs
            access_token = self._get_access_token()

            # Try to get run-level logs first (returns ZIP with all jobs)
            try:
                if not access_token:
                    raise Exception("No access token for run-level logs")

                logs_url = run.logs_url
                headers = {
                    'Authorization': f'Bearer {access_token}',
                    'Accept': 'application/vnd.github+json'
                }
                resp = requests.get(logs_url, headers=headers, allow_redirects=True, timeout=60)

                if resp.status_code == 200 and len(resp.content) >= 4 and resp.content[:4] == b'PK\x03\x04':
                    # Valid ZIP content - logs are separated by job file
                    log_contents = {}
                    with zipfile.ZipFile(BytesIO(resp.content)) as zip_file:
                        for file_name in zip_file.namelist():
                            with zip_file.open(file_name) as log_file:
                                log_contents[file_name] = log_file.read().decode('utf-8', errors='replace')

                    result["logs"] = log_contents
                    return result
                else:
                    raise Exception(f"Failed to download logs: HTTP {resp.status_code}")

            except Exception as e:
                logger.warning(f"Failed to download run logs ZIP: {e}. Falling back to job-level logs.")
                # Fallback: use PyGithub's WorkflowJob.logs_url() method
                # This returns a direct Azure blob URL with SAS token - no auth needed
                jobs = list(run.jobs())
                job_logs = []

                for job in jobs:
                    job_info = {
                        "job_id": job.id,
                        "job_name": job.name,
                        "status": job.status,
                        "conclusion": job.conclusion,
                        "html_url": job.html_url,
                        "steps": [
                            {
                                "name": step.name,
                                "status": step.status,
                                "conclusion": step.conclusion,
                                "number": step.number,
                                "started_at": step.started_at.isoformat() if step.started_at else None,
                                "completed_at": step.completed_at.isoformat() if step.completed_at else None
                            } for step in job.steps
                        ]
                    }

                    # Fetch job logs using PyGithub's logs_url() method
                    # Returns Azure blob URL with SAS token - no additional auth required
                    try:
                        blob_url = job.logs_url()  # PyGithub method that returns signed URL
                        job_resp = requests.get(blob_url, timeout=60)
                        if job_resp.status_code == 200:
                            job_info["log_content"] = job_resp.text
                        else:
                            job_info["log_content"] = None
                            job_info["log_error"] = f"HTTP {job_resp.status_code}"
                    except Exception as job_e:
                        job_info["log_content"] = None
                        job_info["log_error"] = str(job_e)

                    job_logs.append(job_info)

                result["job_details"] = job_logs
                result["note"] = "Run-level logs couldn't be retrieved. Individual job logs provided where available."
                return result

        except Exception as e:
            raise ToolException(_workflow_run_error("getting workflow logs", e)) from e

    @tool_group('write')
    def comment_on_issue(self, issue_number: str, comment: str, repo_name: Optional[str] = None) -> str:
        """
        Adds a comment to an issue or pull request

        Parameters:
            issue_number (str): The issue or PR number to comment on
            comment (str): The text of the comment to add
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: Success message with URL to the comment
        """
        try:
            repo = self._get_repo(repo_name)
            issue = repo.get_issue(int(issue_number))
            new_comment = issue.create_comment(comment)

            return f"Comment added successfully! URL: {new_comment.html_url}"
        except Exception as e:
            raise ToolException(f"Failed to add comment: {str(e)}") from e

    @tool_group('write')
    def create_pull_request(self, title: str, body: str, head: str,
                           base: Optional[str] = None, repo_name: Optional[str] = None) -> str:
        """
        Creates a new pull request

        Parameters:
            title (str): Title of the PR
            body (str): Description of the PR
            head (str): The current active branch containing the changes
            base (Optional[str]): The target branch (defaults to the repository's base branch)
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            str: Success message with PR URL and number
        """
        try:
            repo = self._get_repo(repo_name)
            base_branch = base if base else self._base_branch_for(repo_name, repo)

            pr = repo.create_pull(
                title=title,
                body=body,
                head=head,
                base=base_branch
            )

            return f"Pull request created successfully! PR #{pr.number}, URL: {pr.html_url}"
        except Exception as e:
            raise ToolException(f"Failed to create pull request: {str(e)}") from e

    @tool_group('read')
    def get_issues(self, state: str = "open", repo_name: Optional[str] = None) -> List[dict]:
        """
        Get a list of issues from the repository

        Parameters:
            state (str): Filter by state ("open", "closed", or "all")
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'

        Returns:
            A list of issues, each with number, title, state, timestamps, url,
            labels and assignees.
        """
        try:
            repo = self._get_repo(repo_name)
            issues = repo.get_issues(state=state)

            issue_list = [
                {
                    "number": issue.number,
                    "title": issue.title,
                    "state": issue.state,
                    "created_at": issue.created_at.isoformat(),
                    "updated_at": issue.updated_at.isoformat(),
                    "url": issue.html_url,
                    "labels": [label.name for label in issue.labels],
                    "assignees": [assignee.login for assignee in issue.assignees]
                }
                for issue in issues
            ]

            return issue_list
        except Exception as e:
            raise ToolException(f"Failed to get issues: {str(e)}") from e

    @tool_group('read')
    def list_open_pull_requests(self, repo_name: Optional[str] = None, max_count: Optional[int] = 100) -> str:
        """
        Lists open pull requests for a repository.

        Parameters:
            repo_name (Optional[str]): Name of the repository in format 'owner/repo'
            max_count (Optional[int]): Maximum number of pull requests to return (default: 100, max: 100)

        Returns:
            str: A JSON string containing a list of open pull requests and their details
        """
        try:
            repo = self._get_repo(repo_name)
            open_prs = repo.get_pulls(state='open')

            # Limit the number of pull requests based on max_count
            pr_list = []
            count = 0
            for pr in open_prs:
                if count >= max_count:
                    break
                pr_data = {
                    "number": pr.number,
                    "title": pr.title,
                    "state": pr.state,
                    "created_at": pr.created_at.isoformat() if pr.created_at else None,
                    "updated_at": pr.updated_at.isoformat() if pr.updated_at else None,
                    "html_url": pr.html_url,
                    "user": pr.user.login if pr.user else None,
                    "head": pr.head.ref,
                    "base": pr.base.ref
                }
                pr_list.append(pr_data)
                count += 1

            return pr_list
        except Exception as e:
            raise ToolException(f"Failed to list open pull requests: {str(e)}") from e

    @tool_group('execute')
    def generic_github_api_call(self, method: str, method_kwargs: Optional[Dict[str, Any]] = None,
                                repo_name: Optional[str] = None) -> str:
        """
        Generic method to make API calls to GitHub.
        method will be the name of the method to call on the GitHub API (python library).
        method_kwargs will be the parameters to pass to that method.

        Parameters:
            method (str): The API method to call (e.g., 'get_repo', 'get_user', etc.).
            method_kwargs (Optional[Dict[str, Any]]): Keyword arguments for the API method.
            repo_name (Optional[str]): Repository that repository-level methods run on, in format 'owner/repo'

        Returns:
            JSON string with the response from the API call or an appropriate error message.
        """
        try:
            # Default `method_kwargs` to an empty dictionary if None is provided
            method_kwargs = method_kwargs or {}

            if method == "get_repo" and "full_name_or_id" not in method_kwargs:
                method_kwargs["full_name_or_id"] = self._resolve_repo_name(repo_name)

            # Account-level methods need no repository; only a repository-level one resolves it.
            if hasattr(self.github_api, method):
                _method = getattr(self.github_api, method)
            elif hasattr(Repository.Repository, method):
                _method = getattr(self._get_repo(repo_name), method)
            else:
                return f"API method '{method}' not found on GitHub API or repository instance."

            # Call the method with the provided arguments
            response = _method(**method_kwargs)

            return _generic_call_result(response)

        except Exception as e:
            raise ToolException(str(e))

    @tool_group('read')
    def get_me(self) -> str:
        """
        Get details of the authenticated GitHub user.

        Use this when you need to:
        - Identify the current user's GitHub username/login
        - Get user profile information (email, bio, company, location)
        - Understand current user permissions and context
        - Build other tool calls that require the current user's information

        Returns:
            str: JSON string containing user details including:
                - login: GitHub username
                - id: User ID
                - name: Display name
                - email: Email address
                - bio: User biography
                - company: Company name
                - location: User location
                - public_repos: Number of public repositories
                - followers/following: Follower counts
                - created_at/updated_at: Account timestamps
        """
        try:
            user = self.github_api.get_user()

            created_at = getattr(user, "created_at", None)
            updated_at = getattr(user, "updated_at", None)
            user_data = {
                "login": getattr(user, "login", None),
                "id": getattr(user, "id", None),
                "name": getattr(user, "name", None),
                "email": getattr(user, "email", None),
                "bio": getattr(user, "bio", None),
                "company": getattr(user, "company", None),
                "location": getattr(user, "location", None),
                "blog": getattr(user, "blog", None),
                "twitter_username": getattr(user, "twitter_username", None),
                "public_repos": getattr(user, "public_repos", None),
                "public_gists": getattr(user, "public_gists", None),
                "followers": getattr(user, "followers", None),
                "following": getattr(user, "following", None),
                "created_at": created_at.isoformat() if created_at else None,
                "updated_at": updated_at.isoformat() if updated_at else None,
                "html_url": getattr(user, "html_url", None),
                "avatar_url": getattr(user, "avatar_url", None),
                "type": getattr(user, "type", None),
                "hireable": getattr(user, "hireable", None),
                "private_gists": getattr(user, "private_gists", None),
                "total_private_repos": getattr(user, "total_private_repos", None),
                "owned_private_repos": getattr(user, "owned_private_repos", None),
            }
            # Remove keys where value could not be retrieved (None due to missing attribute)
            user_data = {k: v for k, v in user_data.items() if v is not None}
            return json.dumps(user_data, indent=2)
        except Exception as e:
            raise ToolException(f"Failed to get authenticated user: {str(e)}")

    @tool_group('read')
    def search_code(
        self,
        query: str,
        sort: Optional[str] = None,
        order: Optional[str] = None,
        per_page: Optional[int] = 30,
        page: Optional[int] = 1,
        repo_name: Optional[str] = None
    ) -> str:
        """
        Search for code in a repository using GitHub's code search.

        NOTE: Searches are automatically scoped to repo_name, or to this toolkit's
        repository when repo_name is empty. You don't need to add a repo: filter.

        Use this for finding:
        - Exact symbols, functions, or class names
        - Specific code patterns or implementations
        - Files containing specific content

        Query syntax supports additional filters:
        - language:python - Filter by programming language
        - path:src/utils - Filter by file path
        - filename:test.py - Filter by filename
        - extension:py - Filter by file extension

        Examples:
        - "class MyClass" - Find class definitions
        - "def authenticate" - Find function definitions
        - "import pandas path:src" - Find imports in src directory
        - "TODO language:python" - Find TODOs in Python files

        Parameters:
            query: Search query (repo filter added automatically)
            sort: Sort field - only 'indexed' is supported
            order: Sort order - 'asc' or 'desc' (default: 'desc')
            per_page: Results per page (1-100, default: 30)
            page: Page number for pagination (default: 1)
            repo_name: Repository to search in format 'owner/repo' (default: the toolkit's repository)

        Returns:
            str: JSON with total_count and items (file info, repo, matched content)
        """
        # Validate query is not empty
        if not query or not query.strip():
            raise ToolException(
                "Search query cannot be empty. Provide a search term. "
                "Examples: 'class MyClass language:python', 'def authenticate repo:owner/repo'"
            )

        explicit_repo = self._normalize_repo_name(repo_name)
        target_repo = (self.clean_repository_name(explicit_repo) if explicit_repo
                       else (self.github_repository or "").strip())
        logger.info(f"[search_code] target repository='{target_repo}', query='{query}'")

        # Auto-scope to the target repository if not already specified
        query_lower = query.lower()
        has_scope = any(s in query_lower for s in ['repo:', 'org:', 'user:'])

        if target_repo and not has_scope:
            query = f"{query} repo:{target_repo}"
            logger.info(f"[search_code] Auto-added repo filter, final query: '{query}'")
        elif not target_repo and not has_scope:
            # GitHub code search requires a scope qualifier
            raise ToolException(
                "GitHub code search requires a scope, and this toolkit has no repository configured. "
                "Pass repo_name='owner/repo', or add repo:owner/repo, org:orgname, or user:username "
                f"to your query. Example: '{query} repo:owner/repo'"
            )

        try:
            from github import GithubException

            # Build search options - only pass sort/order if explicitly provided
            search_kwargs = {"query": query}
            if sort:
                search_kwargs["sort"] = sort
            if order:
                search_kwargs["order"] = order

            logger.info(f"[search_code] Calling github_api.search_code with: {search_kwargs}")
            results = self.github_api.search_code(**search_kwargs)

            # Paginate results
            code_results = []
            listed_any = False
            start_idx = (page - 1) * per_page
            end_idx = start_idx + per_page

            for idx, code_item in enumerate(results):
                listed_any = True
                if idx < start_idx:
                    continue
                if idx >= end_idx:
                    break

                item_data = {
                    "name": code_item.name,
                    "path": code_item.path,
                    "sha": code_item.sha,
                    "html_url": code_item.html_url,
                    "repository": {
                        "full_name": code_item.repository.full_name,
                        "html_url": code_item.repository.html_url,
                        "description": code_item.repository.description,
                        "private": code_item.repository.private,
                    },
                }
                # Include text matches if available
                if hasattr(code_item, 'text_matches') and code_item.text_matches:
                    item_data["text_matches"] = [
                        {
                            "fragment": match.get("fragment", ""),
                            "matches": match.get("matches", [])
                        }
                        for match in code_item.text_matches
                    ]
                code_results.append(item_data)

            if not listed_any:
                # PyGithub 2.3.0 clears the query after the first page, so totalCount on an empty
                # result refetches without `q` and GitHub answers 400 "missing field `q`".
                return json.dumps({
                    "total_count": 0,
                    "incomplete_results": False,
                    "items": [],
                    "page": page,
                    "per_page": per_page,
                    "message": f"No code found for query '{query}'.",
                }, indent=2)

            response = {
                "total_count": results.totalCount,
                "incomplete_results": False,
                "items": code_results,
                "page": page,
                "per_page": per_page,
            }
            return json.dumps(response, indent=2)

        except GithubException as e:
            # Provide helpful error messages based on status code
            status = e.status if hasattr(e, 'status') else None
            if status == 403:
                raise ToolException(
                    f"GitHub API rate limit exceeded or access forbidden. "
                    f"Try reducing search scope with repo: or org: filters. Error: {str(e)}"
                )
            elif status == 422:
                raise ToolException(
                    f"Invalid search query syntax. Check query format. "
                    f"Supported filters: language:, repo:, org:, path:, filename:, extension:. Error: {str(e)}"
                )
            elif status == 401:
                raise ToolException(f"Authentication failed. Check your GitHub token. Error: {str(e)}")
            else:
                raise ToolException(f"GitHub search failed (HTTP {status}): {str(e)}")
        except Exception as e:
            raise ToolException(f"Failed to search code: {str(e)}")

    def _get_file_operation_schemas(self):
        # The injected file operations take the same per-call repository as every other tool.
        repo_field = (Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))
        return {
            name: create_model(f"GitHub{schema.__name__}", __base__=schema, repo_name=repo_field)
            for name, schema in (
                ("read_multiple_files", ReadMultipleFilesInput),
                ("grep_file", GrepFileInput),
                ("edit_file", EditFileInput),
            )
        }

    @with_tool_groups
    @extend_with_file_operations
    def get_available_tools(self) -> List[Dict[str, Any]]:
        return [
             {
                "ref": self.get_issues,
                "name": "get_issues",
                "mode": "get_issues",
                "description": GET_ISSUES_PROMPT,
                "args_schema": RepoOnlyInput,
            },
            {
                "ref": self.get_issue,
                "name": "get_issue",
                "mode": "get_issue",
                "description": GET_ISSUE_PROMPT.format(comments_limit=GITHUB_ISSUE_COMMENTS_LIMIT),
                "args_schema": GetIssue,
            },
            {
                "ref": self.comment_on_issue,
                "name": "comment_on_issue",
                "mode": "comment_on_issue",
                "description": COMMENT_ON_ISSUE_PROMPT,
                "args_schema": CommentOnIssue,
            },
            {
                "ref": self.list_open_pull_requests,
                "name": "list_open_pull_requests",
                "mode": "list_open_pull_requests",
                "description": LIST_PRS_PROMPT,
                "args_schema": ListPullRequestsInput,
            },
            {
                "ref": self.get_pull_request,
                "name": "get_pull_request",
                "mode": "get_pull_request",
                "description": GET_PR_PROMPT,
                "args_schema": GetPR,
            },
            {
                "ref": self.list_pull_request_diffs,
                "name": "list_pull_request_diffs",
                "mode": "list_pull_request_diffs",
                "description": LIST_PULL_REQUEST_FILES,
                "args_schema": GetPR, # Uses repo_name, pr_number
            },
            {
                "ref": self.create_pull_request,
                "name": "create_pull_request",
                "mode": "create_pull_request",
                "description": CREATE_PULL_REQUEST_PROMPT,
                "args_schema": CreatePR,
            },
            {
                "ref": self.create_file,
                "name": "create_file",
                "mode": "create_file",
                "description": CREATE_FILE_PROMPT,
                "args_schema": CreateFile,
            },
            {
                "ref": self.read_file,
                "name": "read_file",
                "mode": "read_file",
                "description": READ_FILE_PROMPT,
                "args_schema": ReadFile,
            },
            {
                "ref": self.update_file,
                "name": "update_file",
                "mode": "update_file",
                "description": EDIT_FILE_DESCRIPTION,
                "args_schema": UpdateFile,
            },
            {
                "ref": self.delete_file,
                "name": "delete_file",
                "mode": "delete_file",
                "description": DELETE_FILE_PROMPT,
                "args_schema": DeleteFile,
            },
            {
                "ref": self.list_files_in_main_branch,
                "name": "list_files_in_main_branch",
                "mode": "list_files_in_main_branch",
                "description": OVERVIEW_EXISTING_FILES_IN_MAIN,
                "args_schema": RepoOnlyInput,
            },
            {
                "ref": self.list_files_in_bot_branch,
                "name": "list_files_in_bot_branch",
                "mode": "list_files_in_bot_branch",
                "description": "Lists files in the bot's currently active working branch.",
                "args_schema": RepoOnlyInput,
            },
            {
                "ref": self.list_branches_in_repo,
                "name": "list_branches_in_repo",
                "mode": "list_branches_in_repo",
                "description": LIST_BRANCHES_IN_REPO_PROMPT,
                "args_schema": ListBranchesInput,
            },
            {
                "ref": self.set_active_branch,
                "name": "set_active_branch",
                "mode": "set_active_branch",
                "description": SET_ACTIVE_BRANCH_PROMPT,
                "args_schema": BranchName,
            },
            {
                "ref": self.create_branch,
                "name": "create_branch",
                "mode": "create_branch",
                "description": CREATE_BRANCH_PROMPT,
                "args_schema": CreateBranchName,
            },
            {
                "ref": self.delete_branch,
                "name": "delete_branch",
                "mode": "delete_branch",
                "description": DELETE_BRANCH_PROMPT,
                "args_schema": DeleteBranchName,
            },
            {
                "ref": self.get_files_from_directory,
                "name": "get_files_from_directory",
                "mode": "get_files_from_directory",
                "description": GET_FILES_FROM_DIRECTORY_PROMPT,
                "args_schema": DirectoryPath,
            },
            {
                "ref": self.search_issues,
                "name": "search_issues",
                "mode": "search_issues",
                "description": SEARCH_ISSUES_AND_PRS_PROMPT,
                "args_schema": SearchIssues,
            },
            {
                "ref": self.create_issue,
                "name": "create_issue",
                "mode": "create_issue",
                "description": CREATE_ISSUE_PROMPT,
                "args_schema": CreateIssue,
            },
            {
                "ref": self.update_issue,
                "name": "update_issue",
                "mode": "update_issue",
                "description": UPDATE_ISSUE_PROMPT,
                "args_schema": UpdateIssue,
            },
            # {
            #     "ref": self.loader,
            #     "name": "loader",
            #     "mode": "loader",
            #     "description": self.loader.__doc__,
            #     "args_schema": LoaderSchema,
            # },
            {
                "ref": self.get_commits,
                "name": "get_commits",
                "mode": "get_commits",
                "description": self.get_commits.__doc__,
                "args_schema": GetCommits,
            },
            {
                "ref": self.get_commit_changes,
                "name": "get_commit_changes",
                "mode": "get_commit_changes",
                "description": self.get_commit_changes.__doc__,
                "args_schema": GetCommitChanges,
            },
            {
                "ref": self.get_commits_diff,
                "name": "get_commits_diff",
                "mode": "get_commits_diff",
                "description": self.get_commits_diff.__doc__,
                "args_schema": GetCommitsDiff,
            },
            {
                "ref": self.apply_git_patch,
                "name": "apply_git_patch",
                "mode": "apply_git_patch",
                "description": self.apply_git_patch.__doc__,
                "args_schema": ApplyGitPatch,
            },
            {
                "ref": self.apply_git_patch_from_file,
                "name": "apply_git_patch_from_file",
                "mode": "apply_git_patch_from_file",
                "description": self.apply_git_patch_from_file.__doc__,
                "args_schema": ApplyGitPatchFromArtifact,
            },
            {
                "ref": self.trigger_workflow,
                "name": "trigger_workflow",
                "mode": "trigger_workflow",
                "description": self.trigger_workflow.__doc__,
                "args_schema": TriggerWorkflow,
            },
            {
                "ref": self.get_workflow_status,
                "name": "get_workflow_status",
                "mode": "get_workflow_status",
                "description": self.get_workflow_status.__doc__,
                "args_schema": GetWorkflowStatus,
            },
            {
                "ref": self.get_workflow_runs,
                "name": "get_workflow_runs",
                "mode": "get_workflow_runs",
                "description": self.get_workflow_runs.__doc__,
                "args_schema": GetWorkflowRuns,
            },
            {
                "ref": self.get_workflow_logs,
                "name": "get_workflow_logs",
                "mode": "get_workflow_logs",
                "description": self.get_workflow_logs.__doc__,
                "args_schema": GetWorkflowLogs,
            },
            {
                "ref": self.generic_github_api_call,
                "name": "generic_github_api_call",
                "mode": "generic_github_api_call",
                "description": self.generic_github_api_call.__doc__,
                "args_schema": GenericGithubAPICall,
            },
            {
                "ref": self.get_me,
                "name": "get_me",
                "mode": "get_me",
                "description": self.get_me.__doc__,
                "args_schema": GetMe,
            },
            {
                "ref": self.search_code,
                "name": "search_code",
                "mode": "search_code",
                "description": self.search_code.__doc__,
                "args_schema": SearchCode,
            },

        ]