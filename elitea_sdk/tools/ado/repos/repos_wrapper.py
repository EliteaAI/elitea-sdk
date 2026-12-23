import logging
import re
from bisect import bisect_right
from codecs import getincrementaldecoder
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import datetime
from enum import Enum
from fnmatch import fnmatch
from json import dumps
from os import environ
from os.path import splitext
from typing import ClassVar, List, Literal, Union, Optional, Any, Dict

from azure.devops.v7_0.git.git_client import GitClient
from azure.devops.v7_0.git.models import (
    Comment,
    CommentPosition,
    CommentThreadContext,
    GitCommit,
    GitCommitRef,
    GitPullRequest,
    GitPullRequestCommentThread,
    GitPullRequestSearchCriteria,
    GitPush,
    GitRefUpdate,
    GitVersionDescriptor, GitQueryCommitsCriteria,
    WebApiCreateTagRequestData,
)
from azure.devops.v7_1.search.models import CodeSearchRequest
from langchain_core.tools import ToolException
from pydantic import Field, PrivateAttr, create_model, model_validator, SecretStr

from ...elitea_base import BaseCodeToolApiWrapper
from ...utils.source_info import encode_ref, web_base, web_url
from ..utils import (
    AdoProjectScope,
    with_project_argument,
    AdoSearchPaging,
    SearchIndexHints,
    ado_credentials,
    create_search_client,
    describe_search_info_code,
    generate_diff,
    in_caller_context,
    get_content_from_generator,
    normalize_project,
    record_index_project,
)
from ...base_indexer_toolkit import IndexTools
from ....runtime.utils.auth_refresh import platform_token_fetcher
from ...code_indexer_toolkit import CodeIndexerToolkit
from ...utils import normalize_base_url
from ...utils.available_tools_decorator import extend_with_parent_available_tools
from ...utils.tool_prompts import EDIT_FILE_DESCRIPTION, UPDATE_FILE_PROMPT_NO_PATH
from ...utils.text_operations import apply_line_slice
from ...utils.file_metadata import guard_text_read
from ...utils.tool_groups import tool_group, with_tool_groups

logger = logging.getLogger(__name__)

PAGING = AdoSearchPaging(default_top=5, max_top=1000, max_skip=1000)

SEARCH_HINTS = SearchIndexHints(
    filter_not_indexed="Only branches listed under Searchable branches are indexed; check the branch filter.",
)

SNIPPET_CONTEXT_LINES = 2
MAX_SNIPPETS_PER_FILE = 3
MAX_SNIPPET_CHARS = 400
MAX_FILES_FETCHED_FOR_SNIPPETS = PAGING.default_top
SNIPPET_READ_TAIL_MARGIN_CHARS = 4000
SNIPPET_FETCH_WORKERS = 4
PATH_GLOB_CHARACTERS = re.compile(r"[*?]")
WHITESPACE = re.compile(r"\s")


def build_inline_path_filter(path: Optional[str]) -> Optional[str]:
    """Return an inline `path:` search token for a glob path, or None for a literal path.

    The Code Search `Path` facet matches values literally, so `*`/`?` only act as
    wildcards when sent through the query parser as an inline `path:` token.
    """
    if not path or not PATH_GLOB_CHARACTERS.search(path):
        return None
    pattern = path.lstrip("/")
    if WHITESPACE.search(pattern):
        pattern = f'"{pattern}"'
    return f"path:{pattern}"


def _relabel_guidance_offset_limit(result: Any) -> Any:
    """Rewrite over-limit guidance's start_line/end_line params to offset/limit.

    The shared guard helper advertises start_line/end_line, but ADO's read_file
    tool takes offset/limit — relabel so a caller's retry uses valid arg names.
    Non-guidance results (plain str) pass through unchanged.
    """
    if not isinstance(result, dict):
        return result
    instr = result.get("instruction_for_readFile")
    if not isinstance(instr, dict) or not instr.get("first_class_params"):
        return result
    total_lines = result.get("total_lines")
    range_hint = f"Valid range 1..{total_lines}. " if total_lines else ""
    instr["first_class_params"] = {
        "offset": (
            f"integer (1-indexed, inclusive) — first line to read. "
            f"{range_hint}Omit to read from the beginning."
        ),
        "limit": (
            "integer — maximum number of lines to return from offset. "
            "Omit to read to the end."
        ),
    }
    return result


def normalize_repositories(value: Any) -> List[str]:
    """Coerce a toolkit `repository_id` setting into a de-duplicated list of names.

    Configurations stored before multi-repo support hold a single string.
    """
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    repositories = []
    for item in value:
        item = str(item).strip()
        if item and item not in repositories:
            repositories.append(item)
    return repositories


def _resolve_repository(
        client: GitClient, project: str, repository_id: str, base_branch: str, active_branch: str
) -> Dict[str, Optional[str]]:
    """Verify access to a repository and resolve its usable base/active branches."""
    repository = client.get_repository(repository_id, project=project)

    def branch_exists(branch_name):
        try:
            branch = client.get_branch(
                repository_id=repository_id, name=branch_name, project=project
            )
            return branch is not None
        except Exception:
            return False

    base_branch_exists = bool(base_branch) and branch_exists(base_branch)
    active_branch_exists = bool(active_branch) and branch_exists(active_branch)

    if not base_branch_exists and not active_branch_exists:
        raise ToolException(
            f"Neither the base branch '{base_branch}' nor the active branch "
            f"'{active_branch}' exist in repository '{repository_id}'. "
            "Please check the branch names in the toolkit configuration."
        )
    if not base_branch_exists:
        logger.warning(
            f"The base branch '{base_branch}' does not exist in repository "
            f"'{repository_id}'; falling back to active branch '{active_branch}'."
        )
        base_branch = active_branch
    if not active_branch_exists:
        logger.warning(
            f"The active branch '{active_branch}' does not exist in repository "
            f"'{repository_id}'; falling back to base branch '{base_branch}'."
        )
        active_branch = base_branch

    owner = getattr(repository, "project", None)
    return {
        "searchable_name": getattr(repository, "name", None) or repository_id,
        "repository_ids": {value for value in (repository_id, getattr(repository, "id", None),
                                               getattr(repository, "name", None)) if value},
        "project_name": getattr(owner, "name", None),
        "base_branch": base_branch,
        "active_branch": active_branch,
    }


class GitChange:
    """
    Custom GitChange class introduced because not found in azure.devops.v7_0.git.models
    """

    def __init__(self, change_type, item_path, content=None, content_type="rawtext"):
        self.changeType = change_type
        self.item = {"path": item_path}
        if content and content_type:
            self.newContent = {"content": content, "contentType": content_type}
        else:
            self.newContent = None

    def to_dict(self):
        change_dict = {"changeType": self.changeType, "item": self.item}
        if self.newContent:
            change_dict["newContent"] = self.newContent
        return change_dict


_PR_CHANGES_PAGE = 2000  # API maximum for get_pull_request_iteration_changes
_BINARY_DIFF = "Binary file, diff not shown"
_BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tif", ".tiff", ".psd",
    ".zip", ".gz", ".tgz", ".7z", ".rar", ".tar", ".jar", ".war", ".nupkg", ".whl",
    ".dll", ".exe", ".so", ".dylib", ".pdb", ".lib", ".a", ".o", ".obj", ".class", ".pyc",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".woff", ".woff2", ".ttf", ".otf", ".eot", ".mp3", ".mp4", ".wav", ".avi", ".mov", ".bin",
})


def _is_binary_path(path: str) -> bool:
    return splitext(path or "")[1].lower() in _BINARY_EXTENSIONS


def _change_kinds(change_type: Optional[str]) -> set:
    # ADO joins combined changes, e.g. "edit, rename"
    return {kind.strip() for kind in (change_type or "").lower().split(",")}


def _path_matches(path: str, patterns: List[str]) -> bool:
    """Case-insensitive glob match; `*` also crosses `/`, so `*.cs` matches at any depth.

    `[` is literal, so route folders like `src/pages/[id]/*` match as written.
    """
    path = (path or "").lstrip("/").lower()
    return any(fnmatch(path, pattern.lstrip("/").lower().replace("[", "[[]")) for pattern in patterns)


def _pr_file_matches(entry: dict, include_patterns, exclude_patterns, change_types) -> bool:
    if include_patterns and not _path_matches(entry["path"], include_patterns):
        return False
    if exclude_patterns and _path_matches(entry["path"], exclude_patterns):
        return False
    if change_types:
        if not _change_kinds(entry["change_type"]) & {kind.lower() for kind in change_types}:
            return False
    return True


class ArgsSchema(Enum):
    NoInput = create_model("NoInput")
    BranchName = create_model(
        "BranchName",
        branch_name=(
            str,
            Field(description="The name of the branch, e.g. `my_branch`."),
        ),
    )
    GetPR = create_model(
        "GetPR",
        pull_request_id=(
            str,
            Field(description="The PR number as a string, e.g. `12`"),
        ),
    )
    ListPRFiles = create_model(
        "ListPRFiles",
        pull_request_id=(
            str,
            Field(description="The PR number as a string, e.g. `12`"),
        ),
        include_diff=(
            bool,
            Field(
                default=True,
                description=(
                    "Set to false to get only the path and change type of each file, without downloading any content."
                    " On a large PR, list the files first with false, then ask for the diffs of the files you need."
                ),
            ),
        ),
        include_patterns=(
            Optional[List[str]],
            Field(
                default=None,
                description=(
                    "Keep only files whose path matches one of these glob patterns, e.g. `[\"*.cs\", \"src/api/**\"]`."
                    " Case-insensitive; the leading `/` of the path is optional; `[` and `]` match literally."
                ),
            ),
        ),
        exclude_patterns=(
            Optional[List[str]],
            Field(
                default=None,
                description=(
                    "Drop files whose path matches one of these glob patterns, e.g. `[\"*.lock\", \"*.min.js\"]`."
                    " An exclude wins over an include."
                ),
            ),
        ),
        change_types=(
            Optional[List[Literal["add", "edit", "delete", "rename"]]],
            Field(default=None, description="Keep only files with these change types. Empty means all."),
        ),
        max_files=(
            int,
            Field(default=50, ge=1, description="Return at most this many files, after filtering."),
        ),
        offset=(
            int,
            Field(
                default=0,
                ge=0,
                description="Skip this many files, after filtering. When `has_more` is true, pass the returned `next_offset` to read the next page.",
            ),
        ),
        max_diff_lines=(
            int,
            Field(default=500, ge=0, description="Cut each diff after this many lines. 0 means no limit."),
        ),
    )
    ListFilesModel = create_model(
        "ListFilesModel",
        directory_path=(
            Optional[str],
            Field(
                default="",
                description=(
                    "The path of the directory, e.g. `some_dir/inner_dir`."
                    " Only input a string, do not include the parameter name."
                ),
            ),
        ),
        branch_name=(
            Optional[str],
            Field(
                default=None,
                description=(
                    "Repository branch. If None then active branch will be selected."
                ),
            ),
        ),
    )
    CreateBranchName = create_model(
        "CreateBranchName",
        branch_name=(
            str,
            Field(description="The name of the branch, e.g. `my_branch`."),
        ),
    )
    ReadFile = create_model(
        "ReadFile",
        file_path=(
            str,
            Field(
                description=(
                    "The full file path of the file you would like to read where the "
                    "path must NOT start with a slash, e.g. `some_dir/my_file.py`."
                )
            ),
        ),
        branch=(
            str,
            Field(
                description=(
                    "Branch to be used for read file operation."
                )
            ),
        ),
        offset=(
            Optional[int],
            Field(
                default=None,
                ge=1,
                description=(
                    "Starting line number (1-indexed, inclusive). "
                    "When provided, reading starts from this line. "
                    "Use together with 'limit' to read a specific range."
                )
            ),
        ),
        limit=(
            Optional[int],
            Field(
                default=None,
                ge=1,
                description=(
                    "Maximum number of lines to return from the offset. "
                    "If not provided, returns all lines from offset to end of file."
                )
            ),
        ),
    )
    CreateFile = create_model(
        "CreateFile",
        branch_name=(
            Optional[str],
            Field(description="The name of the branch, e.g. `my_branch`.", default=None),
        ),
        file_path=(str, Field(description="Path of a file to be created.")),
        file_contents=(
            str,
            Field(description="Content of a file to be put into chat."),
        ),
    )
    UpdateFile = create_model(
        "UpdateFile",
        branch_name=(
            str,
            Field(description="The name of the branch, e.g. `my_branch`.")
        ),
        file_path=(
            str,
            Field(description="Path of a file to be updated."),
        ),
        update_query=(
            str,
            Field(description=UPDATE_FILE_PROMPT_NO_PATH, json_schema_extra={'multiline': True}),
        ),
    )
    AppendFile = create_model(
        "AppendFile",
        branch_name=(str, Field(description="The name of the branch, e.g. `my_branch`.")),
        file_path=(str, Field(description="Path of an existing file.")),
        content=(
            str,
            Field(
                min_length=1,
                description="Text to add at the end of the file. It starts on a new line.",
                json_schema_extra={'multiline': True},
            ),
        ),
    )
    OverwriteFile = create_model(
        "OverwriteFile",
        branch_name=(str, Field(description="The name of the branch, e.g. `my_branch`.")),
        file_path=(str, Field(description="Path of an existing file.")),
        content=(
            str,
            Field(
                min_length=1,
                description="The complete new content. Everything now in the file is replaced.",
                json_schema_extra={'multiline': True},
            ),
        ),
    )
    DeleteFile = create_model(
        "DeleteFile",
        branch_name=(str, Field(description="The name of the branch, e.g. `my_branch`.")),
        file_path=(
            str,
            Field(
                description=(
                    "The full file path of the file you would like to delete"
                    " where the path must NOT start with a slash, e.g."
                    " `some_dir/my_file.py`. Only input a string,"
                    " not the param name."
                )
            ),
        ),
    )
    CommentOnPullRequest = create_model(
        "CommentOnPullRequest",
        comment_query=(Optional[str], Field(
            description="Follow the required formatting. Example: '1\n\nThis is a test comment' (PR number and comment)",
            examples=["1\n\nThis is a test comment"])),
        pull_request_id=(Optional[int], Field(description="ID of pull request as integer.")),
        inline_comments=(
            Optional[list],
            Field(
                description="""List of comments, where each comment is a dictionary specifying details about the comment,
                e.g. [{'file_path': 'src/main.py', 'comment_text': 'Logic needs improvement', 'right_line': 20}]""",
                default=None,
                examples=[
                    {
                        "file_path": "src/main.py",
                        "comment_text": "This logic needs improvement.",
                        "left_line": 20,
                        "right_line": None,
                        "left_range": None,
                        "right_range": (35, 37),
                    },
                    {
                        "file_path": "src/utils.py",
                        "comment_text": "Please review this addition.",
                        "left_line": None,
                        "right_line": 45,
                        "left_range": None,
                        "right_range": None,
                    },
                ],
            ),
        ),
    )
    GetWorkItems = create_model(
        "GetWorkItems",
        pull_request_id=(
            int,
            Field(description="The PR number as an integer, e.g. `12`"),
        ),
    )
    CreatePullRequest = create_model(
        "CreatePullRequest",
        pull_request_title=(str, Field(description="Title of the pull request")),
        pull_request_body=(str, Field(description="Body of the pull request")),
        target_branch=(
            str,
            Field(description="The name of the target branch, e.g. `my_branch`."),
        ),
        source_branch=(
            str,
            Field(description="The name of the source branch, e.g. `feature_branch`."),
        )
    )
    AddPullRequestTags = create_model(
        "AddPullRequestTags",
        pull_request_id=(int, Field(description="The PR number as an integer, e.g. `12`")),
        tags=(
            List[str],
            Field(description="Names of the tags to add, e.g. ['backend', 'needs-review']", min_length=1),
        ),
    )
    GetCommits = create_model(
        "GetCommits",
        sha=(
            Optional[str],
            Field(
                description="The commit SHA to start listing commits from. If not provided, the default branch is used.",
                default=None
            ),
        ),
        path=(
            Optional[str],
            Field(
                description="The file path to filter commits by. Only commits affecting this path will be returned.",
                default=None
            ),
        ),
        since=(
            Optional[str],
            Field(
                description="Only commits after this date will be returned. Use ISO 8601 format (e.g., '2023-01-01T00:00:00Z').",
                default=None
            ),
        ),
        until=(
            Optional[str],
            Field(
                description="Only commits before this date will be returned. Use ISO 8601 format (e.g., '2023-12-31T23:59:59Z').",
                default=None
            ),
        ),
        author=(
            Optional[str],
            Field(
                description=(
                    "The author of the commits. Can be a username (string)"
                ), default=None
            ),
        ),
    )
    SearchCode = create_model(
        "SearchCode",
        query=(
            str,
            Field(
                description=(
                    "Text to search for. Supports Azure DevOps code search syntax: "
                    "`path:src/**/utils` to scope to a path (`**` spans segments), "
                    "`file:queueRegister*` by file name, `ext:py` by extension, and "
                    "code type filters such as `class:`, `def:`, `ref:`, `method:`, "
                    "`comment:`, `strlit:`, `namespace:`. Code type filters only work "
                    "for C#, C, C++, Java and VB.NET files - use plain text for any "
                    "other language. Quote arguments containing spaces."
                )
            ),
        ),
        branch=(
            Optional[str],
            Field(
                default=None,
                description=(
                    "Restrict results to a branch. Only the repository default branch is "
                    "indexed unless more branches were opted in via Searchable branches, "
                    "so leave unset unless you know the branch is indexed."
                ),
            ),
        ),
        path=(
            Optional[str],
            Field(
                default=None,
                description=(
                    "Restrict results to a repository path. A literal path such as "
                    "`/src/services` matches that folder's whole subtree by whole "
                    "folder names (`test` does not match `testcode`). Globs are "
                    "supported: `*` and `**` both match across folders, e.g. "
                    "`/testcode/**` or `src/**/utils` (a folder named utils nested "
                    "below src, at least one folder deep). Combined with a `path:` "
                    "in query, both must match."
                ),
            ),
        ),
        top=(
            Optional[int],
            Field(
                default=PAGING.default_top,
                ge=1,
                le=PAGING.max_top,
                description=(
                    f"Maximum number of files to return (default {PAGING.default_top}, "
                    f"service maximum {PAGING.max_top}). Keep this small - each result "
                    "carries code snippets."
                ),
            ),
        ),
        skip=(
            Optional[int],
            Field(
                default=0,
                ge=0,
                le=PAGING.max_skip,
                description=(
                    f"Number of files to skip for paging. Azure DevOps rejects values "
                    f"above {PAGING.max_skip}, which caps total reachable results."
                ),
            ),
        ),
        include_snippets=(
            Optional[bool],
            Field(
                default=True,
                description=(
                    "Include matched code snippets. Set false for a lighter response "
                    "listing only file paths and match counts."
                ),
            ),
        ),
    )


class ReposApiWrapper(AdoProjectScope, CodeIndexerToolkit):
    index_source_type = "ado_repos"
    # ADO Configuration fields (from AdoConfiguration)
    organization_url: Optional[str] = None
    project: Optional[str] = None
    token: Optional[SecretStr] = None
    # Sign in with Microsoft (#7922): the access token Main injected and the credential it renews through
    access_token: Optional[SecretStr] = None
    configuration_uuid: Optional[str] = None

    # Repositories of the configured project the toolkit may use; empty means any of them
    repositories: List[str] = []

    # Repository currently bound to the call in flight, plus its resolved branches
    repository_id: Optional[str] = None
    searchable_repository_name: Optional[str] = None
    base_branch: Optional[str] = None
    active_branch: Optional[str] = None

    # EliteA instance
    elitea: Optional[Any] = None

    # Client instance - marked as exclude=True
    ado_client_instance: Optional[GitClient] = Field(default=None, exclude=True)

    # Reuse common file helpers from BaseCodeToolApiWrapper
    _excluded_file_operations: ClassVar[set] = {'edit_file'}
    edit_file = BaseCodeToolApiWrapper.edit_file

    _file_content_cache: Dict[tuple, str] = PrivateAttr(default_factory=dict)

    _search_client_instance: Optional[Any] = PrivateAttr(default=None)

    # Per (project, repository) resolved state: {searchable_name, base_branch, active_branch}
    _repo_state: Dict[tuple, Dict[str, Optional[str]]] = PrivateAttr(default_factory=dict)
    # Branches as configured on the toolkit, before any per-repository fallback
    _configured_base_branch: Optional[str] = PrivateAttr(default=None)
    _configured_active_branch: Optional[str] = PrivateAttr(default=None)

    # Tools that operate on the project or the vector store rather than on a repository
    _repo_agnostic_tools: ClassVar[set] = {
        "list_repositories",
        IndexTools.LIST_INDEXES.value,
        IndexTools.SEARCH_INDEX.value,
        IndexTools.STEPBACK_SEARCH_INDEX.value,
        IndexTools.STEPBACK_SUMMARY_INDEX.value,
        IndexTools.REMOVE_INDEX.value,
    }

    class Config:
        arbitrary_types_allowed = True

    @model_validator(mode="before")
    @classmethod
    def validate_toolkit(cls, values):
        from langchain_core.utils import get_from_dict_or_env

        # Get ADO configuration values
        organization_url = normalize_base_url(
            get_from_dict_or_env(values, ["organization_url"], "ADO_ORGANIZATION_URL", default=None)
        )
        # Optional: get_from_dict_or_env() raises when neither source holds a value
        project = normalize_project(values.get("project") or environ.get("ADO_PROJECT"))
        access_token = values.get("access_token")
        # A signed-in login replaces the PAT: never fall back to an ADO_TOKEN from the environment then
        token = None if access_token else get_from_dict_or_env(values, ["token"], "ADO_TOKEN", default=None)

        # Get repository-specific values
        # Read the repositories straight from the payload: get_from_dict_or_env() stringifies
        # lists and raises when neither the payload nor the environment holds a value
        repositories = normalize_repositories(
            values.get("repositories")
            or values.get("repository_id")
            or environ.get("ADO_REPOSITORY_ID")
        )
        base_branch = get_from_dict_or_env(values, ["base_branch"], "ADO_BASE_BRANCH", default="main")
        active_branch = get_from_dict_or_env(values, ["active_branch"], "ADO_ACTIVE_BRANCH", default="main")

        if not organization_url:
            raise ToolException("Parameter organization_url is required.")
        # The repositories are an allowlist of the configured project; without one they would
        # silently restrict nothing
        if repositories and not project:
            raise ToolException(
                "Repositories can only be configured together with a project: set the project "
                "they belong to, or clear the repositories."
            )

        # Built before the instance exists: the run's refresher comes from the payload, as for the other wrappers
        credentials = ado_credentials(
            organization_url, token=token, access_token=access_token,
            fetch=platform_token_fetcher(values.get("elitea"), values.get("configuration_uuid")))

        # A single configured repository is bound and validated up front so that
        # misconfiguration surfaces at toolkit creation. With several (or zero)
        # repositories the target is only known per call, so validation is deferred.
        repository_id = repositories[0] if len(repositories) == 1 and project else None

        try:
            # Initialize ADO Git client
            ado_client = GitClient(base_url=organization_url, creds=credentials)
            values["ado_client_instance"] = ado_client

            if repository_id:
                resolved = _resolve_repository(
                    ado_client, project, repository_id, base_branch, active_branch
                )
                values["searchable_repository_name"] = resolved["searchable_name"]
                base_branch = resolved["base_branch"]
                active_branch = resolved["active_branch"]

        except Exception as e:
            if isinstance(e, ToolException):
                raise
            raise ToolException(f"Failed to connect to Azure DevOps: {e}")

        # Update values with configuration
        values["organization_url"] = organization_url
        values["project"] = project
        values["token"] = token
        values["repositories"] = repositories
        values["repository_id"] = repository_id
        values["base_branch"] = base_branch
        values["active_branch"] = active_branch

        return super().validate_toolkit(values)

    @model_validator(mode="after")
    def capture_configured_branches(self):
        """Remember the configured branches; binding overwrites the effective ones."""
        if self._configured_base_branch is None:
            self._configured_base_branch = self.base_branch
        if self._configured_active_branch is None:
            self._configured_active_branch = self.active_branch
        # A repository is only bound up front together with the configured project
        state_key = (self.project, self.repository_id)
        if self.repository_id and state_key not in self._repo_state:
            self._repo_state[state_key] = {
                "searchable_name": self.searchable_repository_name or self.repository_id,
                "base_branch": self.base_branch,
                "active_branch": self.active_branch,
            }
        return self

    def _ensure_repo_state(self, repository_id: str) -> Dict[str, Optional[str]]:
        """Resolve (and cache) the searchable name and usable branches of a repository."""
        project = self._project()
        state_key = (project, repository_id)
        state = self._repo_state.get(state_key)
        if state is not None:
            return state
        try:
            state = _resolve_repository(
                self._client,
                project,
                repository_id,
                self._configured_base_branch,
                self._configured_active_branch,
            )
        except ToolException:
            raise
        except Exception as e:
            raise ToolException(f"Failed to access repository '{repository_id}': {e}")
        self._repo_state[state_key] = state
        return state

    def _bind_repository(self, repository_id: Optional[str]) -> None:
        """Point the wrapper at the repository a single tool call targets."""
        # The configured repositories belong to the configured project; another project
        # has no allowlist and no default repository.
        configured = (self.repositories or []) if self._targets_configured_project() else []
        if not repository_id:
            if configured:
                repository_id = configured[0]
            else:
                scope = (
                    "this toolkit is not configured with any repository"
                    if self._targets_configured_project()
                    else f"the configured repositories do not belong to project '{self._project()}'"
                )
                raise ToolException(
                    f"Parameter 'repository_id' is required: {scope}. Use 'list_repositories' "
                    f"to discover the repositories of project '{self._project()}'."
                )
        elif configured and repository_id not in configured:
            raise ToolException(
                f"Repository '{repository_id}' is not available in this toolkit. "
                f"Configured repositories: {', '.join(configured)}."
            )

        state = self._ensure_repo_state(repository_id)
        # The call may name the configured project by its ID, which only the repository reveals
        if self.repositories and not configured and self._owned_by_configured_project(state) \
                and not state.get("repository_ids", set()) & set(self.repositories):
            raise ToolException(
                f"Repository '{repository_id}' is not available in this toolkit. "
                f"Configured repositories: {', '.join(self.repositories)}."
            )
        self.repository_id = repository_id
        self.searchable_repository_name = state["searchable_name"]
        self.base_branch = state["base_branch"]
        self.active_branch = state["active_branch"]

    def _owned_by_configured_project(self, state: Dict[str, Any]) -> bool:
        owner, configured = state.get("project_name"), normalize_project(self.project)
        return bool(owner and configured) and owner.casefold() == configured.casefold()

    def run(self, mode: str, *args: Any, **kwargs: Any):
        # index_data keeps its target arguments, so the index records what it was built from
        project = record_index_project(self, mode, kwargs)
        if mode == IndexTools.INDEX_DATA.value:
            repository_id = kwargs.get("repository_id")
        else:
            repository_id = kwargs.pop("repository_id", None)
        with self._project_scope(project):
            if mode in self._repo_agnostic_tools:
                return super().run(mode, *args, **kwargs)

            previous = (
                self.repository_id,
                self.searchable_repository_name,
                self.base_branch,
                self.active_branch,
            )
            self._bind_repository(repository_id)
            try:
                return super().run(mode, *args, **kwargs)
            finally:
                (
                    self.repository_id,
                    self.searchable_repository_name,
                    self.base_branch,
                    self.active_branch,
                ) = previous

    def _index_target_metadata(self, target: Dict[str, str]) -> Dict[str, str]:
        repository = self.searchable_repository_name or self.repository_id
        return {"repository": f"{self._project()}/{repository}"} if repository else {}

    def _code_web_url(self, repository: str, branch: str, path: str = "") -> Optional[str]:
        project, _, repo = repository.partition("/")
        if not (project and repo):
            return None
        query = {"path": f"/{path.lstrip('/')}", "version": f"GB{branch}"} if path else {"version": f"GB{branch}"}
        return web_url(web_base(self.organization_url), encode_ref(project), "_git", encode_ref(repo), query=query)

    def _base_loader(self, *args, project=None, repository_id=None, **kwargs):
        # run() already resolved both; they only ride along to be recorded with the index
        return self._load_in_project(lambda: super(ReposApiWrapper, self)._base_loader(*args, **kwargs))

    def _repo_arg(self) -> Dict[str, tuple]:
        """The per-call repository argument, required only when no repository is configured."""
        configured = list(self.repositories or [])
        if configured:
            default_hint = (
                f"defaults to the only configured repository '{configured[0]}'"
                if len(configured) == 1
                else f"defaults to '{configured[0]}', so name a repository explicitly to work "
                     f"on any of the others ({', '.join(configured[1:])})"
            )
            # A plain string rather than an enum of the configured repositories: those only
            # bind the configured project, and _bind_repository enforces them there.
            return {
                "repository_id": (
                    Optional[str],
                    Field(default=None, description=f"Target repository. Optional - {default_hint}. "
                                                    "Required when the call targets another project."),
                )
            }
        if not self.project:
            # toolkit_config_schema() previews these arguments from an unvalidated instance that
            # knows neither the project nor the repositories, so it must not claim requiredness.
            return {
                "repository_id": (
                    Optional[str],
                    Field(
                        default=None,
                        description="Target repository ID or name. Defaults to the first "
                                    "repository of the toolkit, and is required when the toolkit "
                                    "configures none.",
                    ),
                )
            }
        return {
            "repository_id": (
                str,
                Field(
                    description="Target repository ID or name. Required because this toolkit "
                                "has no configured repositories - use 'list_repositories' to "
                                "discover them.",
                ),
            )
        }

    def _with_repo(self, args_schema):
        """Extend a tool args schema with the per-call repository argument."""
        return create_model(args_schema.__name__, __base__=args_schema, **self._repo_arg())

    def _index_tool_params(self):
        return {**super()._index_tool_params(), **self._repo_arg(), **self._project_field()}

    # Expose ADO Git client via property
    @property
    def _client(self) -> GitClient:
        """Access to ADO Git client methods"""
        return self.ado_client_instance

    @tool_group('read')
    def list_repositories(self) -> str:
        """
        Lists the repositories this toolkit can operate on, with their default branch.

        Use it to find the value for the `repository_id` argument of the other tools.

        Returns:
            str: JSON array of repositories (name, id, default_branch).
        """
        try:
            repositories = self._client.get_repositories(project=self._project())
        except Exception as e:
            msg = f"Error during attempt to fetch the list of repositories: {str(e)}"
            logger.error(msg)
            raise ToolException(msg)

        configured = set(self.repositories or [])
        payload = [
            {
                "name": repository.name,
                "id": repository.id,
                "default_branch": (getattr(repository, "default_branch", None) or "").replace(
                    "refs/heads/", ""
                ),
            }
            for repository in repositories
            if not configured or repository.name in configured or repository.id in configured
        ]
        return dumps(payload)

    def _get_commits(self, file_path: str, branch: str, top: int = None) -> List[GitCommitRef]:
        """
        Get commits for a specific file in a specific branch.

        Args:
            file_path (str): Path to the file in the repository.
            branch (str): Branch name to get commits from.
            top (int, optional): Maximum number of commits to return. Defaults to None.

        Returns:
            List[GitCommitRef]: List of commit references.
        """
        try:
            version_descriptor = GitVersionDescriptor(
                version=branch, version_type="branch"
            )
            commits = self._client.get_commits(
                repository_id=self.repository_id,
                project=self._project(),
                search_criteria=GitQueryCommitsCriteria(item_path=file_path,
                                                       item_version=version_descriptor, top=top if top else 100),
            )
            return commits
        except Exception as e:
            msg = f"Failed to get commits for file '{file_path}' on branch '{branch}': {str(e)}"
            logger.error(msg)
            raise ToolException(msg)

    def _file_commit_hash(self, file_path: str, branch: str) -> str:
        """Get the commit hash of the last commit that modified a file in a specific branch."""

        commits = self._get_commits(file_path, branch, top=1)
        if commits:
            return commits[0].commit_id
        else:
            return None

    def _get_files(
            self,
            path: str = "",
            branch: str = None,
            recursion_level: str = "Full",
    ) -> str:
        """Get list of files from a repository path and branch.

        Args:
            path (str): Path within the repository to list files from
            branch (str): Branch to get files from. Defaults to base_branch if None.
            recursion_level (str): OneLevel - includes immediate children, Full - includes all items, None - no recursion

        Returns:
            List[str]: List of file paths
        """
        return list(self._get_files_with_identity(path, branch, recursion_level))

    def _get_files_with_identity(
            self,
            path: str = "",
            branch: str = None,
            recursion_level: str = "Full",
    ) -> Dict[str, str]:
        """Map every file in a repository path and branch to its git blob object id.

        Args:
            path (str): Path within the repository to list files from
            branch (str): Branch to get files from. Defaults to base_branch if None.
            recursion_level (str): OneLevel - includes immediate children, Full - includes all items, None - no recursion

        Returns:
            Dict[str, str]: File path to git blob object id
        """
        branch = branch if branch else self.base_branch
        try:
            version_descriptor = GitVersionDescriptor(
                version=branch, version_type="branch"
            )
            items = self._client.get_items(
                repository_id=self.repository_id,
                project=self._project(),
                scope_path=path,
                recursion_level=recursion_level,
                version_descriptor=version_descriptor,
                include_content_metadata=True,
            )
        except Exception as e:
            msg = f"Failed to fetch files from directory due to an error: {str(e)}"
            logger.error(msg)
            raise ToolException(msg)
        blob_object_ids_by_path = {}
        while items:
            item = items.pop(0)
            if item.git_object_type == "blob":
                blob_object_ids_by_path[item.path] = item.object_id
        return blob_object_ids_by_path

    @tool_group('write')
    def set_active_branch(self, branch_name: str) -> str:
        """
        Equivalent to `git checkout branch_name` for this Agent.

        Parameters:
            branch_name (str): The name of the branch to be the current branch

        Returns:
            Error (as a string) if branch doesn't exist.
        """
        current_branches = [
            branch.name
            for branch in self._client.get_branches(
                repository_id=self.repository_id, project=self._project()
            )
        ]
        if branch_name in current_branches:
            self.active_branch = branch_name
            # Survive the per-call rebinding of the active repository
            self._repo_state[(self._project(), self.repository_id)]["active_branch"] = branch_name
            return f"Switched to branch `{branch_name}`"
        else:
            msg = (
                    f"Error {branch_name} does not exist, "
                    + f"in repo with current branches: {str(current_branches)}"
            )
            raise ToolException(msg)

    @tool_group('read')
    def list_branches_in_repo(self) -> str:
        """
        Fetches a list of all branches in the repository.

        Returns:
            str: A plaintext report containing the names of the branches.
        """
        try:
            branches = [
                branch.name
                for branch in self._client.get_branches(
                    repository_id=self.repository_id, project=self._project()
                )
            ]
            if branches:
                branches_str = "\n".join(branches)
                return (
                    f"Found {len(branches)} branches in the repository:"
                    f"\n{branches_str}"
                )
            else:
                return "No branches found in the repository"
        except Exception as e:
            msg = f"Error during attempt to fetch the list of branches: {str(e)}"
            logger.error(msg)
            raise ToolException(msg)

    @tool_group('read')
    def list_files(self, directory_path: str = "", branch_name: str = None) -> List[str]:
        """
        Recursively fetches files from a directory in the repo.

        Parameters:
            directory_path (str): Path to the directory
            branch_name (str): The name of the branch where the files to be received.

        Returns:
            List[str]: List of file paths, or an error message.
        """
        self.active_branch = branch_name if branch_name else self.active_branch
        return self._get_files(
            path=directory_path,
            branch=self.active_branch if self.active_branch else self.base_branch,
        )

    def parse_pull_request_comments(
            self, comment_threads: List[GitPullRequestCommentThread]
    ) -> List[dict]:
        """
        Extracts comments from each comment thread and puts them in a dictionary.

        Parameters:
            comment_threads (List[GitPullRequestCommentThread]): A list of comment threads associated with a pull request.

        Returns:
            List[dict]: A list of dictionaries with comment details.
        """
        parsed_comments = []
        for thread in comment_threads:
            for comment in thread.comments:
                parsed_comments.append(
                    {
                        "id": comment.id,
                        "author": comment.author.display_name,
                        "content": comment.content,
                        "published_date": comment.published_date.strftime(
                            "%Y-%m-%d %H:%M:%S %Z"
                        )
                        if comment.published_date
                        else None,
                        "status": thread.status if thread.status else None,
                    }
                )
        return parsed_comments

    @tool_group('read')
    def list_open_pull_requests(self) -> List[dict]:
        """
        Fetches all open pull requests from the Azure DevOps repository.

        Returns:
            A list of open pull requests. Empty list when there are none.
        """
        try:
            pull_requests = self._client.get_pull_requests(
                repository_id=self.repository_id,
                search_criteria=GitPullRequestSearchCriteria(
                    repository_id=self.repository_id, status="active"
                ),
                project=self._project(),
            )
        except Exception as e:
            msg = f"Error during attempt to get active pull request: {str(e)}"
            logger.error(msg)
            raise ToolException(msg)

        return self.parse_pull_requests(pull_requests) if pull_requests else []

    @tool_group('read')
    def get_pull_request(self, pull_request_id: str) -> str:
        """
        Fetches particular pull request from the Azure DevOps repository.

        Returns:
            str: A plaintext report containing PR by ID.
        """
        try:
            pull_request = self._client.get_pull_request_by_id(
                project=self._project(), pull_request_id=pull_request_id
            )
        except Exception as e:
            msg = f"Failed to find pull request with '{pull_request_id}' ID. Error: {e}"
            logger.error(msg)
            raise ToolException(msg)

        if pull_request:
            parsed_pr = self.parse_pull_requests(pull_request)
            return parsed_pr
        else:
            return f"Pull request with '{pull_request_id}' ID is not found"

    def parse_pull_requests(
            self, pull_requests: Union[GitPullRequest, List[GitPullRequest]]
    ) -> List[dict]:
        """
        Extracts title, description and number from each Pull Request and puts them in a dictionary
        Parameters:
            issues(List[GitPullRequest]): A list of ADO Repos  GitPullRequest objects
        Returns:
            List[dict]: A dictionary of Pull Request titles, descriptions, and numbers
        """
        if not isinstance(pull_requests, list):
            pull_requests = [pull_requests]

        parsed = []
        try:
            for pull_request in pull_requests:
                comment_threads: List[GitPullRequestCommentThread] = (
                    self._client.get_threads(
                        repository_id=self.repository_id,
                        pull_request_id=pull_request.pull_request_id,
                        project=self._project(),
                    )
                )

                commits: List[GitCommitRef] = self._client.get_pull_request_commits(
                    repository_id=self.repository_id,
                    project=self._project(),
                    pull_request_id=pull_request.pull_request_id,
                )

                commit_details = [
                    {"commit_id": commit.commit_id, "comment": commit.comment}
                    for commit in commits
                ]

                parsed.append(
                    {
                        "title": pull_request.title,
                        "description": pull_request.description or "",
                        "pull_request_id": pull_request.pull_request_id,
                        "commits": commit_details,
                        "comments": self.parse_pull_request_comments(comment_threads),
                        "source_branch": pull_request.source_ref_name,
                        "target_branch": pull_request.target_ref_name,
                    }
                )
        except Exception as e:
            msg = f"Failed to parse pull requests. Error: {str(e)}"
            logger.error(msg)
            raise ToolException(msg)

        return parsed

    @tool_group('read')
    def list_pull_request_diffs(
        self,
        pull_request_id: str,
        include_diff: bool = True,
        include_patterns: Optional[List[str]] = None,
        exclude_patterns: Optional[List[str]] = None,
        change_types: Optional[List[str]] = None,
        max_files: int = 50,
        offset: int = 0,
        max_diff_lines: int = 500,
    ) -> str:
        """
        Lists the files changed in a pull request, optionally with their diffs.

        Returns a JSON object: `files` (path, change_type, original_path for renames, diff), the counts
        `total_files` / `matched_files` / `returned_files`, `has_more` with the `next_offset` of the next page,
        and `errors` for files that could not be read (they still count towards the page).
        Filters (include/exclude glob patterns, change types) and paging (`offset`, `max_files`, 50 by default)
        are applied before any content is downloaded. Each diff is cut at `max_diff_lines` (500 by default).
        On a large PR, call it first with `include_diff: false` to see the paths, then ask for the diffs you need.
        """
        try:
            pull_request_id = int(pull_request_id)
        except Exception as e:
            raise ToolException(
                f"Passed argument is not INT type: {pull_request_id}.\nError: {str(e)}"
            )

        try:
            pr_iterations = self._client.get_pull_request_iterations(
                repository_id=self.repository_id,
                project=self._project(),
                pull_request_id=pull_request_id,
            )
            last_iteration_id = pr_iterations[-1].id
            change_entries = self._pull_request_change_entries(pull_request_id, last_iteration_id)
        except Exception as e:
            msg = f"Error during attempt to get Pull Request iterations and changes.\nError: {str(e)}"
            logger.error(msg)
            raise ToolException(msg)

        source_commit_id = pr_iterations[-1].source_ref_commit.commit_id
        target_commit_id = pr_iterations[-1].target_ref_commit.commit_id

        all_files = []
        for change in change_entries:
            item = change.additional_properties.get("item") or {}
            if item.get("isFolder"):
                continue
            original_path = change.additional_properties.get("originalPath")
            # A delete has no item path, only originalPath; the filters and the caller need the path (#7844)
            entry = {"path": item.get("path") or original_path,
                     "change_type": change.additional_properties.get("changeType")}
            if original_path:
                entry["original_path"] = original_path
            all_files.append(entry)

        matched = [
            entry for entry in all_files
            if _pr_file_matches(entry, include_patterns, exclude_patterns, change_types)
        ]
        page = matched[offset:offset + max_files]

        files, errors = [], []
        for entry in page:
            if include_diff:
                try:
                    entry.update(self._pull_request_file_diff(entry, target_commit_id, source_commit_id, max_diff_lines))
                except ToolException as e:
                    logger.error(f"Failed to get the diff of {entry['path']}: {e}")
                    errors.append({"path": entry["path"], "error": str(e)})
                    continue
            files.append(entry)

        return dumps({
            "pull_request_id": pull_request_id,
            "total_files": len(all_files),
            "matched_files": len(matched),
            "returned_files": len(files),
            "offset": offset,
            "has_more": offset + len(page) < len(matched),
            "next_offset": offset + len(page) if offset + len(page) < len(matched) else None,
            "files": files,
            "errors": errors,
        })

    def _pull_request_change_entries(self, pull_request_id: int, iteration_id: int) -> list:
        """All change entries of a PR iteration; the API returns at most 2000 per call."""
        entries, skip = [], 0
        while True:
            changes = self._client.get_pull_request_iteration_changes(
                repository_id=self.repository_id,
                project=self._project(),
                pull_request_id=pull_request_id,
                iteration_id=iteration_id,
                top=_PR_CHANGES_PAGE,
                skip=skip,
            )
            entries.extend(changes.change_entries or [])
            if not changes.next_skip or changes.next_skip <= skip:
                return entries
            skip = changes.next_skip

    def _pull_request_file_diff(self, entry: dict, target_commit_id: str, source_commit_id: str, max_diff_lines: int) -> dict:
        path, change_type = entry["path"], entry["change_type"]
        # it should reflects VersionControlChangeType enum,
        # but the model is not accessible in azure.devops.v7_0.git.models
        if "edit" not in _change_kinds(change_type):
            return {"diff": f"Change Type: {change_type}"}
        if _is_binary_path(path):
            return {"diff": _BINARY_DIFF}

        try:
            # an "edit, rename" keeps its old content under the original path
            base_content = self.get_file_content(target_commit_id, entry.get("original_path") or path)
        except ToolException as e:
            raise ToolException(f"Failed to process base file content: {e}")
        try:
            target_content = self.get_file_content(source_commit_id, path)
        except ToolException as e:
            raise ToolException(f"Failed to process target file content: {e}")
        if "\x00" in base_content[:8192] or "\x00" in target_content[:8192]:
            return {"diff": _BINARY_DIFF}

        diff_lines = generate_diff(base_content, target_content, path).splitlines(keepends=True)
        if max_diff_lines and len(diff_lines) > max_diff_lines:
            cut = len(diff_lines) - max_diff_lines
            diff = "".join(diff_lines[:max_diff_lines]) + f"... diff truncated ({cut:,} more lines)"
            return {"diff": diff, "diff_truncated": True}
        return {"diff": "".join(diff_lines), "diff_truncated": False}

    def download_file(self, path: str, branch: str = None):
        branch = branch or self.active_branch or self.base_branch
        version_descriptor = GitVersionDescriptor(
            version=branch, version_type="branch"
        )
        return b"".join(self._client.get_item_content(
            self.repository_id,
            path=path,
            project=self._project(),
            download=True,
            version_descriptor=version_descriptor
        ))

    def _file_cache_key(self, file_path: str, version: str) -> tuple:
        return (self._project(), self.repository_id, file_path, version)

    def get_file_content(self, commit_id, path):
        cache_key = self._file_cache_key(path, commit_id)
        cached = self._file_content_cache.get(cache_key)
        if cached is not None:
            return cached

        version_descriptor = GitVersionDescriptor(
            version=commit_id, version_type="commit"
        )
        try:
            content_generator = self._client.get_item_text(
                repository_id=self.repository_id,
                project=self._project(),
                path=path,
                version_descriptor=version_descriptor,
            )
            content = get_content_from_generator(content_generator)
        except Exception as e:
            msg = f"Failed to get item text. Error: {str(e)}"
            logger.error(msg)
            raise ToolException(msg)

        self._file_content_cache[cache_key] = content
        return content

    @tool_group('write')
    def create_branch(self, branch_name: str) -> str:
        """
        Create a new branch in Azure DevOps, and set it as the active bot branch.
        Equivalent to `git switch -c branch_name`.

        Parameters:
            branch_name (str): The name of the branch to be created.

        Returns:
            str: A plaintext success message or raises an exception if the branch already exists.
        """
        self.active_branch = (
            self.active_branch if self.active_branch else self.base_branch
        )
        new_branch_name = branch_name
        if bool(re.search(r"\s", new_branch_name)):
            return (
                f"Branch '{new_branch_name}' contains spaces. "
                "Please remove them or use special characters"
            )

        # Check if the branch already exists
        existing_branch = None
        try:
            existing_branch = self._client.get_branch(
                repository_id=self.repository_id,
                name=new_branch_name,
                project=self._project(),
            )
        except Exception:
            # expected exception
            pass

        if existing_branch:
            msg = f"Branch '{new_branch_name}' already exists."
            logger.error(msg)
            raise ToolException(msg)

        base_branch = self._client.get_branch(
            repository_id=self.repository_id,
            name=self.active_branch,
            project=self._project(),
        )

        try:
            ref_update = GitRefUpdate(
                name=f"refs/heads/{new_branch_name}",
                old_object_id="0000000000000000000000000000000000000000",
                new_object_id=base_branch.commit.commit_id,
            )
            ref_update_list = [ref_update]
            self._client.update_refs(
                ref_updates=ref_update_list,
                repository_id=self.repository_id,
                project=self._project(),
            )
            self.active_branch = new_branch_name
            return f"Branch '{new_branch_name}' created successfully, and set as current active branch."
        except Exception as e:
            msg = f"Failed to create branch. Error: {str(e)}"
            logger.error(msg)
            raise ToolException(msg)

    def _activate_write_branch(self, branch_name: Optional[str]) -> Optional[str]:
        """Make the branch active; the refusal text when it is the protected base branch, else None."""
        branch = branch_name or self.base_branch
        self.active_branch = branch
        if branch == self.base_branch:
            return (
                "You're attempting to commit directly to the "
                f"{self.base_branch} branch, which is protected. "
                "Please create a new branch and try again."
            )
        return None

    @tool_group('write')
    def create_file(self, file_path: str, file_contents: str, branch_name: str = None) -> str:
        """
        Creates a new file on the Azure DevOps repo
        Parameters:
            branch_name (str): The name of the branch where to create a file.
            file_path (str): The path of the file to be created
            file_contents (str): The content of the file to be created
        Returns:
            str: A success or failure message
        """
        if refusal := self._activate_write_branch(branch_name):
            return refusal
        try:
            # Check if file already exists
            try:
                self._client.get_item(
                    repository_id=self.repository_id,
                    project=self._project(),
                    path=file_path,
                    version_descriptor=GitVersionDescriptor(
                        version=self.active_branch, version_type="branch"
                    ),
                )
                return (
                    f"File already exists at `{file_path}` "
                    f"on branch `{self.active_branch}`. You must use "
                    "`update_file` to modify it."
                )
            except Exception:
                # Expected behavior, file shouldn't exist yet
                pass

            # Get the latest commit ID of the active branch to use as oldObjectId
            branch = self._client.get_branch(
                repository_id=self.repository_id,
                project=self._project(),
                name=self.active_branch,
            )
            if (
                    branch is None
                    or not hasattr(branch, "commit")
                    or not hasattr(branch.commit, "commit_id")
            ):
                return (
                    f"Branch `{self.active_branch}` does not exist or has no commits."
                )

            latest_commit_id = branch.commit.commit_id

            change = GitChange("add", file_path, file_contents).to_dict()

            ref_update = GitRefUpdate(
                name=f"refs/heads/{self.active_branch}", old_object_id=latest_commit_id
            )
            new_commit = GitCommit(comment=f"Create {file_path}", changes=[change])
            push = GitPush(commits=[new_commit], ref_updates=[ref_update])
            self._client.create_push(
                push=push, repository_id=self.repository_id, project=self._project()
            )
            # Invalidate cached content for this file on this branch
            self._file_content_cache.pop(self._file_cache_key(file_path, self.active_branch), None)
            return f"Created file {file_path}"
        except Exception as e:
            msg = f"Unable to create file due to error:\n{str(e)}"
            logger.error(msg)
            raise ToolException(msg)

    def _read_file(self, file_path: str, branch: str, offset: Optional[int] = None, limit: Optional[int] = None, **kwargs) -> str:
        """
        Read a file from this agent's branch, defined by self.active_branch,
        which supports PR branches in Azure DevOps.
        Parameters:
            file_path(str): the file path
            branch(str): repository branch
            offset(int, optional): starting line number (1-indexed, inclusive).
                When provided, only lines from this position are returned.
            limit(int, optional): maximum number of lines to return from offset.
                If not provided, returns all lines from offset to end of file.
            **kwargs: Additional parameters for forward compatibility
        Returns:
            str: The file decoded as a string (optionally sliced by line range),
                 or an error message if not found
        """
        self.active_branch = (branch or
                              self.active_branch if self.active_branch else self.base_branch
                              )

        # Validate offset and limit when provided
        if offset is not None and offset < 1:
            raise ToolException(
                f"Invalid offset={offset}: must be a positive integer (1-indexed)."
            )
        if limit is not None and limit < 1:
            raise ToolException(
                f"Invalid limit={limit}: must be a positive integer."
            )

        try:
            cache_key = self._file_cache_key(file_path, self.active_branch)
            decoded_content = self._file_content_cache.get(cache_key)

            if decoded_content is None:
                version_descriptor = GitVersionDescriptor(
                    version=self.active_branch, version_type="branch"
                )
                file_content = self._client.get_item_text(
                    repository_id=self.repository_id,
                    project=self._project(),
                    path=file_path,
                    version_descriptor=version_descriptor,
                )
                # Azure DevOps API returns a generator of bytes, it should be decoded
                decoded_content = "".join([chunk.decode("utf-8") for chunk in file_content])
                self._file_content_cache[cache_key] = decoded_content

            # Apply line slicing if offset or limit is specified
            if offset is not None or limit is not None:
                lines = decoded_content.splitlines(keepends=True)
                start = (offset - 1) if offset and offset > 0 else 0
                end = start + limit if limit else len(lines)
                return "".join(lines[start:end])

            return decoded_content
        except Exception as e:
            msg = (
                f"File not found `{file_path}` on branch "
                f"`{self.active_branch}`. Error: {str(e)}"
            )
            logger.error(msg)
            raise ToolException(msg)

    @tool_group('read')
    def read_file(self, file_path: str, branch: str,
                  offset: Optional[int] = None, limit: Optional[int] = None) -> Any:
        """
        Read a file from the given branch in Azure DevOps.

        Parameters:
            file_path(str): the file path
            branch(str): repository branch
            offset(int, optional): starting line number (1-indexed, inclusive) for a partial read.
            limit(int, optional): maximum number of lines to return from the offset.

        Returns:
            The file contents as a string, or a structured content_too_large
            guidance object (dict) if it exceeds the size limit.
        """
        # Fetch the full file via the uncapped internal reader (no slicing here) so
        # total_lines in any over-limit guidance reflects the whole file.
        full_content = self._read_file(file_path, branch)
        if not isinstance(full_content, str):
            return full_content

        content = full_content
        if offset is not None or limit is not None:
            # apply_line_slice only applies limit when offset is set — default
            # offset to 1 so a limit-only call reads from the start, not the
            # whole file.
            content = apply_line_slice(
                content, offset=offset if offset is not None else 1, limit=limit
            )

        requested = (
            f"offset={offset}, limit={limit}"
            if (offset is not None or limit is not None)
            else "full file read"
        )
        result = guard_text_read(content, file_path, requested=requested, full_content=full_content)
        # Relabel the shared helper's start_line/end_line guidance to this tool's
        # actual offset/limit params so a retry from the guidance is a valid call.
        return _relabel_guidance_offset_limit(result)

    def _latest_commit_id(self, branch: str) -> str:
        branch_obj = self._client.get_branch(
            repository_id=self.repository_id,
            project=self._project(),
            name=branch,
        )
        if branch_obj is None or not hasattr(branch_obj, 'commit') or not hasattr(branch_obj.commit, 'commit_id'):
            raise ToolException(f"Branch `{branch}` does not exist or has no commits.")
        return branch_obj.commit.commit_id

    def _write_file(self, file_path: str, content: str, branch: str = None, commit_message: str = None,
                    base_commit_id: str = None) -> str:
        """Write content to a file in Azure DevOps by creating an edit commit.

        This implementation follows the previous `update_file` behavior: it always
        performs an 'edit' change (does not create the file), gets the latest
        commit id for the branch and pushes a new commit containing the change.
        With base_commit_id, ADO refuses the push when the branch has moved on since that commit.
        """
        try:
            latest_commit_id = base_commit_id or self._latest_commit_id(branch)

            # Build edit change and push
            change = GitChange("edit", file_path, content).to_dict()

            ref_update = GitRefUpdate(name=f"refs/heads/{branch}", old_object_id=latest_commit_id)
            new_commit = GitCommit(comment=commit_message or ("Update " + file_path), changes=[change])
            push = GitPush(commits=[new_commit], ref_updates=[ref_update])

            self._client.create_push(push=push, repository_id=self.repository_id, project=self._project())
            # Invalidate cached content for this file on this branch
            self._file_content_cache.pop(self._file_cache_key(file_path, branch), None)
            return f"Updated file {file_path}"
        except ToolException:
            # Re-raise known tool exceptions
            raise
        except Exception as e:
            logger.error(f"Unable to write file {file_path}: {e}")
            raise ToolException(f"Unable to write file {file_path}: {str(e)}")

    @tool_group('write')
    def update_file(self, branch_name: str, file_path: str, update_query: str) -> str:
        """Updates a file with new content in Azure DevOps using OLD/NEW markers.

        Parameters:
            branch_name (str): The name of the branch where update the file.
            file_path (str): Path to the file for update.
            update_query(str): Contains the file contents required to be updated,
                wrapped in Git-style OLD/NEW blocks.

        Returns:
            A success or failure message
        """
        if refusal := self._activate_write_branch(branch_name):
            return refusal
        try:
            # Let edit_file handle parsing and content updates; this will call _read_file and _write_file.
            # For ADO, branch_name is used as branch; commit message is derived from file_path.
            return self.edit_file(
                file_path=file_path,
                file_query=update_query,
                branch=self.active_branch,
                commit_message=f"Update {file_path}",
            )
        except ToolException:
            raise
        except Exception as e:
            msg = f"Unable to update file due to error:\n{str(e)}"
            logger.error(msg)
            raise ToolException(msg)

    @tool_group('write')
    def append_file(self, branch_name: str, file_path: str, content: str) -> str:
        """Adds text at the end of an existing file in Azure DevOps. The current content is not needed.

        Parameters:
            branch_name (str): The name of the branch where the file is changed.
            file_path (str): Path of an existing file.
            content (str): Text to add. It starts on a new line.

        Returns:
            A success or failure message
        """
        if refusal := self._activate_write_branch(branch_name):
            return refusal
        if not content:
            raise ToolException("Nothing to append: content is empty.")
        try:
            # Read and push against one commit, past the read cache, so nobody else's change is lost
            # branch_name, not self.active_branch: parallel calls of one toolkit share the latter
            commit_id = self._latest_commit_id(branch_name)
            current = b"".join(self._client.get_item_content(
                repository_id=self.repository_id,
                project=self._project(),
                path=file_path,
                version_descriptor=GitVersionDescriptor(version=commit_id, version_type="commit"),
            )).decode("utf-8")
        except ToolException:
            raise
        except UnicodeDecodeError:
            raise ToolException(f"Unable to append to {file_path}: it is not a UTF-8 text file.")
        except Exception as e:
            msg = f"Unable to read file {file_path} on branch {branch_name}: {e}"
            logger.error(msg)
            raise ToolException(msg)
        separator = "" if not current or current.endswith("\n") else "\n"
        self._write_file(
            file_path, current + separator + content, branch_name, f"Append to {file_path}",
            base_commit_id=commit_id,
        )
        return f"Appended to file {file_path}"

    @tool_group('write')
    def overwrite_file(self, branch_name: str, file_path: str, content: str) -> str:
        """Replaces the entire content of an existing file in Azure DevOps. The old content is not needed.

        Use update_file to change only a part of a file, and create_file for a new one.

        Parameters:
            branch_name (str): The name of the branch where the file is changed.
            file_path (str): Path of an existing file.
            content (str): The complete new content.

        Returns:
            A success or failure message
        """
        if refusal := self._activate_write_branch(branch_name):
            return refusal
        if not content:
            raise ToolException("New content is empty. Use delete_file to remove the file.")
        self._write_file(file_path, content, branch_name, f"Overwrite {file_path}")
        return f"Overwrote file {file_path}"

    @tool_group('delete')
    def delete_file(self, branch_name: str, file_path: str) -> str:
        """
        Deletes a file from the repository in Azure DevOps.

        Parameters:
            branch_name (str): The name of the branch where the file will be deleted.
            file_path (str): The path of the file to delete.

        Returns:
            str: Success or failure message.
        """
        try:
            branch = self._client.get_branch(
                repository_id=self.repository_id, project=self._project(), name=branch_name
            )
            if not branch:
                return "Branch not found."

            current_commit_id = branch.commit.commit_id

            change = GitChange("delete", file_path).to_dict()

            new_commit = GitCommitRef(comment="Delete " + file_path, changes=[change])
            ref_update = GitRefUpdate(
                name="refs/heads/" + branch_name,
                old_object_id=current_commit_id,
                new_object_id=None,
            )
            push = GitPush(commits=[new_commit], ref_updates=[ref_update])
            self._client.create_push(
                push=push, repository_id=self.repository_id, project=self._project()
            )
            # Invalidate cached content for this file on this branch
            self._file_content_cache.pop(self._file_cache_key(file_path, branch_name), None)
            return "Deleted file " + file_path
        except Exception as e:
            msg = f"Unable to delete file due to error:\n{str(e)}"
            logger.error(msg)
            raise ToolException(msg)

    @tool_group('read')
    def get_work_items(self, pull_request_id: int):
        """
        Fetches a specific work item and its first 10 comments from Azure DevOps.
        Parameters:
            pull_request_id (int): The ID for Pull Request based on which to get Work Item
        Returns:
            dict: A dictionary containing the work item's title, description, comments as a string,
                and the username of the user who created the work item
        """
        try:
            work_items = self._client.get_pull_request_work_item_refs(
                repository_id=self.repository_id,
                pull_request_id=pull_request_id,
                project=self._project(),
            )

            work_item_ids = [work_item_ref.id for work_item_ref in work_items[:10]]
        except Exception as e:
            msg = f"Unable to get Work Items due to error:\n{str(e)}"
            logger.error(msg)
            raise ToolException(msg)
        return work_item_ids

    @tool_group('write')
    def comment_on_pull_request(self, comment_query: Optional[str] = None, pull_request_id: Optional[int] = None,
                                inline_comments: Optional[list] = None):
        """
        Adds a comment to a pull request in Azure DevOps. Supports both general pull request comments and inline comments.
        Parameters:
            comment_query (str, optional): A string which contains the pull request ID, two newlines, and the comment.
                Format: "1\n\nThis is a test comment" adds the comment "This is a test comment" to PR 1.
            pull_request_id (int, optional): ID of the pull request.
            comments (list, optional): A list of dictionaries, each specifying the details of inline comments.
                Format: [{ "comment_text": "This logic needs improvement.", "file_path": "src/main.py", "left_line": 20 }]
        Returns:
            str: A success or failure message.
        """
        try:
            if inline_comments:
                if not pull_request_id:
                    raise ValueError("`pull_request_id` must be provided when using `comments` for inline commenting.")

                results = []
                for comment_data in inline_comments:
                    file_path = comment_data["file_path"]
                    comment_text = comment_data["comment_text"]
                    left_line = comment_data.get("left_line")
                    right_line = comment_data.get("right_line")
                    left_range = comment_data.get("left_range")
                    right_range = comment_data.get("right_range")

                    left_file_start = None
                    left_file_end = None
                    right_file_start = None
                    right_file_end = None

                    if right_range:
                        if len(right_range) != 2:
                            raise ValueError("`right_range` must be a tuple (line_start, line_end)")
                        right_file_start = CommentPosition(line=right_range[0], offset=1)
                        right_file_end = CommentPosition(line=right_range[1], offset=1)
                    elif right_line:
                        right_file_start = CommentPosition(line=right_line, offset=1)
                        right_file_end = CommentPosition(line=right_line, offset=1)

                    if left_range:
                        if len(left_range) != 2:
                            raise ValueError("`left_range` must be a tuple (line_start, line_end)")
                        left_file_start = CommentPosition(line=left_range[0], offset=1)
                        left_file_end = CommentPosition(line=left_range[1], offset=1)
                    elif left_line:
                        left_file_start = CommentPosition(line=left_line, offset=1)
                        left_file_end = CommentPosition(line=left_line, offset=1)

                    if not (left_line or right_line or left_range or right_range):
                        raise ValueError(
                            "Comment must specify either `left_line`, `right_line`, `left_range`, or `right_range`.")

                    thread_context = CommentThreadContext(
                        file_path=file_path,
                        left_file_start=left_file_start,
                        left_file_end=left_file_end,
                        right_file_start=right_file_start,
                        right_file_end=right_file_end
                    )

                    comment = Comment(comment_type="text", content=comment_text)
                    comment_thread = GitPullRequestCommentThread(
                        comments=[comment],
                        status="active",
                        thread_context=thread_context
                    )

                    self._client.create_thread(
                        comment_thread=comment_thread,
                        repository_id=self.repository_id,
                        pull_request_id=pull_request_id,
                        project=self._project(),
                    )

                    result_message = f"Comment added to file '{file_path}'"

                    if right_range:
                        result_message += f" (right file lines {right_range[0]}-{right_range[1]})"
                    elif right_line:
                        result_message += f" (right file line {right_line})"

                    if left_range:
                        result_message += f" (left file lines {left_range[0]}-{left_range[1]})"
                    elif left_line:
                        result_message += f" (left file line {left_line})"

                    results.append(result_message)

                return f"Successfully added {len(results)} comments:\n" + "\n".join(results)
            elif comment_query:
                pull_request_id = int(comment_query.split("\n\n")[0])
                comment_text = comment_query[len(str(pull_request_id)) + 2:]

                comment = Comment(comment_type="text", content=comment_text)
                comment_thread = GitPullRequestCommentThread(
                    comments=[comment], status="active"
                )
                self._client.create_thread(
                    comment_thread,
                    repository_id=self.repository_id,
                    pull_request_id=pull_request_id,
                    project=self._project(),
                )
                return f"Commented on pull request {pull_request_id}"
            else:
                raise ValueError("Either `comment_query` or `comments` must be provided.")

        except ValueError as ve:
            msg = f"Invalid input parameters: {str(ve)}"
            logger.error(msg)
            raise ToolException(msg)
        except Exception as e:
            msg = f"An error occurred:\n{str(e)}"
            logger.error(msg)
            raise ToolException(msg)

    @tool_group('write')
    def create_pr(
            self, pull_request_title: str, pull_request_body: str, target_branch: str, source_branch: str
    ) -> str:
        """
        Creates a pull request in Azure DevOps from the active branch to the base branch mentioned in params.

        Parameters:
            pull_request_title (str): Title of the pull request.
            pull_request_body (str): Description/body of the pull request.
            target_branch (str): The name of the branch which is used as target branch for pull request.
            source_branch (str): The name of the source branch which is used as source branch for pull request.

        Returns:
            str: A success or failure message.
        """
        if source_branch == target_branch:
            return f"Cannot create a pull request because the source branch '{source_branch}' is the same as the target branch '{target_branch}'"

        try:
            pull_request = {
                "sourceRefName": f"refs/heads/{source_branch}",
                "targetRefName": f"refs/heads/{target_branch}",
                "title": pull_request_title,
                "description": pull_request_body,
                "reviewers": [],
            }

            response = self._client.create_pull_request(
                git_pull_request_to_create=pull_request,
                repository_id=self.repository_id,
                project=self._project(),
            )

            return f"Successfully created PR with ID {response.pull_request_id}"
        except Exception as e:
            msg = f"Unable to create pull request due to error: {str(e)}"
            logger.error(msg)
            raise ToolException(msg)

    @tool_group('write')
    def add_pull_request_tags(self, pull_request_id: int, tags: List[str]) -> str:
        """
        Adds tags (labels) to a pull request in Azure DevOps. Tags already on the pull request are kept.

        Parameters:
            pull_request_id (int): The PR number.
            tags (List[str]): Names of the tags to add.

        Returns:
            str: A success message with the added tags.
        """
        names = [tag.strip() for tag in tags]
        if not names or not all(names):
            raise ToolException("`tags` must contain at least one tag, and no tag can be blank.")

        added = []
        for name in names:
            try:
                self._client.create_pull_request_label(
                    label=WebApiCreateTagRequestData(name=name),
                    repository_id=self.repository_id,
                    pull_request_id=pull_request_id,
                    project=self._project(),
                )
            except Exception as e:
                # The API takes one tag per call, so the earlier ones are already on the PR
                msg = (f"Unable to add tag '{name}' to pull request {pull_request_id}: {str(e)}. "
                       f"Tags added before the error: {', '.join(added) or 'none'}")
                logger.error(msg)
                raise ToolException(msg)
            added.append(name)

        return f"Added tags to pull request {pull_request_id}: {', '.join(added)}"

    @tool_group('read')
    def get_commits(
            self,
            sha: Optional[str] = None,
            path: Optional[str] = None,
            since: Optional[str] = None,
            until: Optional[str] = None,
            author: Optional[str] = None,
    ) -> str:
        """
        Retrieves a list of commits from the repository.

        Parameters:
            sha (Optional[str]): The commit SHA to start listing commits from.
            path (Optional[str]): The file path to filter commits by.
            since (Optional[datetime]): Only commits after this date will be returned.
            until (Optional[datetime]): Only commits before this date will be returned.
            author (Optional[str]): The author of the commits.

        Returns:
            str: A list of commit data or an error message.
        """
        try:
            search_criteria = GitQueryCommitsCriteria(
                # get from the active branch if not specified
                item_version=GitVersionDescriptor(version=sha, version_type='commit') if sha else None,
                item_path=path,
                from_date=str(datetime.fromisoformat(since)) if since else None,
                to_date=str(datetime.fromisoformat(until)) if until else None,
                author=author if isinstance(author, str) else None
            )

            commits = self._client.get_commits(
                repository_id=self.repository_id,
                project=self._project(),
                search_criteria=search_criteria)

            commit_list = [
                {
                    "sha": commit.commit_id,
                    "author": commit.author.name,
                    "createdAt": str(commits[0].author.date),
                    "message": commit.comment,
                    "url": commit.remote_url,
                }
                for commit in commits
            ]

            return commit_list
        except Exception as e:
            raise ToolException(f"Unable to retrieve commits due to error:\n{str(e)}")

    @property
    def _search_client(self):
        """Access to ADO Search client methods"""
        if self._search_client_instance is None:
            self._search_client_instance = create_search_client(self.organization_url, self.ado_client_instance.config.credentials)
        return self._search_client_instance

    def _read_file_prefix(self, commit_id: str, path: str, char_limit: int) -> Optional[str]:
        chunks = None
        decoder = getincrementaldecoder("utf-8")(errors="backslashreplace")
        prefix = ""
        try:
            chunks = self._client.get_item_text(
                repository_id=self.repository_id,
                project=self._project(),
                path=path,
                version_descriptor=GitVersionDescriptor(version=commit_id, version_type="commit"),
            )
            for chunk in chunks:
                prefix += decoder.decode(chunk)
                if len(prefix) >= char_limit:
                    break
            return prefix + decoder.decode(b"", final=True)
        except Exception as e:
            logger.error(f"Failed to read '{path}' for snippets: {str(e)}")
            return None
        finally:
            close_stream = getattr(chunks, "close", None)
            if close_stream:
                with suppress(Exception):
                    close_stream()

    def _build_snippets(self, content: str, hits: List[Any]) -> List[Dict[str, Any]]:
        lines_with_endings = content.splitlines(keepends=True)
        lines = [line.rstrip("\r\n") for line in lines_with_endings]
        line_starts = []
        offset = 0
        for line in lines_with_endings:
            line_starts.append(offset)
            offset += len(line)

        snippets = []
        seen_lines = set()
        for hit in hits:
            char_offset = getattr(hit, "char_offset", None)
            if char_offset is None or char_offset >= len(content):
                continue
            line_index = max(bisect_right(line_starts, char_offset) - 1, 0)
            if line_index in seen_lines:
                continue
            seen_lines.add(line_index)
            start = max(line_index - SNIPPET_CONTEXT_LINES, 0)
            end = min(line_index + SNIPPET_CONTEXT_LINES + 1, len(lines))
            snippets.append({
                "line": line_index + 1,
                "snippet": "\n".join(lines[start:end])[:MAX_SNIPPET_CHARS],
            })
            if len(snippets) >= MAX_SNIPPETS_PER_FILE:
                break
        return snippets

    def _fetch_file_and_build_snippets(self, result: Any, hits: List[Any]) -> List[Dict[str, Any]]:
        versions = result.versions or []
        change_id = versions[0].change_id if versions else None
        if not change_id:
            return []

        offsets = [getattr(hit, "char_offset", None) for hit in hits]
        offsets = [offset for offset in offsets if offset is not None]
        if not offsets:
            return []

        content = self._read_file_prefix(
            change_id, result.path, max(offsets) + SNIPPET_READ_TAIL_MARGIN_CHARS
        )
        if not content:
            return []
        return self._build_snippets(content, hits)

    def _fetch_snippets_for_each(self, results_and_hits: List[tuple]) -> List[List[Dict[str, Any]]]:
        if not results_and_hits:
            return []
        if len(results_and_hits) == 1:
            return [self._fetch_file_and_build_snippets(*results_and_hits[0])]

        with ThreadPoolExecutor(
            max_workers=min(SNIPPET_FETCH_WORKERS, len(results_and_hits)),
            thread_name_prefix="ado-snippet",
        ) as executor:
            fetch = in_caller_context(self._fetch_file_and_build_snippets)
            return list(executor.map(
                lambda result_and_hits: fetch(*result_and_hits),
                results_and_hits,
            ))

    @tool_group('read')
    def search_code(
            self,
            query: str,
            branch: Optional[str] = None,
            path: Optional[str] = None,
            top: int = PAGING.default_top,
            skip: int = 0,
            include_snippets: bool = True,
    ) -> str:
        """
        Search code in this repository by keyword or phrase using Azure DevOps code search.

        Use this to locate code when the file path is unknown. Returns file metadata and
        short matched snippets, never full file bodies - follow up with read_file to read
        a match in full.

        Query syntax supports scope filters (`path:`, `file:`, `ext:`) and code type
        filters (`class:`, `def:`, `ref:`, `method:`, `comment:`, `strlit:`, `namespace:`).
        Code type filters only apply to C#, C, C++, Java and VB.NET files.

        Examples: `QueueJobsNow`, `parse_response ext:py`, `retry path:src/**/clients`,
        `class:PaymentProcessor`.

        Returns:
            str: JSON with total_count, returned, truncated, next_skip, results and any
            service warning.
        """
        if not query or not query.strip():
            raise ToolException("Search query cannot be empty. Provide text to search for.")

        top = max(1, min(top or PAGING.default_top, PAGING.max_top))
        skip = max(0, min(skip or 0, PAGING.max_skip))

        filters = {
            "Project": [self._project()],
            "Repository": [self.searchable_repository_name or self.repository_id],
        }
        if branch:
            filters["Branch"] = [branch]
        search_text = query
        inline_path_filter = build_inline_path_filter(path)
        if inline_path_filter:
            search_text = f"({query}) {inline_path_filter}"
        elif path:
            filters["Path"] = [path]

        try:
            response = self._search_client.fetch_code_search_results(
                request=CodeSearchRequest(
                    search_text=search_text,
                    filters=filters,
                    top=top,
                    skip=skip,
                    include_snippet=include_snippets,
                ),
                project=self._project(),
            )
        except Exception as e:
            msg = f"Unable to search code for query '{search_text}': {str(e)}"
            logger.error(msg)
            raise ToolException(
                f"{msg}\nCode search requires at least Basic access and a token with the "
                "Code (read) scope. On Azure DevOps Server it also requires the Code Search "
                "extension to be installed."
            )

        results = response.results or []
        total_count = response.count or 0
        payload_results = []
        entries_awaiting_file_read = []
        for result in results:
            matches = result.matches or {}
            content_hits = matches.get("content") or []
            entry = {
                "project": result.project.name if result.project else self._project(),
                "repository": result.repository.name if result.repository else self.searchable_repository_name,
                "path": result.path,
                "file_name": result.file_name,
                "branch": result.versions[0].branch_name if result.versions else None,
                "match_count": len(content_hits),
            }
            if not content_hits:
                entry["matched_on"] = sorted(field for field, hits in matches.items() if hits) or ["unknown"]
            payload_results.append(entry)

            if not include_snippets or not content_hits:
                continue
            snippets_supplied_by_search = [
                {"line": hit.line, "snippet": hit.code_snippet[:MAX_SNIPPET_CHARS]}
                for hit in content_hits[:MAX_SNIPPETS_PER_FILE]
                if getattr(hit, "code_snippet", None)
            ]
            if snippets_supplied_by_search:
                entry["snippets"] = snippets_supplied_by_search
            else:
                entries_awaiting_file_read.append((entry, result, content_hits))

        readable_within_budget = entries_awaiting_file_read[:MAX_FILES_FETCHED_FOR_SNIPPETS]
        results_denied_snippets_by_budget = len(entries_awaiting_file_read) - len(readable_within_budget)
        fetched_snippets = self._fetch_snippets_for_each(
            [(result, hits) for _, result, hits in readable_within_budget]
        )
        for (entry, _, _), snippets in zip(readable_within_budget, fetched_snippets):
            if snippets:
                entry["snippets"] = snippets

        returned = len(payload_results)
        window = PAGING.describe_window(
            skip=skip, top=top, total_count=total_count, returned=returned,
            info_code=response.info_code,
        )
        payload = {
            "total_count": total_count,
            "returned": returned,
            "skip": skip,
            "truncated": window.truncated,
            "results": payload_results,
        }
        if window.next_skip is not None:
            payload["next_skip"] = window.next_skip

        warnings = []
        if response.info_code:
            warnings.append(describe_search_info_code(response.info_code, SEARCH_HINTS))
        if window.truncated and window.paging_ceiling_reached:
            warnings.append(
                f"The paging limit of {PAGING.max_skip} results has been reached; refine the "
                "query to reach the remaining matches."
            )
        if not returned and window.matches_withheld_by_permissions:
            warnings.append(
                "No readable matches. Azure DevOps grants code read permission per repository "
                "rather than per file or branch, and this search is scoped to a single "
                "repository, so the current token can reach none of the counted matches. Paging "
                "further will not surface them; use a token that can read this repository."
            )
        elif not returned:
            warnings.append(
                "No matches. Azure DevOps only indexes the repository default branch unless "
                "extra branches are added under Project Settings > Repositories > Options > "
                "Searchable branches, and it never indexes forked repositories. Code type "
                "filters such as 'class:' or 'def:' only apply to C#, C, C++, Java and VB.NET "
                "files."
            )
        if results_denied_snippets_by_budget:
            warnings.append(
                f"Snippets were resolved for the first {MAX_FILES_FETCHED_FOR_SNIPPETS} files; "
                f"{results_denied_snippets_by_budget} further result(s) list metadata alone."
            )
        if warnings:
            payload["warnings"] = warnings

        return dumps(payload)

    @with_project_argument
    @with_tool_groups
    @extend_with_parent_available_tools
    def get_available_tools(self):
        """Return a list of available tools."""
        return [
            {
                "ref": self.list_repositories,
                "name": "list_repositories",
                "description": self.list_repositories.__doc__,
                "args_schema": ArgsSchema.NoInput.value,
            },
            {
                "ref": self.list_branches_in_repo,
                "name": "list_branches_in_repo",
                "description": self.list_branches_in_repo.__doc__,
                "args_schema": self._with_repo(ArgsSchema.NoInput.value),
            },
            {
                "ref": self.set_active_branch,
                "name": "set_active_branch",
                "description": self.set_active_branch.__doc__,
                "args_schema": self._with_repo(ArgsSchema.BranchName.value),
            },
            {
                "ref": self.list_files,
                "name": "list_files",
                "description": self.list_files.__doc__,
                "args_schema": self._with_repo(ArgsSchema.ListFilesModel.value),
            },
            {
                "ref": self.list_open_pull_requests,
                "name": "list_open_pull_requests",
                "description": self.list_open_pull_requests.__doc__,
                "args_schema": self._with_repo(ArgsSchema.NoInput.value),
            },
            {
                "ref": self.get_pull_request,
                "name": "get_pull_request",
                "description": self.get_pull_request.__doc__,
                "args_schema": self._with_repo(ArgsSchema.GetPR.value),
            },
            {
                "ref": self.list_pull_request_diffs,
                "name": "list_pull_request_files",
                "description": self.list_pull_request_diffs.__doc__,
                "args_schema": self._with_repo(ArgsSchema.ListPRFiles.value),
            },
            {
                "ref": self.create_branch,
                "name": "create_branch",
                "description": self.create_branch.__doc__,
                "args_schema": self._with_repo(ArgsSchema.BranchName.value),
            },
            {
                "ref": self.read_file,
                "name": "read_file",
                "description": self.read_file.__doc__,
                "args_schema": self._with_repo(ArgsSchema.ReadFile.value),
            },
            {
                "ref": self.create_file,
                "name": "create_file",
                "description": self.create_file.__doc__,
                "args_schema": self._with_repo(ArgsSchema.CreateFile.value),
            },
            {
                "ref": self.update_file,
                "name": "update_file",
                "description": EDIT_FILE_DESCRIPTION,
                "args_schema": self._with_repo(ArgsSchema.UpdateFile.value),
            },
            {
                "ref": self.append_file,
                "name": "append_file",
                "description": self.append_file.__doc__,
                "args_schema": self._with_repo(ArgsSchema.AppendFile.value),
            },
            {
                "ref": self.overwrite_file,
                "name": "overwrite_file",
                "description": self.overwrite_file.__doc__,
                "args_schema": self._with_repo(ArgsSchema.OverwriteFile.value),
            },
            {
                "ref": self.delete_file,
                "name": "delete_file",
                "description": self.delete_file.__doc__,
                "args_schema": self._with_repo(ArgsSchema.DeleteFile.value),
            },
            {
                "ref": self.get_work_items,
                "name": "get_work_items",
                "description": self.get_work_items.__doc__,
                "args_schema": self._with_repo(ArgsSchema.GetWorkItems.value),
            },
            {
                "ref": self.comment_on_pull_request,
                "name": "comment_on_pull_request",
                "description": self.comment_on_pull_request.__doc__,
                "args_schema": self._with_repo(ArgsSchema.CommentOnPullRequest.value),
            },
            {
                "ref": self.create_pr,
                "name": "create_pull_request",
                "description": self.create_pr.__doc__,
                "args_schema": self._with_repo(ArgsSchema.CreatePullRequest.value),
            },
            {
                "ref": self.add_pull_request_tags,
                "name": "add_pull_request_tags",
                "description": self.add_pull_request_tags.__doc__,
                "args_schema": self._with_repo(ArgsSchema.AddPullRequestTags.value),
            },
            {
                "ref": self.get_commits,
                "name": "get_commits",
                "description": self.get_commits.__doc__,
                "args_schema": self._with_repo(ArgsSchema.GetCommits.value),
            },
            {
                "ref": self.search_code,
                "name": "search_code",
                "description": self.search_code.__doc__,
                "args_schema": self._with_repo(ArgsSchema.SearchCode.value),
            },
        ]
