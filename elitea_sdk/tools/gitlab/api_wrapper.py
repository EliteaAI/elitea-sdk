# api_wrapper.py
import fnmatch
from typing import Any, ClassVar, Dict, List, Literal, Optional

from gitlab import GitlabGetError
from langchain_core.tools import ToolException
from pydantic import create_model, Field, model_validator, SecretStr, PrivateAttr

from ..code_indexer_toolkit import CodeIndexerToolkit
from ..utils.available_tools_decorator import extend_with_parent_available_tools
from ..elitea_base import extend_with_file_operations, BaseCodeToolApiWrapper
from ..utils.content_parser import parse_file_content
from ...runtime.langchain.document_loaders.image_cache import ImageDescriptionCache
from ..utils.text_operations import apply_line_slice
from ..utils.file_metadata import guard_text_read, guard_nontext_read, capped_read_multiple_files
from .auth import gitlab_client
from .utils import expand_inclusive_upper_bound, get_position
from ..utils.tool_prompts import EDIT_FILE_DESCRIPTION, UPDATE_FILE_PROMPT_WITH_PATH
from ..utils.tool_groups import tool_group, with_tool_groups
from ..utils.source_info import encode_path, encode_ref, web_base, web_url

AppendFileModel = create_model(
    "AppendFileModel",
    file_path=(str, Field(description="The path of the file")),
    content=(str, Field(description="The content to append to the file")),
    branch=(str, Field(description="The branch to append the file in")),
)
DeleteFileModel = create_model(
    "DeleteFileModel",
    file_path=(str, Field(description="The path of the file")),
    branch=(str, Field(description="The branch to delete the file from")),
    commit_message=(Optional[str], Field(default=None, description="Commit message for deleting the file. Optional.")),
)
CreateFileModel = create_model(
    "CreateFileModel",
    file_path=(str, Field(description="The path of the file")),
    file_contents=(str, Field(description="The contents of the file")),
    branch=(str, Field(description="The branch to create the file in")),
)
ReadFileModel = create_model(
    "ReadFileModel",
    file_path=(str, Field(description="The path of the file")),
    branch=(str, Field(description="The branch to read the file from")),
    start_line=(Optional[int], Field(default=None, description="Starting line number (1-indexed, inclusive) for a partial read. Omit to read from the beginning.")),
    end_line=(Optional[int], Field(default=None, description="Ending line number (1-indexed, inclusive) for a partial read. Omit to read to the end.")),
)
UpdateFileModel = create_model(
    "UpdateFileModel",
    file_query=(str, Field(description=UPDATE_FILE_PROMPT_WITH_PATH, json_schema_extra={'multiline': True})),
    branch=(str, Field(description="The branch to update the file in")),
)
CommentOnIssueModel = create_model(
    "CommentOnIssueModel",
    comment_query=(str, Field(description="The comment query string")),
)
GetIssueModel = create_model(
    "GetIssueModel",
    issue_number=(int, Field(description="The number of the issue")),
)
CreatePullRequestModel = create_model(
    "CreatePullRequestModel",
    pr_title=(str, Field(description="The title of the pull request")),
    pr_body=(str, Field(description="The body of the pull request")),
    branch=(str, Field(description="The branch to create the pull request from")),
)
CommentOnPRModel = create_model(
    "CommentOnPRModel",
    pr_number=(int, Field(description="The number of the pull request/merge request")),
    comment=(str, Field(description="The comment text to add")),
)

CreateBranchModel = create_model(
    "CreateBranchModel",
    branch_name=(str, Field(description="The name of the branch, e.g. `my_branch`.")),
)
DeleteBranchModel = create_model(
    "DeleteBranchModel",
    branch_name=(str, Field(description="The name of the branch to delete, e.g. `my_branch`. Cannot delete main or master branches.")),
    force=(bool, Field(default=False, description="If True, allows deleting the active branch (will auto-reset to base branch). Default is False.")),
)
ListBranchesInRepoModel = create_model(
    "ListBranchesInRepoModel",
    limit=(Optional[int], Field(default=20, description="Maximum number of branches to return. If not provided, all branches will be returned.", gt=0)),
    branch_wildcard=(Optional[str], Field(default=None, description="Wildcard pattern to filter branches by name. If not provided, all branches will be returned."))

)

ListFilesModel = create_model(
    "ListFilesModel",
    path=(Optional[str], Field(default=None, description="The path to list files from. Defaults to the repository root if omitted.")),
    recursive=(bool, Field(description="Whether to list files recursively", default=True)),
    branch=(Optional[str], Field(default=None, description="The branch to list files from. Defaults to the active branch if omitted.")),
)
ListFoldersModel = create_model(
    "ListFoldersModel",
    path=(Optional[str], Field(default=None, description="The path to list folders from. Defaults to the repository root if omitted.")),
    recursive=(bool, Field(description="Whether to list folders recursively", default=True)),
    branch=(Optional[str], Field(default=None, description="The branch to list folders from. Defaults to the active branch if omitted.")),
)
GetIssuesModel = create_model(
    "GetIssuesModel",
    state=(
        Optional[Literal["opened", "closed", "all"]],
        Field(default="opened", description="Issue state filter: opened | closed | all"),
    ),
    page=(Optional[int], Field(default=None, description="Page number for pagination (ignored when fetch_all=True)")),
    per_page=(Optional[int], Field(default=20, description="Number of results per page (ignored when fetch_all=True)")),
    created_after=(Optional[str], Field(default=None, description="Inclusive lower bound on created_at. ISO 8601; a bare date (2026-09-03) starts at midnight")),
    created_before=(Optional[str], Field(default=None, description="Inclusive upper bound on created_at, at the precision given: a bare date (2026-09-03) covers the whole day, a microsecond-precision value is taken literally")),
    updated_after=(Optional[str], Field(default=None, description="Inclusive lower bound on updated_at. ISO 8601; a bare date (2026-09-03) starts at midnight")),
    updated_before=(Optional[str], Field(default=None, description="Inclusive upper bound on updated_at, at the precision given: a bare date (2026-09-03) covers the whole day, a microsecond-precision value is taken literally")),
    author_username=(Optional[str], Field(default=None, description="Filter by author username")),
    labels=(Optional[str], Field(default=None, description="Comma-separated list of labels to filter by")),
    fetch_all=(bool, Field(default=False, description="If True, fetch all pages instead of a single page")),
)
SetActiveBranchModel = create_model(
    "SetActiveBranchModel",
    branch_name=(str, Field(description="The name of the branch, e.g. `my_branch`.")),
)
GetPRChangesModel = create_model(
    "GetPRChangesModel",
    pr_number=(int, Field(description="GitLab Merge Request (Pull Request) number")),
)
CreatePRChangeCommentModel = create_model(
    "CreatePRChangeCommentModel",
    pr_number=(int, Field(description="GitLab Merge Request (Pull Request) number")),
    file_path=(str, Field(description="File path of the changed file as shown in the diff")),
    line_number=(int, Field(description="Line index (0-based) from the diff output. Use get_pr_changes first to see the diff and identify the correct line index to comment on.")),
    comment=(str, Field(description="Comment content to add to the specific line")),
)
GetCommitsModel = create_model(
    "GetCommitsModel",
    sha=(Optional[str], Field(description="Commit SHA", default=None)),
    path=(Optional[str], Field(description="File path", default=None)),
    since=(Optional[str], Field(description="Inclusive lower bound on commit date. ISO 8601; a bare date (2026-09-03) starts at midnight", default=None)),
    until=(Optional[str], Field(description="Inclusive upper bound on commit date, at the precision given: a bare date (2026-09-03) covers the whole day, a microsecond-precision value is taken literally", default=None)),
    author=(Optional[str], Field(description="Author name", default=None)),
)

# Issue #6212: GitLab MR metadata tools for metrics workflows (throughput,
# cycle time, aging, rejection rate, self-merge, review lag), without falling
# back to raw diff-only get_pr_changes.
ListMergeRequestsModel = create_model(
    "ListMergeRequestsModel",
    state=(
        Optional[Literal["opened", "closed", "locked", "merged", "all"]],
        Field(default="all", description="Merge request state filter: opened | closed | locked | merged | all"),
    ),
    page=(Optional[int], Field(default=None, description="Page number for pagination (ignored when all=True)")),
    per_page=(Optional[int], Field(default=20, description="Number of results per page (ignored when all=True)")),
    created_after=(Optional[str], Field(default=None, description="Inclusive lower bound on created_at. ISO 8601; a bare date (2026-09-03) starts at midnight")),
    created_before=(Optional[str], Field(default=None, description="Inclusive upper bound on created_at, at the precision given: a bare date (2026-09-03) covers the whole day, a microsecond-precision value is taken literally")),
    updated_after=(Optional[str], Field(default=None, description="Inclusive lower bound on updated_at. ISO 8601; a bare date (2026-09-03) starts at midnight")),
    updated_before=(Optional[str], Field(default=None, description="Inclusive upper bound on updated_at, at the precision given: a bare date (2026-09-03) covers the whole day, a microsecond-precision value is taken literally")),
    target_branch=(Optional[str], Field(default=None, description="Filter by target branch")),
    source_branch=(Optional[str], Field(default=None, description="Filter by source branch")),
    author_username=(Optional[str], Field(default=None, description="Filter by author username")),
    labels=(Optional[str], Field(default=None, description="Comma-separated list of labels to filter by")),
    include_details=(bool, Field(default=False, description="If True, include heavier fields (assignees, reviewers) for each MR")),
    all=(bool, Field(default=False, description="If True, fetch all pages instead of a single page")),
)
GetMergeRequestModel = create_model(
    "GetMergeRequestModel",
    pr_number=(int, Field(description="GitLab Merge Request (Pull Request) IID")),
    include_discussions=(bool, Field(default=False, description="If True, include discussion/notes summary (heavier payload)")),
    include_approvals=(bool, Field(default=False, description="If True, include approval state (heavier payload)")),
    include_pipelines=(bool, Field(default=False, description="If True, include latest pipeline status (heavier payload)")),
    include_commits=(bool, Field(default=False, description="If True, include the list of commits (heavier payload)")),
)

def _secret(value) -> Optional[str]:
    return value.get_secret_value() if value is not None else None


class GitLabAPIWrapper(CodeIndexerToolkit):
    index_source_type = "gitlab"
    url: str
    repository: str
    private_token: Optional[SecretStr] = None
    # Sign in with GitLab (#7924): the run's access token and the login to renew it
    oauth_token: Optional[SecretStr] = None
    configuration_uuid: Optional[str] = None
    branch: Optional[str] = 'main'
    _git: Any = PrivateAttr()
    _active_branch: Any = PrivateAttr()
    # Per-wrapper LRU cache for image → LLM-description dedup (see #5844).
    _image_cache: ImageDescriptionCache = PrivateAttr(default_factory=ImageDescriptionCache)
    
    # Import file operation methods from BaseCodeToolApiWrapper
    _excluded_file_operations: ClassVar[set] = {'edit_file'}
    read_file_chunk = BaseCodeToolApiWrapper.read_file_chunk
    search_file = BaseCodeToolApiWrapper.search_file
    edit_file = BaseCodeToolApiWrapper.edit_file

    @tool_group('read')
    def read_multiple_files(
        self,
        file_paths: List[str],
        branch: str = None,
        offset: Optional[int] = None,
        limit: Optional[int] = None,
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
        return capped_read_multiple_files(self.read_file, file_paths, branch=branch, offset=offset, limit=limit)

    @staticmethod
    def _sanitize_url(url: str) -> str:
        """Remove trailing slash from URL if present."""
        return url.rstrip('/') if url else url

    def _index_target_metadata(self, target: Dict[str, str]) -> Dict[str, str]:
        repository = getattr(self.repo_instance, "path_with_namespace", None) or self.repository
        return {"repository": repository} if repository else {}

    def _code_web_url(self, repository: str, branch: str, path: str = "") -> Optional[str]:
        view = "blob" if path else "tree"
        return web_url(web_base(self.url), encode_path(repository), "-", view,
                       encode_ref(branch), encode_path(path) if path else "")

    @model_validator(mode='before')
    @classmethod
    def validate_toolkit_before(cls, values: Dict) -> Dict:
        return super().validate_toolkit(values)

    @model_validator(mode='after')
    def validate_toolkit(self):
        self.repository = self._sanitize_url(self.repository)
        self._git = gitlab_client(
            self._sanitize_url(self.url), _secret(self.private_token), _secret(self.oauth_token),
            elitea=self.elitea, configuration_uuid=self.configuration_uuid)
        self._active_branch = self.branch
        return self

    @property
    def repo_instance(self):
        if not hasattr(self, "_repo_instance") or self._repo_instance is None:
            try:
                if self._git and self.repository:
                    self._repo_instance = self._git.projects.get(self.repository)
                else:
                    self._repo_instance = None
            except Exception as e:
                # Only raise when accessed, not during initialization
                raise ToolException(e)
        return self._repo_instance

    @tool_group('write')
    def set_active_branch(self, branch_name: str) -> str:
        self._active_branch = branch_name
        self.repo_instance.default_branch = branch_name
        return f"Active branch set to {branch_name}"

    @tool_group('read')
    def list_branches_in_repo(self, limit: Optional[int] = 20, branch_wildcard: Optional[str] = None) -> List[str]:
        """
        Lists branches in the repository with optional limit and wildcard filtering.

        Parameters:
            limit (Optional[int]): Maximum number of branches to return
            branch_wildcard (Optional[str]): Wildcard pattern to filter branches (e.g., '*dev')

        Returns:
            List[str]: List containing names of branches
        """
        try:
            branches = self.repo_instance.branches.list(get_all=True)
            
            if branch_wildcard:
                branches = [branch for branch in branches if fnmatch.fnmatch(branch.name, branch_wildcard)]
            
            if limit is not None:
                branches = branches[:limit]
            
            branch_names = [branch.name for branch in branches]
            return branch_names
        except Exception as e:
            return f"Failed to list branches: {str(e)}"

    @tool_group('read')
    def list_files(self, path: str = None, recursive: bool = True, branch: str = None) -> List[str]:
        branch = branch if branch else self._active_branch
        files = self._get_all_files(path, recursive, branch)
        paths = [file['path'] for file in files if file['type'] == 'blob']
        return paths

    @tool_group('read')
    def list_folders(self, path: str = None, recursive: bool = True, branch: str = None) -> List[str]:
        branch = branch if branch else self._active_branch
        files = self._get_all_files(path, recursive, branch)
        paths = [file['path'] for file in files if file['type'] == 'tree']
        return paths

    def _get_all_files(self, path: str = None, recursive: bool = True, branch: str = None):
        branch = branch if branch else self._active_branch
        return self.repo_instance.repository_tree(path=path, ref=branch, recursive=recursive, all=True)

    # overrided for indexer
    def _get_files(self, path: str = None, recursive: bool = True, branch: str = None):
        gitlab_files = self._get_all_files(path, recursive, branch)
        return [file['path'] for file in gitlab_files if file['type'] == 'blob']

    def _get_files_with_identity(self, path: str = None, branch: str = None) -> Optional[Dict[str, str]]:
        gitlab_files = self._get_all_files(path, True, branch)
        return {file['path']: file['id'] for file in gitlab_files if file['type'] == 'blob'}

    def _file_commit_hash(self, file_path: str, branch: str):
        """
        Get the commit hash of a file in a specific branch.
        """
        try:
            file = self.repo_instance.files.get(file_path, branch)
            return file.commit_id
        except Exception as e:
            return f"Unable to get commit hash for {file_path} due to error:\n{e}"

    def _read_file(self, file_path: str, branch: str, **kwargs):
        """
        Read a file from specified branch with optional partial read support.
        
        Parameters:
            file_path: the file path
            branch: the branch to read the file from
            **kwargs: Additional parameters (offset, limit, head, tail) - currently ignored,
                     partial read handled client-side by base class methods
        
        Returns:
            File content as string
        """
        # Default to active branch if branch is None, consistent with other methods
        branch = branch if branch else self._active_branch
        # Fetch parsed content directly (uncapped) — this internal path feeds
        # edit_file, which must operate on the full file, not capped guidance.
        self.set_active_branch(branch)
        file = self.repo_instance.files.get(file_path, branch)
        return str(parse_file_content(file_name=file_path,
                                      file_content=file.decode(),
                                      llm=self.llm,
                                      image_cache=self._image_cache))

    @tool_group('write')
    def create_branch(self, branch_name: str) -> str:
        try:
            self.repo_instance.branches.create(
                {
                    'branch': branch_name,
                    'ref': self._active_branch,
                }
            )
        except Exception as e:
            if "Branch already exists" in str(e):
                self._active_branch = branch_name
                return f"Branch {branch_name} already exists. set it as active"
            return f"Unable to create branch due to error:\n{e}"
        self._active_branch = branch_name
        return f"Branch {branch_name} created successfully and set as active"

    @tool_group('delete')
    def delete_branch(self, branch_name: str, force: bool = False) -> str:
        """
        Delete a branch from the GitLab repository.
        
        Args:
            branch_name: Name of the branch to delete
            force: If True, allows deleting active branch (with auto-recovery). Default is False.
        
        Returns:
            str: Success message
        
        Raises:
            ToolException: If attempting to delete protected branch or active branch (without force)
        """
        # Layer 1: Protected branches (always blocked)
        protected_branches = {'main', 'master', self.branch}
        if branch_name.lower() in {b.lower() for b in protected_branches}:
            raise ToolException(
                f"Cannot delete protected branch '{branch_name}'. "
                f"Protected branches: {', '.join(protected_branches)}"
            )
        
        # Layer 2: Active branch check (unless force=True)
        if self._active_branch == branch_name and not force:
            raise ToolException(
                f"Cannot delete active branch '{branch_name}'. "
                f"Either switch branches first or use force=True parameter."
            )
        
        # Layer 3: Delete the branch
        try:
            self.repo_instance.branches.delete(branch_name)
        except Exception as e:
            raise ToolException(f"Failed to delete branch '{branch_name}': {str(e)}")
        
        # Layer 4: Auto-recovery - reset active branch if we deleted it
        if self._active_branch == branch_name:
            self._active_branch = self.branch
            return f"Successfully deleted branch '{branch_name}' and reset active branch to '{self.branch}'"
        
        return f"Successfully deleted branch '{branch_name}'"

    def parse_issues(self, issues: List[Any]) -> List[dict]:
        parsed = []
        for issue in issues:
            parsed.append({
                "title": issue.title,
                "number": issue.iid,
                "state": issue.state,
                "labels": issue.labels,
                "author": (issue.author or {}).get("username"),
                "created_at": issue.created_at,
                "updated_at": issue.updated_at,
            })
        return parsed

    @tool_group('read')
    def get_issues(
        self,
        state: Optional[str] = "opened",
        page: Optional[int] = None,
        per_page: Optional[int] = 20,
        created_after: Optional[str] = None,
        created_before: Optional[str] = None,
        updated_after: Optional[str] = None,
        updated_before: Optional[str] = None,
        author_username: Optional[str] = None,
        labels: Optional[str] = None,
        fetch_all: bool = False,
    ) -> List[dict]:
        """
        List issues in the repository.

        Supports filtering by state, time window (created/updated), author
        and labels, plus pagination so large issue sets are no longer
        silently truncated to a single ~20-item page.

        Parameters:
            state: opened | closed | all
            page: Page number (ignored when fetch_all=True)
            per_page: Results per page (ignored when fetch_all=True)
            created_after: Inclusive ISO 8601 lower bound on created_at
            created_before: Inclusive ISO 8601 upper bound on created_at; a bare date covers the whole day
            updated_after: Inclusive ISO 8601 lower bound on updated_at
            updated_before: Inclusive ISO 8601 upper bound on updated_at; a bare date covers the whole day
            author_username: Filter by author username
            labels: Comma-separated labels to filter by
            fetch_all: Fetch all pages when True

        Returns:
            A list of issues, each with title, number, state, labels, author,
            created_at and updated_at. Empty list when nothing matches.
        """
        params: Dict[str, Any] = {}
        if state and state != "all":
            params["state"] = state
        if created_after:
            params["created_after"] = created_after
        if created_before:
            params["created_before"] = expand_inclusive_upper_bound(created_before)
        if updated_after:
            params["updated_after"] = updated_after
        if updated_before:
            params["updated_before"] = expand_inclusive_upper_bound(updated_before)
        if author_username:
            params["author_username"] = author_username
        if labels:
            params["labels"] = labels

        try:
            if fetch_all:
                params["all"] = True
            else:
                params["page"] = page or 1
                params["per_page"] = per_page or 20
            issues = self.repo_instance.issues.list(**params)
        except Exception as e:
            raise ToolException(f"Unable to list issues due to error:\n{e}")

        return self.parse_issues(issues)

    @tool_group('read')
    def get_issue(self, issue_number: int) -> Dict[str, Any]:
        """Fetch details of a specific issue including its comments.

        Returns a dict with title, body, and comments as a list of {body, user} dicts.
        """
        issue = self.repo_instance.issues.get(issue_number)
        page = 1
        comments: List[dict] = []
        while len(comments) <= 10:
            comments_page = issue.notes.list(page=page)
            if len(comments_page) == 0:
                break
            for comment in comments_page:
                comment = issue.notes.get(comment.id)
                comments.append(
                    {
                        "body": comment.body,
                        "user": comment.author["username"],
                        "created_at": comment.created_at,
                    }
                )
            page += 1

        return {
            "title": issue.title,
            "body": issue.description,
            "comments": comments,
        }

    @tool_group('write')
    def create_pull_request(self, pr_title: str, pr_body: str, branch: str) -> str:
        if self.branch == branch:
            return f"""Cannot make a pull request because 
            commits are already in the {self.branch} branch"""
        else:
            try:
                pr = self.repo_instance.mergerequests.create(
                    {
                        "source_branch": branch,
                        "target_branch": self.branch,
                        "title": pr_title,
                        "description": pr_body,
                        "labels": ["created-by-agent"],
                    }
                )
                return f"Successfully created PR number {pr.iid}"
            except Exception as e:
                return "Unable to make pull request due to error:\n" + str(e)

    @tool_group('write')
    def comment_on_issue(self, comment_query: str) -> str:
        issue_number = int(comment_query.split("\n\n")[0])
        comment = comment_query[len(str(issue_number)) + 2 :]
        try:
            issue = self.repo_instance.issues.get(issue_number)
            issue.notes.create({"body": comment})
            return "Commented on issue " + str(issue_number)
        except Exception as e:
            return "Unable to make comment due to error:\n" + str(e)

    @tool_group('write')
    def comment_on_pr(self, pr_number: int, comment: str) -> str:
        """
        Add a comment to a pull request (merge request) in GitLab.

        This method adds a general comment to the entire merge request,
        not tied to specific code lines or file changes.

        Parameters:
            pr_number: GitLab Merge Request (Pull Request) number
            comment: Comment text to add

        Returns:
            Success message or error description
        """
        try:
            mr = self.repo_instance.mergerequests.get(pr_number)
            mr.notes.create({"body": comment})
            return "Commented on merge request " + str(pr_number)
        except Exception as e:
            return "Unable to make comment due to error:\n" + str(e)

    @tool_group('write')
    def create_file(self, file_path: str, file_contents: str, branch: str) -> str:
        # Default to active branch if branch is None
        branch = branch if branch else self._active_branch
        try:
            self.set_active_branch(branch)
            self.repo_instance.files.get(file_path, branch)
            return f"File already exists at {file_path}. Use update_file instead"
        except Exception:
            data = {
                "branch": branch,
                "commit_message": "Create " + file_path,
                "file_path": file_path,
                "content": file_contents,
            }
            self.repo_instance.files.create(data)

            return "Created file " + file_path

    @tool_group('read')
    def read_file(self, file_path: str, branch: str,
                  start_line: Optional[int] = None, end_line: Optional[int] = None) -> str:
        """
        Read a file from the specified branch.

        Parameters:
            file_path: the file path
            branch: the branch to read the file from (defaults to the active branch)
            start_line: starting line number (1-indexed, inclusive) for a partial read
            end_line: ending line number (1-indexed, inclusive) for a partial read

        Returns:
            The file contents as a string, or a structured content_too_large
            guidance object (dict) if it exceeds the size limit.
        """
        # Default to active branch if branch is None
        branch = branch if branch else self._active_branch
        self.set_active_branch(branch)
        file = self.repo_instance.files.get(file_path, branch)
        full_content = parse_file_content(file_name=file_path,
                                          file_content=file.decode(),
                                          llm=self.llm,
                                          image_cache=self._image_cache)

        requested = (
            f"start_line={start_line}, end_line={end_line}"
            if (start_line is not None or end_line is not None)
            else "full file read"
        )

        # Non-str results (e.g. parsed .xlsx dict) have no line structure; slicing
        # and line-oriented guidance don't apply — guard them as non-chunkable.
        if not isinstance(full_content, str):
            return guard_nontext_read(full_content, file_path, requested=requested)

        content = full_content
        if start_line is not None or end_line is not None:
            offset = start_line if start_line is not None else 1
            limit = (end_line - offset + 1) if end_line is not None else None
            content = apply_line_slice(content, offset=offset, limit=limit)

        return guard_text_read(content, file_path, requested=requested, full_content=full_content)
    
    def _write_file(
        self,
        file_path: str,
        content: str,
        branch: str = None,
        commit_message: str = None
    ) -> str:
        """
        Write content to a file (create or update).
        
        Parameters:
            file_path: Path to the file
            content: New file content
            branch: Branch name (uses active branch if None)
            commit_message: Commit message
            
        Returns:
            Success message
        """
        try:
            branch = branch or self._active_branch
            
            if branch == self.branch:
                raise ToolException(
                    f"Cannot commit directly to the {self.branch} branch. "
                    "Please create a new branch and try again."
                )
            
            self.set_active_branch(branch)
            
            # Check if file exists
            try:
                self.repo_instance.files.get(file_path, branch)
                # File exists, update it
                commit = {
                    "branch": branch,
                    "commit_message": commit_message or f"Update {file_path}",
                    "actions": [
                        {
                            "action": "update",
                            "file_path": file_path,
                            "content": content,
                        }
                    ],
                }
                self.repo_instance.commits.create(commit)
                return f"Updated file {file_path}"
            except:
                # File doesn't exist, create it
                data = {
                    "branch": branch,
                    "commit_message": commit_message or f"Create {file_path}",
                    "file_path": file_path,
                    "content": content,
                }
                self.repo_instance.files.create(data)
                return f"Created file {file_path}"
        except Exception as e:
            raise ToolException(f"Unable to write file {file_path}: {str(e)}")

    @tool_group('write')
    def update_file(self, file_query: str, branch: str) -> str:
        """
        Update file using edit_file functionality.

        This method now delegates to edit_file which uses OLD/NEW markers.
        For backwards compatibility, it extracts the file_path from the query.

        Expected format:
            file_path
            OLD <<<<
            old content
            >>>> OLD
            NEW <<<<
            new content
            >>>> NEW

        Args:
            file_query: File path on first line, followed by OLD/NEW markers
            branch: Branch to update the file in

        Returns:
            Success or error message
        """
        if branch == self.branch:
            return (
                "You're attempting to commit directly "
                f"to the {self.branch} branch, which is protected. "
                "Please create a new branch and try again."
            )
        try:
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

            # Delegate to edit_file method with appropriate commit message
            commit_message = f"Update {file_path}"
            return self.edit_file(file_path, edit_content, branch, commit_message)

        except Exception as e:
            return "Unable to update file due to error:\n" + str(e)

    @tool_group('write')
    def append_file(self, file_path: str, content: str, branch: str) -> str:
        if branch == self.branch:
            return (
                "You're attempting to commit to the directly"
                f"to the {self.branch} branch, which is protected. "
                "Please create a new branch and try again."
            )
        try:
            if not content:
                return "Content to be added is empty. Append file won't be completed"
            self.set_active_branch(branch)
            # Uncapped internal read — append must operate on the full file, not
            # a capped guidance object.
            file_content = self._read_file(file_path, branch)
            updated_file_content = f"{file_content}\n{content}"
            commit = {
                "branch": branch,
                "commit_message": "Append " + file_path,
                "actions": [
                    {
                        "action": "update",
                        "file_path": file_path,
                        "content": updated_file_content,
                    }
                ],
            }

            self.repo_instance.commits.create(commit)
            return "Updated file " + file_path
        except Exception as e:
            return "Unable to update file due to error:\n" + str(e)

    @tool_group('delete')
    def delete_file(self, file_path: str, branch: str, commit_message: str = None) -> str:
        try:
            self.set_active_branch(branch)
            if not commit_message:
                commit_message = f"Delete {file_path}"
            self.repo_instance.files.delete(file_path, branch, commit_message)
            return f"Deleted file {file_path}"
        except Exception as e:
            return f"Unable to delete file due to error:\n{e}"

    @tool_group('read')
    def get_pr_changes(self, pr_number: int) -> str:
        mr = self.repo_instance.mergerequests.get(pr_number)
        res = f"title: {mr.title}\ndescription: {mr.description}\n\n"
        for change in mr.changes()["changes"]:
            res += f"diff --git a/{change['old_path']} b/{change['new_path']}\n{change['diff']}\n"
        return res

    @tool_group('write')
    def create_pr_change_comment(self, pr_number: int, file_path: str, line_number: int, comment: str) -> str:
        """
        Create a comment on a specific line in a pull request (merge request) change in GitLab.

        This method adds an inline comment to a specific line in the diff of a merge request.
        The line_number parameter refers to the line index in the diff output (0-based),
        not the line number in the original file.

        **Important**: Use get_pr_changes first to see the diff and identify the correct
        line index for commenting.

        Parameters:
            pr_number: GitLab Merge Request number
            file_path: Path to the file being commented on (as shown in the diff)
            line_number: Line index from the diff (0-based index)
            comment: Comment text to add

        Returns:
            Success message or error description
        """
        try:
            mr = self.repo_instance.mergerequests.get(pr_number)
        except GitlabGetError as e:
            if e.response_code == 404:
                raise ToolException(f"Merge request number {pr_number} wasn't found: {e}")
            raise ToolException(f"Error retrieving merge request {pr_number}: {e}")

        try:
            # Calculate proper position with SHA references and line mappings
            position = get_position(file_path=file_path, line_number=line_number, mr=mr)

            # Create discussion with the comment
            mr.discussions.create({"body": comment, "position": position})
            return f"Comment added successfully to line {line_number} in {file_path} on MR #{pr_number}"
        except Exception as e:
            raise ToolException(f"Failed to create comment on MR #{pr_number}: {e}")

    @tool_group('read')
    def get_commits(self, sha: Optional[str] = None, path: Optional[str] = None, since: Optional[str] = None, until: Optional[str] = None, author: Optional[str] = None):
        params = {}
        if sha:
            params["ref_name"] = sha
        if path:
            params["path"] = path
        if since:
            params["since"] = since
        if until:
            params["until"] = expand_inclusive_upper_bound(until)
        if author:
            params["author"] = author
        commits = self.repo_instance.commits.list(**params)
        return [
            {
                "sha": commit.id,
                "author": commit.author_name,
                "createdAt": commit.created_at,
                "message": commit.message,
                "url": commit.web_url,
            }
            for commit in commits
        ]

    @staticmethod
    def _safe_user(user: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Defensive attribute access for GitLab user-like dicts (#6212).

        GitLab API responses may omit fields depending on instance version
        or permissions, so we never hard-fail on a missing key.
        """
        if not user:
            return None
        return {
            "id": user.get("id"),
            "username": user.get("username"),
            "name": user.get("name"),
        }

    @classmethod
    def _normalize_mr(cls, mr: Any, include_details: bool = False) -> Dict[str, Any]:
        """Normalize a python-gitlab MR object into a compact, stable dict.

        Only lightweight/metadata fields are included by default (#6212).
        Raw diff content is never included here - use get_pr_changes for that.
        """
        data = mr.attributes if hasattr(mr, "attributes") else mr
        result: Dict[str, Any] = {
            "id": data.get("id"),
            "iid": data.get("iid"),
            "title": data.get("title"),
            "web_url": data.get("web_url"),
            "state": data.get("state"),
            "draft": data.get("draft", data.get("work_in_progress")),
            "created_at": data.get("created_at"),
            "updated_at": data.get("updated_at"),
            "merged_at": data.get("merged_at"),
            "closed_at": data.get("closed_at"),
            "source_branch": data.get("source_branch"),
            "target_branch": data.get("target_branch"),
            "author": cls._safe_user(data.get("author")),
            "merge_user": cls._safe_user(data.get("merge_user") or data.get("merged_by")),
            "labels": data.get("labels"),
            "sha": data.get("sha"),
            "merge_commit_sha": data.get("merge_commit_sha"),
        }
        if include_details:
            result["assignees"] = [cls._safe_user(a) for a in (data.get("assignees") or [])]
            result["reviewers"] = [cls._safe_user(r) for r in (data.get("reviewers") or [])]
        return result

    @tool_group('read')
    def list_merge_requests(
        self,
        state: Optional[str] = "all",
        page: Optional[int] = None,
        per_page: Optional[int] = 20,
        created_after: Optional[str] = None,
        created_before: Optional[str] = None,
        updated_after: Optional[str] = None,
        updated_before: Optional[str] = None,
        target_branch: Optional[str] = None,
        source_branch: Optional[str] = None,
        author_username: Optional[str] = None,
        labels: Optional[str] = None,
        include_details: bool = False,
        all: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        List merge requests with compact metadata for analytics/metrics workflows (#6212).

        Supports filtering by state, time window (created/updated), branches,
        author and labels. Returns compact structured dictionaries (no raw
        diff content) so it is safe to use for throughput, cycle time, MR
        aging, rejection rate and self-merge calculations.

        Parameters:
            state: opened | closed | locked | merged | all
            page: Page number (ignored when all=True)
            per_page: Results per page (ignored when all=True)
            created_after: Inclusive ISO 8601 lower bound on created_at
            created_before: Inclusive ISO 8601 upper bound on created_at; a bare date covers the whole day
            updated_after: Inclusive ISO 8601 lower bound on updated_at
            updated_before: Inclusive ISO 8601 upper bound on updated_at; a bare date covers the whole day
            target_branch: Filter by target branch
            source_branch: Filter by source branch
            author_username: Filter by author username
            labels: Comma-separated labels to filter by
            include_details: Include assignees/reviewers when True
            all: Fetch all pages when True

        Returns:
            List of compact MR metadata dictionaries.
        """
        params: Dict[str, Any] = {}
        if state and state != "all":
            params["state"] = state
        if created_after:
            params["created_after"] = created_after
        if created_before:
            params["created_before"] = expand_inclusive_upper_bound(created_before)
        if updated_after:
            params["updated_after"] = updated_after
        if updated_before:
            params["updated_before"] = expand_inclusive_upper_bound(updated_before)
        if target_branch:
            params["target_branch"] = target_branch
        if source_branch:
            params["source_branch"] = source_branch
        if author_username:
            params["author_username"] = author_username
        if labels:
            params["labels"] = labels

        try:
            if all:
                params["all"] = True
            else:
                params["page"] = page or 1
                params["per_page"] = per_page or 20
            mrs = self.repo_instance.mergerequests.list(**params)
            return [self._normalize_mr(mr, include_details=include_details) for mr in mrs]
        except Exception as e:
            raise ToolException(f"Unable to list merge requests due to error:\n{e}")

    @tool_group('read')
    def get_merge_request(
        self,
        pr_number: int,
        include_discussions: bool = False,
        include_approvals: bool = False,
        include_pipelines: bool = False,
        include_commits: bool = False,
    ) -> Dict[str, Any]:
        """
        Get compact metadata for a single merge request (#6212).

        Returns structured MR metadata (no raw diff) by default. Heavier
        optional fields (discussions, approvals, pipelines, commits) are only
        included when explicitly requested via the corresponding flags.

        Parameters:
            pr_number: GitLab Merge Request (Pull Request) IID
            include_discussions: Include a compact discussions/notes summary
            include_approvals: Include approval state
            include_pipelines: Include latest pipeline status
            include_commits: Include the list of commits

        Returns:
            Dict of compact MR metadata, optionally extended with requested
            heavy fields.
        """
        try:
            mr = self.repo_instance.mergerequests.get(pr_number)
        except GitlabGetError as e:
            if e.response_code == 404:
                raise ToolException(f"Merge request number {pr_number} wasn't found: {e}")
            raise ToolException(f"Error retrieving merge request {pr_number}: {e}")
        except Exception as e:
            raise ToolException(f"Error retrieving merge request {pr_number}: {e}")

        result = self._normalize_mr(mr, include_details=True)
        result["description"] = getattr(mr, "description", None)

        if include_discussions:
            try:
                discussions = mr.discussions.list(get_all=True)
                result["discussions"] = [
                    {
                        "id": d.id,
                        "notes_count": len(d.attributes.get("notes", []) or []),
                    }
                    for d in discussions
                ]
            except Exception as e:
                result["discussions"] = f"Unable to retrieve discussions: {e}"

        if include_approvals:
            try:
                approvals = mr.approvals.get()
                result["approvals"] = {
                    "approved": getattr(approvals, "approved", None),
                    "approved_by": [self._safe_user(a.get("user")) for a in getattr(approvals, "approved_by", []) or []],
                }
            except Exception as e:
                result["approvals"] = f"Unable to retrieve approvals: {e}"

        if include_pipelines:
            try:
                pipelines = mr.pipelines.list(get_all=False)
                latest = pipelines[0] if pipelines else None
                result["pipeline"] = (
                    {"id": latest.id, "status": latest.status, "web_url": getattr(latest, "web_url", None)}
                    if latest else None
                )
            except Exception as e:
                result["pipeline"] = f"Unable to retrieve pipeline status: {e}"

        if include_commits:
            try:
                commits = mr.commits()
                result["commits"] = [{"sha": c.id, "message": c.message} for c in commits]
            except Exception as e:
                result["commits"] = f"Unable to retrieve commits: {e}"

        return result

    @with_tool_groups
    @extend_with_parent_available_tools
    @extend_with_file_operations
    def get_available_tools(self):
        return [
            {
                "name": "create_branch",
                "ref": self.create_branch,
                "description": self.create_branch.__doc__ or "Create a new branch in the repository.",
                "args_schema": CreateBranchModel,
            },
            {
                "name": "delete_branch",
                "ref": self.delete_branch,
                "description": self.delete_branch.__doc__ or "Delete a branch from the repository. Cannot delete main or master branches.",
                "args_schema": DeleteBranchModel,
            },
            {
                "name": "list_branches_in_repo",
                "ref": self.list_branches_in_repo,
                "description": self.list_branches_in_repo.__doc__ or "List branches in the repository with optional limit and wildcard filtering.",
                "args_schema": ListBranchesInRepoModel,
            },
            {
                "name": "list_files",
                "ref": self.list_files,
                "description": self.list_files.__doc__ or "List files in the repository with optional path, recursive search, and branch.",
                "args_schema": ListFilesModel,
            },
            {
                "name": "list_folders",
                "ref": self.list_folders,
                "description": self.list_folders.__doc__ or "List folders in the repository with optional path, recursive search, and branch.",
                "args_schema": ListFoldersModel,
            },
            {
                "name": "get_issues",
                "ref": self.get_issues,
                "description": self.get_issues.__doc__ or "List issues in the repository with state, pagination and filters.",
                "args_schema": GetIssuesModel,
            },
            {
                "name": "get_issue",
                "ref": self.get_issue,
                "description": self.get_issue.__doc__ or "Get details of a specific issue by its number.",
                "args_schema": GetIssueModel,
            },
            {
                "name": "create_pull_request",
                "ref": self.create_pull_request,
                "description": self.create_pull_request.__doc__ or "Create a pull request (merge request) in the repository.",
                "args_schema": CreatePullRequestModel,
            },
            {
                "name": "comment_on_issue",
                "ref": self.comment_on_issue,
                "description": self.comment_on_issue.__doc__ or "Comment on an issue in the repository.",
                "args_schema": CommentOnIssueModel,
            },
            {
                "name": "comment_on_pr",
                "ref": self.comment_on_pr,
                "description": self.comment_on_pr.__doc__ or "Comment on a pull request (merge request) in the repository.",
                "args_schema": CommentOnPRModel,
            },
            {
                "name": "create_file",
                "ref": self.create_file,
                "description": self.create_file.__doc__ or "Create a new file in the repository.",
                "args_schema": CreateFileModel,
            },
            {
                "name": "read_file",
                "ref": self.read_file,
                "description": self.read_file.__doc__ or "Read the contents of a file in the repository.",
                "args_schema": ReadFileModel,
            },
            {
                "name": "update_file",
                "ref": self.update_file,
                "description": EDIT_FILE_DESCRIPTION,
                "args_schema": UpdateFileModel,
            },
            {
                "name": "append_file",
                "ref": self.append_file,
                "description": self.append_file.__doc__ or "Append content to a file in the repository.",
                "args_schema": AppendFileModel,
            },
            {
                "name": "delete_file",
                "ref": self.delete_file,
                "description": self.delete_file.__doc__ or "Delete a file from the repository.",
                "args_schema": DeleteFileModel,
            },
            {
                "name": "set_active_branch",
                "ref": self.set_active_branch,
                "description": "Set the active branch in the repository.",
                "args_schema": SetActiveBranchModel,
            },
            {
                "name": "get_pr_changes",
                "ref": self.get_pr_changes,
                "description": "Get all changes from a pull request in git diff format.",
                "args_schema": GetPRChangesModel,
            },
            {
                "name": "create_pr_change_comment",
                "ref": self.create_pr_change_comment,
                "description": self.create_pr_change_comment.__doc__ or "Create an inline comment on a specific line in a pull request change. Use get_pr_changes first to see the diff and identify the line index for commenting. The line_number is a 0-based index from the diff output, not the file line number.",
                "args_schema": CreatePRChangeCommentModel,
            },
            {
                "name": "get_commits",
                "ref": self.get_commits,
                "description": "Retrieve a list of commits from the repository.",
                "args_schema": GetCommitsModel,
            },
            {
                "name": "list_merge_requests",
                "ref": self.list_merge_requests,
                "description": self.list_merge_requests.__doc__ or "List merge requests with compact metadata for analytics/metrics workflows.",
                "args_schema": ListMergeRequestsModel,
            },
            {
                "name": "get_merge_request",
                "ref": self.get_merge_request,
                "description": self.get_merge_request.__doc__ or "Get compact metadata for a single merge request.",
                "args_schema": GetMergeRequestModel,
            }
        ]