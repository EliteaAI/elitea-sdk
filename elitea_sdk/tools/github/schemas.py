from typing import Dict, List, Literal, Optional, Any
from pydantic import BaseModel, Field, SecretStr, create_model

from elitea_sdk.tools.utils.tool_prompts import UPDATE_FILE_PROMPT_WITH_PATH


# Base schemas for GitHub API wrapper
class GitHubAuthConfig(BaseModel):
    github_access_token: Optional[SecretStr] = None
    github_username: Optional[str] = None
    github_password: Optional[SecretStr] = None
    github_app_id: Optional[str] = None
    github_app_private_key: Optional[SecretStr] = None
    github_base_url: Optional[str] = None
    # Sign in with GitHub (#7923): the login the platform renews on a 401
    configuration_uuid: Optional[str] = None

class GitHubRepoConfig(BaseModel):
    github_repository: Optional[str] = None
    active_branch: Optional[str] = None
    github_base_branch: Optional[str] = None

# Runtime target: the configured repository is only a default, so every repository-level tool takes this.
REPO_NAME_DESCRIPTION = (
    "Repository in format 'owner/repo'. Leave empty to use the toolkit's repository; "
    "required only when the toolkit has no repository configured."
)


def _repo_name_field():
    return (Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))


# Schemas for API methods
NoInput = create_model("NoInput")

RepoOnlyInput = create_model(
    "RepoOnlyInput",
    repo_name=_repo_name_field(),
)

ListBranchesInput = create_model(
    "ListBranchesInput",
    max_count=(Optional[int], Field(default=100, description="Maximum number of branches to return (default: 100, max: 100)")),
    repo_name=_repo_name_field(),
)

ListPullRequestsInput = create_model(
    "ListPullRequestsInput",
    max_count=(Optional[int], Field(default=100, description="Maximum number of pull requests to return (default: 100, max: 100)")),
    repo_name=_repo_name_field(),
)

BranchName = create_model(
    "BranchName",
    branch_name=(str, Field(description="The name of the branch, e.g. `main`")),
    repo_name=_repo_name_field(),
)

CreateBranchName = create_model(
    "CreateBranchName",
    proposed_branch_name=(str, Field(description="The name of the new branch to create, e.g. `feature-branch`")),
    repo_name=_repo_name_field(),
)

DeleteBranchName = create_model(
    "DeleteBranchName",
    branch_name=(str, Field(description="The name of the branch to delete, e.g. `feature-branch`")),
    force=(Optional[bool], Field(default=False, description="Force deletion even if branch is the current active branch")),
    repo_name=_repo_name_field(),
)

DirectoryPath = create_model(
    "DirectoryPath",
    directory_path=(str, Field(description="The path of the directory, e.g. `src/my_dir`")),
    repo_name=_repo_name_field(),
)

ReadFile = create_model(
    "ReadFile",
    file_path=(str, Field(description="The path to the file to read, e.g. `src/main.py`")),
    branch=(Optional[str], Field(description="The branch to read the file from, e.g. `main`", default=None)),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION)),
    start_line=(Optional[int], Field(default=None, ge=1, description="Starting line number (1-indexed, inclusive). Omit to read from the beginning.")),
    end_line=(Optional[int], Field(default=None, ge=1, description="Ending line number (1-indexed, inclusive). Omit to read to the end.")),
)

UpdateFile = create_model(
    "UpdateFile",
    file_query=(str, Field(description=UPDATE_FILE_PROMPT_WITH_PATH, json_schema_extra={'multiline': True})),
    branch=(str, Field(description="The branch to commit the update to.")),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION)),
    commit_message=(Optional[str], Field(default=None, description="Commit message for the update operation")),
)

CreateFile = create_model(
    "CreateFile",
    file_path=(str, Field(description="The path of the file to create in the repository, e.g. `src/new_file.py` or `images/photo.png`")),
    branch=(str, Field(description="The branch to create the file on.")),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION)),
    file_contents=(Optional[str], Field(
        default=None,
        description="Content for creating new files. Use this for text, code, JSON, or structured data. Leave empty if using filepath to copy existing file."
    )),
    filepath=(Optional[str], Field(
        default=None,
        description="File path in format /{bucket}/{filename} to copy existing artifact. Use this to copy images, PDFs, or any binary files while preserving format. Find filepath in previous messages (file_modified events, generate_image responses, etc.). Leave empty if using file_contents to create new content."
    ))
)

DeleteFile = create_model(
    "DeleteFile",
    file_path=(str, Field(description="The path of the file to delete, e.g. `src/old_file.py`")),
    branch=(str, Field(description="The branch to delete the file from.")),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))
)

GetIssue = create_model(
    "GetIssue",
    issue_number=(int, Field(description="The issue number as a int, e.g. `42`")),
    comments_offset=(Optional[int], Field(
        default=0,
        description="How many comments to skip before the returned window. Use the value named in a previous response's comments_note to read the rest of a long thread.",
        ge=0
    )),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))
)

GetPR = create_model(
    "GetPR",
    pr_number=(int, Field(description="The PR number as a int, e.g. `42`")),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))
)

CreatePR = create_model(
    "CreatePR",
    title=(str, Field(description="Title of the pull request")),
    body=(str, Field(description="Body of the pull request")),
    head=(str, Field(description="The active branch containing the changes")),
    base=(Optional[str], Field(description="The target branch (defaults to github_base_branch)")),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))
)

CommentOnIssue = create_model(
    "CommentOnIssue",
    issue_number=(str, Field(description="The issue or PR number as a string, e.g. `42`")),
    comment=(str, Field(description="The comment text to add to the issue or PR")),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))
)

SearchIssues = create_model(
    "SearchIssues",
    search_query=(str, Field(
        description="Search query using GitHub's issue search syntax. Examples: 'is:open bug', 'author:username', 'label:enhancement', 'milestone:v1.0', 'state:closed assignee:user'. Supports: is:open/closed, is:issue/pr, author:, assignee:, label:, milestone:, created:, updated: filters."
    )),
    repo_name=(Optional[str], Field(
        description="Repository to search in. Format: 'owner/repo'. Example: 'microsoft/vscode'. If None, searches across all accessible repositories.",
        default=None
    )),
    max_count=(Optional[int], Field(
        description="Maximum number of issues to return (default: 30)",
        default=30,
        gt=0
    ))
)

CreateIssue = create_model(
    "CreateIssue",
    title=(str, Field(
        description="The title of the issue. Example: 'Fix authentication bug in login flow'"
    )),
    body=(Optional[str], Field(
        description="The detailed description of the issue in Markdown format. Example: '## Description\\nUsers cannot log in...\\n\\n## Steps to reproduce\\n1. Go to login page\\n2. Enter credentials'",
        default=None
    )),
    repo_name=(Optional[str], Field(
        description="Repository to create the issue in. Format: 'owner/repo'. Example: 'microsoft/vscode'. Leave empty to use the toolkit's repository.",
        default=None
    )),
    labels=(Optional[List[str]], Field(
        description="Labels to attach to the issue. Example: ['bug', 'high-priority']. Must be existing labels in the repository.",
        default=None
    )),
    assignees=(Optional[List[str]], Field(
        description="GitHub usernames to assign the issue to. Example: ['octocat', 'hubot']. Users must have repository access.",
        default=None
    ))
)

UpdateIssue = create_model(
    "UpdateIssue",
    issue_id=(int, Field(
        description="Issue number to update. Example: 42. This is the issue number shown in the URL, not the internal ID."
    )),
    title=(Optional[str], Field(
        description="New title for the issue. Example: '[FIXED] Authentication bug in login flow'",
        default=None
    )),
    body=(Optional[str], Field(
        description="New description in Markdown format. Set to update the full issue body.",
        default=None
    )),
    labels=(Optional[List[str]], Field(
        description="Replace all labels with this list. Example: ['bug', 'wontfix']. Pass empty list [] to remove all labels.",
        default=None
    )),
    assignees=(Optional[List[str]], Field(
        description="Replace all assignees with this list. Example: ['octocat']. Pass empty list [] to unassign everyone.",
        default=None
    )),
    state=(Optional[Literal["open", "closed"]], Field(
        description="Set issue state. Must be 'open' or 'closed'. Example: 'closed' to close the issue.",
        default=None
    )),
    repo_name=(Optional[str], Field(
        description="Repository containing the issue. Format: 'owner/repo'. Example: 'microsoft/vscode'.",
        default=None
    ))
)

LoaderSchema = create_model(
    "LoaderSchema",
    branch=(Optional[str], Field(description="The branch to set as active. If None, the current active branch is used.", default=None)),
    whitelist=(Optional[List[str]], Field(description="A list of file extensions or paths to include. If None, all files are included.", default=None)),
    blacklist=(Optional[List[str]], Field(description="A list of file extensions or paths to exclude. If None, no files are excluded.", default=None)),
    progress_step=(Optional[int], Field(default=5, ge=0, le=100, description="Optional step size for progress reporting during indexing (0-100)"))
)

CreateIssueOnProject = create_model(
    "CreateIssueOnProject",
    board_repo=(str, Field(description="The organization and repository for the board (project). Example: 'org-name/repo-name'")),
    project_title=(str, Field(description="The title of the project to which the issue will be added")),
    title=(str, Field(description="Title for the newly created issue")),
    body=(str, Field(description="Body text for the newly created issue")),
    fields=(Optional[Dict[str, str]], Field(description="Additional key value pairs for issue field configurations", default=None)),
    issue_repo=(Optional[str], Field(description="The issue's organization and repository to link issue on the board. Example: 'org-name/repo-name-2'", default=None))
)

UpdateIssueOnProject = create_model(
    "UpdateIssueOnProject",
    board_repo=(str, Field(description="The organization and repository for the board (project). Example: 'org-name/repo-name'")),
    issue_number=(str, Field(description="The unique number of the issue to update")),
    project_title=(str, Field(description="The title of the project from which to fetch the issue")),
    title=(str, Field(description="New title to set for the issue")),
    body=(str, Field(description="New body content to set for the issue")),
    fields=(Optional[Dict[str, str]], Field(description="A dictionary of additional field values by field names to update. Provide empty string to clear field", default=None)),
    issue_repo=(Optional[str], Field(description="The issue's organization and repository to link issue on the board. Example: 'org-name/repo-name-2'", default=None))
)

GetCommits = create_model(
    "GetCommits",
    repo_name=(Optional[str], Field(
        default=None,
        description="Repository to get commits from. Format: 'owner/repo'. Example: 'microsoft/vscode'. Leave empty to use the toolkit's repository."
    )),
    sha=(Optional[str], Field(
        description="Commit SHA or branch name to start listing from. Example: 'main', 'abc123def'. Lists commits reachable from this ref.",
        default=None
    )),
    path=(Optional[str], Field(
        description="Filter commits that affect this file/directory path. Example: 'src/main.py', 'docs/'. Shows only commits touching these files.",
        default=None
    )),
    since=(Optional[str], Field(
        description="Return commits after this date (ISO 8601 format). Example: '2024-01-01T00:00:00Z', '2024-01-01'.",
        default=None
    )),
    until=(Optional[str], Field(
        description="Return commits before this date (ISO 8601 format). Example: '2024-12-31T23:59:59Z', '2024-12-31'.",
        default=None
    )),
    author=(Optional[str], Field(
        description="Filter by commit author. Can be GitHub username or email. Example: 'octocat', 'user@example.com'.",
        default=None
    )),
    max_count=(Optional[int], Field(
        description="Maximum number of commits to return (default: 30, max recommended: 100 for performance).",
        default=30,
        gt=0
    ))
)

GetCommitChanges = create_model(
    "GetCommitChanges",
    sha=(str, Field(description="The commit SHA to get changed files for")),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))
)

GetCommitsDiff = create_model(
    "GetCommitsDiff",
    base_sha=(str, Field(description="The base commit SHA to compare from")),
    head_sha=(str, Field(description="The head commit SHA to compare to")),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))
)

ApplyGitPatch = create_model(
    "ApplyGitPatch",
    patch_content=(str, Field(description="The git patch content in unified diff format")),
    commit_message=(Optional[str], Field(description="Commit message for the patch application", default="Apply git patch")),
    branch=(str, Field(description="The branch to apply the patch to.")),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))
)

ApplyGitPatchFromArtifact = create_model(
    "ApplyGitPatchFromArtifact",
    bucket_name=(str, Field(description="Name of the artifact bucket containing the patch file")),
    file_name=(str, Field(description="Name of the patch file to download and apply")),
    commit_message=(Optional[str], Field(description="Commit message for the patch application", default="Apply git patch from artifact")),
    branch=(str, Field(description="The branch to apply the patch to.")),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))
)

TriggerWorkflow = create_model(
    "TriggerWorkflow",
    workflow_id=(str, Field(description="The ID or file name of the workflow to trigger (e.g., 'build.yml', '1234567')")),
    ref=(str, Field(description="The branch or tag reference to trigger the workflow on (e.g., 'main', 'v1.0.0')")),
    inputs=(Optional[Dict[str, Any]], Field(description="Optional inputs for the workflow, as defined in the workflow file", default=None)),
    repo_name=(Optional[str], Field(default=None, description=REPO_NAME_DESCRIPTION))
)

GetWorkflowStatus = create_model(
    "GetWorkflowStatus",
    run_id=(str, Field(description="The ID of the workflow run to get status for")),
    repo_name=(Optional[str], Field(description="Name of the repository to get workflow status from", default=None))
)

GetWorkflowRuns = create_model(
    "GetWorkflowRuns",
    workflow_id=(Optional[str], Field(description="Optional workflow ID or file name (e.g., 'build.yml', '1234567') to list runs of. If None, lists runs of all workflows in the repository.", default=None)),
    branch=(Optional[str], Field(description="Only return runs for this branch.", default=None)),
    status=(Optional[Literal[
        "completed", "action_required", "cancelled", "failure", "neutral", "skipped", "stale", "success",
        "timed_out", "in_progress", "queued", "requested", "waiting", "pending",
    ]], Field(description="Only return runs with this status or conclusion (e.g., 'queued', 'in_progress', 'completed', 'success', 'failure', 'cancelled').", default=None)),
    event=(Optional[str], Field(description="Only return runs triggered by this event (e.g., 'push', 'pull_request', 'workflow_dispatch', 'schedule').", default=None)),
    limit=(int, Field(description="Maximum number of runs to return (1-100). Most recent first.", default=10, ge=1, le=100)),
    repo_name=(Optional[str], Field(default=None, description="Name of the repository (e.g., 'owner/repo'). If None, uses the default repository."))
)

GetWorkflowLogs = create_model(
    "GetWorkflowLogs",
    run_id=(str, Field(description="The ID of the workflow run to get logs for")),
    repo_name=(Optional[str], Field(description="Name of the repository to get workflow logs from", default=None)),
    include_logs=(bool, Field(description="If True, fetches full log content. If False (default), returns only job metadata without log content.", default=False)),
    include_artifacts=(bool, Field(description="If True, includes list of artifacts from the run. Defaults to False.", default=False)),
    failed_only=(bool, Field(description="If True (with include_logs=True), fetches logs only from failed jobs to reduce output size.", default=False))
)

GenericGithubAPICall = create_model(
    "GenericGithubAPICall",
    method=(str, Field(description="The GitHub API method to call (e.g., 'get_repo', 'get_user')")),
    method_kwargs=(Optional[Dict[str, Any]], Field(description="Keyword arguments for the API method as a dictionary")),
    repo_name=(Optional[str], Field(default=None, description=(
        "Repository that repository-level methods run on, in format 'owner/repo'. Leave empty to use the "
        "toolkit's repository. Not needed for account-level methods such as 'get_user'."))),
)

# Schema for get_me - no input required
GetMe = create_model("GetMe")

# Schema for search_code - search code across GitHub repositories
SearchCode = create_model(
    "SearchCode",
    query=(str, Field(
        description="Search query using GitHub's code search syntax. Examples: 'content:Skill language:Java org:github', 'NOT is:archived language:Python', 'repo:owner/repo class MyClass'. Supports: language:, repo:, org:, path:, filename:, extension:, content: filters."
    )),
    sort=(Optional[Literal["indexed"]], Field(
        default=None,
        description="Sort field. Only 'indexed' is supported for code search (sorts by last indexed time)"
    )),
    order=(Optional[Literal["asc", "desc"]], Field(
        default=None,
        description="Sort order: 'asc' or 'desc'. Default is 'desc'"
    )),
    per_page=(Optional[int], Field(
        default=30,
        description="Number of results per page (max 100)",
        gt=0,
        le=100
    )),
    page=(Optional[int], Field(
        default=1,
        description="Page number for pagination",
        gt=0
    )),
    repo_name=(Optional[str], Field(default=None, description=(
        "Repository to search in format 'owner/repo'. Leave empty to use the toolkit's repository. "
        "Ignored when the query already has a repo:, org: or user: qualifier."))),
)

ListProjectIssues = create_model(
    "ListProjectIssues",
    board_repo=(str, Field(description="The organization and repository for the board (project). Example: 'org-name/repo-name'")),
    project_number=(int, Field(description="The project number as shown in the project URL")),
    items_count=(Optional[int], Field(description="Maximum number of items to retrieve", default=100, gt=0))
)

SearchProjectIssues = create_model(
    "SearchProjectIssues",
    board_repo=(str, Field(description="The organization and repository for the board (project). Example: 'org-name/repo-name'")),
    project_number=(int, Field(description="The project number as shown in the project URL")),
    search_query=(str, Field(description="Search query for filtering issues. Examples: 'status:In Progress', 'release:v1.0'")),
    items_count=(Optional[int], Field(description="Maximum number of items to retrieve", default=100, gt=0))
)

ListProjectViews = create_model(
    "ListProjectViews",
    board_repo=(str, Field(description="The organization and repository for the board (project). Format: 'org-name/repo-name'")),
    project_number=(int, Field(description="The project number (visible in the project URL)")),
    first=(Optional[int], Field(description="Number of views to fetch", default=100)),
    after=(Optional[str], Field(description="Cursor for pagination", default=None))
)

GetProjectItemsByView = create_model(
    "GetProjectItemsByView",
    board_repo=(str, Field(description="The organization and repository for the board (project). Format: 'org-name/repo-name'")),
    project_number=(int, Field(description="The project number (visible in the project URL)")),
    view_number=(int, Field(description="The view number to filter by")),
    first=(Optional[int], Field(description="Number of items to fetch", default=100)),
    after=(Optional[str], Field(description="Cursor for pagination", default=None)),
    filter_by=(Optional[Dict[str, Dict[str, str]]], Field(description="Dictionary containing filter parameters. Format: {'field_name': {'value': 'value'}}", default=None))
)