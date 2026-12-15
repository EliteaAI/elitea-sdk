import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union, Any, Generator

import pandas as pd
from langchain_core.documents import Document
from langchain_core.tools import ToolException
from openai import BadRequestError
from pydantic import SecretStr, create_model, model_validator
from pydantic.fields import Field, PrivateAttr
from testrail_api import StatusCodeError, TestRailAPI

from ..chunkers.code.constants import get_file_extension, image_extensions
from ..non_code_indexer_toolkit import NonCodeIndexerToolkit
from ..utils import normalize_base_url
from ..utils.source_info import join_location, web_host
from ..utils.available_tools_decorator import extend_with_parent_available_tools
from ..utils.serialization import serialize_tool_result
from ...runtime.utils.utils import IndexerKeywords
from ..utils.tool_groups import tool_group, with_tool_groups

try:
    from elitea_sdk.runtime.langchain.interfaces.llm_processor import get_embeddings
except ImportError:
    from elitea_sdk.langchain.interfaces.llm_processor import get_embeddings

logger = logging.getLogger(__name__)


def _output_format_field():
    """Shared schema field for the `output_format` argument (DRY across tools)."""
    return (
        Literal["json", "csv", "markdown"],
        Field(
            default="json",
            description="Desired output format. Supported values: 'json', 'csv', 'markdown'. Defaults to 'json'.",
        ),
    )


def _epoch_to_iso(value):
    """Normalize a Unix-epoch timestamp to an ISO-8601 UTC string.

    LLMs reason poorly about raw epoch ints, so timestamp fields are surfaced as
    ISO-8601. Non-numeric, falsy (0/None) or out-of-range values pass through
    unchanged.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value:
        return value
    try:
        return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()
    except (ValueError, OSError, OverflowError):
        return value


def _project_records(records, allowlist, fallback_key, timestamp_fields=()):
    """Project TestRail records onto a field allowlist for consistent output.

    Shared by every read tool (sections/suites/runs/results). Beyond the
    allowlist, any TestRail custom field (custom_*) is passed through, and the
    given timestamp fields are normalized to ISO-8601. Non-dict records become
    {fallback_key: str(record)}.
    """
    timestamps = set(timestamp_fields)
    projected_records = []
    for record in records:
        if isinstance(record, dict):
            projected = {field: record[field] for field in allowlist if field in record}
            projected.update({k: v for k, v in record.items() if k.startswith("custom_")})
            for field in timestamps:
                if field in projected:
                    projected[field] = _epoch_to_iso(projected[field])
            projected_records.append(projected)
        else:
            projected_records.append({fallback_key: str(record)})
    return projected_records

_case_properties_description="""
        Properties of new test case in a key-value format: testcase_field_name=testcase_field_value.
        Possible arguments
            :key template_id: int
                The ID of the template (field layout)
            :key type_id: int
                The ID of the case type
            :key priority_id: int
                The ID of the case priority
            :key estimate: str
                The estimate, e.g. "30s" or "1m 45s"
            :key milestone_id: int
                The ID of the milestone to link to the test case
            :key refs: str
                A comma-separated list of references/requirements

        Custom fields are supported as well and must be submitted with their
        system name, prefixed with 'custom_', e.g.:
        {
            ...
            "template_id": 1,
            "custom_preconds": "These are the preconditions for a test case",
            "custom_steps": "Step-by-step instructions for the test.",
            "custom_expected": "The final expected result."
            ...
        }
        OR
        {
            ...
            "template_id": 2,
            "custom_preconds": "These are the preconditions for a test case",
            "custom_steps_separated": [
                {"content": "Step 1 description", "expected": "Step 1 expected result"},
                {"content": "Step 2 description", "expected": "Step 2 expected result"},
                {"shared_step_id": 5}
            ]
            ...
        }

        The following custom field types are supported:
            Checkbox: bool
                True for checked and false otherwise
            Date: str
                A date in the same format as configured for TestRail and API user
                (e.g. "07/08/2013")
            Dropdown: int
                The ID of a dropdown value as configured in the field configuration
            Integer: int
                A valid integer
            Milestone: int
                The ID of a milestone for the custom field
            Multi-select: list
                An array of IDs as configured in the field configuration
            Steps: list
                An array of objects specifying the steps. Also see the example below.
            String: str
                A valid string with a maximum length of 250 characters
            Text: str
                A string without a maximum length
            URL: str
                A string with matches the syntax of a URL
            User: int
                The ID of a user for the custom field

        **Notes for `steps` and `expected`:**
        - The `steps` field can take one of two forms based on template id:
          1. A **string** for simple test steps, mapped to `custom_steps`.
             - Template ID should be 1 passed as default
             - The `expected` field in this case should also be a **string** and is mapped to `custom_expected`.
          2. A **list of dictionaries** for detailed step-by-step instructions, mapped to `custom_steps_separated`.
             - Template ID should be 2 passed as default
             - Each dictionary requires a `content` key for the step text and an `expected` key for the individual expected outcome.
             - If `shared_step_id` is included, it is preserved for that step.
        - `expected` values must always be strings and are required when `steps` is a single string or may be supplied per step when `steps` is a list.
        """

getCase = create_model("getCase", testcase_id=(str, Field(description="Testcase id")))

getCases = create_model(
    "getCases",
    project_id=(str, Field(description="Project id")),
    output_format=_output_format_field(),
    keys=(
        Optional[List[str]],
        Field(
            default=["title", "id"],
            description="A list of case field keys to include in the data output. If None, defaults to ['title', 'id'].",
        ),
    ),
    suite_id=(Optional[str],
              Field(
                  default=None,
                  description="[Optional] Suite id for test cases extraction in case "
                              "project is in multiple suite mode (setting 3)",
              ),
              ),
)

getCasesByFilter = create_model(
    "getCasesByFilter",
    project_id=(str, Field(description="Project id")),
    json_case_arguments=(
        Union[str, dict],
        Field(
            description="""
        JSON (as a string or dictionary) of the test case arguments used to filter test cases.

        Supported args:
        :key suite_id: int
                The ID of the test suite (optional if the project is operating in
                single suite mode)
            :key created_after: int/datetime
                Only return test cases created after this date (as UNIX timestamp).
            :key created_before: int/datetime
                Only return test cases created before this date (as UNIX timestamp).
            :key created_by: List[int] or comma-separated string
                A comma-separated list of creators (user IDs) to filter by.
            :key filter: str
                Only return cases with matching filter string in the case title
            :key limit: int
                The number of test cases the response should return
                (The response size is 250 by default) (requires TestRail 6.7 or later)
            :key milestone_id: List[int] or comma-separated string
                A comma-separated list of milestone IDs to filter by (not available
                if the milestone field is disabled for the project).
            :key offset: int
                Where to start counting the tests cases from (the offset)
            :key priority_id: List[int] or comma-separated string
                A comma-separated list of priority IDs to filter by.
            :key refs: str
                A single Reference ID (e.g. TR-1, 4291, etc.)
            :key section_id: int
                The ID of a test case section
            :key template_id: List[int] or comma-separated string
                A comma-separated list of template IDs to filter by
            :key type_id: List[int] or comma-separated string
                A comma-separated list of case type IDs to filter by.
            :key updated_after: int/datetime
                Only return test cases updated after this date (as UNIX timestamp).
            :key updated_before: int/datetime
                Only return test cases updated before this date (as UNIX timestamp).
            :key updated_by: List[int] or comma-separated string
                A comma-separated list of user IDs who updated test cases to filter by.
        """
        ),
    ),
    output_format=(
        Literal["json", "csv", "markdown"],
        Field(

            description="Desired output format. Supported values: 'json', 'csv', 'markdown'. Defaults to 'json'.",
        ),
    ),
    keys=(
        Optional[List[str]],
        Field(
            default=None,
            description="A list of case field keys to include in the data output",
        ),
    ),
)

addCase = create_model(
    "addCase",
    section_id=(str, Field(description="Section id")),
    title=(str, Field(description="Title")),
    case_properties=(str, Field(description="JSON string of test case properties. " + _case_properties_description, default="{}")),
)

addCases = create_model(
    "addCases",
    add_test_cases_data=(str, Field(description=("Json string with array of test cases to create in format [{section_id: str, title: str, case_properties: obj}, ...]"
                                           "Where:"
                                           "section_id (required) - Section id"
                                           "title (required) - Title"
                                           "case_properties (optional) - " + _case_properties_description + "default: {}"))
                         )
)

addFileToCase = create_model(
    "addFileToCase",
    case_id=(str, Field(description="The ID of the test case to attach the file to")),
    filepath=(str, Field(description="File path in format /{bucket}/{filename} from artifact storage")),
    filename=(Optional[str], Field(description="The name of the file to upload. If not provided, uses the original filename from artifact.", default=None)),
    embed_in_field=(Optional[str], Field(
        description=(
            "Optional: the custom field name to embed the uploaded file inline "
            "(e.g. 'custom_steps', 'custom_preconds', 'custom_expected'). "
            "Works for any file type — TestRail renders all attachments as inline icons "
            "using the data-attachment-id attribute. "
            "You can provide prefix/suffix text around the attachment using embed_text_before and embed_text_after."
        ),
        default=None,
    )),
    embed_text_before=(Optional[str], Field(
        description="Text/HTML to insert before the inline attachment in the field. Example: 'Expected UI state:<br/>'",
        default="",
    )),
    embed_text_after=(Optional[str], Field(
        description="Text/HTML to insert after the inline attachment in the field.",
        default="",
    )),
)

updateCase = create_model(
    "updateCase",
    case_id=(str, Field(description="Case ID")),
    case_properties=(
        str,
        Field(
            description="""JSON string of test case properties to update.
        Properties of new test case in a key-value format: testcase_field_name=testcase_field_value.
        Possible arguments
            :key title: str
                    The title of the test case
            :key section_id: int
                The ID of the section (requires TestRail 6.5.2 or later)
            :key template_id: int
                The ID of the template (field layout)
            :key type_id: int
                The ID of the case type
            :key priority_id: int
                The ID of the case priority
            :key estimate: str
                The estimate, e.g. "30s" or "1m 45s"
            :key milestone_id: int
                The ID of the milestone to link to the test case
            :key refs: str
                A comma-separated list of references/requirements

        Custom fields are supported as well and must be submitted with their
        system name, prefixed with 'custom_', e.g.:
        {
            ...
            "template_id": 1,
            "custom_preconds": "These are the preconditions for a test case",
            "custom_steps": "Step-by-step instructions for the test.",
            "custom_expected": "The final expected result."
            ...
        }
        OR
        {
            ...
            "template_id": 2,
            "custom_preconds": "These are the preconditions for a test case",
            "custom_steps_separated": [
                {"content": "Step 1 description", "expected": "Step 1 expected result"},
                {"content": "Step 2 description", "expected": "Step 2 expected result"},
                {"shared_step_id": 5}
            ]
            ...
        }

        The following custom field types are supported:
            Checkbox: bool
                True for checked and false otherwise
            Date: str
                A date in the same format as configured for TestRail and API user
                (e.g. "07/08/2013")
            Dropdown: int
                The ID of a dropdown value as configured in the field configuration
            Integer: int
                A valid integer
            Milestone: int
                The ID of a milestone for the custom field
            Multi-select: list
                An array of IDs as configured in the field configuration
            Steps: list
                An array of objects specifying the steps. Also see the example below.
            String: str
                A valid string with a maximum length of 250 characters
            Text: str
                A string without a maximum length
            URL: str
                A string with matches the syntax of a URL
            User: int
                The ID of a user for the custom field

        **Notes for `steps` and `expected`:**
        - The `steps` field can take one of two forms based on template id:
          1. A **string** for simple test steps, mapped to `custom_steps`.
             - Template ID should be 1 passed as default
             - The `expected` field in this case should also be a **string** and is mapped to `custom_expected`.
          2. A **list of dictionaries** for detailed step-by-step instructions, mapped to `custom_steps_separated`.
             - Template ID should be 2 passed as default
             - Each dictionary requires a `content` key for the step text and an `expected` key for the individual expected outcome.
             - If `shared_step_id` is included, it is preserved for that step.
        - `expected` values must always be strings and are required when `steps` is a single string or may be supplied per step when `steps` is a list.

        **Embedding images inline in rich-text fields:**
        Rich-text fields (custom_preconds, custom_steps, custom_expected) support inline images.
        To embed an image, first attach the file using add_file_to_case to get an attachment_id,
        then include this HTML in the field value:
            <img src="index.php?/attachments/get/ATTACHMENT_ID" />
        Example:
        {
            "custom_steps": "Step 1: Verify the image:<br/><img src=\"index.php?/attachments/get/123\" />"
        }
        Alternatively, use add_file_to_case with the embed_in_field parameter to do both in one step.
        """,
            default="{}",
        ),
    ),
)

deleteCase = create_model(
    "deleteCase",
    case_id=(str, Field(description="The ID of the test case to delete")),
    soft_delete=(bool, Field(default=True, description="If True, marks the case as deleted (soft delete). If False, permanently deletes the case. Default is True.")),
)

getSuites = create_model(
    "getSuites",
    project_id=(str, Field(description="Project id")),
    output_format=_output_format_field(),
)

getSections = create_model(
    "getSections",
    project_id=(str, Field(description="Project id")),
    suite_id=(
        Optional[str],
        Field(
            default=None,
            description="[Optional] Suite id for sections extraction in case "
                        "project is in multiple suite mode (setting 2 or 3). "
                        "If omitted in multi-suite mode, sections from all suites are returned.",
        ),
    ),
    output_format=_output_format_field(),
)

_section_properties_description = (
    "Optional properties of the section. Supported keys: "
    "- description (str): the description of the section. "
    "- suite_id (int): the ID of the test suite (ignored in single-suite mode, required otherwise). "
    "- parent_id (int): the ID of the parent section, to build section hierarchies."
)

addSection = create_model(
    "addSection",
    project_id=(str, Field(description="Project id the section belongs to")),
    name=(str, Field(description="Name of the new section")),
    section_properties=(
        Optional[Union[str, dict]],
        Field(description="Section properties as a JSON string or dict. " + _section_properties_description, default="{}"),
    ),
)

deleteSection = create_model(
    "deleteSection",
    section_id=(str, Field(description="The ID of the section to delete")),
    soft_delete=(bool, Field(
        default=False,
        description="If True, performs a TestRail 'soft' dry run: returns the data that "
                    "would be affected WITHOUT deleting anything. If False (default), "
                    "permanently deletes the section and all of its test cases, tests and "
                    "results (this cannot be undone).",
    )),
)

_run_filter_description = (
    "Optional filters for the test runs, as a JSON string or dict. Supported keys: "
    "- created_after (int): only runs created after this UNIX timestamp. "
    "- created_before (int): only runs created before this UNIX timestamp. "
    "- created_by (list[int] or comma-separated string): filter by creator user IDs. "
    "- is_completed (bool or 0/1): true/1 for completed runs only, false/0 for active runs only. "
    "- limit (int): limit the number of runs returned. "
    "- offset (int): skip this many runs (for paging). "
    "- milestone_id (list[int] or comma-separated string): filter by milestone IDs. "
    "- refs_filter (str): a single Reference ID (e.g. TR-1, 4291). "
    "- suite_id (list[int] or comma-separated string): filter by test suite IDs."
)

getRun = create_model(
    "getRun",
    run_id=(str, Field(description="Test run id")),
    output_format=_output_format_field(),
)

getRuns = create_model(
    "getRuns",
    project_id=(str, Field(
        description="Project id. Only returns test runs that are NOT part of a test plan; "
                    "use a test-plan tool for plan-bound runs."
    )),
    run_filter=(
        Optional[Union[str, dict]],
        Field(default=None, description="[Optional] " + _run_filter_description),
    ),
    output_format=_output_format_field(),
)

_result_filter_description = (
    "Optional filters for the results, as a JSON string or dict. Supported keys: "
    "- status_id (list[int] or comma-separated string): filter by status IDs "
    "(built-in: 1 Passed, 2 Blocked, 4 Retest, 5 Failed). "
    "- defects_filter (str): a single Defect ID (e.g. TR-1, 4291). "
    "- created_after (int): only results created after this UNIX timestamp (run-level only). "
    "- created_before (int): only results created before this UNIX timestamp (run-level only). "
    "- created_by (list[int] or comma-separated string): filter by creator user IDs (run-level only). "
    "Pagination is handled automatically; 'limit'/'offset' are ignored."
)

getResultsForRun = create_model(
    "getResultsForRun",
    run_id=(str, Field(description="Test run id")),
    result_filter=(
        Optional[Union[str, dict]],
        Field(default=None, description="[Optional] " + _result_filter_description),
    ),
    output_format=_output_format_field(),
)

getResultsForCase = create_model(
    "getResultsForCase",
    run_id=(str, Field(description="Test run id")),
    case_id=(str, Field(description="Test case id")),
    result_filter=(
        Optional[Union[str, dict]],
        Field(default=None, description="[Optional] " + _result_filter_description),
    ),
    output_format=_output_format_field(),
)

getResults = create_model(
    "getResults",
    test_id=(str, Field(description="Test id (a 'test' is an instance of a case within a run; list them via get_tests)")),
    result_filter=(
        Optional[Union[str, dict]],
        Field(default=None, description="[Optional] " + _result_filter_description),
    ),
    output_format=_output_format_field(),
)

SUPPORTED_KEYS = {
    "id", "title", "section_id", "template_id", "type_id", "priority_id", "milestone_id",
    "refs", "created_by", "created_on", "updated_by", "updated_on", "estimate",
    "estimate_forecast", "suite_id", "display_order", "is_deleted", "case_assignedto_id",
    "custom_automation_type", "custom_preconds", "custom_steps", "custom_testrail_bdd_scenario",
    "custom_expected", "custom_steps_separated", "custom_mission", "custom_goals"
}


class TestrailAPIWrapper(NonCodeIndexerToolkit):
    index_source_type = "testrail"
    index_item_labels = ('test case', 'test cases')
    url: str
    password: Optional[SecretStr] = None,
    email: Optional[str] = None,
    _client: Optional[TestRailAPI] = PrivateAttr() # Private attribute for the TestRail client

    @model_validator(mode="before")
    @classmethod
    def validate_toolkit(cls, values):
        try:
            from testrail_api import TestRailAPI
        except ImportError:
            raise ImportError(
                "`testrail_api` package not found, please run "
                "`pip install testrail_api`"
            )

        values["url"] = normalize_base_url(values["url"])
        return super().validate_toolkit(values)

    @model_validator(mode="after")
    def connect_client(self):
        """Build this instance's TestRail client; on the class, the last toolkit built would replace the client of every other one (#7987)."""
        self._client = TestRailAPI(self.url, self.email, (self.password.get_secret_value() if self.password else None))
        return self

    @staticmethod
    def _format_status_error(e: StatusCodeError) -> str:
        """Extracts a human-readable message from StatusCodeError."""
        try:
            status_code = e.args[0] if e.args else 'Unknown'
            content = e.args[3] if len(e.args) > 3 else b''
            if isinstance(content, bytes):
                content = content.decode('utf-8', errors='replace')
            error_data = json.loads(content)
            detail = error_data.get('error', content)
        except (json.JSONDecodeError, IndexError, TypeError):
            detail = str(e)
            status_code = ''
        if status_code:
            return f"TestRail API error {status_code}: {detail}"
        return f"TestRail API error: {detail}"

    def _is_suite_id_required(self, project_id: str) -> bool:
        """
        Returns True if project requires suite_id (multiple suite or baselines mode), otherwise False.
        Args:
            project_id: The TestRail project ID to check
        """
        project = self._client.projects.get_project(project_id=project_id)
        # 1 for single suite mode, 2 for single suite + baselines, 3 for multiple suites
        suite_mode = project.get('suite_mode', 1)
        return suite_mode == 2 or suite_mode == 3

    def _fetch_cases_with_suite_handling(
        self, 
        project_id: str, 
        suite_id: Optional[str] = None, 
        **api_params
    ) -> List[Dict]:
        """
        Unified method to fetch test cases with proper TestRail suite mode handling.
        
        Args:
            project_id: The TestRail project ID
            suite_id: Optional suite ID to filter by
            **api_params: Additional parameters to pass to the get_cases API call
            
        Returns:
            List of test case dictionaries
        """
        def _extract_cases_from_response(response):
            """Extract cases from API response, supporting both old and new testrail_api versions."""
            return response.get('cases', []) if isinstance(response, dict) else response

        suite_required = self._is_suite_id_required(project_id=project_id)
        all_cases = []

        if suite_required:
            # Suite modes 2 & 3: Require suite_id parameter
            if suite_id:
                response = self._client.cases.get_cases(
                    project_id=project_id, suite_id=int(suite_id), **api_params
                )
                cases_from_suite = _extract_cases_from_response(response)
                all_cases.extend(cases_from_suite)
            else:
                suites = self._get_raw_suites(project_id)
                suite_ids = [suite['id'] for suite in suites if 'id' in suite]
                for current_suite_id in suite_ids:
                    try:
                        response = self._client.cases.get_cases(
                            project_id=project_id, suite_id=int(current_suite_id), **api_params
                        )
                        cases_from_suite = _extract_cases_from_response(response)
                        all_cases.extend(cases_from_suite)
                    except StatusCodeError:
                        continue
        else:
            # Suite mode 1: Can fetch all cases directly without suite_id
            try:
                response = self._client.cases.get_cases(project_id=project_id, **api_params)
                cases_from_project = _extract_cases_from_response(response)
                all_cases.extend(cases_from_project)
            except StatusCodeError as e:
                logger.warning(f"Unable to fetch cases at project level: {e}")

        return all_cases

    @tool_group('write')
    def add_cases(self, add_test_cases_data: str):
        """Adds new test cases into Testrail per defined parameters.
                add_test_cases_data: str - JSON string which includes list of objects with following parameters:
                    section_id: str - test case section id.
                    title: str - new test case title.
                    case_properties: dict[str, str] - properties of new test case, for examples:
                        :key template_id: int
                        The ID of the template
                        :key type_id: int
                        The ID of the case type
                        :key priority_id: int
                        The ID of the case priority
                        :key estimate: str
                        The estimate, e.g. "30s" or "1m 45s"
                        etc.
                        Custom fields are supported with prefix 'custom_', e.g.:
                        :custom_steps: str
                        Steps in String format (requires template_id: 1)
                        :custom_steps_separated: dict
                        Steps in Dict format (requires template_id: 2)
                        :custom_preconds: str
                        These are the preconditions for a test case
                """
        test_cases = json.loads(add_test_cases_data)
        results = []
        for test_case in test_cases:
            results.append(
                self.add_case(test_case['section_id'], test_case['title'], json.dumps(test_case.get('case_properties', {})))
            )
        return results

    @tool_group('write')
    def add_case(self, section_id: str, title: str, case_properties: str = "{}"):
        """Adds new test case into Testrail per defined parameters.
        Parameters:
            section_id: str - test case section id.
            title: str - new test case title.
            case_properties: dict[str, str] - properties of new test case, for examples:
                :key template_id: int
                The ID of the template
                :key type_id: int
                The ID of the case type
                :key priority_id: int
                The ID of the case priority
                :key estimate: str
                The estimate, e.g. "30s" or "1m 45s"
                etc.
                Custom fields are supported with prefix 'custom_', e.g.:
                :custom_steps: str
                Steps in String format (requires template_id: 1)
                :custom_steps_separated: dict
                Steps in Dict format (requires template_id: 2)
                :custom_preconds: str
                These are the preconditions for a test case
        """
        try:
            props = json.loads(case_properties) if isinstance(case_properties, str) else (case_properties or {})
            created_case = self._client.cases.add_case(
                section_id=section_id, title=title, **props
            )
        except (json.JSONDecodeError, ValueError) as e:
            raise ToolException(f"Invalid JSON in case_properties: {e}")
        except StatusCodeError as e:
            raise ToolException(f"Unable to add new testcase {e}")
        return f"New test case has been created: id - {created_case['id']} at '{created_case['created_on']}'"

    @tool_group('read')
    def get_case(self, testcase_id: str) -> dict:
        """Extracts information about single test case from Testrail"""
        try:
            extracted_case = self._client.cases.get_case(testcase_id)
        except StatusCodeError as e:
            raise ToolException(f"Unable to extract testcase {e}")
        return extracted_case

    @tool_group('read')
    def get_cases(
        self, project_id: str, output_format: str = "json", keys: Optional[List[str]] = None,
            suite_id: Optional[str] = None
    ) -> str:
        """
        Extracts a list of test cases in the specified format: `json`, `csv`, or `markdown`.

        Args:
            project_id (str): The project ID to extract test cases from.
            output_format (str): Desired output format. Options are 'json', 'csv', 'markdown'.
                                Default is 'json'.
            keys (List[str]): A list of case field keys to include in the data output.
                              If None, defaults to ['id', 'title'].

        Returns:
            str: A representation of the test cases in the specified format
        """
        if keys is None:
            keys = ["title", "id"]

        invalid_keys = [key for key in keys if key not in SUPPORTED_KEYS]

        try:
            # Use unified suite handling method
            cases = self._fetch_cases_with_suite_handling(project_id=project_id, suite_id=suite_id)

            extracted_cases_data = [
                {key: case.get(key, "N/A") for key in keys} for case in cases
            ]

            result = self._to_markup(extracted_cases_data, output_format)

            if invalid_keys:
                return f"{result}\n\nInvalid keys: {', '.join(invalid_keys)}"

            return result
        except StatusCodeError as e:
            raise ToolException(self._format_status_error(e))

    @tool_group('read')
    def get_cases_by_filter(
        self,
        project_id: str,
        json_case_arguments: Union[str, dict],
        output_format: str = "json",
        keys: Optional[List[str]] = None
    ) -> str:
        """
        Extracts test cases from a specified project based on given case attributes.

        Args:
            project_id (str): The project ID to extract test cases from.
            json_case_arguments (Union[str, dict]): The filter attributes for case extraction.
                                                    Can be a JSON string or a dictionary.
            output_format (str): Desired output format. Options are 'json', 'csv', 'markdown'.
                                 Default is 'json'.
            keys (Optional[List[str]]): An optional list of case field keys to include in the data output.

        Returns:
            str: A representation of the test cases in the specified format.
        """
        if keys:
            invalid_keys = [key for key in keys if key not in SUPPORTED_KEYS]

        try:
            if isinstance(json_case_arguments, str):
                params = json.loads(json_case_arguments)
            elif isinstance(json_case_arguments, dict):
                params = json_case_arguments
            else:
                raise ToolException(
                    "json_case_arguments must be a JSON string or dictionary."
                )
            self._log_tool_event(message=f"Extract test cases per filter {params}", tool_name='get_cases_by_filter')
            
            # Extract suite_id from params for unified handling
            suite_id_in_params = params.pop('suite_id', None)
            suite_id = str(suite_id_in_params) if suite_id_in_params else None
            
            # Use unified suite handling method with remaining filter parameters
            cases = self._fetch_cases_with_suite_handling(
                project_id=project_id, 
                suite_id=suite_id, 
                **params
            )

            self._log_tool_event(message="Test cases were extracted", tool_name='get_cases_by_filter')

            if keys is None:
                return self._to_markup(cases, output_format)

            extracted_cases_data = []
            for case in cases:
                case_dict = {}
                for key in keys:
                    if key in case:
                        case_dict[key] = case[key]
                if case_dict:
                    extracted_cases_data.append(case_dict)

            result = self._to_markup(extracted_cases_data, output_format)

            if invalid_keys:
                return f"{result}\n\nInvalid keys: {', '.join(invalid_keys)}"

            return result
        except StatusCodeError as e:
            raise ToolException(self._format_status_error(e))
        except (ValueError, json.JSONDecodeError) as e:
            raise ToolException(f"Invalid parameter for json_case_arguments: {e}")

    @tool_group('write')
    def update_case(self, case_id: str, case_properties: str = "{}"):
        """Updates an existing test case. Partial updates are supported.
        Pass case_properties as a JSON string with the fields to update.
        Supports custom fields (custom_steps, custom_preconds, custom_expected, etc.)
        and inline image embedding via HTML img tags.
        """
        try:
            props = json.loads(case_properties) if isinstance(case_properties, str) else (case_properties or {})
            updated_case = self._client.cases.update_case(
                case_id=case_id, **props
            )
        except (json.JSONDecodeError, ValueError) as e:
            raise ToolException(f"Invalid JSON in case_properties: {e}")
        except StatusCodeError as e:
            raise ToolException(f"Unable to update testcase #{case_id} due to {e}")
        return f"Test case #{case_id} has been updated at '{updated_case['updated_on']}'" 

    @tool_group('delete')
    def delete_case(self, case_id: str, soft_delete: bool = True) -> str:
        """Deletes an existing test case.
        
        Args:
            case_id: The ID of the test case to delete
            soft_delete: If True, marks the case as deleted (soft delete, default).
                        If False, permanently deletes the case from TestRail.
        
        Returns:
            Confirmation message of the deletion
        
        Raises:
            ToolException: If the deletion fails
        """
        try:
            self._log_tool_event(
                message=f"Deleting test case #{case_id} (soft_delete={soft_delete})",
                tool_name='delete_case'
            )
            
            # TestRail API delete_case endpoint
            # soft=1 for soft delete (marks as deleted), soft=0 for hard delete
            self._client.cases.delete_case(
                case_id=case_id,
                soft=1 if soft_delete else 0
            )
            
            self._log_tool_event(
                message=f"Test case #{case_id} deleted successfully",
                tool_name='delete_case'
            )
            
            delete_type = "soft deleted (marked as deleted)" if soft_delete else "permanently deleted"
            return f"Test case #{case_id} has been {delete_type} successfully."
            
        except StatusCodeError as e:
            raise ToolException(f"Unable to delete test case #{case_id}: {e}")
        except Exception as e:
            raise ToolException(f"Error deleting test case #{case_id}: {str(e)}")

    @tool_group('write')
    def add_file_to_case(self, case_id: str, filepath: str, filename: str = None,
                         embed_in_field: str = None, embed_text_before: str = "",
                         embed_text_after: str = "") -> str:
        """Upload file from artifact and attach to TestRail test case.

        Optionally embeds the uploaded image inline in a rich-text field
        (e.g. custom_preconds, custom_steps, custom_expected) using the
        returned attachment_id.
        """
        try:
            artifact_client = self.elitea.artifact('__temp__')
            file_bytes, artifact_filename = artifact_client.get_raw_content_by_filepath(filepath)
            
            # Use provided filename or fallback to artifact filename
            filename = filename or artifact_filename

            if not file_bytes:
                raise ToolException(f"Failed to download artifact {filepath}")

            tmp_dir = tempfile.mkdtemp()
            tmp_path = os.path.join(tmp_dir, filename)
            with open(tmp_path, 'wb') as tmp:
                tmp.write(file_bytes)

            try:
                result = self._client.attachments.add_attachment_to_case(
                    case_id=int(case_id),
                    path=tmp_path
                )

                attachment_id = result.get('attachment_id')

                # If embed_in_field is specified, update that field with inline reference (images only)
                if embed_in_field and attachment_id:
                    # TestRail renders all attachment types as inline icons via data-attachment-id
                    inline_ref = (
                        f'<img src="index.php?/attachments/get/{attachment_id}" '
                        f'id="attachment-{attachment_id}" '
                        f'data-attachment-id="{attachment_id}" />'
                    )
                    field_value = f"{embed_text_before}{inline_ref}{embed_text_after}"
                    try:
                        self._client.cases.update_case(
                            case_id=case_id, **{embed_in_field: field_value}
                        )
                        return (
                            f"File '{filename}' attached to test case {case_id} "
                            f"(attachment_id: {attachment_id}) and embedded inline "
                            f"in field '{embed_in_field}'."
                        )
                    except StatusCodeError as e:
                        return (
                            f"File '{filename}' attached to test case {case_id} "
                            f"(attachment_id: {attachment_id}), but failed to embed "
                            f"in field '{embed_in_field}': {e}"
                        )

                return (
                    f"File '{filename}' successfully attached to test case {case_id}. "
                    f"Attachment ID: {attachment_id}. "
                    f"To embed this file inline in a rich-text field (e.g. custom_steps, "
                    f"custom_preconds, custom_expected), use update_case with: "
                    f'<img src="index.php?/attachments/get/{attachment_id}" '
                    f'id="attachment-{attachment_id}" '
                    f'data-attachment-id="{attachment_id}" />'
                )

            finally:
                try:
                    os.unlink(tmp_path)
                    os.rmdir(tmp_dir)
                except Exception as e:
                    logger.warning(f"Failed to delete temp file {tmp_path}: {e}")

        except StatusCodeError as e:
            raise ToolException(f"Failed to attach file to test case {case_id}: {e}")
        except Exception as e:
            raise ToolException(f"Error attaching file to test case {case_id}: {str(e)}")

    def _get_raw_suites(self, project_id: str) -> List[Dict]:
        """
        Internal helper to get raw suite data from TestRail API.
        Handles both old and new testrail_api response formats.
        """
        suites_response = self._client.suites.get_suites(project_id=project_id)
        if isinstance(suites_response, dict) and 'suites' in suites_response:
            return suites_response['suites']
        else:
            return suites_response if isinstance(suites_response, list) else []
    
    @tool_group('read')
    def get_suites(self, project_id: str, output_format: str = "json",) -> str:
        """Extracts a list of test suites for a given project from Testrail"""
        try:
            suites = self._get_raw_suites(project_id)

            if not suites:
                raise ToolException("No test suites found for the specified project.")

            suite_fields = [
                "id", "name", "description", "project_id", "is_baseline",
                "completed_on", "url", "is_master", "is_completed",
            ]
            suite_dicts = _project_records(suites, suite_fields, "suite", ("completed_on",))
            return self._to_markup(suite_dicts, output_format)
        except StatusCodeError as e:
            raise ToolException(f"Unable to extract test suites: {e}")

    def _fetch_sections_with_suite_handling(
        self,
        project_id: str,
        suite_id: Optional[str] = None,
    ) -> List[Dict]:
        """
        Unified method to fetch sections with proper TestRail suite mode handling.

        Args:
            project_id: The TestRail project ID
            suite_id: Optional suite ID to filter by

        Returns:
            List of section dictionaries
        """
        def _extract_sections_from_response(response):
            """Extract sections from API response, supporting both old and new testrail_api versions."""
            if isinstance(response, dict) and 'sections' in response:
                return response['sections']
            return response if isinstance(response, list) else []

        suite_required = self._is_suite_id_required(project_id=project_id)
        all_sections = []

        if suite_required:
            if suite_id:
                response = self._client.sections.get_sections(
                    project_id=project_id, suite_id=int(suite_id)
                )
                all_sections.extend(_extract_sections_from_response(response))
            else:
                suites = self._get_raw_suites(project_id)
                suite_ids = [suite['id'] for suite in suites if 'id' in suite]
                for current_suite_id in suite_ids:
                    try:
                        response = self._client.sections.get_sections(
                            project_id=project_id, suite_id=int(current_suite_id)
                        )
                        all_sections.extend(_extract_sections_from_response(response))
                    except StatusCodeError:
                        continue
        else:
            try:
                response = self._client.sections.get_sections(project_id=project_id)
                all_sections.extend(_extract_sections_from_response(response))
            except StatusCodeError as e:
                logger.warning(f"Unable to fetch sections at project level: {e}")

        return all_sections

    @tool_group('read')
    def get_sections(
        self, project_id: str, suite_id: Optional[str] = None, output_format: str = "json"
    ) -> str:
        """Extracts a list of sections for a given project from Testrail.

        For projects in multiple suite mode (suite_mode 2 or 3), pass a suite_id
        to scope the result; if omitted, sections from all suites are returned.
        """
        try:
            sections = self._fetch_sections_with_suite_handling(
                project_id=project_id, suite_id=suite_id
            )

            if not sections:
                raise ToolException("No sections found for the specified project.")

            section_fields = [
                "id", "suite_id", "name", "description", "parent_id", "display_order", "depth",
            ]
            section_dicts = _project_records(sections, section_fields, "section")
            return self._to_markup(section_dicts, output_format)
        except StatusCodeError as e:
            raise ToolException(self._format_status_error(e))

    @tool_group('write')
    def add_section(self, project_id: str, name: str, section_properties: Union[str, dict] = "{}"):
        """Adds a new section into Testrail per defined parameters.

        Parameters:
            project_id (str): the project id the section belongs to.
            name (str): the name of the new section.
            section_properties (str | dict): optional properties of the new section:
                - description (str): the description of the section.
                - suite_id (int): the ID of the test suite (ignored in single-suite
                  mode, required otherwise).
                - parent_id (int): the ID of the parent section, to build hierarchies.
        """
        try:
            props = json.loads(section_properties) if isinstance(section_properties, str) else (section_properties or {})
        except (json.JSONDecodeError, ValueError) as e:
            raise ToolException(f"Invalid JSON in section_properties: {e}")
        if not isinstance(props, dict):
            raise ToolException(
                f"section_properties must be a JSON object, got {type(props).__name__}."
            )
        try:
            self._log_tool_event(
                message=f"Adding section '{name}' to project #{project_id}",
                tool_name='add_section'
            )
            created_section = self._client.sections.add_section(
                project_id=project_id, name=name, **props
            )
        except StatusCodeError as e:
            raise ToolException(f"Unable to add new section {e}")
        return f"New section has been created: id - {created_section['id']} - '{created_section['name']}'"

    @tool_group('delete')
    def delete_section(self, section_id: str, soft_delete: bool = False) -> str:
        """Deletes an existing section.

        Note: in TestRail, deleting a section is permanent and also removes all of
        its test cases, tests and results. It cannot be undone.

        Args:
            section_id: The ID of the section to delete.
            soft_delete: If True, performs a TestRail 'soft' dry run — the API returns
                        the data that would be affected WITHOUT actually deleting
                        anything. If False (default), permanently deletes the section
                        and all of its test cases.

        Returns:
            Confirmation message of the deletion.

        Raises:
            ToolException: If the deletion fails.
        """
        try:
            self._log_tool_event(
                message=f"Deleting section #{section_id} (soft_delete={soft_delete})",
                tool_name='delete_section'
            )

            # TestRail API delete_section endpoint
            # soft=1 returns affected data without deleting; soft=0 performs the deletion
            self._client.sections.delete_section(
                section_id=section_id,
                soft=1 if soft_delete else 0
            )

            self._log_tool_event(
                message=f"Section #{section_id} deleted successfully",
                tool_name='delete_section'
            )

            delete_type = "previewed for deletion (soft dry run, nothing removed)" if soft_delete else "permanently deleted"
            return f"Section #{section_id} has been {delete_type} successfully."

        except StatusCodeError as e:
            raise ToolException(f"Unable to delete section #{section_id}: {e}")
        except Exception as e:
            raise ToolException(f"Error deleting section #{section_id}: {str(e)}")

    @staticmethod
    def _coerce_bool_flag(value) -> int:
        """Coerce a bool / int / string flag to TestRail's expected 0/1 int."""
        if isinstance(value, str):
            value = value.strip().lower() in ("1", "true", "yes")
        return int(bool(value))

    @staticmethod
    def _to_run_dicts(runs: List[Dict]) -> List[Dict]:
        """Projects each run onto a field allowlist (+ custom_*, ISO timestamps)."""
        run_fields = [
            "id", "suite_id", "name", "description", "milestone_id", "assignedto_id",
            "include_all", "is_completed", "completed_on", "passed_count", "blocked_count",
            "untested_count", "retest_count", "failed_count", "project_id", "plan_id",
            "created_on", "created_by", "refs", "url",
        ]
        return _project_records(runs, run_fields, "run", ("created_on", "completed_on"))

    @tool_group('read')
    def get_run(self, run_id: str, output_format: str = "json") -> str:
        """Extracts a single test run from Testrail.

        Note: this returns the run's metadata and status counts. For the list of
        tests contained in the run, use the test-listing tools. The run is returned
        as a single-element list in the chosen format (e.g. JSON shows `[{...}]`).
        """
        try:
            run = self._client.runs.get_run(run_id=int(run_id))
        except (ValueError, TypeError):
            raise ToolException(f"run_id must be numeric, got: {run_id!r}")
        except StatusCodeError as e:
            raise ToolException(self._format_status_error(e))
        return self._to_markup(self._to_run_dicts([run]), output_format)

    @tool_group('read')
    def get_runs(
        self, project_id: str, run_filter: Optional[Union[str, dict]] = None, output_format: str = "json"
    ) -> str:
        """Extracts a list of test runs for a given project from Testrail.

        Only returns test runs that are not part of a test plan. Pass an optional
        run_filter (JSON string or dict) to narrow the result, e.g.
        {"is_completed": 0} for active runs or {"suite_id": 6} for a specific suite.
        """
        try:
            int(project_id)
        except (ValueError, TypeError):
            raise ToolException(f"project_id must be numeric, got: {project_id!r}")

        try:
            if run_filter is None:
                params = {}
            elif isinstance(run_filter, str):
                params = json.loads(run_filter)
            elif isinstance(run_filter, dict):
                params = dict(run_filter)
            else:
                raise ToolException("run_filter must be a JSON string or dictionary.")
        except (ValueError, json.JSONDecodeError) as e:
            raise ToolException(f"Invalid parameter for run_filter: {e}")

        if not isinstance(params, dict):
            raise ToolException(
                f"run_filter must be a JSON object of filters, got {type(params).__name__}."
            )

        # TestRail's REST API expects is_completed as 0/1; coerce bool/str forms.
        if "is_completed" in params:
            params["is_completed"] = self._coerce_bool_flag(params["is_completed"])

        try:
            response = self._client.runs.get_runs(project_id=project_id, **params)
        except StatusCodeError as e:
            raise ToolException(self._format_status_error(e))

        # Newer testrail_api wraps results in {'runs': [...]}; older returns a bare list.
        runs = response['runs'] if isinstance(response, dict) and 'runs' in response else (
            response if isinstance(response, list) else []
        )
        return self._to_markup(self._to_run_dicts(runs), output_format)

    @staticmethod
    def _to_result_dicts(results: List[Dict]) -> List[Dict]:
        """Projects each test result onto a field allowlist (+ custom_*, ISO timestamps)."""
        result_fields = [
            "id", "test_id", "status_id", "comment", "version", "elapsed", "defects",
            "assignedto_id", "created_by", "created_on", "attachment_ids",
        ]
        return _project_records(results, result_fields, "result", ("created_on",))

    def _read_results(self, fetcher, result_filter, output_format) -> str:
        """Shared parse/fetch/render path for the get_results* tools.

        `fetcher` is a callable taking the parsed filter kwargs and returning the
        TestRail response (list, or a dict wrapping a 'results' list).
        """
        try:
            if result_filter is None:
                params = {}
            elif isinstance(result_filter, str):
                params = json.loads(result_filter)
            elif isinstance(result_filter, dict):
                params = dict(result_filter)
            else:
                raise ToolException("result_filter must be a JSON string or dictionary.")
        except (ValueError, json.JSONDecodeError) as e:
            raise ToolException(f"Invalid parameter for result_filter: {e}")

        if not isinstance(params, dict):
            raise ToolException(
                f"result_filter must be a JSON object of filters, got {type(params).__name__}."
            )

        # The *_bulk endpoints handle pagination internally; drop paging keys so
        # they don't interfere with the bulk loop.
        params.pop("limit", None)
        params.pop("offset", None)

        try:
            response = fetcher(**params)
        except StatusCodeError as e:
            raise ToolException(self._format_status_error(e))

        results = response['results'] if isinstance(response, dict) and 'results' in response else (
            response if isinstance(response, list) else []
        )
        return self._to_markup(self._to_result_dicts(results), output_format)

    @tool_group('read')
    def get_results_for_run(
        self, run_id: str, result_filter: Optional[Union[str, dict]] = None, output_format: str = "json"
    ) -> str:
        """Extracts all test results for a given test run from Testrail.

        Returns every result recorded in the run (auto-paginated). Pass an optional
        result_filter to narrow by status, defect or creation date, e.g.
        {"status_id": [5]} for failed results only.
        """
        try:
            rid = int(run_id)
        except (ValueError, TypeError):
            raise ToolException(f"run_id must be numeric, got: {run_id!r}")
        return self._read_results(
            lambda **p: self._client.results.get_results_for_run_bulk(run_id=rid, **p),
            result_filter, output_format,
        )

    @tool_group('read')
    def get_results_for_case(
        self, run_id: str, case_id: str, result_filter: Optional[Union[str, dict]] = None,
        output_format: str = "json",
    ) -> str:
        """Extracts the test results for a run + case combination from Testrail.

        A 'test' is the instance of a case within a run; this returns that test's
        result history (auto-paginated). Pass an optional result_filter to narrow
        by status or defect.
        """
        try:
            rid, cid = int(run_id), int(case_id)
        except (ValueError, TypeError):
            raise ToolException(f"run_id and case_id must be numeric, got: run_id={run_id!r}, case_id={case_id!r}")
        return self._read_results(
            lambda **p: self._client.results.get_results_for_case_bulk(run_id=rid, case_id=cid, **p),
            result_filter, output_format,
        )

    @tool_group('read')
    def get_results(
        self, test_id: str, result_filter: Optional[Union[str, dict]] = None, output_format: str = "json"
    ) -> str:
        """Extracts the result history for a single test from Testrail.

        A 'test' is an instance of a case within a run (list them via get_tests).
        Results are auto-paginated. Supported filters: status_id, defects_filter.
        """
        try:
            tid = int(test_id)
        except (ValueError, TypeError):
            raise ToolException(f"test_id must be numeric, got: {test_id!r}")
        return self._read_results(
            lambda **p: self._client.results.get_results_bulk(test_id=tid, **p),
            result_filter, output_format,
        )

    def _chunk_source_location(self, metadata: Dict[str, Any]) -> Optional[str]:
        if metadata.get('entity_type') == 'test_case_attachment':
            parent_id = metadata.get(IndexerKeywords.PARENT.value)
            return join_location(f"project {metadata['project_id']}" if metadata.get('project_id') else None,
                                 f"C{parent_id}" if parent_id else None, metadata.get('filename'))
        return join_location(*(f"{label}{metadata[key]}" for label, key in
                               (("project ", 'project_id'), ("suite ", 'suite_id'), ("C", 'id'))
                               if metadata.get(key) not in (None, "", -1)))

    def _base_loader(self, project_id: str,
                     suite_id: Optional[str] = None,
                     section_id: Optional[int] = None,
                     title_keyword: Optional[str] = None,
                     chunking_tool: str = None,
                     **kwargs: Any
                     ) -> Generator[Document, None, None]:
        self._include_attachments = kwargs.get('include_attachments', False)
        self._skip_attachment_extensions = kwargs.get('skip_attachment_extensions', [])
        self._record_index_source(location=join_location(
            web_host(self.url), f"project {project_id}", f"suite {suite_id}" if suite_id else None,
            f"section {section_id}" if section_id is not None else None))

        try:
            # Use unified suite handling method
            cases = self._fetch_cases_with_suite_handling(project_id=project_id, suite_id=suite_id)
        except StatusCodeError as e:
            raise ToolException(f"Unable to extract test cases: {e}")

        # Apply filters
        if section_id is not None:
            cases = [case for case in cases if case.get('section_id') == section_id]
        if title_keyword is not None:
            cases = [case for case in cases if title_keyword.lower() in case.get('title', '').lower()]

        for case in cases:
            metadata = {
                'project_id': project_id,
                'title': case.get('title', ''),
                'suite_id': suite_id or case.get('suite_id', ''),
                'id': str(case.get('id', '')),
                IndexerKeywords.UPDATED_ON.value: case.get('updated_on') or -1,
                'labels': [lbl['title'] for lbl in case.get('labels', [])],
                'type': "testrail_test_case",
                'priority': case.get('priority_id') or -1,
                'milestone': case.get('milestone_id') or -1,
                'estimate': case.get('estimate') or '',
                'automation_type': case.get('custom_automation_type') or -1,
                'section_id': case.get('section_id') or -1,
                'entity_type': 'test_case',
            }
            # Pre-populate the attachment list so _dependents_diverged and
            # _process_document share a single REST call per case instead of
            # each fetching independently.
            if self._include_attachments:
                case_id = metadata['id']
                try:
                    resp = self._client.attachments.get_attachments_for_case(case_id=case_id)
                    if isinstance(resp, dict) and 'attachments' in resp:
                        attachments = resp['attachments']
                    else:
                        attachments = resp if isinstance(resp, list) else []
                    metadata['_attachments_data'] = attachments
                except Exception as e:
                    logger.warning(
                        f"Failed to fetch attachments for case {case_id}: {e}."
                    )
            if chunking_tool:
                # content is in metadata for chunking tool post-processing
                metadata[IndexerKeywords.CONTENT_IN_BYTES.value] = json.dumps(case).encode("utf-8")
                page_content = ""
            else:
                page_content = json.dumps(case)
            yield Document(page_content=page_content, metadata=metadata)

    def _dependents_diverged(self, document: Document, idx_data) -> bool:
        # Attachments are the only dependents TestRail emits, and only when
        # include_attachments is on for this run — strict set-equality on the
        # whole stored dependent_docs is safe.
        if not getattr(self, '_include_attachments', False):
            return False
        if '_attachments_data' not in document.metadata:
            return False
        stored = set(idx_data.get(IndexerKeywords.DEPENDENT_DOCS.value, []) or [])
        attachments = document.metadata.get('_attachments_data') or []
        skipped = getattr(self, '_skip_attachment_extensions', set()) or set()
        current = set()
        for attachment in attachments:
            attachment_name = attachment.get('filename') or attachment.get('name') or ''
            if get_file_extension(attachment_name) in skipped:
                continue
            att_id = attachment.get('id')
            if att_id is not None:
                current.add(f"attach_{att_id}")
        return current != stored

    def _process_document(self, document: Document) -> Generator[Document, None, None]:
        """
        Process an existing base document to extract relevant metadata for full document preparation.
        Used for late processing of documents after we ensure that the document has to be indexed to avoid
        time-consuming operations for documents which might be useless.

        Args:
            document (Document): The base document to process.

        Returns:
            Generator[Document, None, None]: A generator yielding processed Document objects with metadata.
        """
        try:
            if not self._include_attachments:
                # If attachments are not included, return the document as is
                return

            # get base data from the document required to extract attachments and other metadata
            base_data = document.metadata
            case_id = base_data.get("id")

            # Prefer the attachment list already fetched in _base_loader; fall
            # back to a fresh REST call for callers that bypass _base_loader.
            if '_attachments_data' in base_data:
                attachments = base_data.pop('_attachments_data') or []
            else:
                attachments_response = self._client.attachments.get_attachments_for_case(case_id=case_id)
                if isinstance(attachments_response, dict) and 'attachments' in attachments_response:
                    attachments = attachments_response['attachments']
                else:
                    attachments = attachments_response if isinstance(attachments_response, list) else []

            # process each attachment to extract its content
            for attachment in attachments:
                attachment_name = attachment.get('filename') or attachment.get('name')
                attachment['filename'] = attachment_name
                
                # Handle filetype: use existing field if present, otherwise extract from filename
                if 'filetype' not in attachment or not attachment['filetype']:
                    file_extension = get_file_extension(attachment_name)
                    attachment['filetype'] = file_extension.lstrip('.')
                
                # Handle is_image: use existing field if present, otherwise check file extension
                if 'is_image' not in attachment:
                    file_extension = get_file_extension(attachment_name)
                    attachment['is_image'] = file_extension in image_extensions
                
                if get_file_extension(attachment_name) in self._skip_attachment_extensions:
                    logger.info(f"Skipping attachment {attachment['filename']} with unsupported extension.")
                    self._track_skipped_attachment(attachment['filename'], reason="filtered")
                    continue

                attachment_id = f"attach_{attachment['id']}"
                file_name, content_bytes = self._process_attachment(attachment)
                yield Document(page_content="",
                                                     metadata={
                                                         'project_id': base_data.get('project_id', ''),
                                                         'updated_on': base_data.get('updated_on', ''),
                                                         'id': str(attachment_id),
                                                         'filename': attachment['filename'],
                                                         'filetype': attachment['filetype'],
                                                         'created_on': attachment['created_on'],
                                                         'entity_type': 'test_case_attachment',
                                                         'is_image': attachment['is_image'],
                                                         IndexerKeywords.CONTENT_FILE_NAME.value: file_name,
                                                         IndexerKeywords.CONTENT_IN_BYTES.value: content_bytes
                                                     })
        except json.JSONDecodeError as e:
            raise ToolException(f"Failed to decode JSON from document: {e}")

    def _process_attachment(self, attachment: Dict[str, Any]) -> tuple[Any, bytes]:
        """
        Processes an attachment to extract its content.

        Args:
            attachment (Dict[str, Any]): The attachment data.

        Returns:
            str: string description of the attachment.
        """

        if attachment['filetype'] == 'txt' :
            response = self._client.get(endpoint=f"get_attachment/{attachment['id']}")
            if hasattr(response, "content"):
                return attachment['filename'], response.content
            elif isinstance(response, str):
                return attachment['filename'], response.encode("utf-8")
        else:
            try:
                attachment_path = self._client.attachments.get_attachment(attachment_id=attachment['id'], path=f"./{attachment['filename']}")
                return attachment['filename'], attachment_path.read_bytes()
            except BadRequestError as ai_e:
                logger.error(f"Unable to parse page's content with type: {attachment['filetype']} due to AI service issues: {ai_e}")
            except Exception as e:
                logger.error(f"Unable to parse page's content with type: {attachment['filetype']}: {e}")
        return attachment['filename'], b"This filetype is not supported."

    def _index_tool_params(self):
        return {
            'project_id': (str, Field(description="TestRail project ID to index data from")),
            'suite_id': (Optional[str],
                         Field(default=None, description="Optional TestRail suite ID to filter test cases")),
            'section_id': (Optional[int], Field(default=None, description="Optional section ID to filter test cases")),
            'include_attachments': (Optional[bool],
                                    Field(description="Whether to include attachment content in indexing",
                                          default=False)),
            'skip_attachment_extensions': (Optional[List[str]], Field(
                description='List of file extensions to skip when processing attachments: i.e. [".png", ".jpg"]',
                default=[])),
            'chunking_tool':(Literal['json', ''], Field(description="Name of chunking tool", default='json'))
        }

    def _to_markup(self, data: List[Dict], output_format: str) -> str:
        """
        Converts the given data into the specified format: 'json', 'csv', or 'markdown'.

        Args:
            data (List[Dict]): The data to convert.
            output_format (str): Desired output format.

        Returns:
            str: The data in the specified format.
        """
        if output_format not in {"json", "csv", "markdown"}:
            raise ToolException(
                f"Invalid format `{output_format}`. Supported formats: 'json', 'csv', 'markdown'."
            )

        if output_format == "json":
            return serialize_tool_result(data)

        df = pd.DataFrame(data)

        if output_format == "csv":
            return df.to_csv(index=False)

        if output_format == "markdown":
            return df.to_markdown(index=False)

    @with_tool_groups
    @extend_with_parent_available_tools
    def get_available_tools(self):
        tools = [
            {
                "name": "get_case",
                "ref": self.get_case,
                "description": self.get_case.__doc__,
                "args_schema": getCase,
            },
            {
                "name": "get_cases",
                "ref": self.get_cases,
                "description": self.get_cases.__doc__,
                "args_schema": getCases,
            },
            {
                "name": "get_cases_by_filter",
                "ref": self.get_cases_by_filter,
                "description": self.get_cases_by_filter.__doc__,
                "args_schema": getCasesByFilter,
            },
            {
                "name": "add_case",
                "ref": self.add_case,
                "description": self.add_case.__doc__,
                "args_schema": addCase,
            },
            {
                "name": "add_cases",
                "ref": self.add_cases,
                "description": self.add_cases.__doc__,
                "args_schema": addCases,
            },
            {
                "name": "update_case",
                "ref": self.update_case,
                "description": self.update_case.__doc__,
                "args_schema": updateCase,
            },
            {
                "name": "delete_case",
                "ref": self.delete_case,
                "description": self.delete_case.__doc__,
                "args_schema": deleteCase,
            },
            {
                "name": "add_file_to_case",
                "ref": self.add_file_to_case,
                "description": self.add_file_to_case.__doc__,
                "args_schema": addFileToCase,
            },
            {
                "name": "get_suites",
                "ref": self.get_suites,
                "description": self.get_suites.__doc__,
                "args_schema": getSuites,
            },
            {
                "name": "get_sections",
                "ref": self.get_sections,
                "description": self.get_sections.__doc__,
                "args_schema": getSections,
            },
            {
                "name": "add_section",
                "ref": self.add_section,
                "description": self.add_section.__doc__,
                "args_schema": addSection,
            },
            {
                "name": "delete_section",
                "ref": self.delete_section,
                "description": self.delete_section.__doc__,
                "args_schema": deleteSection,
            },
            {
                "name": "get_run",
                "ref": self.get_run,
                "description": self.get_run.__doc__,
                "args_schema": getRun,
            },
            {
                "name": "get_runs",
                "ref": self.get_runs,
                "description": self.get_runs.__doc__,
                "args_schema": getRuns,
            },
            {
                "name": "get_results_for_run",
                "ref": self.get_results_for_run,
                "description": self.get_results_for_run.__doc__,
                "args_schema": getResultsForRun,
            },
            {
                "name": "get_results_for_case",
                "ref": self.get_results_for_case,
                "description": self.get_results_for_case.__doc__,
                "args_schema": getResultsForCase,
            },
            {
                "name": "get_results",
                "ref": self.get_results,
                "description": self.get_results.__doc__,
                "args_schema": getResults,
            }
        ]
        return tools
