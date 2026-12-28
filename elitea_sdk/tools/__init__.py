import logging
import types
from importlib import import_module
from typing import Any, Dict, Mapping, Optional

from langchain_core.tools import ToolException
from langgraph.store.base import BaseStore

from ..runtime.credential_slots import (
    GovernedCredentialError, apply_credential_slots, collect_slot_items, memoize_slot_scans, resolve_run_slots,
    scan_slots, scrub,
)

logger = logging.getLogger(__name__)

# Available tools and toolkits - populated by safe imports
AVAILABLE_TOOLS = {}
AVAILABLE_TOOLKITS = {}
FAILED_IMPORTS = {}

# Legacy toolkit type strings still present in persisted configs, mapped to the
# registered type they must be treated as. Guardrail matching in
# runtime.toolkits.security applies the same mapping.
TOOLKIT_TYPE_ALIASES = {'azure_devops_repos': 'ado_repos'}


def _inject_toolkit_id(tool_conf: dict, toolkit_tools) -> None:
    """Inject `toolkit_id` into tools that expose `api_wrapper.toolkit_id`.

    This reads 'id' from the tool configuration and, if it is an integer,
    assigns it to the 'toolkit_id' attribute of the 'api_wrapper' for each
    tool in 'toolkit_tools' that supports it.

    Args:
        tool_conf: Raw tool configuration item from 'tools_list'.
        toolkit_tools: List of instantiated tools produced by a toolkit.
    """
    toolkit_id = tool_conf.get('id')
    if isinstance(toolkit_id, int):
        for t in toolkit_tools:
            if hasattr(t, 'api_wrapper') and hasattr(t.api_wrapper, 'toolkit_id'):
                t.api_wrapper.toolkit_id = toolkit_id
    else:
        # Not ERROR: an absent `id` is expected in standalone and CLI runs that have no backend
        # toolkit row, and injection simply does not happen. Not debug either — on a server this
        # is the only signal that a toolkit is running with toolkit_id 0, which is silently
        # written into index_meta and onto index removal events.
        logger.warning(
            f"Toolkit ID is missing or not an integer for tool "
            f"`{tool_conf.get('type', '')}` with name `{tool_conf.get('name', '')}`"
        )


def _patch_tool_invoke(tool) -> None:
    """Patch ``tool.invoke()`` to inject ``BaseTool.metadata`` into the LangGraph run config.

    LangChain's ``BaseTool.run()`` only passes ``{"name": ..., "description": ...}`` to
    ``on_tool_start`` callbacks — it never forwards ``BaseTool.metadata``.  The only path
    that reaches ``EliteACallback.on_tool_start`` as ``kwargs["metadata"]`` is the LangGraph
    run-config metadata (``CallbackManager.metadata``).

    This patch mirrors the approach used by ``Application.invoke()`` (nested agents/pipelines):
    it merges ``self.metadata`` into ``config["metadata"]`` before delegating to the real
    ``invoke()``, so all fields set by ``_inject_display_metadata`` and the internal-tool
    metadata loop (``display_name``, ``toolkit_type``, ``toolkit_name``) are visible in the
    callback and reach the Socket.IO chip event.

    Uses ``object.__setattr__`` to bypass Pydantic's ``__setattr__`` validation (the field
    ``invoke`` is not a declared model field).  The instance attribute shadows the class
    method for non-data descriptors, which is standard Python MRO behaviour.

    Args:
        tool: An instantiated :class:`BaseTool` object whose ``metadata`` has already
              been populated.
    """
    if getattr(tool, '_invoke_metadata_patched', False):
        return  # Guard: do not double-patch

    original_invoke = type(tool).invoke  # unbound class-level method

    def _invoke_with_metadata(self_tool, input, config=None, **kwargs):
        if self_tool.metadata:
            # Copy config and its metadata dict before injecting to avoid mutating the
            # caller's LangGraph run config. LangGraph builds per-tool configs via
            # shallow copies (patch_config/merge_configs), so the metadata sub-dict is
            # often the same object across sequential tool invocations in the same batch.
            # In-place mutation would bleed one tool's metadata into the next tool's
            # on_tool_start event, causing wrong parent_agent_name / agent_type on chips.
            config = dict(config) if config is not None else {}
            config['metadata'] = dict(config.get('metadata') or {})
            for key, value in self_tool.metadata.items():
                if key not in config['metadata']:
                    config['metadata'][key] = value
        return original_invoke(self_tool, input, config=config, **kwargs)

    object.__setattr__(tool, '_invoke_metadata_patched', True)
    object.__setattr__(tool, 'invoke', types.MethodType(_invoke_with_metadata, tool))


def _inject_display_metadata(tool_conf: dict, toolkit_tools: list) -> None:
    """Inject ``display_name`` from tool configuration into each tool's metadata.

    ``display_name`` carries the user-friendly ``EliteATool.name`` (e.g. "My Jira Project")
    and is consumed directly by the FE chip label.  The sanitised ``toolkit_name`` key
    (e.g. "myjira") is kept for pipeline routing and backwards-compatibility fallback.

    Custom icons are only supported for agents/pipelines (``toolkit_type: 'application'``).
    Regular toolkits always use the default type icon, so no ``icon_meta`` injection here.

    Also patches each tool's ``invoke()`` via ``_patch_tool_invoke`` so the metadata is
    forwarded into the LangGraph run-config and becomes visible in ``EliteACallback``.

    Args:
        tool_conf:     Raw tool configuration dict from ``tools_list`` (one entry).
        toolkit_tools: List of instantiated :class:`BaseTool` objects produced by a toolkit.
    """
    display_name = tool_conf.get('name')
    if not display_name:
        return
    for t in toolkit_tools:
        if not hasattr(t, 'metadata'):
            continue
        if t.metadata is None:
            t.metadata = {}
        if isinstance(t.metadata, dict):
            t.metadata['display_name'] = display_name
            _patch_tool_invoke(t)


def _inject_toolkit_metadata(tool_conf: dict, toolkit_tools: list) -> None:
    """Inject `toolkit_id`/`toolkit_type` into each tool's metadata dict.

    Unlike `_inject_toolkit_id`, this targets `t.metadata` (read by strategies.py,
    tool_exception_handler.py, etc.) rather than `t.api_wrapper.toolkit_id`, so it
    also covers provider/dynamic-module toolkits that have no `api_wrapper`.
    """
    toolkit_id = tool_conf.get('id')
    toolkit_type = tool_conf.get('type')
    for t in toolkit_tools:
        if not hasattr(t, 'metadata'):
            continue
        if t.metadata is None:
            t.metadata = {}
        if isinstance(t.metadata, dict):
            if toolkit_id is not None:
                t.metadata['toolkit_id'] = toolkit_id
            if toolkit_type is not None:
                t.metadata['toolkit_type'] = toolkit_type


def _safe_import_tool(tool_name, module_path, get_tools_name=None, toolkit_class_name=None):
    """Safely import a tool module and register available functions/classes."""
    try:
        module = __import__(f'elitea_sdk.tools.{module_path}', fromlist=[''])

        imported = {}
        if get_tools_name and hasattr(module, get_tools_name):
            imported['get_tools'] = getattr(module, get_tools_name)
        
        if hasattr(module, 'get_toolkit'):
            imported['get_toolkit'] = getattr(module, 'get_toolkit')

        if hasattr(module, 'get_toolkit_available_tools'):
            imported['get_toolkit_available_tools'] = getattr(module, 'get_toolkit_available_tools')

        if toolkit_class_name and hasattr(module, toolkit_class_name):
            imported['toolkit_class'] = getattr(module, toolkit_class_name)
            AVAILABLE_TOOLKITS[toolkit_class_name] = getattr(module, toolkit_class_name)

        if imported:
            AVAILABLE_TOOLS[tool_name] = imported
            logger.debug(f"Successfully imported {tool_name}")

    except Exception as e:
        FAILED_IMPORTS[tool_name] = str(e)
        logger.debug(f"Failed to import {tool_name}: {e}")


# Safe imports for all tools
_safe_import_tool('github', 'github', 'get_tools', 'EliteAGitHubToolkit')
_safe_import_tool('openapi', 'openapi', 'get_tools', 'EliteAOpenAPIToolkit')
_safe_import_tool('jira', 'jira', 'get_tools', 'JiraToolkit')
_safe_import_tool('confluence', 'confluence', 'get_tools', 'ConfluenceToolkit')
_safe_import_tool('service_now', 'servicenow', 'get_tools', 'ServiceNowToolkit')
_safe_import_tool('gitlab', 'gitlab', 'get_tools', 'EliteAGitlabToolkit')
_safe_import_tool('gitlab_org', 'gitlab_org', 'get_tools', 'EliteAGitlabSpaceToolkit')
_safe_import_tool('zephyr', 'zephyr', 'get_tools', 'ZephyrToolkit')
_safe_import_tool('report_portal', 'report_portal', 'get_tools', 'ReportPortalToolkit')
_safe_import_tool('bitbucket', 'bitbucket', 'get_tools', 'EliteABitbucketToolkit')
_safe_import_tool('testrail', 'testrail', 'get_tools', 'TestrailToolkit')
_safe_import_tool('testio', 'testio', 'get_tools', 'TestIOToolkit')
_safe_import_tool('xray_cloud', 'xray', 'get_tools', 'XrayToolkit')
_safe_import_tool('sharepoint', 'sharepoint', 'get_tools', 'SharepointToolkit')
_safe_import_tool('outlook', 'outlook', 'get_tools', 'OutlookToolkit')
_safe_import_tool('teams', 'teams', 'get_tools', 'TeamsToolkit')
_safe_import_tool('ms_graph', 'ms_graph', 'get_tools', 'MsGraphToolkit')
_safe_import_tool('qtest', 'qtest', 'get_tools', 'QtestToolkit')
_safe_import_tool('zephyr_scale', 'zephyr_scale', 'get_tools', 'ZephyrScaleToolkit')
_safe_import_tool('zephyr_enterprise', 'zephyr_enterprise', 'get_tools', 'ZephyrEnterpriseToolkit')
_safe_import_tool('ado', 'ado', 'get_tools')
_safe_import_tool('ado_repos', 'ado.repos', 'get_tools', 'AzureDevOpsReposToolkit')
_safe_import_tool('ado_tfvc', 'ado.tfvc', 'get_tools', 'AzureDevOpsTfvcToolkit')
_safe_import_tool('ado_plans', 'ado.test_plan', None, 'AzureDevOpsPlansToolkit')
_safe_import_tool('ado_boards', 'ado.work_item', None, 'AzureDevOpsWorkItemsToolkit')
_safe_import_tool('ado_wiki', 'ado.wiki', None, 'AzureDevOpsWikiToolkit')
_safe_import_tool('rally', 'rally', 'get_tools', 'RallyToolkit')
_safe_import_tool('aha', 'aha', 'get_tools', 'AhaToolkit')
_safe_import_tool('sql', 'sql', 'get_tools', 'SQLToolkit')
_safe_import_tool('sonar', 'code.sonar', 'get_tools', 'SonarToolkit')
_safe_import_tool('google_places', 'google_places', 'get_tools', 'GooglePlacesToolkit')
_safe_import_tool('dataverse', 'dataverse', 'get_tools', 'DataverseToolkit')
_safe_import_tool('tavily', 'tavily', 'get_tools', 'TavilyToolkit')
_safe_import_tool('yagmail', 'yagmail', 'get_tools', 'EliteAYagmailToolkit')
_safe_import_tool('aws', 'cloud.aws', None, 'AWSToolkit')
_safe_import_tool('azure', 'cloud.azure', None, 'AzureToolkit')
_safe_import_tool('gcp', 'cloud.gcp', None, 'GCPToolkit')
_safe_import_tool('k8s', 'cloud.k8s', None, 'KubernetesToolkit')
# _safe_import_tool('custom_open_api', 'custom_open_api', None, 'OpenApiToolkit')
_safe_import_tool('elastic', 'elastic', None, 'ElasticToolkit')
_safe_import_tool('keycloak', 'keycloak', None, 'KeycloakToolkit')
_safe_import_tool('localgit', 'localgit', None, 'EliteALocalGitToolkit')
# pandas toolkit removed - use Data Analysis internal tool instead
_safe_import_tool('azure_search', 'azure_ai.search', 'get_tools', 'AzureSearchToolkit')
_safe_import_tool('figma', 'figma', 'get_tools', 'FigmaToolkit')
_safe_import_tool('salesforce', 'salesforce', 'get_tools', 'SalesforceToolkit')
_safe_import_tool('carrier', 'carrier', 'get_tools', 'EliteACarrierToolkit')
_safe_import_tool('pptx', 'pptx', 'get_tools', 'PPTXToolkit')
_safe_import_tool('postman', 'postman', 'get_tools', 'PostmanToolkit')
_safe_import_tool('zephyr_squad', 'zephyr_squad', 'get_tools', 'ZephyrSquadToolkit')
_safe_import_tool('zephyr_essential', 'zephyr_essential', 'get_tools', 'ZephyrEssentialToolkit')
_safe_import_tool('slack', 'slack', 'get_tools', 'SlackToolkit')
_safe_import_tool('bigquery', 'google.bigquery', 'get_tools', 'BigQueryToolkit')
_safe_import_tool('delta_lake', 'aws.delta_lake', 'get_tools', 'DeltaLakeToolkit')

# Log import summary
available_count = len(AVAILABLE_TOOLS)
total_attempted = len(AVAILABLE_TOOLS) + len(FAILED_IMPORTS)
logger.info(f"Tool imports completed: {available_count}/{total_attempted} successful")
if FAILED_IMPORTS:
    logger.warning(f"Failed imports: {', '.join(FAILED_IMPORTS.keys())}")

# Import community module to trigger community toolkit registration
try:
    from elitea_sdk import community  # noqa: F401
    logger.debug("Community toolkits registered successfully")
except ImportError as e:
    logger.debug(f"Community module not available: {e}")


def _filter_blocked_tools(toolkit_tools: list, toolkit_type: str) -> list:
    """Filter out blocked tools from a list of instantiated tools.

    This is a security feature that filters tools at runtime based on
    deployment configuration.  Uses ``is_tool_blocked`` so that tool-name
    aliases (prefix stripping) are handled consistently.
    """
    try:
        from ..runtime.toolkits.security import is_tool_blocked
        filtered = []
        for tool in toolkit_tools:
            tool_name = getattr(tool, 'name', '')
            if is_tool_blocked(toolkit_type, tool_name):
                logger.warning(f"[SECURITY] Filtering blocked tool '{tool_name}' from toolkit '{toolkit_type}'")
            else:
                filtered.append(tool)
        return filtered
    except ImportError:
        # Security module not available, return unfiltered
        return toolkit_tools


def _precheck_tool(tool, raw_settings):
    """The refusals the build loop makes before it touches a tool's slots: ``(tool_type, slot_scan)``.

    Shared by `release_run_slots` and `get_tools`, so material is never released for a tool the loop refuses.
    """
    invalid_tools = [name for name in raw_settings.get('selected_tools', []) if isinstance(name, str) and name.startswith('_')]
    if invalid_tools:
        raise ValueError(f"Tool names {invalid_tools} from toolkit '{tool.get('type', '')}' cannot start with '_'")
    tool_type = TOOLKIT_TYPE_ALIASES.get(tool['type'], tool['type'])
    slot_scan = scan_slots(raw_settings)  # memoized per get_tools call
    if slot_scan.found and tool_type not in AVAILABLE_TOOLS:
        raise GovernedCredentialError("UNSUPPORTED_AUTH_MODE")
    return tool_type, slot_scan


def release_run_slots(tools_list, elitea) -> Dict[str, Mapping[str, Any]]:
    """Release the governed credential slots of every toolkit in `tools_list` with ONE resolver call.

    `tools_list` must be a list (it is iterated twice with `get_tools`). Returns
    ``{toolkit id (str): {field: envelope}}`` for `get_tools(released_slots=...)`; ``{}`` when the
    resolver has no ``resolve_all``, nothing needs a release, or a toolkit id repeats (the build loop then
    resolves per toolkit, as before). A toolkit the loop would refuse (invalid tool names, unsupported type,
    nested or malformed slot, a stale envelope) is refused here, before anything is built. That guarantee
    covers the toolkits built by `get_tools`; MCP, application and community tools are built earlier, as before.
    """
    resolver = getattr(elitea, 'credential_resolver', None)
    if not callable(getattr(resolver, 'resolve_all', None)):
        return {}
    items, toolkit_ids, checks = [], set(), []
    for tool in tools_list:
        raw_settings = tool.get('settings')
        if not raw_settings:
            continue
        if 'type' not in tool:
            return {}
        _tool_type, slot_scan = _precheck_tool(tool, raw_settings)
        if not slot_scan.found:
            continue
        toolkit_id = str(tool.get('id'))
        tool_items = collect_slot_items(raw_settings, toolkit_id, scan=slot_scan)
        if toolkit_id in toolkit_ids:
            return {}
        if tool_items:
            toolkit_ids.add(toolkit_id)
            items.extend(tool_items)
            checks.append((raw_settings, toolkit_id, slot_scan))
    if not items:
        return {}
    released = resolve_run_slots(resolver, items)
    # Check every envelope against its slot now, so a bad one aborts the run before the first toolkit is built.
    for raw_settings, toolkit_id, slot_scan in checks:
        apply_credential_slots(raw_settings, toolkit_id, None, scan=slot_scan, released=released[toolkit_id])
    return released


@memoize_slot_scans
def get_tools(tools_list, elitea, llm, store: Optional[BaseStore] = None, *args,
              released_slots: Optional[Mapping[str, Mapping[str, Any]]] = None, **kwargs):
    tools = []
    # Governed slots of the whole run in one release; a caller that builds toolkits one at a time passes its own.
    if released_slots is None:
        released_slots = release_run_slots(tools_list, elitea)

    for tool in tools_list:
        toolkit_tools = []
        raw_settings = tool.get('settings')

        # Skip tools without settings early
        if not raw_settings:
            logger.warning(f"Tool '{tool.get('type', '')}' has no settings, skipping...")
            continue

        # Copy the settings dict (and any nested config dicts we mutate) so we never
        # inject live objects (elitea client, llm, store) into the caller's own dict.
        # Callers (e.g. Streamlit toolkit testing UI) may reuse/persist that same dict
        # object across calls (including later re-validation), and a live object with
        # a threading.RLock inside (e.g. an HTTP session/connection pool) is not
        # deepcopy/pickle-able, causing "cannot pickle '_thread.RLock' object" errors.
        settings = dict(raw_settings)
        if isinstance(settings.get('pgvector_configuration'), dict):
            settings['pgvector_configuration'] = dict(settings['pgvector_configuration'])
        # Downstream branches below (ADO special cases, per-toolkit get_tools(tool), etc.)
        # read settings via `tool['settings']`, not the local `settings` var directly -
        # repoint it at our copy so they still see the injected elitea/llm/store below.
        tool = dict(tool)
        tool['settings'] = settings

        # Validate tool names, type and slot support once (shared with release_run_slots)
        tool_type, slot_scan = _precheck_tool(tool, raw_settings)
        # Governed credential slots (C-1009 WP-1D): resolve right before the toolkit is built,
        # into this local copy only. A slot that cannot be resolved stops here, so a toolkit that
        # reads a missing secret as anonymous access (e.g. GitHub) is never built without it.
        released = frozenset()
        if slot_scan.found:
            settings, released = apply_credential_slots(
                settings, str(tool.get('id')), getattr(elitea, 'credential_resolver', None), scan=slot_scan,
                released=released_slots.get(str(tool.get('id'))))
            tool['settings'] = settings
        settings['elitea'] = elitea
        settings['llm'] = llm
        settings['store'] = store

        # Set pgvector collection schema if present
        if settings.get('pgvector_configuration'):
            # Use tool id if available, otherwise use toolkit_name or type as fallback
            collection_id = tool.get('id') or tool.get('toolkit_name') or tool_type
            settings['pgvector_configuration']['collection_schema'] = str(collection_id)

        # Handle ADO special cases
        if tool_type in ['ado_boards', 'ado_wiki', 'ado_plans']:
            try:
                toolkit_tools.extend(AVAILABLE_TOOLS['ado']['get_tools'](tool_type, tool))
            except Exception as e:
                # a coded refusal keeps its code (its text is fixed per code and never holds a value)
                if not released or isinstance(e, GovernedCredentialError):
                    raise
                raise ToolException(f"Error getting tools for {tool_type}: {scrub(str(e), released)}") from None
        elif tool_type == 'mcp':
            logger.debug(f"Skipping MCP toolkit '{tool.get('toolkit_name')}' - handled by runtime toolkit system")
        elif tool_type == 'planning':
            logger.debug(f"Skipping planning toolkit '{tool.get('toolkit_name')}' - handled by runtime toolkit system")
        elif tool_type in AVAILABLE_TOOLS and 'get_tools' in AVAILABLE_TOOLS[tool_type]:
            try:
                loaded_tools = AVAILABLE_TOOLS[tool_type]['get_tools'](tool)
                toolkit_tools.extend(loaded_tools)
                # Detailed logging for debugging tool loading
                tool_names = [t.name for t in loaded_tools if hasattr(t, 'name')]
                logger.info(f"[TOOLS_LOAD] Loaded {len(loaded_tools)} tools for {tool_type}: {tool_names}")
                # Check for indexer tools specifically
                indexer_tools = [n for n in tool_names if 'index' in n.lower() or 'search_index' in n.lower()]
                if indexer_tools:
                    logger.warning(f"[TOOLS_LOAD] Indexer tools present in {tool_type}: {indexer_tools}")
            except Exception as e:
                # Re-raise McpAuthorizationRequired so callers can handle OAuth flows
                from elitea_sdk.runtime.utils.mcp_oauth import McpAuthorizationRequired
                if isinstance(e, McpAuthorizationRequired):
                    raise
                # a coded refusal keeps its code (its text is fixed per code and never holds a value)
                if isinstance(e, GovernedCredentialError):
                    raise
                if released:
                    # Error texts echo inputs (pydantic input_value); never log or raise a released value.
                    msg = scrub(str(e), released)
                    logger.error(f"Error getting tools for {tool_type}: {msg}")
                    raise ToolException(msg if isinstance(e, ToolException) else f"Error getting tools for {tool_type}: {msg}") from None
                if isinstance(e, ToolException):
                    raise
                logger.error(f"Error getting tools for {tool_type}: {e}")
                raise ToolException(f"Error getting tools for {tool_type}: {e}")
        elif settings.get("module"):
            try:
                mod = import_module(settings.pop("module"))
                tkitclass = getattr(mod, settings.pop("class"))
                get_toolkit_params = settings.copy()
                get_toolkit_params["name"] = tool.get("name")
                # Forwarded so provider toolkits can attribute their own shadow logs (#6168);
                # settings.copy() above never carries these since they live on `tool`, not `settings`.
                get_toolkit_params["id"] = tool.get("id")
                get_toolkit_params["type"] = tool_type
                toolkit = tkitclass.get_toolkit(**get_toolkit_params)
                toolkit_tools.extend(toolkit.get_tools())
            except Exception as e:
                import traceback
                logger.error(f"Error in getting custom toolkit: {e}")
                logger.error(f"Traceback:\n{traceback.format_exc()}")
        else:
            if tool_type in FAILED_IMPORTS:
                logger.warning(f"Tool '{tool_type}' is not available: {FAILED_IMPORTS[tool_type]}")
            else:
                logger.warning(f"Unknown tool type: {tool_type}")
        #
        # Filter out blocked tools within this toolkit
        toolkit_tools = _filter_blocked_tools(toolkit_tools, tool_type)

        # Always inject toolkit_id to each tool
        _inject_toolkit_id(tool, toolkit_tools)
        # Inject user-friendly display_name for chip label rendering
        _inject_display_metadata(tool, toolkit_tools)
        # Inject toolkit_id/toolkit_type into metadata too, for tools with no api_wrapper (see #6168)
        _inject_toolkit_metadata(tool, toolkit_tools)
        tools.extend(toolkit_tools)

    return tools

def get_toolkits():
    """Return toolkit configurations for all successfully imported toolkits."""
    toolkit_configs = []

    for toolkit_name, toolkit_class in AVAILABLE_TOOLKITS.items():
        try:
            if hasattr(toolkit_class, 'toolkit_config_schema'):
                toolkit_configs.append(toolkit_class.toolkit_config_schema())
            else:
                logger.debug(f"Toolkit {toolkit_name} does not have toolkit_config_schema method")
        except Exception as e:
            logger.error(f"Error getting config schema for {toolkit_name}: {e}")

    logger.info(f"Successfully loaded {len(toolkit_configs)} toolkit configurations")
    return toolkit_configs

def instantiate_toolkit(tool_config):
    """Instantiate a toolkit from its configuration."""
    tool_type = tool_config.get('type')
    
    if tool_type in AVAILABLE_TOOLS:
        tool_module = AVAILABLE_TOOLS[tool_type]
        
        if 'get_toolkit' in tool_module:
             return tool_module['get_toolkit'](tool_config)
             
    raise ValueError(f"Toolkit type '{tool_type}' does not support direct instantiation or is not available.")

def get_available_tools():
    """Return list of available tool types."""
    return list(AVAILABLE_TOOLS.keys())

def get_failed_imports():
    """Return dictionary of failed imports and their error messages."""
    return FAILED_IMPORTS.copy()

def get_available_toolkits():
    """Return list of available toolkit class names."""
    return list(AVAILABLE_TOOLKITS.keys())

def get_available_toolkit_models():
    """Return dict with available toolkit classes."""
    return AVAILABLE_TOOLS


def get_toolkit_available_tools(toolkit_type: str, settings: dict) -> dict:
    """Return dynamic available tools + per-tool JSON schemas for a toolkit instance.

    This is the single SDK entrypoint used by backend services (e.g. indexer_worker)
    when the UI needs spec/instance-dependent tool enumeration. Toolkits that don't
    support dynamic enumeration should return an empty payload.

    Args:
        toolkit_type: toolkit type string (e.g. 'openapi')
        settings: persisted toolkit settings

    Returns:
        {
          "tools": [{"name": str, "description": str}],
          "args_schemas": {"tool_name": <json schema dict>}
        }
    """
    toolkit_type = (toolkit_type or '').strip().lower()
    if not isinstance(settings, dict):
        settings = {}

    tool_module = AVAILABLE_TOOLS.get(toolkit_type) or {}
    enumerator = tool_module.get('get_toolkit_available_tools')
    if not callable(enumerator):
        return {"tools": [], "args_schemas": {}}

    try:
        result = enumerator(settings)
        if not isinstance(result, dict):
            return {"tools": [], "args_schemas": {}, "error": "Invalid response from toolkit enumerator"}
        return result
    except Exception as e:  # pylint: disable=W0718
        logger.exception("Failed to compute available tools for toolkit_type=%s", toolkit_type)
        return {"tools": [], "args_schemas": {}, "error": str(e)}

def diagnose_imports():
    """Print diagnostic information about tool imports."""
    available_count = len(AVAILABLE_TOOLS)
    failed_count = len(FAILED_IMPORTS)
    total_count = available_count + failed_count

    print(f"=== Tool Import Diagnostic ===")
    print(f"Total tools: {total_count}")
    print(f"Successfully imported: {available_count}")
    print(f"Failed imports: {failed_count}")
    print(f"Success rate: {(available_count/total_count*100):.1f}%")

    if AVAILABLE_TOOLS:
        print(f"\n✅ Available tools ({len(AVAILABLE_TOOLS)}):")
        for tool_name in sorted(AVAILABLE_TOOLS.keys()):
            functions = []
            if 'get_tools' in AVAILABLE_TOOLS[tool_name]:
                functions.append('get_tools')
            if 'toolkit_class' in AVAILABLE_TOOLS[tool_name]:
                functions.append('toolkit')
            print(f"  - {tool_name}: {', '.join(functions)}")

    if FAILED_IMPORTS:
        print(f"\n❌ Failed imports ({len(FAILED_IMPORTS)}):")
        for tool_name, error in FAILED_IMPORTS.items():
            print(f"  - {tool_name}: {error}")

    if AVAILABLE_TOOLKITS:
        print(f"\n🔧 Available toolkits ({len(AVAILABLE_TOOLKITS)}):")
        for toolkit_name in sorted(AVAILABLE_TOOLKITS.keys()):
            print(f"  - {toolkit_name}")

# Export useful functions
__all__ = [
    'get_tools',
    'get_toolkits',
    'get_toolkit_available_tools',
    'get_available_tools',
    'get_failed_imports',
    'get_available_toolkits',
    'get_available_toolkit_models',
    'diagnose_imports'
]
