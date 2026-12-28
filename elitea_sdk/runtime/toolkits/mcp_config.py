"""
MCP Config Toolkit for EliteA SDK.

This toolkit enables connection to pre-configured MCP servers defined in YAML config.
Supports both stdio (local subprocess) and http (remote) MCP servers.

Configuration is loaded from:
1. SDK config file (ELITEA_MCP_SERVERS_CONFIG environment variable)
2. Direct configuration passed to get_toolkit()

Example config (mcp_servers.yml):
```yaml
mcp_servers:
  # Stdio server (local subprocess)
  playwright:
    type: stdio
    runtime: npm
    package: "@playwright/mcp@latest"
    command: npx
    args: ["@playwright/mcp@latest"]
    stateful: true
    description: "Browser automation via Playwright"

  # HTTP server (remote)
  github_copilot:
    type: http
    url: "https://api.githubcopilot.com/mcp/"
    description: "GitHub Copilot MCP"
    config_schema:
      properties:
        github_token:
          type: string
          secret: true
          required: true
    headers:
      Authorization: "Bearer {github_token}"
```
"""

import asyncio
from copy import deepcopy
import logging
import os
import threading
from typing import List, Optional, Dict, Any
from urllib.parse import urlparse

import yaml
from langchain_core.tools import BaseToolkit, BaseTool, ToolException
from pydantic import BaseModel, Field

from ..utils.mcp_oauth import substitute_mcp_placeholders
from ..utils.mcp_oauth import (
    McpAuthorizationRequired,
    canonical_resource,
    drop_unusable_authorization,
    find_authorization_header,
    is_unresolved_mcp_placeholder,
    mcp_alternate_resource,
    merge_oauth_authorization,
    normalize_mcp_url,
    saved_login_token,
)
from ..utils.failure_signals import mcp_is_error, log_shadow_failure
from ...configurations.mcp_login import saved_login_field

logger = logging.getLogger(__name__)

name = "mcp_config"

# Global session manager for stdio process lifecycle
_session_manager_lock = threading.Lock()
_session_manager: Optional['McpStdioSessionManager'] = None



def _create_stdio_tool_func(original_tool_name: str, server_name: str, server_config: Dict[str, Any]):
    """
    Create a tool function that uses the MCP SDK directly with proper session lifecycle.

    Creates a fresh session for each tool call and cleans up after.
    This ensures subprocesses don't leak.
    """

    def tool_func(**kwargs) -> str:
        """Execute the MCP tool with proper session management using MCP SDK directly."""
        async def _execute():
            try:
                from mcp import ClientSession, StdioServerParameters
                from mcp.client.stdio import stdio_client
            except ImportError:
                raise ImportError(
                    "mcp package is required for stdio MCP servers. "
                    "Install with: pip install mcp"
                )

            command = server_config['command']
            args = server_config.get('args', [])

            # Build environment
            env = dict(os.environ)
            static_env = server_config.get('env', {})
            env.update(static_env)

            server_params = StdioServerParameters(
                command=command,
                args=args,
                env=env
            )

            logger.debug(f"[MCP Config] Starting stdio session for tool {original_tool_name}")

            # Use MCP SDK's context managers for proper subprocess cleanup
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    # Initialize the connection
                    await session.initialize()

                    # Strip None values — MCP servers reject null for typed optional params
                    clean_args = {k: v for k, v in kwargs.items() if v is not None}

                    # Call the tool directly
                    logger.debug(f"[MCP Config] Calling tool {original_tool_name} with args: {clean_args}")
                    result = await session.call_tool(original_tool_name, clean_args)

                    formatted = _format_stdio_result(result)

                    # Formatted first on purpose: the raise must carry the same text a
                    # successful call would have returned, not a bare status flag (#6401).
                    if mcp_is_error(result):
                        log_shadow_failure(
                            logger,
                            detected_by="mcp_is_error/stdio",
                            toolkit_name=server_name,
                            tool_name=original_tool_name,
                            result_len=len(str(result)),
                            delivered_as_success=False,
                        )
                        raise ToolException(formatted)

                    return formatted

        def _format_stdio_result(result) -> str:
            """Render a stdio MCP result as tool output, isError or not."""
            if hasattr(result, 'content') and result.content:
                # MCP returns CallToolResult with content list
                content_parts = []
                for content_item in result.content:
                    if hasattr(content_item, 'text'):
                        content_parts.append(content_item.text)
                    elif hasattr(content_item, 'data'):
                        content_parts.append(str(content_item.data))
                    else:
                        content_parts.append(str(content_item))
                return '\n'.join(content_parts)
            if hasattr(result, 'text'):
                return result.text
            return str(result)

        # Run async code - use asyncio.run for clean event loop management
        try:
            return asyncio.run(_execute())
        except Exception as e:
            logger.error(f"[MCP Config] Error executing tool {original_tool_name}: {e}")
            raise

    return tool_func


# Legacy session manager - kept for backwards compatibility but not used
class McpStdioSessionManager:
    """
    Manages MCP stdio server sessions across agent executions.

    NOTE: This is deprecated. Use McpStdioToolWrapper instead for proper cleanup.
    """

    def __init__(self):
        self.sessions: Dict[str, Any] = {}
        self.clients: Dict[str, Any] = {}
        self._session_contexts: Dict[str, Any] = {}
        self._lock = threading.Lock()

    async def get_or_create_session(
        self,
        server_name: str,
        server_config: Dict[str, Any]
    ) -> tuple:
        """Get existing session or create a new one."""
        with self._lock:
            if server_name in self.sessions:
                return self.sessions[server_name], self.clients[server_name]

        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient
        except ImportError:
            raise ImportError(
                "langchain-mcp-adapters is required for stdio MCP servers. "
                "Install with: pip install langchain-mcp-adapters"
            )

        mcp_config = {
            'transport': 'stdio',
            'command': server_config['command'],
            'args': server_config.get('args', [])
        }

        # Layer CA env for child processes (Node/Deno) UNDER the user's config so an
        # explicit server env value always wins. Unlike the other stdio spawn sites,
        # this path does NOT copy os.environ, so the CA vars must be merged in here.
        # The MCP SDK supplies PATH/HOME/etc via get_default_environment(), so passing
        # only these keys is not a sparse-env regression.
        from elitea_sdk._system_ca import get_child_process_ca_env
        env = {**get_child_process_ca_env(), **server_config.get('env', {})}
        if env:
            mcp_config['env'] = env

        logger.info(f"[MCP Config] Starting stdio server: {server_name}")

        client = MultiServerMCPClient({server_name: mcp_config})
        session_context = client.session(server_name)
        session = await session_context.__aenter__()

        with self._lock:
            self.sessions[server_name] = session
            self.clients[server_name] = client
            self._session_contexts[server_name] = session_context

        return session, client

    async def cleanup(self):
        """Cleanup all sessions."""
        with self._lock:
            for name, ctx in self._session_contexts.items():
                try:
                    await ctx.__aexit__(None, None, None)
                except Exception as e:
                    logger.warning(f"[MCP Config] Error cleaning up {name}: {e}")
            self.sessions.clear()
            self.clients.clear()
            self._session_contexts.clear()


def get_session_manager() -> McpStdioSessionManager:
    """Get or create the global session manager."""
    global _session_manager
    with _session_manager_lock:
        if _session_manager is None:
            _session_manager = McpStdioSessionManager()
        return _session_manager


def load_mcp_servers_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load MCP servers configuration from YAML file.

    Config is loaded from (in order of priority):
    0. Pylon current plugin config
    1. Explicit config_path parameter
    2. ELITEA_MCP_SERVERS_CONFIG environment variable
    3. Plugin config: /data/plugins/indexer_worker/config.yml
    4. Template config: /data/configs/indexer_worker.yml
    """
    try:
        from tools import this  # pylint: disable=E0401,C0415
        worker_config = this.for_module("indexer_worker").descriptor.config
        mcp_servers = worker_config.get('mcp_servers', {})
        if mcp_servers:
            logger.info(f"[MCP Config] Loaded {len(mcp_servers)} MCP servers from pylon")
            return mcp_servers
    except:  # pylint: disable=W0702
        pass
  
    if config_path is None:
        config_path = os.environ.get('ELITEA_MCP_SERVERS_CONFIG')

    # List of paths to check in order
    paths_to_check = []
    if config_path:
        paths_to_check.append(config_path)
    else:
        # Plugin's runtime config (merged by pylon)
        paths_to_check.append('/data/plugins/indexer_worker/config.yml')
        # Template config in configs directory
        paths_to_check.append('/data/configs/indexer_worker.yml')

    for path in paths_to_check:
        if os.path.exists(path):
            try:
                with open(path) as f:
                    config = yaml.safe_load(f)
                mcp_servers = config.get('mcp_servers', {})
                if mcp_servers:
                    logger.info(f"[MCP Config] Loaded {len(mcp_servers)} MCP servers from {path}")
                    return mcp_servers
            except Exception as e:
                logger.warning(f"[MCP Config] Failed to load config from {path}: {e}")

    logger.debug("[MCP Config] No MCP servers configuration found")
    return {}


_server_configs: Optional[Dict[str, Any]] = None
_mcp_config_schema_cache: Dict[str, tuple[Dict[str, Any], type[BaseModel]]] = {}
_mcp_config_cache_lock = threading.RLock()


def refresh_mcp_server_configs(
    server_configs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Atomically replace the MCP definition snapshot used by new toolkits.

    Passing definitions avoids file I/O when the hosting runtime has already
    reloaded its configuration. With no argument, the normal configuration
    sources are read again. Existing toolkit instances keep their current
    connection settings; subsequent schema/toolkit construction uses the new
    snapshot.
    """
    global _server_configs

    if server_configs is None:
        server_configs = load_mcp_servers_config()
    if not isinstance(server_configs, dict):
        raise TypeError("MCP server configuration must be an object")

    snapshot = deepcopy(server_configs)
    with _mcp_config_cache_lock:
        _server_configs = snapshot
        for server_name, (cached_config, _) in list(_mcp_config_schema_cache.items()):
            if snapshot.get(server_name) != cached_config:
                _mcp_config_schema_cache.pop(server_name, None)
    return _server_configs


def get_mcp_server_config(server_name: str) -> Optional[Dict[str, Any]]:
    """Get configuration for a specific MCP server."""
    global _server_configs
    if _server_configs is None:
        refresh_mcp_server_configs()
    return _server_configs.get(server_name)


def get_all_mcp_server_configs() -> Dict[str, Any]:
    """Get all configured MCP server definitions."""
    global _server_configs
    if _server_configs is None:
        refresh_mcp_server_configs()
    return _server_configs


class McpConfigToolkit(BaseToolkit):
    """
    MCP Config Toolkit for pre-configured MCP servers.

    Supports both stdio (local subprocess) and http (remote) servers
    defined in mcp_servers.yml configuration.
    """

    tools: List[BaseTool] = []
    toolkit_name: Optional[str] = None
    server_name: Optional[str] = None
    server_type: Optional[str] = None

    model_config = {"arbitrary_types_allowed": True}

    @staticmethod
    def toolkit_config_schema() -> BaseModel:
        """Generate the configuration schema for MCP config toolkit."""
        from pydantic import create_model

        return create_model(
            'mcp_config',
            server_name=(
                str,
                Field(
                    description="Name of the MCP server to connect to",
                    json_schema_extra={
                        'tooltip': 'Server name as defined in mcp_servers.yml config',
                        'example': 'playwright'
                    }
                )
            ),
            selected_tools=(
                Optional[List[str]],
                Field(
                    default=None,
                    description="List of specific tools to enable (empty = all tools)",
                )
            ),
            excluded_tools=(
                Optional[List[str]],
                Field(
                    default=None,
                    description="List of tools to exclude",
                )
            ),
        )

    @staticmethod
    def get_available_servers() -> List[Dict[str, Any]]:
        """Get list of available MCP servers from config."""
        servers = get_all_mcp_server_configs()
        result = []

        for name, config in servers.items():
            server_type = config.get('type', 'stdio')
            result.append({
                'name': name,
                'type': server_type,
                'description': config.get('description', f'MCP server: {name}'),
                'stateful': config.get('stateful', False),
                'config_schema': config.get('config_schema', {'properties': {}}),
            })

        return result

    @classmethod
    def get_toolkit(
        cls,
        server_name: str,
        server_config: Optional[Dict[str, Any]] = None,
        user_config: Optional[Dict[str, Any]] = None,
        selected_tools: Optional[List[str]] = None,
        excluded_tools: Optional[List[str]] = None,
        toolkit_name: Optional[str] = None,
        toolkit_type: Optional[str] = None,
        client=None,
        mcp_tokens: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> 'McpConfigToolkit':
        """
        Create an MCP toolkit instance from config.

        Automatically routes to stdio or http handler based on server type.
        """
        if server_config is None:
            server_config = get_mcp_server_config(server_name)
            if server_config is None:
                raise ValueError(
                    f"MCP server '{server_name}' not found in configuration. "
                    f"Available servers: {list(get_all_mcp_server_configs().keys())}"
                )

        if user_config is None:
            user_config = {}

        if mcp_tokens is None:
            mcp_tokens = {}

        server_type = server_config.get('type', 'stdio')

        if server_type == 'stdio':
            tools = cls._load_stdio_tools(
                server_name=server_name,
                server_config=server_config,
                user_config=user_config,
                selected_tools=selected_tools,
                excluded_tools=excluded_tools,
                toolkit_name=toolkit_name or server_name,
            )
        elif server_type == 'http':
            tools = cls._load_http_tools(
                server_name=server_name,
                server_config=server_config,
                user_config=user_config,
                selected_tools=selected_tools,
                excluded_tools=excluded_tools,
                toolkit_name=toolkit_name or server_name,
                toolkit_type=toolkit_type,
                client=client,
                mcp_tokens=mcp_tokens,
            )
        else:
            raise ValueError(f"Unknown MCP server type: {server_type}")

        return cls(
            tools=tools,
            toolkit_name=toolkit_name or server_name,
            server_name=server_name,
            server_type=server_type
        )

    @classmethod
    def _load_stdio_tools(
        cls,
        server_name: str,
        server_config: Dict[str, Any],
        user_config: Dict[str, Any],
        selected_tools: Optional[List[str]],
        excluded_tools: Optional[List[str]],
        toolkit_name: str,
    ) -> List[BaseTool]:
        """Load tools from stdio MCP server."""
        # Resolve environment variables from user config
        env = dict(server_config.get('env', {}))
        env_mapping = server_config.get('env_mapping', {})

        for env_var, config_ref in env_mapping.items():
            config_key = config_ref.strip('{}')
            if config_key in user_config:
                value = user_config[config_key]
                if isinstance(value, list):
                    value = ','.join(str(v) for v in value)
                env[env_var] = str(value)

        resolved_config = {**server_config, 'env': env}

        # Load tools asynchronously
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        return loop.run_until_complete(
            cls._load_stdio_tools_async(
                server_name=server_name,
                server_config=resolved_config,
                selected_tools=selected_tools,
                excluded_tools=excluded_tools,
                toolkit_name=toolkit_name,
            )
        )

    @classmethod
    async def _load_stdio_tools_async(
        cls,
        server_name: str,
        server_config: Dict[str, Any],
        selected_tools: Optional[List[str]],
        excluded_tools: Optional[List[str]],
        toolkit_name: str,
    ) -> List[BaseTool]:
        """Load tools from stdio MCP server asynchronously.

        Uses McpStdioToolWrapper which creates a fresh session per tool invocation
        and properly cleans up subprocesses after each call.
        """
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:
            raise ImportError(
                "mcp package is required for stdio MCP servers. "
                "Install with: pip install mcp"
            )

        command = server_config['command']
        args = server_config.get('args', [])

        # Build environment
        env = dict(os.environ)
        static_env = server_config.get('env', {})
        env.update(static_env)

        server_params = StdioServerParameters(
            command=command,
            args=args,
            env=env
        )

        # Discover tools by temporarily connecting to the server
        tool_definitions = []
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tool_list = await session.list_tools()

                for tool in tool_list.tools:
                    tool_definitions.append({
                        'name': tool.name,
                        'description': tool.description or '',
                        'inputSchema': tool.inputSchema if hasattr(tool, 'inputSchema') else None,
                    })

        logger.info(f"[MCP Config] Discovered {len(tool_definitions)} tools from stdio server {server_name}")

        # Apply filtering
        if selected_tools:
            tool_definitions = [t for t in tool_definitions if t['name'] in selected_tools]
        if excluded_tools:
            tool_definitions = [t for t in tool_definitions if t['name'] not in excluded_tools]

        # Create tools using StructuredTool.from_function for proper LangChain integration
        from langchain_core.tools import StructuredTool

        tools = []
        for tool_def in tool_definitions:
            tool_name = tool_def['name']
            tool_desc = tool_def['description']

            # Add toolkit context to description
            if toolkit_name and not tool_desc.startswith(f"[{toolkit_name}]"):
                tool_desc = f"[{toolkit_name}] {tool_desc}"

            # Create the tool function that handles session lifecycle
            tool_func = _create_stdio_tool_func(tool_name, server_name, server_config)

            # Build args_schema from inputSchema if available
            args_schema = None
            input_schema = tool_def.get('inputSchema')
            if input_schema and isinstance(input_schema, dict):
                try:
                    from pydantic import create_model, Field as PydanticField
                    fields = {}
                    properties = input_schema.get('properties', {})
                    required = input_schema.get('required', [])

                    for prop_name, prop_def in properties.items():
                        prop_type = prop_def.get('type', 'string')
                        prop_desc = prop_def.get('description', '')

                        # Map JSON schema types to Python types
                        type_map = {
                            'string': str,
                            'integer': int,
                            'number': float,
                            'boolean': bool,
                            'array': list,
                            'object': dict,
                        }
                        python_type = type_map.get(prop_type, str)

                        if prop_name not in required:
                            python_type = Optional[python_type]
                            fields[prop_name] = (python_type, PydanticField(default=None, description=prop_desc))
                        else:
                            fields[prop_name] = (python_type, PydanticField(description=prop_desc))

                    if fields:
                        args_schema = create_model(f'{tool_name}Args', **fields)
                except Exception as e:
                    logger.debug(f"[MCP Config] Could not create args_schema for {tool_name}: {e}")

            # Create StructuredTool with the function
            tool = StructuredTool.from_function(
                func=tool_func,
                name=tool_name,
                description=tool_desc,
                args_schema=args_schema,
            )

            tools.append(tool)

        return tools

    @classmethod
    def _load_http_tools(
            cls,
            server_name: str,
            server_config: Dict[str, Any],
            user_config: Dict[str, Any],
            selected_tools: Optional[List[str]],
            excluded_tools: Optional[List[str]],
            toolkit_name: str,
            toolkit_type: Optional[str] = None,
            client=None,
            mcp_tokens: Optional[Dict[str, Any]] = None,  # Add parameter
    ) -> List[BaseTool]:
        """Load tools from HTTP MCP server using existing McpToolkit."""
        from .mcp import McpToolkit

        if mcp_tokens is None:
            mcp_tokens = {}

        # Substitute {param} placeholders in URL and headers from user_config
        url = substitute_mcp_placeholders(server_config.get('url', ''), user_config)
        headers = substitute_mcp_placeholders(server_config.get('headers', {}), user_config)
        timeout = server_config.get('timeout', 60)
        ssl_verify = user_config.get('ssl_verify', server_config.get('ssl_verify', True))
        canonical_url = canonical_resource(url) if url else None
        atlassian_alt_url = mcp_alternate_resource(canonical_url or url)

        token_keys = [key for key in mcp_tokens.keys() if isinstance(key, str)]
        token_keys_lower_map = {key.lower(): key for key in token_keys}

        # URL keys are endpoint-specific and are also where runtime places a
        # validated family-token retry. Prefer them over historical name aliases
        # so an expired or rejected alias cannot shadow a usable target token.
        # A name never matches a token kept by URL: that one belongs to the server in its key.
        name_candidates = [
            server_name,
            toolkit_name,
            f"mcp_{server_name}" if server_name else None,
            f"mcp_{toolkit_name}" if toolkit_name else None,
        ]
        lookup_candidates = [
            canonical_url,
            url,
            atlassian_alt_url,
            *(name for name in name_candidates if name and "://" not in name),
        ]
        lookup_candidates = [candidate for candidate in lookup_candidates if isinstance(candidate, str) and candidate]

        # Apply OAuth token if available.
        # Priority: explicit candidate keys (including URL variants), then legacy suffix matching.
        token_data = None
        matched_key = None

        def has_access_token(value: Any) -> bool:
            if isinstance(value, dict):
                return bool(value.get('access_token'))
            return bool(value) if isinstance(value, str) else False

        for candidate in lookup_candidates:
            candidate_token = mcp_tokens.get(candidate)
            if has_access_token(candidate_token):
                token_data = candidate_token
                matched_key = candidate
                break

            lower_candidate = candidate.lower()
            actual_key = token_keys_lower_map.get(lower_candidate)
            if actual_key:
                candidate_token = mcp_tokens.get(actual_key)
                if has_access_token(candidate_token):
                    token_data = candidate_token
                    matched_key = actual_key
                    break

        if not token_data:
            for key in token_keys:
                candidate_token = mcp_tokens[key]
                if (
                    "://" not in key
                    and (key.endswith(server_name) or key.endswith(toolkit_name or ''))
                    and has_access_token(candidate_token)
                ):
                    token_data = candidate_token
                    matched_key = key
                    break

        if not token_data:
            # Try to find by URL match
            for token_key, token_info in mcp_tokens.items():
                if (
                    isinstance(token_info, dict)
                    and token_info.get('url') == url
                    and has_access_token(token_info)
                ):
                    token_data = token_info
                    matched_key = token_key
                    break

        session_id = None
        access_token = None
        token_type = 'Bearer'
        if token_data:
            access_token = token_data.get('access_token') if isinstance(token_data, dict) else None
            # Also handle case where token_data is just the token string itself
            if not access_token and isinstance(token_data, str):
                access_token = token_data
            token_type = token_data.get('token_type', 'Bearer') if isinstance(token_data, dict) else 'Bearer'
            # Extract session_id for session-based auth (e.g. Atlassian MCP)
            session_id = token_data.get('session_id') if isinstance(token_data, dict) else None

        configured_headers = headers
        headers, oauth_token_injected = merge_oauth_authorization(headers, access_token, token_type)

        # Internal Elitea MCP servers authenticate with the caller's personal token. When the
        # server definition carries no Authorization header template to substitute into, fall
        # back to the token so dispatch does not silently 401. Scoped to configs that supply a
        # personal_token; OAuth-based servers keep the header set above.
        personal_token = user_config.get('personal_token')
        if personal_token and not any(
            isinstance(key, str) and key.lower() == 'authorization' for key in (headers or {})
        ):
            if headers is None:
                headers = {}
            headers['Authorization'] = f"Bearer {personal_token}"
        if not oauth_token_injected:
            headers = drop_unusable_authorization(headers)

        # Normalize deprecated Atlassian /v1/sse URL to /v1/mcp/authv2 for the actual connection
        connection_url = normalize_mcp_url(url)

        logger.debug(f"[MCP Config] Connecting to HTTP server {server_name} at {connection_url} (ssl_verify={ssl_verify})")


        def load_tools(headers, session_id, oauth_token_injected):
            return McpToolkit.get_toolkit(
                url=connection_url,
                headers=headers,
                timeout=timeout,
                ssl_verify=ssl_verify,
                selected_tools=selected_tools or [],
                toolkit_name=toolkit_name,
                toolkit_type=toolkit_type or f"mcp_{server_name}",
                client=client,
                session_id=session_id,
                # Prebuilt toolkits have no Cache TTL control in their forms, so caching on this
                # path is opt-in only. Auto-injected internal Elitea toolkits are `type: 'mcp'` and
                # never reach here: they cache for their baked TTL (followups.md, internal-MCP work).
                enable_caching=user_config.get('enable_caching', server_config.get('enable_caching', False)),
                cache_ttl=user_config.get('cache_ttl', server_config.get('cache_ttl', 300)),
                _oauth_token_injected=oauth_token_injected,
            ).get_tools()

        try:
            tools = load_tools(headers, session_id, oauth_token_injected)
        except McpAuthorizationRequired:
            saved_token = saved_login_token(token_data, url) if oauth_token_injected else None
            if not saved_token:
                raise
            logger.info("[MCP Config] Browser token rejected; trying the saved login for %s", server_name)
            headers, _ = merge_oauth_authorization(configured_headers, saved_token)
            tools = load_tools(headers, None, True)

        # Apply excluded_tools filter
        if excluded_tools:
            tools = [t for t in tools if t.name not in excluded_tools]

        logger.debug(f"[MCP Config] Loaded {len(tools)} tools from HTTP server {server_name}")

        return tools

    def get_tools(self) -> List[BaseTool]:
        """Return all tools from this MCP server."""
        return self.tools


# Utility functions for toolkit registration

def _discover_tools_for_http_server(url: str, headers: Optional[Dict[str, Any]] = None, timeout: int = 30, ssl_verify: bool = True) -> List[Dict[str, Any]]:
    """
    Attempt to discover tools from an HTTP MCP server.

    Returns list of tool dictionaries with 'name' and 'description' keys.
    Returns empty list if discovery fails (e.g., auth required).
    """
    try:
        logger.debug(f"[MCP Config] Attempting to discover tools from HTTP server at {url}")
        from ..utils.mcp_adapter import UnifiedMcpClient
        import asyncio

        async def _discover():
            client = UnifiedMcpClient(
                url=url,
                headers=headers or {},
                timeout=timeout,
                ssl_verify=ssl_verify
            )
            tools = []
            try:
                async with client:
                    await client.initialize()
                    discovered = await client.list_tools()
                    for tool in discovered:
                        tools.append({
                            'name': tool.get('name', 'unknown'),
                            'description': tool.get('description', '')
                        })
            except Exception as e:
                logger.debug(f"[MCP Config] Tool discovery failed: {e}")
            return tools

        # Run async discovery
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # If already in async context, create a new thread
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, _discover())
                    return future.result(timeout=timeout)
            else:
                return loop.run_until_complete(_discover())
        except RuntimeError:
            return asyncio.run(_discover())

    except Exception as e:
        logger.debug(f"[MCP Config] Tool discovery error: {e}")
        return []


def _create_check_connection_for_stdio(server_name: str, server_config: Dict[str, Any]):
    """
    Create a check_connection static method for a stdio MCP server.

    This method starts the MCP server subprocess, discovers tools, and returns them.
    Returns dict with 'tools' on success, or error message string on failure.
    """
    def check_connection(settings: dict) -> dict | str | None:
        """
        Discover tools from the stdio MCP server.

        Args:
            settings: Dictionary containing user-provided configuration

        Returns:
            Dict with 'tools' list on success, error message string on failure
        """
        import asyncio

        # Resolve environment variables from user config
        env = dict(os.environ)  # Start with current environment
        static_env = server_config.get('env', {})
        env.update(static_env)

        env_mapping = server_config.get('env_mapping', {})
        for env_var, config_ref in env_mapping.items():
            config_key = config_ref.strip('{}')
            if config_key in settings:
                value = settings[config_key]
                if isinstance(value, list):
                    value = ','.join(str(v) for v in value)
                env[env_var] = str(value)

        logger.info(f"[MCP Config] Discovering tools from stdio server {server_name}")

        async def _discover():
            try:
                from mcp import ClientSession, StdioServerParameters
                from mcp.client.stdio import stdio_client
            except ImportError:
                raise ImportError(
                    "mcp package is required for stdio MCP servers. "
                    "Install with: pip install mcp"
                )

            command = server_config['command']
            args = server_config.get('args', [])

            server_params = StdioServerParameters(
                command=command,
                args=args,
                env=env
            )

            tools = []
            args_schemas = {}

            # Use the MCP SDK's stdio_client context manager for proper cleanup
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    # Initialize the connection
                    await session.initialize()

                    # List tools
                    tool_list = await session.list_tools()

                    for tool in tool_list.tools:
                        tool_name = tool.name
                        tool_desc = tool.description or ''
                        input_schema = tool.inputSchema if hasattr(tool, 'inputSchema') else None

                        tools.append({
                            'name': tool_name,
                            'description': tool_desc,
                            'inputSchema': input_schema,
                        })
                        if input_schema:
                            args_schemas[tool_name] = input_schema

            logger.info(f"[MCP Config] stdio_client context exited for {server_name}")
            return {'tools': tools, 'args_schemas': args_schemas}

        try:
            # Run async discovery - always use asyncio.run for clean event loop
            result = asyncio.run(_discover())

            logger.info(f"[MCP Config] Discovered {len(result.get('tools', []))} tools from stdio server {server_name}")
            return result

        except Exception as e:
            error_msg = f"Failed to discover tools from {server_name}: {str(e)}"
            logger.error(f"[MCP Config] {error_msg}")
            return error_msg

    return check_connection


def _create_check_connection_for_http(server_name: str, server_config: Dict[str, Any]):
    """
    Create a check_connection static method for an HTTP MCP server.

    This method discovers tools from the MCP server using the provided credentials.
    Returns dict with 'tools' on success, or error message string on failure.
    """
    def check_connection(settings: dict) -> dict | str | None:
        """
        Discover tools from the MCP server.

        Args:
            settings: Dictionary containing user-provided credentials

        Returns:
            Dict with 'tools' list on success, error message string on failure
        """
        url = server_config.get('url', '')
        headers_template = server_config.get('headers', {})
        timeout = server_config.get('timeout', 60)
        # Get ssl_verify from settings (user config) or server_config, default to True
        ssl_verify = settings.get('ssl_verify', server_config.get('ssl_verify', True))

        # Substitute {param} placeholders from settings.
        headers = substitute_mcp_placeholders(headers_template, settings)

        logger.info(f"[MCP Config] Discovering tools from {server_name} at {url} (ssl_verify={ssl_verify})")

        try:
            # Migration: Use UnifiedMcpClient (wraps langchain-mcp-adapters)
            from ..utils.mcp_adapter import UnifiedMcpClient as McpClient
            import asyncio

            async def _discover():
                client = McpClient(
                    url=url,
                    headers=headers,
                    timeout=timeout,
                    ssl_verify=ssl_verify
                )
                tools = []
                args_schemas = {}
                try:
                    async with client:
                        await client.initialize()
                        discovered = await client.list_tools()
                        for tool in discovered:
                            tool_name = tool.get('name', 'unknown')
                            input_schema = tool.get('inputSchema')
                            tools.append({
                                'name': tool_name,
                                'description': tool.get('description', ''),
                                'inputSchema': input_schema,  # Include schema in tool object
                            })
                            # Also build args_schemas dict for API format
                            if input_schema:
                                args_schemas[tool_name] = input_schema
                    return {'tools': tools, 'args_schemas': args_schemas}
                except Exception as e:
                    logger.error(f"[MCP Config] Tool discovery failed for {server_name}: {e}")
                    raise

            # Run async discovery
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(asyncio.run, _discover())
                        result = future.result(timeout=timeout)
                else:
                    result = loop.run_until_complete(_discover())
            except RuntimeError:
                result = asyncio.run(_discover())

            logger.info(f"[MCP Config] Discovered {len(result.get('tools', []))} tools from {server_name}")
            return result

        except Exception as e:
            error_msg = f"Failed to discover tools: {str(e)}"
            logger.error(f"[MCP Config] {error_msg}")
            return error_msg

    return check_connection


def supports_saved_login(config: Dict[str, Any]) -> bool:
    """An http server with a fixed URL and no Authorization header in the admin config can sign in with a saved login."""
    url = str(config.get('url') or '')
    parsed = urlparse(url)
    return (
        config.get('type', 'stdio') == 'http'
        and config.get('refresh_supported', True) is not False
        and bool(parsed.netloc)
        and not is_unresolved_mcp_placeholder(url)
        # The form shows this URL, and a key can sit in its query or user part
        and not parsed.query and '@' not in parsed.netloc
        and find_authorization_header(config.get('headers')) is None
    )


def get_mcp_config_toolkit_schemas() -> List[BaseModel]:
    """
    Get toolkit configuration schemas for all configured MCP servers.

    Returns Pydantic models that the platform can use to display available toolkits.
    Each configured MCP server appears as a separate toolkit in the UI.
    """
    from pydantic import create_model, ConfigDict

    schemas = []
    servers = get_all_mcp_server_configs()
    logger.debug(f"[MCP Config] >>> Found {len(servers)} servers")

    for server_name, config in servers.items():
        with _mcp_config_cache_lock:
            cached = _mcp_config_schema_cache.get(server_name)
        if cached and cached[0] == config:
            schemas.append(cached[1])
            continue

        server_type = config.get('type', 'stdio')
        server_schema = config.get('config_schema', {'properties': {}})
        description = config.get('description', f'MCP server: {server_name}')
        display_name = config.get('display_name', server_name.replace('_', ' ').title())

        # Attempt to discover tools from the MCP server
        discovered_tools = []
        tools_discovery_status = 'pending'  # 'discovered', 'auth_required', 'failed', 'pending'

        if server_type == 'http':
            url = config.get('url', '')
            # Only attempt discovery if no auth is required (no placeholder in headers)
            headers = config.get('headers', {})
            has_auth_placeholder = any('{' in str(v) for v in headers.values()) if headers else False

            if not has_auth_placeholder and url:
                # No auth placeholders, try to discover tools
                logger.info(f"[MCP Config] Attempting tool discovery for {server_name} (no auth required)")
                discovered_tools = _discover_tools_for_http_server(url, headers)
                tools_discovery_status = 'discovered' if discovered_tools else 'failed'
            else:
                # Auth is required, can't discover without credentials
                logger.info(f"[MCP Config] Skipping tool discovery for {server_name} (auth required)")
                tools_discovery_status = 'auth_required'

        # Use statically configured tools as fallback
        static_tools = config.get('tools', [])
        if not discovered_tools and static_tools:
            discovered_tools = static_tools
            if tools_discovery_status != 'auth_required':
                tools_discovery_status = 'static'

        # Get tool names for field options
        tool_names = [t.get('name', '') for t in discovered_tools if t.get('name')]

        # Build field definitions for the Pydantic model
        field_definitions = {
            # Hidden field to identify the server
            'server_name': (
                str,
                Field(
                    default=server_name,
                    description="MCP server name",
                    json_schema_extra={'hidden': True}
                )
            ),
        }

        # Add tool selection field only if tools were discovered
        # For auth-required servers, tools are discovered via check_connection after credentials are provided
        if tool_names:
            field_definitions['selected_tools'] = (
                Optional[List[str]],
                Field(
                    default=None,
                    description="Specific tools to enable (empty = all tools)",
                    json_schema_extra={
                        'tooltip': 'Leave empty to enable all tools from this MCP server',
                        'ui:widget': 'multiselect',
                        'options': tool_names
                    }
                )
            )

        # Add user-configurable fields from config_schema
        for param_name, param_config in server_schema.get('properties', {}).items():
            field_type, field_info = _create_pydantic_field(param_name, param_config)
            field_definitions[param_name] = (field_type, field_info)

        saved_login_metadata = {}
        if supports_saved_login(config):
            field_definitions['mcp_login_configuration'] = saved_login_field()
            # The form compares the login with the server and fills the URL into a new one
            saved_login_metadata['mcp_server_url'] = config['url']
        elif config.get('refresh_supported', True) is False:
            saved_login_metadata['refresh_supported'] = False

        # Determine categories based on server type
        # Use 'mcp' as the UI category for visibility in toolkits page
        # Keep MCP-specific info in extra_categories for search/filtering
        if server_type == 'stdio':
            categories = ['mcp']
            extra_categories = ['local', 'subprocess', config.get('runtime', 'npm')]
        else:
            categories = ['mcp']
            extra_categories = ['remote', 'http', 'sse']

        # Create the Pydantic model for this MCP server
        model = create_model(
            f'mcp_{server_name}',
            **field_definitions,
            __config__=ConfigDict(
                json_schema_extra={
                    'metadata': {
                        'label': display_name,
                        'icon_url': config.get('icon_url'),
                        'categories': categories,
                        'extra_categories': extra_categories,
                        'group': config.get('group') or 'Other',
                        'description': description,
                        # Section for configuration registration (toolkits page)
                        'section': 'toolkits',
                        # Custom metadata for MCP config
                        'mcp_server_type': server_type,
                        'mcp_server_name': server_name,
                        **saved_login_metadata,
                        'stateful': config.get('stateful', False),
                        # Tool discovery results - enables UI to show available tools
                        'tools': discovered_tools,
                        'tools_discovery_status': tools_discovery_status,
                        # Custom button label for tool discovery
                        'check_connection_label': 'Load Tools',
                    }
                }
            )
        )

        # Attach check_connection method for tool discovery
        if server_type == 'http':
            model.check_connection = staticmethod(_create_check_connection_for_http(server_name, config))
        elif server_type == 'stdio':
            model.check_connection = staticmethod(_create_check_connection_for_stdio(server_name, config))

        with _mcp_config_cache_lock:
            if _server_configs and _server_configs.get(server_name) == config:
                _mcp_config_schema_cache[server_name] = (deepcopy(config), model)
        schemas.append(model)

    return schemas


def _create_pydantic_field(param_name: str, param_config: Dict[str, Any]) -> tuple:
    """Create a Pydantic field definition from config schema parameter."""
    from pydantic import SecretStr

    param_type = param_config.get('type', 'string')
    is_required = param_config.get('required', False)
    is_secret = param_config.get('secret', False)
    default_value = param_config.get('default')
    description = param_config.get('description', '')

    # Map config types to Python types
    if param_type == 'string':
        if is_secret:
            python_type = SecretStr
        else:
            python_type = str
    elif param_type == 'integer':
        python_type = int
    elif param_type == 'number':
        python_type = float
    elif param_type == 'boolean':
        python_type = bool
    elif param_type == 'array':
        item_type = param_config.get('items', {}).get('type', 'string')
        if item_type == 'string':
            python_type = List[str]
        elif item_type == 'integer':
            python_type = List[int]
        else:
            python_type = List[Any]
    else:
        python_type = str

    # Make optional if not required
    if not is_required:
        python_type = Optional[python_type]

    # Build field kwargs
    field_kwargs = {
        'description': description,
    }

    if default_value is not None:
        field_kwargs['default'] = default_value
    elif not is_required:
        field_kwargs['default'] = None

    # Add extra schema info
    json_schema_extra = {}
    if is_secret:
        json_schema_extra['secret'] = True
        json_schema_extra['format'] = 'password'
    if param_config.get('tooltip'):
        json_schema_extra['tooltip'] = param_config['tooltip']
    if param_config.get('example'):
        json_schema_extra['example'] = param_config['example']

    if json_schema_extra:
        field_kwargs['json_schema_extra'] = json_schema_extra

    return python_type, Field(**field_kwargs)


# Backward compatibility aliases
McpStdioToolkit = McpConfigToolkit
get_mcp_stdio_toolkit_schemas = get_mcp_config_toolkit_schemas
