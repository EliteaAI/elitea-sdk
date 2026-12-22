import json
from uuid import uuid4

from ..langchain.constants import ELITEA_RS, PRINTER_NODE_RS
from ..langchain.utils import add_answer_note
from ..models.agent_response import AgentResponse
from ..utils.constants import DISCOVERY_CALL_META
from ..utils.utils import clean_string
from ..tool_outcome import RUN_FAILURE_NOTICE_KEY, run_failure_message
from ..tool_result_bounds import bound_and_record, toolkit_type_of
from .function import PIPELINE_BLOCKED_KEY
from langchain_core.tools import BaseTool, ToolException
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from typing import Any, Type, Optional
from pydantic import create_model, model_validator, BaseModel
from pydantic.fields import FieldInfo
from logging import getLogger

logger = getLogger(__name__)

applicationToolSchema = create_model(
    "applicatrionSchema", 
    task = (str, FieldInfo(description="Task for Application. Include all context needed by the application.")), 
    chat_history = (Optional[list[BaseMessage]], FieldInfo(description="Deprecated and ignored. Put all application context in task.", default=[]))
)


def _coerce_task_to_str(input: Any) -> Any:
    """Serialize a non-string ``task`` so it passes the ``task: str`` schema.

    An Agent node's Task field can be mapped to a pipeline variable of any type
    (#7241); a list/dict reaches the tool as-is and fails pydantic validation.
    """
    if not isinstance(input, dict):
        return input
    task = input.get('task')
    if task is None or isinstance(task, str):
        return input
    if isinstance(task, (list, dict)) and not task:
        # Empty container == unset task: fall through to formulate_query's
        # "Task is required" error, same as an empty string variable.
        return {**input, 'task': ''}
    try:
        serialized = json.dumps(task, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        serialized = str(task)
    return {**input, 'task': serialized}


def formulate_query(kwargs, is_subgraph=False):
    """
    Formulate input for nested application invocation.

    Only passes user-defined business variables to child agent.
    Filters out internal/metadata keys that are specific to parent's execution context.
    """
    user_task = kwargs.get('task')
    if not user_task:
        raise ToolException("Task is required to invoke the application. "
                            "Check the provided input (some errors may happen on previous steps).")
    result = {"input": [HumanMessage(content=user_task)] if not is_subgraph else user_task}

    # Internal/metadata keys that should NOT be passed to child agent:
    # - task, chat_history: handled separately
    # - messages, input, output: graph I/O keys
    # - context_info: parent's summarization metadata
    # - state_types: parent's state schema definition
    # - hitl_decisions, hitl_interrupt: parent's HITL state
    # - thread_id, execution_finished: parent's execution state
    # - ELITEA_RS, PRINTER_NODE_RS: internal output keys
    # - tool_outcomes, last_tool_outcome: parent's own tool result (#6171) — otherwise
    #   the child starts life with a stale outcome that predates anything it has run.
    excluded_keys = {
        "task", "chat_history",
        "messages", "input", "output",
        "context_info", "state_types",
        "hitl_decisions", "hitl_interrupt",
        "thread_id", "execution_finished",
        "tool_outcomes", "last_tool_outcome",
        ELITEA_RS, PRINTER_NODE_RS,
    }

    for key, value in kwargs.items():
        if key not in excluded_keys:
            result[key] = value
    return result


def extract_application_response_output(response: Any) -> str:
    """Extract a usable final output string from a nested application response."""

    def normalize_content(content: Any) -> str:
        if content is None:
            return ''

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            text_parts = []
            has_only_tool_blocks = True

            for block in content:
                if isinstance(block, dict):
                    block_type = block.get('type')
                    if block_type == 'text':
                        text_parts.append(block.get('text', ''))
                        has_only_tool_blocks = False
                    elif 'text' in block and 'type' not in block:
                        text_parts.append(block.get('text', ''))
                        has_only_tool_blocks = False
                    elif block_type in ('tool_use', 'tool_result', 'thinking', 'reasoning'):
                        continue
                    else:
                        text_parts.append(json.dumps(block, ensure_ascii=False))
                        has_only_tool_blocks = False
                elif isinstance(block, str):
                    text_parts.append(block)
                    has_only_tool_blocks = False
                else:
                    text_parts.append(str(block))
                    has_only_tool_blocks = False

            if has_only_tool_blocks and not text_parts:
                return ''
            return '\n\n'.join(text_parts)

        if isinstance(content, dict):
            return json.dumps(content, ensure_ascii=False)

        return str(content)

    if isinstance(response, BaseMessage):
        return normalize_content(response.content)

    if isinstance(response, str):
        return normalize_content(response)

    if not isinstance(response, dict):
        return normalize_content(response)

    for key in ('output',):  # only 'output' is unambiguously "this node's result"
        normalized = normalize_content(response.get(key))
        if normalized.strip():
            return normalized

    # Prefer last AI message from messages over state variables like elitea_response
    messages = response.get('messages') or []
    for message in reversed(messages):
        if isinstance(message, BaseMessage):
            if isinstance(message, HumanMessage):
                continue
            normalized = normalize_content(message.content)
            if normalized.strip():
                return normalized
        elif isinstance(message, dict):
            role = str(message.get('role') or '').lower()
            if role in ('user', 'human'):
                continue
            normalized = normalize_content(message.get('content'))
            if normalized.strip():
                return normalized

    # Only fall back to elitea_response / PRINTER_NODE_RS if messages had nothing useful
    for key in (ELITEA_RS, PRINTER_NODE_RS):
        normalized = normalize_content(response.get(key))
        if normalized.strip():
            return normalized

    return ''


def _raise_if_model_error(response: Any) -> None:
    """Raise RuntimeError if the final message of the current run is a tagged LLM error.

    LLMNode.invoke() catches provider exceptions (e.g. AuthenticationError 401) and converts
    them to AIMessage(content="Error: ...") tagged with response_metadata['run_failure_notice']=True
    and 'llm_node_exception_type', so that Application._run() can detect and re-raise them. A
    tagged message without an exception type is another failure notice (a blocked tool, a step
    limit) and does not raise here.

    The scan stops at the first HumanMessage encountered while walking backwards — that message
    is the input boundary of the current run. This prevents two false-raise scenarios:
    - A tagged error from a prior turn that the agent already recovered from (the child's
      checkpoint history grows across calls when thread_id is fixed).
    - A child pipeline whose current run produced no AI/Tool message (result is in `output` or
      state); walking past the current run's HumanMessage into the previous run's tagged error
      would raise incorrectly.
    """
    if not isinstance(response, dict):
        return
    for _msg in reversed(response.get('messages', [])):
        if isinstance(_msg, HumanMessage):
            return  # reached this run's input boundary; nothing from this run is a tagged error
        if isinstance(_msg, BaseMessage):
            _meta = getattr(_msg, 'response_metadata', None) or {}
            _exc_type = _meta.get('llm_node_exception_type')
            if _meta.get(RUN_FAILURE_NOTICE_KEY) and _exc_type:
                raise RuntimeError(
                    f"Nested agent LLM failed ({_exc_type}): {_msg.content}"
                )
            return  # final non-Human message is clean; no error


def _child_failed(response: Any) -> bool:
    """True when a nested agent or pipeline run ended in a failure the SDK reported.

    A failure is a blocked pipeline, a reached step limit, or a last message of this run that
    carries the failure tag. The scan stops at the first HumanMessage (the input boundary of
    the current run), so a tag from an earlier turn of the same thread does not count.
    """
    if not isinstance(response, dict):
        return False
    if response.get(PIPELINE_BLOCKED_KEY) or response.get('tool_execution_limit_reached'):
        return True
    for _msg in reversed(response.get('messages') or []):
        if isinstance(_msg, HumanMessage):
            return False
        meta = _msg.get('response_metadata') if isinstance(_msg, dict) else getattr(_msg, 'response_metadata', None)
        return bool((meta or {}).get(RUN_FAILURE_NOTICE_KEY))
    return False


class Application(BaseTool):
    name: str
    description: str
    application: Any = None
    # Ancestors on the load path; restored while building the child so the cycle guard still applies
    load_path: frozenset = frozenset()
    args_schema: Type[BaseModel] = applicationToolSchema
    return_type: str = "str"
    client: Any
    args_runnable: dict = {}
    metadata: dict = {}
    is_subgraph: Optional[bool] = False
    variable_defaults: dict = {}  # Default values for agent variables (from version_details)
    # A discovered agent runs under the name run_agent and names repeat, so its child checkpoints key on its reference
    thread_key: Optional[str] = None
    # Resume replays the call the model made, so interrupts carry that call's own arguments
    outer_call_args: Optional[dict] = None
    # Added to the answer the calling model reads, not to the one the chat shows
    answer_note: str = ''

    @model_validator(mode='before')
    @classmethod
    def preserve_original_name(cls, data: Any) -> Any:
        """Preserve the original name in metadata before cleaning."""
        if isinstance(data, dict):
            original_name = data.get('name')
            if original_name:
                # Initialize metadata if not present
                if data.get('metadata') is None:
                    data['metadata'] = {}
                # Store original name before cleaning
                data['metadata']['original_name'] = original_name
                # Clean the name
                data['name'] = clean_string(original_name)
        return data

    def invoke(self, input: Any, config: Optional[dict] = None, **kwargs: Any) -> Any:
        """Override default invoke to preserve all fields, not just args_schema"""
        # Handle ToolCall format: {"name": ..., "args": {...}, "id": ..., "type": "tool_call"}
        # LangGraph's ToolNode passes the full ToolCall dict directly; BaseTool.invoke() normally
        # extracts input["args"] via _prep_run_args, but our override bypasses that logic.
        #
        # LangGraph's ToolNode (newer versions) requires tools to return ToolMessage or Command —
        # not a plain str. When called via ToolNode (type=="tool_call"), capture the tool_call_id
        # so we can wrap the result in a ToolMessage before returning.
        tool_call_id = None
        if isinstance(input, dict) and input.get("type") == "tool_call":
            tool_call_id = input.get("id")
            input = input["args"]
        # Repair a provider-supplied null id (#5750): `was_tool_call_format` keeps
        # the "were we invoked via ToolCall-dict format at all" sentinel below
        # decoupled from whether the id value itself is usable, so a synthesized
        # id never has to look like "no ToolCall format was used".
        was_tool_call_format = tool_call_id is not None
        if was_tool_call_format and not tool_call_id:
            tool_call_id = f"synth_{uuid4().hex[:24]}"
        input = _coerce_task_to_str(input)
        schema_values = self.args_schema(**input).model_dump() if self.args_schema else {}
        extras = {k: v for k, v in input.items() if k not in schema_values and k != 'chat_history'}
        all_kwargs = {**kwargs, **extras, **schema_values}
        logger.debug(f"[APP_INVOKE] Input keys: {list(input.keys()) if isinstance(input, dict) else 'not a dict'}")
        logger.debug(f"[APP_INVOKE] Schema values: {schema_values}")
        logger.debug(f"[APP_INVOKE] Extras: {extras}")
        logger.debug(f"[APP_INVOKE] All kwargs keys: {list(all_kwargs.keys())}")
        if config is None:
            config = {}

        # IMPORTANT: Pass extras through config's configurable dict.
        # BaseTool._parse_input() validates against args_schema and strips any keys
        # not defined in the schema. Extra variables (like pipeline state variables)
        # get lost before reaching _run() unless preserved here. chat_history is a
        # deprecated reserved input and is intentionally not treated as an extra.
        # By storing them in config['configurable']['_application_extras'], they survive
        # the BaseTool pipeline and can be retrieved in _run().
        if extras:
            config = dict(config)
            config['configurable'] = dict(config.get('configurable') or {})
            config['configurable']['_application_extras'] = extras
            logger.debug(f"[APP_INVOKE] Stored extras in config: {list(extras.keys())}")

        # Inject tool metadata into config so it's passed to callbacks.
        # IMPORTANT: copy config and its metadata dict before injecting to avoid mutating
        # the caller's LangGraph run config. LangGraph builds per-tool configs via shallow
        # copies (patch_config/merge_configs), so config['metadata'] is often the same
        # dict object across sequential tool invocations in the same batch. In-place
        # mutation bleeds one tool's metadata into the next tool's on_tool_start event,
        # causing wrong parent_agent_name / agent_type on chips when the parent agent has
        # both agent-type and pipeline-type toolkits.
        if self.metadata:
            config = dict(config)
            config['metadata'] = dict(config.get('metadata') or {})
            # Merge tool metadata into config metadata (config values take precedence)
            for key, value in self.metadata.items():
                if key not in config['metadata']:
                    config['metadata'][key] = value

        # Per-invocation discriminator (#5386). The parent tool_call_id uniquely
        # identifies THIS sub-agent invocation. Two sequential (or parallel) calls
        # to the SAME sub-agent share a display name — and, on the in-process path,
        # the same derived thread_id — so the UI cannot otherwise tell the
        # invocations apart and merges their activity into a single accordion
        # ("only the last executed is shown"). Stamping the call id into config
        # metadata propagates it onto BOTH the wrapper tool event (this config's
        # metadata, read by on_tool_start/end) AND the child's inner llm/tool
        # events (via _run → nested_metadata, seeded from this same metadata dict),
        # giving every event of one invocation a shared per-invocation key. We
        # OVERRIDE rather than setdefault so a nested grandchild stamps its OWN
        # call id (the inherited parent value must not win at the deeper level).
        if was_tool_call_format:
            config = dict(config)
            config['metadata'] = dict(config.get('metadata') or {})
            config['metadata']['parent_agent_call_id'] = tool_call_id

        # super().invoke() → BaseTool.run() fires on_tool_start/on_tool_end callbacks
        # (agent_tool_start chip event) and passes config to _run() via the RunnableConfig
        # type annotation on _run's `config` parameter.
        # NOTE: since we already unwrapped the ToolCall above, BaseTool sees a plain dict
        # input (no tool_call_id in _prep_run_args), so we must wrap the result ourselves.
        result = super().invoke(all_kwargs, config=config)

        # Parallel fan-out: a deferred-interrupt sentinel must pass through
        # UNCOLLAPSED so the LLMNode can aggregate it into one parent interrupt.
        # Collapsing it (below) would stringify the sentinel into a ToolMessage
        # and the pause would be silently lost.
        if isinstance(result, dict) and result.get('__hitl_deferred__'):
            return result

        # When invoked from LangGraph's ToolNode, wrap plain str/dict results in a ToolMessage.
        # ToolNode (langgraph >= 0.3) rejects any return type that is not ToolMessage or Command,
        # raising: TypeError: Tool <name> returned unexpected type: <class 'str'>
        if was_tool_call_format:
            if isinstance(result, ToolMessage):
                # Already a ToolMessage (e.g. is_subgraph path); ensure tool_call_id is set
                if not result.tool_call_id:
                    result.tool_call_id = tool_call_id
                return result
            # Convert str / dict / other to ToolMessage content
            # For LLM agent calls, we only need the message content, not state variables
            if isinstance(result, str):
                content = result
            elif isinstance(result, dict):
                # Extract message content from our result dict format
                # _run() returns {"messages": [{"role": "assistant", "content": "..."}], ...}
                messages = result.get("messages", [])
                if messages and isinstance(messages[0], dict):
                    content = messages[0].get("content", "")
                elif result.get("output"):
                    content = result.get("output")
                else:
                    content = str(result)
            else:
                content = str(result)
            # Sub-agent calls skip the middleware wrapper, so this is their only bound.
            content = bound_and_record(content, self.name, toolkit_type_of(self))
            return ToolMessage(
                content=add_answer_note(content, self.answer_note),
                name=self.name,
                tool_call_id=tool_call_id,
            )

        return result

    def _build_child(self, runnable_args: dict, application_variables: dict):
        from langgraph.errors import GraphBubbleUp
        from ..credential_slots import GovernedCredentialError
        from ..exceptions import InputGuardrailBlocked, budget_exceeded_from
        from ..toolkits.tools import _APP_LOAD_STACK, _NESTED_AGENT_BUILD
        from ..utils.mcp_oauth import McpAuthorizationRequired
        stack_token = _APP_LOAD_STACK.set(self.load_path)
        nested_token = _NESTED_AGENT_BUILD.set(True)
        try:
            return self.client.application(**runnable_args, application_variables=application_variables)
        except GovernedCredentialError as refused:
            # Same contract as a load-time refusal (#7229): name the innermost sub-agent refused
            if refused.subagent:
                raise
            raise GovernedCredentialError(refused.reason_code, self._display_name()) from refused
        except (McpAuthorizationRequired, GraphBubbleUp, InputGuardrailBlocked):
            raise
        except Exception as exc:
            if budget_exceeded_from(exc) is not None:
                raise
            logger.error("Sub-agent '%s' could not be loaded: %s", self._display_name(), exc)
            raise ToolException(f"Sub-agent '{self._display_name()}' could not be loaded: {exc}") from exc
        finally:
            _NESTED_AGENT_BUILD.reset(nested_token)
            _APP_LOAD_STACK.reset(stack_token)

    def _display_name(self) -> str:
        return (self.metadata or {}).get('original_name') or self.name

    @property
    def child_key(self) -> str:
        """What the child's checkpoints are keyed by under the parent's thread."""
        return self.thread_key or self.name

    def _interrupted_call_args(self, kwargs: dict) -> dict:
        """The arguments resume replays: the model's own call when it differs from this tool's input."""
        return self.outer_call_args or {'task': kwargs.get('task', '')}

    def _run(self, *args, config: RunnableConfig = None, **kwargs):
        # `config` is injected by BaseTool.run() because of the RunnableConfig type annotation
        # (via _get_runnable_config_param). It carries the parent's metadata (toolkit_name,
        # agent_type, etc.) that we need to build nested_config, but NOT callbacks/checkpoints
        # — those are already stripped by BaseTool.run() (it passes child_config to _run, not
        # the full parent config) which prevents double-firing and checkpoint corruption.
        logger.debug(f"[APP_RUN] kwargs received: {list(kwargs.keys())}")
        logger.debug(f"[APP_RUN] kwargs values: {kwargs}")
        invoke_config = config
        # Also consume legacy _invoke_config kwarg in case called directly in tests.
        invoke_config = kwargs.pop('_invoke_config', invoke_config)

        # Retrieve extras that were passed through config from invoke().
        # BaseTool._parse_input() strips keys not in args_schema, so extras (like pipeline
        # state variables) are stored in config['configurable']['_application_extras'].
        extras_from_invoke = {}
        if invoke_config and invoke_config.get('configurable'):
            extras_from_invoke = invoke_config['configurable'].pop('_application_extras', {})
            logger.debug(f"[APP_RUN] Retrieved extras from config: {list(extras_from_invoke.keys())}")
        # Merge extras into kwargs (extras take precedence as they come from the actual input)
        for k, v in extras_from_invoke.items():
            if k not in kwargs:
                kwargs[k] = v
                logger.debug(f"[APP_RUN] Added extra '{k}' to kwargs")

        # Parallel fan-out signalling, injected by LLMNode.__perform_tool_calling
        # when 2+ Application calls share one assistant turn. These pertain to
        # THIS invocation only; pop them so they never propagate into the child
        # config (the grandchild must not run in deferred mode itself).
        #   __hitl_deferred_mode__  : if True, a child HITL pause is RETURNED as a
        #                             sentinel instead of calling interrupt() here
        #                             (interrupt() inside an executor thread would be
        #                             captured by asyncio.gather and break the pause).
        #   __hitl_parallel_call_id__: this tool_call's id — suffixes the child
        #                             thread_id so same-name parallel siblings don't
        #                             collide, and tags the deferred sentinel.
        #   __hitl_parallel_resume__ : on resume, the {action, value} decision for
        #                             this child — triggers a checkpoint resume invoke
        #                             instead of a fresh invoke.
        _hitl_deferred_mode = False
        _hitl_parallel_call_id = None
        _hitl_parallel_resume = None
        _live_mcp_tokens = None
        if invoke_config and invoke_config.get('configurable'):
            _hitl_deferred_mode = invoke_config['configurable'].pop('__hitl_deferred_mode__', False)
            _hitl_parallel_call_id = invoke_config['configurable'].pop('__hitl_parallel_call_id__', None)
            _hitl_parallel_resume = invoke_config['configurable'].pop('__hitl_parallel_resume__', None)
            _live_mcp_tokens = invoke_config['configurable'].pop(
                '__live_mcp_tokens__', None,
            )

        # A tool instance is shared by every invocation of the same bound
        # Application.  Keep the invocation-specific runnable local: assigning it
        # back to ``self.application`` lets concurrent sibling calls overwrite one
        # another between construction and invoke/update_state.
        application_runnable = self.application
        if self.client and self.args_runnable:
            # Recreate new LanggraphAgentRunnable in order to reflect the current input_mapping (it can be dynamic for pipelines).
            # Actually, for pipelines agent toolkits LanggraphAgentRunnable is created (for LLMNode) before pipeline's schema parsing.

            # Merge variable defaults with passed kwargs
            # Defaults are applied first, then overridden by explicitly passed values
            # This ensures variables always have a value (either default or passed)
            merged_vars = dict(self.variable_defaults)  # Start with defaults
            for k, v in kwargs.items():
                if k == 'chat_history':
                    continue
                # Only override if value is not None (allow explicit override with actual values)
                if v is not None:
                    merged_vars[k] = v
                elif k not in merged_vars:
                    # Keep None values only if no default exists
                    merged_vars[k] = v

            # Build application_variables from merged values
            application_variables = {k: {"name": k, "value": v} for k, v in merged_vars.items()}
            logger.debug(f"[APP_RUN] Variable defaults: {self.variable_defaults}")
            logger.debug(f"[APP_RUN] Merged variables: {list(merged_vars.keys())}")

            # The rebuilt child is a standalone root graph. It must therefore
            # be a LangGraphAgentRunnable rather than a CompiledStateGraph
            # (checkpointer=True), which langgraph rejects as a root. (#5046)
            #
            # Also pin the intentional hybrid dispatch boundary (#5778): the
            # outer graph may durably park + dispatch this Application, while
            # the rebuilt child's own fan-out stays in-process. Keep this
            # override at the call boundary so widening args_runnable in the
            # future cannot accidentally enable unsupported recursive parking.
            runnable_args = {
                **self.args_runnable,
                'is_subgraph': False,
                'child_dispatcher': None,
                'independent_parallel_hitl': bool(
                    ((invoke_config or {}).get('configurable') or {}).get(
                        '__independent_parallel_hitl__', True,
                    )
                ),
                'parallel_hitl_max_concurrency': int(
                    ((invoke_config or {}).get('configurable') or {}).get(
                        '__parallel_hitl_max_concurrency__', 8,
                    )
                ),
            }
            if _live_mcp_tokens is not None:
                # The live parallel-HITL supervisor received OAuth tokens after
                # this shared Application tool was created. Override only this
                # child rebuild; mutating self.args_runnable would leak one
                # sibling's invocation state into concurrent calls.
                runnable_args['mcp_tokens'] = _live_mcp_tokens
            application_runnable = self._build_child(runnable_args, application_variables)
        if application_runnable is None:
            raise ToolException(f"Sub-agent '{self.name}' has no runnable configuration")
        # Capture parent's pending intermediate messages BEFORE invoking the
        # child application. The child runs in the same thread/asyncio context
        # and its own __perform_tool_calling overwrites the shared
        # ``_PENDING_TOOL_MESSAGES`` ContextVar (llm.py:2111 resets it to []).
        # If the child triggers a HITL bubble-up, we need the parent's pending
        # — captured here — to merge into ``child_hitl_for_parent`` so the
        # parent's resume restores the parent's preceding tool calls/results
        # (e.g. the first subagent's call + result when the SECOND sequential
        # subagent triggers the interrupt).
        _parent_pending_serialized: list[dict] = []
        try:
            from langchain_core.messages import message_to_dict
            from .llm import _PENDING_TOOL_MESSAGES
            for _m in _PENDING_TOOL_MESSAGES.get([]):
                try:
                    _parent_pending_serialized.append(message_to_dict(_m))
                except Exception:
                    pass
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "[APP_RUN] Failed to capture parent pending messages: %s", exc,
            )

        # Forward checkpoint-bearing config to the nested application so child
        # applications participate in the same durable execution tree.
        # Keep callbacks and other non-essential runtime baggage stripped to
        # avoid duplicate events and accidental parent-side config leakage.
        _parent_name = self.metadata.get('original_name') or self.metadata.get('display_name')
        nested_metadata = dict(invoke_config['metadata']) if invoke_config and invoke_config.get('metadata') else {}
        # ``sibling_ordinal`` describes THIS wrapper invocation. Consume it into
        # the ancestry entry below instead of forwarding the generic key into the
        # child graph, where a later sequential Application hop could inherit it
        # and be mislabeled as another parallel sibling.
        _sibling_ordinal = nested_metadata.pop('sibling_ordinal', None)
        for wrapper_only_key in DISCOVERY_CALL_META:
            nested_metadata.pop(wrapper_only_key, None)
        _current_call_id = (
            _hitl_parallel_call_id
            or nested_metadata.get('parent_agent_call_id')
        )
        if _parent_name:
            # `parent_agent_name` is a single overwrite — it always reflects
            # the IMMEDIATE parent only, which is enough for depth-1 UI
            # labelling but loses the chain at depth-2+ (#5778: a grandchild
            # only ever sees its own direct container's name, not the root's).
            # Keep it unchanged for backward compat, and ADD a running
            # `parent_agent_path` list (inherited + this level appended) so
            # deeper consumers (ancestry-aware UI, resume routing) can walk
            # the full chain without reconstructing it from checkpoints.
            nested_metadata['parent_agent_name'] = _parent_name
            _inherited_path = list(
                (invoke_config or {}).get('metadata', {}).get('parent_agent_path', [])
            )
            _path_entry = {
                'name': _parent_name,
                'call_id': _current_call_id,
            }
            if _sibling_ordinal is not None:
                _path_entry['sibling_ordinal'] = _sibling_ordinal
            _inherited_path.append(_path_entry)
            nested_metadata['parent_agent_path'] = _inherited_path
        nested_config = {}
        child_configurable = dict((invoke_config or {}).get('configurable') or {})
        child_configurable.pop('selected_tools', None)
        child_configurable.pop('selected_toolkits', None)
        # A sub-agent uses the skills of its own version. It never inherits the
        # skills of whichever agent called it.
        child_configurable['attached_skills'] = (
            (self.args_runnable.get('version_details') or {}).get('attached_skills') or []
        )
        child_configurable['project_skills'] = (
            (self.args_runnable.get('version_details') or {}).get('project_skills') or []
        )
        child_configurable.pop('project_skill_summary', None)
        child_configurable.pop('project_capabilities', None)
        child_configurable.pop('capability_fetcher', None)
        child_configurable.pop('capability_ranker', None)
        child_configurable['invoked_skills'] = []
        if self.client and self.args_runnable:
            # Standalone child runs as a root graph with its own checkpointer.
            # Strip ALL parent pregel internals so the child doesn't inherit
            # the parent's checkpoint tree, scratchpad, or task tracking.
            _pregel_keys = [k for k in child_configurable
                            if k.startswith('__pregel_') or k in (
                                'checkpoint_id', 'checkpoint_ns', 'checkpoint_map',
                            )]
            for k in _pregel_keys:
                child_configurable.pop(k, None)
        parent_thread_id = child_configurable.get('thread_id')
        if parent_thread_id and self.name:
            # Two parallel calls to the SAME sub-agent in one turn would
            # collide on f"{parent}:{name}". On the parallel fan-out path
            # the call id is injected, so suffix with it to isolate the
            # siblings' checkpoints. Sequential/single path is unchanged.
            if _hitl_parallel_call_id:
                child_configurable['thread_id'] = (
                    f"{parent_thread_id}:{self.child_key}:{_hitl_parallel_call_id}"
                )
            else:
                child_configurable['thread_id'] = f"{parent_thread_id}:{self.child_key}"
        nested_config['configurable'] = child_configurable
        if nested_metadata:
            nested_config['metadata'] = nested_metadata
        if _hitl_parallel_resume is not None:
            # Parallel fan-out resume: this child paused earlier (a deferred
            # sentinel was returned). Resume it directly from its checkpoint with
            # the user's decision instead of starting a fresh invocation. The
            # derived thread_id matches the deferred run (same call id), so the
            # child's checkpointer holds the paused state.
            logger.info(
                "[APP_RUN] Resuming deferred child '%s' (parallel batch) with: %s",
                self.name, _hitl_parallel_resume,
            )
            _grandchild_decisions = _hitl_parallel_resume.get('decisions')
            if _grandchild_decisions:
                # #5778 depth-3: this child is ITSELF a container whose own
                # pause was a nested `parallel_sensitive_tools` aggregate (its
                # leaves paused underneath it, see llm.py's
                # grandchild_decisions_by_via_id grouping). It must be resumed
                # with the LIST of per-leaf decisions, not a single
                # action/value pair, so its OWN graph re-enters the
                # `guardrail_type == 'parallel_sensitive_tools'` resume branch
                # and routes each decision to the correct leaf.
                #
                # Channel choice: pass `hitl_decisions` (list) in the invoke
                # payload rather than inventing a new config key. This reuses
                # already-proven machinery in langraph_agent.py:
                #   `_is_hitl_resume` recognizes a non-empty `hitl_decisions`
                #   list (treats it as a resume trigger) and
                #   `_extract_hitl_resume` copies `input_data['hitl_decisions']`
                #   straight into `resume['hitl_decisions']`, which then feeds
                #   the existing `guardrail_type == 'parallel_sensitive_tools'`
                #   resume branch (same one exercised by the working 1-level
                #   parallel HITL tests) — no new resume channel needed.
                response = application_runnable.invoke(
                    {
                        "hitl_resume": True,
                        "hitl_decisions": list(_grandchild_decisions),
                    },
                    config=nested_config,
                )
            elif _hitl_parallel_resume.get('interrupt_id'):
                # Preserve the checkpoint-owned leaf interrupt identity across
                # the Application boundary. A scalar action has no identity and
                # could otherwise be consumed by whichever guardrail currently
                # occupies this child thread after a stale/concurrent resume.
                response = application_runnable.invoke(
                    {
                        "hitl_resume": True,
                        "hitl_decisions": [{
                            "interrupt_id": _hitl_parallel_resume['interrupt_id'],
                            "action": _hitl_parallel_resume.get("action", "approve"),
                            "value": _hitl_parallel_resume.get("value", ""),
                        }],
                    },
                    config=nested_config,
                )
            elif _hitl_parallel_resume.get('guardrail_type') == 'mcp_auth':
                response = application_runnable.invoke(
                    {
                        "mcp_auth_resume": True,
                        "mcp_auth_action": _hitl_parallel_resume.get(
                            "action", "skip",
                        ),
                    },
                    config=nested_config,
                )
            else:
                response = application_runnable.invoke(
                    {
                        "hitl_resume": True,
                        "hitl_action": _hitl_parallel_resume.get("action", "approve"),
                        "hitl_value": _hitl_parallel_resume.get("value", ""),
                    },
                    config=nested_config,
                )
        else:
            try:
                response = application_runnable.invoke(
                    formulate_query(kwargs, is_subgraph=self.is_subgraph),
                    config=nested_config,
                )
            except Exception as gb:
                # GraphInterrupt propagation path (typically is_subgraph=True child,
                # or any child whose interrupt() raises directly without being
                # absorbed by an inner pregel). The exception's payload is already
                # in flight to the parent's pregel; mutate its value dict in place
                # so the parent's checkpoint records (a) parent tool identity and
                # (b) the PARENT's intermediate messages — without those, on resume
                # the parent's LLM history is restored from the child's view (or
                # nothing) and the parent re-plans from scratch, re-invoking
                # earlier sequential subagents.
                from langgraph.errors import GraphBubbleUp, GraphInterrupt
                if not isinstance(gb, GraphBubbleUp):
                    raise
                deferred_interrupts = []
                if isinstance(gb, GraphInterrupt) and gb.args:
                    for interrupts in gb.args:
                        if not isinstance(interrupts, (tuple, list)):
                            continue
                        for it in interrupts:
                            value = getattr(it, 'value', None)
                            if not isinstance(value, dict):
                                continue
                            if value.get('guardrail_type') not in {
                                'sensitive_tool', 'mcp_auth',
                            }:
                                continue
                            value.setdefault('_parent_tool_name', self.name)
                            value.setdefault('_parent_tool_args', self._interrupted_call_args(kwargs))
                            if _current_call_id:
                                value.setdefault('_parent_tool_call_id', _current_call_id)
                            if nested_metadata.get('parent_agent_path'):
                                value.setdefault(
                                    'parent_agent_path',
                                    list(nested_metadata['parent_agent_path']),
                                )
                            if nested_metadata.get('parent_agent_call_id'):
                                value.setdefault(
                                    'parent_agent_call_id',
                                    nested_metadata['parent_agent_call_id'],
                                )
                            child_thread_id = child_configurable.get('thread_id')
                            if child_thread_id:
                                value.setdefault('thread_id', child_thread_id)
                                value.setdefault('child_thread_id', child_thread_id)
                            checkpoint_ns = child_configurable.get('checkpoint_ns')
                            if checkpoint_ns:
                                value.setdefault('checkpoint_ns', checkpoint_ns)
                            # Always drop the CHILD's pending messages so they can
                            # never leak into the parent checkpoint and pollute the
                            # parent LLM's resume history; attach the parent's
                            # captured pending (if any) in their place.
                            value.pop('_pending_messages', None)
                            if _parent_pending_serialized:
                                value['_pending_messages'] = _parent_pending_serialized
                                logger.info(
                                    "[APP_RUN] Augmented bubbled HITL interrupt with %d "
                                    "parent intermediate messages (tool=%s)",
                                    len(_parent_pending_serialized), self.name,
                                )
                            deferred_interrupts.append(dict(value))
                if _hitl_deferred_mode and deferred_interrupts:
                    # A standalone child graph may propagate GraphInterrupt
                    # directly instead of returning a hitl_interrupt state.
                    # Parallel Application fan-out must convert both shapes to
                    # the same deferred sentinel; re-raising here lets the first
                    # paused sibling abort the gather and loses every other
                    # sibling's checkpoint/card.
                    child_hitl = deferred_interrupts[0]
                    logger.info(
                        "[APP_RUN] Deferring bubbled HITL interrupt for child "
                        "'%s' (parallel batch, tool=%s)",
                        self.name,
                        child_hitl.get('tool_name', ''),
                    )
                    return {
                        "__hitl_deferred__": True,
                        "hitl_interrupt": child_hitl,
                        "nested_config": nested_config,
                        "tool_call_id": _hitl_parallel_call_id,
                    }
                raise

        # HITL bubble-up (dict-bridge): when the child returns hitl_interrupt
        # in its state (e.g. subgraph mode or legacy path), propagate it to
        # the parent graph. On resume, interrupt() returns the user's decision.
        #
        # A single child can pause MULTIPLE times — e.g. it calls two distinct
        # sensitive tools in sequence. Each resume re-invokes the child, which
        # may surface a *new* hitl_interrupt for the next sensitive tool. Loop
        # until the child completes without pausing so every distinct approval
        # dialog is surfaced (the second interrupt was previously swallowed).
        # LangGraph replays the resume values positionally per node task, so
        # each interrupt() call resolves against its own scratchpad slot when
        # this tool re-executes on a later parent resume.
        while isinstance(response, dict) and response.get('hitl_interrupt'):
            child_hitl = response['hitl_interrupt']
            # LangGraphAgentRunnable intentionally returns a UI-shaped first
            # interrupt plus ``hitl_interrupts``. For a child whose real pause is
            # a parallel aggregate, that public projection loses the aggregate
            # guardrail and its checkpoint-only routing fields. Read the child's
            # own durable checkpoint and bubble the raw authoritative payload;
            # fall back to the response shape for legacy/mock runnables.
            if (
                hasattr(application_runnable, 'get_state')
                and hasattr(application_runnable, '_get_hitl_interrupt')
            ):
                try:
                    _child_state = application_runnable.get_state(nested_config)
                    _raw_child_hitl = application_runnable._get_hitl_interrupt(
                        _child_state,
                    )
                    if isinstance(_raw_child_hitl, dict):
                        child_hitl = _raw_child_hitl
                except Exception:  # pragma: no cover - legacy checkpointer seam
                    logger.warning(
                        "[APP_RUN] Failed to read raw HITL checkpoint for '%s'; "
                        "using returned interrupt projection",
                        self.name, exc_info=True,
                    )
            logger.info(
                "[APP_RUN] Child '%s' paused at HITL interrupt (tool=%s), bubbling to parent",
                self.name, child_hitl.get('tool_name', ''),
            )
            # Tag with parent tool identity so the parent's resume handler
            # builds _hitl_resume_context referencing THIS tool (Application),
            # not the child's leaf tool which doesn't exist in the parent graph.
            #
            # Replace the CHILD's _pending_messages (which describe the child's
            # internal state) with the PARENT's pending captured BEFORE the
            # child invocation — only the parent's pending is meaningful when
            # restored into the parent's LLM history on resume. The child
            # preserves its own pending in its own checkpoint for its own
            # resume cycle.
            child_hitl_for_parent = dict(child_hitl)
            # setdefault (not overwrite): matches the GraphInterrupt path above
            # (line ~475-476). #5778 — when `child_hitl` is itself a nested
            # `parallel_sensitive_tools` aggregate (a container-of-container
            # whose own leaves paused), it may already carry
            # `_parent_tool_name`/`_parent_tool_args` stamped by ITS OWN
            # `_run_parallel_application_calls`/dict-bridge cycle one level
            # down. Overwriting here would destroy that inner attribution;
            # setdefault only fills it in when absent (i.e. for a direct,
            # non-nested single-tool pause).
            child_hitl_for_parent.setdefault('_parent_tool_name', self.name)
            child_hitl_for_parent.setdefault(
                '_parent_tool_args', self._interrupted_call_args(kwargs)
            )
            if _current_call_id:
                child_hitl_for_parent.setdefault('_parent_tool_call_id', _current_call_id)
            if nested_metadata.get('parent_agent_path'):
                child_hitl_for_parent.setdefault(
                    'parent_agent_path', list(nested_metadata['parent_agent_path']),
                )
            if nested_metadata.get('parent_agent_call_id'):
                child_hitl_for_parent.setdefault(
                    'parent_agent_call_id', nested_metadata['parent_agent_call_id'],
                )
            child_thread_id = child_configurable.get('thread_id')
            if child_thread_id:
                child_hitl_for_parent.setdefault('thread_id', child_thread_id)
                child_hitl_for_parent.setdefault('child_thread_id', child_thread_id)
            checkpoint_ns = child_configurable.get('checkpoint_ns')
            if checkpoint_ns:
                child_hitl_for_parent.setdefault('checkpoint_ns', checkpoint_ns)
            # The dict(child_hitl) copy carries the CHILD's own _pending_messages.
            # Always drop them so they can't leak into the parent checkpoint;
            # only the parent's pending is meaningful when restored into the
            # parent's LLM history on resume.
            child_hitl_for_parent.pop('_pending_messages', None)
            if _parent_pending_serialized:
                child_hitl_for_parent['_pending_messages'] = _parent_pending_serialized
                logger.info(
                    "[APP_RUN] Captured %d parent intermediate messages for HITL bubble-up",
                    len(_parent_pending_serialized),
                )
            if _hitl_deferred_mode:
                # Parallel fan-out: do NOT call interrupt() here. This runs inside
                # an executor thread under asyncio.gather; a raised GraphInterrupt
                # would be captured as a plain exception and the pause would be
                # lost. Instead RETURN a sentinel so the LLMNode can aggregate all
                # paused siblings into ONE parent-level interrupt() call. On resume
                # the LLMNode re-invokes this child with __hitl_parallel_resume__.
                logger.info(
                    "[APP_RUN] Deferring HITL interrupt for child '%s' (parallel "
                    "batch, tool=%s)",
                    self.name, child_hitl.get('tool_name', ''),
                )
                return {
                    "__hitl_deferred__": True,
                    "hitl_interrupt": child_hitl_for_parent,
                    "nested_config": nested_config,
                    "tool_call_id": _hitl_parallel_call_id,
                }
            resume_value = interrupt(child_hitl_for_parent)
            # Defensive: a non-dict resume value (LangGraph version drift, test
            # harness, or malformed Command(resume=...) payload) would raise
            # AttributeError on .get() inside the parent pregel loop. Coerce
            # so the bubble-up path degrades to a default-approve instead.
            if not isinstance(resume_value, dict):
                logger.warning(
                    "[APP_RUN] Non-dict resume value for child '%s' (type=%s), "
                    "defaulting to approve",
                    self.name, type(resume_value).__name__,
                )
                resume_value = {}
            logger.info("[APP_RUN] Resuming child '%s' with: %s", self.name, resume_value)
            # #5778 depth-3: when THIS child's own pause was a parallel aggregate
            # (its leaves fanned out and paused), it bubbled a
            # `parallel_sensitive_tools` interrupt up. Its own resume branch then
            # needs the per-leaf `hitl_decisions` LIST — a scalar
            # hitl_action/hitl_value would resolve 0 decisions and the child
            # would re-fan-out and re-pause forever. Forward the decisions list
            # (the caller's resume carried it through _extract_hitl_resume) so
            # the child's `parallel_sensitive_tools` resume branch routes each
            # decision to the correct leaf. Fall back to the scalar shape for a
            # plain single-tool child pause.
            _resume_decisions = (
                resume_value.get("hitl_decisions")
                or resume_value.get("mcp_auth_decisions")
            )
            if isinstance(_resume_decisions, list) and _resume_decisions:
                _resume_payload = {
                    "hitl_resume": True,
                    "hitl_decisions": _resume_decisions,
                }
            elif child_hitl.get('guardrail_type') == 'mcp_auth':
                _resume_payload = {
                    "mcp_auth_resume": True,
                    "mcp_auth_action": resume_value.get("action", "skip"),
                }
            else:
                _resume_payload = {
                    "hitl_resume": True,
                    "hitl_action": resume_value.get("action", "approve"),
                    "hitl_value": resume_value.get("value", ""),
                }
            response = application_runnable.invoke(
                _resume_payload,
                config=nested_config,
            )

        # Detect swallowed LLM errors and re-raise so BaseTool.run() fires
        # on_tool_error and the UI Application chip shows an error state (#7041).
        _raise_if_model_error(response)

        normalized_output = extract_application_response_output(response)

        # Build standardized AgentResponse
        agent_response = AgentResponse(
            output=normalized_output,
            # The parent reads the tag, not the text, to tell a failed child from an answer
            messages=[
                run_failure_message(normalized_output) if _child_failed(response)
                else {"role": "assistant", "content": normalized_output}
            ],
            thread_id=response.get('thread_id') if isinstance(response, dict) else None,
            execution_finished=response.get('execution_finished', True) if isinstance(response, dict) else True,
        )

        # Propagate state variables from child response back to parent.
        # This allows FunctionTool to extract them based on output_variables,
        # enabling child pipeline state to flow back to parent pipeline.
        extra_state = {}
        if isinstance(response, dict):
            # Keys that are internal/output-related and should not be propagated as state
            excluded_keys = {'messages', 'output', 'input', 'chat_history', 'state_types',
                           'thread_id', 'execution_finished',
                           'hitl_decisions', 'hitl_interrupt',
                           # last_tool_outcome stays: the parent node reads it to learn that the child failed
                           'tool_outcomes',
                           ELITEA_RS, PRINTER_NODE_RS}
            for key, value in response.items():
                if key not in excluded_keys:
                    extra_state[key] = value
                    logger.debug(f"[APP_RUN] Propagating state variable '{key}' from child to parent")

        # Convert to dict with extra state variables
        result = {**agent_response.to_dict(), **extra_state}

        # Always return the full result dict with state variables.
        # The invoke() method will handle converting to string for LLM agent calls
        # (when tool_call_id is set), while FunctionTool calls (no tool_call_id)
        # will receive the full dict and can extract state variables.
        return result
    
