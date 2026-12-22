import json
import logging
import re
from typing import Union, Any, Optional, Annotated, get_type_hints, cast
from uuid import uuid4
from typing import Dict

import yaml
import ast
from langchain_core.callbacks import dispatch_custom_event
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage, RemoveMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, ToolException
from langgraph.channels.ephemeral_value import EphemeralValue
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph
from langgraph.graph import END, START
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.graph.state import CompiledStateGraph
from langgraph.managed.base import is_managed_value
from langgraph.prebuilt import InjectedStore
from langgraph.store.base import BaseStore
from langgraph.types import Command

from .constants import ELITEA_RS, PRINTER_NODE_RS, PRINTER, PRINTER_COMPLETED_STATE, DEAULT_AGENT_NAME
from .mixedAgentRenderes import convert_message_to_json
from .utils import (
    add_answer_note,
    args_match_normalized,
    create_state,
    propagate_the_input_mapping,
    remove_answer_note,
    safe_format,
)
from ..tool_outcome import ToolOutcome, ToolResultStatus, record_outcome, run_failure_message
from ..utils.constants import TOOLKIT_NAME_META
from ..tools.function import (
    FunctionTool, LAST_TOOL_OUTCOME_KEY, PIPELINE_BLOCKED_KEY, TOOL_OUTCOMES_KEY,
)
from ..tools.credential_consent import CONSENT_INTERRUPT_KEY, consent_answer
from ..tools.hitl import (
    HITLNode,
    HITL_INTERRUPT_ID_KEY,
    HITL_PRIVATE_ROUTING_KEYS,
    HITL_TOOL_CALL_ID_KEY,
    PendingHITLEntry,
)
from ..tools.indexer_tool import IndexerNode
from ..tools.llm import LLMNode, default_tool_execution_timeout
from ..tools.loop import LoopNode
from ..tools.loop_output import LoopToolNode
from ..tools.tool import ToolNode
from ..tools.lazy_tools import ToolRegistry
from ..tools.tool_binding import select_tools_for_binding
from ..utils.toolkit_identity import toolkit_names_match
from ..utils.evaluate import EvaluateTemplate
from ..utils.utils import clean_string
from ..tools.router import RouterNode
from ..exceptions import PipelineConfigurationError

from ...tools.utils.serialization import serialize_tool_result

logger = logging.getLogger(__name__)


_CONTENT_BLOCK_TYPES = {
    'text', 'thinking', 'reasoning', 'tool_use', 'tool_result',
    'image', 'image_url', 'document', 'search_result',
    # Provider block types that carry no text of their own but are still content:
    # treating one as a record would serialize the whole message instead of
    # returning the answer sitting in the text block beside it.
    'redacted_thinking', 'server_tool_use', 'web_search_tool_result',
    'mcp_tool_use', 'mcp_tool_result', 'code_execution_tool_result',
    'container_upload',
}


# The key each block type must carry. A record can borrow the type VALUE -- a
# SharePoint reader emits {'type': 'text', 'content': ...} -- so the value alone
# does not identify a block. This mirrors elitea_core's _is_content_chunk.
_TEXT_ONLY_BLOCK_KEYS = {'text', 'type', 'index'}
_CONTENT_BLOCK_KEYS = {
    'text': ('text',),
    'thinking': ('thinking', 'text'),
    'reasoning': ('reasoning', 'text'),
    'image': ('image_url', 'source', 'data', 'url'),
    'image_url': ('image_url', 'url'),
    'document': ('source', 'data'),
}


def _usage_metadata_from_context_info(context_info: Any) -> Optional[dict]:
    """Rebuild a usage_metadata dict from the token breakdown an LLM node reported.

    The full-conversation recount replaces the turn's AIMessage with a plain
    content placeholder, which would strip the provider's own numbers. The
    breakdown already carries them, so hand them back in usage_metadata's shape.
    """
    if not isinstance(context_info, dict):
        return None
    input_tokens = context_info.get('provider_input_tokens')
    output_tokens = context_info.get('provider_output_tokens')
    if input_tokens is None and output_tokens is None:
        return None
    input_tokens = int(input_tokens or 0)
    output_tokens = int(output_tokens or 0)
    usage = {
        'input_tokens': input_tokens,
        'output_tokens': output_tokens,
        'total_tokens': input_tokens + output_tokens,
    }
    details = {}
    for key, dest in (('cache_read_tokens', 'cache_read'),
                      ('cache_creation_tokens', 'cache_creation')):
        if context_info.get(key) is not None:
            details[dest] = int(context_info[key])
    if details:
        usage['input_token_details'] = details
    return usage


def _is_content_block(block) -> bool:
    """A message content block, as opposed to a record that merely lives in a list."""
    if isinstance(block, str):
        return True
    if not isinstance(block, dict):
        return False
    block_type = block.get('type')
    if block_type in _CONTENT_BLOCK_TYPES:
        required = _CONTENT_BLOCK_KEYS.get(block_type)
        return required is None or any(key in block for key in required)
    # A bare {'text': ...} chunk is content; the same dict carrying a score is a
    # search hit, and joining it would discard every field but one.
    return block_type is None and 'text' in block and set(block) <= _TEXT_ONLY_BLOCK_KEYS


def extract_current_turn_answer(messages: list) -> Optional[str]:
    """Return the latest non-empty reply of the current turn, or None.

    Empty replies are skipped (Sonnet returns ``AIMessage(content=[])`` in synthesis
    turns, issue #5057), but the scan stops at the latest HumanMessage: anything
    before it belongs to an earlier turn, and surfacing it re-sends that turn's answer.
    """
    for msg in reversed(messages or []):
        if isinstance(msg, HumanMessage):
            return None
        if not hasattr(msg, 'content'):
            continue
        normalized = normalize_message_content(msg.content)
        if isinstance(msg, ToolMessage):
            normalized = remove_answer_note(normalized)
        if normalized.strip():
            return normalized
    return None


def normalize_message_content(content: Any) -> str:
    """
    Normalize message content to a string.

    Handles Claude model responses which return content as a list of blocks:
    [{'type': 'text', 'text': '...'}, {'type': 'thinking', 'thinking': '...'}]

    Extracts only text blocks and joins them into a single string.
    """
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # An empty list carries no answer. Serializing it would surface a literal
        # "[]" that callers' blank-content skips (#5057) no longer recognise.
        if not content:
            return ''
        # Filter out thinking blocks, keep only text responses
        text_parts = []
        for block in content:
            # A block this does not recognise contributes no text, but must not
            # condemn the list: a provider block type added tomorrow would
            # otherwise dump the whole message in place of the answer beside it.
            if not _is_content_block(block):
                continue
            if isinstance(block, dict):
                if block.get('type') == 'text':
                    text_parts.append(block.get('text', ''))
                elif 'text' in block and 'type' not in block:
                    # Handle simple {'text': '...'} format
                    text_parts.append(block.get('text', ''))
            elif isinstance(block, str):
                text_parts.append(block)
        if any(text_parts) or (content and all(_is_content_block(block) for block in content)):
            # Either real text, or a recognised list that genuinely carries none
            # (thinking only). Anything else is records, and joining them would
            # discard every field but one -- or yield '' and drop the answer.
            return ''.join(text_parts)
        return serialize_tool_result(content)
    # This value becomes a pipeline's `output`, i.e. the answer the user reads, so
    # a terminal node writing a dict output variable must not surface as a repr.
    return serialize_tool_result(content)


# Internal graph-I/O, HITL, and summarization-metadata state keys that must never
# be surfaced as a pipeline's final ``output`` when falling back to state values
# (see issue #5056). These are not user-meaningful results.
_INTERNAL_STATE_KEYS = {
    'messages', 'output', 'input', 'chat_history',
    'thread_id', 'execution_finished',
    'context_info', 'state_types',
    'hitl_decisions', 'hitl_interrupt',
    ELITEA_RS, PRINTER_NODE_RS,
    TOOL_OUTCOMES_KEY, LAST_TOOL_OUTCOME_KEY,
    # Coordination channels create_state() adds to every graph. Left out, an agent
    # whose last reply was blank surfaced their empty dict as the answer "{}".
    '_auto_routing', 'parallel_tasks', '_pipeline_blocked',
}


def extract_state_fallback_output(state_values: Any) -> Optional[str]:
    """Derive a pipeline's final output from state when no message was produced.

    No-LLM pipelines whose terminal node writes only to a named output variable
    (e.g. ``final_summary``) never append to the ``messages`` channel. The
    message-scan in :meth:`LangGraphAgentRunnable.invoke` then yields ``None`` and
    the user sees the unhelpful "output is None" sentinel (issue #5056). As a last
    resort we surface the most recently written non-internal state value,
    normalized to a string.

    Returns ``None`` when there is no usable candidate, leaving the caller's
    existing sentinel behaviour intact.
    """
    if not isinstance(state_values, dict):
        return None
    candidate = None
    for key, value in state_values.items():
        if key in _INTERNAL_STATE_KEYS:
            continue
        normalized = normalize_message_content(value)
        if normalized and normalized.strip():
            # Keep the last non-empty candidate: terminal-node variables are
            # typically declared after upstream ones, so the final write is the
            # closest available proxy for the pipeline's result.
            candidate = normalized
    return candidate


# Node types that produce their result in named state variables rather than the
# ``messages`` channel. LLM/agent nodes (which write AIMessages) and pure
# control-flow nodes (router/decision/hitl/printer) are intentionally excluded.
_VALUE_PRODUCING_NODE_TYPES = {
    'function', 'toolkit', 'mcp', 'tool', 'loop',
    'loop_from_tool', 'indexer', 'code', 'state_modifier',
}


def _node_routes_to_end(node: dict) -> bool:
    """Return True if a schema node's routing explicitly targets ``END``."""
    def _is_end(value: Any) -> bool:
        return isinstance(value, str) and value.strip().upper() == 'END'

    transition = node.get('transition')
    if _is_end(transition):
        return True

    decision = node.get('decision')
    if isinstance(decision, dict):
        if any(_is_end(t) for t in (decision.get('nodes') or [])):
            return True
        if _is_end(decision.get('default_output')):
            return True

    condition = node.get('condition')
    if isinstance(condition, dict):
        for out in (condition.get('conditional_outputs') or []):
            target = out.get('node', out) if isinstance(out, dict) else out
            if _is_end(target):
                return True
        if _is_end(condition.get('default_output')):
            return True

    return False


def collect_terminal_output_variables(schema: Any) -> list:
    """Collect output variables of value-producing non-LLM nodes that end the graph.

    A pipeline's "real" output lives in the named state variable written by its
    terminal node whenever that node is a non-LLM node (issue #5056). By reading
    the schema's routing we can identify those variables up front and prefer them
    over the (potentially unrelated) ``messages`` channel at extraction time —
    without any UI or platform changes.

    Declaration order is preserved so that, for branching graphs, the variable of
    whichever terminal branch actually ran (and is therefore populated) wins.
    """
    if not isinstance(schema, dict):
        return []
    terminal_vars = []
    seen = set()
    for node in (schema.get('nodes') or []):
        if not isinstance(node, dict):
            continue
        if node.get('type', 'function') not in _VALUE_PRODUCING_NODE_TYPES:
            continue
        if not _node_routes_to_end(node):
            continue
        for var in (node.get('output') or []):
            # Skip internal channels (notably ``messages``): when a node declares
            # ``messages`` as its output, its result lives as AIMessages in that
            # channel and must go through the existing last-AIMessage scan, not a
            # raw normalize of the message-object list.
            if isinstance(var, str) and var and var not in _INTERNAL_STATE_KEYS and var not in seen:
                seen.add(var)
                terminal_vars.append(var)
    return terminal_vars


def extract_terminal_state_output(state_values: Any, terminal_output_variables: Any) -> Optional[str]:
    """Return the value of the pipeline's terminal output variable as a string.

    Several value-producing non-LLM nodes may route to ``END`` (e.g. behind a
    RouterNode/DecisionEdge), so the set of *declared* terminal variables is not
    deterministic up front. At runtime, however, only the branch that actually
    executed writes its variable, so we disambiguate by inspecting which declared
    terminal variables are actually populated in the final state:

    * **Exactly one populated** — unambiguous; return it. This covers the common
      single-terminal pipeline and the branching case where only the executed
      branch's variable is set (issue #5056).
    * **More than one populated** — genuinely ambiguous (e.g. an upstream node
      wrote a variable that another branch also declares as terminal). We cannot
      know which produced the final result, so we fall back to the last-declared
      populated variable as a best effort and log a warning for diagnosis.
    * **None populated** — return ``None`` so the caller's existing extraction /
      sentinel behaviour stays intact.

    Note: a single variable mutated several times across the pipeline is *not*
    ambiguous — :func:`collect_terminal_output_variables` dedupes by name, so it
    counts once and resolves to its final value.
    """
    if not terminal_output_variables or not isinstance(state_values, dict):
        return None
    populated = []
    for var in terminal_output_variables:
        if var not in state_values:
            continue
        normalized = normalize_message_content(state_values.get(var))
        if normalized and normalized.strip():
            populated.append((var, normalized))
    if not populated:
        return None
    if len(populated) > 1:
        logger.warning(
            "[OUTPUT] Multiple terminal output variables are populated (%s); "
            "cannot deterministically pick the pipeline result, using last "
            "declared ('%s'). Consider a single terminal node or unique output "
            "variable names per branch.",
            [var for var, _ in populated],
            populated[-1][0],
        )
    return populated[-1][1]


def _args_match_normalized(args_a: dict, args_b: dict) -> bool:
    """Backwards-compatible alias to :func:`args_match_normalized` in utils.

    Kept for any external callers that imported the leading-underscore name
    from this module. New code should import ``args_match_normalized`` from
    ``elitea_sdk.runtime.langchain.utils`` directly.
    """
    return args_match_normalized(args_a, args_b)


# Global registry for subgraph definitions
# Structure: {'subgraph_name': {'yaml': 'yaml_def', 'tools': [tools], 'flattened': False}}
SUBGRAPH_REGISTRY: Dict[str, Dict[str, Any]] = {}


def _resolve_bypass_chain(target: str, bypass_mapping: dict, all_printer_related: set, max_depth: int = 100) -> str:
    """
    Recursively follow bypass mapping chain to find the first non-printer target.

    Args:
        target: Starting target node ID
        bypass_mapping: Mapping of printer_id -> successor_id
        all_printer_related: Set of all printer and reset node IDs
        max_depth: Maximum chain depth to prevent infinite loops

    Returns:
        Final non-printer target node ID
    """
    visited = set()
    depth = 0

    while target in all_printer_related or target in bypass_mapping:
        if depth >= max_depth:
            logger.error(f"Maximum bypass chain depth ({max_depth}) exceeded for target '{target}'")
            break

        if target in visited:
            logger.error(f"Circular reference detected in bypass chain starting from '{target}'")
            break

        visited.add(target)

        if target in bypass_mapping:
            target = bypass_mapping[target]
            depth += 1
            logger.debug(f"Following bypass chain: depth={depth}, target={target}")
        else:
            # Target is in all_printer_related but not in bypass mapping
            logger.warning(f"Target '{target}' is a printer node without bypass mapping")
            break

    return target


def _filter_printer_nodes_from_yaml(yaml_schema: str) -> str:
    """
    Filter out PrinterNodes and their reset nodes from a YAML schema.

    This function removes:
    1. Nodes with type='printer'
    2. Reset nodes (pattern: {node_id}_reset)
    3. Rewires transitions to bypass removed printer nodes
    4. Removes printer nodes from interrupt configurations

    Args:
        yaml_schema: Original YAML schema string

    Returns:
        Filtered YAML schema string without PrinterNodes
    """
    try:
        schema_dict = yaml.safe_load(yaml_schema)

        if not schema_dict or 'nodes' not in schema_dict:
            return yaml_schema

        nodes = schema_dict.get('nodes', [])

        # Step 1: Identify printer nodes and build bypass mapping
        printer_nodes = set()
        printer_reset_nodes = set()
        printer_bypass_mapping = {}  # printer_node_id -> actual_successor_id

        # First pass: Identify all printer nodes and reset nodes
        for node in nodes:
            node_id = node.get('id')
            node_type = node.get('type')

            if not node_id:
                continue

            # Identify reset nodes by naming pattern
            if node_id.endswith('_reset'):
                printer_reset_nodes.add(node_id)
                continue

            # Identify main printer nodes
            if node_type == 'printer':
                printer_nodes.add(node_id)

        # Second pass: Build bypass mapping for printer nodes
        for node in nodes:
            node_id = node.get('id')
            node_type = node.get('type')

            if not node_id or node_type != 'printer':
                continue

            # Try standard pattern first: Printer -> Printer_reset -> NextNode
            reset_node_id = f"{node_id}_reset"
            reset_node = next((n for n in nodes if n.get('id') == reset_node_id), None)

            if reset_node:
                # Standard pattern with reset node
                actual_successor = reset_node.get('transition')
                if actual_successor:
                    printer_bypass_mapping[node_id] = actual_successor
                    logger.debug(f"Printer bypass mapping (standard): {node_id} -> {actual_successor}")
            else:
                # Direct transition pattern: Printer -> NextNode (no reset node)
                # Get the direct transition from the printer node
                direct_transition = node.get('transition')
                if direct_transition:
                    printer_bypass_mapping[node_id] = direct_transition
                    logger.debug(f"Printer bypass mapping (direct): {node_id} -> {direct_transition}")

        # Create the set of all printer-related nodes early so it can be used in rewiring
        all_printer_related = printer_nodes | printer_reset_nodes

        # Step 2: Filter out printer nodes and reset nodes
        filtered_nodes = []
        for node in nodes:
            node_id = node.get('id')
            node_type = node.get('type')

            # Skip printer nodes
            if node_type == 'printer':
                logger.debug(f"Filtering out printer node: {node_id}")
                continue

            # Skip reset nodes
            if node_id in printer_reset_nodes:
                logger.debug(f"Filtering out printer reset node: {node_id}")
                continue

            # Step 3: Rewire transitions in remaining nodes to bypass printer nodes
            # Use recursive resolution to handle chains of printers
            if 'transition' in node:
                transition = node['transition']
                if transition in printer_bypass_mapping or transition in all_printer_related:
                    new_transition = _resolve_bypass_chain(transition, printer_bypass_mapping, all_printer_related)
                    if new_transition != transition:
                        node['transition'] = new_transition
                        logger.debug(f"Rewired transition in node '{node_id}': {transition} -> {new_transition}")

            # Handle conditional outputs
            if 'condition' in node:
                condition = node['condition']
                if 'conditional_outputs' in condition:
                    new_outputs = []
                    for output in condition['conditional_outputs']:
                        if output in printer_bypass_mapping or output in all_printer_related:
                            resolved_output = _resolve_bypass_chain(output, printer_bypass_mapping, all_printer_related)
                            new_outputs.append(resolved_output)
                        else:
                            new_outputs.append(output)
                    condition['conditional_outputs'] = new_outputs

                if 'default_output' in condition:
                    default = condition['default_output']
                    if default in printer_bypass_mapping or default in all_printer_related:
                        condition['default_output'] = _resolve_bypass_chain(default, printer_bypass_mapping, all_printer_related)

            # Handle decision nodes
            if 'decision' in node:
                decision = node['decision']
                if 'nodes' in decision:
                    new_nodes = []
                    for decision_node in decision['nodes']:
                        if decision_node in printer_bypass_mapping or decision_node in all_printer_related:
                            resolved_node = _resolve_bypass_chain(decision_node, printer_bypass_mapping, all_printer_related)
                            new_nodes.append(resolved_node)
                        else:
                            new_nodes.append(decision_node)
                    decision['nodes'] = new_nodes

            # Handle routes (for router nodes)
            if 'routes' in node:
                routes = node['routes']
                if isinstance(routes, list):
                    new_routes = []
                    for route in routes:
                        if isinstance(route, dict) and 'target' in route:
                            target = route['target']
                            if target in printer_bypass_mapping or target in all_printer_related:
                                route['target'] = _resolve_bypass_chain(target, printer_bypass_mapping, all_printer_related)
                        new_routes.append(route)
                    node['routes'] = new_routes

            filtered_nodes.append(node)

        # Update the nodes in schema
        schema_dict['nodes'] = filtered_nodes

        # Step 4: Filter printer nodes from interrupt configurations
        if 'interrupt_before' in schema_dict:
            schema_dict['interrupt_before'] = [
                i for i in schema_dict['interrupt_before']
                if i not in all_printer_related
            ]

        if 'interrupt_after' in schema_dict:
            schema_dict['interrupt_after'] = [
                i for i in schema_dict['interrupt_after']
                if i not in all_printer_related
            ]

        # Update entry point if it points to a printer node
        # Use helper function to recursively resolve the chain
        if 'entry_point' in schema_dict:
            entry_point = schema_dict['entry_point']
            original_entry = entry_point

            # Check if entry point is a printer node (directly or in bypass mapping)
            if entry_point in all_printer_related or entry_point in printer_bypass_mapping:
                # Use helper function to resolve the chain
                resolved_entry = _resolve_bypass_chain(entry_point, printer_bypass_mapping, all_printer_related)

                if resolved_entry != original_entry:
                    schema_dict['entry_point'] = resolved_entry
                    logger.info(f"Updated entry point: {original_entry} -> {resolved_entry}")

        # Convert back to YAML
        filtered_yaml = yaml.dump(schema_dict, default_flow_style=False, sort_keys=False)
        return filtered_yaml

    except Exception as e:
        logger.error(f"Error filtering PrinterNodes from YAML: {e}", exc_info=True)
        # Return original YAML if filtering fails
        return yaml_schema


# Wrapper for injecting a compiled subgraph into a parent StateGraph
class SubgraphRunnable(CompiledStateGraph):
    def __init__(
        self,
        inner: CompiledStateGraph,
        *,
        name: str,
        input_mapping: Dict[str, Any],
        output_mapping: Dict[str, Any]
    ):
        # copy child graph internals
        super().__init__(
            builder=inner.builder,
            config_type=inner.config_type,
            nodes=inner.nodes,
            channels=inner.channels,
            input_channels=inner.input_channels,
            stream_mode=inner.stream_mode,
            output_channels=inner.output_channels,
            stream_channels=inner.stream_channels,
            checkpointer=inner.checkpointer,
            interrupt_before_nodes=inner.interrupt_before_nodes,
            interrupt_after_nodes=inner.interrupt_after_nodes,
            auto_validate=False,
            debug=inner.debug,
            store=inner.store,
        )
        self.inner = inner
        self.name = name
        self.input_mapping = input_mapping or {}
        self.output_mapping = output_mapping or {}

    def invoke(
        self,
        state: Union[dict[str, Any], Any],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> Union[dict[str, Any], Any]:
        # Detailed logging for debugging
        logger.debug(f"SubgraphRunnable '{self.name}' invoke called with state: {state}")
        logger.debug(f"SubgraphRunnable '{self.name}' config: {config}")

        # 1) parent -> child mapping
        if not self.input_mapping:
            child_input = state.copy()
        else:
            child_input = propagate_the_input_mapping(
                self.input_mapping, list(self.input_mapping.keys()), state
            )
        # debug trace of messages flowing into child
        logger.debug(f"SubgraphRunnable '{self.name}' child_input.messages: {child_input.get('messages')}")
        logger.debug(f"SubgraphRunnable '{self.name}' child_input.input: {child_input.get('input')}")

        # 2) Invoke the child graph.
        # Pass None as the first argument for input if the child is expected to resume
        # using its (now updated) checkpoint. The CompiledStateGraph.invoke method, when
        # input is None but a checkpoint exists, loads from the checkpoint.
        # Any resume commands (if applicable for internal child interrupts) are in 'config'.
        # logger.debug(f"SubgraphRunnable '{self.name}': Invoking child graph super().invoke(None, config).")
        subgraph_output = super().invoke(child_input, config=config, **kwargs)

        # 3) child complete: apply output_mapping or passthrough
        logger.debug(f"SubgraphRunnable '{self.name}' child complete, applying mappings")
        result: Dict[str, Any] = {}
        if self.output_mapping:
            for child_key, parent_key in self.output_mapping.items():
                if child_key in subgraph_output:
                    state[parent_key] = subgraph_output[child_key]
                    result[parent_key] = subgraph_output[child_key]
                    logger.debug(f"SubgraphRunnable '{self.name}' mapped {child_key} -> {parent_key}")
        else:
            for k, v in subgraph_output.items():
                state[k] = v
                result[k] = v

        # include full messages history on completion
        if 'messages' not in result:
            result['messages'] = subgraph_output.get('messages', [])
        logger.debug(f"SubgraphRunnable '{self.name}' returning result: {result}")
        return result


class ConditionalEdge(Runnable):
    name = "ConditionalEdge"

    def __init__(self, condition: str, condition_inputs: Optional[list[str]] = [],
                 conditional_outputs: Optional[list[str]] = [], default_output: str = END):
        self.condition = condition
        self.condition_inputs = condition_inputs
        self.conditional_outputs = {clean_string(cond if not 'END' == cond else '__end__') for cond in conditional_outputs}
        self.default_output = clean_string(default_output)

    def invoke(self, state: Annotated[BaseStore, InjectedStore()], config: Optional[RunnableConfig] = None) -> str:
        # Route to END if a FunctionTool was blocked by sensitive tool guard
        if state.get('_pipeline_blocked'):
            logger.warning("[PIPELINE] _pipeline_blocked — ConditionalEdge routing to END")
            return END

        logger.debug(f"Current state in condition edge - {state}")
        input_data = {}
        for field in self.condition_inputs:
            if field == 'messages':
                input_data['messages'] = convert_message_to_json(state.get('messages', []))
            elif field == 'last_message':
                # Always defined: an undefined name makes a valid condition fail as a
                # template error on a message-less predecessor (issue #6171).
                messages = state.get('messages') or []
                input_data['last_message'] = messages[-1].content if messages else ''
            else:
                input_data[field] = state.get(field, "")
        template = EvaluateTemplate(self.condition, input_data)
        result = template.evaluate()
        if isinstance(result, str):
            result = clean_string(result)
            if len(self.conditional_outputs) > 0:
                if result in self.conditional_outputs:
                    return result
                else:
                    return self.default_output
        if result == 'END':
            result = END
        dispatch_custom_event(
            "on_conditional_edge", {"condition": self.condition, "state": state}, config=config
        )
        return result


class DecisionEdge(Runnable):
    name = "DecisionEdge"
    prompt: str = """Based on chat history and additional_info make a decision what step need to be next.
Steps available: {steps}
Explanation: {description}

{additional_info}

### Expected output:
Answer only with step name, no need to add descrip in case none of the steps are applibcable answer with 'END'
"""

    def __init__(self, client, steps: str, description: str = "", decisional_inputs: Optional[list[str]] = [],
                 default_output: str = 'END', is_node: bool = False):
        self.client = client
        self.steps = ",".join([clean_string(step) for step in steps])
        self.description = description
        self.decisional_inputs = decisional_inputs
        self.default_output = default_output if default_output != 'END' else END
        self.is_node = is_node

    def invoke(self, state: Annotated[BaseStore, InjectedStore()], config: Optional[RunnableConfig] = None) -> str:
        # Route to END if a FunctionTool was blocked by sensitive tool guard
        if state.get('_pipeline_blocked'):
            logger.warning("[PIPELINE] _pipeline_blocked — DecisionEdge routing to END")
            return END if not self.is_node else {"router_output": "END"}

        additional_info = ""
        decision_input = []
        for field in self.decisional_inputs:
            if field == 'messages':
                decision_input = state.get('messages', [])[:]
            else:
                if len(additional_info) == 0:
                    additional_info = """### Additional info: """
                additional_info += "{field}: {value}\n".format(field=field, value=state.get(field, ""))
        decision_input.append(HumanMessage(
            self.prompt.format(steps=self.steps, description=safe_format(self.description, state), additional_info=additional_info)))
        completion = self.client.invoke(decision_input)

        # skip thinking steps if any, normalize content from Claude's list format
        if hasattr(completion, 'content'):
            result = clean_string(normalize_message_content(completion.content).strip())
        else:
            result = clean_string(str(completion).strip())

        logger.debug(f"Plan to transition to: {result}")
        if result not in self.steps:
            result = self.default_output
        dispatch_custom_event(
            "on_decision_edge", {"decisional_inputs": self.decisional_inputs, "state": state}, config=config
        )
        # support of legacy `decision` as part of node
        return {"router_output": result} if self.is_node else result


class TransitionalEdge(Runnable):
    name = "TransitionalEdge"

    def __init__(self, next_step: str):
        self.next_step = next_step

    def invoke(self, state: Annotated[BaseStore, InjectedStore()], config: RunnableConfig, *args, **kwargs):
        # If a FunctionTool node set the _pipeline_blocked flag (sensitive
        # tool was rejected), route to END so the pipeline terminates
        # cleanly instead of propagating corrupt state downstream.
        if state.get('_pipeline_blocked'):
            logger.warning(
                "[PIPELINE] _pipeline_blocked flag detected — routing to END "
                "instead of '%s'", self.next_step,
            )
            return END

        logger.debug(f'Transitioning to: {self.next_step}')
        dispatch_custom_event(
            "on_transitional_edge", {"next_step": self.next_step, "state": state}, config=config
        )
        return self.next_step if self.next_step != 'END' else END

class StateDefaultNode(Runnable):
    name = "StateDefaultNode"

    def __init__(self, default_vars: dict = {}):
        self.default_vars = default_vars

    def invoke(self, state: BaseStore, config: Optional[RunnableConfig] = None) -> dict:
        logger.debug("Setting default state variables")
        result = {}
        for key, value in self.default_vars.items():
            # Sub-graph flow
            # Only set default if the key is NOT already in state or is empty
            if key not in state or state[key] in (None, '', [], {}):
                if isinstance(value, dict) and 'value' in value:
                    temp_value = value['value']
                    declared_type = value.get('type', '').lower()
                    # If the declared type is 'str' or 'string', preserve the string value
                    # Don't auto-convert even if it looks like a valid Python literal
                    if declared_type in ('str', 'string'):
                        result[key] = temp_value
                    else:
                        # For other types, try to evaluate as Python literal
                        try:
                            result[key] = ast.literal_eval(temp_value)
                        except:
                            logger.debug("Unable to evaluate value, using as is")
                            result[key] = temp_value
        return result

class PrinterNode(Runnable):
    name = "PrinterNode"
    DEFAULT_FINAL_MSG = "How to proceed? To resume the pipeline - type anything..."

    def __init__(self, input_mapping: Optional[dict[str, dict]], final_message: Optional[str] = None):
        self.input_mapping = input_mapping
        # Apply fallback logic for empty/None values
        if final_message and final_message.strip():
            self.final_message = final_message.strip()
        else:
            self.final_message = self.DEFAULT_FINAL_MSG

    @property
    def footer(self) -> str:
        """The resume hint appended to the printed value while the run is paused."""
        return f"\n\n-----\n*{self.final_message}*"

    def invoke(self, state: BaseStore, config: Optional[RunnableConfig] = None) -> dict:
        logger.debug(f"Printer Node - Current state variables: {state}")
        result = {}
        logger.debug(f"Initial text pattern: {self.input_mapping}")
        mapping = propagate_the_input_mapping(self.input_mapping, [], state)
        # for printer node we expect that all the lists will be joined into strings already
        # Join any lists that haven't been converted yet
        for key, value in mapping.items():
            if isinstance(value, list):
                mapping[key] = ', '.join(str(item) for item in value)
        if mapping.get(PRINTER) is None:
            raise ToolException(f"PrinterNode requires '{PRINTER}' field in input mapping")
        formatted_output = mapping[PRINTER]
        # add info label to the printer's output
        if not formatted_output == PRINTER_COMPLETED_STATE:
            # convert formatted output to string if it's not
            if not isinstance(formatted_output, str):
                formatted_output = str(formatted_output)
            formatted_output += self.footer
        logger.debug(f"Formatted output: {formatted_output}")
        result[PRINTER_NODE_RS] = formatted_output
        return result


class StateModifierNode(Runnable):
    name = "StateModifierNode"

    def __init__(self, template: str, variables_to_clean: Optional[list[str]] = None, 
                 input_variables: Optional[list[str]] = None, 
                 output_variables: Optional[list[str]] = None):
        self.template = template
        self.variables_to_clean = variables_to_clean or []
        self.input_variables = input_variables or ["messages"]
        self.output_variables = output_variables or []

    def invoke(self, state: Annotated[BaseStore, InjectedStore()], config: Optional[RunnableConfig] = None) -> dict:
        logger.debug(f"Modifying state with template: {self.template}")

        # Collect input variables from state
        input_data = {}
        
        for var in self.input_variables:
            if var in state:
                input_data[var] = state.get(var)
        type_of_output = type(state.get(self.output_variables[0])) if self.output_variables else None
        # Render the template using Jinja
        import json
        import base64
        from jinja2.exceptions import SecurityError, UndefinedError
        from ..utils.safe_templates import HardenedSandboxedEnvironment, TemplateRejectedError

        def from_json(value):
            """Convert JSON string to Python object"""
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError) as e:
                logger.warning(f"Failed to parse JSON value: {e}")
                return value
        
        def base64_to_string(value):
            """Convert base64 encoded string to regular string"""
            try:
                return base64.b64decode(value).decode('utf-8')
            except Exception as e:
                logger.warning(f"Failed to decode base64 value: {e}")
                return value
        
        def split_by_words(value, chunk_size=100):
            words = value.split()
            return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]
        
        def split_by_regex(value, pattern):
            """Splits the provided string using the specified regex pattern."""
            return re.split(pattern, value)

        # Sandboxed: the node template is pipeline-author input (#7681).
        env = HardenedSandboxedEnvironment()
        env.filters['from_json'] = from_json
        env.filters['base64_to_string'] = base64_to_string
        env.filters['split_by_words'] = split_by_words
        env.filters['split_by_regex'] = split_by_regex

        try:
            template = env.from_string(self.template)
            rendered_message = template.render(**input_data)
        except SecurityError:
            logger.warning('State modifier template rejected by sandbox: %.200s', self.template)
            raise TemplateRejectedError("Template rejected: unsafe attribute access is not allowed")
        except UndefinedError as exc:
            logger.warning('State modifier template referenced an unavailable value: %s', exc)
            raise Exception(
                f"Jinja template referenced a value that is not available: {exc}. "
                f"Available names: {sorted(input_data)}"
            )
        result = {}
        # Store the rendered message in the state or messages
        if len(self.output_variables) > 0:
            # Use the first output variable to store the rendered content
            output_var = self.output_variables[0]
            
            # Convert rendered_message to the appropriate type
            if type_of_output is not None:
                try:
                    if type_of_output == dict:
                        result[output_var] = json.loads(rendered_message) if isinstance(rendered_message, str) else dict(rendered_message)
                    elif type_of_output == list:
                        result[output_var] = json.loads(rendered_message) if isinstance(rendered_message, str) else list(rendered_message)
                    elif type_of_output == int:
                        result[output_var] = int(rendered_message)
                    elif type_of_output == float:
                        result[output_var] = float(rendered_message)
                    elif type_of_output == str:
                        result[output_var] = str(rendered_message)
                    elif type_of_output == bool:
                        if isinstance(rendered_message, str):
                            result[output_var] = rendered_message.lower() in ('true', '1', 'yes', 'on')
                        else:
                            result[output_var] = bool(rendered_message)
                    elif type_of_output == type(None):
                        result[output_var] = None
                    else:
                        # Fallback to string if type is not recognized
                        result[output_var] = str(rendered_message)
                except (ValueError, TypeError, json.JSONDecodeError) as e:
                    logger.warning(f"Failed to convert rendered_message to {type_of_output.__name__}: {e}. Using string fallback.")
                    result[output_var] = str(rendered_message)
            else:
                result[output_var] = rendered_message

        # Clean up specified variables (make them empty, not delete)
        
        for var in self.variables_to_clean:
            if var in state:
                # Empty the variable based on its type
                if isinstance(state[var], list):
                    result[var] = [
                        RemoveMessage(id=msg.id)
                        for msg in state[var]
                        if hasattr(msg, 'id') and msg.id
                    ] if var == 'messages' else []
                elif isinstance(state[var], dict):
                    result[var] = {}
                elif isinstance(state[var], str):
                    result[var] = ""
                elif isinstance(state[var], (int, float)):
                    result[var] = 0
                elif state[var] is None:
                    pass
                else:
                    # For other types, set to None
                    result[var] = None
        logger.debug(f"State modifier result: {result}")
        return result


def prepare_output_schema(lg_builder, memory, store, debug=False, interrupt_before=None, interrupt_after=None,
                          interrupt_after_successors=None, state_class=None, output_variables=None,
                          tool_registry=None, middleware_manager=None, terminal_output_variables=None,
                          child_dispatcher=None, independent_parallel_hitl=True,
                          parallel_hitl_max_concurrency=8):
    # prepare output channels
    if interrupt_after is None:
        interrupt_after = []
    if interrupt_before is None:
        interrupt_before = []
    # Get output schema from schemas dict (LangGraph 0.4+ doesn't have output_schema attribute)
    output_schema_key = getattr(lg_builder, 'output_schema', None) or list(lg_builder.schemas.keys())[0]
    output_schema_channels = lg_builder.schemas[output_schema_key]
    output_channels = (
        "__root__"
        if len(output_schema_channels) == 1
           and "__root__" in output_schema_channels
        else [
            key
            for key, val in output_schema_channels.items()
            if not is_managed_value(val)
        ]
    )
    stream_channels = (
        "__root__"
        if len(lg_builder.channels) == 1 and "__root__" in lg_builder.channels
        else [
            key for key, val in lg_builder.channels.items() if not is_managed_value(val)
        ]
    )

    # Get input schema (same as output schema in typical StateGraph)
    input_schema_key = getattr(lg_builder, 'input_schema', None) or output_schema_key
    compiled = LangGraphAgentRunnable(
        builder=lg_builder,
        nodes={},
        channels={
            **lg_builder.channels,
            **lg_builder.managed,
            START: EphemeralValue(input_schema_key),
        },
        input_channels=START,
        stream_mode="updates",
        output_channels=output_channels,
        stream_channels=stream_channels,
        checkpointer=memory,
        interrupt_before_nodes=interrupt_before,
        interrupt_after_nodes=interrupt_after,
        interrupt_after_successors=interrupt_after_successors or set(),
        auto_validate=False,
        debug=debug,
        store=store,
        schema_to_mapper=state_class,
        output_variables=output_variables,
        tool_registry=tool_registry,
        middleware_manager=middleware_manager,
        terminal_output_variables=terminal_output_variables,
        child_dispatcher=child_dispatcher,
        independent_parallel_hitl=independent_parallel_hitl,
        parallel_hitl_max_concurrency=parallel_hitl_max_concurrency,
    )

    compiled.attach_node(START, None)
    for key, node in lg_builder.nodes.items():
        compiled.attach_node(key, node)

    for start, end in lg_builder.edges:
        compiled.attach_edge(start, end)

    for starts, end in lg_builder.waiting_edges:
        compiled.attach_edge(starts, end)

    for start, branches in lg_builder.branches.items():
        for name, branch in branches.items():
            compiled.attach_branch(start, name, branch)

    logger.info(compiled.get_graph().draw_mermaid())
    return compiled


def _make_mcp_auth_skip_node(node_id: str, toolkit_name: str, output_vars: list):
    """Return a LangGraph node callable for an MCP pipeline node whose auth was skipped.

    Sets PIPELINE_BLOCKED_KEY so the graph terminates cleanly after this node
    (TransitionalEdge and ConditionalEdge both check this flag and route to END).
    All declared output variables are set to None to avoid corrupt downstream state.
    """
    def _node(state):
        message = (
            f"**Pipeline stopped** — toolkit **{toolkit_name}** "
            f"(node: *{node_id}*) authentication was skipped.\n\n"
            f"Downstream nodes that depend on `{node_id}` output were not executed "
            f"because the required data is unavailable without authentication.\n\n"
            f"> **Tip:** Authorize the toolkit and try again."
        )
        record_outcome(ToolOutcome(
            status=ToolResultStatus.ERROR,
            message='authorization skipped',
            tool_name=node_id,
            toolkit_type=toolkit_name,
        ))
        result = {
            "messages": [run_failure_message(message)],
            PIPELINE_BLOCKED_KEY: message,
            LAST_TOOL_OUTCOME_KEY: None,
        }
        for var in output_vars:
            if var != "messages":
                result[var] = None
        return result
    return _node


def find_tool_by_name_or_metadata(tools: list, tool_name: str, toolkit_name: Optional[str] = None) -> Optional[BaseTool]:
    """
    Find a tool by name or by matching metadata (toolkit_name + tool_name).

    For toolkit nodes with toolkit_name specified, this function checks:
    1. Exact metadata match (toolkit_name + tool_name)
    2. A unique unscoped legacy tool with the requested name

    For toolkit nodes without toolkit_name, or other node types:
    1. Direct tool name match

    Args:
        tools: List of available tools
        tool_name: The tool name to search for
        toolkit_name: Optional toolkit name for metadata matching

    Returns:
        The matching tool or None if not found
    """
    if toolkit_name:
        selected, _ = select_tools_for_binding(
            tools,
            {toolkit_name: [tool_name]},
        )
        return selected[0] if selected else None

    for tool in tools:
        if tool.name == tool_name:
            return tool

    return None


def find_mcp_auth_proxy(tools: list, toolkit_name: Optional[str]) -> Optional[BaseTool]:
    """Find a deferred auth gateway for an unavailable direct Toolkit node."""
    if not toolkit_name:
        return None
    exact_matches = []
    exact_identities = set()
    legacy_matches = []
    legacy_identities = set()
    requested_name = str(toolkit_name).strip().lower()
    for tool in tools:
        metadata = getattr(tool, 'metadata', None) or {}
        candidate_names = {
            metadata.get(TOOLKIT_NAME_META),
            metadata.get('toolkit_type'),
        }
        identity = (
            metadata.get('toolkit_id'),
            metadata.get(TOOLKIT_NAME_META),
            metadata.get('toolkit_type'),
        )
        is_auth_proxy = str(getattr(tool, 'name', '')).startswith('mcp_authorize_')
        if (
            is_auth_proxy
            and requested_name in {
                str(candidate or '').strip().lower()
                for candidate in candidate_names
            }
        ):
            exact_matches.append(tool)
            exact_identities.add(identity)
        elif is_auth_proxy and any(
            toolkit_names_match(toolkit_name, candidate) for candidate in candidate_names
        ):
            legacy_matches.append(tool)
            legacy_identities.add(identity)
    if exact_matches:
        return exact_matches[0] if len(exact_identities) == 1 else None
    return legacy_matches[0] if len(legacy_identities) == 1 else None



def _build_code_mode_registry(tools, always_bind_tool_names, middleware_manager=None):
    """(enabled, registry, sensitive tools); it needs the local Deno sandbox, never the remote one."""
    import shutil
    from ..tools.code_mode import code_mode_eligible_tools, find_sensitive_guard, split_sensitive
    if not shutil.which("deno"):
        logger.warning("[CodeMode] Ignored: no local Deno sandbox available")
        return False, None, []
    base_tools = code_mode_eligible_tools([t for t in tools if isinstance(t, BaseTool)
                                           and t.name not in always_bind_tool_names])
    base_tools, sensitive = split_sensitive(base_tools, find_sensitive_guard(middleware_manager))
    if not base_tools:
        logger.info("[CodeMode] Ignored: the agent has no toolkit tools outside the ones needing approval")
        return False, None, []
    registry = ToolRegistry.from_tools(base_tools)
    logger.info("[CodeMode] Enabled with %d toolkits, %d tools; %d bound directly for approval",
                len(registry.get_toolkit_names()), len(base_tools), len(sensitive))
    return True, registry, sensitive


def create_graph(
        client: Any,
        yaml_schema: str,
        tools: list[Union[BaseTool, CompiledStateGraph]],
        *args,
        memory: Optional[Any] = None,
        store: Optional[BaseStore] = None,
        debug: bool = False,
        for_subgraph: bool = False,
        lazy_tools_mode: bool = False,
        code_mode: bool = False,
        always_bind_tools: Optional[list[BaseTool]] = None,
        middleware_manager: Optional[Any] = None,
        child_dispatcher: Optional[Any] = None,
        independent_parallel_hitl: bool = True,
        parallel_hitl_max_concurrency: int = 8,
        skipped_pipeline_toolkit_names: Optional[set] = None,
        **kwargs
):
    """
    Create a message graph from a yaml schema.

    Args:
        client: LLM client instance
        yaml_schema: YAML schema defining the graph structure
        tools: List of tools available to the graph
        memory: Optional memory instance
        store: Optional store instance
        debug: Enable debug mode
        for_subgraph: Whether this graph is being created as a subgraph
        lazy_tools_mode: Enable lazy tools mode (default: False).
            When enabled, only meta-tools are bound to LLM nodes, and the model
            uses these to discover and invoke any tool from the registry.
            This dramatically reduces token usage for agents with many toolkits.
        always_bind_tools: Optional list of tools that should always be bound directly
            to the LLM (e.g., middleware tools like planning). These bypass the
            ToolRegistry and are bound alongside meta-tools in lazy mode.
        middleware_manager: Optional middleware manager for before_model/after_model hooks.
            Used for context management (summarization, context editing).
        **kwargs: Additional keyword arguments
    """

    # Create ToolRegistry for lazy tools mode
    # This organizes all tools by toolkit for efficient lookup and lazy loading
    # Auto-disable for small tool sets where overhead exceeds savings
    LAZY_TOOLS_MIN_THRESHOLD = 20  # Minimum tools to enable lazy mode

    tool_registry = None
    effective_lazy_mode = lazy_tools_mode

    # Normalize always_bind_tools
    always_bind_tools = always_bind_tools or []

    # Application tools (agents/pipelines) should always be bound directly
    # They are first-class citizens that need direct LLM access for handoffs
    # This is critical for swarm mode to work with lazy tools selection
    from ..tools.application import Application
    agent_tools = [t for t in tools if isinstance(t, Application)]
    if agent_tools:
        always_bind_tools = list(always_bind_tools) + agent_tools
        logger.info(
            f"[LazyTools] Agent/pipeline tools bound directly ({len(agent_tools)}): "
            f"{[t.name for t in agent_tools]}"
        )

    always_bind_tool_names = {t.name for t in always_bind_tools if hasattr(t, 'name')}

    code_registry, sensitive_tools = None, []
    if code_mode:
        code_mode, code_registry, sensitive_tools = _build_code_mode_registry(
            tools, always_bind_tool_names, middleware_manager)
        if code_mode:
            lazy_tools_mode = False

    if lazy_tools_mode:
        # Exclude always_bind_tools from the registry - they'll be bound directly
        base_tools = [
            t for t in tools
            if isinstance(t, BaseTool) and t.name not in always_bind_tool_names
        ]
        tool_count = len(base_tools)

        if tool_count < LAZY_TOOLS_MIN_THRESHOLD:
            # Auto-disable for small tool sets - overhead exceeds savings
            effective_lazy_mode = False
            logger.info(
                f"[LazyTools] Auto-disabled: only {tool_count} tools "
                f"(threshold: {LAZY_TOOLS_MIN_THRESHOLD}). Using direct binding."
            )
        elif base_tools:
            tool_registry = ToolRegistry.from_tools(base_tools)
            toolkit_count = len(tool_registry.get_toolkit_names())
            logger.info(
                f"[LazyTools] Enabled with {toolkit_count} toolkits, {tool_count} tools. "
                f"Estimated token savings: ~{(tool_count - 3) * 300:,} tokens"
            )
            if always_bind_tools:
                logger.info(
                    f"[LazyTools] Always-bind tools ({len(always_bind_tools)}): "
                    f"{[t.name for t in always_bind_tools]}"
                )

    # Update lazy_tools_mode to effective value for use in LLMNode creation
    lazy_tools_mode = effective_lazy_mode

    if code_mode:
        from ..tools.code_mode import is_direct_bind_tool
        tool_registry = code_registry
        direct = [t for t in tools if isinstance(t, BaseTool) and is_direct_bind_tool(t)
                  and t.name not in always_bind_tool_names]
        # Tools that need approval stay bound directly; they already carry the guard from the assistant.
        always_bind_tools = list(always_bind_tools) + direct + sensitive_tools

    if for_subgraph:
        # Sanitization for sub-graphs
        yaml_schema = _filter_printer_nodes_from_yaml(yaml_schema)
        logger.debug("Filtered PrinterNodes from subgraph YAML in create_graph")

    schema = yaml.safe_load(yaml_schema)
    if not schema or not isinstance(schema, dict):
        raise PipelineConfigurationError(
            "Pipeline has no nodes to execute. Please add at least one node "
            "to the pipeline before running it."
        )
    nodes = schema.get('nodes')
    if not nodes:
        raise PipelineConfigurationError(
            "Pipeline has no nodes to execute. Please add at least one node "
            "to the pipeline before running it."
        )
    # Log structure only — pipeline nodes can embed toolkit settings (credentials).
    logger.debug(f"Schema keys: {sorted(schema.keys())}, node count: {len(nodes)}")
    logger.debug(f"Tools: {[tool.name for tool in tools]}")
    state = schema.get('state', {})
    state_class = create_state(state)
    lg_builder = StateGraph(state_class)
    interrupt_before = [clean_string(every) for every in schema.get('interrupt_before', [])]
    interrupt_after = [clean_string(every) for every in schema.get('interrupt_after', [])]
    # Build a mapping of node_id → successor node_ids so we can later
    # determine which "next" values correspond to interrupt_after pauses.
    node_successors = {}  # populated during the node loop
    try:
        for node in schema['nodes']:
            node_type = node.get('type', 'function')
            node_id = clean_string(node['id'])
            toolkit_name = node.get('toolkit_name')
            tool_name = clean_string(node.get('tool', ''))
            # Tool names are now clean (no prefix needed)
            logger.debug(f"Node: {node_id} : {node_type} - {tool_name}")
            if node_type in ['function', 'toolkit', 'mcp', 'tool', 'loop', 'loop_from_tool', 'indexer', 'subgraph', 'pipeline', 'agent']:
                if node_type in ['mcp', 'toolkit', 'agent'] and not tool_name:
                    # tool is not specified
                    raise ToolException(f"Tool name is required for {node_type} node with id '{node_id}'")

                # Unified validation and tool finding for toolkit, mcp, and agent node types
                matching_tool = None
                if node_type in ['toolkit', 'mcp', 'agent']:
                    # Use enhanced validation that checks both direct name and metadata
                    matching_tool = find_tool_by_name_or_metadata(tools, tool_name, toolkit_name)
                    if not matching_tool:
                        # Check if the toolkit was intentionally skipped due to user declining MCP auth.
                        # In that case the pipeline must terminate cleanly instead of raising.
                        if (
                            node_type in ('mcp', 'toolkit')
                            and skipped_pipeline_toolkit_names
                            and any(
                                toolkit_names_match(toolkit_name, skipped_name)
                                for skipped_name in skipped_pipeline_toolkit_names
                            )
                        ):
                            _output_vars = node.get('output', [])
                            lg_builder.add_node(
                                node_id,
                                _make_mcp_auth_skip_node(node_id, toolkit_name, _output_vars),
                            )
                            # matching_tool stays None → if matching_tool: block below is skipped.
                            # Fall through to edge-adding code so TransitionalEdge is registered;
                            # it will detect _pipeline_blocked and route to END automatically.
                        elif node_type in ('mcp', 'toolkit'):
                            # The real toolkit could not be discovered before
                            # OAuth.  Compile its deferred gateway into the
                            # exact direct node so authorization happens as a
                            # durable FunctionTool interrupt at runtime.
                            matching_tool = find_mcp_auth_proxy(tools, toolkit_name)
                            if not matching_tool:
                                error_msg = f"Node `{node_id}` with type `{node_type}` has tool '{tool_name}'"
                                if toolkit_name:
                                    error_msg += f" (toolkit: '{toolkit_name}')"
                                error_msg += f" which is not found in the provided tools. Make sure it is connected properly. Available tools: {format_tools(tools)}"
                                raise ToolException(error_msg)
                        else:
                            # tool is not found in the provided tools
                            error_msg = f"Node `{node_id}` with type `{node_type}` has tool '{tool_name}'"
                            if toolkit_name:
                                error_msg += f" (toolkit: '{toolkit_name}')"
                            error_msg += f" which is not found in the provided tools. Make sure it is connected properly. Available tools: {format_tools(tools)}"
                            raise ToolException(error_msg)
                else:
                    # For other node types, find tool by direct name match
                    for tool in tools:
                        if tool.name == tool_name:
                            matching_tool = tool
                            break

                if matching_tool:
                        if node_type in ['function', 'toolkit', 'mcp']:
                            lg_builder.add_node(node_id, FunctionTool(
                                tool=matching_tool, name=node_id, return_type='dict',
                                auth_tool_name=tool_name,
                                auth_toolkit_name=toolkit_name,
                                auth_toolkit_type=(
                                    (getattr(matching_tool, 'metadata', None) or {}).get('toolkit_type')
                                ),
                                output_variables=node.get('output', []),
                                input_mapping=node.get('input_mapping',
                                                       {'messages': {'type': 'variable', 'value': 'messages'}}),
                                input_variables=node.get('input', ['messages'])))
                        elif node_type == 'agent':
                            input_params = node.get('input', ['messages'])
                            input_mapping = validate_agent_mappings(node=node)
                            output_vars = node.get('output', [])
                            lg_builder.add_node(node_id, FunctionTool(
                                client=client, tool=matching_tool,
                                name=node_id, return_type='str',
                                output_variables=output_vars + ['messages'] if 'messages' not in output_vars else output_vars,
                                input_variables=input_params,
                                input_mapping= input_mapping
                            ))
                        elif node_type == 'subgraph' or node_type == 'pipeline':
                            # unreachable code
                            raise ToolException(f"Nodes with types: subgraph and pipeline are not supported yet. Use node type agent instead.")
                        elif node_type == 'tool':
                            lg_builder.add_node(node_id, ToolNode(
                                client=client, tool=matching_tool,
                                name=node_id, return_type='dict',
                                output_variables=node.get('output', []),
                                input_variables=node.get('input', ['messages']),
                                structured_output=node.get('structured_output', False),
                                task=node.get('task')
                            ))
                        elif node_type == 'loop':
                            lg_builder.add_node(node_id, LoopNode(
                                client=client, tool=matching_tool,
                                name=node_id, return_type='dict',
                                output_variables=node.get('output', []),
                                input_variables=node.get('input', ['messages']),
                                task=node.get('task', '')
                            ))
                        elif node_type == 'loop_from_tool':
                            loop_toolkit_name = node.get('loop_toolkit_name')
                            loop_tool_name = node.get('loop_tool')
                            if (loop_toolkit_name and loop_tool_name) or loop_tool_name:
                                # Use clean tool name (no prefix)
                                loop_tool_name = clean_string(loop_tool_name)
                                for t in tools:
                                    if t.name == loop_tool_name:
                                        logger.debug(f"Loop tool discovered: {t}")
                                        lg_builder.add_node(node_id, LoopToolNode(
                                            client=client,
                                            name=node_id, return_type='dict',
                                            tool=matching_tool, loop_tool=t,
                                            variables_mapping=node.get('variables_mapping', {}),
                                            output_variables=node.get('output', []),
                                            input_variables=node.get('input', ['messages']),
                                            structured_output=node.get('structured_output', False),
                                            task=node.get('task')
                                        ))
                                        break
                        elif node_type == 'indexer':
                            indexer_tool = None
                            indexer_tool_name = clean_string(node.get('indexer_tool', None))
                            for t in tools:
                                if t.name == indexer_tool_name:
                                    indexer_tool = t
                            logger.info(f"Indexer tool: {indexer_tool}")
                            lg_builder.add_node(node_id, IndexerNode(
                                client=client, tool=matching_tool,
                                index_tool=indexer_tool,
                                input_mapping=node.get('input_mapping', {}),
                                name=node_id, return_type='dict',
                                chunking_tool=node.get('chunking_tool', None),
                                chunking_config=node.get('chunking_config', {}),
                                output_variables=node.get('output', []),
                                input_variables=node.get('input', ['messages']),
                                structured_output=node.get('structured_output', False)))
            elif node_type == 'code':
                from ..tools.sandbox import create_sandbox_tool
                sandbox_tool = create_sandbox_tool(stateful=False, allow_net=True,
                                                   elitea_client=kwargs.get('elitea_client', None),
                                                   caller="code_node")
                # Apply middleware wrapping (e.g. exception handling) to the
                # freshly-created sandbox tool — it was not in the `tools` list
                # that was wrapped during Assistant.__init__().
                # Pipeline Code nodes run static, editor-authored code — trusted.
                # Skip ONLY the sensitive-action HITL guard (issue #5348): an
                # interrupt here corrupts pipeline state (a Code node is a single
                # direct node call, not a tool-calling loop). Chat sandbox
                # (LLM-generated, untrusted) is still guarded via Assistant.__init__.
                if middleware_manager is not None:
                    sandbox_tool = middleware_manager.wrap_tool(sandbox_tool, skip_sensitive_guard=True)
                code_data = node.get('code', {'type': 'fixed', 'value': "return 'Code block is empty'"})
                lg_builder.add_node(node_id, FunctionTool(
                    tool=sandbox_tool, name=node['id'], return_type='dict',
                    output_variables=node.get('output', []),
                    input_mapping={'code': code_data},
                    input_variables=node.get('input', ['messages']),
                    structured_output=node.get('structured_output', False),
                    elitea_client=kwargs.get('elitea_client', None),
                    debug=node.get('debug', False),
                ))
            elif node_type == 'llm':
                output_vars = node.get('output', [])
                output_vars_dict = {
                    var: get_type_hints(state_class).get(var, str).__name__
                    for var in output_vars
                }
                
                # Check if tools should be bound to this LLM node
                connected_tools = node.get('tool_names', {})
                explicit_tool_selection = bool(connected_tools)
                connected_toolkit_names = set()
                if isinstance(connected_tools, dict):
                    for toolkit in connected_tools:
                        connected_toolkit_names.add(str(toolkit).lower())

                available_tools = []
                missing_tools = []
                if explicit_tool_selection:
                    try:
                        available_tools, missing_tools = select_tools_for_binding(
                            tools,
                            connected_tools,
                        )
                    except ValueError as exc:
                        raise PipelineConfigurationError(
                            f"Invalid tool selection for LLM node '{node_id}': {exc}"
                        ) from exc

                # When an explicitly connected toolkit cannot load before OAuth, its
                # real tools are replaced by a deferred authorization gateway. Preserve
                # that gateway on this LLM node; otherwise exact-name filtering removes
                # the entire toolkit.
                if connected_toolkit_names:
                    auth_gateway_names = []
                    for tool in tools:
                        if not isinstance(tool, BaseTool) or not tool.name.startswith('mcp_authorize_'):
                            continue
                        metadata = getattr(tool, 'metadata', None) or {}
                        toolkit_aliases = {
                            str(metadata.get('toolkit_name') or '').lower(),
                            str(metadata.get('toolkit_type') or '').lower(),
                            tool.name[len('mcp_authorize_'):].lower(),
                        }
                        toolkit_aliases.discard('')
                        if connected_toolkit_names.intersection(toolkit_aliases):
                            auth_gateway_names.append(tool.name)
                    if auth_gateway_names:
                        selected_ids = {id(tool) for tool in available_tools}
                        for tool in tools:
                            if (
                                isinstance(tool, BaseTool)
                                and tool.name in auth_gateway_names
                                and id(tool) not in selected_ids
                            ):
                                available_tools.append(tool)
                                selected_ids.add(id(tool))

                # For non-agent LLM nodes (PIPELINE node without toolkits defined) we don't add any hidden tools by default, to avoid confusion and encourage explicit tool selection
                if explicit_tool_selection:
                    if missing_tools:
                        logger.warning(f"Some tools not found for LLM node {node_id}: {missing_tools}")
                # If this is an agent (NOT A PIPELINE NODE) without explicit tool_names, bind all tools by default for backward compatibility
                elif yaml.safe_load(yaml_schema).get('name', '').lower() == DEAULT_AGENT_NAME:
                    # agent flow
                    logger.info(f"LLM node '{node_id}' in React Agent flow - binding all available tools")
                    available_tools = [tool for tool in tools if isinstance(tool, BaseTool)]

                # Determine if we should use lazy tools mode for this LLM node
                # Use lazy mode when:
                # 1. lazy_tools_mode is enabled globally
                # 2. We have a tool_registry
                # 3. No specific tool_names are requested (indicating "use all tools")
                use_lazy_for_node = (
                    lazy_tools_mode and
                    tool_registry is not None and
                    not explicit_tool_selection
                )
                use_code_mode_for_node = code_mode and not explicit_tool_selection

                if use_lazy_for_node:
                    logger.info(f"[LazyTools] LLM node '{node_id}' using lazy tools mode")

                lg_builder.add_node(node_id, LLMNode(
                    client=client,
                    input_mapping=node.get('input_mapping', {'messages': {'type': 'variable', 'value': 'messages'}}),
                    name=node_id,
                    return_type='dict',
                    structured_output_dict=output_vars_dict,
                    output_variables=output_vars,
                    input_variables=node.get('input', ['messages']),
                    structured_output=node.get('structured_output', False),
                    tool_execution_timeout=node.get('tool_execution_timeout', default_tool_execution_timeout()),
                    available_tools=available_tools,
                    # Selection is already resolved above while toolkit identity is available.
                    tool_names=None,
                    steps_limit=kwargs.get('steps_limit', 25),
                    # Lazy tools mode parameters
                    lazy_tools_mode=use_lazy_for_node,
                    code_mode=use_code_mode_for_node,
                    code_mode_direct_tools=[t.name for t in sensitive_tools] if use_code_mode_for_node else [],
                    tool_registry=tool_registry if (use_lazy_for_node or use_code_mode_for_node) else None,
                    # Always-bind tools (e.g., agent/pipeline tools, planning tools)
                    # These should ALWAYS be passed regardless of lazy mode - they need direct LLM access
                    # Fix for #3382: When lazy mode auto-disabled (tool_count < 20), agent tools were lost
                    # Fix for #3290: Always pass as list (or empty list), never None, to ensure
                    # always_bind_tools are included with dynamically selected tools
                    always_bind_tools=always_bind_tools or [],
                    # Middleware manager for before_model/after_model hooks (summarization, context editing)
                    middleware_manager=middleware_manager,
                    # Parallel sub-agent dispatch seam (Track 2, #4993). None → in-process
                    # gather fan-out (Track 1); present → park-by-returning dispatch.
                    child_dispatcher=child_dispatcher,
                    independent_parallel_hitl=independent_parallel_hitl,
                    parallel_hitl_max_concurrency=parallel_hitl_max_concurrency,
                    elitea_client=kwargs.get('elitea_client', None),
                    discovered_application_builder=kwargs.get('discovered_application_builder'),
                    discovered_toolkit_builder=kwargs.get('discovered_toolkit_builder'),
                    credential_consent_prompts=kwargs.get('credential_consent_prompts', True),
                ))
            elif node_type in ['router', 'decision']:
                if node_type == 'router':
                    # Add a RouterNode as an independent node
                    lg_builder.add_node(node_id, RouterNode(
                        name=node_id,
                        condition=node.get('condition', ''),
                        routes=node.get('routes', []),
                        default_output=node.get('default_output', 'END'),
                        input_variables=node.get('input', ['messages'])
                    ))
                elif node_type == 'decision':
                    logger.debug(f'Adding decision: {node["nodes"]}')
                    # fallback to old-style decision node
                    decisional_inputs = node.get('decisional_inputs')
                    decisional_inputs = node.get('input', ['messages']) if not decisional_inputs else decisional_inputs
                    lg_builder.add_node(node_id, DecisionEdge(
                        client, node['nodes'],
                        node.get('description', ""),
                        decisional_inputs=decisional_inputs,
                        default_output=node.get('default_output', 'END'),
                        is_node=True
                    ))

                # Add a single conditional edge for all routes
                lg_builder.add_conditional_edges(
                    node_id,
                    ConditionalEdge(
                        condition="{{router_output}}",  # router node returns the route key in 'router_output'
                        condition_inputs=["router_output"],
                        conditional_outputs=node.get('routes', []),
                        default_output=node.get('default_output', 'END')
                    )
                )
                continue
            elif node_type == 'state_modifier':
                lg_builder.add_node(node_id, StateModifierNode(
                    template=node.get('template', ''),
                    variables_to_clean=node.get('variables_to_clean', []),
                    input_variables=node.get('input', ['messages']),
                    output_variables=node.get('output', [])
                ))
            elif node_type == 'printer':
                lg_builder.add_node(node_id, PrinterNode(
                    input_mapping=node.get('input_mapping', {'printer': {'type': 'fixed', 'value': ''}}),
                    final_message=node.get('final_message'),
                ))

                # add interrupts after printer node if specified
                interrupt_after.append(clean_string(node_id))

                # reset printer output variable to avoid carrying over
                reset_node_id = f"{node_id}_reset"
                # Printer's successor for interrupt_after detection
                node_successors[node_id] = [reset_node_id]
                lg_builder.add_node(reset_node_id, PrinterNode(
                    input_mapping={'printer': {'type': 'fixed', 'value': PRINTER_COMPLETED_STATE}}
                ))
                lg_builder.add_conditional_edges(node_id, TransitionalEdge(reset_node_id))
                lg_builder.add_conditional_edges(reset_node_id, TransitionalEdge(clean_string(node['transition'])))
                continue
            elif node_type == 'hitl':
                # Human-in-the-Loop node: uses dynamic interrupt() internally
                # Routes are handled via Command(goto=) - no explicit edges needed
                routes_config = node.get('routes', {})
                # Clean route target node names
                clean_routes = {
                    action: clean_string(target) if target != 'END' else 'END'
                    for action, target in routes_config.items()
                }
                lg_builder.add_node(node_id, HITLNode(
                    name=node_id,
                    input_variables=node.get('input', ['messages']),
                    user_message=node.get('user_message', {'type': 'fixed', 'value': 'Please review and approve to continue.'}),
                    routes=clean_routes,
                    edit_state_key=node.get('edit_state_key'),
                ))
                # HITL node uses Command(goto=) for routing, so we skip
                # explicit transition/decision/condition edges.
                # All possible route targets must be registered as graph nodes.
                continue
            elif node_type == 'custom':
                # Custom node type: users must specify a valid underlying node type in the JSON.
                # The 'custom' type is a UI-only concept for editing nodes in raw JSON format.
                # Raise a clear error message to guide users to specify the correct type.
                valid_types = [
                    'toolkit', 'mcp',
                    'agent', 'code', 'llm', 'router',
                    'state_modifier', 'printer', 'hitl'
                ]
                raise ToolException(
                    f"Node '{node_id}' has type 'custom' which is not a valid execution type. "
                    f"The 'custom' node in the UI is for editing node configuration in JSON format. "
                    f"Please specify one of the supported node types in your JSON: {', '.join(valid_types)}. "
                    f"Example: {{\"type\": \"llm\", \"id\": \"{node_id}\", ...}}"
                )
            if node.get('transition'):
                next_step = clean_string(node['transition'])
                logger.debug(f'Adding transition: {next_step}')
                lg_builder.add_conditional_edges(node_id, TransitionalEdge(next_step))
                node_successors[node_id] = [next_step]
            elif node.get('decision'):
                logger.debug(f'Adding decision: {node["decision"]["nodes"]}')
                decision_nodes = node['decision']['nodes']
                lg_builder.add_conditional_edges(node_id, DecisionEdge(
                    client, decision_nodes,
                    node['decision'].get('description', ""),
                    decisional_inputs=node['decision'].get('decisional_inputs', ['messages']),
                    default_output=node['decision'].get('default_output', 'END')))
                node_successors[node_id] = [
                    clean_string(n) for n in decision_nodes
                ] + [node['decision'].get('default_output', 'END')]
            elif node.get('condition') and node_type != 'router':
                logger.debug(f'Adding condition: {node["condition"]}')
                condition_input = node['condition'].get('condition_input', ['messages'])
                condition_definition = node['condition'].get('condition_definition', '')
                cond_outputs = node['condition'].get('conditional_outputs', [])
                lg_builder.add_conditional_edges(node_id, ConditionalEdge(
                    condition=condition_definition, condition_inputs=condition_input,
                    conditional_outputs=cond_outputs,
                    default_output=node['condition'].get('default_output', 'END')))
                node_successors[node_id] = [
                    clean_string(o.get('node', o) if isinstance(o, dict) else o)
                    for o in cond_outputs
                ] + [node['condition'].get('default_output', 'END')]

        # set default value for state variable at START
        try:
            entry_point = clean_string(schema['entry_point'])
        except KeyError:
            raise ToolException("Entry point is not defined in the schema. Please define 'entry_point' in the schema.")
        if state.items():
            state_default_node = StateDefaultNode(default_vars=set_defaults(state))
            lg_builder.add_node(state_default_node.name, state_default_node)
            lg_builder.set_entry_point(state_default_node.name)
            lg_builder.add_conditional_edges(state_default_node.name, TransitionalEdge(entry_point))
        else:
            # if no state variables are defined, set the entry point directly
            lg_builder.set_entry_point(entry_point)

        interrupt_before = interrupt_before or []
        interrupt_after = interrupt_after or []

        # Compute valid "next" node IDs that indicate an interrupt_after pause.
        # When interrupt_after fires on node A, state.next contains A's
        # successor(s). By pre-computing this set we can distinguish a real
        # interrupt_after pause from a crash that happens to occur on a graph
        # where interrupt_after is configured.
        interrupt_after_successors = set()
        for ia_node in interrupt_after:
            for succ in node_successors.get(ia_node, []):
                if succ != 'END':
                    interrupt_after_successors.add(succ)

        if not for_subgraph:
            # validate the graph for LangGraphAgentRunnable before the actual construction
            lg_builder.validate(
                interrupt=(
                    (interrupt_before if interrupt_before != "*" else []) + interrupt_after
                    if interrupt_after != "*"
                    else []
                )
            )

        # Compile into a CompiledStateGraph  for the subgraph
        graph = lg_builder.compile(
            checkpointer=True,
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after,
            store=store,
            debug=debug,
        )
    except ValueError as e:
        # Build a clearer debug message without complex f-string expressions
        debug_nodes = "\n*".join(lg_builder.nodes.keys()) if lg_builder and lg_builder.nodes else ""
        debug_message = (
            "Validation of the schema failed. {err}\n\n"
            "DEBUG INFO:**Schema Nodes:**\n\n*{nodes}\n\n"
            "**Schema Edges:**\n\n{edges}\n\n"
            "**Tools Available:**\n\n{tools}"
        ).format(
            err=e,
            nodes=debug_nodes,
            edges=lg_builder.edges if lg_builder else {},
            tools=format_tools(tools),
        )
        raise ValueError(debug_message)
    # If building a nested subgraph, return the raw CompiledStateGraph
    if for_subgraph:
        return graph
    # Otherwise prepare top-level runnable wrapper and validate
    compiled = prepare_output_schema(
        lg_builder, memory, store, debug,
        interrupt_before=interrupt_before,
        interrupt_after=interrupt_after,
        interrupt_after_successors=interrupt_after_successors,
        state_class={state_class: None},
        output_variables=node.get('output', []),
        # Dynamic toolkit selection is a lazy-mode feature; in code mode it would bind toolkit tools directly.
        tool_registry=None if code_mode else tool_registry,
        middleware_manager=middleware_manager,
        terminal_output_variables=collect_terminal_output_variables(schema),
        child_dispatcher=child_dispatcher,
        independent_parallel_hitl=independent_parallel_hitl,
        parallel_hitl_max_concurrency=parallel_hitl_max_concurrency,
    )
    return compiled.validate()

def format_tools(tools_list: list) -> str:
    """Format a list of tool names into a comma-separated string."""
    try:
        return ', '.join([tool.name for tool in tools_list])
    except Exception as e:
        logger.warning(f"Failed to format tools list: {e}")
        return str(tools_list)

def set_defaults(d):
    """Set default values for dictionary entries based on their type."""
    type_defaults = {
        'str': '',
        'list': [],
        'dict': {},
        'int': 0,
        'float': 0.0,
        'bool': False,
        # add more types as needed
    }
    # Build state_types mapping with STRING type names (not actual type objects)
    state_types = {}

    for k, v in d.items():
        # Skip 'input' key as it is not a state initial variable
        if k == 'input':
            continue
        # set value or default if type is defined
        if 'value' not in v:
            v['value'] = type_defaults.get(v['type'], None)

        # Also build the state_types mapping with STRING type names
        var_type = v['type'] if isinstance(v, dict) else v
        if var_type in ['str', 'int', 'float', 'bool', 'list', 'dict', 'number']:
            # Store the string type name, not the actual type object
            state_types[k] = var_type if var_type != 'number' else 'int'

    # Add state_types as a default value that will be set at initialization
    # Use string type names to avoid serialization issues
    d['state_types'] = {'type': 'dict', 'value': state_types}
    return d

def convert_dict_to_message(msg_dict):
    """Convert a dictionary message to a LangChain message object."""
    if isinstance(msg_dict, BaseMessage):
        return msg_dict  # Already a LangChain message
    
    if isinstance(msg_dict, dict):
        role = msg_dict.get('role', 'user')
        content = msg_dict.get('content', '')
        additional_kwargs = msg_dict.get('additional_kwargs') or {}

        if role == 'user':
            return HumanMessage(content=content, additional_kwargs=additional_kwargs)
        elif role == 'assistant':
            # Replayed tool-call stubs (#7460) keep their structure so the pair reaches the provider as tool_use
            return AIMessage(content=content, additional_kwargs=additional_kwargs,
                             tool_calls=msg_dict.get('tool_calls') or [])
        elif role == 'tool' and msg_dict.get('tool_call_id'):
            return ToolMessage(content=content, tool_call_id=msg_dict['tool_call_id'],
                               additional_kwargs=additional_kwargs)
        elif role == 'system':
            return SystemMessage(content=content, additional_kwargs=additional_kwargs)
        else:
            # Default to HumanMessage for unknown roles
            return HumanMessage(content=content, additional_kwargs=additional_kwargs)
    
    # If it's neither dict nor BaseMessage, convert to string and make HumanMessage
    return HumanMessage(content=str(msg_dict))


class LangGraphAgentRunnable(CompiledStateGraph):
    def __init__(self, *args, output_variables=None, tool_registry=None,
                 interrupt_after_successors=None, middleware_manager=None,
                 terminal_output_variables=None, child_dispatcher=None,
                 independent_parallel_hitl=True,
                 parallel_hitl_max_concurrency=8, **kwargs):
        super().__init__(*args, **kwargs)
        self.output_variables = output_variables
        self.tool_registry = tool_registry
        self._interrupt_after_successors = interrupt_after_successors or set()
        self._middleware_manager = middleware_manager
        self._terminal_output_variables = terminal_output_variables or []
        self._child_dispatcher = child_dispatcher
        self._independent_parallel_hitl = independent_parallel_hitl
        self._parallel_hitl_max_concurrency = parallel_hitl_max_concurrency

    def _strip_printer_footer(self, output):
        # Top-level printers are all there is: a flattened subgraph's printers are hoisted
        # into this builder, and a child built with for_subgraph has its printers removed.
        if not isinstance(output, str):
            return output
        for spec in getattr(self.builder, 'nodes', {}).values():
            printer = getattr(spec, 'runnable', None)
            if isinstance(printer, PrinterNode) and output.endswith(printer.footer):
                # A printer that rendered nothing leaves no answer, not ''
                return output[:-len(printer.footer)] or None
        return output

    def invoke(self, input: Union[dict[str, Any], Any],
               config: Optional[RunnableConfig] = None,
               *args, **kwargs):
        logger.debug(f"Incoming Input: {input}")

        # Dynamic tool selection based on user query
        if self.tool_registry is not None:
            # Extract query from input
            query = None
            if isinstance(input.get('input'), str):
                query = input['input']
            elif input.get('input') and isinstance(input['input'], list):
                # Get text from last message
                last_msg = input['input'][-1] if input['input'] else None
                if hasattr(last_msg, 'content'):
                    content = last_msg.content
                    if isinstance(content, str):
                        query = content
                    elif isinstance(content, list):
                        # Extract text parts
                        query = ' '.join(
                            item.get('text', '') if isinstance(item, dict) else str(item)
                            for item in content
                        )
            elif input.get('messages'):
                # Find last human message
                for msg in reversed(input['messages']):
                    if isinstance(msg, HumanMessage):
                        content = msg.content
                        if isinstance(content, str):
                            query = content
                        elif isinstance(content, list):
                            query = ' '.join(
                                item.get('text', '') if isinstance(item, dict) else str(item)
                                for item in content
                            )
                        break

            if query:
                # Select relevant toolkits (returns empty if no matches or too many tools)
                selected_toolkits = self.tool_registry.select_toolkits_for_query(query)

                # Only store selection if we have a targeted selection
                # Empty list means "use meta-tools"
                if selected_toolkits:
                    selected_tools = self.tool_registry.get_tools_for_toolkits(selected_toolkits)
                    logger.debug(f"[DynamicToolSelection] Query: '{query[:100]}...' -> Binding {len(selected_toolkits)} toolkits, {len(selected_tools)} tools directly")

                    # Store selection in config for LLMNode to use
                    if config is None:
                        config = RunnableConfig()
                    if 'configurable' not in config:
                        config['configurable'] = {}
                    config['configurable']['selected_tools'] = selected_tools
                    config['configurable']['selected_toolkits'] = selected_toolkits
                else:
                    logger.debug(f"[DynamicToolSelection] Query: '{query[:100]}...' -> Using meta-tools (no targeted selection)")
        if config is None:
            config = RunnableConfig()
        if not config.get("configurable", {}).get("thread_id", ""):
            # Application reads this same dict back for get_state and HITL resume.
            config.setdefault("configurable", {})["thread_id"] = str(uuid4())
        thread_id = config.get("configurable", {}).get("thread_id")
        config['configurable']['elitea_routing_graph_owner'] = {
            'thread_id': thread_id,
            'checkpoint_ns': config['configurable'].get('checkpoint_ns', ''),
        }
        # A delegated graph must never borrow the parent's task projection.
        config['configurable'].pop('elitea_routing_task_projection', None)

        # Check if checkpoint exists early for chat_history handling
        checkpoint_exists = self.checkpointer and self.checkpointer.get_tuple(config)

        # Handle chat history and current input properly.
        # When a checkpoint exists we defer the decision: if the checkpoint
        # turns out to be stale (completed or crashed) it will be cleared and
        # we'll need the chat_history to reconstruct conversation context.
        # We stash the raw list in _deferred_chat_history for that case.
        if input.get('chat_history') and not input.get('messages'):
            if checkpoint_exists:
                # Don't convert yet — the checkpoint *might* still be valid
                # (e.g. HITL resume, should_continue). If the checkpoint is
                # cleared later, _inject_deferred_chat_history will convert it.
                input['_deferred_chat_history'] = input.pop('chat_history')
            else:
                # No checkpoint - convert chat history dict messages to LangChain message objects
                chat_history = input.pop('chat_history')
                input['messages'] = [convert_dict_to_message(msg) for msg in chat_history]

        # handler for LLM node: if no input (Chat perspective), then take last human message
        # Track if input came from messages to handle content extraction properly
        input_from_messages = False
        if not input.get('input'):
            if input.get('messages'):
                input['input'] = [next((msg for msg in reversed(input['messages']) if isinstance(msg, HumanMessage)),
                                      None)]
                if input['input'] is not None:
                    input_from_messages = True

        # Append current input to existing messages instead of overwriting
        if input.get('input'):
            if isinstance(input['input'], str):
                current_message = input['input']
            else:
                # input can be a list of messages or a single message object
                current_message = input.get('input')[-1]

            # TODO: add handler after we add 2+ inputs (filterByType, etc.)
            if isinstance(current_message, HumanMessage):
                from ..clients.routing import capture_routing_task
                capture_routing_task(current_message, config)
                current_content = current_message.content
                if isinstance(current_content, list):
                    # Extract text parts and keep non-text parts (images, etc.)
                    text_contents = []
                    non_text_parts = []

                    for item in current_content:
                        if isinstance(item, dict) and item.get('type') == 'text':
                            text_contents.append(item['text'])
                        elif isinstance(item, str):
                            text_contents.append(item)
                        else:
                            # Keep image_url and other non-text content
                            non_text_parts.append(item)

                    # If this message came from input['messages'], update or remove it
                    if input_from_messages:
                        if non_text_parts:
                            # Multimodal message: preserve the full original content in
                            # input['input'] so the LLMNode creates ONE unified HumanMessage
                            # instead of mutating the message into an image-only fragment
                            # that produces a split pair in checkpoint state.
                            input['input'] = current_content
                        else:
                            # All-text: set input to joined text
                            input['input'] = ". ".join(text_contents) if text_contents else ""
                        # Always remove from messages — LLMNode reconstructs the
                        # HumanMessage from input['input'] (text or full multimodal list).
                        input['messages'] = [msg for msg in input['messages'] if msg is not current_message]
                    else:
                        # Set input to the joined text
                        input['input'] = ". ".join(text_contents) if text_contents else ""
                        # Message came from input['input'], not from input['messages']
                        # If there are non-text parts (images, etc.), preserve them in messages
                        if non_text_parts:
                            # Initialize messages if it doesn't exist or is empty
                            if not input.get('messages'):
                                input['messages'] = []
                            # Create a new message with only non-text content
                            non_text_message = HumanMessage(content=non_text_parts)
                            input['messages'].append(non_text_message)
                
                elif isinstance(current_content, str):
                    # on regenerate case
                    input['input'] = current_content
                    # If from messages and all content is text, remove the message
                    if input_from_messages:
                        input['messages'] = [msg for msg in input['messages'] if msg is not current_message]
                else:
                    input['input'] = str(current_content)
                    # If from messages, remove since we extracted the content
                    if input_from_messages:
                        input['messages'] = [msg for msg in input['messages'] if msg is not current_message]
            elif isinstance(current_message, str):
                input['input'] = current_message
            else:
                input['input'] = str(current_message)
            if input.get('messages'):
                # Ensure existing messages are LangChain objects
                input['messages'] = [convert_dict_to_message(msg) for msg in input['messages']]
                # Append to existing messages
                # input['messages'].append(current_message)
            # else:
                # NOTE: Commented out to prevent duplicates with input['input']
                # input['messages'] = [current_message]
        
        # Validate that input is not empty after all processing.
        # HITL resume payloads may carry only action metadata with no text body.
        if (not input.get('input')
                and not self._is_hitl_resume(input)
                and not self._is_parallel_reconcile(input)):
            raise RuntimeError(
                "Empty input after processing. Cannot send empty string to LLM. "
                "This likely means the message contained only non-text content "
                "with no accompanying text."
            )
        
        # Capture the full conversation messages BEFORE checkpoint logic modifies input.
        # Used later to recalculate context_info from the full conversation perspective
        # (pipeline LLM nodes may only see a subset via their input_mapping).
        _full_conversation_messages = list(input.get('messages') or [])

        logger.debug(f"Input: {thread_id} - {input}")
        hitl_resume_ctx = None
        try:
            checkpoint_tuple = self.checkpointer.get_tuple(config) if self.checkpointer else None
            if checkpoint_tuple:
                # Pop deferred history early — only the stale-checkpoint branches
                # will re-inject it via _inject_deferred_chat_history.
                _deferred_history = input.pop('_deferred_chat_history', None)
                # Check if checkpoint is at END state (previous run completed)
                checkpoint_state = self.get_state(config)
                is_at_end = not checkpoint_state.next
                should_continue = config.pop("should_continue", False)

                # Check for HITL dynamic interrupt - these have interrupt payloads in state
                hitl_interrupt = self._get_hitl_interrupt(checkpoint_state)

                # A parked parent already handed its immutable roster to the
                # durable dispatcher. Ordinary input (including a duplicated
                # transport delivery) must not run the graph or advertise that
                # roster again; only the matching reconcile epoch may consume
                # it. pylon_main keeps the original message open meanwhile.
                checkpoint_values = (
                    checkpoint_state.values
                    if hasattr(checkpoint_state, 'values') and checkpoint_state.values
                    else {}
                )
                parked_parallel = checkpoint_values.get('parallel_tasks') or {}
                if (
                    isinstance(parked_parallel, dict)
                    and parked_parallel.get('parked')
                    and not self._is_parallel_reconcile(input)
                ):
                    logger.info(
                        "[PARALLEL] thread %s is already parked; ignoring "
                        "non-reconcile delivery", thread_id,
                    )
                    return {
                        "output": None,
                        "thread_id": thread_id,
                        "execution_finished": False,
                        "parallel_parked": True,
                        "parallel_waiting": True,
                        "dispatch_epoch": parked_parallel.get('dispatch_epoch'),
                        "parallel_dispatch": [],
                        "messages": checkpoint_values.get('messages', []),
                    }

                # ── Stale HITL detection ────────────────────────────────
                # A pending HITL interrupt exists but the incoming message
                # is NOT an HITL resume action.  This means the user
                # navigated away (losing the UI authorization dialog) and
                # later sent a new message.
                #
                # Instead of auto-rejecting (which resumes execution and
                # can trigger continuation loops or pollute message
                # history), we simply re-surface the HITL interrupt so the
                # caller can show the authorization dialog again.  The
                # user's new message is effectively deferred — they must
                # resolve the pending action first, then re-send.
                if hitl_interrupt and not self._is_hitl_resume(input):
                    hitl_interrupts_for_ui = self._strip_hitl_ui_keys(
                        self._get_hitl_interrupts(checkpoint_state)
                    )
                    hitl_for_ui = (
                        hitl_interrupts_for_ui[0] if hitl_interrupts_for_ui else {}
                    )
                    logger.warning(
                        "[HITL] Stale HITL interrupt detected for tool '%s'. "
                        "Returning interrupt to caller for resolution "
                        "(new message will need to be re-sent after).",
                        hitl_interrupt.get('tool_name', 'unknown'),
                    )
                    result_with_state = {
                        "output": hitl_interrupt.get(
                            "message",
                            "A pending action requires your review before continuing.",
                        ),
                        "thread_id": thread_id,
                        "execution_finished": False,
                        "hitl_interrupt": hitl_for_ui,
                        "hitl_interrupts": hitl_interrupts_for_ui,
                    }
                    if hasattr(checkpoint_state, 'values') and checkpoint_state.values:
                        for key, value in checkpoint_state.values.items():
                            if key != 'output':
                                result_with_state[key] = value
                    return result_with_state

                if self._is_parallel_reconcile(input):
                    # ── Parallel sub-agent reconcile (Track 2, #4993) ──────
                    # pylon_main re-invokes the parked parent with
                    # parallel_reconcile=<epoch> once every child task is
                    # terminal. The parked checkpoint sits at END (is_at_end),
                    # so this MUST be checked before the is_at_end branch —
                    # otherwise the parent would clear its checkpoint and
                    # re-fan-out. We append one ToolMessage per child (read from
                    # each child's own checkpoint) and resume the agent node so
                    # the LLM synthesizes the final answer from the collected
                    # sub-agent results.
                    epoch = (input.pop('parallel_reconcile', None)
                             or config.get('configurable', {}).get('parallel_reconcile'))
                    terminal_errors = input.pop('parallel_terminal_errors', None) or {}
                    logger.info(
                        "[PARALLEL] reconcile epoch=%s for thread %s — "
                        "assembling settled child results", epoch, thread_id,
                    )
                    result = self._resume_parallel_reconcile(
                        config, thread_id, epoch, *args,
                        terminal_errors=terminal_errors,
                        **kwargs
                    )
                    if isinstance(result, dict) and result.pop(
                        '_parallel_reconcile_noop', False,
                    ):
                        return result
                    # Read the LATEST checkpoint (the reconcile continuation)
                    # below, not the stale parked one.
                    config.get('configurable', {}).pop('checkpoint_id', None)
                elif hitl_interrupt and self._is_hitl_resume(input):
                    if not self._hitl_resume_targets_checkpoint(
                        input, hitl_interrupt,
                    ):
                        hitl_interrupts_for_ui = self._strip_hitl_ui_keys(
                            self._get_hitl_interrupts(checkpoint_state)
                        )
                        hitl_for_ui = (
                            hitl_interrupts_for_ui[0]
                            if hitl_interrupts_for_ui else {}
                        )
                        logger.warning(
                            "[HITL] Resume decision does not match the current "
                            "checkpoint interrupt; re-surfacing the pending "
                            "guardrail without applying the action",
                        )
                        result_with_state = {
                            "output": hitl_interrupt.get(
                                "message",
                                "A pending action requires your review before continuing.",
                            ),
                            "thread_id": thread_id,
                            "execution_finished": False,
                            "hitl_interrupt": hitl_for_ui,
                            "hitl_interrupts": hitl_interrupts_for_ui,
                        }
                        if (
                            hasattr(checkpoint_state, 'values')
                            and checkpoint_state.values
                        ):
                            for key, value in checkpoint_state.values.items():
                                if key != 'output':
                                    result_with_state[key] = value
                        return result_with_state

                    # Resuming from an HITL dynamic interrupt - use Command(resume=...)
                    hitl_resume_value = self._extract_hitl_resume(input)
                    logger.info(f"[HITL] Resuming HITL interrupt with: {hitl_resume_value}")

                    # For sensitive_tool guardrail interrupts, inject context into
                    # config so the LLMNode can skip the non-deterministic LLM call
                    # and instead create a synthetic AIMessage with the approved
                    # (or rejected) tool call.  This avoids the fundamental issue
                    # where re-executing the LLM produces a different response.
                    guardrail_type = hitl_interrupt.get('guardrail_type')
                    if guardrail_type == 'mcp_auth':
                        source_node_name = hitl_interrupt.get('_source_node_name')
                        if not source_node_name:
                            checkpoint_ns = str(
                                hitl_interrupt.get('checkpoint_ns') or ''
                            ).rsplit('|', 1)[-1]
                            source_node_name = checkpoint_ns.split(':', 1)[0]
                        is_direct_pipeline_auth = str(
                            hitl_interrupt.get('tool_call_id') or ''
                        ).startswith('pipeline:')
                        if is_direct_pipeline_auth:
                            # FunctionTool owns this interrupt and consumes the
                            # Command resume itself. Passing the MCP payload to a
                            # downstream LLM node would make that node interrupt
                            # on the already-resolved authorization request.
                            resume_ctx = None
                        elif hitl_interrupt.get('_parent_tool_name'):
                            # This is a child Application interrupt bridged into
                            # its parent graph. The child leaf owns
                            # ``source_node_name`` (for example ``LLM1``), while
                            # the bridge is owned by the parent Application tool
                            # in a different LLM node (for example ``agent``).
                            # Scope the leaf only; the existing parent-tool
                            # membership guard selects the correct bridge node.
                            resume_ctx = {
                                'tool_name': hitl_interrupt['_parent_tool_name'],
                                'toolkit_name': '',
                                'tool_args': hitl_interrupt.get('_parent_tool_args', {}),
                                'tool_call_id': (
                                    hitl_interrupt.get('_parent_tool_call_id')
                                    or f"call_{uuid4().hex[:24]}"
                                ),
                                'mcp_auth_bridge': True,
                            }
                        else:
                            resume_ctx = {
                                'source_node_name': source_node_name,
                                'mcp_auth_payload': dict(hitl_interrupt),
                            }
                        pending_msgs_dicts = hitl_interrupt.get('_pending_messages') or []
                        if resume_ctx is not None and pending_msgs_dicts:
                            if resume_ctx.get('mcp_auth_payload'):
                                # The MCP resume path closes the interrupted call
                                # with a ToolMessage directly. Keep the original
                                # AIMessage that owns that tool_call_id so provider
                                # ordering remains AI(tool_calls) -> ToolMessage.
                                resume_ctx['pending_messages'] = list(pending_msgs_dicts)
                            else:
                                trimmed = self._trim_pending_messages(pending_msgs_dicts)
                                if trimmed:
                                    resume_ctx['pending_messages'] = trimmed
                        if resume_ctx is not None:
                            hitl_resume_ctx = resume_ctx
                            config['configurable']['_hitl_resume_context'] = resume_ctx
                    elif guardrail_type == 'sensitive_tool':
                        # When the interrupt bubbled up from a child Application
                        # tool, reference the PARENT tool so the LLMNode builds
                        # a synthetic AIMessage calling the Application wrapper
                        # (not the child's leaf tool which doesn't exist here).
                        if hitl_interrupt.get('_parent_tool_name'):
                            ctx_tool_name = hitl_interrupt['_parent_tool_name']
                            ctx_toolkit_name = ''
                            tool_args = hitl_interrupt.get('_parent_tool_args', {})
                        else:
                            ctx_tool_name = hitl_interrupt.get('tool_name', '')
                            ctx_toolkit_name = hitl_interrupt.get('toolkit_name', '')
                            tool_args = hitl_interrupt.get('tool_args_raw') or hitl_interrupt.get('tool_args', {})
                        resume_ctx = {
                            'interrupt_id': hitl_interrupt.get('interrupt_id', ''),
                            'tool_name': ctx_tool_name,
                            'toolkit_name': ctx_toolkit_name,
                            'tool_args': tool_args if isinstance(tool_args, dict) else {},
                            # A bubbled child pause must resume the SAME parent
                            # Application invocation. Minting a fresh id on each
                            # approval re-fires the suborchestrator under a new
                            # UI/checkpoint identity and can replay completed
                            # leaf work from the beginning.
                            'tool_call_id': (
                                hitl_interrupt.get('_parent_tool_call_id')
                                or f"call_{uuid4().hex[:24]}"
                            ),
                            'action': hitl_resume_value.get('action', 'approve'),
                            'value': hitl_resume_value.get('value', ''),
                        }
                        hitl_resume_ctx = resume_ctx
                        config['configurable']['_hitl_resume_context'] = resume_ctx

                        # Persist decision to state so blocked tools stay
                        # excluded across HITL resumes and an audit trail is
                        # available in the checkpoint.  The reducer appends.
                        # When the interrupt bubbled up from a child Application,
                        # attribute the decision to the parent tool — the child's
                        # leaf tool does not exist in this graph, so recording
                        # its name would poison the parent's blocked-tool set
                        # and produce a misleading audit trail.
                        decision = {
                            'tool_name': ctx_tool_name,
                            'toolkit_name': ctx_toolkit_name,
                            'toolkit_type': '' if hitl_interrupt.get('_parent_tool_name')
                                            else hitl_interrupt.get('toolkit_type', ''),
                            'action': hitl_resume_value.get('action', 'approve'),
                            'action_label': hitl_interrupt.get('action_label', ''),
                            'user_feedback': hitl_resume_value.get('value', ''),
                        }
                        consent = consent_answer(hitl_interrupt, hitl_resume_value)
                        if consent is not None:
                            resume_ctx[CONSENT_INTERRUPT_KEY] = decision[CONSENT_INTERRUPT_KEY] = consent
                        self.update_state(config, {'hitl_decisions': [decision]})
                        logger.info(
                            "[HITL] Persisted sensitive-tool decision to state: %s %s",
                            decision.get('action'),
                            decision.get('tool_name'),
                        )

                        # ── Restore intermediate tool messages ──────────────
                        # The LLMNode runs LLM calls AND tool execution inside
                        # a single graph node (__perform_tool_calling loop).
                        # When interrupt() fires from the sensitive-tool guard,
                        # LangGraph checkpoints the state *before* the LLMNode
                        # started — all intermediate messages (completed tool
                        # calls + their results) are lost.  The middleware
                        # captured them as '_pending_messages' in the interrupt
                        # payload.  Inject them into graph state now so the
                        # re-executed LLMNode sees the full conversation.
                        # The raw interrupt payload is part of the durable paused
                        # checkpoint and survives runnable/process reconstruction.
                        # Do not mutate a paused graph with update_state merely to
                        # copy this data into another channel: that creates a newer
                        # checkpoint without the interrupt task and breaks resume.
                        pending_msgs_dicts = hitl_interrupt.get('_pending_messages') or []
                        if pending_msgs_dicts:
                            # Remove the trailing AIMessage that triggered the
                            # sensitive tool — it will be replaced by the
                            # synthetic AIMessage from _hitl_resume_context.
                            #
                            # Keep these messages in the resume context rather
                            # than mutating graph state here. In nested-agent
                            # flows the pending messages belong to the child
                            # LLM node, and updating the parent graph state with
                            # them can cause the parent to terminate on child
                            # tool output before the child resumes.
                            trimmed = self._trim_pending_messages(pending_msgs_dicts)
                            if trimmed:
                                resume_ctx['pending_messages'] = trimmed
                                logger.info(
                                    "[HITL] Prepared %d intermediate messages for LLM-local restore",
                                    len(trimmed),
                                )

                            # ── Preserve original AIMessage shape across resume ──
                            # Anthropic tool-calling turns can carry provider-
                            # specific content blocks such as thinking or later
                            # text blocks before tool_use. The synthetic
                            # AIMessage built by LLMNode (content='', tool_calls=…)
                            # strips that original assistant message shape and
                            # can make resumed runs lose continuity.
                            # Capture the original AIMessage that triggered the
                            # sensitive tool so the LLM node can reuse it as the
                            # completion when its tool_call matches the resume.
                            original_ai_dict = self._extract_original_ai_message(
                                pending_msgs_dicts,
                                tool_name=hitl_interrupt.get('tool_name', ''),
                                tool_args=tool_args if isinstance(tool_args, dict) else {},
                            )
                            if original_ai_dict is not None:
                                resume_ctx['original_ai_message'] = original_ai_dict
                                logger.info(
                                    "[HITL] Captured original AIMessage for resume "
                                    "preservation (tool=%s)",
                                    hitl_interrupt.get('tool_name', ''),
                                )
                    elif guardrail_type == 'builder_changeset' or (
                        guardrail_type == 'clarifying_question' and hitl_interrupt.get('builder')
                    ):
                        # Elitea Builder (#7383): needs_input (Ask User card) and needs_confirmation (Changes card)
                        # both fired interrupt() inside the wrapped Builder tool. Re-issue that same tool call
                        # without a new LLM turn; its interrupt() consumes the answer / decision.
                        default_action = 'answer' if guardrail_type == 'clarifying_question' else 'cancel'
                        resume_ctx = {
                            'tool_name': hitl_interrupt.get('builder_tool_name') or hitl_interrupt.get('tool_name', ''),
                            'toolkit_name': '',
                            'tool_args': hitl_interrupt.get('tool_args_raw') or hitl_interrupt.get('tool_args') or {},
                            'tool_call_id': hitl_interrupt.get('tool_call_id') or f"call_{uuid4().hex[:24]}",
                            'action': hitl_resume_value.get('action', default_action),
                            'value': hitl_resume_value.get('value', ''),
                        }
                        config['configurable']['_hitl_resume_context'] = resume_ctx
                        self._restore_pending_for_resume(resume_ctx, hitl_interrupt)
                        hitl_resume_ctx = resume_ctx
                        logger.info("[HITL] Prepared Elitea Builder resume (%s)", guardrail_type)
                    elif guardrail_type in ('clarifying_question', 'credential_form'):
                        # Ask-user (clarifying question) resume. The ask_user tool
                        # fired interrupt() from inside the single LLM+tools node,
                        # so re-executing the node would re-invoke the LLM non-
                        # deterministically. Inject a resume context (same shape as
                        # the sensitive-tool path) so the LLM node skips the LLM
                        # call and re-issues the SAME ask_user tool call; its own
                        # interrupt() then consumes the resume value (the answer).
                        # (#7228) the credential form's tool resumes the same way; its record arrives as
                        # the resume value, which the tool turns into a fixed sentence
                        form_tool = 'request_credential' if guardrail_type == 'credential_form' else 'ask_user'
                        resume_ctx = {
                            'tool_name': form_tool,
                            'toolkit_name': '',
                            'tool_args': hitl_interrupt.get('tool_args', {}) or {},
                            'tool_call_id': (
                                hitl_interrupt.get('tool_call_id')
                                or f"call_{uuid4().hex[:24]}"
                            ),
                            'action': hitl_resume_value.get('action', 'answer'),
                            'value': hitl_resume_value.get('value', ''),
                        }
                        config['configurable']['_hitl_resume_context'] = resume_ctx

                        # Restore intermediate tool messages captured before the
                        # pause so completed sibling tools are not re-executed.
                        self._restore_pending_for_resume(resume_ctx, hitl_interrupt)
                        hitl_resume_ctx = resume_ctx
                        logger.info("[HITL] Prepared %s resume for %s", guardrail_type, form_tool)
                    elif guardrail_type in {
                        'parallel_sensitive_tools',
                        'parallel_mcp_auth',
                        'parallel_guardrails',
                    }:
                        # Parallel sub-agent fan-out resume (issue #4993).
                        # The aggregate interrupt paused N children at once; the
                        # caller returns a decision per child as hitl_decisions.
                        # We rebuild the original N-tool-call AIMessage so the
                        # LLMNode re-fans-out, but each paused child resumes from
                        # ITS OWN checkpoint (via __hitl_parallel_resume__) so no
                        # non-sensitive side effects are replayed; completed
                        # siblings are restored from _pending_messages and skipped
                        # by _tool_call_already_completed.
                        decisions = hitl_resume_value.get('hitl_decisions') or []
                        if not isinstance(decisions, list):
                            decisions = []
                        decisions = self._hydrate_parallel_hitl_decisions(
                            decisions, hitl_interrupt,
                        )
                        # Command(resume=...) and the durable audit write below
                        # must both use the checkpoint-authoritative route.  The
                        # client never needs to receive or echo `_via_call_id`.
                        hitl_resume_value['hitl_decisions'] = decisions

                        pending_msgs_dicts = hitl_interrupt.get('_pending_messages') or []
                        original_ai_dict = self._extract_last_ai_message_dict(pending_msgs_dicts)
                        parallel_calls = []
                        if original_ai_dict is not None:
                            parallel_calls = original_ai_dict.get('tool_calls') \
                                or original_ai_dict.get('data', {}).get('tool_calls') \
                                or []

                        resume_ctx = {
                            'parallel_calls': list(parallel_calls),
                            'content': (original_ai_dict or {}).get('content', '')
                                if isinstance(original_ai_dict, dict) else '',
                            'hitl_decisions': list(decisions),
                            # The node replays every Application call in the
                            # original fan-out. Keep the checkpoint-authoritative
                            # pending set so untouched children can be carried
                            # forward without invoking them again.
                            'parallel_pending': [
                                dict(entry)
                                for entry in (hitl_interrupt.get('pending') or [])
                                if isinstance(entry, dict)
                            ],
                            # Application._run stamps bubbled child aggregates.
                            # In that sequential bridge the wrapper's own
                            # interrupt() must consume the current Command value;
                            # a true root fan-out consumes it in LLMNode instead.
                            'sequential_application_bridge': bool(
                                hitl_interrupt.get('_parent_tool_name')
                            ),
                        }
                        if original_ai_dict is not None:
                            resume_ctx['original_ai_message'] = original_ai_dict
                        if pending_msgs_dicts:
                            trimmed = self._trim_pending_messages(pending_msgs_dicts)
                            if trimmed:
                                resume_ctx['pending_messages'] = trimmed
                        hitl_resume_ctx = resume_ctx
                        config['configurable']['_hitl_resume_context'] = resume_ctx
                        # Persist each per-child decision to state for the
                        # blocked-tool set + audit trail (reducer appends).
                        persisted = []
                        for d in decisions:
                            if not isinstance(d, dict):
                                continue
                            if d.get('guardrail_type') == 'mcp_auth':
                                continue
                            entry = {
                                'tool_name': d.get('tool_name', ''),
                                'toolkit_name': d.get('toolkit_name', ''),
                                'toolkit_type': d.get('toolkit_type', ''),
                                'action': d.get('action', 'approve'),
                                'action_label': d.get('action_label', ''),
                                'user_feedback': d.get('value', ''),
                                'tool_call_id': d.get('tool_call_id', ''),
                                'interrupt_id': d.get('interrupt_id', ''),
                            }
                            # Private routing stays in `_hitl_resume_context` for
                            # this invocation. The durable state channel is an
                            # audit record and must not expose checkpoint routes.
                            persisted.append(entry)
                        if persisted:
                            self.update_state(config, {'hitl_decisions': persisted})
                        logger.info(
                            "[HITL] Resuming %d parallel sub-agent decision(s)",
                            len(persisted),
                        )

                    result = super().invoke(
                        Command(resume=hitl_resume_value),
                        config=config,
                        *args,
                        **kwargs,
                    )
                elif should_continue:
                    # Explicitly continuing interrupted execution.
                    # For static (compile-time) interrupts, LangGraph requires
                    # invoke(None) to resume from the interrupt point.
                    # Passing input would restart the graph from the beginning.
                    if self._is_at_static_interrupt(checkpoint_state):
                        logger.info(
                            "[CHECKPOINT] Resuming static interrupt via invoke(None) "
                            "for thread %s (next=%s)",
                            thread_id, checkpoint_state.next,
                        )
                        self.update_state(config, input)
                        result = super().invoke(None, config=config, *args, **kwargs)
                    else:
                        result = super().invoke(input, config=config, *args, **kwargs)

                    # Clearing it ensures get_state (called below) reads the LATEST checkpoint
                    # (created by the continuation run), not the stale pre-continuation state.
                    # Without this, result_with_state['messages'] would contain old messages,
                    # causing extract_response_content to return the previous response content.
                    config.get('configurable', {}).pop('checkpoint_id', None)
                elif is_at_end:
                    # Previous run completed - start fresh run with new input
                    logger.info(
                        f"[CHECKPOINT] Previous run completed (at END), starting fresh turn for thread {thread_id}"
                    )
                    self._clear_stale_checkpoint(config, checkpoint_state)
                    self._inject_deferred_chat_history(input, _deferred_history)
                    result = super().invoke(input, config=config, *args, **kwargs)
                else:
                    # Checkpoint exists but execution didn't finish.
                    # Distinguish static interrupt pauses from killed/crashed runs.
                    if self._is_at_static_interrupt(checkpoint_state):
                        # Graph is paused at a compile-time interrupt_before/after node.
                        # Resume from the interrupt point with invoke(None).
                        logger.info(
                            "[CHECKPOINT] Resuming static interrupt for thread %s "
                            "(next=%s)",
                            thread_id, checkpoint_state.next,
                        )
                        self.update_state(config, input)
                        result = super().invoke(None, config=config, *args, **kwargs)
                    else:
                        # Previous execution was interrupted (killed/stopped/crashed)
                        # without completing. Clear stale checkpoint so the new
                        # input (which carries full chat history from the DB)
                        # doesn't get duplicated by the add_messages reducer.
                        logger.info(
                            f"[CHECKPOINT] Previous run interrupted (not at END), "
                            f"clearing stale checkpoint for thread {thread_id}"
                        )
                        self._clear_stale_checkpoint(config, checkpoint_state)
                        self._inject_deferred_chat_history(input, _deferred_history)
                        result = super().invoke(input, config=config, *args, **kwargs)
            else:
                result = super().invoke(input, config=config, *args, **kwargs)
        except GraphRecursionError as e:
            current_recursion_limit = config.get("recursion_limit", 0)
            logger.warning("ToolExecutionLimitReached caught in LangGraphAgentRunnable: %s", e)
            return self._handle_graph_recursion_error(
                config=config,
                thread_id=thread_id,
                current_recursion_limit=current_recursion_limit,
            )
        finally:
            configurable = config.get('configurable', {}) if isinstance(config, dict) else {}
            if isinstance(configurable, dict):
                configurable.pop('_hitl_resume_context', None)


        # ── Fallback context_info for pipelines without LLM nodes ──────
        # LLMNode computes context_info via after_model middleware. Pipelines
        # that have only toolkit/function nodes never invoke LLMNode, so
        # context_info stays None. Compute it here from the final messages.
        _mw_manager = getattr(self, '_middleware_manager', None)
        if (isinstance(result, dict)
                and not result.get('context_info')
                and _mw_manager is not None
                and _mw_manager._middleware):
            final_messages = result.get('messages', [])
            if final_messages:
                msgs_for_count = list(final_messages)
                # The current user input was extracted into input['input'] during
                # preprocessing and isn't in the final state messages.
                if isinstance(input, dict) and input.get('input'):
                    msgs_for_count.append(HumanMessage(content=''))
                _mw_manager.run_after_model(
                    {'messages': msgs_for_count}, config or {}
                )
                result['context_info'] = _mw_manager.get_context_info()

        # ── Pipeline-blocked fast path ──────────────────────────────────
        # _pipeline_blocked carries the blocked-termination message string
        # directly (set by FunctionTool._build_blocked_termination), so we
        # don't need to parse the messages list.
        _blocked_output = None
        if isinstance(result, dict) and result.get('_pipeline_blocked'):
            _blocked_output = str(result['_pipeline_blocked'])
            logger.info("[PIPELINE] _pipeline_blocked — output: %.200s", _blocked_output)

        try:
            # Check if we're in a HITL interrupt state after execution
            config_state = self.get_state(config)
            is_execution_finished = not config_state.next
            hitl_interrupt = self._get_hitl_interrupt(config_state)
            is_stale_sensitive_interrupt = self._is_stale_sensitive_tool_interrupt(
                hitl_interrupt=hitl_interrupt,
                hitl_resume_ctx=hitl_resume_ctx,
                is_execution_finished=is_execution_finished,
            )
            if is_stale_sensitive_interrupt:
                logger.info(
                    "[HITL] Ignoring stale post-resume sensitive-tool interrupt for '%s'",
                    hitl_interrupt.get('tool_name', ''),
                )
            if hitl_interrupt and not is_stale_sensitive_interrupt:
                # Graph paused at HITL node. Return the same result shape as the normal
                # execution path, but override the output and attach HITL metadata.

                # Strip internal-only fields (e.g. unmasked tool args) before logging
                # or returning results that will be emitted to UI clients. The
                # plural form (issue #4993) unpacks a parallel sub-agent
                # aggregate into one entry per paused child; for a single
                # interrupt it is a one-element list and hitl_interrupt stays the
                # first element for back-compat.
                hitl_interrupts_for_ui = self._strip_hitl_ui_keys(
                    self._get_hitl_interrupts(config_state)
                )
                hitl_for_ui = (
                    hitl_interrupts_for_ui[0] if hitl_interrupts_for_ui else {}
                )
                # The payload holds tool args and HITL text; keys only (#6886)
                logger.info(
                    "[HITL] Execution paused at HITL node: type=%s keys=%s",
                    hitl_for_ui.get('guardrail_type') if isinstance(hitl_for_ui, dict) else None,
                    sorted(hitl_for_ui.keys()) if isinstance(hitl_for_ui, dict) else [],
                )

                result_with_state = {
                    "output": hitl_interrupt.get("message", "Awaiting human review..."),
                    "thread_id": thread_id,
                    "execution_finished": False,
                    "hitl_interrupt": hitl_for_ui,
                    "hitl_interrupts": hitl_interrupts_for_ui,
                }

                if hasattr(config_state, 'values') and config_state.values:
                    for key, value in config_state.values.items():
                        if key != 'output':
                            result_with_state[key] = value

                return result_with_state

            # Use pre-extracted blocked output if available
            if _blocked_output is not None:
                output = _blocked_output
            # Check if printer node output exists
            elif (printer_output := result.get(PRINTER_NODE_RS)) == PRINTER_COMPLETED_STATE:
                # Printer completed, extract last AI message
                messages = result['messages']
                output = extract_current_turn_answer(messages)
                if output is None:
                    output = (
                        normalize_message_content(messages[-1].content) if messages else None
                    ) if messages else result.get('output')
                # Nothing after the printer answered, so this is the printer's own reply
                # from the paused turn; the run has finished, so drop its resume hint (#6889).
                output = self._strip_printer_footer(output)
            elif printer_output is not None:
                # Printer node has output (interrupted state)
                output = normalize_message_content(printer_output) if not isinstance(printer_output, str) else printer_output
            else:
                messages = result.get('messages', [])
                output = extract_current_turn_answer(messages)
        except Exception as exc:
            logger.warning("[OUTPUT] Exception during output extraction: %s", exc, exc_info=True)
            # If pipeline was blocked, we already have the output — use it
            if _blocked_output is not None:
                output = _blocked_output
            else:
                # Fallback: try to extract from messages first, then last state value.
                messages = result.get('messages', []) if isinstance(result, dict) else []
                output = extract_current_turn_answer(messages)
                if output is None:
                    output = str(list(result.values())[-1]) if result else 'Output is undefined'
        config_state = self.get_state(config)
        is_execution_finished = not config_state.next

        # ── Track 2 (#4993): parallel sub-agent park-by-returning ───────────
        # The LLMNode parked a multi-Application fan-out: it wrote child specs
        # into the parallel_tasks channel and returned without running them, so
        # LangGraph routed to END (config_state.next is empty → looks finished).
        # Override: this is NOT a finished run — the parent must be re-invoked
        # with parallel_reconcile once its children settle. Preserve thread_id
        # (the re-invocation keys off it) and surface the dispatch specs so the
        # indexer can hand them to pylon_main. Intercept BEFORE the normal-path
        # is_execution_finished/thread_id logic so the parked shape survives.
        _pt_state = config_state.values if (hasattr(config_state, 'values') and config_state.values) else {}
        _parked = _pt_state.get('parallel_tasks') or {}
        if isinstance(_parked, dict) and _parked.get('parked'):
            children = _parked.get('children') or {}
            dispatch_epoch = _parked.get('dispatch_epoch')
            logger.info(
                "[PARALLEL] parent parked with %d child(ren) for durable dispatch "
                "(thread_id=%s)", len(children), thread_id,
            )
            return {
                "output": None,
                "thread_id": thread_id,
                "execution_finished": False,
                "parallel_parked": True,
                "dispatch_epoch": dispatch_epoch,
                "parallel_dispatch": list(children.values()),
                "messages": _pt_state.get('messages', []),
            }

        if is_execution_finished:
            thread_id = None

        state_values = config_state.values if (hasattr(config_state, 'values') and config_state.values) else {}

        # Prefer an explicitly declared terminal output variable over the
        # message-scan result (issue #5056). Pipelines that end in a non-LLM node
        # keep their real result in a named state variable rather than the
        # ``messages`` channel. This also covers pipelines whose upstream LLM
        # nodes (e.g. a task classifier) left unrelated messages behind: the
        # reversed message-scan would otherwise surface that intermediate message
        # instead of the terminal node's actual output.
        terminal_output = extract_terminal_state_output(state_values, getattr(self, '_terminal_output_variables', None))
        if terminal_output is not None:
            output = terminal_output
        elif not output:
            # Last-resort fallback when no terminal output variable is declared:
            # surface the most recently written non-internal state value before
            # falling back to the sentinel string. Covers both None and '' (issue #5057).
            output = extract_state_fallback_output(state_values)

        # `messages` may be unbound if the _blocked_output or printer_output (interrupted)
        # branches ran — define it here so the sentinel f-string below is always safe.
        if 'messages' not in locals():
            messages = result.get('messages', []) if isinstance(result, dict) else []

        # A finished run with no answer returns '' rather than a fixed sentence: that text
        # used to reach chat as the assistant's reply and eval scored it as a real answer.
        if is_execution_finished and not output:
            logger.warning(
                "[OUTPUT] Run finished without an answer; last message: %r",
                messages[-1] if messages else None,
            )
            final_output = ''
        else:
            final_output = output

        result_with_state = {
            "output": final_output,
            "thread_id": thread_id,
            "execution_finished": is_execution_finished
        }

        # Include all state values in the result
        if hasattr(config_state, 'values') and config_state.values:
            # except of key = 'output' which is already included
            for key, value in config_state.values.items():
                if key != 'output':
                    result_with_state[key] = value

        # Apply fallback context_info if state didn't have one (pipeline without LLM nodes)
        if not result_with_state.get('context_info') and isinstance(result, dict) and result.get('context_info'):
            result_with_state['context_info'] = result['context_info']

        # ── Recalculate context_info from full conversation perspective ────
        # Pipeline LLM nodes compute context_info from their local input_mapping
        # (e.g., only system+task+response = 2 messages). Override with a
        # recalculation using the FULL conversation messages so that context_info
        # always reflects the actual conversation size, not pipeline internals.
        _mw_manager = getattr(self, '_middleware_manager', None)
        if (_mw_manager is not None
                and _mw_manager._middleware
                and _full_conversation_messages):
            # Build the complete message list: full conversation + current input + response
            msgs_for_recount = list(_full_conversation_messages)
            # Add current user input (was extracted from messages during preprocessing)
            if isinstance(input, dict) and input.get('input'):
                user_input = input['input']
                if isinstance(user_input, str):
                    msgs_for_recount.append(HumanMessage(content=user_input))
                elif isinstance(user_input, list) and user_input:
                    # Multimodal content list
                    msgs_for_recount.append(HumanMessage(content=user_input))
            # Add response message placeholder (the assistant's reply for this turn).
            # The placeholder must carry the usage the provider reported for this
            # same turn: it is the only AIMessage the recount sees, and without it
            # the accountant loses the provider total and falls back to estimating.
            output_content = result_with_state.get('output', '')
            if output_content and isinstance(output_content, str):
                msgs_for_recount.append(AIMessage(
                    content=output_content,
                    usage_metadata=_usage_metadata_from_context_info(
                        result_with_state.get('context_info')
                    ),
                ))
            # Run after_model to recalculate context_info from full conversation
            _mw_manager.run_after_model({'messages': msgs_for_recount}, config or {})
            recalculated = _mw_manager.get_context_info()
            if recalculated and recalculated.get('message_count', 0) > 0:
                # Preserve summarization details from pipeline LLM node if present
                existing_context_info = result_with_state.get('context_info') or {}
                if existing_context_info.get('summarized'):
                    recalculated['summarized'] = True
                    for key in ('summarized_count', 'preserved_count', 'fitting_count', 'summary_content'):
                        if key in existing_context_info:
                            recalculated[key] = existing_context_info[key]
                result_with_state['context_info'] = recalculated

        return result_with_state

    # =========================================================================
    # Parallel sub-agent reconcile (Track 2, issue #4993)
    # =========================================================================

    def _read_child_result(self, child_thread_id):
        """Read one parallel child's terminal output from its OWN checkpoint.

        Track 2 (#4993) reconcile-assembly source. The child ran as an
        independent durable task (a separate fork-pool process) but wrote to the
        SAME checkpointer keyed by ``child_thread_id``, so the parent reads it
        back here — NOT from the ephemeral arbiter result. Returns
        ``(status, output)`` where status is
        ``'completed' | 'paused' | 'missing' | 'unreadable'``.
        Output is taken from an explicit ``output`` channel when present, else
        from the last non-Human message — mirroring how the runnable derives a
        run's output, so it is robust whether or not ``output`` is a declared
        state channel.
        """
        if not child_thread_id or not self.checkpointer:
            return 'unreadable', None
        child_config = {'configurable': {'thread_id': child_thread_id}}
        try:
            child_state = self.get_state(child_config)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(
                "[PARALLEL] reconcile: failed to read child checkpoint %s: %s",
                child_thread_id, e,
            )
            return 'unreadable', None
        values = child_state.values if (hasattr(child_state, 'values') and child_state.values) else {}
        if not values:
            return 'missing', None
        # A child still pending an interrupt has a non-empty next — NOT terminal.
        # Post-gate this should not happen (pylon_main only reconciles once every
        # child is terminal), but report it rather than fabricate an empty result.
        if getattr(child_state, 'next', None):
            return 'paused', None
        # Guard on `is None`, not falsiness: a child whose explicit `output`
        # channel is a legitimate empty string must round-trip as-is. Treating
        # '' as missing would fall through to message-scanning and substitute a
        # different (last non-Human) message's content (Copilot review, #325).
        output = values.get('output')
        if output is None:
            messages = values.get('messages', []) or []
            output = next(
                (normalize_message_content(m.content) for m in reversed(messages)
                 if hasattr(m, 'content') and not isinstance(m, HumanMessage)),
                None,
            )
        return 'completed', output

    def _assemble_parallel_reconcile(self, config, terminal_errors=None):
        """Build ToolMessages for a parked parent's settled children (#4993).

        Reads the parent checkpoint's ``parallel_tasks`` channel for the child
        specs, then reads EACH child's own checkpoint to collect its output,
        producing one ToolMessage per child keyed by the PARENT Application
        ``tool_call_id`` (so the parked AIMessage's dangling tool_calls are all
        satisfied and the LLM can synthesize on the next turn). ToolMessages are
        ordered by the original tool_call index. Returns
        ``(tool_messages, all_terminal)``.
        """
        from langchain_core.messages import ToolMessage
        parent_state = self.get_state(config)
        values = parent_state.values if (hasattr(parent_state, 'values') and parent_state.values) else {}
        parked = values.get('parallel_tasks') or {}
        children = parked.get('children') or {}
        ordered = sorted(children.values(), key=lambda c: c.get('index', 0))
        tool_messages = []
        all_terminal = True
        terminal_errors = terminal_errors if isinstance(terminal_errors, dict) else {}
        for spec in ordered:
            tool_call_id = spec.get('tool_call_id')
            child_thread_id = spec.get('child_thread_id')
            status, output = self._read_child_result(child_thread_id)
            if status == 'paused':
                # A real checkpoint pause is authoritative. A stale/error side
                # channel must never convert an actionable HITL pause to failure.
                all_terminal = False
                logger.warning(
                    "[PARALLEL] reconcile: child '%s' remains paused",
                    spec.get('display_name') or spec.get('name'),
                )
                continue
            if status != 'completed':
                terminal_error = terminal_errors.get(child_thread_id)
                if terminal_error:
                    if isinstance(terminal_error, dict):
                        allowed_keys = (
                            'code', 'user_message', 'attempts', 'failure_reason',
                            'stop_reason', 'partial_output_available',
                        )
                        error_payload = {
                            key: terminal_error[key]
                            for key in allowed_keys
                            if terminal_error.get(key) is not None
                        }
                        error_payload.setdefault(
                            'user_message',
                            str(terminal_error.get('error') or 'Parallel child failed'),
                        )
                        error_payload.setdefault('code', 'parallel_child_failed')
                    else:
                        error_payload = {
                            'code': 'parallel_child_failed',
                            'user_message': str(terminal_error),
                        }
                    tool_messages.append(ToolMessage(
                        content=json.dumps(
                            {'error': error_payload},
                            ensure_ascii=False,
                        ),
                        tool_call_id=tool_call_id,
                    ))
                    logger.warning(
                        "[PARALLEL] reconcile: child '%s' failed terminally; "
                        "forwarding an error ToolMessage",
                        spec.get('display_name') or spec.get('name'),
                    )
                    continue
                all_terminal = False
                logger.warning(
                    "[PARALLEL] reconcile: child '%s' is %s; parent remains parked",
                    spec.get('display_name') or spec.get('name'), status,
                )
                continue
            tool_messages.append(ToolMessage(
                content=add_answer_note(output if output is not None else '', spec.get('answer_note')),
                tool_call_id=tool_call_id,
            ))
        return tool_messages, all_terminal

    def _resume_parallel_reconcile(
        self, config, thread_id, epoch, *args, terminal_errors=None, **kwargs,
    ):
        """Re-enter a parked parent after its children settled (#4993).

        Appends one ToolMessage per child (assembled from child checkpoints),
        clears the parked flag, and resumes the agent node so the LLM
        synthesizes the final answer from the tool results. The parked
        checkpoint is at END (the LLMNode returned without an interrupt), so the
        update is recorded ``as_node`` the entry node to make the next superstep
        re-run the agent. ``_tool_call_already_completed`` in the LLMNode skips
        any duplicate tool_calls the LLM might re-emit, so re-entry is safe.
        """
        parent_state = self.get_state(config)
        values = parent_state.values if (hasattr(parent_state, 'values') and parent_state.values) else {}
        parked = values.get('parallel_tasks') or {}
        expected_epoch = parked.get('dispatch_epoch')
        is_parked = bool(parked.get('parked'))
        if not is_parked or not expected_epoch:
            logger.info(
                "[PARALLEL] reconcile ignored for non-parked thread %s "
                "(received=%s last=%s)",
                thread_id, epoch, parked.get('last_reconciled_epoch'),
            )
            return self._parallel_reconcile_noop_result(
                config, thread_id, waiting=False,
            )
        if str(epoch) != str(expected_epoch):
            logger.warning(
                "[PARALLEL] reconcile epoch mismatch for thread %s: expected=%s received=%s",
                thread_id, expected_epoch, epoch,
            )
            return self._parallel_reconcile_noop_result(
                config, thread_id, waiting=True,
            )

        tool_messages, all_terminal = self._assemble_parallel_reconcile(
            config, terminal_errors=terminal_errors,
        )
        logger.info(
            "[PARALLEL] reconcile: assembled %d child ToolMessage(s) "
            "(all_terminal=%s) for thread %s",
            len(tool_messages), all_terminal, thread_id,
        )
        if not all_terminal:
            # Reconcile is retryable. Never clear ``parallel_tasks`` or append a
            # partial result set while any child is paused, absent, or could not
            # be read from the durable checkpointer.
            return self._parallel_reconcile_noop_result(
                config, thread_id, waiting=True,
            )
        entry_node = self._parallel_reconcile_entry_node()
        self.update_state(
            config,
            {
                'messages': tool_messages,
                'parallel_tasks': {
                    'parked': False,
                    'dispatch_epoch': None,
                    'children': {},
                    'last_reconciled_epoch': expected_epoch,
                },
            },
            as_node=entry_node,
        )
        return super().invoke(None, config=config, *args, **kwargs)

    def _parallel_reconcile_noop_result(self, config, thread_id, *, waiting):
        """Return current durable state without executing or re-advertising children."""
        state = self.get_state(config)
        values = state.values if (hasattr(state, 'values') and state.values) else {}
        parked = values.get('parallel_tasks') or {}
        return {
            '_parallel_reconcile_noop': True,
            'output': values.get('output'),
            'thread_id': thread_id if waiting else None,
            'execution_finished': not waiting,
            'parallel_parked': waiting,
            'parallel_waiting': True,
            'dispatch_epoch': parked.get('dispatch_epoch'),
            'parallel_dispatch': [],
            'messages': values.get('messages', []),
        }

    def _parallel_reconcile_entry_node(self):
        """Node to attribute the reconcile state update to (#4993).

        ``update_state(as_node=X)`` makes the next superstep run X's successors.
        Recording against ``__start__`` routes the next step into the graph's
        entry node — ``StateDefaultNode`` (which only fills MISSING declared
        state vars, so it never clobbers the injected ToolMessages) and onward
        to the agent (LLM) node, or directly to the agent when no
        StateDefaultNode exists. Either path re-runs the LLM so it synthesizes
        the final answer from the collected sub-agent ToolMessages.

        NOTE: for a pipeline/flow parent whose fan-out LLM node is mid-graph,
        re-entering from ``__start__`` would replay upstream nodes; that
        multi-node-pipeline parent case is out of scope here (chat/predict
        parents are the supported fan-out parents) and tracked separately.
        """
        return '__start__'

    # =========================================================================
    # HITL (Human-in-the-Loop) helpers
    # =========================================================================

    @staticmethod
    def _get_hitl_interrupt(state_snapshot) -> Optional[dict]:
        """
        Check if the current state has a pending HITL dynamic interrupt.

        Returns the HITL interrupt payload dict if found, None otherwise.
        """
        if not hasattr(state_snapshot, 'tasks') or not state_snapshot.tasks:
            return None
        for task in state_snapshot.tasks:
            if hasattr(task, 'interrupts') and task.interrupts:
                for intr in task.interrupts:
                    if hasattr(intr, 'value') and isinstance(intr.value, dict):
                        if intr.value.get('type') == 'hitl':
                            value = dict(intr.value)
                            interrupt_id = getattr(intr, 'id', None)
                            if interrupt_id:
                                value.setdefault(HITL_INTERRUPT_ID_KEY, interrupt_id)
                            return value
        return None

    @classmethod
    def _get_hitl_interrupts(cls, state_snapshot) -> list[dict]:
        """Return all pending HITL interrupts as a flat list (issue #4993).

        A parallel sub-agent fan-out raises ONE aggregated interrupt with
        ``guardrail_type='parallel_sensitive_tools'`` whose ``pending`` list
        holds one single-shape payload per paused child. Unpack it so callers
        (and the UI) can treat single and parallel pauses uniformly. A normal
        single interrupt is wrapped into a one-element list. Returns [] when no
        interrupt is pending.
        """
        interrupt_value = cls._get_hitl_interrupt(state_snapshot)
        if not interrupt_value:
            return []
        if isinstance(interrupt_value.get('pending'), list):
            pending = interrupt_value.get('pending') or []
            return [p for p in pending if isinstance(p, dict)]
        return [interrupt_value]

    @staticmethod
    def _hydrate_parallel_hitl_decisions(
        decisions: list, interrupt_value: dict,
    ) -> list[dict]:
        """Restore private nested routes from the authoritative checkpoint.

        ``interrupt_id`` is public and unique within one aggregate.  The
        ``_via_call_id`` routing hop is deliberately private: accepting it from
        the UI couples transport payloads to graph internals and fails when two
        sibling graphs reuse the same leaf ``tool_call_id``.  Legacy clients that
        omit ``interrupt_id`` are supported only when their tool-call id matches
        exactly one pending entry.
        """
        pending = interrupt_value.get('pending') or []
        pending = [
            cast(PendingHITLEntry, p)
            for p in pending
            if isinstance(p, dict)
        ]
        by_interrupt_id = {
            p.get(HITL_INTERRUPT_ID_KEY): p
            for p in pending
            if p.get(HITL_INTERRUPT_ID_KEY)
        }
        by_tool_call_id: dict[str, list[PendingHITLEntry]] = {}
        for entry in pending:
            tool_call_id = entry.get(HITL_TOOL_CALL_ID_KEY)
            if tool_call_id:
                by_tool_call_id.setdefault(tool_call_id, []).append(entry)

        hydrated = []
        for raw_decision in decisions:
            if not isinstance(raw_decision, dict):
                continue
            decision = dict(raw_decision)
            # Never trust a transport-supplied private route, even when the
            # public id is malformed. Only a checkpoint match may add it back.
            for key in HITL_PRIVATE_ROUTING_KEYS:
                decision.pop(key, None)
            match = None
            interrupt_id = decision.get(HITL_INTERRUPT_ID_KEY)
            if interrupt_id:
                match = by_interrupt_id.get(interrupt_id)
                if match is None:
                    logger.warning(
                        "[HITL] Ignoring decision for unknown interrupt_id=%s",
                        interrupt_id,
                    )
                    continue
            elif decision.get(HITL_TOOL_CALL_ID_KEY):
                candidates = by_tool_call_id.get(
                    decision[HITL_TOOL_CALL_ID_KEY], []
                )
                if len(candidates) == 1:
                    match = candidates[0]
                elif len(candidates) > 1:
                    logger.warning(
                        "[HITL] Ambiguous legacy decision for duplicate "
                        "tool_call_id=%s; interrupt_id is required",
                        decision[HITL_TOOL_CALL_ID_KEY],
                    )
                    continue
                else:
                    logger.warning(
                        "[HITL] Ignoring legacy decision for unknown "
                        "tool_call_id=%s",
                        decision[HITL_TOOL_CALL_ID_KEY],
                    )
                    continue
            else:
                logger.warning(
                    "[HITL] Ignoring decision without interrupt_id or tool_call_id",
                )
                continue

            if match is not None:
                if match.get(HITL_TOOL_CALL_ID_KEY):
                    decision[HITL_TOOL_CALL_ID_KEY] = match[
                        HITL_TOOL_CALL_ID_KEY
                    ]
                for key in HITL_PRIVATE_ROUTING_KEYS:
                    if match.get(key):
                        decision[key] = match[key]
                    else:
                        decision.pop(key, None)
                if match.get('guardrail_type'):
                    decision['guardrail_type'] = match['guardrail_type']
            hydrated.append(decision)
        return hydrated

    @classmethod
    def _hitl_resume_targets_checkpoint(
        cls, input_data: dict, interrupt_value: dict,
    ) -> bool:
        """Validate identity-bearing resumes against the paused checkpoint.

        Historical scalar resume payloads carry no invocation identity and
        remain supported. Once a caller supplies ``hitl_decisions``, however,
        at least one decision must match the checkpoint's public interrupt id
        (or an unambiguous legacy tool-call id). This prevents a stale action
        from being consumed by a newer guardrail on the same child thread.
        """
        decisions = (
            input_data.get('hitl_decisions')
            or input_data.get('mcp_auth_decisions')
        )
        if not isinstance(decisions, list) or not decisions:
            return True
        checkpoint_interrupt = interrupt_value
        if not isinstance(interrupt_value.get('pending'), list):
            checkpoint_interrupt = {'pending': [interrupt_value]}
        return bool(cls._hydrate_parallel_hitl_decisions(
            decisions, checkpoint_interrupt,
        ))

    # Internal payload keys that must never leak to the UI/transport layer.
    _HITL_INTERNAL_KEYS = (
        'tool_args_raw', '_pending_messages',
        '_source_node_name',
        '_parent_tool_name', '_parent_tool_args', '_parent_tool_call_id',
        *HITL_PRIVATE_ROUTING_KEYS,
        'nested_config',
    )

    @classmethod
    def _strip_hitl_ui_keys(cls, interrupts: list) -> list:
        """Drop internal-only keys from each interrupt before returning to caller.

        Internal keys (captured intermediate messages, nested resume config,
        parent-tool back-references) are needed by the resume path but must not
        be serialized to the indexer/UI.
        """
        cleaned = []
        for entry in interrupts:
            if not isinstance(entry, dict):
                continue
            cleaned.append({
                k: v for k, v in entry.items()
                if k not in cls._HITL_INTERNAL_KEYS
            })
        return cleaned

    @staticmethod
    def _extract_last_ai_message_dict(pending_msgs_dicts: list) -> Optional[dict]:
        """Return the last serialized AIMessage dict from captured pending messages.

        Used to rebuild the synthetic N-tool-call completion on a parallel
        sub-agent resume — that AIMessage owns all the fanned-out Application
        tool_calls. Returns None when none is present.
        """
        if not pending_msgs_dicts:
            return None
        for i in range(len(pending_msgs_dicts) - 1, -1, -1):
            msg_dict = pending_msgs_dicts[i]
            if isinstance(msg_dict, dict) and msg_dict.get('type') == 'ai':
                return msg_dict
        return None

    @staticmethod
    def _is_stale_sensitive_tool_interrupt(
        hitl_interrupt: Optional[dict],
        hitl_resume_ctx: Optional[dict],
        is_execution_finished: bool,
    ) -> bool:
        """Ignore only the previously resumed sensitive-tool interrupt.

        After a sensitive-tool resume completes, LangGraph can still expose the
        old interrupt payload in the finished checkpoint state. We should ignore
        that stale interrupt, but we must not suppress a new sensitive-tool
        interrupt raised later in the same resumed turn.
        """
        if not (hitl_interrupt and hitl_resume_ctx and is_execution_finished):
            return False

        if hitl_interrupt.get('guardrail_type') not in ('sensitive_tool', 'clarifying_question', 'credential_form'):
            return False

        interrupt_id = str(hitl_interrupt.get('interrupt_id') or '').strip()
        resumed_interrupt_id = str(hitl_resume_ctx.get('interrupt_id') or '').strip()
        if interrupt_id and resumed_interrupt_id:
            return interrupt_id == resumed_interrupt_id

        # Legacy checkpoints may predate per-invocation interrupt ids. Retain
        # the old tool-and-arguments fallback only for those checkpoints.
        interrupt_tool_name = str(hitl_interrupt.get('tool_name') or '').strip()
        resumed_tool_name = str(hitl_resume_ctx.get('tool_name') or '').strip()
        if not interrupt_tool_name or interrupt_tool_name != resumed_tool_name:
            return False

        interrupt_args = hitl_interrupt.get('tool_args_raw') or hitl_interrupt.get('tool_args') or {}
        resumed_args = hitl_resume_ctx.get('tool_args') or {}
        return args_match_normalized(interrupt_args, resumed_args)

    @classmethod
    def _restore_pending_for_resume(cls, resume_ctx: dict, hitl_interrupt: dict) -> None:
        """Put the sibling tool messages captured before the pause, and the AIMessage that issued the paused call,
        on ``resume_ctx`` so the LLM node re-issues that call without a new LLM turn."""
        pending_msgs_dicts = hitl_interrupt.get('_pending_messages') or []
        if not pending_msgs_dicts:
            return
        trimmed = cls._trim_pending_messages(pending_msgs_dicts)
        if trimmed:
            resume_ctx['pending_messages'] = trimmed
        tool_args = resume_ctx.get('tool_args')
        original_ai_dict = cls._extract_original_ai_message(
            pending_msgs_dicts, tool_name=resume_ctx.get('tool_name', ''),
            tool_args=tool_args if isinstance(tool_args, dict) else {},
        )
        if original_ai_dict is not None:
            resume_ctx['original_ai_message'] = original_ai_dict

    @staticmethod
    def _trim_pending_messages(pending_msgs_dicts: list[dict]) -> list[dict]:
        """Remove the trailing AIMessage that triggered the sensitive tool.

        The messages captured by the sensitive-tool guard include the AIMessage
        whose tool_call caused the interrupt.  On resume, this is replaced by
        the synthetic AIMessage from ``_hitl_resume_context``, so we must not
        inject the original to avoid duplicate / orphaned tool-call IDs.

        Additionally, any ToolMessages that belong to incomplete tool_calls in
        the trailing AIMessage are kept (they are results of non-sensitive
        sibling tools that already executed successfully).
        """
        if not pending_msgs_dicts:
            return []

        def _msg_type(message_dict: dict) -> str:
            if not isinstance(message_dict, dict):
                return ''
            if 'type' in message_dict and isinstance(message_dict.get('data'), dict):
                return message_dict.get('type', '')
            return message_dict.get('type', '')

        def _msg_data(message_dict: dict) -> dict:
            if not isinstance(message_dict, dict):
                return {}
            data = message_dict.get('data')
            return data if isinstance(data, dict) else message_dict

        def _tool_calls(message_dict: dict) -> list[dict]:
            data = _msg_data(message_dict)
            tool_calls = data.get('tool_calls', [])
            return tool_calls if isinstance(tool_calls, list) else []

        def _tool_call_id(message_dict: dict) -> str:
            data = _msg_data(message_dict)
            value = data.get('tool_call_id', '')
            return value if isinstance(value, str) else ''

        # Walk backwards to find the last AI message.
        last_ai_idx = None
        for i in range(len(pending_msgs_dicts) - 1, -1, -1):
            msg_type = _msg_type(pending_msgs_dicts[i])
            if msg_type == 'ai':
                last_ai_idx = i
                break

        if last_ai_idx is None:
            # No AIMessage found — return everything as-is.
            return list(pending_msgs_dicts)

        # Keep everything before the last AIMessage.  ToolMessages that follow
        # (results of sibling tool_calls in the same batch) are kept too — they
        # are valid results that should be visible to the LLM.
        result = list(pending_msgs_dicts[:last_ai_idx])

        # Collect ToolMessages that follow the last AIMessage (sibling results).
        last_ai_tool_call_ids: set = set()
        for tc in _tool_calls(pending_msgs_dicts[last_ai_idx]):
            tc_id = tc.get('id', '')
            if tc_id:
                last_ai_tool_call_ids.add(tc_id)

        # If there are completed sibling ToolMessages, we must keep the AIMessage
        # (since ToolMessages require a matching AIMessage).  Only remove the
        # AIMessage when ALL its ToolMessages are missing (common single-tool case).
        sibling_tool_msgs = [
            msg for msg in pending_msgs_dicts[last_ai_idx + 1:]
            if _msg_type(msg) == 'tool' and _tool_call_id(msg) in last_ai_tool_call_ids
        ]
        if sibling_tool_msgs:
            # Keep the AIMessage and its completed siblings.
            result.append(pending_msgs_dicts[last_ai_idx])
            result.extend(sibling_tool_msgs)

        return result

    @staticmethod
    def _extract_original_ai_message(
        pending_msgs_dicts: list[dict],
        tool_name: str,
        tool_args: dict,
    ) -> dict | None:
        """Find the AIMessage dict that triggered the sensitive tool.

        Anthropic Extended Thinking responses carry signed ``thinking`` blocks
        in the AIMessage ``content``. The trim/synthesize path drops these
        blocks, breaking Anthropic's stateless reasoning continuity contract
        on resume. Return the matching AIMessage dict so the LLM node can
        reuse it as the completion (preserving thinking blocks) instead of
        constructing an empty synthetic AIMessage.

        Returns None when no AIMessage with a matching tool_call is found.
        """
        if not pending_msgs_dicts or not tool_name:
            return None

        target_args = tool_args if isinstance(tool_args, dict) else {}

        def _msg_type(d: dict) -> str:
            if not isinstance(d, dict):
                return ''
            return d.get('type', '')

        def _msg_data(d: dict) -> dict:
            data = d.get('data') if isinstance(d, dict) else None
            return data if isinstance(data, dict) else (d if isinstance(d, dict) else {})

        for i in range(len(pending_msgs_dicts) - 1, -1, -1):
            msg_dict = pending_msgs_dicts[i]
            if _msg_type(msg_dict) != 'ai':
                continue
            data = _msg_data(msg_dict)
            tool_calls = data.get('tool_calls') or []
            if not isinstance(tool_calls, list):
                continue
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tc_name = tc.get('name', '')
                tc_args = tc.get('args', {}) if isinstance(tc.get('args'), dict) else {}
                if tc_name == tool_name and args_match_normalized(tc_args, target_args):
                    return msg_dict
            # ask_user normalizes option defaults and adds question IDs before
            # persisting its interrupt. The original Auto message still owns
            # the signed run binding. Preserve it for the existing unique-name
            # resume matcher instead of synthesizing an unbound tool call.
            same_name = [tc for tc in tool_calls if isinstance(tc, dict)
                         and tc.get('name') == tool_name]
            if tool_name == 'ask_user' and len(same_name) == 1 and (data.get('response_metadata') or {}).get('elitea_routing'):
                return msg_dict
            # Stop walking past the last AIMessage; earlier AIs are not relevant.
            return None
        return None

    @staticmethod
    def _is_hitl_resume(input_data: dict) -> bool:
        """Check if the input represents an HITL resume action."""
        if not isinstance(input_data, dict):
            return False

        if input_data.get('hitl_resume') is True:
            return True

        if input_data.get('mcp_auth_resume') is True:
            return True

        # Parallel multi-interrupt resume: a list of per-child decisions.
        if isinstance(input_data.get('hitl_decisions'), list) and input_data['hitl_decisions']:
            return True

        if isinstance(input_data.get('mcp_auth_decisions'), list) and input_data['mcp_auth_decisions']:
            return True

        action = input_data.get('hitl_action') or input_data.get('action')
        if not isinstance(action, str):
            return False

        normalized_action = action.strip().lower()
        # 'block_with_comment' / 'reject_with_comment' (issue #5318) are reject
        # variants that carry a free-text note; they must be recognized as a
        # resume so a caller that sends only the action (no explicit
        # hitl_resume flag) still routes to the resume path.
        return normalized_action in {
            'approve', 'reject', 'edit', 'block_with_comment', 'reject_with_comment',
            'answer', 'created', 'cancel',
        }

    @staticmethod
    def _is_parallel_reconcile(input_data) -> bool:
        """True when this invocation is a parked-parent reconcile pass (#4993).

        pylon_main re-invokes the parked parent with a ``parallel_reconcile``
        marker (the reconcile epoch id) once every child sub-agent task is
        terminal. The payload carries no message body, so — like an HITL resume
        — it must bypass the empty-input guard and route to the reconcile
        branch instead of starting a fresh turn.
        """
        if not isinstance(input_data, dict):
            return False
        return bool(input_data.get('parallel_reconcile'))

    @staticmethod
    def _extract_hitl_resume(input_data: dict) -> dict:
        """
        Extract HITL resume payload from input.

        Expected input format:
        {
            "hitl_resume": True,
            "hitl_action": "approve" | "reject" | "edit",
            "hitl_value": "edited text..."  # only for edit action
        }

        Returns dict suitable for Command(resume=...).
        """
        decisions = input_data.get("hitl_decisions") or input_data.get("mcp_auth_decisions")
        single_decision = (
            decisions[0]
            if isinstance(decisions, list)
            and len(decisions) == 1
            and isinstance(decisions[0], dict)
            else None
        )

        # The UI uses the routed decision-list shape whenever the backend
        # exposes ``hitl_interrupts``.  A normal sensitive-tool pause can be
        # represented there as a one-item list, with no top-level action.  Treat
        # that unambiguous shape as the scalar resume too; otherwise the missing
        # action falls through to the historical ``approve`` default and executes
        # a tool the user explicitly rejected.
        action = (
            input_data.get("hitl_action")
            or input_data.get("mcp_auth_action")
            or input_data.get("action")
        )
        if not action and single_decision is not None:
            action = single_decision.get("action")
        action = action or "approve"

        value = input_data.get("hitl_value")
        if value is None:
            if "value" in input_data:
                value = input_data.get("value")
            elif single_decision is not None:
                value = single_decision.get("value", "")
            else:
                value = ""

        resume = {
            "action": action,
            "value": value,
        }

        # Parallel multi-interrupt resume (issue #4993): carry the per-child
        # decision map through so __perform_tool_calling can route each
        # approve/reject back to the correct paused sub-agent.
        if isinstance(decisions, list) and decisions:
            resume["hitl_decisions"] = decisions

        return resume

    def _is_at_static_interrupt(self, checkpoint_state) -> bool:
        """Check if the graph is paused at a compile-time static interrupt.

        Static interrupts are configured via interrupt_before / interrupt_after
        at graph compilation time. When the graph pauses at one of these nodes,
        it must be resumed with invoke(None, config) — passing input would
        restart the graph from the beginning.

        For interrupt_before: state.next contains the node about to run,
        which IS in interrupt_before_nodes — direct match.
        For interrupt_after: state.next contains the SUCCESSOR of the node
        that just completed. We match it against the pre-computed
        _interrupt_after_successors set (built from YAML transitions in
        create_graph). This prevents misclassifying a crashed run as a
        static interrupt just because interrupt_after is configured.
        """
        if any(n in self.interrupt_before_nodes for n in checkpoint_state.next):
            return True
        if self._interrupt_after_successors and any(
            n in self._interrupt_after_successors for n in checkpoint_state.next
        ):
            return True
        return False

    def _clear_stale_checkpoint(self, config: RunnableConfig, checkpoint_state) -> None:
        """Remove stale messages and flags from a previous checkpoint.

        Called before starting a fresh turn when a checkpoint exists
        (either completed or interrupted). Prevents the add_messages
        reducer from appending new input on top of old state.
        """
        values = checkpoint_state.values
        # Remove-all instead of per-ID removal: another run may have rewritten the thread since this read
        updates = {'messages': [RemoveMessage(id=REMOVE_ALL_MESSAGES)]} if values.get('messages') else {}
        # A previous turn's tool outcome must not leak into a condition evaluated
        # before this turn has called a tool of its own.
        for key in ('hitl_decisions', '_pipeline_blocked', 'context_info', TOOL_OUTCOMES_KEY, LAST_TOOL_OUTCOME_KEY):
            if values.get(key):
                updates[key] = None
        if updates:
            logger.info(f"[CHECKPOINT] Clearing stale checkpoint keys: {sorted(updates)}")
            self.update_state(config, updates)

    @staticmethod
    def _inject_deferred_chat_history(input: dict, deferred_history: list | None) -> None:
        """Convert deferred chat_history into input['messages'].

        When a checkpoint existed at decision time, chat_history was stashed
        instead of being converted. Now that the checkpoint has been cleared,
        we need this history as messages so the LLM has full conversation
        context for the new turn.
        """
        if deferred_history and not input.get('messages'):
            input['messages'] = [convert_dict_to_message(msg) for msg in deferred_history]

    def _handle_graph_recursion_error(
            self,
            config: RunnableConfig,
            thread_id: str,
            current_recursion_limit: int,
    ) -> dict:
        """Handle GraphRecursionError by returning a soft-boundary response."""
        config_state = self.get_state(config)
        is_execution_finished = False

        friendly_output = (
            f"Tool step limit {current_recursion_limit} reached for this run. You can continue by sending another "
            "message or refining your request."
        )

        result_with_state: dict[str, Any] = {
            "output": friendly_output,
            "thread_id": thread_id,
            "execution_finished": is_execution_finished,
            "tool_execution_limit_reached": True,
        }

        if hasattr(config_state, "values") and config_state.values:
            for key, value in config_state.values.items():
                if key != "output":
                    result_with_state[key] = value

        return result_with_state

def merge_subgraphs(parent_yaml: str, registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Merge subgraphs into parent graph by flattening YAML structures.

    This function implements the complete flattening approach:
    1. Parse parent YAML
    2. Detect subgraph nodes
    3. Recursively flatten subgraphs
    4. Merge states, nodes, interrupts, and transitions
    5. Return single unified graph definition

    Args:
        parent_yaml: YAML string of parent graph
        registry: Global subgraph registry

    Returns:
        Dict containing flattened graph definition
    """
    import copy

    # Parse parent YAML
    parent_def = yaml.safe_load(parent_yaml)

    # Check if already flattened (prevent infinite recursion)
    if parent_def.get('_flattened', False):
        return parent_def

    # Find subgraph nodes in parent
    subgraph_nodes = []
    regular_nodes = []

    for node in parent_def.get('nodes', []):
        if node.get('type') == 'subgraph' or node.get('type') == 'pipeline':
            subgraph_nodes.append(node)
        else:
            regular_nodes.append(node)

    # If no subgraphs, return as-is
    if not subgraph_nodes:
        parent_def['_flattened'] = True
        return parent_def

    # Start with parent state and merge subgraph states
    merged_state = copy.deepcopy(parent_def.get('state', {}))
    merged_nodes = copy.deepcopy(regular_nodes)
    merged_interrupts_before = set(parent_def.get('interrupt_before', []))
    merged_interrupts_after = set(parent_def.get('interrupt_after', []))
    all_tools = []

    # Track node remapping for transition rewiring
    node_mapping = {}  # subgraph_node_id -> actual_internal_node_id

    # Process each subgraph
    for subgraph_node in subgraph_nodes:
        # Support both 'tool' and 'subgraph' fields for subgraph name
        subgraph_name = subgraph_node.get('tool') or subgraph_node.get('subgraph')
        subgraph_node_id = subgraph_node['id']

        if subgraph_name not in registry:
            logger.warning(f"Subgraph '{subgraph_name}' not found in registry")
            continue

        # Get subgraph definition
        subgraph_entry = registry[subgraph_name]
        subgraph_yaml = subgraph_entry['yaml']
        subgraph_tools = subgraph_entry.get('tools', [])

        # Recursively flatten the subgraph (in case it has nested subgraphs)
        subgraph_def = merge_subgraphs(subgraph_yaml, registry)

        # Collect tools from subgraph
        all_tools.extend(subgraph_tools)

        # Merge state (union of all fields)
        for field_name, field_type in subgraph_def.get('state', {}).items():
            if field_name not in merged_state:
                merged_state[field_name] = field_type
            elif merged_state[field_name] != field_type:
                logger.warning(f"State field '{field_name}' type mismatch: {merged_state[field_name]} vs {field_type}")

        # Map subgraph node to its entry point
        subgraph_entry_point = subgraph_def.get('entry_point')
        if subgraph_entry_point:
            node_mapping[subgraph_node_id] = subgraph_entry_point
            logger.debug(f"Mapped subgraph node '{subgraph_node_id}' to entry point '{subgraph_entry_point}'")

        # Add subgraph nodes without prefixing (keep original IDs)
        for sub_node in subgraph_def.get('nodes', []):
            # Keep original node ID - no prefixing
            new_node = copy.deepcopy(sub_node)
            merged_nodes.append(new_node)

        # Handle the original subgraph node's transition - apply it to nodes that end with END
        original_transition = subgraph_node.get('transition')
        if original_transition and original_transition != 'END' and original_transition != END:
            # Find nodes in this subgraph that have END transitions and update them
            for node in merged_nodes:
                # Check if this is a node from the current subgraph by checking if it was just added
                # and has an END transition
                if node.get('transition') == 'END' and node in subgraph_def.get('nodes', []):
                    node['transition'] = original_transition

        # Merge interrupts without prefixing (keep original names)
        for interrupt in subgraph_def.get('interrupt_before', []):
            merged_interrupts_before.add(interrupt)  # No prefixing
        for interrupt in subgraph_def.get('interrupt_after', []):
            merged_interrupts_after.add(interrupt)  # No prefixing

    # Handle entry point - keep parent's unless it's a subgraph node
    entry_point = parent_def.get('entry_point')
    logger.debug(f"Original entry point: {entry_point}")
    logger.debug(f"Node mapping: {node_mapping}")
    if entry_point in node_mapping:
        # Parent entry point is a subgraph, redirect to subgraph's entry point
        old_entry_point = entry_point
        entry_point = node_mapping[entry_point]
        logger.debug(f"Entry point changed from {old_entry_point} to {entry_point}")
    else:
        logger.debug(f"Entry point {entry_point} not in node mapping, keeping as-is")

    # Rewrite transitions in regular nodes that point to subgraph nodes
    for node in merged_nodes:
        # Handle direct transitions
        if 'transition' in node:
            transition = node['transition']
            if transition in node_mapping:
                node['transition'] = node_mapping[transition]

        # Handle conditional transitions
        if 'condition' in node:
            condition = node['condition']
            if 'conditional_outputs' in condition:
                new_outputs = []
                for output in condition['conditional_outputs']:
                    if output in node_mapping:
                        new_outputs.append(node_mapping[output])
                    else:
                        new_outputs.append(output)
                condition['conditional_outputs'] = new_outputs

            if 'default_output' in condition:
                default = condition['default_output']
                if default in node_mapping:
                    condition['default_output'] = node_mapping[default]

            # Update condition_definition Jinja2 template to replace subgraph node references
            if 'condition_definition' in condition:
                condition_definition = condition['condition_definition']
                # Replace subgraph node references in the Jinja2 template
                for subgraph_node_id, subgraph_entry_point in node_mapping.items():
                    condition_definition = condition_definition.replace(subgraph_node_id, subgraph_entry_point)
                condition['condition_definition'] = condition_definition

        # Handle decision nodes
        if 'decision' in node:
            decision = node['decision']
            # Update decision.nodes list to replace subgraph node references
            if 'nodes' in decision:
                new_nodes = []
                for decision_node in decision['nodes']:
                    if decision_node in node_mapping:
                        new_nodes.append(node_mapping[decision_node])
                    else:
                        new_nodes.append(decision_node)
                decision['nodes'] = new_nodes

            # Update decision.default_output to replace subgraph node references
            if 'default_output' in decision:
                default_output = decision['default_output']
                if default_output in node_mapping:
                    decision['default_output'] = node_mapping[default_output]

    # Build final flattened definition
    flattened = {
        'name': parent_def.get('name', 'FlattenedGraph'),
        'state': merged_state,
        'nodes': merged_nodes,
        'entry_point': entry_point,
        '_flattened': True,
        '_all_tools': all_tools  # Store tools for later collection
    }

    # Add interrupts if present
    if merged_interrupts_before:
        flattened['interrupt_before'] = list(merged_interrupts_before)
    if merged_interrupts_after:
        flattened['interrupt_after'] = list(merged_interrupts_after)

    return flattened


def detect_and_flatten_subgraphs(yaml_schema: str) -> tuple[str, list]:
    """
    Detect subgraphs in YAML and flatten them if found.

    Returns:
        tuple: (flattened_yaml_string, collected_tools)
    """
    # Parse to check for subgraphs
    schema_dict = yaml.safe_load(yaml_schema)
    subgraph_nodes = [
        node for node in schema_dict.get('nodes', [])
        if node.get('type') == 'subgraph' or node.get('type') == 'pipeline'
    ]

    if not subgraph_nodes:
        return yaml_schema, []

    # Check if all required subgraphs are available in registry
    missing_subgraphs = []
    for node in subgraph_nodes:
        # Support both 'tool' and 'subgraph' fields for subgraph name
        # Don't clean the string - registry keys use original names
        subgraph_name = node.get('tool') or node.get('subgraph')
        if subgraph_name and subgraph_name not in SUBGRAPH_REGISTRY:
            missing_subgraphs.append(subgraph_name)

    if missing_subgraphs:
        logger.warning(f"Cannot flatten - missing subgraphs: {missing_subgraphs}")
        return yaml_schema, []

    # Flatten the graph
    flattened_def = merge_subgraphs(yaml_schema, SUBGRAPH_REGISTRY)

    # Extract tools
    all_tools = flattened_def.pop('_all_tools', [])

    # Convert back to YAML
    flattened_yaml = yaml.dump(flattened_def, default_flow_style=False)

    return flattened_yaml, all_tools


def validate_agent_mappings(node) -> dict:
    """Validate that agent nodes have the required input_mapping parameters."""
    input_mapping = node.get('input_mapping',
                             {'messages': {'type': 'variable', 'value': 'messages'}})
    # Only task is required for sub-agent invocation. chat_history is accepted
    # for persisted pipeline compatibility, but Application ignores it.
    required_agent_params = {'task'}
    provided_params = set(input_mapping.keys())
    missing_params = required_agent_params - provided_params
    if missing_params:
        raise ToolException(
            f"Agent node '{clean_string(node['id'])}' is missing required input_mapping parameters: {missing_params}. "
            f"Required: {required_agent_params}, Provided: {provided_params}"
        )
    return input_mapping
