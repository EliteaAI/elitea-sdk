import builtins
import copy
import json
import logging
import re
from uuid import uuid4
from pydantic import create_model, Field, JsonValue
from typing import Tuple, TypedDict, Any, Optional, Annotated
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.graph import add_messages

from ...runtime.langchain.constants import ELITEA_RS, PRINTER_NODE_RS, RUN_AGENT_ANSWER_NOTE_START
from ...runtime.utils import safe_templates

logger = logging.getLogger(__name__)

# Max chars of a tool result rendered into the INFO summary line. The full body
# is never logged at INFO — a tool (esp. MCP) can return megabytes and flood logs.
TOOL_RESULT_PREVIEW_CHARS = 500

# Tool implementations may legitimately complete without output, but strict
# OpenAI-compatible gateways (notably customer-hosted Databricks models) reject
# an empty ``role=tool`` message before the model can continue. These strings are
# deliberately provider-neutral and deterministic: they describe the outcome
# without inventing tool data or encouraging a retry.
EMPTY_SUCCESSFUL_TOOL_RESULT_CONTENT = (
    "The tool completed successfully but returned no content."
)
EMPTY_ERROR_TOOL_RESULT_CONTENT = (
    "The tool execution failed but returned no error details."
)


def add_answer_note(answer: Any, note: Optional[str]) -> Any:
    """The answer with the note for the calling model; an empty answer stays empty, so it is still reported as such."""
    return f'{answer}{note}' if note and str(answer).strip() else answer


def remove_answer_note(text: str) -> str:
    """The text without the note add_answer_note put at its end."""
    return text.rsplit(RUN_AGENT_ANSWER_NOTE_START, 1)[0]


def tool_result_summary(node_name, tool_name, toolkit_id, tool_result, label='response'):
    # Bounded one-liner: identity + size + type + capped preview. Never the full body.
    try:
        rendered = tool_result if isinstance(tool_result, str) else str(tool_result)
    except Exception:
        rendered = f'<unrenderable {type(tool_result).__name__}>'
    size = len(rendered)
    preview = rendered[:TOOL_RESULT_PREVIEW_CHARS]
    suffix = f'…(truncated, {size} chars total)' if size > TOOL_RESULT_PREVIEW_CHARS else ''
    tk = f" toolkit={toolkit_id}" if toolkit_id is not None else ''
    return (f"ToolNode '{node_name}' tool '{tool_name}'{tk} {label}: "
            f"{size} chars ({type(tool_result).__name__}); preview: {preview}{suffix}")


def log_tool_result(node_logger, node_name, tool_name, toolkit_id, tool_result, label='response'):
    # INFO = bounded summary; full body only at DEBUG (capped) for deep debugging.
    node_logger.info(tool_result_summary(node_name, tool_name, toolkit_id, tool_result, label))
    if node_logger.isEnabledFor(logging.DEBUG):
        body = tool_result if isinstance(tool_result, str) else str(tool_result)
        node_logger.debug("ToolNode '%s' full %s: %s", node_name, label, body[:100_000])


def _hitl_decisions_reducer(current: list | None, update: list | None) -> list:
    """Reducer for the ``hitl_decisions`` state field.

    * Sending a ``list`` **appends** to the existing decisions.
    * Sending ``None`` **clears** all decisions (fresh turn).
    """
    if update is None:
        return []
    return (current or []) + update


def _parallel_tasks_reducer(current: dict | None, update: dict | None) -> dict:
    """Reducer for the ``parallel_tasks`` state field (parallel sub-agent dispatch).

    Holds the child-task coordination records the parent writes when it PARKS a
    parallel ``Application`` fan-out (Track 2, issue #4993): a per-``tool_call_id``
    map of small specs (child thread_id, name, args, index) — NOT child
    transcripts. pylon_main reads these on the parked parent's terminal event to
    launch the durable children; the reconcile re-invocation reads each child's
    OWN Postgres checkpoint for output.

    * Sending a ``dict`` **merges** per-key into the existing map.
    * Sending ``None`` **clears** the map (epoch reconciled / fresh turn).
    """
    if update is None:
        return {}
    merged = dict(current or {})
    merged.update(update)
    return merged


# Reducer for the ``tool_outcomes`` state field (issue #6171): a per-node map of
# serialised ``ToolOutcome`` envelopes, written by every ``FunctionTool`` node so a
# pipeline can branch on a typed status instead of substring-matching the message
# history. Same merge-per-key / clear-on-None shape as ``_parallel_tasks_reducer``.
_tool_outcomes_reducer = _parallel_tasks_reducer


def _normalize_for_args_match(value: Any) -> Any:
    """Recursively normalize a value for HITL tool-args equality.

    Handles type drift introduced by JSON round-tripping through LangGraph
    checkpoints / interrupt payloads:

    * ``int`` and ``float`` are coerced to ``float`` so ``1`` matches ``1.0``.
    * ``bool`` is preserved (NOT coerced) so ``True`` does not match ``1.0``.
    * Tuples are normalized as lists.
    * Dict items with ``None`` values are dropped so a missing key matches an
      explicit ``None`` (the LLM and the checkpoint commonly disagree on this).
    * Other primitives are passed through.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        return {
            k: _normalize_for_args_match(v)
            for k, v in value.items()
            if v is not None
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_for_args_match(v) for v in value]
    return value


def args_match_normalized(args_a: dict, args_b: dict) -> bool:
    """Compare tool args with semantic equality across JSON round-trips.

    This is shared by HITL resume matchers in both the runtime LLMNode and
    the graph-level resume orchestrator. Semantic equivalences guaranteed:

    * ``int`` vs ``float`` (e.g. ``1`` vs ``1.0``) — equal.
    * Dict key ordering — irrelevant.
    * Missing key vs explicit ``None`` — equal.
    * Tuple vs list — equal when elements match.
    * ``bool`` is NOT coerced to numeric — ``True`` does not match ``1``.

    Returns ``False`` for non-JSON-serializable mismatches.
    """
    if args_a is args_b:
        return True
    if not args_a and not args_b:
        return True
    try:
        norm_a = _normalize_for_args_match(args_a or {})
        norm_b = _normalize_for_args_match(args_b or {})
        # Use stable JSON serialization for the comparison: it correctly
        # distinguishes bool (``true``/``false``) from numerics (``1.0``)
        # while matching across int/float coercion done above.
        return (
            json.dumps(norm_a, sort_keys=True, default=str)
            == json.dumps(norm_b, sort_keys=True, default=str)
        )
    except (TypeError, ValueError):
        return False


def extract_text_from_completion(completion) -> str:
    """Extract text content from LLM completion, handling both string and list formats.

    For thinking-enabled models (like Claude with extended thinking or OpenAI reasoning models),
    completion.content can be a list of content blocks. This function extracts the text blocks and
    bare-string items (thinking Claude's answer) and joins them with blank lines.

    Supported formats:
    - Anthropic: {type: "text", text: "..."} and {type: "thinking", thinking: "..."}
    - OpenAI reasoning: {type: "text", text: "..."} and {type: "reasoning", reasoning: "..."}

    Args:
        completion: LLM completion object with content attribute

    Returns:
        str: Extracted text content (never a list)
    """
    if not hasattr(completion, 'content'):
        return ""

    content = completion.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                # Thinking Claude returns the answer as a bare string beside the thinking block (#7902);
                # its empty '' placeholder is skipped.
                if block:
                    parts.append(block)
            elif isinstance(block, dict) and block.get('type') == 'text':
                parts.append(block.get('text', ''))
            elif not isinstance(block, dict) and getattr(block, 'type', None) == 'text':
                parts.append(getattr(block, 'text', ''))
        return '\n\n'.join(parts)
    return str(content) if content else ""


def _find_json_bounds(json_string: str) -> Tuple[int, int] | Tuple[None, None]:
    stack = []
    json_start = None

    for i, char in enumerate(json_string):
        if char == '{':
            if not stack:
                json_start = i
            stack.append(char)
        elif char == '}':
            if stack:
                stack.pop()
                if not stack:
                    return json_start, i + 1

    return None, None


def extract_json_content(text: str) -> dict | list:
    """Extract JSON (object or array) from text that may have markdown fences.

    Handles:
    - Markdown code fences (```json ... ``` or ``` ... ```)
    - Plain JSON objects and arrays
    - Text with embedded JSON
    """
    fence_match = re.search(r'```(?:json)?\s*\n(.*?)\n\s*```', text, re.DOTALL)
    clean = fence_match.group(1).strip() if fence_match else text.strip()

    try:
        return json.loads(clean)
    except (json.JSONDecodeError, ValueError):
        pass

    # Repair: body-only object. Anthropic extended thinking disables assistant
    # prefill, so the model emits '"key": val, ...}' without its leading '{'.
    # Must run BEFORE _find_json_bounds — otherwise a nested list-mapping shape
    # like '"question": [{"id": 1}], "rs": null}' has _find_json_bounds grab
    # the inner '{...}' and silently return the wrong object.
    # Gated on startswith('"') so plain embedded JSON ('Here: {"a": 1}') is not
    # pre-empted.
    stripped = clean.strip()
    if stripped.startswith('"') and stripped.endswith('}'):
        try:
            return json.loads('{' + stripped)
        except (json.JSONDecodeError, ValueError):
            pass

    json_start, json_end = _find_json_bounds(clean)
    if json_start is not None:
        try:
            return json.loads(clean[json_start:json_end])
        except (json.JSONDecodeError, ValueError):
            pass

    arr_start = clean.find('[')
    if arr_start != -1:
        depth = 0
        for i in range(arr_start, len(clean)):
            if clean[i] == '[':
                depth += 1
            elif clean[i] == ']':
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(clean[arr_start:i + 1])
                    except (json.JSONDecodeError, ValueError):
                        pass
                    break

    raise ValueError('Cannot extract JSON from text')


def normalize_null_tool_call_ids(message: AIMessage) -> AIMessage:
    """Repair provider-supplied null ``tool_calls[].id`` in place (#5750).

    LangChain's ``default_tool_parser`` and ``langchain_anthropic``'s
    ``extract_tool_calls`` set ``id`` to ``None`` (never absent) when the raw
    provider payload lacks a usable id, which later crashes
    ``ToolMessage(tool_call_id=None)`` construction. Synthesizes a fresh,
    unique ``synth_`` id per falsy id — never a shared placeholder, so
    multiple repaired calls in one turn don't collide in id-keyed dispatch.

    Anthropic-style list ``content`` positionally pairs each repaired
    ``tool_calls[i]`` with the i-th ``tool_use`` content block (skipping
    other block types), since ``langchain_anthropic`` matches those blocks
    to ``tool_calls`` by id equality and would otherwise emit a duplicate
    ``tool_use`` block for the still-null one.
    """
    tool_calls = getattr(message, 'tool_calls', None)
    if not tool_calls:
        return message

    tool_use_blocks = None
    if isinstance(message.content, list):
        tool_use_blocks = [
            block for block in message.content
            if isinstance(block, dict) and block.get('type') == 'tool_use'
        ]

    for i, tool_call in enumerate(tool_calls):
        if tool_call.get('id'):
            continue
        new_id = f"synth_{uuid4().hex[:24]}"
        tool_call['id'] = new_id
        if tool_use_blocks is not None and i < len(tool_use_blocks) and not tool_use_blocks[i].get('id'):
            tool_use_blocks[i]['id'] = new_id

    return message


def prepare_messages_for_model(messages: list[AnyMessage], *, model: Any = None) -> list[AnyMessage]:
    """Return a provider-safe, non-mutating projection of message history.

    Empty tool output is a valid application result, but it is not a portable
    provider message: some OpenAI-compatible endpoints reject empty tool-message
    content with HTTP 400. Repair only that wire-level ambiguity, immediately
    before model invocation. The original ToolMessage remains untouched for
    checkpointing, UI rendering, and audit, while ``model_copy`` preserves the
    call id, status, name, artifact, and provider metadata on the outbound copy.

    Blank text blocks are removed by ChatAnthropic before serialization. Treat
    a result consisting only of those blocks as empty too. For Databricks model
    IDs, render other block types as JSON text: LiteLLM's Anthropic-to-OpenAI
    adapter (1.83.14) otherwise silently drops document/search-result blocks,
    including the entire tool result when no text/image remains. Native rich
    content for other providers and JSON-looking strings are left intact.

    Assistant messages are intentionally outside this contract. In particular,
    an AIMessage with empty content and non-empty tool_calls is a valid provider
    response and must remain byte-for-byte unchanged.
    """
    prepared = list(messages)
    repaired_count = 0
    converted_count = 0
    target = getattr(model, 'bound', model)
    model_name = target if isinstance(target, str) else (
        getattr(target, 'model', None) or getattr(target, 'model_name', '')
    )
    is_databricks = isinstance(model_name, str) and 'databricks' in model_name.lower()

    for index, message in enumerate(messages):
        if not isinstance(message, ToolMessage):
            continue

        content = message.content
        if isinstance(content, list):
            blocks = []
            for block in content:
                if isinstance(block, str) and not block.strip():
                    continue
                if isinstance(block, dict):
                    text = block.get('text')
                    if block.get('type') == 'text' and isinstance(text, str) and not text.strip():
                        continue
                    if is_databricks and (
                        block.get('type') not in {'text', 'image', 'image_url'}
                        or (block.get('type') == 'text' and not isinstance(text, str))
                    ):
                        block = {'type': 'text', 'text': json.dumps(block, ensure_ascii=False)}
                        converted_count += 1
                blocks.append(block)
            content = blocks
        is_empty = (
            content is None
            or (isinstance(content, str) and not content.strip())
            or (isinstance(content, list) and not content)
        )
        if not is_empty:
            if content != message.content:
                prepared[index] = message.model_copy(update={'content': content})
            continue

        replacement = (
            EMPTY_ERROR_TOOL_RESULT_CONTENT
            if getattr(message, 'status', 'success') == 'error'
            else EMPTY_SUCCESSFUL_TOOL_RESULT_CONTENT
        )
        prepared[index] = message.model_copy(update={'content': replacement})
        repaired_count += 1

    if repaired_count:
        # Do not log message bodies, tool arguments, or call ids: this path can
        # carry customer data. The count is enough to verify the compatibility
        # repair in an environment where the custom provider is only available.
        logger.info(
            "Prepared %d empty ToolMessage result(s) for provider invocation",
            repaired_count,
        )
    if converted_count:
        logger.info(
            "Prepared %d ToolMessage block(s) as text for Databricks compatibility",
            converted_count,
        )

    return prepared


def _extract_json(json_string: str) -> dict:
    json_start, json_end = _find_json_bounds(json_string)

    if json_start is None or json_end is None:
        logger.error(f'Cannot parse json string: {json_string}')
        raise ValueError('Cannot parse json string')

    json_str = json_string[json_start:json_end]
    return json.loads(json_str)


def _extract_using_regex(text: str) -> dict:
    def extract_group(pattern):
        match = re.search(pattern, text, re.DOTALL)
        return match.group(1) if match else None

    thoughts_text = extract_group(r'"text": "(.*?)",')
    thoughts_plan = extract_group(r'"plan": "(.*?)",')
    thoughts_criticism = extract_group(r'"criticism": "(.*?)"\s*},')

    tool_name = extract_group(r'"name": "(.*?)"')
    args_dict = {}
    args_block_match = re.search(r'"args":\s*{(.+?)}\s*}', text, re.DOTALL)
    if args_block_match:
        args_block = args_block_match.group(1)
        keys = [match.group(1) for match in re.finditer(r'"(\w+)":', args_block)]
        for key in keys:
            args_pattern = r'"' + re.escape(key) + r'":\s*"(.*?)"(?:,|$)'
            args_matches = re.findall(args_pattern, args_block, re.DOTALL)
            for value in args_matches:
                args_dict[key] = value.replace('\\n', '\n')

    return {
        'thoughts': {
            'text': thoughts_text,
            'plan': thoughts_plan,
            'criticism': thoughts_criticism
        },
        'tool': {
            'name': tool_name,
            'args': args_dict
        }
    }


def _old_extract_json(json_data, message_key=None):
    pattern = r'```json(.*)```'
    matches = re.findall(pattern, json_data, re.DOTALL)
    if matches:
        json_str = matches[0].strip()
        text = json_data.replace(f'```json{json_str}```', '').strip()
        res = json.loads(json_str)
        if message_key and text:
            txt = "\n".join([match.value for match in message_key.find(res)])
            message_key.update(res, txt + text)
        return res
    else:
        return json.loads(json_data)


def _unpack_json(json_data: str | dict, **kwargs) -> dict:
    if isinstance(json_data, str):
        try:
            return _extract_json(json_data)
        except (json.JSONDecodeError, ValueError):
            try:
                _json_data = _extract_using_regex(json_data)
                if _json_data.get('thoughts', {}).get("text") or _json_data.get('tool', {}).get("name"):
                    return _json_data
                else:
                    raise json.JSONDecodeError(msg=f'Unable to parse json', pos=0, doc=str(json_data))
            except json.JSONDecodeError as e:
                raise e
    elif isinstance(json_data, dict):
        return json_data
    raise json.JSONDecodeError(msg=f'Unhandled type for decode {type(json_data)}', pos=0, doc=str(json_data))


def unpack_json(json_data: str | dict, **kwargs) -> dict:
    try:
        return _unpack_json(json_data, **kwargs)
    except json.JSONDecodeError as e:
        logger.error(f"Error in unpacking json with regex: {json_data}")
        if isinstance(json_data, str):
            return _unpack_json(json_data.replace("\n", "\\n"), **kwargs)
        raise e


def parse_type(type_str):
    """Parse a type string into an actual Python type."""
    try:
        # Evaluate the type string using builtins and imported modules
        if type_str == 'number':
            type_str = 'int'
        return eval(type_str, {**vars(builtins), **globals()})
    except Exception as e:
        print(f"Error parsing type: {e}")
        return Any


def create_state(data: Optional[dict] = None):
    state_dict = {'input': str, 'messages': 'list[str]', 'router_output': str,
                  ELITEA_RS: str, PRINTER_NODE_RS: str}  # Always include router_output
    types_dict = {}
    if not data:
        data = {'messages': 'list[str]'}
    for key, value in data.items():
        # support of old & new UI
        value = value['type'] if isinstance(value, dict) else value
        value = 'str' if value == 'string' else value  # normalize string type (old state support)
        if key == 'messages':
            state_dict[key] = Annotated[list[AnyMessage], add_messages]
        elif value in ['str', 'int', 'float', 'bool', 'list', 'dict', 'number', 'dict']:
            state_dict[key] = parse_type(value)

    state_dict["state_types"] = types_dict  # Default value for state_types
    types_dict["state_types"] = dict
    # Add context_info for context management tracking (unified format with summarization)
    state_dict["context_info"] = Optional[dict]
    # Scoped Auto bindings survive message compaction without a new database.
    state_dict["_auto_routing"] = Annotated[dict, _parallel_tasks_reducer]
    # Persist HITL (sensitive-tool) approve/reject decisions across checkpoint
    # resumes so that blocked tools stay excluded and an audit trail is kept.
    # Uses a custom reducer: list → append, None → clear.
    state_dict["hitl_decisions"] = Annotated[list, _hitl_decisions_reducer]
    # Parallel sub-agent dispatch coordination (Track 2, issue #4993). When the
    # parent PARKS a multi-Application fan-out it writes per-tool_call_id child
    # specs here (thread_id, name, args, index) so pylon_main can launch durable
    # children; the reconcile re-invocation reads each child's own checkpoint for
    # output. Custom reducer: dict → per-key merge, None → clear.
    state_dict["parallel_tasks"] = Annotated[dict, _parallel_tasks_reducer]
    # Flag set by FunctionTool when a sensitive tool is blocked (rejected).
    # Carries the blocked-termination message string so the output extraction
    # can use it directly.  Checked by conditional edges (truthy) to route
    # the pipeline to END cleanly.
    state_dict["_pipeline_blocked"] = Optional[str]
    # Typed outcome of each FunctionTool node's tool call (issue #6171). Additive:
    # declared output variables keep exactly the values they had before. Custom
    # reducer: dict → per-node merge, None → clear. last_tool_outcome is the
    # most recently written envelope, for the common single-check condition.
    state_dict["tool_outcomes"] = Annotated[dict, _tool_outcomes_reducer]
    state_dict["last_tool_outcome"] = Optional[dict]
    logger.debug(f"Created state: {state_dict}")
    return TypedDict('State', state_dict)

def create_typed_dict_from_yaml(data):
    # Extract class name and attributes
    class_name, attributes = next(iter(data.items()))

    # Create a TypedDict class
    cls = TypedDict(class_name, {attr: parse_type(attr_type) for attr, attr_type in attributes.items()})
    
    return cls

def create_params(input_variables: list[str], state: dict) -> dict:
    # TODO: Roma to fix, as message content may be a list, or a base64 or some another type
    return {
        var: '\n'.join(str(message.content) for message in state.get('messages', []))
        if var == 'messages'
        else str(state.get(var, ''))
        for var in input_variables
    }

def propagate_the_input_mapping(input_mapping: dict[str, dict], input_variables: list[str], state: dict, **kwargs) -> dict:
    input_data = {}
    for key, value in input_mapping.items():
        source_dict = value.get('source')
        if source_dict and source_dict != 'state':
            source = kwargs[source_dict]
            var_dict = source
        else:
            source = state
            var_dict = create_params(input_variables, source)

        if value['type'] == 'fstring':
            try:
                input_data[key] = safe_templates.safe_format(value['value'], **var_dict)
            except (KeyError, IndexError) as e:
                # KeyError: named placeholder not found in var_dict
                # IndexError: positional placeholder {0} or {} used but no positional args provided
                logger.warning(f"Format error in fstring for key '{key}': {type(e).__name__}: {e}. Attempting safe_format with state.")
                try:
                    # search for variables in state if not found in var_dict
                    input_data[key] = safe_format(value['value'], state)
                except (KeyError, IndexError) as no_var_exception:
                    logger.warning(f"Format error in fstring for key '{key}' with state data: {no_var_exception}. Using original value.")
                    # leave value as is if still not found (could be a constant string marked as fstring by mistake)
                    input_data[key] = value['value']
        elif value['type'] == 'fixed':
            input_data[key] = value['value']
        else:
            input_data[key] = source.get(value['value'], "")
    return input_data

def safe_format(template, mapping):
    """Format a template string using a mapping, leaving placeholders unchanged if keys are missing."""

    def replacer(match):
        key = match.group(1)
        return str(mapping.get(key, f'{{{key}}}'))
    return re.sub(r'\{(\w+)\}', replacer, template)

def create_pydantic_model(model_name: str, variables: dict[str, dict]):
    fields = {}
    for var_name, var_data in variables.items():
        if 'default' in var_data:
            # allow user to define if it is required or not
            fields[var_name] = (parse_pydantic_type(var_data['type']),
                                Field(description=var_data.get('description', None), default=var_data.get('default')))
        else:
            fields[var_name] = (parse_pydantic_type(var_data['type']), Field(description=var_data.get('description', None)))
    return create_model(model_name, **fields)

def parse_pydantic_type(type_name: str):
    """Map a pipeline-config type string to a Pydantic-compatible Python type.

    ``"list"`` and ``"any"`` use Pydantic's native ``JsonValue`` — the
    union ``str | int | float | bool | None | list[JsonValue] |
    dict[str, JsonValue]``. This is intentionally permissive: OpenAI
    reasoning models (``o1`` / ``o3-*``) hallucinate ``list[list[str]]``
    when the schema constrains the element union too tightly. Pydantic
    emits ``JsonValue`` as ``$ref: #/$defs/JsonValue`` with an empty def,
    which OpenAI's API engine accepts; Anthropic's ``transform_schema``
    rejects the empty def, so the Anthropic path patches the schema —
    see ``make_anthropic_compatible_schema``.

    Three earlier merged PRs tried to find one annotation that worked
    for both providers and all model variants. None did. Schema
    requirements genuinely diverge — the right shape is provider-aware.
    """
    t = (type_name or "any").strip().lower()

    base = {
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "dict": dict[str, Any],
        "list": list[JsonValue],
        "any": JsonValue,
    }
    if t in base:
        return base[t]

    m = re.fullmatch(r"list\[(.+)\]", t)
    if m:
        return list[parse_pydantic_type(m.group(1))]

    m = re.fullmatch(r"dict\[(.+?),(.+)\]", t)
    if m:
        k = parse_pydantic_type(m.group(1))
        v = parse_pydantic_type(m.group(2))
        # restrict keys to str for JSON objects
        return dict[str, v] if k is not str else dict[str, v]

    return JsonValue


# Non-recursive JSON value union used to fully inline every reference
# to ``$defs.JsonValue`` Pydantic emits. The union is kept permissive
# (primitives + open object + open array with implicit any items) so
# OpenAI reasoning models don't hallucinate tighter element shapes,
# while staying acyclic — no branch references JsonValue back.
_JSON_VALUE_CONCRETE_DEF: dict = {
    "anyOf": [
        {"type": "string"},
        {"type": "number"},
        {"type": "integer"},
        {"type": "boolean"},
        {"type": "null"},
        {"type": "object"},
        {"type": "array"},
    ]
}

_JSON_VALUE_REF = "#/$defs/JsonValue"


def _inline_json_value_refs(node: Any) -> None:
    """Walk ``node`` in place; for any dict carrying
    ``"$ref": "#/$defs/JsonValue"``, drop that key and merge in
    ``_JSON_VALUE_CONCRETE_DEF``. Sibling keywords like ``description``
    / ``title`` that Pydantic emits next to the ``$ref`` are preserved.
    Other ``$ref``s (nested Pydantic models with their own defs) are
    untouched.
    """
    if isinstance(node, dict):
        if node.get("$ref") == _JSON_VALUE_REF:
            node.pop("$ref")
            node.update(copy.deepcopy(_JSON_VALUE_CONCRETE_DEF))
        for value in node.values():
            _inline_json_value_refs(value)
    elif isinstance(node, list):
        for item in node:
            _inline_json_value_refs(item)


def make_anthropic_compatible_schema(pydantic_model: Any) -> dict:
    """Return a JSON-schema dict for ``pydantic_model`` with every
    ``JsonValue`` reference fully inlined.

    Pydantic emits ``JsonValue`` as ``$ref: #/$defs/JsonValue`` with an
    empty ``$defs.JsonValue: {}``. Three providers fail differently on
    that shape:

    1. Anthropic's ``transform_schema`` rejects empty defs with
       *"Schema must have a 'type', 'anyOf', 'oneOf', or 'allOf' field"*.
    2. Azure (legacy) rejects empty / self-referencing defs.
    3. Azure AI Foundry's validator chases the ``$ref`` and reports
       *"Circular reference detected in schema definitions:
       JsonValue -> JsonValue"* even when the def is non-recursive,
       because the union admits open ``object`` / ``array`` branches
       the validator treats as a possible cycle back through the
       referrer.

    Inlining leaves no ``JsonValue`` symbol for any validator to chase,
    which all three accept. No-op for schemas without ``$defs.JsonValue``,
    so the boundary call site stays unconditional.
    """
    return make_anthropic_compatible_schema_dict(pydantic_model.model_json_schema())


def make_anthropic_compatible_schema_dict(schema: dict) -> dict:
    """:func:`make_anthropic_compatible_schema` for a JSON schema that is already a dict."""
    schema = copy.deepcopy(schema)
    defs = schema.get("$defs")
    if not (isinstance(defs, dict) and "JsonValue" in defs):
        return schema
    _inline_json_value_refs(schema)
    defs.pop("JsonValue", None)
    if not defs:
        schema.pop("$defs", None)
    return schema

def has_open_object(node: Any) -> bool:
    """True when ``node`` (a JSON schema) contains an object with no declared
    ``properties`` — the shape ``dict`` / ``list`` / ``any`` pipeline types emit.

    Anthropic's ``output_config.format`` (``method='json_schema'``) runs the
    schema through ``anthropic.transform_schema``, which forces
    ``additionalProperties: false`` on every object; an object with no
    properties then only admits ``{}`` and the model's keys are dropped (#7623).
    """
    if isinstance(node, dict):
        if node.get("type") == "object" and not node.get("properties"):
            return True
        return any(has_open_object(value) for value in node.values())
    if isinstance(node, list):
        return any(has_open_object(item) for item in node)
    return False

def safe_serialize(obj: Any) -> str:
    """
    Safely serialize any object to a JSON string.
    Falls back to str() conversion if json.dumps fails.

    Args:
        obj: Any object to serialize

    Returns:
        JSON string representation of the object
    """
    # Imported here, not at module scope: this module is pulled in while the
    # toolkit registry is being built, and a top-level import of elitea_sdk.tools
    # closes the cycle and silently drops toolkits (tests/tools/test_registry_integrity.py).
    from ...tools.utils.serialization import serialize_tool_result

    # Every caller here embeds the result where JSON is expected -- function.py
    # feeds it to json.loads inside the Pyodide sandbox -- so scalars must render
    # as JSON literals (null/true), not as str() would spell them.
    from math import isfinite

    from ...tools.utils.serialization import to_json_primitive

    if isinstance(obj, float) and not isfinite(obj):
        return 'null'
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, (dict, list, tuple, set, frozenset)):
        text = serialize_tool_result(obj)
        try:
            json.loads(text)
        except ValueError:
            # serialize_tool_result degrades an unserializable collection to plain
            # text, which is right for a model but breaks the contract here:
            # function.py hands this to json.loads inside the Pyodide sandbox.
            return json.dumps(text, ensure_ascii=False)
        return text
    # A bare datetime or Decimal would otherwise render as text json.loads rejects.
    return json.dumps(to_json_primitive(obj), ensure_ascii=False, default=to_json_primitive)


def object_to_dict(obj: Any) -> dict | str | list | Any:
    """Convert object to dictionary recursively, handling nested objects, lists, and various types.

    Returns:
        - Original value for primitives (str, int, float, bool, None)
        - dict for objects with attributes
        - list for sequences
        - Recursively processes nested structures
    """
    # Handle primitives
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    # Handle datetime objects - convert to ISO format string
    # This prevents json.dumps failures that cause safe_serialize to stringify the entire state
    from datetime import datetime, date
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()

    # Already a dict - recursively process values
    if isinstance(obj, dict):
        return {k: object_to_dict(v) for k, v in obj.items()}

    # Lists/tuples - recursively process items
    if isinstance(obj, (list, tuple)):
        return [object_to_dict(item) for item in obj]

    # Pydantic models
    if hasattr(obj, 'model_dump'):
        return object_to_dict(obj.model_dump())

    # Dataclasses
    if hasattr(obj, '__dataclass_fields__'):
        from dataclasses import asdict
        return object_to_dict(asdict(obj))

    # Objects with __dict__ - recursively process attributes
    if hasattr(obj, '__dict__'):
        result = {}
        for key, value in obj.__dict__.items():
            # Skip private/protected attributes
            if not key.startswith('_'):
                result[key] = object_to_dict(value)
        return result

    # Fallback: return as-is for unknown types
    return obj
