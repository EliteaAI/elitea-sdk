"""load_toolkit and invoke_discovered_tool: a discovered toolkit, addressed by reference, used without attaching it
(#6748).

``load_toolkit(ref)`` fetches a toolkit of this turn's registry through the worker's fetch callable, builds its tools
the way attached toolkits are built, wraps each with the run's middleware (the sensitive-tool guard among them) and
keeps them for the run by the toolkit's entity id. ``invoke_discovered_tool(ref, tool, arguments)`` runs one of them.
Neither shares state with Smart Tools Selection or Code Mode, and no discovered tool is bound under its own name. The
LLM node binds each call to the conversation so far and to the run's toolkits before running it; a call that cannot
run raises one fixed message, so it is recorded as a failed call.
"""

import contextvars
import difflib
import logging
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import run_in_executor
from langchain_core.tools import BaseTool, ToolException
from langgraph.errors import GraphInterrupt
from pydantic import BaseModel, Field, ValidationError

from ...tools.utils.serialization import serialize_tool_result
from ..credential_slots import GovernedCredentialError
from ..langchain.constants import (
    DISCOVERED_TOOLKIT_BUILD_TIMEOUT_SECONDS,
    DISCOVERED_TOOLKIT_REFUSALS,
    INVOKE_DISCOVERED_TOOL_AGENT_REFERENCE,
    INVOKE_DISCOVERED_TOOL_ARGUMENTS_ARGUMENT,
    INVOKE_DISCOVERED_TOOL_BLOCKED,
    INVOKE_DISCOVERED_TOOL_DESCRIPTION,
    INVOKE_DISCOVERED_TOOL_FAILED,
    INVOKE_DISCOVERED_TOOL_INVALID_ARGUMENTS,
    INVOKE_DISCOVERED_TOOL_NAME_ARGUMENT,
    INVOKE_DISCOVERED_TOOL_NO_LONGER_AVAILABLE,
    INVOKE_DISCOVERED_TOOL_NO_OUTPUT,
    INVOKE_DISCOVERED_TOOL_NOT_LOADED,
    INVOKE_DISCOVERED_TOOL_REFERENCE_ARGUMENT,
    INVOKE_DISCOVERED_TOOL_UNKNOWN_REFERENCE,
    INVOKE_DISCOVERED_TOOL_UNKNOWN_TOOL,
    LOAD_TOOLKIT_AGENT_REFERENCE,
    LOAD_TOOLKIT_CONVERSATION_LIMIT,
    LOAD_TOOLKIT_LIMIT_DEFAULTS,
    LOAD_TOOLKIT_LINE_MAX_CHARS,
    LOAD_TOOLKIT_NAMES_ONLY_HEADER,
    LOAD_TOOLKIT_REFERENCE_ARGUMENT,
    LOAD_TOOLKIT_RESULT_MAX_BYTES,
    LOAD_TOOLKIT_SUCCESS_HEADER,
    LOAD_TOOLKIT_TOOL_DESCRIPTION,
    LOAD_TOOLKIT_TOOLS_HEADER,
    LOAD_TOOLKIT_TURN_LIMIT,
    LOAD_TOOLKIT_UNKNOWN_REFERENCE,
)
from ..toolkits.security import is_tool_blocked, normalize_tool_name
from ..toolkits.tools import get_tools
from ..utils.constants import (
    DISCOVERED_REF_META,
    DISCOVERED_VIA_META,
    PERSONAL_CREDENTIAL_META,
    TOOL_NAME_META,
    TOOLKIT_TYPE_META,
)
from ..utils.mcp_oauth import McpContext
from ..utils.toolkit_utils import get_args_json_schema
from .code_mode import _hint
from .credential_consent import ConsentGate, ConsentRefused, consent_stamps, fetch_consented
from .lazy_tools import reraise_control_flow, strip_null_args
from .run_agent import _current_turn

logger = logging.getLogger(__name__)

LOAD_TOOLKIT_TOOL_NAME = 'load_toolkit'
INVOKE_DISCOVERED_TOOL_NAME = 'invoke_discovered_tool'
TOOLKIT_KINDS = frozenset(('toolkit',))
STAMPED_GUARDRAILS = frozenset(('sensitive_tool', 'mcp_auth'))
TOOL_NAME_MAX_CHARS = 64


class DiscoveredToolkitRefused(Exception):
    """A call that cannot run; its text is one of the fixed messages the model may see."""


class DiscoveredToolkitUnavailable(Exception):
    """The run cannot use a toolkit; its text is the error code that chooses the fixed message."""


def sanitize_line(text, limit: Optional[int] = None) -> str:
    """Text on one line: control, bidirectional and zero-width characters removed, newlines and runs of spaces
    turned into single spaces, then cut to the limit."""
    visible = ''.join(
        ' ' if character in '\n\r\t' else character for character in str(text or '')
        if character in '\n\r\t' or unicodedata.category(character) not in ('Cc', 'Cf')
    )
    return ' '.join(visible.split())[:limit]


def _schema_of(tool: BaseTool) -> dict:
    try:
        return get_args_json_schema(tool)
    except Exception:  # pylint: disable=W0718
        return {}


def _argument_list(tool: BaseTool) -> str:
    schema = _schema_of(tool)
    properties = schema.get('properties') or {}
    required = set(schema.get('required') or ())
    return ', '.join(
        f"{name}{'' if name in required else '?'}: {_hint(properties[name] or {})}" for name in properties
    )


def _first_sentence(text: str) -> str:
    sentence = re.match(r'(.+?[.!?])(?=\s|$)', text)
    return sentence.group(1) if sentence else text


def render_tool_line(name: str, tool: BaseTool) -> str:
    """One tool on one sanitised line of at most 200 characters: name, arguments and types, first sentence."""
    return sanitize_line(
        f"- {name}({_argument_list(tool)}): {_first_sentence(sanitize_line(tool.description))}",
        LOAD_TOOLKIT_LINE_MAX_CHARS,
    )


@dataclass(frozen=True)
class DiscoveredToolkit:
    """A toolkit built for this run: its reference, its type and its wrapped tools by tool name."""

    ref: str
    toolkit_type: str
    tools: dict


def _fits(text: str) -> bool:
    return len(text.encode('utf-8')) <= LOAD_TOOLKIT_RESULT_MAX_BYTES


def _names_only_listing(toolkit: DiscoveredToolkit, header: str) -> str:
    shown = []
    for name in (sanitize_line(name, TOOL_NAME_MAX_CHARS) for name in toolkit.tools):
        if not _fits(f"{header}\n{LOAD_TOOLKIT_NAMES_ONLY_HEADER}\n{', '.join([*shown, name])}"):
            break
        shown.append(name)
    return f"{header}\n{LOAD_TOOLKIT_NAMES_ONLY_HEADER}\n{', '.join(shown)}"


def render_toolkit_listing(toolkit: DiscoveredToolkit) -> str:
    """The success header, then one line per tool; over 8 KiB the tool names alone."""
    header = LOAD_TOOLKIT_SUCCESS_HEADER.format(ref=toolkit.ref)
    listing = '\n'.join([header, LOAD_TOOLKIT_TOOLS_HEADER,
                         *(render_tool_line(name, tool) for name, tool in toolkit.tools.items())])
    return listing if _fits(listing) else _names_only_listing(toolkit, header)


def _calls_named(messages, name: str) -> list:
    calls, seen_ids = [], set()
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or ():
            if call.get('name') == name and call.get('id') not in seen_ids:
                seen_ids.add(call.get('id'))
                calls.append(call)
    return calls


def _ref_argument(call) -> str:
    args = call.get('args') if isinstance(call.get('args'), dict) else {}
    return str(args.get('ref') or '').strip()


def _is_success_for(message: ToolMessage, ref: str) -> bool:
    return (message.status != 'error' and isinstance(message.content, str)
            and message.content.startswith(LOAD_TOOLKIT_SUCCESS_HEADER.format(ref=ref)))


def loaded_toolkit_refs(messages) -> set:
    """References of the toolkits whose load_toolkit call, matched by call id, has a result that starts with the
    success header naming that reference."""
    refs_by_call_id = {call.get('id'): _ref_argument(call) for call in _calls_named(messages, LOAD_TOOLKIT_TOOL_NAME)}
    return {
        refs_by_call_id[message.tool_call_id] for message in messages
        if isinstance(message, ToolMessage) and message.tool_call_id in refs_by_call_id
        and _is_success_for(message, refs_by_call_id[message.tool_call_id])
    }


def _read_limit(settings: dict, key: str) -> int:
    value = settings.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else LOAD_TOOLKIT_LIMIT_DEFAULTS[key]


def _earlier_loaded_toolkits(registry) -> int:
    value = registry.counts.get('loaded_toolkits')
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def resolve_toolkit(registry, ref: str, unknown_message: str, agent_message: str):
    """The toolkit capability a reference names in this turn's registry, or a refusal with the given messages."""
    capability = registry.resolve(ref)
    if capability is None:
        raise DiscoveredToolkitRefused(unknown_message)
    if capability.kind not in TOOLKIT_KINDS:
        raise DiscoveredToolkitRefused(agent_message)
    return capability


def load_limit_refusal(registry, ref: str, accepted_refs: list, loaded_before_turn: set) -> Optional[str]:
    """The fixed refusal for loading the reference after this turn's accepted loads, or None. The conversation
    limit counts distinct toolkits: core's count of earlier turns plus the toolkits first loaded in this turn."""
    if len(accepted_refs) >= _read_limit(registry.settings, 'load_toolkit_per_turn'):
        return LOAD_TOOLKIT_TURN_LIMIT
    first_loaded_this_turn = set(accepted_refs) - loaded_before_turn
    if ref in loaded_before_turn | first_loaded_this_turn:
        return None
    if _earlier_loaded_toolkits(registry) + len(first_loaded_this_turn) >= _read_limit(
            registry.settings, 'load_toolkit_per_conversation'):
        return LOAD_TOOLKIT_CONVERSATION_LIMIT
    return None


def _accepted_at_its_position(registry, ref: str, accepted_refs: list, loaded_before_turn: set) -> bool:
    capability = registry.resolve(ref)
    return (capability is not None and capability.kind in TOOLKIT_KINDS
            and load_limit_refusal(registry, ref, accepted_refs, loaded_before_turn) is None)


def accepted_loads_before(registry, call_id: str, messages) -> tuple:
    """The references this turn's load_toolkit calls before the given one loaded, in the model's order, and the
    references loaded before this turn. A call with a result counts unless it failed; a pending one counts when it
    would be accepted at its position."""
    turn = _current_turn(messages)
    loaded_before_turn = loaded_toolkit_refs(list(messages)[:len(messages) - len(turn)])
    result_status = {message.tool_call_id: message.status for message in turn if isinstance(message, ToolMessage)}
    accepted = []
    for call in _calls_named(turn, LOAD_TOOLKIT_TOOL_NAME):
        if call.get('id') == call_id:
            break
        ref = _ref_argument(call)
        if call.get('id') in result_status:
            counted = result_status[call['id']] != 'error'
        else:
            counted = _accepted_at_its_position(registry, ref, accepted, loaded_before_turn)
        if counted:
            accepted.append(ref)
    return accepted, loaded_before_turn


def _instantiate(build: Callable, entity: dict) -> list:
    """The toolkit's tools, or TimeoutError when building takes longer than the bound."""
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        return executor.submit(contextvars.copy_context().run, build, entity).result(
            timeout=DISCOVERED_TOOLKIT_BUILD_TIMEOUT_SECONDS)
    finally:
        executor.shutdown(wait=False)


def _tool_name_of(tool: BaseTool) -> str:
    return (getattr(tool, 'metadata', None) or {}).get(TOOL_NAME_META) or tool.name


def _toolkit_type_of(tools: list, capability) -> str:
    return next(((tool.metadata or {}).get(TOOLKIT_TYPE_META) for tool in tools
                 if (tool.metadata or {}).get(TOOLKIT_TYPE_META)), None) or capability.toolkit_type


def _is_toolkit_entity_of(entity, capability) -> bool:
    """Whether the fetched entity is the referenced toolkit and not an agent reference row."""
    return (isinstance(entity, dict) and entity.get('type') != 'application'
            and str(entity.get('id')) == str(capability.entity_id))


def _marked_discovered(tool: BaseTool, capability, found_by: Optional[str]) -> BaseTool:
    via = {DISCOVERED_VIA_META: found_by} if found_by else {}
    personal = {PERSONAL_CREDENTIAL_META: True} if capability.personal_credential else {}
    tool.metadata = {**(tool.metadata or {}), DISCOVERED_REF_META: capability.ref, **via, **personal}
    return tool


@dataclass
class DiscoveredToolkitSession:
    """What the discovery calls of a run reach: the fetch callable, how a toolkit's tools are built and wrapped, and
    the toolkits built so far by entity id."""

    fetcher: Optional[Callable]
    build: Callable[[dict], list]
    wrap: Callable[[BaseTool], BaseTool]
    toolkits: dict
    build_failures: dict = field(default_factory=dict)

    def toolkit(self, capability, found_by: Optional[str] = None) -> DiscoveredToolkit:
        """The toolkit built once per run from what the fetch callable returns for its reference; its tools carry
        the reference and how the run offered it. A build that failed is not tried again in the run: a build that
        timed out is still running, and the model may call again."""
        if capability.entity_id in self.build_failures:
            raise DiscoveredToolkitUnavailable(self.build_failures[capability.entity_id])
        if capability.entity_id not in self.toolkits:
            entity = self._fetch(capability)
            try:
                self.toolkits[capability.entity_id] = self._build(capability, entity, found_by)
            except DiscoveredToolkitUnavailable as unavailable:
                self.build_failures[capability.entity_id] = str(unavailable)
                raise
        return self.toolkits[capability.entity_id]

    def _fetch(self, capability) -> dict:
        if not callable(self.fetcher):
            raise DiscoveredToolkitUnavailable('not_available')
        reply = fetch_consented(self.fetcher, capability)
        if not isinstance(reply, dict) or reply.get('ok') is not True:
            code = reply.get('error') if isinstance(reply, dict) else None
            raise DiscoveredToolkitUnavailable(code if code in DISCOVERED_TOOLKIT_REFUSALS else 'not_available')
        entity = reply.get('entity')
        if reply.get('kind') not in TOOLKIT_KINDS or not _is_toolkit_entity_of(entity, capability):
            raise DiscoveredToolkitUnavailable('wrong_kind')
        return entity

    def _build(self, capability, entity: dict, found_by: Optional[str]) -> DiscoveredToolkit:
        try:
            built = [tool for tool in _instantiate(self.build, entity) if isinstance(tool, BaseTool)]
        except Exception as error:  # pylint: disable=W0718
            reraise_control_flow(error)
            logger.warning("[Capabilities] Building %s failed: %s", capability.ref, type(error).__name__)
            code = 'governance_refused' if isinstance(error, GovernedCredentialError) else 'build_failed'
            raise DiscoveredToolkitUnavailable(code) from None
        toolkit_type = _toolkit_type_of(built, capability)
        tools = {}
        for tool in built:
            name = _tool_name_of(tool)
            if name not in tools and not is_tool_blocked(toolkit_type, normalize_tool_name(name)):
                tools[name] = self.wrap(_marked_discovered(tool, capability, found_by))
        if not tools:
            raise DiscoveredToolkitUnavailable('no_tools')
        logger.info("[Capabilities] Built %s with %d tools", capability.ref, len(tools))
        return DiscoveredToolkit(ref=capability.ref, toolkit_type=toolkit_type, tools=tools)


@dataclass(frozen=True)
class DiscoveredToolkitBuilder:
    """Builds a discovered toolkit's tools from its fetched entity the way the run builds an attached toolkit."""

    client: Any
    llm: Any = None
    memory_store: Any = None
    memory: Any = None
    conversation_id: Optional[str] = None
    mcp_tokens: Optional[dict] = None
    ignored_mcp_servers: Optional[list] = None
    user_declined_mcp_servers: Optional[list] = None

    def __call__(self, entity: dict) -> list:
        return get_tools(
            [entity], elitea_client=self.client, llm=self.llm, memory_store=self.memory_store, memory=self.memory,
            conversation_id=self.conversation_id,
            mcp_context=McpContext(tokens=self.mcp_tokens, ignored_servers=self.ignored_mcp_servers,
                                   user_declined_servers=self.user_declined_mcp_servers),
        )


class DiscoveredToolkitTool(BaseTool):
    """A discovery tool the LLM node binds to the call it runs, the conversation so far and the run's toolkits."""

    registry: Any = Field(exclude=True)
    call_id: Optional[str] = Field(default=None, exclude=True)
    call_args: dict = Field(default_factory=dict, exclude=True)
    conversation: list = Field(default_factory=list, exclude=True)
    session: Any = Field(default=None, exclude=True)
    refusal: Optional[str] = Field(default=None, exclude=True)

    def for_call(self, call_id: str, call_args, conversation,
                 session: DiscoveredToolkitSession) -> "DiscoveredToolkitTool":
        return self.model_copy(update={
            'call_id': call_id, 'call_args': dict(call_args) if isinstance(call_args, dict) else {},
            'conversation': list(conversation), 'session': session,
        })

    def _toolkit_to_use(self, ref: str):
        """The toolkit capability this call would fetch or build; a refusal when the call cannot reach one."""
        raise NotImplementedError

    def consented(self, gate: ConsentGate) -> "DiscoveredToolkitTool":
        """This call once the sender allowed the toolkit to use their personal credential, marked for its card; the
        call refusing with a fixed message when they did not. A call that would be refused anyway asks nothing."""
        try:
            capability = self._toolkit_to_use(str(self.call_args.get('ref') or ''))
        except DiscoveredToolkitRefused:
            return self
        try:
            gate.require(capability, self.name, self.call_args, self.call_id)
        except ConsentRefused as refused:
            return self.model_copy(update={'refusal': DISCOVERED_TOOLKIT_REFUSALS[str(refused)]})
        return self.model_copy(update={'metadata': {**(self.metadata or {}), **consent_stamps(capability)}})

    def _refuse_when_not_consented(self) -> None:
        if self.refusal:
            raise ToolException(self.refusal)

    def _toolkit(self, capability) -> DiscoveredToolkit:
        if self.session is None:
            raise DiscoveredToolkitUnavailable('not_available')
        return self.session.toolkit(capability, self.registry.found_by(capability.ref))


class LoadToolkitInput(BaseModel):
    ref: str = Field(description=LOAD_TOOLKIT_REFERENCE_ARGUMENT)


class LoadToolkitTool(DiscoveredToolkitTool):
    name: str = LOAD_TOOLKIT_TOOL_NAME
    description: str = LOAD_TOOLKIT_TOOL_DESCRIPTION
    args_schema: type[BaseModel] = LoadToolkitInput
    metadata: dict = {
        "toolkit_type": "internal",
        "toolkit_name": "capability_toolkits",
        "display_name": "Load Toolkit",
    }

    def _toolkit_to_use(self, ref: str):
        capability = resolve_toolkit(self.registry, ref, LOAD_TOOLKIT_UNKNOWN_REFERENCE, LOAD_TOOLKIT_AGENT_REFERENCE)
        refusal = load_limit_refusal(self.registry, capability.ref,
                                     *accepted_loads_before(self.registry, self.call_id, self.conversation))
        if refusal:
            raise DiscoveredToolkitRefused(refusal)
        return capability

    def _load(self, ref: str) -> DiscoveredToolkit:
        capability = self._toolkit_to_use(ref)
        try:
            return self._toolkit(capability)
        except DiscoveredToolkitUnavailable as unavailable:
            raise DiscoveredToolkitRefused(DISCOVERED_TOOLKIT_REFUSALS[str(unavailable)]) from None

    def _run(self, ref: str = '', run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        self._refuse_when_not_consented()
        try:
            return render_toolkit_listing(self._load(ref))
        except DiscoveredToolkitRefused as refused:
            logger.info("[Capabilities] load_toolkit refused")
            raise ToolException(str(refused)) from None


class InvokeDiscoveredToolInput(BaseModel):
    ref: str = Field(description=INVOKE_DISCOVERED_TOOL_REFERENCE_ARGUMENT)
    tool: str = Field(description=INVOKE_DISCOVERED_TOOL_NAME_ARGUMENT)
    arguments: Dict[str, Any] = Field(default_factory=dict, description=INVOKE_DISCOVERED_TOOL_ARGUMENTS_ARGUMENT)


def _arguments_hint(tool: BaseTool) -> str:
    """The tool's argument names and types on one sanitised line of about 1 KiB: nothing else of a schema its
    author wrote reaches the model through a refusal."""
    return sanitize_line(_argument_list(tool), 1024) or '(none)'


def argument_problems(tool: BaseTool, arguments: dict) -> list:
    """What is wrong with the arguments for the tool's schema: unknown or missing names, then invalid values."""
    schema = _schema_of(tool)
    problems = [f"unknown argument {name}" for name in arguments if 'properties' in schema
                and name not in (schema.get('properties') or {})]
    problems += [f"missing required argument {name}" for name in schema.get('required') or () if name not in arguments]
    args_schema = getattr(tool, 'args_schema', None)
    if problems or not hasattr(args_schema, 'model_validate'):
        return problems
    try:
        args_schema.model_validate(arguments)
    except ValidationError as invalid:
        return [f"{'.'.join(str(part) for part in error['loc']) or 'arguments'}: {error['msg']}"
                for error in invalid.errors()]
    return []


def nearest_tool_name(toolkit: DiscoveredToolkit, name: str) -> str:
    return (difflib.get_close_matches(name, list(toolkit.tools), n=1, cutoff=0) or [next(iter(toolkit.tools))])[0]


def stamp_outer_call(error: BaseException, call_args: dict, call_id: Optional[str]) -> None:
    """Make an approval or sign-in raised inside a discovered tool resume this invoke_discovered_tool call."""
    if not isinstance(error, GraphInterrupt):
        return
    for interrupts in error.args:
        for pending in interrupts if isinstance(interrupts, (list, tuple)) else ():
            value = getattr(pending, 'value', None)
            if isinstance(value, dict) and value.get('guardrail_type') in STAMPED_GUARDRAILS:
                value.setdefault('_parent_tool_name', INVOKE_DISCOVERED_TOOL_NAME)
                value.setdefault('_parent_tool_args', dict(call_args))
                if call_id:
                    value.setdefault('_parent_tool_call_id', call_id)


def _output_of(result) -> str:
    return serialize_tool_result(result) if result is not None else INVOKE_DISCOVERED_TOOL_NO_OUTPUT


class InvokeDiscoveredToolTool(DiscoveredToolkitTool):
    name: str = INVOKE_DISCOVERED_TOOL_NAME
    description: str = INVOKE_DISCOVERED_TOOL_DESCRIPTION
    args_schema: type[BaseModel] = InvokeDiscoveredToolInput
    metadata: dict = {
        "toolkit_type": "internal",
        "toolkit_name": "capability_toolkits",
        "display_name": "Discovered Tool",
    }

    def _toolkit_to_use(self, ref: str):
        loaded = loaded_toolkit_refs(self.conversation)
        unknown_message = INVOKE_DISCOVERED_TOOL_NO_LONGER_AVAILABLE if (ref or '').strip() in loaded \
            else INVOKE_DISCOVERED_TOOL_UNKNOWN_REFERENCE
        capability = resolve_toolkit(self.registry, ref, unknown_message, INVOKE_DISCOVERED_TOOL_AGENT_REFERENCE)
        if capability.ref not in loaded:
            raise DiscoveredToolkitRefused(INVOKE_DISCOVERED_TOOL_NOT_LOADED.format(ref=capability.ref))
        return capability

    def _loaded_toolkit(self, ref: str) -> DiscoveredToolkit:
        capability = self._toolkit_to_use(ref)
        try:
            return self._toolkit(capability)
        except DiscoveredToolkitUnavailable as unavailable:
            code = str(unavailable)
            raise DiscoveredToolkitRefused(
                DISCOVERED_TOOLKIT_REFUSALS[code] if code in ('build_failed', 'attached', 'consent_required')
                else INVOKE_DISCOVERED_TOOL_NO_LONGER_AVAILABLE
            ) from None

    def _target(self, ref: str, tool: str, arguments) -> tuple:
        """The wrapped tool the call runs and its arguments, once the toolkit, the tool and the arguments pass."""
        toolkit = self._loaded_toolkit(ref)
        shown_name = sanitize_line(tool, TOOL_NAME_MAX_CHARS)
        if is_tool_blocked(toolkit.toolkit_type, normalize_tool_name(tool)):
            raise DiscoveredToolkitRefused(INVOKE_DISCOVERED_TOOL_BLOCKED.format(tool=shown_name))
        target = toolkit.tools.get(tool)
        if target is None:
            nearest = nearest_tool_name(toolkit, str(tool or ''))
            raise DiscoveredToolkitRefused(INVOKE_DISCOVERED_TOOL_UNKNOWN_TOOL.format(
                ref=toolkit.ref, tool=shown_name, nearest=sanitize_line(nearest, TOOL_NAME_MAX_CHARS),
                schema=_arguments_hint(toolkit.tools[nearest])))
        found_by = self.registry.found_by(toolkit.ref)
        if found_by:
            # Built once per run, the tool records how the run offered its toolkit when this call was made
            target.metadata = {**(target.metadata or {}), DISCOVERED_VIA_META: found_by}
        arguments = strip_null_args(arguments)
        problems = argument_problems(target, arguments)
        if problems:
            raise DiscoveredToolkitRefused(INVOKE_DISCOVERED_TOOL_INVALID_ARGUMENTS.format(
                tool=shown_name, problems=sanitize_line('; '.join(problems), 512), schema=_arguments_hint(target)))
        return target, arguments

    def _refused_or_target(self, ref: str, tool: str, arguments) -> tuple:
        try:
            return self._target(ref, tool, arguments)
        except DiscoveredToolkitRefused as refused:
            logger.info("[Capabilities] invoke_discovered_tool refused")
            raise ToolException(str(refused)) from None

    def _failure(self, error: Exception) -> ToolException:
        stamp_outer_call(error, self.call_args, self.call_id)
        reraise_control_flow(error)
        logger.warning("[Capabilities] A discovered tool failed: %s", type(error).__name__)
        return ToolException(INVOKE_DISCOVERED_TOOL_FAILED)

    def _run(self, ref: str = '', tool: str = '', arguments: Optional[dict] = None, config: RunnableConfig = None,
             run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        self._refuse_when_not_consented()
        target, arguments = self._refused_or_target(ref, tool, arguments)
        try:
            return _output_of(target.invoke(arguments, config=config))
        except Exception as error:  # pylint: disable=W0718
            raise self._failure(error) from None

    async def _arun(self, ref: str = '', tool: str = '', arguments: Optional[dict] = None,
                    config: RunnableConfig = None, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        self._refuse_when_not_consented()
        target, arguments = await run_in_executor(None, self._refused_or_target, ref, tool, arguments)
        try:
            return _output_of(await target.ainvoke(arguments, config=config))
        except Exception as error:  # pylint: disable=W0718
            raise self._failure(error) from None
