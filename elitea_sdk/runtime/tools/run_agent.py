"""run_agent: a discovered agent or pipeline, addressed by reference, runs as an attached one does (#6748).

The model calls ``run_agent(ref, task, variables?)``. The LLM node never runs that tool itself: it resolves each call
to the ``Application`` of the referenced agent, built once per run from the entity the worker's fetch callable
returns, and runs it on the path attached agents take, under the name ``run_agent`` and with the original call id.
A call that cannot run is answered by this tool raising one fixed message, so it is recorded as a failed call.
"""

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field

from ..langchain.constants import (
    RUN_AGENT_ANSWER_NOTE,
    RUN_AGENT_CONVERSATION_LIMIT,
    RUN_AGENT_FETCH_REFUSALS,
    RUN_AGENT_LIMIT_DEFAULTS,
    RUN_AGENT_MISSING_VARIABLES,
    RUN_AGENT_REFERENCE_ARGUMENT,
    RUN_AGENT_TASK_ARGUMENT,
    RUN_AGENT_TOOL_DESCRIPTION,
    RUN_AGENT_TOOLKIT_REFERENCE,
    RUN_AGENT_TURN_LIMIT,
    RUN_AGENT_UNKNOWN_REFERENCE,
    RUN_AGENT_UNKNOWN_VARIABLES,
    RUN_AGENT_VARIABLES_ARGUMENT,
)
from ..toolkits.application import ApplicationToolkit
from ..utils.constants import DISCOVERED_REF_META, DISCOVERED_VIA_META
from ..utils.mcp_oauth import McpAuthorizationRequired
from .application import Application
from .credential_consent import ConsentGate, ConsentRefused, consent_stamps, fetch_consented
from .lazy_tools import reraise_control_flow

logger = logging.getLogger(__name__)

RUN_AGENT_TOOL_NAME = 'run_agent'
RUNNABLE_KINDS = frozenset(('agent', 'pipeline'))


class RunAgentRefused(Exception):
    """A run_agent call that cannot run; its text is one of the fixed messages the model may see."""


class RunAgentInput(BaseModel):
    ref: str = Field(description=RUN_AGENT_REFERENCE_ARGUMENT)
    task: str = Field(description=RUN_AGENT_TASK_ARGUMENT)
    variables: Optional[Dict[str, str]] = Field(default=None, description=RUN_AGENT_VARIABLES_ARGUMENT)


class RunAgentTool(BaseTool):
    """The schema the model calls; the LLM node runs the referenced agent instead, or this tool to refuse the call."""

    name: str = RUN_AGENT_TOOL_NAME
    description: str = RUN_AGENT_TOOL_DESCRIPTION
    args_schema: type[BaseModel] = RunAgentInput
    registry: Any = Field(exclude=True)
    refusal: str = Field(default=RUN_AGENT_FETCH_REFUSALS['not_available'], exclude=True)
    metadata: dict = {
        "toolkit_type": "internal",
        "toolkit_name": "capability_run",
        "display_name": "Run Agent",
    }

    def refusing(self, message: str) -> "RunAgentTool":
        return self.model_copy(update={'refusal': message})

    def _run(self, ref: str = '', task: str = '', variables: Optional[dict] = None,
             run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        raise ToolException(self.refusal)


@dataclass(frozen=True)
class RunAgentCall:
    """The arguments of one run_agent call as the model sent them."""

    ref: str
    task: Any
    variables: dict

    @classmethod
    def from_args(cls, args) -> "RunAgentCall":
        args = args if isinstance(args, dict) else {}
        variables = args.get('variables')
        return cls(str(args.get('ref') or '').strip(), args.get('task'),
                   variables if isinstance(variables, dict) else {})

    def application_arguments(self) -> dict:
        """The Application's own argument shape: one argument per variable, and the task."""
        values = {name: value if value is None or isinstance(value, str) else str(value)
                  for name, value in self.variables.items()}
        return {**values, 'task': self.task}


def argument_refusal(registry, call: RunAgentCall) -> Optional[str]:
    """The fixed message for a call this turn's registry cannot run as given, or None."""
    capability = registry.resolve(call.ref)
    if capability is None:
        return RUN_AGENT_UNKNOWN_REFERENCE
    if capability.kind not in RUNNABLE_KINDS:
        return RUN_AGENT_TOOLKIT_REFERENCE
    declared = [name for name, _has_default in capability.variables]
    unknown = sorted(set(call.variables) - set(declared))
    if unknown:
        return RUN_AGENT_UNKNOWN_VARIABLES.format(names=', '.join(unknown), declared=', '.join(declared) or '(none)')
    missing = [name for name, has_default in capability.variables
               if not has_default and call.variables.get(name) in (None, '')]
    if missing:
        return RUN_AGENT_MISSING_VARIABLES.format(names=', '.join(missing))
    return None


def _read_limit(settings: dict, key: str) -> int:
    value = settings.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else RUN_AGENT_LIMIT_DEFAULTS[key]


def _earlier_runs(registry) -> int:
    value = registry.counts.get(RUN_AGENT_TOOL_NAME)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def limit_refusal_after(registry, accepted_this_turn: int) -> Optional[str]:
    """The fixed refusal for one more run after the given accepted runs of this turn, or None."""
    if accepted_this_turn >= _read_limit(registry.settings, 'run_agent_per_turn'):
        return RUN_AGENT_TURN_LIMIT
    if _earlier_runs(registry) + accepted_this_turn >= _read_limit(registry.settings, 'run_agent_per_conversation'):
        return RUN_AGENT_CONVERSATION_LIMIT
    return None


def _current_turn(messages) -> list:
    last_user_message = max((index for index, message in enumerate(messages) if isinstance(message, HumanMessage)),
                            default=-1)
    return list(messages[last_user_message + 1:])


def _run_agent_calls(messages) -> list:
    calls, seen_ids = [], set()
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or ():
            if call.get('name') == RUN_AGENT_TOOL_NAME and call.get('id') not in seen_ids:
                seen_ids.add(call.get('id'))
                calls.append(call)
    return calls


def was_refused(registry, call, result: ToolMessage) -> bool:
    """Whether a run_agent call with a result was refused before any agent started: its arguments do not pass, or
    its failure is one of the fixed refusals. Any other failure is an agent that started and failed."""
    return result.status == 'error' and (
        argument_refusal(registry, RunAgentCall.from_args(call.get('args'))) is not None
        or str(result.content).endswith((RUN_AGENT_TURN_LIMIT, RUN_AGENT_CONVERSATION_LIMIT,
                                         *RUN_AGENT_FETCH_REFUSALS.values())))


def accepted_runs_before(registry, call_id: str, messages) -> int:
    """run_agent calls of this turn accepted before the given one, in the model's order: a call that has a result
    counts when an agent started for it, failed or not; a pending one counts when it would be accepted at its
    position."""
    turn = _current_turn(messages)
    results = {message.tool_call_id: message for message in turn if isinstance(message, ToolMessage)}
    accepted = 0
    for call in _run_agent_calls(turn):
        if call.get('id') == call_id:
            break
        if call.get('id') in results:
            accepted += not was_refused(registry, call, results[call['id']])
        else:
            accepted += argument_refusal(registry, RunAgentCall.from_args(call.get('args'))) is None \
                and limit_refusal_after(registry, accepted) is None
    return accepted


def fetch_application(capability, fetcher: Optional[Callable], build: Callable) -> Application:
    """The Application of a discovered agent, built from what the run's fetch callable returns for its reference."""
    if not callable(fetcher):
        raise RunAgentRefused(RUN_AGENT_FETCH_REFUSALS['not_available'])
    reply = fetch_consented(fetcher, capability)
    if not isinstance(reply, dict) or reply.get('ok') is not True:
        code = reply.get('error') if isinstance(reply, dict) else None
        raise RunAgentRefused(RUN_AGENT_FETCH_REFUSALS.get(code, RUN_AGENT_FETCH_REFUSALS['not_available']))
    if reply.get('kind') not in RUNNABLE_KINDS or not isinstance(reply.get('entity'), dict):
        raise RunAgentRefused(RUN_AGENT_FETCH_REFUSALS['wrong_kind'])
    try:
        return build(capability, reply['entity'])
    except Exception as error:  # pylint: disable=W0718
        # The build asks for no MCP sign-in today: the child is built when the agent runs. Should a build ever ask,
        # it stays a build failure, as no caller can turn it into the sign-in prompt while a call is being resolved
        if not isinstance(error, McpAuthorizationRequired):
            reraise_control_flow(error)
        logger.warning("[Capabilities] Building %s failed: %s", capability.ref, type(error).__name__)
        raise RunAgentRefused(RUN_AGENT_FETCH_REFUSALS['build_failed']) from error


def require_consent(gate: ConsentGate, capability, args, call_id: str) -> None:
    """Nothing of an agent that would use the sender's personal credential is fetched before the sender allows it."""
    try:
        gate.require(capability, RUN_AGENT_TOOL_NAME, args, call_id)
    except ConsentRefused as refused:
        raise RunAgentRefused(RUN_AGENT_FETCH_REFUSALS[str(refused)]) from None


def discovery_stamps(registry, capability) -> dict:
    """What the stored step and the usage row of an accepted call read: the reference (the agent runs with its own
    arguments, which do not hold it), how the run offered it, and the consent it ran under."""
    found_by = registry.found_by(capability.ref)
    return {DISCOVERED_REF_META: capability.ref, **({DISCOVERED_VIA_META: found_by} if found_by else {}),
            **consent_stamps(capability)}


def resolve_run_agent_call(  # pylint: disable=R0913
    tool: RunAgentTool, args, call_id: str, messages, fetcher: Optional[Callable], applications: dict,
    build: Callable, gate: ConsentGate,
) -> tuple:
    """The tool a run_agent call runs and its arguments: the referenced Application with its own argument shape, or
    the run_agent tool refusing with a fixed message."""
    call = RunAgentCall.from_args(args)
    try:
        refusal = argument_refusal(tool.registry, call) or limit_refusal_after(
            tool.registry, accepted_runs_before(tool.registry, call_id, messages))
        if refusal:
            raise RunAgentRefused(refusal)
        capability = tool.registry.resolve(call.ref)
        require_consent(gate, capability, args, call_id)
        if capability.entity_id not in applications:
            applications[capability.entity_id] = fetch_application(capability, fetcher, build)
    except RunAgentRefused as refused:
        logger.info("[Capabilities] run_agent %s refused", call.ref)
        return tool.refusing(str(refused)), args
    application = applications[capability.entity_id]
    return application.model_copy(update={
        'outer_call_args': dict(args),
        'answer_note': RUN_AGENT_ANSWER_NOTE.format(name=capability.name),
        'metadata': {**(application.metadata or {}), **discovery_stamps(tool.registry, capability)},
    }), call.application_arguments()


@dataclass(frozen=True)
class DiscoveredApplicationBuilder:
    """Builds a discovered agent's Application from its fetched entity the way the run builds an attached one, from
    the version details the entity carries and never from a detail request. Of the run's approvals only
    approve-everything reaches it: an approval pair names a toolkit of the configured agent, not of a discovered one."""

    client: Any
    llm: Any = None
    memory: Any = None
    conversation_id: Optional[str] = None
    mcp_tokens: Optional[dict] = None
    ignored_mcp_servers: Optional[list] = None
    user_declined_mcp_servers: Optional[list] = None
    approve_every_sensitive_action: bool = False

    def __call__(self, capability, entity: dict) -> Application:
        subtree = entity.get('subagent_version_details') or {}
        if f"{entity['id']}:{entity['version_id']}" not in subtree:
            raise ValueError("the entity carries no version details of its own")
        if str(entity.get('project_id')) != str(getattr(self.client, 'project_id', None)):
            raise ValueError("the entity is not in the project of the run")
        self.client.prefetched_version_details.update(subtree)
        application = ApplicationToolkit.get_toolkit(
            self.client, application_id=entity['id'], application_version_id=entity['version_id'],
            project_id=entity['project_id'], agent_type=entity.get('agent_type') or capability.kind,
            is_subgraph=True, memory=self.memory, fallback_llm=self.llm, conversation_id=self.conversation_id,
            mcp_tokens=self.mcp_tokens, ignored_mcp_servers=self.ignored_mcp_servers,
            user_declined_mcp_servers=self.user_declined_mcp_servers,
            auto_approve_sensitive_actions=self.approve_every_sensitive_action,
        ).get_tools()[0]
        return application.model_copy(update={'name': RUN_AGENT_TOOL_NAME, 'thread_key': capability.ref})
