"""How a capability discovery call ended, for the worker's usage rows (#6748, D10).

Imports nothing but the SDK's constants, so the worker can read outcomes without loading the runtime.
"""

from typing import Optional

from ..langchain.constants import (
    CAPABILITY_ENTRY,
    DISCOVERED_TOOLKIT_REFUSALS,
    LOAD_TOOLKIT_AGENT_REFERENCE,
    LOAD_TOOLKIT_CONVERSATION_LIMIT,
    LOAD_TOOLKIT_TURN_LIMIT,
    LOAD_TOOLKIT_UNKNOWN_REFERENCE,
    RUN_AGENT_CONVERSATION_LIMIT,
    RUN_AGENT_FETCH_REFUSALS,
    RUN_AGENT_MISSING_VARIABLES,
    RUN_AGENT_TOOLKIT_REFERENCE,
    RUN_AGENT_TURN_LIMIT,
    RUN_AGENT_UNKNOWN_REFERENCE,
    RUN_AGENT_UNKNOWN_VARIABLES,
    SEARCH_CAPABILITIES_NO_QUERY,
)

SEARCH_CAPABILITIES_TOOL_NAME = 'search_capabilities'


def refusal_code(text) -> Optional[str]:
    """The code of the run_agent or load_toolkit refusal whose fixed text ``text`` carries; None for any other text."""
    refusals = [
        *((message, code) for code, message in RUN_AGENT_FETCH_REFUSALS.items()),
        *((message, code) for code, message in DISCOVERED_TOOLKIT_REFUSALS.items()),
        (RUN_AGENT_UNKNOWN_REFERENCE, 'unknown_reference'), (LOAD_TOOLKIT_UNKNOWN_REFERENCE, 'unknown_reference'),
        (RUN_AGENT_TOOLKIT_REFERENCE, 'wrong_kind'), (LOAD_TOOLKIT_AGENT_REFERENCE, 'wrong_kind'),
        (RUN_AGENT_UNKNOWN_VARIABLES, 'unknown_variables'), (RUN_AGENT_MISSING_VARIABLES, 'missing_variables'),
        (RUN_AGENT_TURN_LIMIT, 'turn_limit'), (LOAD_TOOLKIT_TURN_LIMIT, 'turn_limit'),
        (RUN_AGENT_CONVERSATION_LIMIT, 'conversation_limit'), (LOAD_TOOLKIT_CONVERSATION_LIMIT, 'conversation_limit'),
    ]
    return next((code for message, code in refusals if message.split('{', 1)[0] in str(text or '')), None)


def call_outcome(tool_name: str, text, failed: bool) -> dict:
    """How a search_capabilities, run_agent or load_toolkit call ended, for the worker's usage row: ``ok``, a refusal
    code or ``error``; a search also says how many entries it returned, and ``no_result`` or ``no_query``."""
    if failed:
        return {'outcome': refusal_code(text) or 'error'}
    if tool_name != SEARCH_CAPABILITIES_TOOL_NAME:
        return {'outcome': 'ok'}
    if str(text or '') == SEARCH_CAPABILITIES_NO_QUERY:
        return {'outcome': 'no_query', 'results': 0}
    results = str(text or '').count(CAPABILITY_ENTRY.split('{', 1)[0] + ' ')
    return {'outcome': 'ok' if results else 'no_result', 'results': results}
