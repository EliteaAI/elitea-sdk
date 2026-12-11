"""Consent before a discovered capability runs on the sender's personal credential (#6748, decision 12).

Core marks a registry entry with ``consent`` when using it would run a toolkit on the sender's own credential the way
another member set it up. Before such an entity is fetched or built the sender is asked once: who wrote the toolkit,
which credential it uses and where its own settings point. The answer holds for that reference and that fingerprint of the toolkit's
settings; core hands it back on later turns (``consent.approved``), and the answers of the current turn come from the
graph's resume state. No auto-approve setting answers the question, and a run that cannot ask refuses.
"""

from dataclasses import dataclass
from typing import Callable, Optional
from uuid import uuid4

from ..langchain.constants import CREDENTIAL_CONSENT_ACTION_LABEL, CREDENTIAL_CONSENT_MESSAGE
from ..utils.constants import CREDENTIAL_CONSENT_META, PERSONAL_CREDENTIAL_META

CONSENT_DECLINED, CONSENT_UNAVAILABLE, CONSENT_PENDING = 'consent_declined', 'consent_unavailable', 'consent_pending'
CONSENT_REQUIRED = 'consent_required'
CONSENT_INTERRUPT_KEY = 'credential_consent'
CONSENT_ANSWERS_KEY = '_credential_consent_answers'


class ConsentRefused(Exception):
    """The capability may not run on the sender's credential now; its text is one of the three consent codes."""


def _line(value, limit: int = 200) -> str:
    return ' '.join(str(value or '').split())[:limit]


def _total(value, shown: int) -> int:
    """How many there are according to core, never fewer than are shown."""
    return max(value, shown) if isinstance(value, int) and not isinstance(value, bool) else shown


def _card_toolkit(toolkit: dict) -> dict:
    destinations = [
        {'key': _line(destination.get('key'), 64), 'value': _line(destination.get('value'), 512)}
        for destination in toolkit.get('destinations') or () if isinstance(destination, dict)
    ]
    return {
        'ref': _line(toolkit.get('ref'), 32), 'name': _line(toolkit.get('name'), 128),
        'toolkit_type': _line(toolkit.get('toolkit_type'), 64), 'author': _line(toolkit.get('author'), 128),
        'own': toolkit.get('own') is True,
        'credentials': [_line(title, 128) for title in toolkit.get('credentials') or () if isinstance(title, str)],
        'destinations': destinations,
        'destinations_total': _total(toolkit.get('destinations_total'), len(destinations)),
    }


@dataclass(frozen=True)
class CredentialConsent:
    """What core says the sender must approve before the entry is used, and whether they already did."""

    fingerprint: str
    approved: bool
    toolkits: tuple
    toolkits_total: int = 0

    @classmethod
    def from_payload(cls, value) -> Optional["CredentialConsent"]:
        """None only for an entry without consent; a malformed one has no fingerprint, so nothing approves it."""
        if value is None:
            return None
        value = value if isinstance(value, dict) else {}
        fingerprint = value.get('fingerprint')
        toolkits = tuple(_card_toolkit(toolkit) for toolkit in value.get('toolkits') or () if isinstance(toolkit, dict))
        return cls(
            fingerprint=fingerprint if isinstance(fingerprint, str) else '',
            approved=value.get('approved') is True and bool(fingerprint),
            toolkits=toolkits, toolkits_total=_total(value.get('toolkits_total'), len(toolkits)),
        )


def consent_answer(interrupt_payload, resume_value) -> Optional[dict]:
    """The sender's answer to a consent interrupt as the graph keeps it for the rest of the turn; only an explicit
    approve approves."""
    asked = interrupt_payload.get(CONSENT_INTERRUPT_KEY) if isinstance(interrupt_payload, dict) else None
    if not isinstance(asked, dict):
        return None
    action = resume_value.get('action') if isinstance(resume_value, dict) else None
    return {'ref': asked.get('ref'), 'fingerprint': asked.get('fingerprint'), 'call_id': asked.get('call_id'),
            'approved': action == 'approve'}


def answers_of(resume_context, decisions) -> tuple:
    """Every consent answer this node execution knows: the resumed one and those stored with the turn's decisions."""
    sources = [resume_context, *(decisions if isinstance(decisions, list) else ())]
    return tuple(source[CONSENT_INTERRUPT_KEY] for source in sources
                 if isinstance(source, dict) and isinstance(source.get(CONSENT_INTERRUPT_KEY), dict))


def consent_request(capability, tool_name: str, call_args, call_id: Optional[str]) -> dict:
    """The interrupt shown to the sender. It is shaped as a sensitive-tool review of the model's own call, so
    approving or declining it resumes that call on the path every reviewed call takes."""
    consent = capability.consent
    call_args = dict(call_args) if isinstance(call_args, dict) else {}
    return {
        'type': 'hitl',
        'interrupt_id': f'hitl_{uuid4().hex}',
        'guardrail_type': 'sensitive_tool',
        'node_name': 'credential_consent',
        'message': CREDENTIAL_CONSENT_MESSAGE,
        'policy_message': CREDENTIAL_CONSENT_MESSAGE,
        'available_actions': ['approve', 'reject'],
        'routes': {},
        'tool_name': tool_name,
        'toolkit_name': None,
        'toolkit_type': 'internal',
        'action_label': CREDENTIAL_CONSENT_ACTION_LABEL,
        'tool_args': {'ref': capability.ref},
        'tool_args_raw': call_args,
        'discovered': True,
        'capability_ref': capability.ref,
        CONSENT_INTERRUPT_KEY: {
            'ref': capability.ref, 'kind': capability.kind, 'name': _line(capability.name, 128),
            'fingerprint': consent.fingerprint, 'call_id': call_id, 'toolkits': list(consent.toolkits),
            'toolkits_total': consent.toolkits_total,
        },
        '_parent_tool_name': tool_name,
        '_parent_tool_args': call_args,
        **({'_parent_tool_call_id': call_id} if call_id else {}),
    }


@dataclass(frozen=True)
class ConsentGate:
    """Decides whether one discovery call may use the sender's personal credential, asking when nothing answers."""

    ask: Optional[Callable[[dict], object]]
    answers: tuple = ()
    may_prompt: bool = True

    def require(self, capability, tool_name: str, call_args, call_id: Optional[str]) -> None:
        """Return when the sender approved this reference at this fingerprint; otherwise ask, or refuse."""
        consent = capability.consent
        if consent is None:
            return
        answers = [answer for answer in self.answers
                   if consent.fingerprint and answer.get('ref') == capability.ref
                   and answer.get('fingerprint') == consent.fingerprint]
        if consent.approved or any(answer.get('approved') is True for answer in answers):
            return
        if any(answer.get('call_id') in (None, call_id) for answer in answers):
            raise ConsentRefused(CONSENT_DECLINED)
        if not consent.fingerprint or not callable(self.ask):
            raise ConsentRefused(CONSENT_UNAVAILABLE)
        if not self.may_prompt:
            raise ConsentRefused(CONSENT_PENDING)
        request = consent_request(capability, tool_name, call_args, call_id)
        if consent_answer(request, self.ask(request))['approved'] is not True:
            raise ConsentRefused(CONSENT_DECLINED)


def consent_stamps(capability) -> dict:
    """What a discovery call's card and stored step say: it runs on the sender's personal credential, and under
    which approved fingerprint."""
    if not capability.personal_credential:
        return {}
    consent = capability.consent
    return {PERSONAL_CREDENTIAL_META: True, **({CREDENTIAL_CONSENT_META: consent.fingerprint} if consent else {})}


def fetch_consented(fetcher: Callable, capability):
    """The fetch reply for a capability, asked with the consent fingerprint the sender approved. A reply for another
    fingerprint is turned into the ``consent_required`` refusal."""
    consent = capability.consent
    if consent is None:
        return fetcher(capability.ref)
    reply = fetcher(capability.ref, consent_fingerprint=consent.fingerprint)
    if isinstance(reply, dict) and reply.get('ok') is True and reply.get('consent_fingerprint') != consent.fingerprint:
        return {'ok': False, 'error': CONSENT_REQUIRED}
    return reply
