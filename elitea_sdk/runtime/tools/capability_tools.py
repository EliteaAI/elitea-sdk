"""Automatic discovery of the skills, agents, pipelines and toolkits of a model chat's project (#6748).

When the run configuration carries ``project_capabilities``, the turn's skills and the agents, pipelines and toolkits
elitea_core sent form one registry. A small registry is listed in the cached prefix; a large one is ranked against
the user's request for the uncached suffix and searched by the model with ``search_capabilities``. Skills keep
``load_skill`` by name; every other kind is addressed by its reference.
"""

import logging
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable, List, Literal, Optional
from xml.sax.saxutils import escape as xml_escape

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from ..langchain.constants import (
    CAPABILITY_DISCOVERY_PROMPT,
    CAPABILITY_ENTRY,
    CAPABILITY_LIST,
    CAPABILITY_LIST_DEFAULTS,
    CAPABILITY_LIST_DESCRIPTION_MAX_CHARS,
    CAPABILITY_LIST_REMINDER_SUFFIX,
    CAPABILITY_SEARCH_REMINDER_SUFFIX,
    CAPABILITY_SUGGESTIONS_FOOTER,
    CAPABILITY_SUGGESTIONS_HEADER,
    CAPABILITY_SUGGESTIONS_LIMIT,
    CAPABILITY_SUGGESTION_MIN_SHARED_WORDS,
    LOAD_SKILL_DISCOVERY_ARGUMENT,
    LOAD_SKILL_DISCOVERY_TOOL_DESCRIPTION,
    LOAD_SKILL_UNKNOWN_DISCOVERY,
    REQUEST_FUNCTION_WORDS,
    SEARCH_CAPABILITIES_NO_MATCH,
    SEARCH_CAPABILITIES_NO_QUERY,
    SEARCH_CAPABILITIES_QUERY_HEADER,
    SEARCH_CAPABILITIES_QUERY_LIMIT,
    SEARCH_CAPABILITIES_TOOL_DESCRIPTION,
    SEARCH_CAPABILITIES_TOOL_NAMES_LIMIT,
    SEARCH_SKILLS_DESCRIPTION_MAX_CHARS,
    SEARCH_SKILLS_RESULT_LIMIT,
    SEARCH_SKILLS_STOPWORDS,
    SKILL_SUGGESTIONS_SCORE_FLOOR,
)
from .capability_outcomes import SEARCH_CAPABILITIES_TOOL_NAME
from .credential_consent import CredentialConsent
from .discovered_toolkits import (
    INVOKE_DISCOVERED_TOOL_NAME,
    LOAD_TOOLKIT_TOOL_NAME,
    TOOLKIT_KINDS,
    InvokeDiscoveredToolTool,
    LoadToolkitTool,
)
from .run_agent import RUN_AGENT_TOOL_NAME, RUNNABLE_KINDS, RunAgentTool, _current_turn
from .skill_tools import (
    BM25Index,
    LoadSkillTool,
    SkillRegistry,
    _shorten,
    _tokenize,
    append_skill_file_tools,
    build_request_query,
    build_skill_ranker,
    extract_request_text,
    parse_skill_query,
)

logger = logging.getLogger(__name__)

SKILL_KIND = 'skill'
REFERENCED_KINDS = frozenset(('agent', 'pipeline', 'toolkit'))
RESERVED_DISCOVERY_TOOL_NAMES = frozenset((SEARCH_CAPABILITIES_TOOL_NAME, 'run_agent', 'load_toolkit', 'invoke_discovered_tool'))
CapabilityKind = Literal['agent', 'pipeline', 'toolkit', 'skill']
OFFERED_BY_LIST, OFFERED_BY_SUGGESTION, OFFERED_BY_SEARCH = 'listed', 'suggested', 'searched'
REFERENCING_TOOL_NAMES = frozenset((RUN_AGENT_TOOL_NAME, LOAD_TOOLKIT_TOOL_NAME, INVOKE_DISCOVERED_TOOL_NAME))


def _single_line(text) -> str:
    return ' '.join(str(text or '').split())


def _declared_variables(entry: dict) -> tuple:
    """The entry's variables as (name, has_default) pairs."""
    return tuple(
        (str(variable['name']), bool(variable.get('has_default')))
        for variable in entry.get('variables') or () if isinstance(variable, dict) and variable.get('name')
    )


@dataclass(frozen=True)
class Capability:
    """One registry entry as the model sees it: display text on one line, a reference unless it is a skill."""

    kind: str
    name: str
    description: str
    ref: Optional[str] = None
    toolkit_type: str = ''
    tool_names: tuple = ()
    entity_id: Optional[int] = None
    variables: tuple = ()
    personal_credential: bool = False
    consent: Optional[CredentialConsent] = None
    skill_id: Optional[int] = None

    @classmethod
    def from_payload(cls, entry: dict) -> "Capability":
        consent = CredentialConsent.from_payload(entry.get('consent'))
        return cls(
            kind=entry['kind'], name=_single_line(entry.get('name')), description=_single_line(entry.get('description')),
            ref=str(entry['ref']), toolkit_type=_single_line(entry.get('toolkit_type')),
            tool_names=tuple(_single_line(name) for name in entry.get('tool_names') or () if _single_line(name)),
            entity_id=entry.get('id'), variables=_declared_variables(entry),
            personal_credential=entry.get('personal_credential') is True or consent is not None, consent=consent,
        )

    @classmethod
    def from_skill(cls, skill: dict, rankable: bool = False) -> "Capability":
        """A skill; only a skill of the chat's project is scored by the platform, which keys it by its id."""
        return cls(kind=SKILL_KIND, name=_single_line(skill.get('name')),
                   description=_single_line(skill.get('description')),
                   skill_id=skill.get('skill_id') if rankable else None)

    @property
    def sort_key(self) -> tuple:
        return self.kind, self.name.casefold(), self.ref or ''

    @property
    def ranking_ref(self) -> Optional[str]:
        """What the platform's similarity scores name this entry by; a skill has no reference of its own."""
        return self.ref or (f'{SKILL_KIND}:{self.skill_id}' if self.skill_id is not None else None)

    def composed_text(self) -> str:
        """What the ranker reads besides the name: kind, description, toolkit type and tool names."""
        return ' '.join(part for part in (self.kind, self.description, self.toolkit_type, *self.tool_names) if part)


def _is_referenced_entry(entry) -> bool:
    return isinstance(entry, dict) and entry.get('kind') in REFERENCED_KINDS and bool(entry.get('ref'))


def _read_list_bound(settings: dict, key: str) -> int:
    value = settings.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else CAPABILITY_LIST_DEFAULTS[key]


def _escape_attribute(value: str) -> str:
    return xml_escape(value, {'"': '&quot;'})


def render_capability_line(capability: Capability, description_chars: int, tool_names=()) -> str:
    """One entry on one line, every attribute and the description XML-escaped."""
    attributes = (
        ('ref', capability.ref), ('kind', capability.kind), ('name', capability.name),
        ('type', capability.toolkit_type), ('tools', ', '.join(tool_names)),
    )
    return CAPABILITY_ENTRY.format(
        attributes=''.join(f' {key}="{_escape_attribute(value)}"' for key, value in attributes if value),
        description=xml_escape(_shorten(capability.description, description_chars)),
    )


def is_named_by(capability: Capability, query: str) -> bool:
    return capability.name.casefold() == query.strip().strip('"').strip().casefold()


def combine_rankings(query: str, keyword: list, similar: list, similarities: dict, keyword_share: float) -> list:
    """Keyword matches and entries similar to the query in one order: an entry the query names, the best keyword
    match, the similar entries best first, then keyword matches that have no similarity score. An entry is never
    left out for lacking a score, and a keyword match with a score below the floor is left to the similar ones."""
    named = [capability for _score, capability in keyword if is_named_by(capability, query)]
    best = [capability for _score, capability in keyword[:1]]
    unscored = [
        capability for score, capability in keyword
        if capability.ranking_ref not in similarities and score >= keyword[0][0] * keyword_share
    ]
    # By identity: an entry that carries a consent holds dicts and has no hash
    ordered = {}
    for capability in [*named, *best, *similar, *unscored]:
        ordered.setdefault(id(capability), capability)
    return list(ordered.values())


def select_with_reserved_slots(scored: list, limit: int) -> list:
    """The best entry of each kind first, then the remaining slots by score, returned in score order."""
    best_of_kind = {}
    for position, (_score, capability) in enumerate(scored):
        best_of_kind.setdefault(capability.kind, position)
    reserved = sorted(best_of_kind.values())[:limit]
    unreserved = [position for position in range(len(scored)) if position not in reserved]
    return [scored[position][1] for position in sorted(reserved + unreserved[:limit - len(reserved)])]


class CapabilityRegistry:
    """The turn's skills, agents, pipelines and toolkits; agents, pipelines and toolkits are resolved by reference.
    It also keeps, for the run, the references its suggestions offered and its searches returned."""

    def __init__(self, capabilities: list, settings: Optional[dict] = None, counts: Optional[dict] = None,
                 ranking: Optional[dict] = None, ranker: Optional[Callable] = None):
        self.capabilities = tuple(sorted(capabilities, key=lambda capability: capability.sort_key))
        self.settings = settings or {}
        self.counts = counts or {}
        self.similarity_floor = (ranking or {}).get('floor')
        self._ranker = ranker if isinstance(self.similarity_floor, (int, float)) and callable(ranker) else None
        self._similarities = {}
        self._by_ref = {capability.ref: capability for capability in self.capabilities if capability.ref}
        self._ranked_requests = {}
        self.suggested_refs = ()
        self.searched_refs = set()

    @classmethod
    def from_sources(cls, project_capabilities: dict, skill_registry: SkillRegistry,
                     ranker: Optional[Callable] = None, project_skills=None) -> "CapabilityRegistry":
        referenced, seen_refs = [], set()
        for entry in project_capabilities.get('entries') or []:
            if _is_referenced_entry(entry) and str(entry['ref']) not in seen_refs:
                seen_refs.add(str(entry['ref']))
                referenced.append(Capability.from_payload(entry))
        scored_skills = {(skill.get('skill_project_id'), skill.get('skill_id'))
                         for skill in project_skills or [] if isinstance(skill, dict)}
        skills = [Capability.from_skill(skill, (skill.get('skill_project_id'), skill.get('skill_id')) in scored_skills)
                  for skill in skill_registry.disclosable]
        ranking = project_capabilities.get('ranking')
        return cls(referenced + skills, project_capabilities.get('settings'), project_capabilities.get('counts'),
                   ranking if isinstance(ranking, dict) and ranking.get('mode') == 'embeddings' else None, ranker)

    def __len__(self) -> int:
        return len(self.capabilities)

    @property
    def kinds(self) -> frozenset:
        return frozenset(capability.kind for capability in self.capabilities)

    def resolve(self, ref: str) -> Optional[Capability]:
        return self._by_ref.get((ref or '').strip())

    @cached_property
    def index(self) -> BM25Index:
        logger.info("[Capabilities] Indexing %d capabilities for this run", len(self.capabilities))
        return BM25Index([
            {'name': capability.name, 'description': capability.composed_text(), 'capability': capability}
            for capability in self.capabilities
        ])

    @cached_property
    def listing(self) -> str:
        """Every entry in the cached prefix, or empty when the registry is over either bound of the list."""
        max_entries = _read_list_bound(self.settings, 'list_max_entries')
        if not self.capabilities or len(self.capabilities) > max_entries:
            return ''
        entries = '\n'.join(
            render_capability_line(capability, CAPABILITY_LIST_DESCRIPTION_MAX_CHARS) for capability in self.capabilities
        )
        if len(entries.encode('utf-8')) > _read_list_bound(self.settings, 'list_max_bytes'):
            logger.info("[Capabilities] %d capabilities exceed the list byte bound; not listing", len(self.capabilities))
            return ''
        return CAPABILITY_LIST.format(entries=entries)

    def rank(self, query: str) -> list:
        return [(score, document['capability']) for score, document in self.index.rank_scored(query, None)]

    @cached_property
    def _words(self) -> dict:
        """``{entry identity: (its distinct words but its kind, the words of its name)}``, as a suggestion query reads them."""
        return {
            id(capability): (frozenset(build_suggestion_query(' '.join(filter(None, (
                capability.name, capability.description, capability.toolkit_type, *capability.tool_names)))).split()),
                frozenset(build_suggestion_query(capability.name).split()))
            for capability in self.capabilities
        }

    def is_suggestible_for(self, capability: Capability, request_words: set) -> bool:
        """Whether the request shares enough words with the entry, or names it: every word of its name is there."""
        words, name_words = self._words[id(capability)]
        return len(request_words & words) >= CAPABILITY_SUGGESTION_MIN_SHARED_WORDS or bool(
            name_words and name_words <= request_words)

    def rank_request(self, task) -> list:
        """Every entry matching the user's request that it shares enough words with or names, function words aside,
        best first; ranked once per request for the run."""
        query = build_request_query(task)
        if query not in self._ranked_requests:
            words = set(build_suggestion_query(task).split())
            self._ranked_requests[query] = [
                (score, capability) for score, capability in self.rank(query) if self.is_suggestible_for(capability, words)
            ] if query else []
        return self._ranked_requests[query]

    def fetch_similarities(self, texts: list) -> None:
        """Ask once for the similarity scores of texts not asked before; whatever comes back is kept for the run,
        so a text is ranked the same way every time. A text the platform cannot score is ranked by keywords."""
        missing = [text for text in dict.fromkeys(texts) if text and text not in self._similarities]
        if self._ranker is None or not missing:
            return
        try:
            scored = self._ranker(missing)
        except Exception as error:  # pylint: disable=W0718
            logger.warning("[Capabilities] No similarity scores this time (%s)", type(error).__name__)
            scored = None
        answers = scored if isinstance(scored, list) and len(scored) == len(missing) else [None] * len(missing)
        self._similarities.update(
            (text, answer if isinstance(answer, dict) else None) for text, answer in zip(missing, answers))

    def similarities(self, text: str) -> Optional[dict]:
        """``{ranking reference: cosine}`` of the entries the platform scored for this text; None means keywords."""
        self.fetch_similarities([text])
        return self._similarities.get(text)

    def similar(self, similarities: dict) -> list:
        """The entries at or above the similarity floor, most similar first."""
        scored = [(similarities[capability.ranking_ref], capability) for capability in self.capabilities
                  if isinstance(similarities.get(capability.ranking_ref), (int, float))]
        return [capability for score, capability in sorted(scored, key=lambda pair: -pair[0])
                if score >= self.similarity_floor]

    def search(self, query: str, kind: Optional[str] = None, limit: int = SEARCH_SKILLS_RESULT_LIMIT) -> list:
        keyword = self.rank(query)
        similarities = self.similarities(query)
        found = [capability for _score, capability in keyword] if similarities is None else combine_rankings(
            query, keyword, self.similar(similarities), similarities, keyword_share=0)
        return [capability for capability in found if kind is None or capability.kind == kind][:limit]

    def offered_refs(self) -> tuple:
        """``(how, references)`` of the agents, pipelines and toolkits the prompt offered: all of them when listed,
        else the suggested ones."""
        if self.listing:
            return OFFERED_BY_LIST, tuple(self._by_ref)
        return OFFERED_BY_SUGGESTION, self.suggested_refs

    def found_by(self, ref: str) -> Optional[str]:
        """How this run offered the reference: listed, suggested or searched; None when it did not."""
        if ref in self._by_ref and self.listing:
            return OFFERED_BY_LIST
        if ref in self.suggested_refs:
            return OFFERED_BY_SUGGESTION
        return OFFERED_BY_SEARCH if ref in self.searched_refs else None


def build_suggestion_query(task) -> str:
    """The user's request as a suggestion query: the ranking query without function words."""
    return ' '.join(word for word in build_request_query(task).split() if word not in REQUEST_FUNCTION_WORDS)


def best_matching_tool_names(capability: Capability, query: str) -> list:
    """The toolkit's tool names, those sharing most query terms first, cut to the result limit."""
    query_terms = set(parse_skill_query(query)[0]) - SEARCH_SKILLS_STOPWORDS
    shared_terms = [len(query_terms & set(_tokenize(name))) for name in capability.tool_names]
    ordered = sorted(range(len(capability.tool_names)), key=lambda position: -shared_terms[position])
    return [capability.tool_names[position] for position in ordered[:SEARCH_CAPABILITIES_TOOL_NAMES_LIMIT]]


def render_search_result(capability: Capability, query: str) -> str:
    tool_names = best_matching_tool_names(capability, query) if capability.kind == 'toolkit' else ()
    return render_capability_line(capability, SEARCH_SKILLS_DESCRIPTION_MAX_CHARS, tool_names)


class SearchCapabilitiesInput(BaseModel):
    query: Optional[str] = Field(
        default=None,
        description='Short description of one thing the user needs, in plain words. Wrap words in double quotes to require that exact phrase.',
    )
    queries: Optional[List[str]] = Field(
        default=None, max_length=SEARCH_CAPABILITIES_QUERY_LIMIT,
        description='Up to 4 short queries, one per distinct need, when the request needs several capabilities.',
    )
    kind: Optional[CapabilityKind] = Field(default=None, description='Search only this kind. Omit to search every kind.')


class SearchCapabilitiesTool(BaseTool):
    name: str = SEARCH_CAPABILITIES_TOOL_NAME
    description: str = SEARCH_CAPABILITIES_TOOL_DESCRIPTION
    args_schema: type[BaseModel] = SearchCapabilitiesInput
    registry: Any = Field(exclude=True)
    metadata: dict = {
        "toolkit_type": "internal",
        "toolkit_name": "capability_search",
        "display_name": "Capability Search",
    }

    def _search_one(self, query: str, kind: Optional[str]) -> str:
        matches = self.registry.search(query, kind)
        self.registry.searched_refs.update(capability.ref for capability in matches if capability.ref)
        logger.info("[Capabilities] search_capabilities returned %d of %d capabilities", len(matches), len(self.registry))
        if not matches:
            return SEARCH_CAPABILITIES_NO_MATCH
        return '\n'.join(render_search_result(capability, query) for capability in matches)

    def _search(self, query: Optional[str], queries: Optional[List[str]], kind: Optional[str]) -> str:
        requested = [text.strip() for text in [query, *(queries or [])] if isinstance(text, str) and text.strip()]
        distinct = list(dict.fromkeys(requested))[:SEARCH_CAPABILITIES_QUERY_LIMIT]
        if not distinct:
            return SEARCH_CAPABILITIES_NO_QUERY
        self.registry.fetch_similarities(distinct)
        if len(distinct) == 1:
            return self._search_one(distinct[0], kind)
        return '\n\n'.join(
            f"{SEARCH_CAPABILITIES_QUERY_HEADER.format(query=text)}\n{self._search_one(text, kind)}" for text in distinct
        )

    def _run(self, query: Optional[str] = None, queries: Optional[List[str]] = None, kind: Optional[str] = None,
             run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        return self._search(query, queries, kind)

    async def _arun(self, query: Optional[str] = None, queries: Optional[List[str]] = None, kind: Optional[str] = None,
                    run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        return self._search(query, queries, kind)


@dataclass(frozen=True)
class KindBoundTool:
    """A discovery tool bound after search_capabilities only on turns whose registry holds one of its kinds."""

    kinds: frozenset
    build: Callable[[CapabilityRegistry], BaseTool]


KIND_BOUND_TOOLS: tuple = (
    KindBoundTool(RUNNABLE_KINDS, lambda registry: RunAgentTool(registry=registry)),
    KindBoundTool(TOOLKIT_KINDS, lambda registry: LoadToolkitTool(registry=registry)),
    KindBoundTool(TOOLKIT_KINDS, lambda registry: InvokeDiscoveredToolTool(registry=registry)),
)


class LoadSkillDiscoveryInput(BaseModel):
    skill: str = Field(description=LOAD_SKILL_DISCOVERY_ARGUMENT)


class CapabilityRunCache:
    """The run's capability registry, rebuilt only when the configuration hands over different source objects, and
    the Applications and toolkits built for its discovered entities, by entity id, with the toolkit builds that
    failed. All of them were built for the sender of the registry they came with, so a new registry drops them."""

    def __init__(self):
        self._sources = None
        self._registry = None
        self.applications = {}
        self.toolkits = {}
        self.toolkit_build_failures = {}
        self._wrapped_originals = []

    def registry(self, project_capabilities: dict, attached_skills, project_skills,
                 skill_registry: SkillRegistry, ranker: Optional[Callable] = None) -> CapabilityRegistry:
        sources = (project_capabilities, attached_skills, project_skills)
        if self._sources is None or any(current is not cached for current, cached in zip(sources, self._sources)):
            self._sources = sources
            self._registry = CapabilityRegistry.from_sources(project_capabilities, skill_registry, ranker, project_skills)
            self.applications = {}
            self.toolkits = {}
            self.toolkit_build_failures = {}
        return self._registry

    def wrapped(self, tool: BaseTool, wrap: Callable[[BaseTool], BaseTool]) -> BaseTool:
        """A discovered tool wrapped for the run."""
        # Middleware caches its wrappers by id(tool); an original kept alive cannot hand its id to a later tool
        self._wrapped_originals.append(tool)
        return wrap(tool)


def is_discovery_requested(configurable: dict) -> bool:
    return isinstance(configurable.get('project_capabilities'), dict)


def collides_with_discovery(bound_tools) -> bool:
    """Whether a tool already bound to the chat takes the name of a discovery tool."""
    return any(getattr(tool, 'name', None) in RESERVED_DISCOVERY_TOOL_NAMES for tool in bound_tools)


def discovery_tool_names(bound_tools) -> set:
    """The discovery tools among the bound tools; with no collision a reserved name is always a discovery tool."""
    return {tool.name for tool in bound_tools if getattr(tool, 'name', None) in RESERVED_DISCOVERY_TOOL_NAMES}


def build_discovery_tools(
    run_cache: CapabilityRunCache, project_capabilities: dict, attached_skills=None, invoked_skills=None,
    project_skills=None, skill_search=None, skill_body_fetcher=None, skill_file_fetcher=None, skill_script_runner=None,
    capability_ranker=None,
) -> List[BaseTool]:
    """search_capabilities, the tools of the kinds the registry holds, then load_skill and its file tools when the
    turn has skills. Nothing at all when the registry is empty: there is nothing to search."""
    skill_registry = SkillRegistry.from_sources(attached_skills, project_skills, build_skill_ranker(skill_search))
    registry = run_cache.registry(project_capabilities, attached_skills, project_skills, skill_registry,
                                  capability_ranker)
    if not len(registry):
        return []
    tools = [SearchCapabilitiesTool(registry=registry)] + [
        spec.build(registry) for spec in KIND_BOUND_TOOLS if spec.kinds & registry.kinds
    ]
    logger.debug("[Capabilities] Binding %s over %d capabilities", [tool.name for tool in tools], len(registry))
    if not len(skill_registry):
        return tools
    loader = LoadSkillTool(
        registry=skill_registry, invoked_skills=invoked_skills or [], body_fetcher=skill_body_fetcher,
        description=LOAD_SKILL_DISCOVERY_TOOL_DESCRIPTION, args_schema=LoadSkillDiscoveryInput,
        unknown_message=LOAD_SKILL_UNKNOWN_DISCOVERY,
    )
    return append_skill_file_tools(
        skill_registry, tools + [loader], loader, invoked_skills, skill_file_fetcher, skill_script_runner,
    )


def render_capability_prefix(registry: CapabilityRegistry) -> str:
    """The constant instruction, followed by the whole registry when it is within the list bounds."""
    return '\n\n'.join(part for part in (CAPABILITY_DISCOVERY_PROMPT, registry.listing) if part)


def render_capability_suggestions(registry: CapabilityRegistry, task, excluded_skill_names=(),
                                  skills_suggested: bool = True) -> str:
    """The entries matching the request above the floor, one slot reserved per kind; skills only when allowed."""
    excluded = {(name or '').strip().lower() for name in excluded_skill_names}

    def may_be_suggested(capability: Capability) -> bool:
        return capability.kind != SKILL_KIND or (skills_suggested and capability.name.lower() not in excluded)

    eligible = [(score, capability) for score, capability in registry.rank_request(task) if may_be_suggested(capability)]
    request = extract_request_text(task)
    similarities = registry.similarities(request)
    if similarities is None:
        qualified = [capability for score, capability in eligible
                     if score >= eligible[0][0] * SKILL_SUGGESTIONS_SCORE_FLOOR]
    else:
        qualified = combine_rankings(
            request, eligible, [capability for capability in registry.similar(similarities) if may_be_suggested(capability)],
            similarities, SKILL_SUGGESTIONS_SCORE_FLOOR)
    if not qualified:
        return ''
    selected = select_with_reserved_slots(
        [(position, capability) for position, capability in enumerate(qualified)], CAPABILITY_SUGGESTIONS_LIMIT,
    )
    registry.suggested_refs = tuple(capability.ref for capability in selected if capability.ref)
    logger.info("[Capabilities] Suggesting %d of %d capabilities for this request", len(selected), len(registry))
    entries = '\n'.join(render_search_result(capability, request) for capability in selected)
    return f"{CAPABILITY_SUGGESTIONS_HEADER}\n{entries}\n{CAPABILITY_SUGGESTIONS_FOOTER}"


def render_capability_suffix(registry: CapabilityRegistry, task, excluded_skill_names=(),
                             skills_suggested: bool = True) -> str:
    """The uncached part: the list's reminder alone, or the suggestions followed by the search reminder."""
    if registry.listing:
        return CAPABILITY_LIST_REMINDER_SUFFIX
    suggestions = render_capability_suggestions(registry, task, excluded_skill_names, skills_suggested)
    return '\n\n'.join(part for part in (suggestions, CAPABILITY_SEARCH_REMINDER_SUFFIX) if part)


def referenced_in(messages) -> set:
    """The references the model's run_agent, load_toolkit and invoke_discovered_tool calls named in these messages."""
    return {
        str((call.get('args') or {}).get('ref') or '').strip()
        for message in messages if isinstance(message, AIMessage)
        for call in message.tool_calls or () if call.get('name') in REFERENCING_TOOL_NAMES
        and isinstance(call.get('args'), dict)
    }


def unused_offer(registry: CapabilityRegistry, messages) -> Optional[dict]:
    """What this turn's prompt offered of agents, pipelines and toolkits and no call of the turn named: the counts,
    and the references too when they were suggested (a list names every entry, so only its count is kept). None
    when nothing offered went unused."""
    offered_by, offered = registry.offered_refs()
    used = referenced_in(_current_turn(messages))
    unused = [ref for ref in offered if ref not in used]
    if not unused:
        return None
    refs = {'refs': unused[:CAPABILITY_SUGGESTIONS_LIMIT]} if offered_by == OFFERED_BY_SUGGESTION else {}
    return {'offered_by': offered_by, 'offered': len(offered), 'unused': len(unused), **refs}

