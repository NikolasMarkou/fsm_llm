"""
Pydantic models for fsm_llm.monitor.

Defines event, metric, configuration, and snapshot models used by
the collector, instance manager, and web dashboard.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    field_validator,
    model_serializer,
    model_validator,
)

from fsm_llm import LLMUsage
from fsm_llm.okf.constants import (
    OKF_MAX_FILE_BYTES,
)
from fsm_llm.skills.constants import (
    SKILL_MAX_FILE_BYTES,
)
from fsm_llm.text import capped_line

from .constants import (
    DEFAULT_AGENT_MAX_ITERATIONS,
    DEFAULT_AGENT_TIMEOUT_SECONDS,
    DEFAULT_BUILDER_MAX_TOKENS,
    DEFAULT_FSM_TEMPERATURE,
    DEFAULT_LOG_LEVEL,
    DEFAULT_MAX_EVENTS,
    DEFAULT_MAX_INSTANCES,
    DEFAULT_MAX_LOG_LINES,
    DEFAULT_MAX_RUNNING_AGENTS,
    DEFAULT_REFRESH_INTERVAL,
    LOG_LEVELS,
    MAX_AGENT_ITERATIONS,
    MAX_AGENT_TIMEOUT_SECONDS,
    MAX_ARTIFACT_TYPE_LENGTH,
    MAX_BUFFER_SIZE,
    MAX_BUILDER_TOKENS,
    MAX_COMMAND_LENGTH,
    MAX_INSTANCES_LIMIT,
    MAX_KNOWLEDGE_QUERY_CHARS,
    MAX_LABEL_LENGTH,
    MAX_LIBRARY_NAME_LENGTH,
    MAX_MESSAGE_LENGTH,
    MAX_REFRESH_INTERVAL,
    MAX_ROLE_PERSONA_CHARS,
    MAX_RUNNING_AGENTS_LIMIT,
    MAX_STUB_DESCRIPTION_LENGTH,
    MAX_STUB_NAME_LENGTH,
    MAX_STUB_RESPONSE_LENGTH,
    MAX_STUB_TOOLS,
    MAX_TASK_LENGTH,
    MAX_TEMPERATURE,
    MIN_BUFFER_SIZE,
    MIN_REFRESH_INTERVAL,
    MIN_TEMPERATURE,
    PIPELINE_DEFAULT_MAX_TOKENS,
    PIPELINE_DEFAULT_STEP_SECONDS,
    PIPELINE_MAX_CARDS,
    PIPELINE_MAX_DESCRIPTION_CHARS,
    PIPELINE_MAX_STEP_SECONDS,
    PIPELINE_MAX_TASK_CHARS,
)


class MonitorEvent(BaseModel):
    """A single observable event captured from the FSM system."""

    event_type: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    conversation_id: str | None = None
    source_state: str | None = None
    target_state: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    level: str = "INFO"
    message: str = ""


class LogRecord(BaseModel):
    """A captured log record from loguru."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    level: str = "INFO"
    message: str = ""
    module: str = ""
    function: str = ""
    line: int = 0
    conversation_id: str | None = None


class MetricSnapshot(BaseModel):
    """Point-in-time metric snapshot of the FSM system."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    active_conversations: int = 0
    total_events: int = 0
    total_errors: int = 0
    total_transitions: int = 0
    events_per_type: dict[str, int] = Field(default_factory=dict)
    states_visited: dict[str, int] = Field(default_factory=dict)
    # Agent counters
    active_agents: int = 0
    total_agent_iterations: int = 0
    total_tool_calls: int = 0
    # LLM calls and tokens of the managed FSMs and the attached API, read from
    # their interfaces' read-only ``usage()``; None when none reports one.
    usage: LLMUsage | None = None


def normalize_message_history(
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Normalize message format to {role, content} for the frontend.

    Handles both standard format ({"role": "user", "content": "..."}) and
    shorthand format ({"user": "..."} / {"system": "..."}).
    """
    normalized = []
    for msg in messages:
        if "role" in msg and "content" in msg:
            normalized.append(msg)
        elif "user" in msg:
            normalized.append({"role": "user", "content": msg["user"]})
        elif "system" in msg:
            normalized.append({"role": "system", "content": msg["system"]})
        else:
            keys = list(msg.keys())
            if keys:
                normalized.append({"role": keys[0], "content": msg[keys[0]]})
    return normalized


class _NoRoleKeyWhenNone(BaseModel):
    """A model with a ``role`` field that dumps with no ``role`` key when no role is worn (the
    bytes of a role-free FSM do not move)."""

    @model_serializer(mode="wrap")
    def _no_role_key_when_none(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if data.get("role") is None:
            data.pop("role", None)
        return data


class ConversationSnapshot(_NoRoleKeyWhenNone):
    """Snapshot of a single conversation's state."""

    conversation_id: str
    instance_id: str = ""  # owning FSM instance ID
    current_state: str = ""
    state_description: str = ""
    is_terminal: bool = False
    context_data: dict[str, Any] = Field(default_factory=dict)
    message_history: list[dict[str, str]] = Field(default_factory=list)
    stack_depth: int = 1
    last_extraction: dict[str, Any] | None = None
    last_transition: dict[str, Any] | None = None
    last_response: dict[str, Any] | None = None
    # Latest classification record per field, and the ambiguous-transition
    # classifier record of the last turn (both through ``redact_context``)
    classification_results: dict[str, Any] | None = None
    transition_classification: dict[str, Any] | None = None
    # ``{reply: bool, fields: [name]}`` when the last turn's reply or an
    # extraction was cut at ``max_tokens`` (the internal ``_cut_off`` key,
    # read before the internal keys are dropped); None when nothing was cut
    cut_off: dict[str, Any] | None = None
    # The NAME of the role the current state wears (core's ``current_state["role"]``); None
    # when the state wears none
    role: str | None = None


class ActivityItem(BaseModel):
    """Unified activity item representing an FSM conversation or an agent task."""

    item_id: str
    item_type: str  # "fsm_conversation" | "agent_task"
    instance_id: str = ""
    label: str = ""
    status: str = "active"  # "active" | "completed" | "failed" | "cancelled" | "ended"
    current_step: str = ""  # state for FSM, iteration info for agent
    detail: str = ""  # extra info (state description, agent type)
    message_count: int = 0  # messages for FSM, iterations for agent
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    is_terminal: bool = False


class StateInfo(_NoRoleKeyWhenNone):
    """Information about a single FSM state."""

    state_id: str
    description: str = ""
    purpose: str = ""
    is_initial: bool = False
    is_terminal: bool = False
    transition_count: int = 0
    transitions: list[TransitionInfo] = Field(default_factory=list)
    role: str | None = None  # the NAME of the role the state wears, else None


class RoleInfo(BaseModel):
    """One entry of the ``roles`` table of an FSM definition, for display: names and flags only.

    Contract: ``persona`` is one line of control-stripped text clipped to
    ``MAX_ROLE_PERSONA_CHARS`` (``None`` when the role has none or it is blank); ``instructions``
    are never shown; ``connection``, ``tools`` and ``approval`` are NAMES the host catalog
    resolves, never an object or a key; ``scope`` is the ``read_keys`` of the role's
    ``context_scope`` (``None`` when it sets none); ``max_seconds`` the role's own budget.
    """

    name: str
    persona: str | None = None
    connection: str | None = None
    tools: list[str] | None = None
    approval: str | None = None
    scope: list[str] | None = None
    max_seconds: float | None = None

    @field_validator("persona", mode="before")
    @classmethod
    def _clip_persona(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        return capped_line(value, MAX_ROLE_PERSONA_CHARS) or None


class TransitionInfo(BaseModel):
    """Information about a single FSM transition."""

    target_state: str
    description: str = ""
    priority: int = 100  # the core's default transition priority
    condition_count: int = 0
    has_logic: bool = False


class FSMSnapshot(BaseModel):
    """Snapshot of an FSM definition for display."""

    name: str = ""
    description: str = ""
    version: str = ""
    initial_state: str = ""
    persona: str | None = None
    state_count: int = 0
    states: list[StateInfo] = Field(default_factory=list)
    roles: list[RoleInfo] = Field(default_factory=list)  # the ``roles`` table, in order

    @model_serializer(mode="wrap")
    def _no_roles_key_when_empty(self, handler: SerializerFunctionWrapHandler) -> Any:
        """A definition with no ``roles`` table dumps with no ``roles`` key (the bytes of a role-free FSM)."""
        data = handler(self)
        if not data.get("roles"):
            data.pop("roles", None)
        return data


class MonitorConfig(BaseModel):
    """Configuration for the monitor.

    ``log_level`` is the minimum level the log sink records.
    ``max_events``/``max_log_lines`` size the global buffers (applied on
    change) and the buffers of instances launched afterwards.
    ``max_instances`` caps managed instances (the oldest finished ones are
    evicted first) and ``max_running_agents`` caps concurrent agent threads.
    ``auto_scroll_logs`` is a dashboard display preference. An unknown key is
    refused (a typo is never a silent no-op).
    """

    model_config = ConfigDict(extra="forbid")

    refresh_interval: float = Field(
        default=DEFAULT_REFRESH_INTERVAL,
        ge=MIN_REFRESH_INTERVAL,
        le=MAX_REFRESH_INTERVAL,
        allow_inf_nan=False,
    )
    max_events: int = Field(
        default=DEFAULT_MAX_EVENTS, ge=MIN_BUFFER_SIZE, le=MAX_BUFFER_SIZE
    )
    max_log_lines: int = Field(
        default=DEFAULT_MAX_LOG_LINES, ge=MIN_BUFFER_SIZE, le=MAX_BUFFER_SIZE
    )
    log_level: str = DEFAULT_LOG_LEVEL
    show_internal_keys: bool = False
    auto_scroll_logs: bool = True
    max_instances: int = Field(
        default=DEFAULT_MAX_INSTANCES, ge=1, le=MAX_INSTANCES_LIMIT
    )
    max_running_agents: int = Field(
        default=DEFAULT_MAX_RUNNING_AGENTS, ge=1, le=MAX_RUNNING_AGENTS_LIMIT
    )

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        level = str(v).upper()
        if level not in LOG_LEVELS:
            raise ValueError(f"log_level must be one of {', '.join(LOG_LEVELS)}")
        return level


# --- Instance Management Models ---


class InstanceInfo(BaseModel):
    """Summary of a managed instance for listing."""

    instance_id: str
    instance_type: str  # "fsm" | "agent"
    label: str = ""
    status: str = "running"  # "running" | "completed" | "failed" | "cancelled"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source: str = "custom"  # preset ID or "custom"
    conversation_count: int = 0
    agent_type: str = ""
    task: str = ""  # agent task (truncated)


class LaunchFSMRequest(BaseModel):
    """Request to launch an FSM from preset or raw JSON."""

    preset_id: str | None = None
    fsm_json: dict[str, Any] | None = None
    library_name: str | None = None  # an FSM saved in the library (`--library DIR`)
    model: str | None = None  # None or blank: env LLM_MODEL, else HTTP 400
    temperature: float = Field(
        default=DEFAULT_FSM_TEMPERATURE, ge=MIN_TEMPERATURE, le=MAX_TEMPERATURE
    )
    label: str = Field(default="", max_length=MAX_LABEL_LENGTH)


#: What a library document is: an FSM (``fsm_json``), or a workflow or an agent preset (an
#: executable ``document``, checked at origin ``model`` against the operator's allow-list).
LibraryKind = Literal["fsm", "workflow", "agent"]


class SaveLibraryRequest(BaseModel):
    """Request to save a document in the library under ``name``: an FSM in ``fsm_json`` (the
    default ``kind``), or a workflow or agent in ``document``."""

    model_config = ConfigDict(extra="forbid")  # a closed route: a stray field is a 422

    name: str
    kind: LibraryKind = "fsm"
    fsm_json: dict[str, Any] | None = None
    document: dict[str, Any] | None = None
    overwrite: bool = False
    inputs: list[str] = Field(default_factory=list, max_length=100)  # FSM host keys

    @model_validator(mode="after")
    def _the_document_of_the_kind(self) -> SaveLibraryRequest:
        own, other = (
            ("fsm_json", "document") if self.kind == "fsm" else ("document", "fsm_json")
        )
        if getattr(self, own) is None or getattr(self, other) is not None:
            raise ValueError(f"a {self.kind} is saved from {own} and takes no {other}")
        if self.inputs and self.kind != "fsm":
            raise ValueError(
                f"inputs are host keys of an FSM: a {self.kind} takes none"
            )
        return self


class ValidateFSMRequest(BaseModel):
    """Request to check an FSM or an executable: the definition itself (``fsm_json``), a
    workflow or agent ``document`` (with its ``kind``) or a library name (exactly one)."""

    model_config = ConfigDict(extra="forbid")  # a closed route: a stray field is a 422

    fsm_json: dict[str, Any] | None = None
    document: dict[str, Any] | None = None
    library_name: str | None = None
    kind: LibraryKind = "fsm"  # which library the name is in, and what ``document`` is
    inputs: list[str] = Field(default_factory=list, max_length=100)  # FSM host keys


class PipelineCard(BaseModel):
    """One step of a Steps pipeline as the page sends it. ``tools`` are NAMES chosen from the
    operator's catalog (``GET /api/pipeline/catalog``); the save refuses a name the operator's
    source does not offer. Only bounds are checked here: the compiler says which step and which
    agent or tool is wrong, in a 400."""

    model_config = ConfigDict(extra="forbid")  # a closed route: a stray field is a 422

    id: str = Field(..., max_length=MAX_LIBRARY_NAME_LENGTH)
    agent: str = Field(..., max_length=MAX_LIBRARY_NAME_LENGTH)
    task: str = Field(default="", max_length=PIPELINE_MAX_TASK_CHARS)
    tools: list[
        Annotated[str, StringConstraints(max_length=MAX_LIBRARY_NAME_LENGTH)]
    ] = Field(default_factory=list, max_length=MAX_STUB_TOOLS)


class SavePipelineRequest(BaseModel):
    """``POST /api/pipeline``: compile and save the Steps pipeline ``name`` (its FSM and the
    presets of its tool steps). A name that is not itself a Steps pipeline is never replaced."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=MAX_LIBRARY_NAME_LENGTH)
    description: str = Field(default="", max_length=PIPELINE_MAX_DESCRIPTION_CHARS)
    cards: list[PipelineCard] = Field(..., min_length=1, max_length=PIPELINE_MAX_CARDS)

    @field_validator("name")
    @classmethod
    def _not_the_catalog_path(cls, value: str) -> str:
        # GET /api/pipeline/catalog is the catalog, so a pipeline of that name could not be opened
        if value.strip().lower() == "catalog":
            raise ValueError("a pipeline cannot be named 'catalog'")
        return value


class RunPipelineRequest(BaseModel):
    """``POST /api/pipeline/run``: run the saved pipeline ``name`` on ``request`` in the
    background. ``seconds`` is the clock of each step's agent, ``max_tokens`` the reply limit of
    the one model interface of the run."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=MAX_LIBRARY_NAME_LENGTH)
    request: str = Field(..., min_length=1, max_length=MAX_TASK_LENGTH)
    model: str | None = None  # None or blank: env LLM_MODEL, else HTTP 400
    seconds: float = Field(
        default=PIPELINE_DEFAULT_STEP_SECONDS,
        gt=0,
        le=PIPELINE_MAX_STEP_SECONDS,
        allow_inf_nan=False,
    )
    max_tokens: int = Field(
        default=PIPELINE_DEFAULT_MAX_TOKENS, ge=1, le=MAX_BUILDER_TOKENS
    )


class StartConversationRequest(BaseModel):
    """Request to start a conversation on a launched FSM."""

    initial_context: dict[str, Any] = Field(default_factory=dict)


class SendMessageRequest(BaseModel):
    """Request to send a message to an FSM conversation."""

    message: str = Field(..., max_length=MAX_MESSAGE_LENGTH)
    conversation_id: str


class EndConversationRequest(BaseModel):
    """Request to end a conversation."""

    conversation_id: str


class StubToolConfig(BaseModel):
    """Configuration for a stub tool (code-free agent tool)."""

    name: str = Field(..., max_length=MAX_STUB_NAME_LENGTH)
    description: str = Field(..., max_length=MAX_STUB_DESCRIPTION_LENGTH)
    stub_response: str = Field(
        default="Tool executed successfully", max_length=MAX_STUB_RESPONSE_LENGTH
    )


class LaunchAgentRequest(BaseModel):
    """Request to launch an agent."""

    agent_type: str = "react"  # an executable id; no bound, a 422 would echo it
    task: str = Field(..., min_length=1, max_length=MAX_TASK_LENGTH)
    model: str | None = None  # None or blank: env LLM_MODEL, else HTTP 400
    max_iterations: int = Field(
        default=DEFAULT_AGENT_MAX_ITERATIONS, ge=1, le=MAX_AGENT_ITERATIONS
    )
    timeout_seconds: float = Field(
        default=DEFAULT_AGENT_TIMEOUT_SECONDS,
        gt=0,
        le=MAX_AGENT_TIMEOUT_SECONDS,
        allow_inf_nan=False,
    )
    tools: list[StubToolConfig] = Field(default_factory=list, max_length=MAX_STUB_TOOLS)
    label: str = Field(default="", max_length=MAX_LABEL_LENGTH)


# --- Custom Dashboard Configuration ---


class DashboardPanel(BaseModel):
    """A custom dashboard panel from MonitorBuilder output."""

    panel_id: str
    title: str
    panel_type: str = "metric"
    metric: str = ""
    description: str = ""


class DashboardAlert(BaseModel):
    """A custom alert rule from MonitorBuilder output."""

    alert_id: str
    metric: str = ""
    condition: str = ">"
    threshold: float = 0.0
    description: str = ""


class DashboardConfig(BaseModel):
    """Custom dashboard configuration produced by MonitorBuilder.

    Applied via ``POST /api/dashboard/config``. When present, the
    dashboard renders custom panels alongside the built-in metrics.
    """

    name: str = ""
    description: str = ""
    panels: list[DashboardPanel] = Field(default_factory=list)
    alerts: list[DashboardAlert] = Field(default_factory=list)
    refresh_interval_seconds: int = 30
    retention_hours: int = 24


class BuilderStartRequest(BaseModel):
    """Request to start a new builder session."""

    artifact_type: str = Field(default="", max_length=MAX_ARTIFACT_TYPE_LENGTH)
    model: str | None = None  # None or blank: env LLM_MODEL, else HTTP 400
    temperature: float = Field(default=0.7, ge=MIN_TEMPERATURE, le=MAX_TEMPERATURE)
    max_tokens: int = Field(
        default=DEFAULT_BUILDER_MAX_TOKENS, ge=1, le=MAX_BUILDER_TOKENS
    )
    # Open a SAVED artifact of the library (`--library DIR`) as version 1 of a design session; only a
    # name, never a path (the library readers confine it). `kind` says which folder when the name
    # exists as an FSM and as an executable. `resume_name` reopens a design session kept in the library
    # (`GET /api/builder/sessions` lists them); it is not combined with `library_name` or `kind`.
    library_name: str | None = Field(default=None, max_length=MAX_LIBRARY_NAME_LENGTH)
    kind: Literal["fsm", "workflow", "agent"] | None = None
    resume_name: str | None = Field(default=None, max_length=MAX_LIBRARY_NAME_LENGTH)


class BuilderSendRequest(BaseModel):
    """Request to send a message to a builder session."""

    session_id: str
    message: str = Field(..., max_length=MAX_MESSAGE_LENGTH)


class BuilderCommandRequest(BaseModel):
    """Request to run one design command of a builder session (`POST /api/builder/command`).

    ``command`` is a plain string the route judges (an unknown one is a 400 with the
    list of commands) and ``args`` the arguments of that command (the route checks each by name and
    type and refuses an unknown key)."""

    session_id: str
    command: str = Field(..., max_length=MAX_COMMAND_LENGTH)
    args: dict[str, Any] = Field(default_factory=dict)


# --- Knowledge page requests (plan f6945fe6; closed routes, not exported) ---
# A request names a bundle, a concept id, a skill folder or a path relative to it, never a
# file-system path (D-005); the package rules judge each value, the bounds here only cap what
# reaches them. A text is capped in characters at the format's byte cap (a first filter: a text
# of more characters has more UTF-8 bytes); the byte cap itself is the package's.


class CreateOkfBundleRequest(BaseModel):
    """``POST /api/okf``: create the empty bundle folder ``name``."""

    model_config = ConfigDict(extra="forbid")  # a closed route: a stray field is a 422

    name: str = Field(..., max_length=MAX_KNOWLEDGE_QUERY_CHARS)


class OkfTextRequest(BaseModel):
    """``POST /api/okf/{bundle}/validate``: the issues and the diff of ``text`` as ``id``."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., max_length=MAX_KNOWLEDGE_QUERY_CHARS)
    text: str = Field(..., max_length=OKF_MAX_FILE_BYTES)


class SaveOkfConceptRequest(OkfTextRequest):
    """``POST /api/okf/{bundle}/concept``: save ``text`` as ``id``. ``expected_digest`` is
    required: the digest the editor opened (a replace), or ``null`` (an exclusive create)."""

    expected_digest: str | None = Field(..., max_length=MAX_KNOWLEDGE_QUERY_CHARS)


class CreateSkillRequest(BaseModel):
    """``POST /api/skills``: create the skill folder ``folder`` with a template ``SKILL.md``."""

    model_config = ConfigDict(extra="forbid")

    folder: str = Field(..., max_length=MAX_KNOWLEDGE_QUERY_CHARS)


class SkillTextRequest(BaseModel):
    """``POST /api/skills/{folder}/validate``: the issues and the diff of ``text`` as
    ``path`` (``SKILL.md`` or a resource path relative to the folder)."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., max_length=MAX_KNOWLEDGE_QUERY_CHARS)
    text: str = Field(..., max_length=SKILL_MAX_FILE_BYTES)


class SaveSkillFileRequest(SkillTextRequest):
    """``POST /api/skills/{folder}/file``: save ``text`` as ``path``; ``expected_digest`` as
    for ``SaveOkfConceptRequest`` (required, ``null`` creates)."""

    expected_digest: str | None = Field(..., max_length=MAX_KNOWLEDGE_QUERY_CHARS)


def model_to_dict(obj: Any) -> dict[str, Any] | None:
    """Convert a Pydantic model or dict to a plain dict."""
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        result: dict[str, Any] = obj.model_dump()
        return result
    if isinstance(obj, dict):
        return obj
    return None
