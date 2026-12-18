"""
Constants for fsm_llm.monitor package.
"""

from __future__ import annotations

from fsm_llm.okf.constants import (
    OKF_MAX_BUNDLES_LISTED,
)

# --- Defaults ---
DEFAULT_REFRESH_INTERVAL = 1.0  # seconds
DEFAULT_MAX_EVENTS = 1000
DEFAULT_MAX_LOG_LINES = 5000
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_MAX_INSTANCES = 200
DEFAULT_MAX_RUNNING_AGENTS = 8
DEFAULT_AGENT_MAX_ITERATIONS = 10
DEFAULT_AGENT_TIMEOUT_SECONDS = 120.0
DEFAULT_BUILDER_MAX_TOKENS = 4096  # the meta-builder default
DEFAULT_FSM_TEMPERATURE = 0.5
# The compile budget of a `synthesize` state, under the 120 s a route may take (the turn that
# obtains also runs the child's greeting, D-062 of plan 276ef57a).
SYNTHESIS_MAX_SECONDS = 90

# --- Config bounds (enforced by MonitorConfig) ---
MIN_REFRESH_INTERVAL = 0.5  # seconds
MAX_REFRESH_INTERVAL = 60.0
MIN_BUFFER_SIZE = 10
MAX_BUFFER_SIZE = 100_000
MAX_INSTANCES_LIMIT = 10_000
# replaced role catalogs `InstanceManager.attach_roles` keeps to read live (the oldest beyond it
# is folded into the ended usage)
MAX_RETIRED_ROLE_CATALOGS = 16
MAX_RUNNING_AGENTS_LIMIT = 256
# Minimum-level ranking for log filters (loguru's numeric levels); the one level list.
LOG_LEVEL_RANK = {
    "TRACE": 5,
    "DEBUG": 10,
    "INFO": 20,
    "SUCCESS": 25,
    "WARNING": 30,
    "ERROR": 40,
    "CRITICAL": 50,
}
LOG_LEVELS = tuple(LOG_LEVEL_RANK)

# --- Request bounds ---
MAX_MESSAGE_LENGTH = 10_000  # matches core ResponseGenerationRequest.user_message
MAX_TASK_LENGTH = 20_000
MAX_AGENT_ITERATIONS = 100
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0
MAX_BUILDER_TOKENS = 100_000
MAX_LIBRARY_NAME_LENGTH = (
    200  # a name the library readers then judge (1 to 64 characters)
)
MAX_COMMAND_LENGTH = 40  # a design command name
# Free text of a request that is stored or echoed (labels go to every WebSocket client each tick)
MAX_LABEL_LENGTH = 200
MAX_STUB_NAME_LENGTH = 100
MAX_STUB_DESCRIPTION_LENGTH = 1000
MAX_ROLE_PERSONA_CHARS = 200  # a role's persona as the Roles view shows it
MAX_STUB_RESPONSE_LENGTH = 10_000
MAX_ARTIFACT_TYPE_LENGTH = 40  # "fsm", "workflow", "agent" or empty
# The error text a handler record puts in a monitor event or a conversation log entry
MAX_EVENT_ERROR_TEXT = 2000
MAX_AGENT_TIMEOUT_SECONDS = 3600.0
MAX_STUB_TOOLS = 50
MAX_REQUEST_BODY_BYTES = 1_048_576  # 1 MiB
MAX_BUILDER_SESSIONS = 50
# Builder builds whose worker thread still runs: force-deleted (D-054), timed out, or a
# start in flight
MAX_ABANDONED_BUILDERS = 3
# tries of a launch to make room (evict, then insert) when concurrent launches take it
MAX_ROOM_ATTEMPTS = 3
MAX_EVENTLOG_CONVERSATIONS = 200  # logs the event log list shows
MAX_EVENTLOG_EVENTS = 500  # events one event log timeline answer carries
MAX_EVENTLOG_USAGE_CACHE = (
    32  # event log usage folds kept by (path, mtime, size), D-056
)
# `limit` of the events, logs and instance events routes is 1..this (422 outside); the UI asks for at most 500
MAX_QUERY_LIMIT = 1000

# Host header values the server answers to by default (DNS-rebinding defence);
# these are also the loopback names the CLI recognises.
DEFAULT_TRUSTED_HOSTS = ("localhost", "127.0.0.1", "::1")

# --- OTEL export ---
MAX_OPEN_CONVERSATION_SPANS = (
    10_000  # cap on open conversation spans; oldest ended first
)
MAX_ERROR_TEXT = 200  # error text exported as a span attribute is cut to this

# --- Instance statuses ---
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
ACTIVE_AGENT_STATUSES = frozenset({"running", "cancelling"})

# --- Knowledge page (`--okf DIR`, `--skills DIR`) ---
# Bundles or skills one list route answers: the bundle cap of `okf.editing.list_bundles` is
# the home of this number (`load_skills` stops at `SKILL_MAX_SKILLS` on its own)
MAX_KNOWLEDGE_LISTED = OKF_MAX_BUNDLES_LISTED
MAX_KNOWLEDGE_ROWS = (
    1000  # concept rows or issues one bundle overview answers (`truncated`)
)
# Characters of one frontmatter value shown in a view (a non-string as one-line JSON)
MAX_KNOWLEDGE_VALUE_CHARS = 500
# Characters of one query value of a knowledge route (an id, a path, a filter): the package
# rules judge the value, this only bounds what reaches them (over it: 422)
MAX_KNOWLEDGE_QUERY_CHARS = 4096
# Lines of the stored or the edited text above which the validate route omits the diff
# (`difflib` is quadratic in the worst case, D-018 of plan f6945fe6)
MAX_KNOWLEDGE_DIFF_INPUT_LINES = 5000
# Product of the line counts left on each side once the common head and tail are cut, above
# which the diff is omitted too: the line cap alone let a repeated-line text cost seconds
# (step 10 of plan f6945fe6, measured worst case at this cap about 0.2 s)
MAX_KNOWLEDGE_DIFF_WORK = 1_000_000
MAX_KNOWLEDGE_DIFF_LINES = (
    400  # diff rows one validate reply carries, then a `more` row
)
# the 504 text of a knowledge read or write (the form of `support.LIBRARY_TIMEOUT_DETAIL`)
KNOWLEDGE_TIMEOUT_DETAIL = "knowledge operation timed out"

# --- Steps pipelines (plan 6790f902) ---
PIPELINE_MAX_TASK_CHARS = (
    2000  # one card's task text (the cap of an agent's instructions)
)
PIPELINE_MAX_DESCRIPTION_CHARS = 500  # the description of a saved pipeline
PIPELINE_MAX_CARDS = (
    20  # steps of one saved pipeline (a request holds at most this many)
)
PIPELINE_DEFAULT_STEP_SECONDS = (
    1800.0  # the clock of one step's agent when the page sends none
)
PIPELINE_MAX_STEP_SECONDS = 7200.0  # the most a caller may give one step
PIPELINE_DEFAULT_MAX_TOKENS = 4000  # the reply limit of the run's one interface
PIPELINE_MAX_STEPS = 2000  # engine steps of one run (a step is one turn of a frame)
PIPELINE_SLACK_SECONDS = (
    120.0  # the wall clock of a run beyond seconds-per-step times steps
)
PIPELINE_ANSWER_CHARS = 4000  # one step's answer as the run status shows it
PIPELINE_ERROR_CHARS = 1000  # the error text of a failed run

# --- Visualizer page ---
VIZ_EDGE_LABEL_CHARS = 30  # edge label shown on the graph and in its table

# --- Event Types ---
EVENT_CONVERSATION_START = "conversation_start"
EVENT_CONVERSATION_END = "conversation_end"
EVENT_STATE_TRANSITION = "state_transition"
EVENT_PRE_PROCESSING = "pre_processing"
EVENT_POST_PROCESSING = "post_processing"
EVENT_CONTEXT_UPDATE = "context_update"
EVENT_ERROR = "error"

# --- Instance Lifecycle Event Types ---
EVENT_INSTANCE_LAUNCHED = "instance_launched"
EVENT_INSTANCE_DESTROYED = "instance_destroyed"

# --- Agent Event Types ---
EVENT_AGENT_STARTED = "agent_started"
EVENT_AGENT_COMPLETED = "agent_completed"
EVENT_AGENT_FAILED = "agent_failed"
EVENT_AGENT_ITERATION = "agent_iteration"
EVENT_AGENT_CANCELLED = "agent_cancelled"
EVENT_AGENT_TOOL_CALL = "agent_tool_call"

# --- Handler ---
MONITOR_HANDLER_NAME = "fsm_llm.monitor"
MONITOR_HANDLER_PRIORITY = 9999  # Lowest priority — observe only
