"""Meta-builder constants: defaults, states, context keys, build outcomes, driver words and messages."""

from __future__ import annotations

from fsm_llm.constants import MAX_PERSONA_LENGTH
from fsm_llm.core.definitions.role import ROLE_INSTRUCTIONS_MAX_LENGTH


class MetaDefaults:
    """Default configuration values for the meta-builder."""

    TEMPERATURE = 0.7
    MAX_TOKENS = 4096
    MAX_TURNS = 50

    # Builder defaults
    DEFAULT_PRIORITY = 100
    SUMMARY_TRUNCATE_WIDTH = 80
    SUMMARY_LINE_WIDTH = 40  # the description beside a name in a standard summary

    # FSM build reply: the priorities code gives the edges (lower wins) and the caps of a
    # model-written key name and gate value. A gated edge i of a state gets i * STEP, an edge
    # with no gate FALLBACK_PRIORITY, so two passing edges never tie.
    GATED_PRIORITY_STEP = 10
    FALLBACK_PRIORITY = 900
    MAX_KEY_CHARS = 64
    MAX_WHEN_VALUE_CHARS = 200

    # Roles in a build reply (plan 32019baf step 28, D-018, D-019; `meta_builder/roles.py`): the
    # most roles one reply may define, the text caps of a role (the loader's own, so the
    # builder never writes a text the loader refuses) and the most keys of a role's read scope.
    MAX_ROLES = 8
    MAX_ROLE_PERSONA_CHARS = MAX_PERSONA_LENGTH
    MAX_ROLE_INSTRUCTIONS_CHARS = ROLE_INSTRUCTIONS_MAX_LENGTH
    MAX_ROLE_READ_KEYS = 20

    # The repair loop of a build (D-016 of plan 276ef57a): rounds after the first build
    # call, the seconds a build may spend on them, the characters of the findings one repair
    # message carries and of the model's earlier reply it echoes.
    MAX_REPAIR_ROUNDS = 2
    MAX_REPAIR_SECONDS = 300.0
    REPAIR_REPORT_CHARS = 2000
    REPAIR_REPLY_CHARS = 8000
    # A refine (D-064 of plan 276ef57a): the characters of the current artifact JSON and of
    # the change text one build prompt carries.
    REFINE_ARTIFACT_CHARS = 16000
    REFINE_CHANGE_CHARS = 2000
    # ``MetaBuilderAgent.adopt`` (D-005 of plan 030aea07): the requirement line code writes when a
    # draft comes with none (never a user's words) and the most requirements or warnings one adopt takes.
    ADOPT_REQUIREMENT = "Revise the saved artifact."
    ADOPT_MAX_ITEMS = 100

    # Artifact-type classification (the ``classify`` state of the meta FSM)
    TYPE_CONFIDENCE_THRESHOLD = 0.4


class MetaBuilderStates:
    """States in the meta-builder FSM (``build_meta_builder_fsm``)."""

    CLASSIFY = "classify"
    COLLECT = "collect"
    BUILD = "build"
    BUILD_FAILED = "build_failed"
    DONE = "done"


class MetaContextKeys:
    """Context keys of the meta-builder FSM.

    ``ARTIFACT_TYPE`` is the one key the model writes (the ``classify``
    state's classification). ``BUILD_REPLY`` is the ``build`` state's
    completion result. ``BUILD_MESSAGES`` and ``BUILD_RESPONSE_FORMAT`` are
    the build request's transcript and response format (internal: no prompt,
    extraction or ``get_data`` reaches them). Every other key is written only
    by the driver or its handlers (``META_HANDLER_ONLY_KEYS``).
    """

    ARTIFACT_TYPE = "artifact_type"
    # The type before a reclassification (``classify`` entry stash, internal).
    PREVIOUS_ARTIFACT_TYPE = "_previous_artifact_type"
    # Driver hints, recomputed from each user message before the turn.
    REQUIREMENTS = "requirements"
    LATEST_REQUEST = "latest_request"
    BUILD_REQUESTED = "build_requested"
    TYPE_SWITCH = "type_switch"
    KEYWORD_TYPE = "keyword_type"
    # Build state: request, raw reply and the handler-assembled outcome.
    BUILD_MESSAGES = "_build_messages"
    BUILD_RESPONSE_FORMAT = "_build_response_format"
    BUILD_REPLY = "build_reply"
    BUILD_OUTCOME = "build_outcome"
    ARTIFACT = "artifact"
    # The JSON spec the model wrote for ``ARTIFACT`` (its own words, which a refine shows it
    # back). Written by the judge only, public so ``get_data`` returns it, and NOT in
    # ``META_HANDLER_ONLY_KEYS`` (that list is the shipped FSM definition, which stays unedited;
    # no state declares an extraction, so nothing else writes a key).
    BUILD_SPEC = "build_spec"
    VALIDATION_ERRORS = "validation_errors"
    REVIEW_PRESENTATION = "review_presentation"
    # The assembled builder's progress record and summary (monitor view).
    BUILD_PROGRESS = "build_progress"
    BUILD_SUMMARY = "build_summary"
    # The repair loop (internal, driver-written): the transcript after the build prompt (the
    # earlier replies and repair messages; reset by every user turn) and whether another
    # round may follow the build call about to be made.
    REPAIR_HISTORY = "_repair_history"
    REPAIR_OPEN = "_repair_open"
    # The type a caller fixed for ``run(artifact_type=)``: the ``classify`` exit prefers it
    # to the classified one (internal, driver hint, absent when none).
    FIXED_TYPE = "_fixed_artifact_type"
    # A refine: the current artifact JSON text and the change text (internal, driver hints,
    # absent for a build from scratch); the ``build`` entry puts them in the prompt.
    REFINE_ARTIFACT = "_refine_artifact"
    REFINE_CHANGE = "_refine_change"


class MetaBuildOutcome:
    """Values of ``MetaContextKeys.BUILD_OUTCOME``.

    ``INVALID``: the reply was assembled and failed validation. ``MALFORMED``:
    the reply is not an artifact of the requested schema (a JSON-schema echo,
    or a field of the wrong type); nothing was assembled from it. ``REPAIR``:
    an FSM with no error but warnings worth a repair round, written only while the
    driver left a round open (``REPAIR_OPEN``); it takes the failure edge like
    ``INVALID`` and counts as valid in a result.
    """

    VALID = "valid"
    REPAIR = "repair"
    INVALID = "invalid"
    MALFORMED = "malformed"


# ``kind`` of the ``build_reply`` record ``MetaBuilderAgent.send`` writes when
# the build call itself failed (provider outage): a ``build`` state whose
# result key is set makes no call, so the next step routes to ``build_failed``.
# Never a ``CompletionResponse`` kind (``calls``, ``final``, ``malformed``).
META_BUILD_CALL_FAILED = "call_failed"


# The build prompt that closes every ``collect`` reply: the last sentence of
# the collect instructions (``meta_prompts``) and the line the driver appends
# when the model dropped it (``MetaBuilderAgent``, D-024). It carries a phrase
# the driver's build trigger accepts ("build it").
META_BUILD_PROMPT = "Say 'build it' when you're ready."


# What a workflow or agent artifact is (D-039 of plan 276ef57a): every surface that shows one (the
# summary, the review text, the CLI, the JSON ``note``) says it in these words. Each is a document
# that passed the executable rules; neither says it gives a good answer.
META_NOTES: dict[str, str] = {
    "workflow": "checked executable document (it passed the executable rules), not "
    "proven to give a good answer",
    "agent": "checked prompt over a fixed pattern (it passed the executable rules), not a "
    "tool-using agent; ok means its plan ran to the end and answered, not that the answer "
    "is right, and a small model is flaky at it",
}


# Keyword hints the meta-builder driver computes from each user message
# (``MetaBuilderAgent._turn_hints``). Every phrase matches on word boundaries.
# A message that changes the artifact type routes back to ``classify``.
META_SWITCH_WORDS: tuple[str, ...] = (
    "instead",
    "actually",
    "change",
    "switch",
    "no,",
    "not a",
)


# Whole messages that ask for the build.
META_BUILD_TRIGGERS: frozenset[str] = frozenset(
    {
        "build it",
        "build",
        "go",
        "build now",
        "create it",
        "make it",
        "generate",
        "done",
        "finish",
        "approve",
        "yes",
        "ok",
        "lgtm",
        "ship it",
        "do it",
    }
)


# Phrases that ask for the build anywhere in a message, unless a negation
# governs them: it stands right before the phrase, at most with filler words
# between ("don't build it yet", "do not ever build it"). "why not" is no
# negation ("why not build it" asks for the build).
META_BUILD_PHRASES: tuple[str, ...] = (
    "build it",
    "rebuild it",
    "create it",
    "generate it",
)


META_BUILD_NEGATIONS: tuple[str, ...] = (
    "don't",
    "dont",
    "do not",
    "not",
    "never",
    "won't",
    "can't",
    "cannot",
)


# Words that may stand between a negation and the build phrase it governs.
META_BUILD_NEGATION_FILLERS: tuple[str, ...] = (
    "ever",
    "yet",
    "just",
    "actually",
    "really",
    "even",
)


# The ``classify`` state's fallback intent: the message names no artifact
# type. Never an ``ArtifactType`` value, so a fallback or an unrecognised
# reply is told apart from a classified ``fsm`` (D-035).
META_UNKNOWN_ARTIFACT_TYPE = "unknown"


META_UNKNOWN_ARTIFACT_TYPE_DESCRIPTION = (
    "The message does not say which kind of artifact it is: a detail, an "
    "edit, a question or a vague idea"
)


# The closed list of comparison words a ``when`` gate of an FSM build reply may use
# (``meta_builder/conditions.py`` compiles them, the build schema offers them as an enum).
META_WHEN_OPS: tuple[str, ...] = ("==", "!=", ">", ">=", "<", "<=", "in", "exists")


class MetaHandlerNames:
    """Names of the handlers ``MetaBuilderAgent`` registers on its API."""

    CLASSIFY_ENTRY = "meta_classify_entry"
    CLASSIFY_EXIT = "meta_classify_exit"
    BUILD_ENTRY = "meta_build_entry"
    BUILD_REPLY = "meta_build_reply"


# Keys of the meta-builder FSM that only the driver and its handlers write:
# listed as core ``handler_only_keys``, so no extraction channel can plant a
# build trigger, a type switch or a build verdict. The two internal-prefixed
# build keys need no entry (core never extracts an internal key, see the
# FRAMEWORK_ONLY_KEYS anchor); ``ARTIFACT_TYPE`` is a classification field,
# which the list does not cover (core's validator warns on it).
META_HANDLER_ONLY_KEYS: tuple[str, ...] = (
    MetaContextKeys.REQUIREMENTS,
    MetaContextKeys.LATEST_REQUEST,
    MetaContextKeys.BUILD_REQUESTED,
    MetaContextKeys.TYPE_SWITCH,
    MetaContextKeys.KEYWORD_TYPE,
    MetaContextKeys.BUILD_OUTCOME,
    MetaContextKeys.ARTIFACT,
    MetaContextKeys.VALIDATION_ERRORS,
    MetaContextKeys.REVIEW_PRESENTATION,
    MetaContextKeys.BUILD_REPLY,
    MetaContextKeys.BUILD_PROGRESS,
    MetaContextKeys.BUILD_SUMMARY,
)


# Keys a build writes. Cleared on ``build`` entry (a retry starts from
# nothing) and on ``classify`` entry (they belong to the old type).
META_BUILD_OUTPUT_KEYS: tuple[str, ...] = (
    MetaContextKeys.BUILD_REPLY,
    MetaContextKeys.BUILD_OUTCOME,
    MetaContextKeys.ARTIFACT,
    MetaContextKeys.BUILD_SPEC,
    MetaContextKeys.VALIDATION_ERRORS,
    MetaContextKeys.REVIEW_PRESENTATION,
    MetaContextKeys.BUILD_PROGRESS,
    MetaContextKeys.BUILD_SUMMARY,
)


# Artifact types the meta-builder classifies, with the intent descriptions the
# classifier sees (names are ``ArtifactType`` values; fallback ``fsm``).
META_ARTIFACT_TYPE_INTENTS: tuple[tuple[str, str], ...] = (
    (
        "fsm",
        "A finite state machine, chatbot, dialogue system, "
        "conversational flow, survey, quiz, FAQ bot, help desk, "
        "interview, or onboarding flow",
    ),
    (
        "workflow",
        "A multi-step workflow, data pipeline, automation, "
        "ETL process, batch job, sequential process, or "
        "async task orchestration",
    ),
    (
        "agent",
        "An AI agent that uses tools, a ReAct agent, "
        "plan-and-execute agent, research agent, browsing "
        "agent, or any agentic pattern with tool use",
    ),
)


class MetaLogMessages:
    """Standard log message templates for meta-builder."""

    META_STARTED = "Meta-agent started with model={model}"
    BUILD_STARTED = "Build phase started for {artifact_type}"


class MetaErrorMessages:
    """Standard error messages for meta-builder."""

    CONVERSATION_NOT_STARTED = "Conversation has not been started"
    CONVERSATION_ALREADY_STARTED = "Conversation has already been started"
