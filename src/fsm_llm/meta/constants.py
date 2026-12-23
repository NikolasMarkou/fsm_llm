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

    # Roles in a build reply (`meta/builder/roles.py`): the most roles one reply may define, the
    # text caps of a role (the loader's own, so the builder never writes a text the loader
    # refuses) and the most keys of a role's read scope.
    MAX_ROLES = 8
    MAX_ROLE_PERSONA_CHARS = MAX_PERSONA_LENGTH
    MAX_ROLE_INSTRUCTIONS_CHARS = ROLE_INSTRUCTIONS_MAX_LENGTH
    MAX_ROLE_READ_KEYS = 20

    # The repair loop of a build: rounds after the first build call, the seconds a build may
    # spend on them, the characters of the findings one repair message carries and of the
    # model's earlier reply it echoes.
    MAX_REPAIR_ROUNDS = 2
    MAX_REPAIR_SECONDS = 300.0
    REPAIR_REPORT_CHARS = 2000
    REPAIR_REPLY_CHARS = 8000
    # An edit of the design chat: the characters of the spec one edit prompt shows and of the
    # change text it carries.
    EDIT_ARTIFACT_CHARS = 16000
    EDIT_CHANGE_CHARS = 2000
    # The requirement line code writes when a draft comes with none (never a user's words).
    ADOPT_REQUIREMENT = "Revise the saved artifact."


class MetaBuilderStates:
    """States in the meta-builder FSM (``build_meta_builder_fsm``)."""

    START = "start"
    COLLECT = "collect"
    REQUEST = "request"
    BUILD = "build"
    JUDGE = "judge"
    BUILD_FAILED = "build_failed"
    DONE = "done"


class MetaContextKeys:
    """Context keys of the meta-builder FSM that Python reads or writes.

    The driver writes ``ARTIFACT_TYPE`` (the caller's profile: ``fsm``, ``workflow`` or
    ``agent``, never a model's), the hints of each user turn and, with the build flag,
    ``BUILD_RESPONSE_FORMAT``. ``BUILD_REPLY`` is the ``build`` state's completion result.
    The ``judge`` state writes every other key through its ``returns``.
    """

    ARTIFACT_TYPE = "artifact_type"
    # Driver hints, recomputed from each user message before the turn.
    REQUIREMENTS = "requirements"
    LATEST_REQUEST = "latest_request"
    BUILD_REQUESTED = "build_requested"
    MAX_REPAIR_ROUNDS = "max_repair_rounds"
    # Internal: no prompt, extraction or ``get_data`` reaches it.
    BUILD_RESPONSE_FORMAT = "_build_response_format"
    BUILD_REPLY = "build_reply"
    BUILD_OUTCOME = "build_outcome"
    ARTIFACT = "artifact"
    # The JSON spec the model wrote for ``ARTIFACT`` (its own words).
    BUILD_SPEC = "build_spec"
    VALIDATION_ERRORS = "validation_errors"
    REVIEW_PRESENTATION = "review_presentation"
    # The assembled builder's progress record and summary (monitor view).
    BUILD_PROGRESS = "build_progress"
    BUILD_SUMMARY = "build_summary"


class MetaBuildOutcome:
    """Values of ``MetaContextKeys.BUILD_OUTCOME``.

    ``INVALID``: the reply was assembled and failed validation. ``MALFORMED``:
    the reply is not an artifact of the requested schema (a JSON-schema echo,
    or a field of the wrong type); nothing was assembled from it. ``REPAIR``:
    an FSM with no error but warnings worth a repair round, written only while a round
    is open; it takes the repair edge like ``INVALID`` and counts as valid in a result.
    """

    VALID = "valid"
    REPAIR = "repair"
    INVALID = "invalid"
    MALFORMED = "malformed"


# ``kind`` of the ``build_reply`` record the driver writes when a build call did
# not answer (a provider outage, a spent seconds budget): a ``build`` state whose
# result key is set makes no call, and its edge on this kind goes to ``build_failed``.
# Never a ``CompletionResponse`` kind (``calls``, ``final``, ``malformed``).
META_BUILD_CALL_FAILED = "call_failed"


# The build prompt that closes every ``collect`` reply: the last sentence of
# the collect instructions (``meta.prompts``) and the line the driver appends
# when the model dropped it (``MetaBuilderAgent``). It carries a phrase
# the driver's build trigger accepts ("build it").
META_BUILD_PROMPT = "Say 'build it' when you're ready."


# What a workflow or agent artifact is: every surface that shows one (the summary, the review
# text, the CLI, the JSON ``note``) says it in these words. Each is a document that passed the
# executable rules; neither says it gives a good answer.
META_NOTES: dict[str, str] = {
    "workflow": "checked executable document (it passed the executable rules), not "
    "proven to give a good answer",
    "agent": "checked prompt over a fixed pattern (it passed the executable rules), not a "
    "tool-using agent; ok means its plan ran to the end and answered, not that the answer "
    "is right, and a small model is flaky at it",
}


# Keyword hints the meta-builder driver computes from each user message
# (``MetaBuilderAgent._turn_hints``). Every phrase matches on word boundaries.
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


# The closed list of comparison words a ``when`` gate of an FSM build reply may use
# (``meta/builder/conditions.py`` compiles them, the build schema offers them as an enum).
META_WHEN_OPS: tuple[str, ...] = ("==", "!=", ">", ">=", "<", "<=", "in", "exists")


class MetaLogMessages:
    """Standard log message templates for meta-builder."""

    META_STARTED = "Meta-agent started with model={model}"
    BUILD_STARTED = "Build phase started for {artifact_type}"


class MetaErrorMessages:
    """Standard error messages for meta-builder."""

    CONVERSATION_NOT_STARTED = "Conversation has not been started"
    CONVERSATION_ALREADY_STARTED = "Conversation has already been started"
