# policy

Path: `src/fsm_llm/policy`
Purpose: Layer package of the FSM-LLM framework holding the human-approval vocabulary and `HumanInTheLoop`, the manager that decides whether a tool call needs approval and asks for it.

## Scope

- In: the approval request model, the policy and callback type aliases, `ApprovalDeniedError`, `HumanInTheLoop` (ask, timeout, escalation hooks), the layer's constants.
- Not here: running tools (`fsm_llm.tools`), the approval grant that gates a primitive tool a `call` state applies (`fsm_llm/engine/api/primitive_approval.py`), the rule that a tool flagged `requires_approval` needs a callback in agents (`fsm_llm/agents/agent_hitl.py`), the host role catalog (`fsm_llm/engine/roles.py`), the event log writer for approval events (`fsm_llm/runtime/`).
- Unrelated: `fsm_llm/synthesis/policy.py` (`SynthesisPolicy`) is a different module with a similar name.
- A layer package: ships with the core install, needs no extra. `import fsm_llm` does not load it.

## Architecture

```mermaid
sequenceDiagram
    participant C as Caller (engine or agent)
    participant H as HumanInTheLoop
    participant O as core.tool_observer
    participant B as approval_callback
    C->>H: requires_approval(tool_call, context)
    H-->>C: policy(tool_call, context), or False with no policy
    C->>H: request_approval(tool_call, context)
    H->>O: begin_approval(tool_name, parameters, has_callback)
    alt no callback
        H->>O: end_approval(approved=False, reason="no_callback")
        H-->>C: raise ApprovalDeniedError
    else callback set
        H->>B: callback(ApprovalRequest), via call_with_timeout if approval_timeout is set
        B-->>H: True, False or Reason.AWAITING_APPROVAL
        H->>O: end_approval(approved, reason: approved, pending, denied, timeout or error)
        H-->>C: the answer, or False on timeout, or the callback's exception re-raised
    end
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Import surface | Static `__all__` of six names |
| `approval.py` | Vocabulary | `ApprovalRequest` (pydantic), `ApprovalCallback`, `ApprovalPolicy`, `ApprovalDeniedError` |
| `hitl.py` | Manager | `HumanInTheLoop`, `EscalationCallback`; holds `# DECISION` anchors; read them before editing |
| `constants.py` | Constants | `Defaults.CONFIDENCE_THRESHOLD = 0.3`; `LogMessages.APPROVAL_REQUESTED`, `APPROVAL_RESULT`, `ESCALATION`; both classes use the `MirroredConstants` metaclass |

## Public interface

Import from `fsm_llm.policy`. `fsm_llm.agents` re-exports public names of this package.

```python
ApprovalCallback = Callable[[ApprovalRequest], bool | Reason]
ApprovalPolicy = Callable[[ToolCall, dict[str, Any]], bool]
EscalationCallback = Callable[[str, dict[str, Any]], None]

class ApprovalDeniedError(AgentError):
    def __init__(self, action_description: str)   # attribute: action_description

class HumanInTheLoop:
    def __init__(
        self,
        approval_policy: ApprovalPolicy | None = None,
        approval_callback: ApprovalCallback | None = None,
        on_escalation: EscalationCallback | None = None,
        confidence_threshold: float = Defaults.CONFIDENCE_THRESHOLD,
        approval_timeout: float | None = None,
    ) -> None
    def requires_approval(self, tool_call: ToolCall, context: dict[str, Any]) -> bool
    def request_approval(self, tool_call: ToolCall, context: dict[str, Any]) -> bool | Reason
    def escalate(self, reason: str, context: dict[str, Any]) -> None
    def should_escalate_on_confidence(self, confidence: float) -> bool
    has_approval_policy: bool      # property
    has_approval_callback: bool    # property
    confidence_threshold: float    # plain attribute
```

- `requires_approval` is only the policy's answer; `False` with no policy. It does not read a tool's `requires_approval` flag.
- `request_approval` returns the callback's answer as given (`False` on timeout). It does not coerce a non-bool; gating callers must compare with `is True`.
- `escalate` logs and calls `on_escalation(reason, context)` if set; the context is passed unfiltered.
- `should_escalate_on_confidence` is `confidence < self.confidence_threshold`.

## Data shapes

`ApprovalRequest` fields:

| Field | Type | Source in `request_approval` |
| --- | --- | --- |
| `tool_name` | `str` | `tool_call.tool_name` |
| `parameters` | `dict[str, Any]` | `tool_call.parameters`, raw, not redacted |
| `reasoning` | `str` | `tool_call.reasoning` |
| `context_summary` | `dict[str, Any]` | top-level context minus internal-prefixed keys, `observations` and entries matching `is_forbidden_context_entry`, then `redact_secret_entries` |
| `call_digest` | `str \| None` | `getattr(tool_call, "call_digest", None)` |
| `conversation_id` | `str \| None` | `getattr(tool_call, "conversation_id", None)` |

`call_digest` and `conversation_id` identify one call of a `call` state so an out-of-band approver can key a pending answer. They are read-only; no decision reads them.

## Invariants and constraints

- `True` is the only yes. `Reason.AWAITING_APPROVAL` is pending and is detected by identity (`is`), so its string value is not pending.
- Approval events are evidence only (D-007): `begin_approval` is called before the callback, `end_approval` after. Never read an event or handle back into a decision, never write a grant or the context into an event, never move the request after the callback.
- The approver sees raw `parameters` (D-016): do not redact them. Only `context_summary` and the parameters in the INFO log line are redacted.
- Filter context keys with `has_internal_prefix` and `is_forbidden_context_entry`; do not inline `startswith("_")` (D-003).
- This class holds no grant and stores no answer. A grant bound to a call is made by the engine, outside this package.
- Public members `requires_approval`, `request_approval`, `has_approval_policy` and `has_approval_callback` are the duck-typed shape that `check_approver` in `fsm_llm/engine/kinds/primitives.py` requires for `API(approver=)`. `RoleCatalog` in `fsm_llm/engine/roles.py` requires a real `HumanInTheLoop` instance for its `approvals`.
- `fsm_llm/agents/outcome.py` reads the parameter names of `HumanInTheLoop.__init__` with `inspect.signature`; a new constructor parameter changes what agents treat as a misplaced keyword.

## Dependencies

- `fsm_llm.tools`: `ToolCall`, `ToolTimedOut`, `call_with_timeout`, `check_timeout`, `redact_secret_entries`; `fsm_llm.tools.constants.MirroredConstants`.
- `fsm_llm.core`: `core.codes.Reason`, `core.definitions.AgentError`, `core.tool_observer.begin_approval` and `end_approval`.
- Kernel: `fsm_llm.constants` (`has_internal_prefix`, `is_forbidden_context_entry`), `fsm_llm.logging` (`logger`).
- External: pydantic (`BaseModel`, `Field`).
- Forbidden imports (`.importlinter`): `fsm_llm.llm`, `fsm_llm.context`, `fsm_llm.okf`, `fsm_llm.skills`, and every layer above (`handlers`, `engine`, `simulation`, the subpackages including `agents`).

## Failure modes

| Case | Result |
| --- | --- |
| No `approval_callback` at `request_approval` | `ApprovalDeniedError` (subclass of `AgentError`), event reason `no_callback` |
| Callback exceeds `approval_timeout` | WARNING logged, returns `False`, event reason `timeout` |
| Callback raises (any `BaseException`) | Event reason `error` with the exception type name, exception re-raised unchanged |
| Bad `approval_timeout` (not finite, not in `(0, MAX_TOOL_TIMEOUT_S]` of `fsm_llm.tools.constants.Defaults`, a bool) | `ToolExecutionError` from `check_timeout` at construction |
| Policy callable raises | Propagates from `requires_approval`; not caught |
| Event observer fails | Caught in `core/tool_observer.py`, WARNING logged; the verdict is unchanged |

## Working here

- Add a public name to the defining module and to `__all__` in `__init__.py`, then regenerate the public API snapshot with `make api-snapshot` and review the diff.
- Constants in `constants.py` are mirrored into `Defaults` and `LogMessages` of `fsm_llm/agents/constants/core.py`. Add or rename a constant on both sides; `tests/test_fsm_llm_agents/test_constants_mirror.py` pins the link.
- Read the `# DECISION` anchors in `hitl.py` before editing `request_approval`. Keep their tokens; `tests/test_fsm_llm_regression/test_decision_anchor_multiset.py` counts them.
- Check import rules with `make lint-imports`. The contracts for this package are `layers-section-5-2`, `l3-layers-import-no-llm` and `policy-imports-no-sibling-layer`.
- Tests, run from the repository root with the project venv:
  - `.venv/bin/python -m pytest tests/test_fsm_llm_agents/test_policy_layer.py tests/test_fsm_llm_agents/test_hitl.py tests/test_fsm_llm_agents/test_hitl_security.py`
  - `.venv/bin/python -m pytest tests/test_fsm_llm/test_event_log_approvals.py tests/test_fsm_llm/test_approval_suspension.py`
