# policy

Path: `src/fsm_llm/policy`
Purpose: The approval vocabulary and `HumanInTheLoop`, the manager that says whether a tool call needs approval and asks the host's approver for it.

## Scope

- In: `ApprovalRequest`, the policy and callback type aliases, `ApprovalDeniedError`, `HumanInTheLoop` (ask, timeout, escalation), the constants the manager reads.
- Out: running a tool (`fsm_llm.tools`), the grant that gates a tool a `call` state applies (`engine/api/primitive_approval.py`), the host role catalog (`engine/roles.py`), the writer of approval events (`fsm_llm.runtime`).
- A layer package: it ships with the core and `import fsm_llm` does not load it. `fsm_llm.agents` re-exports its public names.
- `synthesis/policy.py` (`SynthesisPolicy`) is unrelated.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface (static `__all__`) |
| `approval.py` | `ApprovalRequest` (pydantic), `ApprovalCallback`, `ApprovalPolicy`, `ApprovalDeniedError` |
| `hitl.py` | `HumanInTheLoop` (`requires_approval`, `request_approval`, `escalate`, `should_escalate_on_confidence`, `has_approval_policy`, `has_approval_callback`), `EscalationCallback` |
| `constants.py` | `Defaults.CONFIDENCE_THRESHOLD` and the `LogMessages` templates, mirrored with the agents classes of the same names |

## Rules

- `True` is the only yes. `request_approval` returns the callback's answer as given and never coerces it, so a gating caller compares with `is True`: a `False` or a non-bool is a denial.
- A callback that outlives `approval_timeout` is a denial: `request_approval` returns `False`.
- No callback means denied: `request_approval` raises `ApprovalDeniedError`; it never returns a yes by default.
- `Reason.AWAITING_APPROVAL` (the member, tested by identity) is a pending answer, never a yes. Its string value is not pending.
- `requires_approval` is only the policy's answer (`False` with no policy). It does not read a tool's `requires_approval` flag; the caller combines the two.
- The manager holds no grant and stores no answer. A grant bound to one call is made by the engine, outside this package.
- Approval events are evidence only: `begin_approval` before the callback, `end_approval` after, best effort. Never read an event back into a decision and never write a grant or the context into one.
- The approver sees the raw `parameters` of the call: never redact them. Only `context_summary` and the parameters in the log line are redacted.
- `context_summary` is filtered through `has_internal_prefix` and `is_forbidden_context_entry`, then `redact_secret_entries`; never inline `startswith("_")`.
- `call_digest` and `conversation_id` of a request are read-only labels for an out-of-band approver; no decision reads them.
- The four members `requires_approval`, `request_approval`, `has_approval_policy` and `has_approval_callback` are the duck-typed shape `check_approver` (`engine/kinds/primitives.py`) requires of `API(approver=)`: do not rename one.
- `agents/outcome.py` reads the parameter names of `HumanInTheLoop.__init__` by signature: a new constructor parameter changes what an agent treats as a misplaced keyword.
- A constant here is linked to `agents/constants`: add or rename it on both sides.
- Imports: the kernel, `core` and `fsm_llm.tools` only. Never `llm`, `context`, `okf`, `skills` or any layer above (`.importlinter`, contract `policy-imports-no-sibling-layer` and the layers contract).

## Failure modes

- `ApprovalDeniedError` (an `AgentError`): `request_approval` with no callback.
- `ToolExecutionError`: an `approval_timeout` that is not a finite number in `(0, MAX_TOOL_TIMEOUT_S]`, raised at construction.
- An exception of the callback is recorded as outcome `error` and re-raised unchanged. An exception of the policy propagates from `requires_approval`.
- A failed event write changes no verdict (caught in `core/tool_observer.py`).

## Testing

- `pytest tests/test_fsm_llm_agents/test_policy_layer.py tests/test_fsm_llm_agents/test_hitl.py tests/test_fsm_llm_agents/test_hitl_security.py`
- `pytest tests/test_fsm_llm/test_event_log_approvals.py tests/test_fsm_llm/test_approval_suspension.py`
- `tests/test_fsm_llm_agents/test_constants_mirror.py` pins the link of the constants.
