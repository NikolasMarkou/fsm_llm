# policy

`fsm_llm.policy` (at `src/fsm_llm/policy/`) is the human approval layer of the FSM-LLM framework. It decides whether a tool call needs a person's approval and asks that person through a callback you supply.

## What it is for

Some tool calls should not run just because a language model asked for them, such as sending an email or deleting a file. This package gives the host program one object for that: `HumanInTheLoop` (HITL for short). You give it a policy (a function that says which calls need approval) and a callback (a function that asks the human and returns the answer). The package does not run tools. The code that runs them, in the FSM engine (`fsm_llm.engine`) and the agents package (`fsm_llm.agents`), consults this object first.

## How it works

```text
  tool call (ToolCall) + context (dict)
                  │
                  ▼
       ┌─────────────────────┐
       │ requires_approval   │   no policy set: returns False
       │ asks your policy    │   (the caller decides what that means)
       └─────────────────────┘
                  │
                  ▼
       ┌─────────────────────┐
       │ request_approval    │   no callback set:
       │ logs the ask,       │   raises ApprovalDeniedError
       │ builds the request  │
       └─────────────────────┘
                  │  ApprovalRequest
                  ▼
       ┌─────────────────────┐
       │ your callback       │   optional timeout:
       │ asks the human      │   a late answer counts as False
       └─────────────────────┘
                  │
                  ▼
   True (approved) / False (denied) / Reason.AWAITING_APPROVAL (pending)
```

The request shows the callback the exact tool parameters, unredacted, plus a summary of the context with internal and secret-looking entries removed.

## Files

- `__init__.py` - the public names of the package (a static `__all__`).
- `approval.py` - `ApprovalRequest`, the `ApprovalPolicy` and `ApprovalCallback` type aliases, and `ApprovalDeniedError`.
- `hitl.py` - `HumanInTheLoop`, the approval and escalation manager, and the `EscalationCallback` type alias.
- `constants.py` - the default confidence threshold (0.3) and three log message templates, shared with the constants classes of `fsm_llm.agents`.

## How to use it

```python
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolCall

hitl = HumanInTheLoop(
    approval_policy=lambda call, ctx: call.tool_name == "send_email",
    approval_callback=lambda request: request.parameters["to"].endswith("@example.com"),
    approval_timeout=30.0,
)
call = ToolCall(tool_name="send_email", parameters={"to": "ana@example.com"})
context = {"user": "ana"}

if hitl.requires_approval(call, context):
    print(hitl.request_approval(call, context))  # True
```

The same object is passed to an agent as `hitl=` or to `fsm_llm.API` as `approver=`.

## Things to know

- Only the value `True` is a yes. `Reason.AWAITING_APPROVAL` (from `fsm_llm.core.codes`, the enum member itself and not its string) means the answer is still pending.
- `request_approval` returns whatever the callback returned. A caller that gates a tool must compare with `is True`.
- `requires_approval` returns `False` when no policy is set. A tool's own `requires_approval` flag is not read here; the engine and the agents apply that rule.
- `approval_timeout` is checked in the constructor. A value that is not a finite number in `(0, MAX_TOOL_TIMEOUT_S]` (the cap in `fsm_llm.tools.constants.Defaults`) raises `ToolExecutionError`.
- An exception raised by the callback is re-raised to the caller. It is not turned into a denial.
- `escalate` and `should_escalate_on_confidence` are helpers for the host. Nothing in this package calls them on its own.
