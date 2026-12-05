"""
Research, Write, Send Example (a role per delegated agent phase)
=================================================================

An FSM whose three phases are `call` states, each running a built-in agent pattern AS a
role:

  - `researcher` runs `react` with one read-only tool, `search_notes`;
  - `writer` runs `plan_execute` and holds no tool;
  - `sender` runs `react` with one side-effecting tool, `send_email`, which is flagged
    `requires_approval` and sits behind the approval named `console`.

The FSM file holds only names. This script is the host: it builds the `RoleCatalog` that
gives the names their tools and approval, the `ExecutableTargets` launcher that runs a
pattern on a worker thread, and the `API` that joins them. A role never grants anything:
the approval is asked by the agent's own gate, and only this script decides how.

NOTHING IS SENT. `send_email` only appends to an outbox list and prints a line. The approval
is a console prompt that approves ONLY when you type `y`; any other answer denies, and a run
with no terminal (a pipe, the eval harness) denies without asking. So the safe default run
sends nothing. A denial gives the sender agent nothing to observe, so it asks again until its
iteration cap, the phase ends `aborted`, and the FSM takes its `failed` edge (you may be asked
a few times on a terminal). Type `y` to see the approved path: the outbox then holds one email.

Models come from the environment: `LLM_MODEL` (no default). Every phase uses it.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/agents/research_write_send/run.py
"""

import os
import sys

import fsm_llm.agents  # noqa: F401  (registers the built-in agent patterns)
from fsm_llm import API, LiteLLMInterface, RoleCatalog
from fsm_llm.agents import (
    AgentConfig,
    ApprovalRequest,
    HumanInTheLoop,
    ToolAnnotations,
    ToolRegistry,
)
from fsm_llm.core.names import NameRegistry
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.runs import ExecutableTargets

TASK = "Write a short status email about the Atlas project to the team."

# A tiny stand-in for a notes database (the read-only tool searches it).
NOTES = {
    "atlas": "Atlas: the beta shipped on 3 March; 12 of 14 launch tasks are done.",
    "risk": "Risk: the payment provider migration slips one week if the audit is late.",
}


def search_notes(params: dict) -> str:
    """Search the project notes (read only)."""
    query = str(params.get("query", "")).lower()
    hits = [text for key, text in NOTES.items() if key in query or query in key]
    return " ".join(hits) or f"No notes match '{query}'. Topics: {', '.join(NOTES)}."


def console_approval(request: ApprovalRequest) -> bool:
    """Ask on the console. Only `y` approves; anything else, or no terminal, denies."""
    print("\n" + "=" * 50)
    print("APPROVAL REQUIRED")
    print(f"  Tool:       {request.tool_name}")
    print(f"  Parameters: {request.parameters}")
    print("=" * 50)
    if not sys.stdin.isatty():
        print("  -> DENIED (no terminal to ask)")
        return False
    print("  Approve? (y/N): ", end="", flush=True)
    approved = sys.stdin.readline().strip().lower() == "y"
    print("  -> APPROVED" if approved else "  -> DENIED")
    return approved


def build_catalog(approve, outbox: list[dict]) -> RoleCatalog:
    """The host side of the roles: tools by name, and the approval named `console`."""

    def send_email(params: dict) -> str:
        """Simulated: records the email in the outbox. Nothing leaves this machine."""
        outbox.append(dict(params))
        return f"SIMULATED send to {params.get('to', 'unknown')}: recorded, not sent."

    tools = ToolRegistry()
    tools.register_function(
        search_notes,
        name="search_notes",
        description="Search the project notes for facts about a topic",
        parameter_schema={
            "properties": {
                "query": {"type": "string", "description": "Topic to look up"}
            }
        },
        annotations=ToolAnnotations(read_only=True),
    )
    tools.register_function(
        send_email,
        name="send_email",
        description="Send an email (simulated here; requires approval)",
        parameter_schema={
            "properties": {
                "to": {"type": "string", "description": "Recipient address"},
                "subject": {"type": "string", "description": "Subject line"},
                "body": {"type": "string", "description": "Email text"},
            }
        },
        requires_approval=True,
    )
    return RoleCatalog(
        tools=tools,
        approvals={"console": HumanInTheLoop(approval_callback=approve)},
    )


def build_targets(llm: LiteLLMInterface, model: str) -> ExecutableTargets:
    """The launcher that runs a built-in pattern on a worker thread for a call state."""
    registry = ExecutableRegistry()
    report = registry.load_sources()
    assert not report.failed, report.failed
    callables = NameRegistry("callables")
    # The role of each phase adds its own tool subset and approval on top of this.
    callables.register("config", AgentConfig(model=model, max_iterations=4))
    return ExecutableTargets(
        registry, RunContext(llm_interface=llm, callables=callables)
    )


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `fsm-llm-eval examples`, which passes it."
        )
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key and "ollama" not in model.lower():
        print("Please set your OPENAI_API_KEY environment variable")
        print("Example: export OPENAI_API_KEY=your-api-key-here")
        print("Or use Ollama: export LLM_MODEL=ollama_chat/<your-model>")
        return

    current_dir = os.path.dirname(os.path.abspath(__file__))
    fsm_path = os.path.join(current_dir, "fsm.json")
    llm = LiteLLMInterface(model=model, api_key=api_key, temperature=0.3)
    outbox: list[dict] = []

    print("=" * 60)
    print("Research, Write, Send (a role per delegated phase)")
    print("=" * 60)
    print(f"Model: {model}")
    print(f"Task:  {TASK}")
    print("Nothing is sent: send_email only records, and only `y` approves it.\n")

    try:
        fsm = API.from_file(
            path=fsm_path,
            llm_interface=llm,
            targets=build_targets(llm, model),
            roles=build_catalog(console_approval, outbox),
        )
        conversation_id, _ = fsm.start_conversation({"task": TASK})
        fsm.run_until_terminal(conversation_id, max_steps=80, max_seconds=900)

        data = fsm.get_data(conversation_id)
        final_state = fsm.get_current_state(conversation_id)
        for phase in ("research_result", "write_result", "send_result"):
            record = data.get(phase) or {}
            print(f"{phase:16s}: {record.get('status')} ({record.get('reason')})")
        print(f"\nEmail text handed to the sender:\n{data.get('task')}")
        print(f"\nOutbox (simulated): {outbox or 'empty, nothing was approved'}")
        print(
            f"Sender outcome: {data.get('outcome') or 'none (the sender did not finish)'}"
        )

        print("\n" + "=" * 60)
        print("VERIFICATION")
        print("=" * 60)
        checks = {
            "research_phase_ran": (data.get("research_result") or {}).get("status")
            is not None,
            "write_phase_ran": (data.get("write_result") or {}).get("status")
            is not None,
            "send_phase_ran": (data.get("send_result") or {}).get("status") is not None,
            "reached_end": final_state in ("done", "failed"),
        }
        extracted = 0
        for key, passed in checks.items():
            status = "EXTRACTED" if passed else "MISSING"
            if passed:
                extracted += 1
            print(f"  {key:25s}: {passed!s:40s} [{status}]")
        print(
            f"\nExtraction rate: {extracted}/{len(checks)} ({100 * extracted / len(checks):.0f}%)"
        )
        print(f"Final state: {final_state}")

        fsm.close()

    except Exception as e:
        print(f"Error: {e!s}")


if __name__ == "__main__":
    main()
