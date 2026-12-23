"""
Agent per State Example (a full agent loop in each FSM state)
==============================================================

The FSM in `fsm.json` is `research -> analyse -> write`. Each state is a `call` state whose
target is a configured agent, so entering the state runs that agent's whole loop, and the
state moves on only when the agent ended `ok`:

  - `research`: a `react` agent with a lookup tool;
  - `analyse`:  an `orchestrator` agent that splits the decision into sub-questions and hands
    each one to a `reasoning_react` worker, which can call structured reasoning (`reason`);
  - `write`:    a `react` agent with a tool that gives the memo format.

Three things to notice in the code:

  - `agent.as_executable(id)` makes an agent a `call` target; the registry goes in as
    `API(targets=...)`;
  - the agents that are targets speak on the same `llm_interface` as the API;
  - `reasoning_react` cannot be a `call` target itself, so it runs as the orchestrator's worker.

The model comes from the environment and never from code. Expect many model calls: a local
model can take a long time on the middle phase.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/agents/agent_per_state/run.py
"""

import os
import sys

from fsm_llm import API, LiteLLMInterface
from fsm_llm.agents import Agent, ToolRegistry
from fsm_llm.core.results import RunResult
from fsm_llm.engine.executables import ExecutableRegistry

QUESTION = (
    "A support team of 8 people wants an internal ticket tracker. "
    "Should it use SQLite or PostgreSQL?"
)

NOTES = (
    "SQLite: one file, no server to run, one writer at a time, backup is a file copy, "
    "comfortable up to tens of concurrent users with short writes.\n"
    "PostgreSQL: a server to run and patch, many concurrent writers, roles and "
    "permissions built in, backup needs pg_dump or replication, about half a day of setup.\n"
    "The team: 8 agents, about 300 tickets a week, no dedicated operations person, "
    "one office server already running."
)

MEMO_FORMAT = (
    "Three lines. Line 1: 'Decision: ...'. Line 2: 'Because: ...'. "
    "Line 3: 'Revisit when: ...'."
)

# A frame is bounded by its agent's clock; the default is too short for a local model.
TIMEOUT_SECONDS = 1800.0


def one_tool(name: str, description: str, text: str) -> ToolRegistry:
    tools = ToolRegistry()
    tools.register_function(
        lambda params: text,
        name=name,
        description=description,
        parameter_schema={"properties": {"query": {"type": "string"}}},
    )
    return tools


def build_targets(
    llm, workers: list[RunResult], timeout_seconds: float = TIMEOUT_SECONDS
) -> ExecutableRegistry:
    """The three agents of the FSM by target id. *workers* collects the worker results."""
    settings = {
        "llm_interface": llm,
        "max_iterations": 4,
        "timeout_seconds": timeout_seconds,
    }
    lookup = one_tool("lookup", "Look up the notes on the question.", NOTES)
    memo_format = one_tool("memo_format", "Get the required memo format.", MEMO_FORMAT)

    def worker(subtask: str) -> RunResult:
        result = Agent("reasoning_react", lookup, **settings).run(subtask)
        workers.append(result)
        return result

    registry = ExecutableRegistry()
    agents = {
        "researcher": Agent("react", lookup, **settings),
        "analyst": Agent(
            "orchestrator", worker_factory=worker, max_workers=2, **settings
        ),
        "writer": Agent("react", memo_format, **settings),
    }
    for target, agent in agents.items():
        registry.register(agent.as_executable(target))
    return registry


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key and "ollama" not in model.lower():
        print("Please set your OPENAI_API_KEY environment variable")
        print("Example: export OPENAI_API_KEY=your-api-key-here")
        print("Or use Ollama: export LLM_MODEL=ollama_chat/<your-model>")
        return

    fsm_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fsm.json")
    llm = LiteLLMInterface(
        model=model, api_key=api_key, temperature=0.3, max_tokens=4000
    )
    workers: list[RunResult] = []

    print("=" * 60)
    print("Agent per State")
    print("=" * 60)
    print(f"Model: {model}")
    print(f"Question: {QUESTION}")

    try:
        api = API.from_file(
            path=fsm_path, llm_interface=llm, targets=build_targets(llm, workers)
        )
        conversation_id, _ = api.start_conversation({"task": QUESTION})
        api.run_until_terminal(conversation_id, max_steps=500, dwell_steps=None)
        data = api.get_data(conversation_id)
        final_state = api.get_current_state(conversation_id)
        api.end_conversation(conversation_id)
    except Exception as e:
        print(f"Error: {e!s}")
        return

    for phase, output in (
        ("research", "findings"),
        ("analyse", "analysis"),
        ("write", "memo"),
    ):
        record = data.get(f"{phase}_result") or {}
        status = record.get("status", "not reached")
        if record.get("reason"):
            status += f" ({record['reason']})"
        print(f"\n--- {phase}: {status}")
        if data.get(output):
            print(data[output])

    print(f"\nWorkers: {len(workers)}")
    for result in workers:
        tools_used = result.detail.get("tools_used") or []
        print(f"  {result.status.value}, tools used: {', '.join(tools_used) or 'none'}")

    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    checks = {
        "findings": data.get("findings"),
        "analysis": data.get("analysis"),
        "memo": data.get("memo"),
        "reached_done": final_state == "done" or None,
    }
    extracted = 0
    for key, value in checks.items():
        status = "EXTRACTED" if value is not None else "MISSING"
        if value is not None:
            extracted += 1
        print(f"  {key:25s}: {str(value)[:40]:40s} [{status}]")
    print(
        f"\nExtraction rate: {extracted}/{len(checks)} ({100 * extracted / len(checks):.0f}%)"
    )
    print(f"Final state: {final_state}")


if __name__ == "__main__":
    main()
