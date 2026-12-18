# fsm_llm.agents

Ready-made AI agents for FSM-LLM, in `src/fsm_llm/agents/`. You pick a pattern (think and use tools, plan first, debate, draft and review, vote, hand off between members), give it a task, and get back an answer with a status.

## What it is for

An agent is a language model that works on a task over several steps, often calling tools (your Python functions) on the way. Each pattern is a known way to organise those steps. Here a pattern is a finite state machine (FSM): a fixed set of named states with rules for moving between them, written as a JSON file. One Python class, `Agent`, loads the file, fills in your options and tools, and runs it on the FSM-LLM engine. That keeps the loop structured and bounded, which matters most with small local models. Every pattern has the same call, `agent.run(task)`, and returns the same type, `RunResult`.

## How it works

```text
              create_agent("react", [tools], model=...)
                                 │
                                 ▼
                  ┌─────────────────────────────┐
                  │ patterns/react.json         │
                  │ states, prompts, options    │
                  └─────────────────────────────┘
                                 │  fill in options, tools, variants
                                 ▼
                  ┌─────────────────────────────┐
                  │ Agent                       │
                  │ one FSM definition per run  │
                  └─────────────────────────────┘
                                 │
                                 ▼
                  ┌─────────────────────────────┐
                  │ FSM-LLM engine              │
                  │ steps until a final state,  │
                  │ a budget or a cancel        │
                  └─────────────────────────────┘
                    │                         │
                    ▼                         ▼
          ┌──────────────────┐      ┌──────────────────┐
          │ model calls      │      │ tool calls       │
          │ think, extract,  │      │ your tools, or   │
          │ write the answer │      │ private steps    │
          └──────────────────┘      └──────────────────┘
                    │                         │
                    └────────────┬────────────┘
                                 ▼
                  ┌─────────────────────────────┐
                  │ verdict                     │
                  │ answer, status, stop reason │
                  └─────────────────────────────┘
                                 │
                                 ▼
                             RunResult
```

"Private steps" are small pieces of Python that a pattern needs and JSON cannot express, such as running a whole ReWOO plan. They are registered as tools for that run only, where the model cannot pick them.

The pattern files themselves are data. A file holds the states, the prompts, the routing rules, the options a caller can set, named variants that patch the graph (for example `approval`, which asks a human before a tool runs) and the context keys that carry the answer. A preset is a file that extends another one and only changes options and sometimes the task text.

## Patterns

| Id | Idea |
| --- | --- |
| `react` | Think, call a tool, look at the result, repeat, then answer |
| `reflexion` | ReAct plus self-evaluation, reflection and retry |
| `reasoning_react` | ReAct plus a `reason` tool that runs a structured reasoning solve |
| `parallel_react` | Several tool calls per step, run at the same time |
| `verified_react` | ReAct whose answer is checked by your function and retried |
| `auto_memory` | ReAct that recalls related memories first and saves the exchange after |
| `rewoo` | Plan every tool call first, run them, then answer |
| `plan_execute` | Break the task into steps, run each, replan on failure |
| `orchestrator` | Split into subtasks and hand them to your workers |
| `adapt` | Try directly; if that falls short, split the task and recurse |
| `self_consistency` | Answer several times at different temperatures, take the majority |
| `debate` | Proposer and critic argue, a judge decides |
| `maker_checker` | One role drafts, another reviews, revise until good |
| `evaluator_optimizer` | Generate, score with your evaluator tool, refine |
| `prompt_chain` | A fixed series of steps, with optional gate tools |
| `native_fc` | Uses the model provider's own tool-calling API |
| `swarm` | Named members work on one task and hand it to each other |
| `code-review`, `summarize`, `data-extraction` | ReAct presets with a task template |

## Files

Running an agent:

- `agent.py` - the `Agent` class.
- `agent_context.py` - the run's model interface, starting context and lifecycle handlers.
- `agent_hitl.py` - when a run needs human approval, and which tool setups are refused.
- `agent_verdict.py`, `outcome.py` - turn a finished run into an answer, a status and a stop reason.
- `run_guards.py` - state of one run, and how a stopped sub-run stops its parent.
- `recording.py` - how tool calls are written into observations and the trace.
- `settings.py`, `definitions.py`, `exceptions.py` - validated settings, `ChainStep` and `EvaluationResult`, two error classes.

Loading and filling in patterns:

- `pattern_files.py` - loads the JSON files; holds the list of built-in ids.
- `pattern_specs.py` - the few facts about each pattern that live in Python.
- `pattern_inputs.py` - turns a file plus your options and tools into one FSM.
- `pattern_graph.py` - what a run needs around the FSM: tools, step limit, upkeep between steps.
- `pattern_tools.py` - describes a tool registry in the shape the templates read.
- `pattern_primitives.py`, `pattern_primitive_records.py` - the table of private steps and how their results are read.
- `pattern_judges.py` - answer and success rules for the three patterns that differ.
- `pattern_chain.py`, `host_tools.py` - prompt chain assembly, and tools of yours that a pattern calls by name (evaluator, gates).
- `prompts.py` - instruction text for the states.

Private steps, one module per pattern that needs code:

- `adapt_subtasks.py`, `orchestrator_workers.py`, `rewoo_plan.py`, `plan_execute_steps.py`, `parallel_react_steps.py`, `self_consistency_steps.py`, `native_fc_turns.py`, `debate_position.py`, `swarm_steps.py`, `auto_memory_steps.py`, `verify_steps.py`.
- `reasoning_tool.py` - the `reason` tool of `reasoning_react`.

Tools, memory and integrations:

- `tools.py` - helpers around tool calls that only agents need. `ToolRegistry` and `@tool` come from `fsm_llm.tools` and are re-exported.
- `tool_registries.py` - registries that cache or retry tool calls.
- `semantic_tools.py`, `semantic_memory.py` - pick tools and recall facts by embedding similarity.
- `memory_tools.py`, `memory_persistence.py`, `summarization.py` - working-memory tools, saving memory to disk, condensing old observations.
- `aggregation.py` - vote and rank tools for the results of parallel branches.
- `okf.py` - read-only tools and a memory backend over an Open Knowledge Format bundle (a folder of markdown files with YAML frontmatter), plus exporters.
- `agent_skills.py` - read-only tools over Agent Skills folders (folders with a `SKILL.md`).
- `untrusted_reply.py` - sizing and labelling shared by the two modules above.
- `python_tools.py` - load tools from folders of Python files.
- `mcp.py` - load tools from an MCP (Model Context Protocol) server.
- `remote.py` - serve an agent over HTTP, or call a remote one as a tool.

Running agents inside something larger:

- `executables.py` - the patterns served by id to an `ExecutableRegistry`.
- `frames.py` - a configured agent as a `call` target of another FSM.
- `team_documents.py` - registers the shipped team from `teams/`.
- `__init__.py`, `__main__.py`, `__version__.py` - exports and `create_agent()`, a small CLI (`python -m fsm_llm.agents --info`), the version.

Subdirectories:

- `patterns/` - one JSON file per built-in pattern or preset (19 files). Data only. The ids are listed in `PATTERN_ORDER` in `pattern_files.py`, and a file not in that tuple is not served.
- `fsm_definitions/` - prompt texts, options and run inputs that `debate`, `maker_checker` and `native_fc` compute for their files, plus typed-field helpers. It builds no state machine itself and calls no model.
- `constants/` - context key names, default limits, state ids and the `StopReason` enum. Some values are mirrored from `fsm_llm.tools` and `fsm_llm.policy` so both sides stay equal.
- `teams/` - two graph documents. `team.json` (`agents.team`) starts three background members on one todo list, waits for them, cancels stragglers and writes a report. `team_member.json` (`agents.team_member`) claims entries nobody else has taken, does them and stores each result in the team memory.

## How to use it

Install with `pip install llm-fsm` (`fsm-llm` on PyPI is a different project). These examples use a local Ollama model; any litellm model name works.

```python
from fsm_llm.agents import create_agent, tool


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


agent = create_agent("react", [add], model="ollama_chat/qwen3.5:4b")
result = agent.run("What is 17 + 25?")
print(result.answer)
print(result.status, result.detail["stop_reason"], result.detail["tools_used"])
```

A pattern without tools, with its own options:

```python
from fsm_llm.agents import Agent

agent = Agent("debate", max_rounds=2, model="ollama_chat/qwen3.5:4b")
print(agent("Should a small team adopt a monorepo?").answer)
```

Human approval before a sensitive tool:

```python
from fsm_llm.agents import Agent, HumanInTheLoop, ToolRegistry, tool


@tool(requires_approval=True)
def send_email(to: str, body: str) -> str:
    """Send an email."""
    return f"sent to {to}"


tools = ToolRegistry()
tools.register(send_email._tool_definition)
hitl = HumanInTheLoop(
    approval_callback=lambda request: input(f"Run {request}? [y/N] ") == "y"
)
agent = Agent("react", tools, hitl=hitl, model="ollama_chat/qwen3.5:4b")
print(agent("Email ops@example.com that the deploy is done.").answer)
```

Run the tests (no model needed), from the repository root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_agents/
```

## Things to know

- Set a model with `model=`, the `LLM_MODEL` environment variable or an `llm_interface=`. There is no built-in default model, and importing the package loads no `.env` file.
- `result.success` is true only when `result.status` is `ok`. A run forced to stop (iteration limit, three turns with no tool, a failing check overridden at its limit, a cut-off answer, and similar) still returns its last answer, and `result.detail["stop_reason"]` says why.
- A spent step budget or `timeout_seconds` (default 300) is a returned value with status `aborted`, not an exception. Other errors during a run raise `AgentError`.
- Human approval works in `react`, `reflexion`, `reasoning_react` and the `react` presets. `rewoo`, `plan_execute`, `parallel_react` and `native_fc` have no approval step and refuse a registry that contains a `requires_approval` tool. Passing `hitl=` to `rewoo`, `parallel_react` or `native_fc` raises `AgentError`; passing it to a pattern whose file claims no tools (such as `debate` or `plan_execute`) raises `TypeError`. With an approval policy set, the policy alone decides which calls are asked about.
- A tool with a timeout that runs too long is reported as "outcome unknown". The Python function keeps running and its effect may still happen.
- Keys a run writes itself (drafts, verdicts, observations, stop flags) are dropped from `initial_context`, so a caller cannot fake a finished run.
- `orchestrator` without a `worker_factory` only records placeholder results, so its status is never `ok`.
- Persona text and maker/checker instructions go into prompts as written, unsanitized. Write them yourself and put user input in the task.
- `python_tools.py` executes the files it loads. Use trusted folders only. Skills and OKF content is only ever read, and reaches the model labelled as untrusted.
- `AgentServer` is unauthenticated unless you pass `api_key=`. Its `/stream` route sends one event after the run finishes; it does not stream tokens.
- There is no streaming run of an agent: `run` and `arun` return one `RunResult`.
- The team documents need a `Runner(..., team=True)` with an event log. They are not ids that `create_agent` knows.
- The package is not loaded by `import fsm_llm`; import it by name. It imports no `litellm`, no `fsm_llm.reasoning` and no `fsm_llm.meta`.
