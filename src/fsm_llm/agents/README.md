# fsm_llm.agents

Ready-made AI agent patterns for FSM-LLM, found at `src/fsm_llm/agents`: agents that call tools, plan, reflect, debate, vote, or hand work to other agents. It also includes a "meta-builder" that turns a plain description into an FSM, workflow, or agent definition.

## What it is for

An agent is an LLM that works on a task over several steps, often calling tools (your Python functions) along the way. Each pattern here is a known way to organise those steps. ReAct is the main one: think, call a tool, look at the result, repeat. Most patterns are built as an FSM-LLM finite state machine (FSM): a fixed set of states such as `think`, `act` and `conclude`, with rules for moving between them. That keeps the loop structured and bounded, which matters most with small local models. Every pattern has the same `agent.run(task)` call, which returns a core `RunResult`: the answer, a status (`ok` only when the run reached its goal), the public context as `outputs`, and `detail` with the stop reason and the trace of tool calls.

## How it works

```mermaid
flowchart TD
    T[agent.run task] --> B[Build an FSM for this pattern]
    B --> A[Create an FSM-LLM API with the tools and the approver]
    A --> L{Loop: advance one step}
    L --> TH[think: LLM picks a tool and its input]
    TH --> AC[call state: the engine runs the tool, stores the observation]
    AC --> L
    TH -- done, and a tool has run --> C[conclude: LLM writes the final answer]
    C --> R[RunResult: answer, status, outputs, detail]
```

- The agent advances the FSM one step at a time, with no user message, until it reaches a final state (`API.run_until_terminal`). Each of these steps is message-free: no stand-in user text is added to the prompt or the history. A state with no reply instructions makes no reply call and leaves nothing in the history; only the final state speaks.
- Tools run in `call` states of the engine (a `parallel` state in `parallel_react`), not inside the LLM. A tool failure is shown to the model as an observation marked `[TOOL FAILED]` instead of crashing the run. A tool can declare a timeout (`@tool(timeout_seconds=5)`); a call that runs longer is reported as `[TOOL OUTCOME UNKNOWN]` with `tool_status` `unknown`, because the Python function keeps running in its thread and its effect may still happen.
- Every model call goes through core FSM-LLM's LLM layer; nothing in this package talks to litellm directly. Pass `llm_interface=` to an agent and every call of the run goes to that interface (useful for tests and for metering with `usage()`).
- Limits stop runaway loops: `max_iterations` (an option of the pattern file: 5 for `react`, 10 for most others, else the setting's default of 10) and `timeout_seconds` (default 300). A spent limit is a value, not an exception: the run returns a `RunResult` with status `aborted` and reason `budget_spent` (the shared ledger of a `RunContext` adds `detail["shared_budget"]`), and a set cancel token gives `aborted` with reason `cancelled`. In the ReAct family `max_iterations=N` counts think turns: for N >= 2 a run that never concludes gets N think turns and N - 1 tool calls (N = 1 behaves like N = 2); when it is reached the run is forced to conclude and no further tool runs. The model is still asked on the last think turn, and its own conclusion there, backed by a tool result, counts as success. The hard ceiling is a step budget enforced by core's run loop (`8 * max_iterations + 16` for the graph `react`, `reflexion` and `parallel_react`, which give N think turns).
- Each loop value the model produces (the tool and its input, a draft, a critique, a verdict, a plan) is asked for in its own prompt that shows the task and the results so far, and is cleared before the next round, so later rounds do not reuse the first round's text. Intermediate states write no reply; only the final state speaks.
- The ReAct family cannot conclude before a tool has run unless the loop was forced to stop, so a small model cannot answer from memory on turn one.
- `result.success` (read-only: `status is Status.OK`) is `True` only when the run reached its goal: a real answer or at least one tool run. Planner patterns (orchestrator, ReWOO, plan and execute) must also show real executed work. A run that was forced to stop (iteration budget, three turns with no tool, a failing evaluator/checker verdict overridden at its limit, Reflexion's `max_reflections` reached without a passing evaluation, a Debate consensus forced by `max_rounds`, a final reply or extraction cut off by `max_tokens`) still returns its last answer but its status is not `ok`; a genuine pass on the limit's last round is a success. `result.detail["stop_reason"]` says why the run ended: `answered`, `evidence`, `max_iterations`, `forced_pass`, `stalled`, `verification_failed`, `no_result`, `gate_failed`, `ended` (the conversation was closed from outside before the run finished) or `truncated` (the last turn's reply was cut off at `max_tokens`; REWOO also reports it for a cut plan, which ran no tool). Cuts in self-consistency samples, the meta-builder artifacts, a `native_fc` tool call or an earlier turn are not flagged.

## Patterns

| Pattern | Id | Idea |
| --- | --- | --- |
| ReAct | `react` | Think, call a tool, observe, repeat, then answer |
| ReWOO | `rewoo` | Plan every tool call first (`#E1`, `#E2` refer to earlier results), run them, then answer |
| Reflexion | `reflexion` | ReAct plus self-evaluation, reflection and retry |
| Plan and execute | `plan_execute` | Break the task into steps, run each, replan on failure |
| Prompt chain | `prompt_chain` | A fixed series of prompts, with optional validation gates |
| Self-consistency | `self_consistency` | Answer several times at different temperatures, take the majority |
| Debate | `debate` | Proposer and critic argue, a judge decides |
| Orchestrator | `orchestrator` | Split into subtasks and hand them to workers |
| ADaPT | `adapt` | Try directly; if that fails, break the task down and recurse |
| Evaluator-optimizer | `evaluator_optimizer` | Generate, score with your function, refine |
| Maker-checker | `maker_checker` | One role drafts, another reviews, revise until good |
| Reasoning ReAct | `reasoning_react` | ReAct plus a built-in `reason` tool that runs a structured reasoning solve of `fsm_llm.reasoning` |
| Parallel ReAct | `parallel_react` | Several tool calls per step, run at the same time by a `parallel` state |
| Verified ReAct | `verified_react` | Check the answer with your function and retry |
| Auto-memory ReAct | `auto_memory` | Recall related memories before a run, save the exchange after |
| Native function calling | `native_fc` | Uses the provider's own tool-calling API: an FSM whose model turns are core tool-calling states |
| Swarm | `swarm` (`SwarmAgent`) | Agents pass the task to each other |
| Meta-builder | `meta_builder` (`MetaBuilderAgent`) | Chat about what you need, then get a validated FSM, workflow or agent definition (see the meta-builder note below) |

These are the names `create_agent` accepts (`react`, `rewoo`, `reflexion`, `plan_execute`, `prompt_chain`, `self_consistency`, `debate`, `orchestrator`, `adapt`, `evaluator_optimizer`, `maker_checker`, `reasoning_react`, `parallel_react`, `verified_react`, `auto_memory`, `native_fc`, `swarm`, `meta_builder`).

Every file pattern runs through ONE class, `Agent` (`Agent("react", tools, ...)` and `create_agent("react", tools, ...)` build the same object; `create_agent` returns `SwarmAgent` for `swarm` and `MetaBuilderAgent` for `meta_builder`, the two patterns that are code). Most of these patterns are JSON files under `patterns/` (`react` and `reflexion` are graph templates, one `call` state that chooses the tool, with the approval asked by the engine; `maker_checker`, `debate`, `evaluator_optimizer`, `prompt_chain`, `rewoo`, `plan_execute` and `orchestrator` are graph templates with no handler too (the evaluator, the chain's `validation_fn` gates, the debate's position check, ReWOO's plan executor, Plan-and-Execute's step runner, the Orchestrator's worker round and the tool turns of `native_fc` are tools the model cannot reach); no pattern file binds a handler (the five presets extend the graph `react`, plan 791517ca step 3; `reasoning_react` is the `react` file with a `reason` tool); `evaluation_fn=` on `reflexion` is an `AgentError`: the evaluation is the model's own `evaluate` state); `react`, `reflexion`, `rewoo`, `plan_execute`, `prompt_chain`, `native_fc`, `orchestrator`, `adapt`, `maker_checker`, `debate`, `evaluator_optimizer`, `verified_react`, `auto_memory`, `self_consistency` and `parallel_react` (a `parallel` state each) are files, and `swarm` and `meta_builder` are code. Your own pattern is a file too: put it in a directory, load the directory with `ExecutableRegistry.from_paths([dir])` and build it with `create_agent("<id>", tools, registry=registry)` (a built-in id never consults the registry; a preset file that extends a built-in needs the built-ins registered first (a base file of the same directory needs no order), so call `registry.load_sources()` and `registry.reload()` after `from_paths`, or use `fsm_llm.engine.executables.directory.load_directory_registry`). A file from your own directory is operator configuration: so only put files there that you wrote or reviewed; a tool flagged `requires_approval` in a pattern that asks no approval is refused. `fsm-llm-meta --executables DIR` accepts the ids of such a directory as `agent_type`. The format, the hooks (`before_run`, `after_run` with a retry verdict, `on_iteration`), presets and the known limits are in `docs/executables.md`.

`create_agent(pattern, tools, **settings)` is the one factory (`registry=` names an `ExecutableRegistry` of pattern files; `settings` are the keywords of `Agent`: `model=`, `max_iterations=`, `instructions=`, `hitl=`, `llm_interface=`, the options of the file, ...), with no step-by-step form of it.

## Files

- `agent.py` (`Agent`, the one runner of every file pattern: it derives the FSM of the file, awaits the engine body `FsmInstance.arun` and returns a `RunResult`) and its parts: `outcome.py` (the answer, the cut-off verdict, the forced-stop rules, the trace, the structured-output parse and the one success rule), `agent_verdict.py` (the verdict of a finished run), `agent_context.py` (the interface, the run context and the lifecycle handlers), `agent_hitl.py` (the HITL predicate and the refusals of flagged tools), `settings.py` (the validated settings) and `recording.py` (the observations and the trace).
- `swarm.py` (`SwarmAgent`, a plain class over `Agent` members) and the modules that hold what the pattern files name: `native_fc_turns.py`, `plan_execute_steps.py`, `parallel_react_steps.py`, `self_consistency_steps.py`, `orchestrator_workers.py`, `adapt_subtasks.py`, `rewoo_plan.py` (the bodies of the private tools the model cannot reach) and `pattern_judges.py` (the answer and verdict rules of `prompt_chain`, `adapt` and `native_fc`).
- `pattern_files.py` (the loader of the shipped files), `pattern_inputs.py` (instantiates a file for a run and holds the per-pattern keywords and run outputs), `pattern_tools.py` (`tool_options`: the `tools` option a graph template expands into the targets and arguments of its `call` state) and `pattern_graph.py` (graph mode of `Agent`: detection, the API keywords, the step ceiling, the options, the carried cut-off record and the refusal of host callables; structured output is the agent-derived variant `structured` of `pattern_inputs.py`, `use_classification` the `classification` option of the react template) and `patterns/` (the pattern files and the three presets) - the file-backed patterns, every one run by `Agent`.
- `fsm_definitions/` - builds the FSM of each pattern that is code, one module each, `native_fc` and the meta-builder included (a pattern with a file has no builder: `pattern_inputs.pattern_fsm` instantiates the file). `prompts.py` - the instructions each state gives the LLM.
- `tools.py` - what only an agent run needs around tools: reading a tool call from a run's context, the `gated=` contract of a registry, `register_agent`. `ToolRegistry` and the `@tool` decorator (tool annotations, exact schemas, enforced timeouts) are in the layer package `fsm_llm.tools` and exported from here. `tool_registries.py` - caching and retrying registries. `semantic_tools.py` - picks relevant tools by embedding similarity.
- `run_guards.py` - the keys of a run's `scope` (`RUN_TASK`, `RUN_RECALLED`, `RUN_SEED`, `RUN_DEADLINE`, `RUN_REPLY`, `RUN_OUTPUTS`), the cancel test of a private step, the evaluation guard and the holder of a run-ending error. The memory steps of `auto_memory` are `auto_memory_steps.py` and the verify step of `verified_react` is `verify_steps.py`. `Agent` runs them for every pattern (`agent.step_budget` of a graph pattern is its steps per iteration; a template that declares `without_tools` is built with no tool).
- `run_guards.py` - what runs that start other runs share (ADaPT subtasks, orchestrator workers, evaluation callables). Human approval before sensitive tools (`HumanInTheLoop`, `ApprovalRequest`) lives in the layer package `fsm_llm.policy`; the engine asks it inside the `call` state of a graph and holds the grant.
- `memory_tools.py`, `semantic_memory.py`, `memory_persistence.py`, `summarization.py` - working-memory tools, long-term embedding memory, saving memory to disk, condensing old observations (`smart_truncate`, which shortens long tool output, is `fsm_llm.tools.smart_truncate`).
- `okf.py` - Open Knowledge Format (OKF) for agents: `create_okf_tools(bundle)` gives read-only tools (`okf_list`, `okf_read`, `okf_search`, `okf_links`), `OKFMemoryBackend` is a read-only memory backend for the `auto_memory` pattern, and `export_semantic_memory` and `export_agent_result` write bundles. The format itself lives in core `fsm_llm.okf`.
- `agent_skills.py` - Agent Skills for agents: `create_skill_tools(catalog)` gives read-only tools (`skill_list`, `skill_load`, `skill_read`) over skills loaded by `fsm_llm.skills`. Skill text is untrusted tool output under a fixed label; nothing in a skill is run.
- `python_tools.py` - load tools from folders of Python files (`PythonToolLoader`; `load_directory` returns a `PythonToolLoadReport` of tools and per-file errors and `from_directory` warns once per failed file; it runs those files, so trusted sources only; this is not Agent Skills).
- `patterns/code-review.json`, `summarize.json`, `data-extraction.json` - presets (a pattern file that `extends` the graph `react`) with a task template; run by id from a registry (`load_sources()`), the arguments render into the task (see `docs/executables.md`).
- `mcp.py` - load tools from an MCP (Model Context Protocol) server. `remote.py` - serve an agent over HTTP, or call a remote one as a tool.
- `meta_builder/` (a package: the shell `agent` over the mixins `hints`, `handlers`, `assembly`, `runs`, `session`, `results`, plus `specs`, `conditions`, `names`, `surface`), `meta_builders/` (a package: `base`, `fsm`, `workflow`, `agent`), `meta_prompts.py`, `meta_output.py`, `meta_cli.py` - the meta-builder, its artifact builders (`FSMArtifactBuilder`, `WorkflowArtifactBuilder`, `AgentArtifactBuilder`: calls chain, `take_warnings()` returns and clears the warnings, `build()` validates) and its `fsm-llm-meta` command. `meta_design/` (its own README) is the design session that keeps changing a draft after the first build: versions with undo and redo, a diff, the checker, a try of the draft, saved artifacts opened for editing and kept sessions.
- `executables.py` - the `create_agent` patterns as executables served by id (`builtin_executables()`, `PatternExecutable`, whose `preview_definition()` gives the monitor the FSM to draw): `fsm_llm.agents` registers it as the `agents` source of the `executable_sources` namespace when the package is imported, so `ExecutableRegistry().load_sources()` finds them. Never imported by `import fsm_llm.agents` itself. See `docs/executables.md`.
- `definitions.py`, `constants/`, `exceptions.py` - data models (the tool models are `fsm_llm.tools.models`), names and defaults (a package, one module per group: `core`, `states`, `keys`, `outcomes`, `handler_names`, `meta`; `fsm_llm.agents.constants` re-exports every name), errors (`AgentError` is defined in core, the tool errors in `fsm_llm.tools`).
- `__init__.py`, `__main__.py`, `__version__.py` - exports and `create_agent()`, `python -m fsm_llm.agents --info`, version.

## How to use it

Install with `pip install llm-fsm` (`fsm-llm` on PyPI is a different project; the `agents` extra adds no packages). The examples below need a model: they use a local Ollama model, or set `LLM_MODEL` to any litellm model name.

```python
from fsm_llm.agents import Agent, ToolRegistry, tool

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

registry = ToolRegistry()
registry.register(add._tool_definition)

agent = Agent("react", registry, model="ollama_chat/qwen3.5:4b")
result = agent.run("What is 17 + 25?")
print(result.answer, result.success, result.detail["tools_used"])
```

Or with the factory. The pattern comes first, tools can be a list of `@tool` functions, and `instructions` gives the agent standing instructions:

```python
from fsm_llm.agents import create_agent
agent = create_agent("react", [add], model="ollama_chat/qwen3.5:4b",
                     instructions="Always show the sum you computed.")
print(agent("What is 2 + 3?").answer)
```

The first argument must name a pattern (matched after `strip().lower()`); anything else, such as `"debat"`, raises `ValueError` listing the patterns. Pass standing instructions as `instructions=`. The run is `agent.run(task)` or `await agent.arun(task)`; there is no streaming run.

Give an agent a knowledge bundle (a directory of markdown files with YAML frontmatter, the Open Knowledge Format, OKF v0.2, SPEC.md at commit ad30107, pre-1.0 and mutable). The tools only read it:

```python
from fsm_llm.agents import create_agent, create_okf_tools
from fsm_llm.okf import load_bundle

bundle = load_bundle("./my_bundle")          # never raises on bad content; problems are in bundle.issues
agent = create_agent("react", create_okf_tools(bundle), model="ollama_chat/qwen3.5:4b")
print(agent("What is the maximum payload size of the gateway?").answer)
```

`okf_read` returns the body in pages of at most 1,500 characters and ends a page with `next offset: N` when more follows; the model passes that number back as `offset`. Pages are sized to fit the agent loop's 2,000-character observation entry: the cap minus the wrapper built from the call's arguments minus a 24-character step allowance minus a 300-character margin for keys the model adds to its input (floor 1,000). The loop may still cut an entry when the echoed input is long (extra keys, escape-heavy ids), visible as the loop's `...[truncated` marker; `next offset` never points past what the page contains. Every tool reply starts with a fixed line saying the content is untrusted data, followed by one more fixed note when the bundle was loaded incompletely (a spent time or size limit; `OKFMemoryBackend.incomplete` shows the codes, but its recalled lines carry no note), and bundle text is never put in a tool description or in the agent's instructions. To recall from a bundle on every run, pass `OKFMemoryBackend(bundle)` as `memory=` to `Agent("auto_memory", ...)`; it is read-only, so `auto_remember=True` stores nothing in it (use `export_agent_result` to write a run). Each recalled line starts with `OKF_SUMMARY_LABEL` and is concatenated into the task string; the `auto_memory` hooks have no header setting, so that label is the protection (a caller of `augment_task_with_memories` should pass an untrusted `header`). The bundle's trust label (`verified[].by`) is shown as `trust (claimed by bundle)`: a claim, not proof.

Give an agent Agent Skills (folders with a `SKILL.md`, the open standard at agentskills.io as read on 2026-10-23, unversioned and mutable). You name the folders; nothing is scanned for you:

```python
from fsm_llm.skills import load_skills
from fsm_llm.agents import create_agent, create_skill_tools

catalog = load_skills("./skills")            # never raises on bad content; problems are in catalog.issues
agent = create_agent("react", create_skill_tools(catalog), model="ollama_chat/qwen3.5:4b")
print(agent(catalog.render_catalog() + "\n\nFill in the form.").answer)
```

`skill_list` shows the skills, `skill_load` the instructions of one a page at a time, and `skill_read` a bundled text file (or the list of files in a directory). The catalog is not put in the system prompt for you: hand the model `catalog.render_catalog()` in the task, as above, or it has to call `skill_list` first, which a small model may not do. Scripts in a skill are only readable as text, never run.

Build a new FSM by chatting (say "build it" when ready):

```bash
fsm-llm-meta --model ollama_chat/qwen3.5:4b --output my_bot.json
fsm-llm-meta --env-file .env --output my_bot.json    # model from LLM_MODEL in the file
```

Build once from a request, with no chat, and keep the result in a library (stdout is one JSON object, prose goes to stderr; the library is the one `fsm-llm --library DIR --list` and `--name NAME` read and `fsm-llm-monitor --library DIR` serves):

```bash
fsm-llm-meta --request "a bot that books a doctor visit" --type fsm --json --library ./library --name visit
fsm-llm --library ./library --name visit
```

Keep changing a draft after the first build (a design chat: plain lines are changes, lines that start with `/` are commands such as `/show`, `/diff`, `/undo`, `/try`, `/fix`, `/save`; nothing is written to the library until `/save`):

```bash
fsm-llm-meta --chat --library ./library              # build a new draft, then keep adjusting it
fsm-llm-meta --edit visit --library ./library        # open the saved artifact `visit` and change it
fsm-llm-meta --resume visit --library ./library      # reopen a session kept with /save-session
fsm-llm-meta --chat --role-catalog roles.json        # let an FSM build write roles (--allow-roles: persona and text only)
```

The commands, how a saved artifact opens read-only, and the measured limits (one model only, the 27b) are on [the command line page](../../../docs/cli.md#the-design-chat). The monitor's Builder page is the same chat in a browser.

The FSM build is checked by the real checks (`fsm_llm.core.verify.check.check_fsm`) and repaired by the model for up to `--repair-rounds` rounds (default 2). A workflow or agent build is an executable document written by the program from a compact spec the model gives (a workflow is steps that each run one allowed executable, an agent is a preset over `plan_execute` with a task text), checked by `check_executable` and repaired the same way. It says what it is: a checked document that is not proven to give a good answer, and an agent is a prompt over a fixed pattern, not a tool-using one.

## An agent as a step of an FSM

`agent.as_executable(id)` registers a configured agent as a `call` target: its pattern runs as
a frame of the calling FSM and gives the status, reason and answer of `agent.run`. See
`docs/agents_in_fsm.md`, "A pattern as a `call` target", for what a frame takes from its host
and what it refuses. The executable is a target of a `call` state only: run the agent itself with
`agent.run`.

## Where to go next

- `examples/agents/` and `examples/meta/`: runnable programs for the patterns and the meta-builder.
- `docs/2026_roadmap.md` (on GitHub): the open work on agents, with the rest of the project roadmap.
- `src/fsm_llm/README.md`: the core engine these agents run on (message-free steps, handlers, the LLM layer).

## Things to know

- `Agent.arun(task, initial_context=None)` is the one native async body of an agent (`run` is its `run_sync` wrapper, so the sync name needs no event loop): no worker thread, no executor hop, and a cancelled `await agent.arun(...)` rolls the turn back. `fsm_llm.workflows.AgentStep` awaits it on the loop; `SwarmAgent` and `MetaBuilderAgent` keep their own `arun`.
- A pattern runs as an executable too: `registry.get("debate").run({"task": "..."}, context=RunContext(llm_interface=llm))` returns a `RunResult`. A pattern that needs Python objects (tools, a chain, an evaluation function, the members of a swarm) is supplied them in `RunContext(callables=...)` and is not `launchable` (a launcher with no such host objects does not start it). An executable never grants an approval. A context also stops a run between its steps (the token) and counts its steps in a shared ledger (`RunContext(budget=RunBudget(...))`) for every agent that takes `context=` (`Agent`, not `SwarmAgent`); a model call in flight is not interrupted. A pattern run this way reports a template identity only (the tools of a run shape the instructions). See `docs/executables.md`.
- Agent Skills text is untrusted. `create_skill_tools` replies start with the fixed label `SKILL_UNTRUSTED_LABEL`, are capped to fit the 2,000-character observation entry and are control-stripped; skill text is never a tool description or an instruction, nothing in a skill folder is executed, and `allowed-tools` is shown as a claim, not enforced. Long bodies take many calls.
- OKF bundle text is untrusted. `create_okf_tools` replies fit the agent loop's 2,000-character observation entry and are control-stripped, `OKFMemoryBackend` returns one-line summaries (never bodies) that start with `OKF_SUMMARY_LABEL` and enter the task string, and the exporters are plain functions, not tools, because a write tool would need human approval.
- The `agents` extra adds no dependencies. `mcp.py` needs the `mcp` extra; `RemoteAgentTool` needs the `a2a` extra (httpx); `AgentServer` needs fastapi (for example via the `monitor` extra). Install an extra with `pip install "llm-fsm[mcp]"`. `Agent("reasoning_react")` uses `fsm_llm.reasoning`, which ships in every install.
- The settings of an agent (`model`, `max_iterations`, `timeout_seconds`, `temperature`, `max_tokens`, `instructions`, `output_schema`, ...) are validated when the `Agent` is built and an unknown keyword is a `TypeError` naming the options of the pattern (a typo raises). `model` defaults to the `LLM_MODEL` environment variable, read when the agent is built; with neither a `model=` nor `LLM_MODEL`, building an agent raises `ModelNotConfiguredError` (an agent given an `llm_interface` needs no model). Importing `fsm_llm` loads no `.env` file, so only the process environment sets `LLM_MODEL`. A numeric setting refuses a `bool`, NaN and infinity (`temperature=True` raises instead of running as 1.0), `timeout_seconds` must be finite and positive, and `model` must not be blank. `instructions` (at most 2,000 characters) is added to every non-empty state and per-field instruction (not to `classification_extractions`, the core transition classifier or the reasoning solve of `reasoning_react`). Together with a large tool catalogue it can overflow core's 5,000-character instruction slot; that raises `AgentError` at `run()` naming the slot, the instructions length and the tool count; `native_fc` uses it as its system policy. Swarm and the meta-builder do not use it.
- Constructor mistakes raise `TypeError` instead of being passed to the LLM provider: `hitl=`, `tools=` or a `HumanInTheLoop` argument (`approval_policy=`, `approval_callback=`, `on_escalation=`, ...) on a pattern that cannot use them, and a keyword that the pattern file declares no option for (the message lists the options it has). `seed=`, `handler_timeout=`, `llm_interface=` and the other settings of the signature of `Agent` are real keywords.
- `react`, `rewoo`, `reflexion`, `parallel_react` and `native_fc` refuse an empty tool registry (`AgentError`).
- Every `max_*` / `num_*` limit of a pattern goes through one check: it must be an `int` (a numpy integer is fine) from its minimum up to 2**63-1. A `bool`, a float (also `1.0`, NaN, inf), a string, `None`, a value below the minimum or a larger int raises `AgentError` (`ValueError` for `AgentServer`, the tool registries and `SemanticMemoryStore`) and the message shows only a short prefix of the value. Minimum 1: `max_reflections`, `max_parallel`, `max_rounds` (`Agent("debate", max_rounds=0)` raises), `num_samples`, `max_workers`, and `CachingToolRegistry(max_entries=)`. Minimum 0: `max_replans`, `max_refinements`, `max_revisions`, `max_depth`, `max_handoffs`, `max_verify_retries` (0 means none of that work).
- A `@tool` function with one `dict` parameter takes the whole arguments object as that dict (the model sees an empty object schema). A keyword-only `dict` parameter (`*, payload: dict[str, Any]`) is a named property of type `object` and is called by keyword; so is a `dict[...]` parameter that sits beside other parameters, and a `Mapping[...]`, `MutableMapping[...]` or `TypedDict` parameter (also `object`, not `string`). If a model sends a flat object for a keyword-only mapping parameter, the call fails with a message naming the parameter instead of running the tool with a scalar.
- With `llm_interface=`, the interface owns the model settings: the `model`, `temperature` and `max_tokens` settings are not applied to it, any other LLM keyword beside it is refused by core, and `enable_prompt_cache=True` raises `AgentError`.
- Tool annotations (`@tool(annotations=ToolAnnotations(idempotent=True))`, also read from MCP servers) say whether a tool is read-only, destructive, idempotent or reaches outside. `RetryingToolRegistry` re-runs a failed call only for a tool marked `idempotent` or `read_only`, never an approved call and never a `requires_approval` tool, so unannotated tools are not retried. A custom registry's `execute` must accept the keyword `gated` (the approval step passes it).
- Each `run()` makes many LLM calls. Small models can hit the iteration limit: the run returns `aborted` with reason `budget_spent` and its last answer, never an exception.
- If the model names a tool that does not exist, it is told which tools exist and the turn counts as a turn without a tool call, not as evidence of work. The bad name is cleared so the next turn can pick a real tool. After three turns in a row with no tool, the run is forced to conclude.
- Human approval works in `react`, `reflexion` and `reasoning_react` (and the presets) with `HumanInTheLoop(approval_policy=..., approval_callback=...)`. A tool the policy gates runs only after the callback approved that exact call, and each approval covers one call. With a callback and no policy, the tools marked `@tool(requires_approval=True)` are the ones that need approval. The model cannot approve a call itself, and neither can a caller: the engine holds the grant in memory, never in the context. A denial is shown to the model on its next turn, and the final answer prompt lists each refused call that did not run (`final_context["refused_actions"]`), so the answer says it was not performed. An entry is dropped when that same call (same tool and argument values) runs, and a denied repeat of a call that already ran adds none; the entry names the argument keys only, so it stays while another call of the same keys was refused and never ran. Asking makes no model call. If a `requires_approval` tool exists and nobody can decide on it (`hitl=None`, or a `HumanInTheLoop` with neither a callback nor a policy), the agent raises `AgentError` at construction and again when `run()` starts. With a policy and no callback the policy decides: a call it gates fails with `ApprovalDeniedError` (reported as `AgentError`), and a warning at construction says so. `RetryingToolRegistry` never retries a `requires_approval` tool, so one approval covers one execution. `parallel_react`, `rewoo`, `plan_execute` and `native_fc` have no approval step, so they refuse a registry that holds a `requires_approval` tool (`AgentError`, at construction and again when `run()` starts). Known gap: with a policy set, `requires_approval` adds nothing (the policy decides, so a flagged tool it does not gate runs unasked).
- Keys a run writes itself (`final_answer`, `should_terminate`, `observation_count`, tool selection and results, approval keys, and each pattern's own drafts, verdicts and answers such as `draft_output`, `generated_output` or `proposition`) are removed from `initial_context` with a warning, so a caller cannot fake a finished run. A `SwarmAgent` hand-off target never receives its own pattern's outputs from an earlier agent. `AgentServer` also drops every internal key from the request context.
- Tool arguments that look like secrets (by the same filter the core uses) show as `<redacted>` in observations, traces, logs and the approval summary; the tool itself gets the real value, and the approver sees the exact call. The memory tools never list or change the hidden `metadata` buffer.
- A tool function runs at most once per call. If its arguments match its signature, a `TypeError` raised inside it is reported as a failed call, not retried with guessed arguments. `register_function` accepts plain and async functions, bound methods, `functools.partial` objects and callable instances; a positional-only parameter is filled from the value sent under its name.
- `AgentServer` is unauthenticated by default. Pass `api_key=` to require `Authorization: Bearer <key>` or `X-API-Key` on `/invoke` and `/stream`; `RemoteAgentTool(api_key=...)` sends it. Input over `max_input_chars` (default 100,000) gets 413. At most `max_concurrent` runs (default 8) are in flight; more get 503. A failing run returns a generic error with an `error_id`; the exception is only logged. There is no per-client rate limiting. `RemoteAgentTool` raises `ToolExecutionError` when the server reports `success: false`. `/stream` sends one event after the run finishes; it does not stream tokens.
- Keys in the returned `outputs` that look internal (starting with `_`, `system_`, `internal_` or `__`) are removed by the FSM-based patterns. `SwarmAgent` adds its own `_swarm_*` keys on top of the last agent's result.
- `evaluator_optimizer` and `maker_checker` need keywords `create_agent` cannot guess (an evaluation function; maker and checker instructions). Pass them yourself.
- Maker and checker instructions and the `debate` personas go into the prompts as written, with no sanitizing. Write them yourself; put user input in the task.
- `evaluation_fn(output, context)` of `evaluator_optimizer` sees the output as text and a copy of `task` only. Name more context keys with `evaluation_context_keys=["audience"]` (pass their values in `initial_context`).
- `maker_checker` and `evaluator_optimizer` judge every new draft. While the model rewrites, the old draft is kept under `previous_draft` / `previous_output`, which later prompts can see but which is dropped from `final_context`. When the pass is forced (the quality score reaches the threshold, the revision limit is hit, or the iteration budget runs out). the draft that was just judged is the one returned. `max_revisions` bounds the number of checks, the first check of the initial draft included: at most `max_revisions - 1` revisions run, and 0 and 1 behave the same (the first check ends the loop).
- `orchestrator` without a `worker_factory` only records placeholder results, so its status is never `ok`. `plan_execute` without tools has no tool whose status could prove a step, so a step that recorded a result counts as executed and the run reports status `ok` (stop reason `evidence`) when it also answered; `ok` there means the plan ran to its end, not that the answer is right (with tools a step the model only narrates still fails). Subtasks beyond `max_workers` are not run: they are listed in `final_context["skipped_subtasks"]`, with a warning, and kept out of `worker_results`.
- A sub-run of `adapt` or a worker of `orchestrator` that spends its budget or its time ends the whole run: the stop is kept as a value (`aborted`, reason `budget_spent`) and no further subtask or worker starts. A sub-run or worker that stands still (`aborted`, reason `needs_user_input`: three steps in a row changed nothing) ends only itself; it counts as not successful and the others still run. `adapt` runs at most 8 subtasks per decomposition.
- `self_consistency` votes on each sample's last `Answer:` line (case and spacing ignored). `debate` returns the conclusion written after the last round. A failed `prompt_chain` validation gate stops the chain (`stop_reason="gate_failed"`); a `validation_fn` receives `chain_step_result`, `task` and the keys named in `validation_context_keys`, nothing else of the context. `plan_execute` replans when a step's tool fails, at most `max_replans` times. `SwarmAgent` gives every agent the original task and allows exactly `max_handoffs` handoffs (a handoff to an unknown agent ends the run with a status that is not `ok` and `stop_reason="no_result"`); it hands off only when an agent writes `next_agent`, which nothing shipped does.
- `verified_react` ends with a status that is not `ok` and `stop_reason="verification_failed"` when the answer is still rejected after the retries; a verifier that raises counts as a rejection. A retry keeps the conversation and its observations: it is a pass of the same graph, with the rejection note in the task. `verified_react` and `auto_memory` send no response format for `output_schema=` (the fields are still extracted and `parsed` reads them). In `arun` the verifier and the memory store run on a worker thread; only `handler_timeout` bounds them, and a call that outlives it keeps running. A preset that takes both stores only an accepted answer.
- `SemanticToolRegistry` returns every tool when fewer than 10 are registered. It and `SemanticMemoryStore` embed through core's `LiteLLMEmbedder` (default `ollama/embeddinggemma-2:740m`), or through your own `embed_fn(text) -> vector`. `SemanticMemoryStore(embedding_model=None, persist_path=..., ...)` adopts the model recorded in the store file when you omit `embedding_model`, as `SemanticMemoryStore.load(path)` does, so a reopened store keeps its vector space; an explicit `embedding_model=` wins. Only a legacy file with no recorded `embedding_model` falls to the current 768-dimensional default: its older vectors are a different length, `cosine_similarity` scores them 0.0 (one WARNING, which library logging hides until `setup_logging()`), so `search`/`recall` rank all those old entries at score 0.00 with no error and the ranking by meaning is lost (substring matches still rank, and entries added after the reload do score). Pass `embedding_model=` of the model that produced the old vectors, or the new one and re-embed the entries.
- `Agent("native_fc", tools, system_policy=None, seed=None)` sends the provider's native tool calls and runs them; `force_final_tool` adds one forced final tool turn and `output_schema` one repair turn. Each request has a 120-second timeout by default. Its `initial_context` keys are kept out of the model's view.
- MCP servers get a 30-second timeout per tool discovery and per tool call by default (`timeout=None` turns it off). Each call starts a new connection to the server, and that start counts toward the timeout.
- The meta-builder is itself an FSM run by core: it classifies the artifact type, writes a reply per message until you say "build it", then makes one structured LLM call that returns the whole design. An FSM design is assembled and validated in Python; a workflow or agent design is a compact spec that code compiles into an executable document (a workflow is a graph of `call` states that each run one built-in target, a `pattern` preset sits over the allowed base) and `check_executable` judges, so a valid one loads and runs (`fsm-llm-run`, the monitor). Every reply while collecting ends with "Say 'build it' when you're ready." A design the model returns in the wrong shape is reported as validation errors (`send`) or `MetaValidationError` (`run`). Every artifact type is checked and repaired in a bounded loop (`max_repair_rounds`), a finished build can be changed with `refine(message)` (the design session in `meta_design/` calls it for a workflow or agent and changes an FSM through its own op lane), and `fsm-llm-meta` exits 130 on Ctrl-C. A valid workflow or agent is a checked document, not a proven good one: see the note on the result (`META_NOTES`) and [the command line page](../../../docs/cli.md#build-save-and-run-fsms-workflows-and-agents-with-a-local-model).
- `save_artifact` writes wherever it is told; check paths that come from untrusted input.
