# fsm_llm.agents

Ready-made AI agent patterns for FSM-LLM, found at `src/fsm_llm/agents`: agents that call tools, plan, reflect, debate, vote, or hand work to other agents. It also includes a "meta-builder" that turns a plain description into an FSM, workflow, or agent definition.

## What it is for

An agent is an LLM that works on a task over several steps, often calling tools (your Python functions) along the way. Each pattern here is a known way to organise those steps. ReAct is the main one: think, call a tool, look at the result, repeat. Most patterns are built as an FSM-LLM finite state machine (FSM): a fixed set of states such as `think`, `act` and `conclude`, with rules for moving between them. That keeps the loop structured and bounded, which matters most with small local models. Every pattern has the same `agent.run(task)` call, which returns an answer, a success flag, a trace of tool calls, and the final context.

## How it works

```mermaid
flowchart TD
    T[agent.run task] --> B[Build an FSM for this pattern]
    B --> A[Create an FSM-LLM API and register handlers]
    A --> L{Loop: advance one step}
    L --> TH[think: LLM picks a tool and its input]
    TH --> AC[act: handler runs the tool, stores the observation]
    AC --> L
    TH -- done, and a tool has run --> C[conclude: LLM writes the final answer]
    C --> R[AgentResult: answer, success, trace, final_context]
```

- The agent advances the FSM one step at a time, with no user message, until it reaches a final state (`API.run_until_terminal`). Each of these steps is message-free: no stand-in user text is added to the prompt or the history. A state with no reply instructions makes no reply call and leaves nothing in the history; only the final state speaks.
- Tools run inside handlers (hooks that FSM-LLM calls at fixed points), not inside the LLM. A tool failure is shown to the model as an observation marked `[TOOL FAILED]` instead of crashing the run. A tool can declare a timeout (`@tool(timeout_seconds=5)`); a call that runs longer is reported as `[TOOL OUTCOME UNKNOWN]` with `tool_status` `unknown`, because the Python function keeps running in its thread and its effect may still happen.
- Every model call goes through core FSM-LLM's LLM layer; nothing in this package talks to litellm directly. Pass `llm_interface=` to an agent and every call of the run goes to that interface (useful for tests and for metering with `usage()`).
- Limits stop runaway loops: `max_iterations` (default 10) and `timeout_seconds` (default 300, raises `AgentTimeoutError`). In the ReAct family `max_iterations=N` counts think turns: for N >= 2 a run that never concludes gets N think turns and N - 1 tool calls (N = 1 behaves like N = 2); when it is reached the run is forced to conclude and no further tool runs. The model is still asked on the last think turn, and its own conclusion there, backed by a tool result, counts as success. The hard ceiling is three times `max_iterations` in FSM steps, enforced by core's run loop, which raises `BudgetExhaustedError`. `ReflexionAgent` and `ReactAgent` are graphs with their own step ceiling (`8 * max_iterations + 16`) and give N think turns.
- Each loop value the model produces (the tool and its input, a draft, a critique, a verdict, a plan) is asked for in its own prompt that shows the task and the results so far, and is cleared before the next round, so later rounds do not reuse the first round's text. Intermediate states write no reply; only the final state speaks.
- The ReAct family cannot conclude before a tool has run unless the loop was forced to stop, so a small model cannot answer from memory on turn one.
- `success` is `True` only when the run reached its goal: a real answer or at least one tool run. Planner patterns (orchestrator, ReWOO, plan and execute) must also show real executed work. A run that was forced to stop (iteration budget, three turns with no tool, a failing evaluator/checker verdict overridden at its limit, Reflexion's `max_reflections` reached without a passing evaluation, a Debate consensus forced by `num_rounds`, a final reply or extraction cut off by `max_tokens`) still returns its last answer but reports `success=False`; a genuine pass on the limit's last round is a success. `result.stop_reason` says why the run ended: `answered`, `evidence`, `max_iterations`, `forced_pass`, `stalled`, `verification_failed`, `no_result`, `gate_failed`, `ended` (the conversation was closed from outside before the run finished) or `truncated` (the last turn's reply was cut off at `max_tokens`; REWOO also reports it for a cut plan, which ran no tool). Cuts in `SelfConsistencyAgent` samples, the meta-builder artifacts, a `native_fc` tool call, a streamed reply or an earlier turn are not flagged.

## Patterns

| Pattern | Class | Idea |
| --- | --- | --- |
| ReAct | `ReactAgent` | Think, call a tool, observe, repeat, then answer |
| ReWOO | `REWOOAgent` | Plan every tool call first (`#E1`, `#E2` refer to earlier results), run them, then answer |
| Reflexion | `ReflexionAgent` | ReAct plus self-evaluation, reflection and retry |
| Plan and execute | `PlanExecuteAgent` | Break the task into steps, run each, replan on failure |
| Prompt chain | `PromptChainAgent` | A fixed series of prompts, with optional validation gates |
| Self-consistency | `SelfConsistencyAgent` | Answer several times at different temperatures, take the majority |
| Debate | `DebateAgent` | Proposer and critic argue, a judge decides |
| Orchestrator | `OrchestratorAgent` | Split into subtasks and hand them to workers |
| ADaPT | `ADaPTAgent` | Try directly; if that fails, break the task down and recurse |
| Evaluator-optimizer | `EvaluatorOptimizerAgent` | Generate, score with your function, refine |
| Maker-checker | `MakerCheckerAgent` | One role drafts, another reviews, revise until good |
| Reasoning ReAct | `ReasoningReactAgent` | ReAct plus a built-in `reason` tool that runs the structured reasoning engine from `fsm_llm.reasoning` |
| Parallel ReAct | `ParallelReactAgent` | Several tool calls per step, run in a thread pool |
| Verified ReAct | `VerifiedReactAgent` | Check the answer with your function and retry |
| Auto-memory ReAct | `AutoMemoryReactAgent` | Recall related memories before a run, save the exchange after |
| Native function calling | `NativeFunctionCallingReactAgent` | Uses the provider's own tool-calling API: an FSM whose model turns are core tool-calling states |
| Swarm | `SwarmAgent` | Agents pass the task to each other |
| Meta-builder | `MetaBuilderAgent` | Chat about what you need, then get a validated FSM, workflow or agent definition (see the meta-builder note below) |

These are the names `create_agent` accepts (`react`, `rewoo`, `reflexion`, `plan_execute`, `prompt_chain`, `self_consistency`, `debate`, `orchestrator`, `adapt`, `evaluator_optimizer`, `maker_checker`, `reasoning_react`, `parallel_react`, `verified_react`, `auto_memory`, `native_fc`, `swarm`, `meta_builder`). `AgentGraph` is not one of them: it wires agents you built into a graph with conditional edges and no cycles, and it is built with `AgentGraphBuilder().add_node(name, agent).add_edge(src, dst, condition=None).set_entry(name).build()`.

Most of these patterns are JSON files under `patterns/` that one `PatternAgent` runs (`react` and `reflexion` are graph templates, one `call` state per tool, with the approval asked by the engine; `maker_checker`, `debate`, `evaluator_optimizer`, `prompt_chain`, `rewoo`, `plan_execute` and `orchestrator` are graph templates with no handler too (the evaluator, the chain's `validation_fn` gates, the debate's position check, ReWOO's plan executor, Plan-and-Execute's step runner and the Orchestrator's worker round are tools the model cannot reach); `native_fc` still runs on the handler library; the old handler react is the private base `react_base`, which no file extends any more (the five presets extend the graph `react`, plan 791517ca step 3) and no listing serves; `ReflexionAgent(evaluation_fn=)` is an `AgentError`: the evaluation is the model's own `evaluate` state); `react`, `reflexion`, `rewoo`, `plan_execute`, `prompt_chain`, `native_fc`, `orchestrator`, `maker_checker`, `debate`, `evaluator_optimizer`, `verified_react` and `auto_memory` are files, and `self_consistency`, `adapt`, `swarm`, `parallel_react`, `meta_builder` and `reasoning_react` are code. Your own pattern is a file too: put it in a directory, load the directory with `ExecutableRegistry.from_paths([dir])` and build it with `create_agent("<id>", tools, registry=registry)` (a built-in id never consults the registry; a preset file that extends a built-in needs the built-ins registered first (a base file of the same directory needs no order), so call `registry.load_sources()` and `registry.reload()` after `from_paths`, or use `fsm_llm.engine.executables.directory.load_directory_registry`). A file from your own directory is operator configuration: it may bind any handler of the library, so only put files there that you wrote or reviewed; a tool flagged `requires_approval` in a file with no `agents.approval_gate` is refused. `fsm-llm-meta --executables DIR` accepts the ids of such a directory as `agent_type`. The format, the hooks (`before_run`, `after_run` with a retry verdict, `on_iteration`), presets and the known limits are in `docs/executables.md`.

`ConfiguredAgentBuilder` builds any pattern step by step instead of one wide `create_agent(...)` call: `ConfiguredAgentBuilder().set_pattern("react").add_tool(fn).set_model("ollama_chat/qwen3.5:4b").set_max_iterations(8).build()`. Setters only record and return the builder; `build()` raises `BuildError` (a `ValueError`, with `.errors` and the cause chained) for anything `create_agent` refuses. `set_option(name, value)` passes any other `create_agent` keyword; a name that repeats a named parameter (`pattern`, `tools`, `config`, `system_prompt`, ...) is refused at `build()` with the typed setter named. The `AgentConfig` is copied shallowly, so callables inside it stay shared. `AgentGraphBuilder.build()` raises `BuildError` too, and a repeated node name is an error.

## Files

- `base/` - `BaseAgent`: the shared loop, limits, answer extraction, trace, structured output (a package: `agent.py` the shell, `hitl_gate.py`, `outcome.py`, `runs.py`, `registration.py` the mixins, `helpers.py`, `surface.py`).
- `react.py`, `rewoo.py`, `reflexion.py`, `plan_execute.py`, `prompt_chain.py`, `self_consistency.py`, `debate.py`, `orchestrator.py`, `adapt.py`, `evaluator_optimizer.py`, `maker_checker.py`, `reasoning_react.py`, `parallel_react.py`, `verified_react.py`, `auto_memory.py`, `native_fc.py`, `swarm.py`, `agent_graph.py` - one pattern each.
- `pattern_agent.py` (`PatternAgent`), `pattern_files.py` (the loader of the shipped files), `pattern_inputs.py` (instantiates a file for a run), `pattern_tools.py` (`tool_options`: the `tools` option a graph template expands into one `call` state per tool) and `pattern_graph.py` (graph mode of `PatternAgent`: detection, the API keywords, the step ceiling, the options, the carried cut-off record and the refusal of host callables; structured output is the agent-derived variant `structured` of `pattern_inputs.py`, `use_classification` the `classification` option of the react template) and `patterns/` (the pattern files and the three presets) - the file-backed patterns; `react.py`, `reflexion.py` and the other classes with a file are thin subclasses of `PatternAgent`.
- `fsm_definitions/` - builds the FSM of each pattern that is code, one module each, `native_fc` and the meta-builder included (a pattern with a file has no builder: `pattern_inputs.pattern_fsm` instantiates the file). `prompts.py` - the instructions each state gives the LLM.
- `tools.py` - what only an agent run needs around tools: reading a tool call from a run's context, the `gated=` contract of a registry, `register_agent`. `ToolRegistry` and the `@tool` decorator (tool annotations, exact schemas, enforced timeouts) are in the layer package `fsm_llm.tools` and exported from here. `tool_registries.py` - caching and retrying registries. `semantic_tools.py` - picks relevant tools by embedding similarity.
- `run_hooks/` - the run-hook seam names (`Retry`, `RUN_TASK`, `RUN_ATTEMPT`, `RUN_RESULT`, the `HookContext` protocol hooks read), the four hooks of the react presets (`agents.verify_retry`, `agents.periodic_reflection`, `agents.memory_recall`, `agents.memory_remember`) and the memory helpers they call; the handler library registers the hooks but does not contain them. `PatternAgent` runs them in handler mode and in graph mode alike (a graph pattern may bind them; `run.step_budget` of a graph pattern is its steps per iteration; a template that declares `without_tools` is built with no tool).
- `handlers/` - runs tools, enforces the iteration limit, and checks human approval; its `library` is the named factories (`agents.tool_executor`, `agents.approval_gate`, the checkers of the worker patterns) and run hooks that pattern files bind by name (a package: `executor.py` holds `AgentHandlers` and the approval refusal, `limiters.py` the iteration limiters, `approval.py` the driver-grant helpers, `forced.py`, `recording.py`, `freshness.py` and `run_guards.py` the shared helpers). Human approval before sensitive tools (`HumanInTheLoop`, `ApprovalRequest`) lives in the layer package `fsm_llm.policy`; the gate handler is `make_hitl_checker` in `tools.py`.
- `memory_tools.py`, `semantic_memory.py`, `memory_persistence.py`, `summarization.py` - working-memory tools, long-term embedding memory, saving memory to disk, condensing old observations (`smart_truncate`, which shortens long tool output, is `fsm_llm.tools.smart_truncate`).
- `okf.py` - Open Knowledge Format (OKF) for agents: `create_okf_tools(bundle)` gives read-only tools (`okf_list`, `okf_read`, `okf_search`, `okf_links`), `OKFMemoryBackend` is a read-only memory backend for `AutoMemoryReactAgent`, and `export_semantic_memory` and `export_agent_result` write bundles. The format itself lives in core `fsm_llm.okf`.
- `agent_skills.py` - Agent Skills for agents: `create_skill_tools(catalog)` gives read-only tools (`skill_list`, `skill_load`, `skill_read`) over skills loaded by `fsm_llm.skills`. Skill text is untrusted tool output under a fixed label; nothing in a skill is run.
- `composition.py` - use ReAct agents as orchestrator workers; an LLM judge for the evaluator-optimizer.
- `python_tools.py` - load tools from folders of Python files (`PythonToolLoader`; `load_directory` returns a `PythonToolLoadReport` of tools and per-file errors and `from_directory` warns once per failed file; it runs those files, so trusted sources only; this is not Agent Skills).
- `patterns/code-review.json`, `summarize.json`, `data-extraction.json` - presets (a pattern file that `extends` the graph `react`) with a task template; run by id from a registry (`load_sources()`), the arguments render into the task (see `docs/executables.md`).
- `mcp.py` - load tools from an MCP (Model Context Protocol) server. `remote.py` - serve an agent over HTTP, or call a remote one as a tool.
- `meta_builder/` (a package: the shell `agent` over the mixins `hints`, `handlers`, `assembly`, `runs`, `session`, `results`, plus `specs`, `conditions`, `names`, `surface`), `meta_builders/` (a package: `base`, `fsm`, `workflow`, `agent`), `meta_tools.py`, `meta_prompts.py`, `meta_output.py`, `meta_cli.py` - the meta-builder, its artifact builders (`FSMArtifactBuilder`, `WorkflowArtifactBuilder`, `AgentArtifactBuilder`: calls chain, `take_warnings()` returns and clears the warnings, `build()` validates) and its `fsm-llm-meta` command. `meta_design/` (its own README) is the design session that keeps changing a draft after the first build: versions with undo and redo, a diff, the checker, a try of the draft, saved artifacts opened for editing and kept sessions.
- `executables.py` - the `create_agent` patterns as executables served by id (`builtin_executables()`, `PatternExecutable`, whose `preview_definition()` gives the monitor the FSM to draw): `fsm_llm.agents` registers it as the `agents` source of the `executable_sources` namespace when the package is imported, so `ExecutableRegistry().load_sources()` finds them. Never imported by `import fsm_llm.agents` itself. See `docs/executables.md`.
- `builders.py` - `ConfiguredAgentBuilder`.
- `definitions.py`, `constants/`, `exceptions.py` - data models (the tool models are `fsm_llm.tools.models`), names and defaults (a package, one module per group: `core`, `states`, `keys`, `outcomes`, `handler_names`, `meta`; `fsm_llm.agents.constants` re-exports every name), errors (`AgentError` is defined in core, the tool errors in `fsm_llm.tools`).
- `__init__.py`, `__main__.py`, `__version__.py` - exports and `create_agent()`, `python -m fsm_llm.agents --info`, version.

## How to use it

Install with `pip install llm-fsm` (`fsm-llm` on PyPI is a different project; the `agents` extra adds no packages). The examples below need a model: they use a local Ollama model, or set `LLM_MODEL` to any litellm model name.

```python
from fsm_llm.agents import AgentConfig, ReactAgent, ToolRegistry, tool

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

registry = ToolRegistry()
registry.register(add._tool_definition)

agent = ReactAgent(tools=registry, config=AgentConfig(model="ollama_chat/qwen3.5:4b"))
result = agent.run("What is 17 + 25?")
print(result.answer, result.success, [c.tool_name for c in result.trace.tool_calls])
```

Or with the factory. The pattern comes first, tools can be a list of `@tool` functions, and `system_prompt` gives the agent standing instructions:

```python
from fsm_llm.agents import AgentConfig, create_agent
agent = create_agent("react", [add], config=AgentConfig(model="ollama_chat/qwen3.5:4b"),
                     system_prompt="Always show the sum you computed.")
print(agent("What is 2 + 3?").answer)

for chunk in agent.run_stream("What is 4 + 5?"):  # only the model's text
    print(chunk, end="")
```

The first argument must name a pattern (matched after `strip().lower()`); anything else, such as `"debat"` or the removed form `create_agent("You are ...", tools)`, raises `ValueError` listing the patterns. Pass standing instructions as `system_prompt=`.

Give an agent a knowledge bundle (a directory of markdown files with YAML frontmatter, the Open Knowledge Format, OKF v0.2, SPEC.md at commit ad30107, pre-1.0 and mutable). The tools only read it:

```python
from fsm_llm.agents import AgentConfig, create_agent, create_okf_tools
from fsm_llm.okf import load_bundle

bundle = load_bundle("./my_bundle")          # never raises on bad content; problems are in bundle.issues
agent = create_agent("react", create_okf_tools(bundle), config=AgentConfig(model="ollama_chat/qwen3.5:4b"))
print(agent("What is the maximum payload size of the gateway?").answer)
```

`okf_read` returns the body in pages of at most 1,500 characters and ends a page with `next offset: N` when more follows; the model passes that number back as `offset`. Pages are sized to fit the agent loop's 2,000-character observation entry: the cap minus the wrapper built from the call's arguments minus a 24-character step allowance minus a 300-character margin for keys the model adds to its input (floor 1,000). The loop may still cut an entry when the echoed input is long (extra keys, escape-heavy ids), visible as the loop's `...[truncated` marker; `next offset` never points past what the page contains. Every tool reply starts with a fixed line saying the content is untrusted data, followed by one more fixed note when the bundle was loaded incompletely (a spent time or size limit; `OKFMemoryBackend.incomplete` shows the codes, but its recalled lines carry no note), and bundle text is never put in a tool description or in the agent's instructions. To recall from a bundle on every run, pass `OKFMemoryBackend(bundle)` as `memory=` to `AutoMemoryReactAgent`; it is read-only, so `auto_remember=True` stores nothing in it (use `export_agent_result` to write a run). Each recalled line starts with `OKF_SUMMARY_LABEL` and is concatenated into the task string; `AutoMemoryReactAgent` has no header setting, so that label is the protection (a caller of `augment_task_with_memories` should pass an untrusted `header`). The bundle's trust label (`verified[].by`) is shown as `trust (claimed by bundle)`: a claim, not proof.

Give an agent Agent Skills (folders with a `SKILL.md`, the open standard at agentskills.io as read on 2026-10-23, unversioned and mutable). You name the folders; nothing is scanned for you:

```python
from fsm_llm.skills import load_skills
from fsm_llm.agents import AgentConfig, create_agent, create_skill_tools

catalog = load_skills("./skills")            # never raises on bad content; problems are in catalog.issues
agent = create_agent("react", create_skill_tools(catalog), config=AgentConfig(model="ollama_chat/qwen3.5:4b"))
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

## Where to go next

- `examples/agents/` and `examples/meta/`: runnable programs for the patterns and the meta-builder.
- `docs/2026_roadmap.md` (on GitHub): the open work on agents, with the rest of the project roadmap.
- `src/fsm_llm/README.md`: the core engine these agents run on (message-free steps, handlers, the LLM layer).

## Things to know

- Every agent has `arun(task, *args, **kwargs)`, an awaitable run. The default runs the sync `run` on a worker thread (one hop, not an async body): a cancelled `await agent.arun(...)` returns at once while `run` keeps going to its end and its late result is dropped. A subclass that defines its own `async def arun` replaces it, and `fsm_llm.workflows.AgentStep` then awaits it on the loop.
- A pattern runs as an executable too: `registry.get("debate").run({"task": "..."}, context=RunContext(llm_interface=llm))` returns a `RunResult`. A pattern that needs Python objects (tools, a chain, an evaluation function, the members of a swarm) is supplied them in `RunContext(callables=...)` and is not `launchable` (a launcher with no such host objects does not start it). An executable never grants an approval. A context also stops a run between its steps (the token) and counts its steps in a shared ledger (`RunContext(budget=RunBudget(...))`) for every agent class that takes `context=` (not `SelfConsistencyAgent`, `SwarmAgent`); a model call in flight is not interrupted. A pattern run this way reports a template identity only (the tools of a run shape the instructions), and its worker thread keeps running if the await is cancelled. See `docs/executables.md`.
- Agent Skills text is untrusted. `create_skill_tools` replies start with the fixed label `SKILL_UNTRUSTED_LABEL`, are capped to fit the 2,000-character observation entry and are control-stripped; skill text is never a tool description or an instruction, nothing in a skill folder is executed, and `allowed-tools` is shown as a claim, not enforced. Long bodies take many calls.
- OKF bundle text is untrusted. `create_okf_tools` replies fit the agent loop's 2,000-character observation entry and are control-stripped, `OKFMemoryBackend` returns one-line summaries (never bodies) that start with `OKF_SUMMARY_LABEL` and enter the task string, and the exporters are plain functions, not tools, because a write tool would need human approval.
- The `agents` extra adds no dependencies. `mcp.py` needs the `mcp` extra; `RemoteAgentTool` needs the `a2a` extra (httpx); `AgentServer` needs fastapi (for example via the `monitor` extra). Install an extra with `pip install "llm-fsm[mcp]"`. `ReasoningReactAgent` uses `fsm_llm.reasoning`, which ships in every install.
- `AgentConfig` rejects unknown fields (a typo raises). `model` defaults to the `LLM_MODEL` environment variable, read when the config is built; with neither a `model=` nor `LLM_MODEL`, `AgentConfig()` raises `ModelNotConfiguredError` (an agent given an `llm_interface` needs no model). Importing `fsm_llm` loads no `.env` file, so only the process environment sets `LLM_MODEL`. A numeric field refuses a `bool`, NaN and infinity (`temperature=True` raises instead of running as 1.0), `timeout_seconds` must be finite and positive, and `model` must not be blank. `instructions` (at most 2,000 characters; `create_agent(system_prompt=...)` sets it) is added to every non-empty state and per-field instruction (not to `classification_extractions`, the core transition classifier or ReasoningReact's reasoning engine). Together with a large tool catalogue it can overflow core's 5,000-character instruction slot; that raises `AgentError` at `run()` naming the slot, the instructions length and the tool count; `NativeFunctionCallingReactAgent` uses it as its system policy. Swarm and the meta-builder do not use it.
- Constructor mistakes raise `TypeError` instead of being passed to the LLM provider: `hitl=`, `tools=` or a `HumanInTheLoop` argument (`approval_policy=`, `approval_callback=`, `on_escalation=`, ...) on a pattern that cannot use them, and `model=`, `temperature=` or `max_tokens=` as keyword arguments (put them in `AgentConfig`). Other keyword arguments, such as `seed=`, `timeout=` or `llm_interface=`, still pass through.
- `ReactAgent`, `REWOOAgent`, `ReflexionAgent`, `ParallelReactAgent` and `NativeFunctionCallingReactAgent` refuse an empty tool registry.
- Every `max_*` / `num_*` limit of a pattern goes through one check: it must be an `int` (a numpy integer is fine) from its minimum up to 2**63-1. A `bool`, a float (also `1.0`, NaN, inf), a string, `None`, a value below the minimum or a larger int raises `AgentError` (`ValueError` for `AgentServer`, the tool registries and `SemanticMemoryStore`) and the message shows only a short prefix of the value. Minimum 1: `max_reflections`, `max_parallel`, `num_rounds` (`DebateAgent(num_rounds=0)` raises, it used to be clamped to 1), `num_samples`, `max_workers`, and `CachingToolRegistry(max_entries=)`. Minimum 0: `max_replans`, `max_refinements`, `max_revisions`, `max_depth`, `max_handoffs`, `max_verify_retries` (0 means none of that work).
- A `@tool` function with one `dict` parameter takes the whole arguments object as that dict (the model sees an empty object schema). A keyword-only `dict` parameter (`*, payload: dict[str, Any]`) is a named property of type `object` and is called by keyword; so is a `dict[...]` parameter that sits beside other parameters, and a `Mapping[...]`, `MutableMapping[...]` or `TypedDict` parameter (also `object`, not `string`). If a model sends a flat object for a keyword-only mapping parameter, the call fails with a message naming the parameter instead of running the tool with a scalar.
- With `llm_interface=`, the interface owns the model settings: `AgentConfig.model`, `temperature` and `max_tokens` are not applied to it, any other LLM keyword beside it is refused by core, and `enable_prompt_cache=True` raises `AgentError`.
- Tool annotations (`@tool(annotations=ToolAnnotations(idempotent=True))`, also read from MCP servers) say whether a tool is read-only, destructive, idempotent or reaches outside. `RetryingToolRegistry` re-runs a failed call only for a tool marked `idempotent` or `read_only`, never an approved call and never a `requires_approval` tool, so unannotated tools are not retried. A custom registry's `execute` must accept the keyword `gated` (the approval step passes it).
- Each `run()` makes many LLM calls. Small models can hit the iteration limit and fail with `BudgetExhaustedError`.
- If the model names a tool that does not exist, it is told which tools exist and the turn counts as a turn without a tool call, not as evidence of work. The bad name is cleared so the next turn can pick a real tool. After three turns in a row with no tool, the run is forced to conclude.
- Human approval works in `ReactAgent`, `ReflexionAgent` and `ReasoningReactAgent` with `HumanInTheLoop(approval_policy=..., approval_callback=...)`. A tool the policy gates runs only after the callback approved that exact call, and each approval covers one call. With a callback and no policy, the tools marked `@tool(requires_approval=True)` are the ones that need approval. The model cannot approve a call itself, and neither can a caller: the grant is stored under an internal key that the model cannot write and that `initial_context` cannot set. A denial is shown to the model on its next turn, and the final answer prompt lists each refused call that did not run (`final_context["refused_actions"]`), so the answer says it was not performed. A call approved on a later ask and run has no such entry. The approval state itself asks the model nothing. If a `requires_approval` tool exists and nobody can decide on it (`hitl=None`, or a `HumanInTheLoop` with neither a callback nor a policy), the agent raises `AgentError` at construction and again when `run()` starts. With a policy and no callback the policy decides: a call it gates fails with `ApprovalDeniedError` (reported as `AgentError`), and a warning at construction says so. `RetryingToolRegistry` never retries a `requires_approval` tool, so one approval covers one execution. `ParallelReactAgent`, `REWOOAgent`, `PlanExecuteAgent` and `NativeFunctionCallingReactAgent` have no approval step, so they refuse a registry that holds a `requires_approval` tool (`AgentError`, at construction and again when `run()` starts). Known gaps: with a policy set, `requires_approval` adds nothing (the policy decides, so a flagged tool it does not gate runs unasked); the policy sees the call before an empty input is filled from the task text.
- Keys a run writes itself (`final_answer`, `should_terminate`, `observation_count`, tool selection and results, approval keys, and each pattern's own drafts, verdicts and answers such as `draft_output`, `generated_output` or `proposition`) are removed from `initial_context` with a warning, so a caller cannot fake a finished run. An `AgentGraph` node or a `SwarmAgent` hand-off target never receives its own pattern's outputs from an earlier agent. `AgentServer` also drops every internal key from the request context.
- Tool arguments that look like secrets (by the same filter the core uses) show as `<redacted>` in observations, traces, logs and the approval summary; the tool itself gets the real value, and the approver sees the exact call. The memory tools never list or change the hidden `metadata` buffer.
- A tool function runs at most once per call. If its arguments match its signature, a `TypeError` raised inside it is reported as a failed call, not retried with guessed arguments. `register_function` accepts plain and async functions, bound methods, `functools.partial` objects and callable instances; a positional-only parameter is filled from the value sent under its name.
- `AgentServer` is unauthenticated by default. Pass `api_key=` to require `Authorization: Bearer <key>` or `X-API-Key` on `/invoke` and `/stream`; `RemoteAgentTool(api_key=...)` sends it. Input over `max_input_chars` (default 100,000) gets 413. At most `max_concurrent` runs (default 8) are in flight; more get 503. A failing run returns a generic error with an `error_id`; the exception is only logged. There is no per-client rate limiting. `RemoteAgentTool` raises `ToolExecutionError` when the server reports `success: false`. `/stream` sends one event after the run finishes; it does not stream tokens.
- Keys in the returned `final_context` that look internal (starting with `_`, `system_`, `internal_` or `__`) are removed by the FSM-based patterns. `SwarmAgent` and `AgentGraph` add their own `_swarm_*` and `_graph_*` keys on top of the last agent's result.
- `EvaluatorOptimizerAgent` and `MakerCheckerAgent` need arguments `create_agent` cannot guess (an evaluation function; maker and checker instructions). Pass them yourself.
- Maker and checker instructions and the `DebateAgent` personas go into the prompts as written, with no sanitizing. Write them yourself; put user input in the task.
- `evaluation_fn(output, context)` of `EvaluatorOptimizerAgent` sees the output as text and a copy of `task` only. Name more context keys with `evaluation_context_keys=["audience"]` (pass their values in `initial_context`).
- `MakerCheckerAgent` and `EvaluatorOptimizerAgent` judge every new draft. While the model rewrites, the old draft is kept under `previous_draft` / `previous_output`, which later prompts can see but which is dropped from `final_context`. When the pass is forced (the quality score reaches the threshold, the revision limit is hit, or the iteration budget runs out). the draft that was just judged is the one returned. `max_revisions` bounds the number of checks, the first check of the initial draft included: at most `max_revisions - 1` revisions run, and 0 and 1 behave the same (the first check ends the loop).
- `OrchestratorAgent` without a `worker_factory` only records placeholder results, so it always reports `success=False`. `PlanExecuteAgent` without tools has no tool whose status could prove a step, so a step that recorded a result counts as executed and the run reports `success=True` (stop reason `evidence`) when it also answered; `ok` there means the plan ran to its end, not that the answer is right (with tools a step the model only narrates still fails). Subtasks beyond `max_workers` are not run: they are listed in `final_context["skipped_subtasks"]`, with a warning, and kept out of `worker_results`.
- `BudgetExhaustedError` and `AgentTimeoutError` raised by a sub-run of `ADaPTAgent` or a worker of `OrchestratorAgent` end the whole run and are re-raised by its `run()`. ADaPT runs at most 8 subtasks per decomposition.
- `SelfConsistencyAgent` votes on each sample's last `Answer:` line (case and spacing ignored). `DebateAgent` returns the conclusion written after the last round. A failed `PromptChainAgent` validation gate stops the chain (`stop_reason="gate_failed"`); a `validation_fn` receives `chain_step_result`, `task` and the keys named in `validation_context_keys`, nothing else of the context. `PlanExecuteAgent` replans when a step's tool fails, at most `max_replans` times. `AgentGraph` runs nodes in dependency order, each once; a node that fails takes no outgoing edge. `SwarmAgent` gives every agent the original task and allows exactly `max_handoffs` handoffs (a handoff to an unknown agent ends the run with `success=False, stop_reason="no_result"`); it hands off only when an agent writes `next_agent`, which nothing shipped does.
- `VerifiedReactAgent` reports `success=False, stop_reason="verification_failed"` when the answer is still rejected after the retries; a verifier that raises counts as a rejection.
- `SemanticToolRegistry` returns every tool when fewer than 10 are registered. It and `SemanticMemoryStore` embed through core's `LiteLLMEmbedder` (default `ollama/embeddinggemma-2:740m`), or through your own `embed_fn(text) -> vector`. `SemanticMemoryStore(embedding_model=None, persist_path=..., ...)` adopts the model recorded in the store file when you omit `embedding_model`, as `SemanticMemoryStore.load(path)` does, so a reopened store keeps its vector space; an explicit `embedding_model=` wins. Only a legacy file with no recorded `embedding_model` falls to the current 768-dimensional default: its older vectors are a different length, `cosine_similarity` scores them 0.0 (one WARNING, which library logging hides until `setup_logging()`), so `search`/`recall` rank all those old entries at score 0.00 with no error and the ranking by meaning is lost (substring matches still rank, and entries added after the reload do score). Pass `embedding_model=` of the model that produced the old vectors, or the new one and re-embed the entries.
- `NativeFunctionCallingReactAgent(tools, config=None, system_policy=None, *, seed=None)` sends the provider's native tool calls and runs them; `config.force_final_tool` adds one forced final tool turn and `output_schema` one repair turn. Each request has a 120-second timeout by default. Its `initial_context` keys are kept out of the model's view.
- MCP servers get a 30-second timeout per tool discovery and per tool call by default (`timeout=None` turns it off). Each call starts a new connection to the server, and that start counts toward the timeout.
- The meta-builder is itself an FSM run by core: it classifies the artifact type, writes a reply per message until you say "build it", then makes one structured LLM call that returns the whole design. An FSM design is assembled and validated in Python; a workflow or agent design is a compact spec that code compiles into an executable document (a `workflow` of `ExecutableStep` steps, or a `pattern` preset over the allowed base) and `check_executable` judges, so a valid one loads and runs (`fsm-llm-run`, the monitor). Every reply while collecting ends with "Say 'build it' when you're ready." A design the model returns in the wrong shape is reported as validation errors (`send`) or `MetaValidationError` (`run`). Every artifact type is checked and repaired in a bounded loop (`max_repair_rounds`), a finished build can be changed with `refine(message)` (the design session in `meta_design/` calls it for a workflow or agent and changes an FSM through its own op lane), and `fsm-llm-meta` exits 130 on Ctrl-C. A valid workflow or agent is a checked document, not a proven good one: see the note on the result (`META_NOTES`) and [the command line page](../../../docs/cli.md#build-save-and-run-fsms-workflows-and-agents-with-a-local-model).
- `save_artifact` writes wherever it is told; check paths that come from untrusted input.
