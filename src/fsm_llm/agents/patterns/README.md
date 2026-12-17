# agents/patterns

The built-in agent patterns of FSM-LLM, one JSON file per pattern, in `src/fsm_llm/agents/patterns/`. There is no Python code here. The `fsm_llm.agents` package reads these files as package data and runs them.

## What it is for

An agent pattern is a way of getting work out of a language model, such as "think, call a tool, look at the result, repeat" (ReAct) or "draft, check, revise" (maker-checker). In this project each pattern is a finite state machine: a set of states with rules for moving between them. Writing the loop as data means one Python class, `Agent`, can run all of them. A file holds the states, the prompts, the routing rules, the tunable options and the names of the context keys that carry the answer. Anything that needs real code (running a REWOO plan, delegating to workers) is a named step that a state calls and that lives in the Python modules one directory up.

## How it works

```text
        create_agent("react", tools=[...], model="...")
                            │
                            ▼
             ┌─────────────────────────────┐
             │ patterns/react.json         │
             │ options, variants, template │
             └─────────────────────────────┘
                            │  pick variants, fill options and {{variables}}
                            ▼
             ┌─────────────────────────────┐
             │ one concrete FSM definition │
             │ states, edges, call states  │
             └─────────────────────────────┘
                            │
                            ▼
             ┌─────────────────────────────┐
             │ fsm_llm engine runs it      │
             │ model calls + tool calls    │
             └─────────────────────────────┘
                            │
                            ▼
               RunResult (answer, status)
```

Every file has the same outer shape:

- A header: `schema` (`fsm-llm/executable`), `schema_version` (`2.0`), `id`, `description`, `lifecycle` (`builtin`).
- `body.fsm`: the state machine, written as a template. `{"$": ...}` inserts an option value and `{"$each": ...}` repeats a block. `{{name}}` in a prompt is a text variable.
- `body.options_schema` and `body.options`: the knobs a caller or the agent can set, with defaults.
- `body.variants`: named JSON patches that change the graph, for example `approval` (ask a human before a tool runs) or `structured` (fill an output schema).
- `body.agent`: which context keys hold the answer or the proof of work, the starting context and sometimes a step budget.

A preset file has `body.extends` in place of `body.fsm`. It reuses another file and only changes options and, in some cases, the task text.

## Files

Patterns with their own graph:

- `react.json` - think, pick a tool, run it, record the result, repeat, then answer. Stops on a step limit or after three turns with no tool. Variants: approval, classification, memory, memory_verify, reflect, structured, verify.
- `reflexion.json` - ReAct plus an evaluation after each step, a self-critique when it fails and an episodic memory of lessons. Variants: approval, structured.
- `parallel_react.json` - ReAct that picks a batch of tool calls and runs them at once. Variant: structured.
- `rewoo.json` - plans all tool calls in one model call, runs them with no model call, then answers from the evidence. A plan cut off at `max_tokens` runs no tool.
- `plan_execute.json` - plans steps, executes and checks each one, and replans a failed step up to `max_replans`. Variant: without_tools.
- `native_fc.json` - uses the provider's own function calling, with an optional forced final tool call and an optional repair turn for the output schema. Variants: without_force_final, without_repair.
- `orchestrator.json` - splits the task into subtasks, delegates them to workers, reviews the results and writes the answer.
- `adapt.json` - tries the task directly first and only splits it into recursive subtasks when the attempt falls short.
- `self_consistency.json` - answers the task once per temperature in a list, then takes a majority vote.
- `debate.json` - proposer, critic and judge argue in rounds until consensus or `max_rounds`.
- `maker_checker.json` - a maker drafts, a checker scores, the maker revises until the draft passes or a cap is hit. Variant: cap.
- `evaluator_optimizer.json` - generates output, runs a host evaluation tool on it and refines on the feedback.
- `prompt_chain.json` - a fixed pipeline of steps, each with an optional gate tool that can stop the chain.
- `swarm.json` - named members work on one task in turn and hand it to each other, up to `max_handoffs`.

Presets that extend `react.json`:

- `verified_react.json` - the answer is checked and retried with feedback (`max_verify_retries`, default 1).
- `auto_memory.json` - recalls memories before the run and stores the interaction after it.
- `code-review.json` - reviews code; task text is built from `{{language}}` and `{{code}}`; temperature 0.3, 5 iterations.
- `summarize.json` - summarizes text; task text is built from `{{text}}` and `{{num_points}}`; temperature 0.3, 3 iterations.
- `data-extraction.json` - extracts fields from text; task text is built from `{{fields}}` and `{{text}}`; temperature 0.1, 3 iterations.

## How to use it

You do not open these files yourself. Ask for a pattern by its id (the file name without `.json`):

```python
from fsm_llm.agents import create_agent, tool


@tool
def word_count(text: str) -> int:
    """Count the words of a text."""
    return len(text.split())


agent = create_agent("react", tools=[word_count], model="ollama_chat/qwen3.5:4b")
result = agent.run("How many words are in 'the quick brown fox'?")
print(result.status)
```

To check that every file still loads (no model needed), from the repository root:

```bash
.venv/bin/python -c 'from fsm_llm.agents.pattern_files import PATTERN_ORDER, load_envelope; [load_envelope(n) for n in PATTERN_ORDER]'
.venv/bin/python -m pytest tests/test_fsm_llm_agents/test_pattern_files.py
```

## Things to know

- The files are found by the tuple `PATTERN_ORDER` in `src/fsm_llm/agents/pattern_files.py`, not by listing the directory. A new file that is not in the tuple is not served, and a test fails.
- Every file must be canonical text: `json.dumps(doc, indent=2, ensure_ascii=True)` plus one final newline, ASCII only, LF line endings. A test checks this.
- They ship in the wheel through `"fsm_llm.agents" = ["patterns/*.json", "teams/*.json"]` in `pyproject.toml`.
- In `react.json` and `reflexion.json` the `states` object is produced by a `$each`, so it does not exist in the raw file. Variant patches address a state as `/$each/do/$value/<state>`.
- A user's own pattern file with the id of a built-in one does not replace the built-in.
- Changing a prompt or an edge changes what the model is sent. Byte-comparison tests in `tests/test_fsm_llm_agents/` will notice.
