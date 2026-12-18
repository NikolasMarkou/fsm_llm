# fsm_llm.meta

The meta-builder of FSM-LLM, at `src/fsm_llm/meta`. You describe what you want, a language model writes a short JSON spec, and this package turns the spec into a checked document: an FSM definition, a workflow or an agent.

## What it is for

FSM-LLM runs JSON documents. An FSM (finite state machine) is a set of conversation states with rules for moving between them. A workflow is a document that runs other executables (runnable documents with an id) one after another. An agent here is a preset: an existing agent pattern plus a task template and options. Writing these by hand is slow, and a model writing them freely gets the JSON wrong, so the model only names things and code assembles, checks and saves the document. You can stop at the first build, or keep changing the draft in a design chat.

## How it works

```text
        description, plus the type: fsm (default), workflow or agent
                               │
                               ▼
                   ┌───────────────────────┐
                   │ builder/              │
                   │ MetaBuilderAgent      │
                   │ asks the model once   │
                   └───────────────────────┘
                               │  compact JSON spec
                               ▼
                   ┌───────────────────────┐
                   │ builders/             │       findings go back to the
                   │ compile the document, │       model, at most 2 more
                   │ then check it         │       calls by default
                   └───────────────────────┘
                               │  checked draft
                 ┌─────────────┴─────────────┐
                 ▼                           ▼
         ┌───────────────┐           ┌───────────────┐
         │ done          │           │ design/       │
         │ print, save,  │           │ change it by  │
         │ or return it  │           │ talking, try, │
         └───────────────┘           │ undo, save    │
                                     └───────────────┘
```

The agent is itself a small FSM (`start`, `collect`, `build`, `build_failed`, `done`) run on the normal FSM-LLM engine. In a chat it collects your requirements until you say something like "build it". After the first build, the design session takes over: each plain message becomes a short list of operations from a closed list, code applies them to the spec, and the same checks decide whether the new version is accepted.

## Folders

- `builder/` - `MetaBuilderAgent`: the chat, the one-shot `run`, judging a model reply and the bounded repair loop.
- `builders/` - the code that writes the documents: `FSMArtifactBuilder` for an FSM, and compile and check functions for a workflow or an agent. It makes no model call.
- `design/` - `DesignSession`: versions with undo and redo, diff, check, fix suggestions, a try of the draft, library save and kept sessions. It uses `builder/` and `builders/`; they never import it.

## Files

- `__init__.py` - the public names, and the registration of the executable `meta_builder`.
- `cli.py` - the `fsm-llm-meta` command: one-shot builds, the interactive build and the design chat.
- `definition.py` - `build_meta_builder_fsm()`, the five-state FSM the agent runs.
- `definitions.py` - data models: `ArtifactType`, `MetaBuilderConfig`, `MetaBuilderResult`, `MetaDraft`, `BuildProgress`.
- `prompts.py` - the build prompt, the per-type JSON schemas, the repair message and the review text.
- `constants.py` - defaults, state names, context keys, build trigger words.
- `output.py` - format and save an artifact, the text summary and the `--json` report.
- `executable.py` - the meta-builder as the executable `meta_builder`, and the tool `meta_build` that a `call` state of an FSM can apply.
- `exceptions.py` - `MetaBuilderError` and its subclasses `BuilderError`, `MetaValidationError`, `OutputError`.

## How to use it

A model is required: pass `--model`, set `LLM_MODEL`, or pass `--env-file` with a file that sets it. There is no built-in default.

From Python:

```python
from fsm_llm.meta import MetaBuilderAgent, MetaBuilderConfig, save_artifact

agent = MetaBuilderAgent(MetaBuilderConfig(model="ollama_chat/qwen3.5:4b"))
result = agent.run("a bot that books a doctor visit", artifact_type="fsm")
if result.is_valid:
    save_artifact(result.artifact, "visit.json")
```

From the command line:

```bash
export LLM_MODEL=ollama_chat/qwen3.5:4b

# chat until you say "build it", then write the result to a file
fsm-llm-meta --output my_bot.json

# build once, no prompts, save into a library, then run it
fsm-llm-meta --request "a bot that books a doctor visit" --type fsm --json \
    --library ./library --name visit
fsm-llm --library ./library --name visit

# a workflow is saved as an executable and run with fsm-llm-run;
# a built workflow takes one required input, named text
fsm-llm-meta --request "draft an answer, then improve it" --type workflow \
    --library ./library --name improve
fsm-llm-run improve --library ./library --input text="Why is the sky blue?"

# build and keep adjusting; /help lists the commands
fsm-llm-meta --chat --library ./library
fsm-llm-meta --edit visit --library ./library
fsm-llm-meta --resume visit --library ./library   # after /save-session visit
```

Runnable examples are in `examples/meta/`. Tests, from the repository root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_meta/
```

## Things to know

- The artifact type is chosen by the caller (`artifact_type=` or `--type`, `fsm` when none is given). Nothing in the conversation changes it.
- A valid build passed the checks and loads. It is not proven to give good answers. An agent build is a prompt over a fixed pattern and uses no tools.
- `MetaBuilderAgent` does not edit a finished build. Changes go through the design session (`--chat`, `--edit`, `--resume`, or `fsm_llm.meta.design.DesignSession`).
- `--library DIR` saves an FSM to `DIR/fsms/NAME.json` and a workflow or agent to `DIR/executables/NAME.json`. In the design chat nothing is written until `/save` or `/save-session`.
- `--strict` turns any warning of a one-shot build into exit code 1 and saves nothing.
- Roles (a persona and instructions for a phase of an FSM) are written only when the operator enables them: `--allow-roles` or `--role-catalog FILE` on the command line, or `roles=` with `RoleFacts` on `MetaBuilderAgent` or `DesignSession` in Python. Nothing in a model reply or a request text can turn them on.
- `save_artifact` writes wherever it is told. Check a path that comes from untrusted input.
- `fsm_llm.meta` is not an agent pattern: `create_agent` does not build it, and `import fsm_llm` does not load it.
- `fsm_llm.meta.design` is not re-exported from `fsm_llm.meta`: import it by name.
