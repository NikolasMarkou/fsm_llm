# fsm_llm.meta

The meta-builder of FSM-LLM, found at `src/fsm_llm/meta`: it turns a plain description into an FSM definition, a workflow or an agent definition. It uses the agent patterns of [`fsm_llm.agents`](../agents/README.md) and the core engine; it ships in every `llm-fsm` install (the `meta` extra adds no packages).

## Files

- `builder/` (a package: the shell `agent` over the mixins `hints`, `handlers`, `assembly`, `runs`, `session`, `results`, plus `specs`, `conditions`, `names`, `surface`) and `definition.py` - `MetaBuilderAgent` and the FSM it runs.
- `builders/` (a package: `fsm`, `executables`) - the FSM builder (`FSMArtifactBuilder`: calls chain, `take_warnings()` returns and clears the warnings, `build()` validates) and the workflow and agent profiles (a typed reply assembled into a `Draft`, no builder class).
- `prompts.py`, `output.py`, `cli.py` - the prompts, the output helpers and the `fsm-llm-meta` command.
- `design/` (its own [README](design/README.md)) - the design session that keeps changing a draft after the first build: versions with undo and redo, a diff, the checker, a try of the draft, saved artifacts opened for editing and kept sessions.
- `executable.py` - the executable `meta_builder` (run by id, `fsm-llm-run meta_builder`) and the primitive `meta_build` a `call` state of a graph applies.
- `definitions.py`, `constants.py`, `exceptions.py` - data models, names and defaults, errors. The public names are exported by `fsm_llm.meta`.

## How to use it

From Python (`model` defaults to the `LLM_MODEL` environment variable):

```python
from fsm_llm.meta import MetaBuilderAgent, MetaBuilderConfig, save_artifact

agent = MetaBuilderAgent(MetaBuilderConfig(model="ollama_chat/qwen3.5:4b"))
result = agent.run("a bot that books a doctor visit")
if result.is_valid:
    save_artifact(result.artifact, "visit.json")
```

It is not an agent pattern: `create_agent("meta_builder")` does not build it.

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

## Things to know

- The meta-builder is itself an FSM run by core: the artifact type is the caller's (`fsm` unless `--type` or `artifact_type=` says another; nothing classifies it), it writes a reply per message until you say "build it", then makes one structured LLM call that returns the whole design. An FSM design is assembled and validated in Python; a workflow or agent design is a compact spec that code compiles into an executable document (a workflow is a graph of `call` states that each run one built-in target, a `pattern` preset sits over the allowed base) and `check_executable` judges, so a valid one loads and runs (`fsm-llm-run`, the monitor). Every reply while collecting ends with "Say 'build it' when you're ready." A design the model returns in the wrong shape is reported as validation errors (`send`) or `MetaValidationError` (`run`). Every artifact type is checked and repaired in a bounded loop (`max_repair_rounds`), a finished build can be changed with `refine(message)` (the design session in `design/` calls it for a workflow or agent and changes an FSM through its own op lane), and `fsm-llm-meta` exits 130 on Ctrl-C. A valid workflow or agent is a checked document, not a proven good one: see the note on the result (`META_NOTES`) and [the command line page](../../../docs/cli.md#build-save-and-run-fsms-workflows-and-agents-with-a-local-model).
- `save_artifact` writes wherever it is told; check paths that come from untrusted input.

## Where to go next

- `examples/meta/`: runnable programs.
- [The command line page](../../../docs/cli.md#build-save-and-run-fsms-workflows-and-agents-with-a-local-model).
