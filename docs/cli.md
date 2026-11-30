# Command line

> Covers FSM-LLM v0.13.0

The distribution installs one console script per tool, all prefixed `fsm-llm`, and the reasoning
engine and the synthesizer have one more entry each that is run as a module. Each section gives the entry point (the
`module:function` of `[project.scripts]` in `pyproject.toml`), what it is for and its usage.
`--help` on any of them prints every option.

## Common rules

**Model.** The model is never built in. The CLIs that call one (`fsm-llm`, `fsm-llm-eval`,
`fsm-llm-meta`, `fsm-llm-run`, `python -m fsm_llm.reasoning`, `python -m fsm_llm.synthesis`) take `--model`
(`-m` on `fsm-llm` and the module CLIs), then the process environment variable `LLM_MODEL`, then the file named by
`--env-file`. With none of the three they exit 1 with one message on stderr
(`ModelNotConfiguredError`), `fsm-llm-eval` included. `fsm-llm-monitor` starts without a model
and answers a launch request that names none, with no `LLM_MODEL`, with HTTP 400. A machine
that wants a default keeps `LLM_MODEL` in its own `.env` (gitignored; `make monitor` and
`make eval-examples` pass `--env-file .env`), never in code.

**`--env-file PATH`.** Importing `fsm_llm` reads no `.env` file. The seven model CLIs
(`fsm-llm`, `fsm-llm-eval`, `fsm-llm-meta`, `fsm-llm-run`, `fsm-llm-monitor`, `python -m fsm_llm.reasoning`,
`python -m fsm_llm.synthesis`) take one flag, `--env-file PATH`, that loads the file into the environment first. A variable the
process already has wins; a blank one counts as unset; a missing, unreadable or non-UTF-8 file is one
stderr line and exit 1 (the line names the path and the class of failure, never a byte of the file). The CLIs that call no model (`fsm-llm-validate`, `fsm-llm-visualize`, `fsm-llm-okf`,
`fsm-llm-skills`) do not take it.

**Exit codes.** 0 is success, 1 is a failure, 130 is Ctrl-C. A usage error exits 2 (argparse),
except in `fsm-llm-eval`, which exits 1 for it. `fsm-llm-eval` exits 2 only when the score is
below `--fail-under PCT`.

## fsm-llm

Entry point: `fsm_llm.__main__:main_cli`.

Runs an FSM definition as an interactive conversation, or validates or draws it with
`--mode validate` and `--mode visualize`. Running needs a model.

```bash
fsm-llm --fsm <path.json> [--model M] [--env-file PATH]
```

Other options: `--mode {run,validate,visualize}`, `--style {full,compact,minimal}`,
`--history-size N` (exchanges kept, default 5), `--message-length N` (default 1000) and
`--version`.

**Library.** `--library DIR` replaces `--fsm` with a library of named FSMs, the plain files
`DIR/fsms/<name>.json` that `fsm-llm-meta --library` and `fsm-llm-monitor --library` also use
(see [FSM library](api_reference.md#fsm-library-fsm_llmcorefsm_library)):

```bash
fsm-llm --library DIR --list             # one JSON array on stdout, no model needed
fsm-llm --library DIR --name NAME        # run that FSM (or --mode validate|visualize)
```

`--list` prints `[{name, states, valid, mtime, description}]` sorted by name; `valid` means the
file loads and passes the validator. A name that is not in the library, a file that does not
load, or `--list` or `--name` without `--library` is one `Error:` line on stderr and exit 1. A
usage error (exit 2): `--library` with neither `--list` nor `--name`, `--list` together with
`--name`, and `--fsm` together with either.

## fsm-llm-validate

Entry point: `fsm_llm.core.verify.cli:main_cli`.

Validates an FSM definition file, or an [executable](executables.md) document: the command reads
the file and routes on its `schema` header (`fsm-llm/executable`), never on the extension. The
report is JSON on stdout and the exit code is 0 for a valid file and 1 otherwise. For an
executable the report is the whole load sequence at once, each line tagged by its step, and no
names are resolved: a `pattern` document that binds a handler or a hook, or names a generator,
is therefore reported invalid (the command has no `handlers` or `generators` namespace to read),
and a preset needs its base, which the command does not look up. A `workflow` document gets its body checks (shape and size, the names its steps use against `requires`, no placeholder) and an info line that the step classes and the structure are checked when a registry loads it. `--upgrade` validates first and then rewrites a definition that declares
version 4.0 up to below the current one to the current version; the report is the one of the file
as it was handed in (its version warnings stay), not of the rewritten file; it exits 1 when the upgrade is
refused or fails, and it never rewrites an executable (it prints the report, warns and exits 1).
Calls no model.

```bash
fsm-llm-validate --fsm <path.json> [--upgrade]
```

## fsm-llm-visualize

Entry point: `fsm_llm.core.visualize.cli:main_cli`.

Draws an FSM definition as an ASCII, Mermaid or DOT diagram. `--style` applies to ASCII only.
Calls no model.

```bash
fsm-llm-visualize --fsm <path.json> [--format ascii|mermaid|dot] [--style full|compact|minimal]
```

## fsm-llm-monitor

Entry point: `fsm_llm.monitor.__main__:main_cli`.

Starts the web dashboard (REST, WebSocket and a single-page app) at `http://127.0.0.1:8420`.
Needs the `monitor` extra. `--api-key` (or the `FSM_LLM_MONITOR_API_KEY` variable) guards the
mutating and sensitive routes; `--otel` exports monitor events as OpenTelemetry spans.

```bash
fsm-llm-monitor [--host HOST] [--port PORT] [--no-browser] [--api-key KEY] [--otel] [--env-file PATH]
                [--executables DIR] [--library DIR]
```

`--library DIR` serves the library (`DIR/fsms/<name>.json` and `DIR/executables/<name>.json`, the
one `fsm-llm --library`, `fsm-llm-meta --library` and `fsm-llm-run --library` use): the dashboard can
save a built FSM, workflow or agent to it, list it, validate it and launch an FSM or an agent by name,
and the routes are in the [API Reference](api_reference.md#monitor-fsm_llmmonitor). A library agent is
listed with the other agents, runs with the text of the form put into its task template, and is never
given a stub tool.
A DIR that exists and is not a directory is one stderr line and exit 1; a missing DIR is created
by the first save. Without the flag the library routes answer 404 `library not configured`.

`--executables DIR` reads the pattern documents (`*.json`) of a directory, as `fsm-llm-meta` does,
and an agent file whose inputs are exactly `task`, whose required callables are at most `tools` and
that is not `conversational` becomes launchable and drawable in the dashboard by its `id`, beside
the built-in patterns (the agent type of a launch request is that id). The dashboard lists the
agents it can launch at `GET /api/agent/types`. A file that cannot be read or is not a valid
document is one `warning:` line on stderr and is skipped; a file whose id is a built-in one is
refused the same way and never replaces it; a directory that does not exist, or is a file, is an
`error:` line and exit 1 before the server starts. The files are operator input: the directory is as
trusted as the command line.

Also `--info` and `--version`, which print and exit.

## fsm-llm-meta

Entry point: `fsm_llm.agents.meta_cli:main_cli`.

A builder that produces an FSM, workflow or agent definition as a JSON artifact: a conversation
(say "build it" when ready) or one build from a request, with no terminal. Needs a model, and
the model must be named (`--model`, `LLM_MODEL` or `--env-file`; there is no built-in one).

```bash
fsm-llm-meta [--model M] [--env-file PATH] [--output FILE] [--temperature T] [--max-turns N]
             [--executables DIR] [--allow-executable ID ...]
             [--request TEXT|-] [--type fsm|workflow|agent] [--json]
             [--library DIR --name NAME [--overwrite]] [--repair-rounds N] [--strict]
```

- `--request TEXT` builds once from the text with no prompts (`-` reads the text from stdin).
  `--type` fixes the artifact type so the builder does not choose it (it needs `--request`).
- `--json` prints exactly one JSON object on stdout and sends all prose to stderr:
  `artifact_type`, `is_valid`, `runnable`, `validation_errors`, `validation_warnings`,
  `artifact`, `saved_to`, `model`, `repair_rounds_used`, `note` and `strict` (`{enabled, failed}`).
  An invalid build still prints
  its object and exits 1; an error before the build (no model, an unwritable library) prints no
  object.
- `--library DIR --name NAME` saves a valid build in the library (the two go together): an FSM as
  `DIR/fsms/NAME.json` (chat with it by `fsm-llm --library DIR --name NAME`), a workflow or an agent
  as `DIR/executables/NAME.json` (run it with [`fsm-llm-run`](#fsm-llm-run) `NAME --library DIR`). A
  name that is already in the library is refused before the first model call unless `--overwrite`
  is given, and so is the id of a built-in executable, in any case (`React`): the registry never lets a
  file replace one. A workflow or agent is saved through `save_executable` (the check of a model's
  document runs again, against the same targets the build was offered, and the id of the saved
  document is the NAME, whatever the model wrote); a build that does not pass is not saved. An FSM and
  an executable of one name live side by side. `--library` and `--output` are two ways to save and
  cannot be combined.
- `--repair-rounds N` sets how many extra build calls the builder may spend on fixing an FSM that
  the real checks fault (default 2, 0 turns the repair off). See
  [the check and the repair loop](api_reference.md#check-an-fsm-check_fsm).
- The warnings of the check are printed on stderr, one `warning:` line each; they do not fail the
  command unless `--strict` is given.
- `--strict` makes any warning of the build (the check's or the verifier's, the same lines as
  `validation_warnings`) a failed run: exit 1, nothing is saved to `--output` or `--library`, the
  warnings show in `--json` (`strict: {enabled: true, failed: true}`) and the artifact is still
  printed. An invalid build is still the invalid-build message. The command is one shot: it has no
  refine, so to change a build from the CLI run it again with a changed `--request`. A chat in the
  [monitor's Builder](api_reference.md#monitor-fsm_llmmonitor) refines a finished build instead.
- A workflow or agent build is an [executable](executables.md) document, and the verdict is the
  executable check (`check_executable`: the load sequence V1 to V7 at origin `model` and the
  data-flow rule), repaired by the model like an FSM. The model writes a compact spec and the
  program writes the document: a workflow is `steps` of `{id, run, reads}` (`run` is one id of the
  allow-list, `reads` lists what the step needs: `input` and/or earlier step ids; a step that reads
  more than one source gets them joined into its one input as labelled parts, `Original request:`
  and `Result of step <id>:`, written by the program) and an agent is a preset over the one
  allowed base pattern, `plan_execute`, with a `task_template` (`{{request}}` marks where the
  user's text goes) and option defaults for options the base declares. The id, the keys, the
  contract and the requirements are the program's, and so is one closing sentence it adds after the
  task text ("Reply with the finished result itself, not with a report that steps were carried
  out."; once, and only when it fits the 2000-character cap). A valid build has `runnable: true` and a
  `note`: a workflow is a checked document that is not proven to give a good answer, and an agent
  is a prompt over a fixed pattern, not a tool-using agent: `ok` means its plan ran to the end and
  answered, not that the answer is right, and a small model is flaky at it. The agent document names no model.
  A step can read the request and earlier answers, but what it does with them is its executable's: over the
  built-in strategies only, a step asked to "draft a short reply" still restates or analyses (`adapt` and
  `reasoning.*` are not writers), so a workflow that must write prose needs a one-step FSM executable that
  does, placed in `--executables DIR` (live, a 27b draft step of that kind wrote the reply).

Exit codes: 0 only for a valid build (and, with `--library`, a successful save); 1 for an invalid
build, a failed save, a model that is not named, or a piped session that ended before any build
(the line says to say "build it" or to use `--request`); 2 for a usage error such as `--library`
without `--name`; Ctrl-C is as in the common rules.

`--executables DIR` reads the executable documents (`*.json`, any case of the suffix, a BOM accepted)
of a directory beside the built-in ones. A document that needs no callables and takes one text input
(an `fsm` envelope with one input, a strategy, a pattern) is a step a workflow may run; both are
listed to the model with their input and a line of description, and their ids are the enum of the
build schema (the base of an agent is always `plan_execute`: a pattern whose file declares text
variables only its own class fills cannot be the base of a preset that runs). `--allow-executable
ID` (repeat it) narrows the steps a workflow may run to the named ids (an id that does not qualify
is an `error:` line and exit 1). A file that cannot be read or is not a valid
document is one `warning:` line on stderr and is skipped; a file whose id is a built-in one is
refused the same way and never replaces it (the three shipped presets `code-review`, `summarize` and `data-extraction` count as built in, and a user preset may extend one of them); a directory that does not exist is an `error:` line
and exit 1. The files are read as operator input, not as model output: the checks for a document a
model wrote (V7) do not apply to them, so the directory is as trusted as the command line.
A workflow can name your own documents only when they sit where `fsm-llm-run` will look: build with
`--executables DIR/executables --library DIR`. This command cannot load a saved `workflow` document
(it is not offered as a step either), so a library that holds one prints one `warning:` line for it
on stderr; nothing else is affected.

## fsm-llm-run

Entry point: `fsm_llm.run_cli:main_cli`.

Runs one executable by id: a built-in one (the agent patterns `react`, `plan_execute` and the
others, the three presets, the strategies `reasoning.analytical`, `reasoning.solve` and the rest) or
a document of a library, which is what `fsm-llm-meta --library` saves for a workflow or an agent.
Needs a model, named as in the common rules.

```bash
fsm-llm-run ID [--library DIR] [--input KEY=VALUE ...] [--json] [--model M] [--env-file PATH]
               [--max-seconds N]
fsm-llm-run --list --library DIR
```

- `--library DIR` adds the documents of `DIR/executables` to the built-ins (a library without that
  directory adds nothing and the directory is not created; a symlinked `executables` is refused). They
  are read as operator input, like `--executables DIR` of the other commands, and a file whose id is a
  built-in one is skipped with a warning on stderr, never replacing it. `ID` is matched exactly, else in
  any case. An FSM of `DIR/fsms` is not an executable: the command says so and names
  `fsm-llm --library DIR --name ID`, which chats with it.
- `--list` prints the library's `executables` as one JSON array of `{name, kind, valid, mtime,
  description}` (`valid` is "loads as a document of the registry"; a file that does not parse is listed
  with `valid: false`). It needs no model and no `ID`.
- `--input KEY=VALUE` (repeat it; the value may hold `=`) is DATA: text that fills a declared input, or
  a `{{placeholder}}` of the document's `contract.input_templates` (the way an agent preset takes its
  task: `--input request="plan a launch"`). It is never instruction text, a variable or an engine key:
  an undeclared name or a name that starts with `_` is refused before any model call.
- The run is the executable's own `run` under one run context: the model, the registry (so a workflow
  step finds its targets) and the budget `--max-seconds N` (default 900, read between steps, so a step
  in flight finishes first). A three-strategy workflow took 260 to 330 s on a 9b that nothing else was
  using; the same workflow took 881 s on a 27b in one run and was stopped at 900 s after two of its three
  steps in another, so raise `--max-seconds` for a workflow of several strategies on a 27b. A run that
  spends the budget ends `aborted` with the reason `budget_spent` (exit 1), and a prompt over the
  30000 character cap of core ends it `failed` with `prompt_too_large`.
- Output: the status line (`id (kind): status (reason) in N s with MODEL`), then one `key: value` line
  per declared output and the answer. With `--json` stdout is exactly one JSON object (`id`, `kind`,
  `model`, `seconds`, then `status`, `reason`, `outputs`, `answer`, `detail`, `identity`, `handle`) and
  the same prose goes to stderr. Text from the model is control-stripped in the prose.

Exit codes: 0 only when the run ended `ok` (which says the run reached its end, not that the answer
is right); 1 for any other status (`failed`, `aborted`), an unknown id, a refused input, a model that
is not named or a library that cannot be read; 2 for a usage error (no `ID`, `--list` without
`--library`, a malformed or repeated `--input`); Ctrl-C is as in the common rules.

## fsm-llm-eval

Entry point: `fsm_llm.eval.__main__:run`.

Two commands. `examples` runs the repository examples and scores each 0 to 4; `run` plays
scripted conversations against an FSM, N trials each, and reports pass rates with Wilson
confidence intervals. Both need a model and write their results under `evaluation/`. Settings
precedence is defaults, then the dataset `config`, then `--config FILE`, then flags. With one
model server slot use `--workers 1`.

```bash
fsm-llm-eval examples [--category C] [--fail-under PCT] [--env-file PATH]
fsm-llm-eval run <dataset.json|.jsonl> [--trials N] [--env-file PATH]
```

Exit codes differ from the common rule: a usage error exits 1, and exit 2 means the score fell
below `--fail-under PCT`.

## fsm-llm-okf

Entry point: `fsm_llm.okf.cli:main_cli`.

Works with Open Knowledge Format bundles. Calls no model.

```bash
fsm-llm-okf <validate|list|show|search|export> ...
```

`validate` checks a bundle (`--strict`), `list` lists its concepts, `show` prints one concept,
`search` searches titles, tags and bodies, and `export` writes a semantic-memory JSON file as a
bundle. Every command except `export` takes `--max-seconds`.

## fsm-llm-skills

Entry point: `fsm_llm.skills.cli:main_cli`.

Reads Agent Skills folders (`SKILL.md`). It is read-only and runs nothing from a skill. Calls
no model.

```bash
fsm-llm-skills <validate|list|show> PATH...
```

`validate --strict` is the strict check; `show NAME PATH...` prints a skill body, or one bundled
file with `--file RELPATH`.

## python -m fsm_llm.reasoning

Entry point: `fsm_llm.reasoning.__main__` (run as a module: the reasoning CLI has no console
script).

Solves a problem with one of the reasoning strategies and prints the answer with a trace. Needs
a model.

```bash
python -m fsm_llm.reasoning "problem" [--type T] [--executables DIR] [--model M] [--env-file PATH]
```

`--executables DIR` adds the strategy documents (`*.json`) of a directory to the nine built-in
strategies. It is read first: `--type` takes the name of any eligible strategy of that registry
(a name, never an alias) and anything else is a usage error (exit 2); `--list-types` prints the
same registry; the classifier can choose them too. A file that cannot be read, or whose id is a
built-in one (it never replaces it), is one `warning:` line on stderr and is skipped, and a
directory that does not exist is an `error:` line and exit 1. A document that is not an eligible
strategy (not `deprecated`, a name that is an ASCII identifier, contract inputs within the four
problem keys) is skipped as well; run with `--verbose` to see why. Ctrl-C ends the run with the
interrupt exit code of the common rules above and closes the engine.

Other options: `--context JSON`, `--output text|json|detailed`, `--save FILE`, `--verbose`,
`--quiet`, `--list-types` and `--version`.

## python -m fsm_llm.synthesis

Entry point: `fsm_llm.synthesis.__main__` (run as a module: there is no console script).

Asks a model to compile a goal into an FSM, judges it with the synthesis gates (G1 to G6a: load,
structure, data flow, liveness, policy, dead edges), and prints one JSON object. Needs a model.

```bash
python -m fsm_llm.synthesis --goal "ask for a full name and an email, then confirm both" \
    --return-key full_name --return-key email [--input KEY] [--model M] [--env-file PATH] \
    [--library DIR] [--save-fsm NAME --fsm-library DIR [--overwrite]]
```

`--return-key` (repeat it) names the context keys the procedure must hand back, `--input` the keys
the caller provides. `--library DIR` is the synthesis library (digest-named files, see
[Runtime FSM Synthesis](synthesis.md)): a goal that matches a stored, re-verified procedure is
served from it with no model call, and a new compile is stored there as `verified`. Without it
nothing is stored.

The JSON object holds `status`, `digest`, `lifecycle`, `label`, `source` (`compiled` or
`library`), `rounds` (the failure codes of each repair round), `seconds`, `usage`,
`gates_passed`, `definition`, `check`, `saved` and `refused`. `definition` is the plain FSM: the
abort path the synthesizer injects is stripped, and `check` is what `check_fsm` says about that
form (errors and warnings). The `label` is `verified, not approved, not proven correct`: the
gates found no defect they know how to look for, a person approved nothing (this CLI never
approves, so a compile that needs approval fails closed), and a `verified` procedure can still be
wrong. A model that writes `{"!": [a, b]}` for "a is not b" is caught by the gates and shows as
the round code `negation-operands`.

`--save-fsm NAME --fsm-library DIR` also writes the plain FSM to the FSM library that
`fsm-llm --library DIR --name NAME` reads. It saves only a plain FSM: the abort path strips off
exactly, every state is a conversation state, and `check_fsm` finds no error (warnings are saved
and returned in `saved.warnings`). A refusal prints the report with `refused` set, one stderr line
and exit 1; an existing name is refused before the model is called unless `--overwrite` is given.

Exit codes: 0 ok; 1 a compile that never passed its gates (one stderr line with the failure codes,
never provider text, and the JSON with `status` `failed`), a refusal, a missing model or an
unreadable library; 2 a usage error (a missing `--goal` or `--return-key`, one of `--save-fsm` and
`--fsm-library` without the other).

## Build, save and run an FSM with a local model

This path needs only a local model server such as ollama, no cloud account and no hand-written
JSON. The model name is yours to choose (`ollama list` shows what is installed); the commands
below use `NAME` for it.

```bash
export LLM_MODEL=ollama_chat/NAME

# 1. Build one FSM from a request and save it (stdout is one JSON object, prose is on stderr)
fsm-llm-meta --request "a bot that books a doctor visit: ask the patient's name, the day and the reason, then confirm" \
    --type fsm --json --library ./library --name visit > build.json

# 2. List the library, then talk to the saved FSM
fsm-llm --library ./library --list
fsm-llm --library ./library --name visit

# 3. Or use the dashboard: build in the Builder, Save to library, launch from the FSM tab
fsm-llm-monitor --library ./library
```

If the build is refused (exit 1), `validation_errors` in `build.json` and the stderr lines name
what was wrong. A library name is lowercase letters, digits, `-` and `_` (spaces become `-`).

What to expect, stated as measured and not as a guarantee. The builder asks the model for
per-state extraction and reply instructions, the keys each state collects and a gate on each
edge that should wait for data, compiles the gates itself from a closed form, and runs the real
checks on the result. A fault the checks name goes back to the model for up to two repair
rounds. In live runs on a local ollama server (bonsai-2 9b and 27b, three fixed tasks of a pizza
order, a support ticket and an appointment, each scripted with the same user turns) every build
was valid, saved, listed and run, a first "Hi" left the collected data empty, and every later
turn stored what the user said (9 of 9 runs in each 9b command-line arm, 6 of 6 in the 9b
dashboard arm, 3 of 3 in each 27b arm). That is a partial measure: it leaves out the end of the
conversation. Passing the whole script means all of that and a conversation that ends inside the
script:

| Arm | Whole script passed |
| --- | --- |
| The unchecked build this replaces | 0 of 9 |
| 9b, command line, no repair round | 6 of 9 (pizza 0 of 3, ticket 3 of 3, appointment 3 of 3) |
| 9b, command line, two repair rounds | 6 of 9 (the same split) |
| 9b, dashboard (two repair rounds) | 4 of 6 (pizza 0 of 2) |
| 27b, command line and dashboard | 3 of 3 each |

The 9b pizza order failed in every arm above. After the last fix (a check for a state that waits
for a key already collected when it is entered, with one repair line that says to delete the
state) the pizza passed the whole script in 3 of 3 runs on the command line and in 3 of 3 runs on
the dashboard, and a ticket and an appointment passed on the command line (1 of 1 each). The 27b
model needed no repair round in its six builds. Read these with care. The server is nearly
deterministic, so the replicates of a task gave the same state graph: every arm holds three
distinct builds (one per task), seen three times on the 9b command line, twice on the 9b
dashboard and once for 27b, and each group of three pizza passes is one build seen three times.
The repair line was written and measured on that pizza, and the ticket and the appointment never
had that finding, so nothing measured shows that it helps a different FSM. No confidence interval
is claimed.

Limits you will meet:

- A workflow or agent build is a checked document: `fsm-llm-meta --library DIR` and the monitor's
  Save to library keep it under `DIR/executables`, `fsm-llm-run --library DIR` runs it, and the
  monitor's Launch dialog (Library list) launches it. Only an FSM is chatted with by name
  (`fsm-llm --library DIR --name NAME`).
- An FSM with a `call` state cannot be launched from the monitor (a call hands the chat to the
  child and the next messages drive it; run the target with `fsm-llm-run` or as a workflow step),
  and one with a `synthesize` state launches only when the monitor was started with
  `--library DIR` (its procedures are compiled and stored under `DIR/synthesis`, with no reviewer).
  A built FSM has neither.
- A built FSM carries the extraction text of a state as one `field_extractions` entry per key the
  state collects (the keys it declares, or for a state that declares none the keys its edges are
  gated on), each ending with "Only if the user states it in this message; otherwise leave it
  unset.", and no state-level `extraction_instructions`. That removes the engine's additive bulk
  call, which used to add keys no state declares (`pizza_size` beside `size`, `symptoms`): in 15 of
  15 earlier 9b builds a key no state declares was in the data, and in 12 of 15 one value was
  stored twice; in 12 of 12 builds of the final tree neither happened (3 of 18 before the gate-key
  rule). The cost: the bulk call was also a second chance for a key the per-key call missed, and
  on a 9b the reason of an appointment was empty after the last turn in 2 of 20 runs of the new
  shape against 0 of 10 of the old shape (one document, no significance claimed). An FSM you write
  by hand keeps the bulk call.
- A closing reply no longer ends in a question by default. The Pass 2 guidelines of every
  conversational reply used to say "Ask follow-up questions if more information is needed", so a
  closing state (a state with no transitions) had no reply that was exempt: on a 9b the
  appointment closing reply ended in a question in 10 of 10 runs and said goodbye in 0 of 10. For
  a state with no transitions the engine now writes "This is the last reply: the conversation ends
  after it and the user cannot answer. Confirm what was done and say goodbye. Do not ask a question
  and do not offer more help, unless the <response_instructions> tell you to." in its place (the
  prompt of every other state is unchanged byte for byte): 2 of 10 runs end in a question and 8 of
  10 say goodbye. The wording matters: a bare "ask no question" moved it only to 9 of 10, and the
  same line with the purpose line dropped to 8 of 10. A closing state whose instruction tells the
  model to ask (three shipped files do) still asks. It is a model setting, not a guarantee: a 9b
  still asked in 2 of 10 runs and wrote an invented time ("at 10 AM") in one of them.
- A saved FSM keeps the check's warnings; the library refuses only what the loader or the
  validator calls an error. `fsm-llm-validate` runs the loader and the validator only and does
  not show the build check's findings (a state that passes on the first message, a state that
  says nothing, an edge that never fires). The dashboard's Validate lists them as warnings, and
  `fsm-llm-meta --json` has them in `validation_warnings`. The Validate verdict itself, valid or
  invalid, is the one of `fsm-llm-validate` and the one of the library list.
- The first call to a model that is not loaded can take longer than the monitor's 120 second
  bound; the answer is a plain 504 that says to wait and retry.
- The dashboard was checked with script probes and HTTP calls, not in a browser.

## Next steps

- The [Quick Start](quickstart.md) runs `fsm-llm` on a first definition.
- The [API Reference](api_reference.md) covers the same tools from Python.
- [Evaluation](evaluate.md) describes the scorer behind `fsm-llm-eval`.
