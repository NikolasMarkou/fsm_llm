# Command line

> Covers FSM-LLM v0.16.0

The distribution installs one console script per tool, all prefixed `fsm-llm`, and the reasoning
engine has one more entry that is run as a module. Each section gives the entry point (the
`module:function` of `[project.scripts]` in `pyproject.toml`), what it is for and its usage.
`--help` on any of them prints every option.

## Common rules

**Model.** The model is never built in. The CLIs that call one (`fsm-llm`, `fsm-llm-eval`,
`fsm-llm-meta`, `fsm-llm-run`, `python -m fsm_llm.reasoning`) take `--model`
(`-m` on `fsm-llm` and the module CLIs), then the process environment variable `LLM_MODEL`, then the file named by
`--env-file`. With none of the three they exit 1 with one message on stderr
(`ModelNotConfiguredError`), `fsm-llm-eval` included. `fsm-llm-monitor` starts without a model
and answers a launch request that names none, with no `LLM_MODEL`, with HTTP 400. A machine
that wants a default keeps `LLM_MODEL` in its own `.env` (gitignored; `make monitor` and
`make eval-examples` pass `--env-file .env`), never in code.

**`--env-file PATH`.** Importing `fsm_llm` reads no `.env` file. The six model CLIs
(`fsm-llm`, `fsm-llm-eval`, `fsm-llm-meta`, `fsm-llm-run`, `fsm-llm-monitor`, `python -m fsm_llm.reasoning`)
take one flag, `--env-file PATH`, that loads the file into the environment first. A variable the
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
`DIR/fsms/<name>.json` that `fsm-llm-meta --library` and `fsm-llm-monitor --library` also use:

```bash
fsm-llm --library DIR --list             # one JSON array on stdout, no model needed
fsm-llm --library DIR --name NAME        # run that FSM (or --mode validate|visualize)
```

`--list` prints `[{name, states, valid, mtime, description}]` sorted by name; `valid` means the
file loads and passes the validator. A name that is not in the library, a file that does not
load, or `--list` or `--name` without `--library` is one `Error:` line on stderr and exit 1. A
usage error (exit 2): `--library` with neither `--list` nor `--name`, `--list` together with
`--name`, and `--fsm` together with either.

**Call states.** An FSM with a `call` state runs when the command is told where the targets are:
`--executables DIR` (the executable documents of DIR, beside the built-ins) or `--library DIR --name
NAME` (`DIR/executables`):

```bash
fsm-llm --fsm host.json --executables ./executables
```

The child of a call runs by itself and the caller answers in the same turn. A child that stops for
you (a state it cannot leave without your answer) says so and takes your next messages until it
ends; finding that out costs the child a few model calls, because the engine decides it by three
steps that changed nothing. With neither flag the FSM is refused in one `Error:` line.

**Roles.** `fsm-llm` has no role catalog. An FSM whose roles carry only `persona`, `instructions` or
`context_scope` runs as it is. A role that names a connection (`model`) is refused with one `Error:`
line (exit 1, no traceback) that names the role, the state and the connection and says to run it
from Python with `API(roles=RoleCatalog(...))`; a `synthesize` state, and a `call` state with
neither `--executables` nor `--library`, is refused with its own text even when the state wears a
role.

## fsm-llm-validate

Entry point: `fsm_llm.core.verify.cli:main_cli`.

Validates an FSM definition file, or an [executable](executables.md) document: the command reads
the file and routes on its `schema` header (`fsm-llm/executable`), never on the extension. The
report is JSON on stdout and the exit code is 0 for a valid file and 1 otherwise. For an
executable the report is the whole load sequence at once, each line tagged by its step, and no
names are resolved. Only envelope 2.0 is read: a 1.x document (it has a `kind`, or a
`schema_version` of major 1) is one `[schema]` line that names `fsm-llm-validate --fsm <file>
--upgrade`, and exit 1,
and a preset needs its base, which the command does not look up: it checks the preset's envelope (schema, contract, input templates, requires) and says in one info line that its body, placeholders, names and data flow were not checked, because they come from the base. A document with the removed `workflow` body (`initial_step_id` and `steps`) is one `[schema]` line that names `--upgrade`. `--upgrade` validates first and then rewrites an FSM definition that declares
version 4.0 up to below the current one to the current version; the report is the one of the file
as it was handed in (its version warnings stay), not of the rewritten file; it exits 1 when the upgrade is
refused or fails. On an executable, `--upgrade` converts a 1.x document to envelope 2.0, and a `workflow` document whose steps each run one executable to a graph of `call` states (a byte order mark is read and not written back; a `run.agent_type` that differs from the id is dropped with a warning; checked before the
file is replaced, left as it was on any refusal; the report is that of the converted document, or the
converter's refusals) and does nothing to a 2.0 one. It converts one file per call, so a library is
converted file by file; `fsm-llm-run --list --library DIR` prints the path of each 1.x file it finds
([Executables](executables.md#format-1x)).
A definition with a `roles` table or a state `role` gets the loader's role rules: an unknown role, a role
on a state kind that takes none and a field the kind does not take are errors, as they are for the loader,
and a role in a file that declares a version below 4.4 adds the version warning. The command has no role
catalog, so the catalog findings (`role-connection-unknown` and the others) come only from
`check_fsm(catalog=)`, the monitor's validate route with `--roles` and the builders.
Calls no model.

```bash
fsm-llm-validate --fsm <path.json> [--upgrade]
```

`--upgrade` validates the file first and reports that result, then rewrites a file that declares a version from 4.0 up to below the default: each state's `completion` field becomes `llm` (the 5.0 name; a state holding both is refused), the version is stamped, the result must load as an FSM definition, and the file is replaced atomically. A file that declares 4.x and still holds `completion` also loads without `--upgrade` (the reader renames the key), with a warning that `State.llm` needs 5.0; a 5.0 file with `completion` is refused.

## fsm-llm-visualize

Entry point: `fsm_llm.core.visualize.cli:main_cli`.

Draws an FSM definition as an ASCII, Mermaid or DOT diagram. `--style` applies to ASCII only.
A state that wears a role is marked `[role: NAME]` in every format (after the state id in ASCII, a
second label line in DOT, a description in Mermaid); a state with no role adds nothing, so a role-free
diagram is unchanged. Calls no model.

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
                [--executables DIR] [--library DIR] [--tools DIR] [--event-log DIR] [--okf DIR] [--skills DIR] [--roles FILE]
```

`--event-log DIR` opens an event log read only (what `fsm-llm-run --event-log DIR` writes, or an
`API(event_log=DIR)`). The Logs page then shows two panels: **Runs** (each run of the log with its
status, what it waits for, the runs it spawned, the notices sent and delivered by name, the names of
its team members and of its memory keys) and **Event log** (the events of one log). Neither shows a
prompt, a reply, a notice payload or a memory value, and neither writes anything: notify and resume
a run with `fsm-llm-run`. `GET /api/runs` answers 404 `no event log` without the flag.

`--library DIR` serves the library (`DIR/fsms/<name>.json` and `DIR/executables/<name>.json`, the
one `fsm-llm --library`, `fsm-llm-meta --library` and `fsm-llm-run --library` use): the dashboard can
save a built FSM, workflow or agent to it, list it, validate it and launch an FSM or an agent by name,
and the routes are in the [monitor README](https://github.com/NikolasMarkou/fsm_llm/blob/main/src/fsm_llm/monitor/README.md). A library agent is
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

`--tools DIR` offers the tools of the Python files in DIR (a `PYTHON_TOOLS` list or `@tool`
functions in each file) to the steps of the Builder's **Steps** mode, with `--library DIR` (the
Steps routes answer 404 `library not configured` without it). **The files are EXECUTED at startup,
before the server listens: name only a folder you trust.** A file that does not load is one
`warning:` line on stderr and is skipped; a DIR that does not exist, or is a file, is an `error:` line
and exit 1. Without the flag a step that takes tools is refused by name. A tool that needs approval is
listed and never runs, because the monitor has no approver.

The Steps mode composes a linear pipeline of agent steps with no model call: each card names a step,
an agent from a closed list the server serves, a task text and, for an agent that takes tools, tool
names of the folder. Save writes an ordinary library FSM of silent `call` states (`fsms/<name>.json`)
and one agent preset (`executables/<name>-<step>.json`) per tool step; Open reads it back into the
cards and refuses a file the Steps compiler did not write. Run starts the pipeline in a background
thread and answers at once; the page polls each step's status and answer, and finds the run again
after you leave the page, in the same browser tab. The security rule: the tool source is only
`--tools`; a model reaches an operator tool only inside the agent that Run builds for one step of a
saved Steps pipeline; `POST /api/library` cannot write a tool preset (nor can the chat Builder or
`fsm-llm-meta`); the generic launch refuses a tool step and a `call` target that does not resolve,
naming it; a flagged tool is refused at Save and at Run. The agent "decompose and reason" is an
`orchestrator` whose workers are `reasoning_react` agents on the run's one model interface.

Each run is bounded, and every bound is named: seconds per step (the clock of each step's agent;
default 1800, at most 7200), max tokens (the reply limit of the run's one model interface; default
4000, at most 100000), 10 iterations per agent step, at most 2000 engine steps
(`PIPELINE_MAX_STEPS` in `monitor/constants.py`, a source constant), and a wall clock of seconds per
step times the number of steps plus 120 seconds, past which the run ends `stopped`. The dwell rule is
off. Raise the first two from the Run panel or the `seconds` and `max_tokens` request fields; the
other bounds are source constants. Cancel is read between steps: the run ends `cancelled` before its
next step, but a model call, a tool call or an orchestrator round in flight finishes, and a tool with
no timeout of its own can hold its step until the per-step clock ends it. It does not ask approval for
a flagged tool, does not stream, does not resume a run after a monitor restart, takes no human input
between steps, cannot cancel in the middle of a step and shows one row for a "decompose and reason"
step, not one per worker. Details are in the
[monitor README](https://github.com/NikolasMarkou/fsm_llm/blob/main/src/fsm_llm/monitor/README.md).

`--okf DIR` and `--skills DIR` open the Knowledge page (key `7`): the OKF bundles of DIR (each real
subfolder is one bundle) and the Agent Skills folders of DIR (each subfolder holding `SKILL.md` is one
skill), to view, check, edit and save one file at a time, and to create a bundle, a concept, a skill or
a skill file and delete one concept or one skill file. A save writes exactly the text in the editor and
carries the digest of the file it opened: if the file changed on disk meanwhile the save is refused
and the text is kept (no Overwrite). Nothing in a skill folder is run. A DIR that exists and is not a
directory is one stderr line and exit 1; a missing DIR starts, and the first create makes it. Without a
flag the routes of that format answer 404 `okf not configured` or `skills not configured`. The page
is described in the
[monitor README](https://github.com/NikolasMarkou/fsm_llm/blob/main/src/fsm_llm/monitor/README.md).

`--roles FILE` attaches a role catalog read from a JSON file (the format of
[The role file](agents_in_fsm.md#the-role-file)): a connection name to
`{model, temperature, max_tokens, api_base, api_key_env}`, the key named by an environment variable and
never written in the file; a tool entry becomes an inert stub and an approval must be `none` (the
monitor has no approver). The file is validated before the server starts: a file that cannot be read or
served is one stderr line (`--roles: role file: ...`, no content, no path) and exit 1. The key is read
when a connection is first used, not at start-up. With the catalog an FSM whose roles name those
connections launches and each role's state calls its own model; without it a role that names a
connection is refused at launch with the role, the connection and this flag (a role with only a
persona, instructions or a scope launches either way). `GET /api/capabilities` lists the connection
names under `roles`. The file is operator configuration, as trusted as the process environment: it names
which environment variable carries a key and which `http` or `https` host receives it, so never load a role
file from another party and pass `--roles` only a path you typed (details in
[The role file](agents_in_fsm.md#the-role-file)).
The Builder page is offered roles only through this catalog: with `--roles FILE` its FSM builds may
write roles whose `model` is one of the connection names (`fsm-llm-meta --role-catalog FILE` is the
command line twin); without it the Builder is roles-off and every prompt and build is what it was. A
request field never turns roles on.

Also `--info` and `--version`, which print and exit.

## fsm-llm-meta

Entry point: `fsm_llm.meta.cli:main_cli`.

A builder that produces an FSM, workflow or agent definition as a JSON artifact: a conversation
(say "build it" when ready) that ends at the first build, one build from a request with no terminal,
or a design chat that keeps changing the draft after the first build (`--chat`, `--edit NAME`,
`--resume NAME`; see [The design chat](#the-design-chat)). Needs a model, and
the model must be named (`--model`, `LLM_MODEL` or `--env-file`; there is no built-in one).

```bash
fsm-llm-meta [--model M] [--env-file PATH] [--output FILE] [--temperature T] [--max-turns N]
             [--executables DIR] [--allow-executable ID ...]
             [--request TEXT|-] [--type fsm|workflow|agent] [--json]
             [--library DIR --name NAME [--overwrite]] [--repair-rounds N] [--strict]
             [--allow-roles] [--role-catalog FILE]
fsm-llm-meta --chat [--type fsm|workflow|agent] [--library DIR [--overwrite]] [--model M] [--env-file PATH]
             [--allow-roles] [--role-catalog FILE]
fsm-llm-meta --edit NAME --library DIR [--type fsm|workflow|agent] [--overwrite] [--model M] [--env-file PATH]
fsm-llm-meta --resume NAME --library DIR [--overwrite] [--model M] [--env-file PATH]
```

- `--request TEXT` builds once from the text with no prompts (`-` reads the text from stdin).
  `--type` is the artifact type (`fsm` when it is not given: nothing guesses it from the request or
  switches it later; it needs `--request`).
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
  the real checks fault (default 2, 0 turns the repair off)..
- The warnings of the check are printed on stderr, one `warning:` line each; they do not fail the
  command unless `--strict` is given.
- `--allow-roles` lets an FSM build write [roles](agents_in_fsm.md) (a `persona`, `instructions` and a
  `context_scope.read_keys` for a phase, named by `state.role`): the schema, the prompt and the check
  gain them, at most 8 roles, and no connection is offered, so no role names a model. With this flag
  alone there is no host catalog, so a role of an FSM you open or save that names a connection is not
  judged against one (the check and the save treat it as they do without the flag). `--role-catalog
  FILE` reads the data-only role file of [`fsm-llm-monitor --roles`](#fsm-llm-monitor) and implies
  `--allow-roles`: only its names are used, a role's `model` is then one of its connection names
  (an enum in the schema; a model id, URL or key of the file never reaches a prompt), and the check
  judges the roles against those names. The facts come from these two flags only, never from a reply.
  An unreadable or invalid file is one stderr line (`--role-catalog: role file: ...`, the class of the
  problem, never the content or the path) and exit 1 before any model call. Without both flags every
  prompt, schema and output is what it was. They apply to an FSM build and have no effect on a
  workflow or agent.
- `--strict` makes any warning of the build (the check's or the verifier's, the same lines as
  `validation_warnings`, the role warnings `unused-role`, `role-side-effect-unapproved` and
  `role-taint` included) a failed run: exit 1, nothing is saved to `--output` or `--library`, the
  warnings show in `--json` (`strict: {enabled: true, failed: true}`) and the artifact is still
  printed. An invalid build is still the invalid-build message. With `--request` the command makes one
  build and ends, so to change that build run it again with a changed `--request`; to keep changing a
  build, open [the design chat](#the-design-chat) (`--chat`, `--edit NAME`), which does not take
  `--strict`. The monitor's Builder is the same chat in a
  page.
- A workflow or agent build is an [executable](executables.md) document, and the verdict is the
  executable check (`check_executable`: the load sequence V1 to V7 at origin `model` and the
  data-flow rule), repaired by the model like an FSM. The model writes a compact spec and the
  program writes the document: a workflow is `steps` of `{id, run, reads}` (`run` is one id of the
  allow-list, `reads` lists what the step needs: `input` and/or earlier step ids, and a step id is an
  identifier, not text: 1 to 64 letters, digits, `-` or `_`, lower-cased with spaces turned to `-`,
  anything else is refused and repaired; a step that reads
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
  What a step does with what it reads is its executable's, and the limits that follow are in
  [Limits you will meet](#limits-you-will-meet).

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
`--executables DIR/executables --library DIR`.

### The design chat

`--chat`, `--edit NAME` and `--resume NAME` open a chat that does not end at the first build. It is
the same builder, with a list of versions, a checker and a way to run the draft kept beside it.

```bash
fsm-llm-meta --chat --library ./library                    # build a new draft, then keep changing it
fsm-llm-meta --edit visit --library ./library              # open a saved artifact as version 1
fsm-llm-meta --resume visit --library ./library            # reopen a design session kept with /save-session
```

The one rule: before the first build, a line is a turn of the requirements chat (say "build it" when
ready). After the first accepted build, every plain line is ONE change request to the current draft,
and nothing guesses what a line means. Everything that is not a change starts with `/` and is a command.
A chat that is not a terminal (a pipe or a script) echoes each line after the prompt, so a transcript
reads like a session.

Flags:

- `--chat` starts a new draft; `--type` is the artifact type of the session (`fsm` when not given).
- `--edit NAME` (needs `--library`) opens the saved FSM, workflow or agent `NAME` as version 1 with no
  model call. `--type` says which folder to read when the name exists in both. A missing name, a name
  the library refuses or a file it cannot read is one stderr line and exit 1, before the prompt and
  before any model call.
- `--resume NAME` (needs `--library`, and no `--type`) reopens the design session `NAME` that
  `/save-session` kept (see [Keeping a session](#keeping-a-session)). It cannot be combined with `--edit`.
- `--library DIR` is what `/save`, `/load`, `/list`, `/save-session`, `/sessions` and `/resume` use.
  `--overwrite` lets `/save NAME` replace any existing `NAME` (see [Saving](#saving)).
- The design chat does not take `--request`, `--json`, `--output`, `--strict` or `--name` (a usage
  error, exit 2): the one-shot modes above are unchanged.
- It needs a model, named as for every model command, and a missing one is exit 1 before the first
  prompt. The chat exits 0 after `/quit`, Ctrl-D or the end of the input, and with the Ctrl-C code of the common rules after Ctrl-C (which ends the chat).

#### Commands

`/help` prints this list. A command that cannot do what it was asked (nothing to undo, no such
version, no draft yet) says why in one plain line and changes nothing.

| Command | What it does | Model call |
| --- | --- | --- |
| `/show` | Draws the draft: an FSM as its states and edges, a workflow as its steps, an agent as its task text and options. | no |
| `/diff [A B]` | What changed between two versions (default: the version before the current one and the current one). It lists the states, edges, steps or options added, removed or changed. For an FSM it compares every top-level key but `states` and `initial_state` (a new `handler_only_keys` shows), and it ignores a spacing-only difference of a condition text and the `id` of a workflow or an agent. | no |
| `/check` | The checker's verdict on the draft: errors, warnings and info, each with its fix wording. | no |
| `/suggest` | The checker's findings as numbered suggestions. One is made after every new version too. | no |
| `/fix N [N...]` or `/fix all` | Sends the chosen suggestions to the builder as ONE change whose text code composes from the findings, then states the checker's result again. | one |
| `/undo`, `/redo`, `/goto N` | Move through the versions (at most 20 are kept, the oldest drop first). Undo and redo make no model call and survive a restart when the session is kept. | no |
| `/versions` | Lists the versions with the current one marked: the number, where it came from (`build`, `refine`, `fix`, `idea`, `load`, `adopt`), the change, valid or not. | no |
| `/try MSG \| MSG ...` | Runs the draft. An FSM runs in process against the messages you give (at most 12 of 2000 characters, 120 seconds). A workflow or agent runs as `/try KEY=VALUE \| KEY=VALUE` in a child process of `fsm-llm-run` (240 seconds), against a temporary copy of the library: your library is read, never written. A draft with check errors is not run. The report shows the status, the states visited, the last reply and the data. | one session |
| `/fixrun` | One change that fixes what the last `/try` showed (a run that ended failed, error or timeout). The run text reaches the model only this way, as capped, defanged data. A run that ended on the try's own time bound (`timeout`, or `failed` with `budget_spent`) is refused with no model call, because a bound says nothing about a defect of the draft. | one |
| `/load NAME [KIND]` | Opens a saved artifact as version 1 and replaces the draft. | no |
| `/list` | The saved FSMs, workflows and agents: kind, valid or not, editable or read-only. | no |
| `/save [NAME]`, `/save! [NAME]` | Writes the draft to the library (see [Saving](#saving)). `/save!` saves a draft that still has check errors. | no |
| `/save-session [NAME]` | Keeps the session in the library (see [Keeping a session](#keeping-a-session)). | no |
| `/sessions` | The kept sessions: name, kind, number of versions, saved time (UTC). | no |
| `/resume NAME` | Reopens a kept session and replaces the draft. | no |
| `/quit` | Leaves. A draft that differs from the last one saved or loaded prints `Unsaved draft (version N): use /save NAME` on stderr; nothing is ever saved by leaving. | no |

How a change is made: an FSM change is the op lane (the model answers a closed list of operations,
`add_state`, `update_state`, `remove_state`, `add_transition`, `remove_transition`, `set_initial_state`;
ten with roles, see below), code applies them to a copy of the spec, and the real loader, validator and flow checks judge the result,
with up to two repair rounds); one refused operation voids the whole list, except one case: an
`add_transition` of an edge the draft already has (same source, same target, same condition) is skipped,
not counted as a change, and named in the reply under "Already in the draft, not added again" (a list that
holds only such edges answers "No change" and names them). Every other refusal still voids the list: an
unknown state, an edge to a state that does not exist, an operation outside the list; an edge with a
different condition for an existing pair is a new edge and is added. A repair round tells the model that nothing of its last list was kept and
asks for the whole corrected list. A new edge the model gave no
description gets the text `Go to <state>`. A workflow or agent change is the same lane over its own list of operations
(`set_info`, `set_steps` for a workflow, `set_agent` for an agent): each sets whole fields of the compact spec and
leaves the others as they were. A change that comes out equal to the draft says "no change" and adds no
version; a change that is refused, invalid, unreadable or met an outage leaves the draft as it was and
says why. The reply of a refused or invalid FSM change lists every refusal line the lane kept (at most
20, each cut at 300 characters), how many repair rounds ran and one next step (say the change again in
other words or in smaller parts; `/show` prints the draft); a read-only draft and an outage keep their
own short text. The last three changes you typed that were refused are remembered for the next change you type on the
same version, in your own words (never the refusal lines, a check finding or the model's note), so a
follow-up such as "yes, do that" still says what "that" is, also after a second refusal. They go into
that one prompt only: the change after it, accepted or giving no change, uses them up, and they are never
stored as a requirement of the new version. `/undo`, `/redo`, `/goto`, `/load`, `/resume` or a new draft
forgets them, they are kept in memory only (a `/resume` does not bring them back), and a change that
`/fix` or `/fixrun` composed neither reads nor changes them. A repair round that lists operations and
changes nothing (edges the draft already has, a state written again with the values it has, a change the assembly drops such as a trailing space or a repeated required key) does not end as "No change":
the change is reported as not applied, with the original refusal lines and the edges named beside them. The same holds
for the first reply of a change that follows a refused one: with words held, a list that changes nothing is reported as
not applied (the request was not done) and the held words stay (at most three), and with no words held, or with an empty
list, it stays "No change". An accepted change that still leaves a state moving on at every message (the repair rounds
did not clear a `redundant-gate`, or the change made a state that only narrates) says so after the version line, in
`Still open:` lines that name the state and its `/fix` number. The
model that writes the edit is told what an edge with no condition does (it is taken on the very next
message) and how to hold a state until the user asks to go on, with a key of its own gated by `exists` (to make an
existing open edge wait, the edit removes it with `remove_transition` first and adds it again with the
condition: a gated edge added beside the old one changes nothing, the order matters because `remove_transition` takes
every edge between the two states, so a list that removes a pair after adding an edge to it is refused, and the
checker's `redundant-gate` warning gives the model a repair round when an edit leaves both);
the checker's `narration-state` note
shows a state that moves on at once, as an `info` suggestion, and [A State the User Can
Discuss](fsm_design.md#a-state-the-user-can-discuss) gives the pattern. The model sees the first request and the last seven messages of the chat (the requirements chat before the
first build counts as messages; the words that only ask for the build, such as "build it", are not carried),
never the whole chat, so a long session does not grow the prompt. A draft that already has check errors
(a hand-written or older file) takes a change that adds none: an unrelated edit and a partial `/fix N` are
applied, the version stays flagged invalid in `/versions`, and `/save` still refuses it (see
[Saving](#saving)). A change that adds an error is judged as before, and a workflow or agent draft is not
covered by this (its change must give a valid document).

Roles in the design chat. `fsm-llm-meta --chat`, `--edit` and `--resume` take the same two flags as a
one-shot build (`--allow-roles`, `--role-catalog FILE`), and the Builder page the roles of the
monitor's `--roles FILE`; no message, reply or request field can turn them on. With them an FSM change
may use four more operations, `add_role`, `update_role`, `remove_role` and `set_state_role`, and
`add_state` takes a `role` (a role must exist before a state wears it; at most 8 roles; the role texts,
the `model` (one of the connection names) and the scope are judged by the same rule as a build). A saved
FSM that holds roles opens editable only with these facts (without them it opens read-only, as any
document with a field the builder cannot write), `/diff` names a changed role, `/show` lists the roles
after the diagram, `/save` judges the roles against the names (a connection the facts lack is refused
and nothing is written), and `/try` runs a role that has only a persona, instructions or a scope but
refuses one that names a connection, in plain words, because a try has no role catalog and runs with
the one model it was given. This is UNMEASURED: no live run of the role operations on a local model has
been made, so nothing here says how often a model writes them well.

A model call prints `(took N s)` after it when it took a second or more. When stdin is a terminal the
chat also prints, on stderr, `Working on it (a model call can take a minute)...` and one line each time
the stage of the call changes, for example `  ... Writing the change, 9 s in`. The stages are
collecting your requirements, building the draft, writing the change, repairing the draft (round k of n),
checking the draft and running the draft; a line holds these fixed words and two numbers, never text of the
model. A piped or scripted chat prints none of them.

#### Opening a saved artifact

`--edit NAME` and `/load NAME` read the saved FSM (`DIR/fsms/NAME.json`), workflow or agent
(`DIR/executables/NAME.json`) through the library readers. The document becomes version 1. It opens
editable only when the builder can write it again: the document is read back as the compact spec the
builder writes, compiled again by the real assembly, and the result must equal the document (what only
code writes, such as the version, the id and an agent's closing sentence, is not compared). Everything
else must be equal, so an edit can never change a saved document in a part nobody looked at.

A document that does not round trip opens read-only. The reason is one plain line naming the first
part that differs, for example: it sets a field the builder cannot write, it lacks a field the builder
always writes, a field is one value in the document and would be another after an edit, or the spec read
from it does not build. The cases are:

- hand-written gate logic outside the builder's closed condition grammar;
- a state of kind `call`, `synthesize` or `completion`;
- a field the builder never writes, or a condition field it cannot write;
- a workflow that requires callables, or a step input the builder does not write;
- an agent whose base pattern is not one the builder offers, or whose options are not a mapping;
- a document that is not an FSM with states, a workflow with steps or an agent preset;
- an edge with more than one gate, a dangling edge target, a state whose id differs from its key, or an initial state that is not a state;
- a document, or its spec text, over 16000 characters (a change would cut its tail);
- a file the reader cannot read at all (the line names the class of the failure).

A read-only draft still works with `/show`, `/diff`, `/check`, `/versions`, `/try` and a save under a
new name. A change, `/fix` and `/fixrun` are refused with the reason and no model call. The wording of
every document name in a reason is cut and defanged, because a saved file is untrusted text.

#### Saving

`/save` is the only command that writes the FSM, workflow or agent, and a session that never calls it
leaves the library as it found it. The name defaults to the one this session saved before, else the one
it loaded. An existing name is replaced only when this session loaded or created it (per folder and
name: `fsms/x` and `executables/x` are two files) or when `--overwrite` was given; any other existing
name is refused and the line says to pick another. A draft with check errors is not saved by `/save`
(the line gives the error count); `/save!` saves it anyway when the library accepts it, because the
library refuses only what the loader or the validator calls an error, and the reply says the draft still
has errors. Warnings never block. A built-in executable id is refused in any case.

An entry the session owns is replaced only while the file is still the one it loaded or last saved: the
session records a digest of each owned entry, and a `/save` of an entry somebody else changed meanwhile is
refused (the reply says to pick another name or `/load` it again). `--overwrite` replaces it anyway. The
monitor page saves through the same rules (the command `save`) and has no overwrite at all. `/save!` has a
limit: the library refuses what the loader or the validator calls an error, so a draft that does not even
load (a dangling edge, no reachable terminal state) cannot be saved whatever the flag says.

#### Keeping a session

`/save-session [NAME]` keeps the design session itself in `DIR/design/NAME.json`, a third folder beside
`fsms` and `executables`. The name defaults to the one already kept, else the loaded one. Nothing is
written to that folder before the command; after it, every change (a new version, undo, redo, goto, a
load, a save) is written again inside the reply that made it, and a failed write is one plain line added
to that reply while the change stands. An existing name is replaced only when this session created or
resumed it, or with `--overwrite`.

The file holds the versions (document, the builder's own spec text, the request lines, the change text,
where it came from, when), the position of undo and redo, the kind, the name the session loaded or last
saved the artifact under, and the library entries the session owned with a digest of each. It never holds
a model name or setting, a key, a check verdict or a try report. It is a strict, versioned format
(`fsm-llm/design-session`, version 1): a file with another tag or version, or any value the format does
not allow, is refused whole in one plain sentence. The artifact itself is still written only by `/save`.

The file holds the request lines in the user's own words, as typed: nothing can tell free text from a
secret, so a typed secret is stored as typed. The file is therefore created owner-only (mode 0600), the
other folders of the library follow the umask. Resume only files you or your team made: a request line of
a resumed file reaches the instruction position of an edit prompt, cleaned (cut, no marker spelling, no
control character or bracket) but still a person's text. What a hostile line can do stays bounded: the
model answers a closed list of operations, code applies them to a copy, the real checks judge the result,
you read the diff, and `/save` refuses a draft with errors. A stored file is opened without blocking
(a FIFO named like a library file is `invalid` at once) and read only when it is a regular file.

`--resume NAME` and `/resume NAME` read the file as data from disk: every text is cleaned again, the
request lines included, every version is judged again by the checker (no stored verdict is read), and
the history is replaced only after every version was rebuilt. A library entry the session owned is owned
again only when its file still has the recorded digest; a changed one is named in the reply and a later
`/save` of that name is refused like any name this session did not create. A stored spec of a version is
kept only when it compiles back to that version's document; one that does not match is dropped and the
next change decompiles the document instead. The loaded name and the last saved name come back only when
the library has no such entry (a save will create it) or an owned row of the file backs them; otherwise they
are dropped and the reply names them. `/sessions` and the Resume list show the newest 100 files, by
modified time. Resuming makes no model call.
Not restored: the last try report and the requirements chat that came
before the first build. A chat that never asked to be kept is not resumable. Two processes that resume
the same file both write it, and the last writer wins (a write is atomic, so no reader sees half a
file). Windows is not verified for these files.

#### Measured limits of the design chat

Stated as measured and nothing more. Every number below is from the 27b model
(`ollama_chat/bonsai-2:27b`) on one shared local server, one request at a time, one run per row, read
by hand. The 9b was not measured for the chat, by the owner's choice, so nothing here says how it
behaves. No rate is claimed beyond the counts given.

How the edit method was chosen. Before the chat was built, a probe on the 27b compared three ways to
change a saved FSM, one task per cell, eight FSM cells per arm (two artifacts, four changes each): a
rewrite from the compiled text, a rewrite from the decompiled spec, and a closed list of operations on
the decompiled spec. The first rewrite gave 0 of 8 good cells (it copies the code-written extraction
prefix into its own text and the compile doubles it), the second 4 of 8, and the operation list 7 of 8
(a control, a rewrite inside the session that built the draft, scored 3 of 8 by the code's predicates
and 8 of 8 faithful by hand reading, so the predicates under-score it);
the median model call was 16.6 seconds for the operation list against 31.7 for the rewrite from the
decompiled spec. For a workflow or agent, the rewrite from the compiled document was good in 3 of 4
cells and is what the chat uses. The server is nearly deterministic (eight repeats gave the same
documents), so these are counts of documents, not a rate and not a significance. In the operation list,
7 of 8 edge descriptions came back as the code text (`Go to <state>`), which is why a description is
required on a new edge and the code text is only the fallback.

Seconds on a warm 27b, one reading each (a cold model load took 87 seconds for the first FSM build):

| Action | Seconds |
| --- | --- |
| FSM build from a chat (collect, then "build it") | 8 to 15 each |
| FSM change | 3 to 12 |
| Workflow or agent build, then a change | 8 to 12 |
| `/try` of an FSM, 3 to 5 messages | 18 to 35 |
| `/fix all` on one finding | 3 to 4 |
| show, diff, check, undo, redo, versions, save, load, resume | under a second, no model call |

Limits you will meet:

- A workflow `/try` can hit its 240 second cap: a workflow of three reasoning-strategy steps ended
  `failed (budget_spent)` at 244 seconds, one run. The result is honest, but `/fixrun` would turn that
  into a change request about a budget, which no edit of the task fixes: do not use it for a cap. Run it
  with `fsm-llm-run --max-seconds` after `/save` instead.
- The first FSM the 27b built in one reading gated the greeting on the size existing, so a greeting
  with no size never moved on, and the checker called it valid. The chat lets you see it (`/try`, `/show`)
  and fix it (one change, 4 seconds). A check is not a proof of good behaviour.
- A small model can promise what nothing does: a 27b closing reply once said a confirmation email would
  be sent. Nothing here sends mail.
- After a hand-written or older file is opened, the first `/diff` of an unrelated change can show
  `extraction_instructions: removed ...` or `field_extractions: added` on a state, because the compile
  rewrites an older saved text. It is true (the text did change), not a fault of the change you asked for.
- An agent built on `plan_execute` carries three warnings of its base pattern (data flow and a liveness
  cycle of its own states). They are not offered as suggestions, because no edit of the task text can
  change them.
- `/try` of a workflow or agent needs a process start and a model load on top of the run, and a leftover
  child or temporary directory was seen after the runs read.
- Two chats that resume or save the same name write the same file, and the last one wins.
- The page was driven in headless Chromium at 1500 by 1000 pixels (and read at 800 pixels wide, where it
  stacks and does not overflow), one session at a time: opening a saved
  artifact, a change with its progress line, the tabs, a try, a kept session and
  its resume, a hostile file resumed. In the page, the Diagram scales a long chain to fit its pane (a
  wide one is about 65 percent, so its text is small), a try prints its transcript in the chat as well
  as in the Try tab (long for three scripts), and the monitor's content security policy blocks the web
  font request (existing, not this feature). The stage line of a start that carries a first message shows no
  stage, because no session id exists yet, and a workflow or agent change reads `Writing the change` for the
  5 seconds of its first call before `Building the draft`.
- Not verified: Windows (the process kill of a try, the design files), any model but the 27b, and a
  browser other than headless Chromium.

## fsm-llm-run

Entry point: `fsm_llm.run_cli:main_cli`.

Runs one executable by id: a built-in one (the agent patterns `react`, `plan_execute` and the
others, the three presets, the strategies `reasoning.analytical`, `reasoning.solve` and the rest) or
a document of a library, which is what `fsm-llm-meta --library` saves for a workflow or an agent.
Needs a model, named as in the common rules.

```bash
fsm-llm-run ID [--library DIR] [--input KEY=VALUE ...] [--json] [--model M] [--env-file PATH]
               [--max-seconds N] [--event-log DIR]
fsm-llm-run --list --library DIR
fsm-llm-run --event-log DIR --resume HANDLE [--message TEXT] [--library DIR]
fsm-llm-run --event-log DIR --notify HANDLE NOTICE [--payload JSON] [--correlation V] [--library DIR]
fsm-llm-run --event-log DIR --list-waiting [--library DIR]
fsm-llm-run --event-log DIR --expire [--library DIR]
```

- `--library DIR` adds the documents of `DIR/executables` to the built-ins (a library without that
  directory adds nothing and the directory is not created; a symlinked `executables` is refused). They
  are read as operator input, like `--executables DIR` of the other commands, and a file whose id is a
  built-in one is skipped with a warning on stderr, never replacing it. `ID` is matched exactly, else in
  any case. An FSM of `DIR/fsms` is not an executable: the command says so and names
  `fsm-llm --library DIR --name ID`, which chats with it.
- `--list` prints the library's `executables` as one JSON array of `{name, kind, valid, mtime,
  description}` (`valid` is "the registry loads it as a document": V1 to V7, so a hand-written `returns` naming an `_`-prefixed key or a label
  with a newline is `valid: false` here and is refused at a save; a file that does not parse is listed
  with `valid: false`). It needs no model and no `ID`, and a library that does not exist lists `[]`
  like `fsm-llm --library DIR --list`.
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
  30000 character cap of core ends it `failed` with `prompt_too_large`. A body that waits for a
  user message (three steps in a row that change nothing) ends `aborted` with `needs_user_input`
  (exit 1): without `--event-log` the command keeps nothing, so nothing resumes such a run.
- Output: the status line (`id (kind): status (reason) in N s with MODEL`), then one `key: value` line
  per declared output and the answer. With `--json` stdout is exactly one JSON object (`id`, `kind`,
  `model`, `seconds`, then `status`, `reason`, `outputs`, `answer`, `detail`, `identity`, `handle`) and
  the same prose goes to stderr. Text from the model is control-stripped in the prose.

Exit codes: 0 only when the run ended `ok` (which says the run reached its end, not that the answer
is right); 1 for any other status (`failed`, `aborted`), an unknown id (named before the model is asked
for, so it is reported with no model set), a refused input, a model that is not named or a library
that cannot be read (a run needs it to exist; `--list` does not); 2 for a usage error (no `ID`, `--list` without
`--library`, a malformed or repeated `--input`); Ctrl-C is as in the common rules.

### Runs that wait: `--event-log DIR`

With `--event-log DIR` the run is hosted by a `Runner` ([executables](executables.md)) over an event
log in `DIR`. A run that stops at a `wait` state or for a user message is no failure any more: it is
kept in the log and a later invocation, in another process, continues it. The log stores values
(prompts, replies, notice payloads), so keep `DIR` as private as a session directory. Only a first
run (`ID --event-log DIR`) creates `DIR`.

```bash
fsm-llm-run order_flow --library ./library --event-log ./runs
# order_flow (fsm): running (awaiting_notice) in 2.1 s with <model>
# handle: 0f6d2c0e-...
# waiting for: paid
fsm-llm-run --event-log ./runs --library ./library --list-waiting
fsm-llm-run --event-log ./runs --library ./library --notify 0f6d2c0e-... paid --payload '{"receipt": "R-1"}'
```

- A run that is still open prints `handle: H` and, for a wait, `waiting for: NAMES`. With `--json` the
  object is the one above with `status` `running`, the `reason` (`awaiting_notice`,
  `needs_user_input`, `awaiting_approval`), the `handle` and `waiting_for`, a list of notice names.
- `--resume HANDLE` gives the run one leg. `--message TEXT` is the user's message to it, for a run
  that waits for one. A run that waits for the approver of the program that started it is refused:
  this command has no approver.
- `--notify HANDLE NOTICE` gives the run one notice. `--payload` is one JSON value (text that is not
  JSON is a usage error). `--correlation V` is matched as text, or as an integer when the run waits
  for that integer. A wait that takes the notice continues the run in the same invocation; otherwise
  the notice is kept for a later wait and the report says `"detail": {"queued": NOTICE}`.
- `--list-waiting` prints the open runs as one JSON array of `{handle, id, reason, notices,
  correlation}`. It needs no model and gives no run a step.
- `--expire` ends the waits whose `timeout_seconds` has passed and continues those runs onto their
  `on_timeout` edge; nothing else watches a deadline, so run it from cron or by hand. `--json` prints
  `{"expired": [...]}`, one object per swept run.
- The executable of a run must be in the registry of the invocation: pass the same `--library DIR`. A
  run whose document is gone or changed is named on stderr and left open in the log.
- A run that spawns (`"spawn": true` on a `call` state) works here: the command waits, up to
  `--max-seconds`, for the spawned runs before it exits, and `--resume`, `--notify` and `--expire`
  continue open spawned runs of the log and deliver the `call_done` notices they owe. A run such a
  delivery wakes continues in that invocation too, under the command's own registry, which has no
  approver: a woken run that reaches a tool that needs approval takes its `on_failure` edge.

Exit codes with `--event-log`: 0 for `ok` and for `running` (read `status` to tell a finished run
from a waiting one), 1 for any other status, an unknown handle or a run that cannot be opened, 2 for
a usage error.

## fsm-llm-eval

Entry point: `fsm_llm.eval.__main__:run`.

Two commands. `examples` runs the repository examples and scores each 0 to 4; `run` plays
scripted conversations against an FSM, or runs an executable, N trials each, and reports pass
rates with Wilson confidence intervals. Both need a model and write their results under
`evaluation/`. Settings precedence is defaults, then the dataset `config`, then `--config FILE`,
then flags. With one model server slot use `--workers 1`.

A case of a `run` dataset names either an `fsm` (with `turns`) or an `executable`: a built-in id
(as `fsm-llm-run` takes it, matched exactly) or an envelope file ending in `.json`, relative to
the dataset file. Each trial is one `Executable.run` of it with the case's `inputs`, the run's
model and `max_seconds` (default 900) as its time budget, with no tools, approver or event log.
`expect` then takes `status` (`ok`, `failed`, `aborted`, ...), `context` and `context_keys` (read
from the run's outputs) and `responses_contain` (read from its answer); a run that does not end
`ok` fails the trial unless `status` is declared. `final_state`, `visited_states`, `ended` and
`turns` belong to conversations and are refused when the dataset is loaded.

```json
[{"id": "six_by_seven", "executable": "reasoning.simple_calculator",
  "inputs": {"problem_statement": "What is 6 times 7?"},
  "expect": {"status": "ok", "context": {"calculation_result": 42}}}]
```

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

Reads Agent Skills folders (`SKILL.md`). It only reads (the writer is the Python API
`fsm_llm.skills.editing`, which the Knowledge page of `fsm-llm-monitor --skills DIR` uses) and runs
nothing from a skill. Calls no model.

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

## Build, save and run FSMs, workflows and agents with a local model

This path needs only a local model server such as ollama: no cloud account, no hand-written JSON,
nothing leaves the machine. The model name is yours to choose (`ollama list` shows what is
installed); the commands below use `NAME` for it. One variable is all the configuration there is.

```bash
export LLM_MODEL=ollama_chat/NAME
```

### 1. Build and save

One command builds all three kinds. A model writes a compact spec, code turns it into the artifact,
the real checks judge it, the model repairs what they name (up to `--repair-rounds`, default 2), and
only a build that passes is saved. Stdout carries one JSON object with `--json`; prose is on stderr.

```bash
# An FSM (a chatbot), saved as ./library/fsms/visit.json
fsm-llm-meta --type fsm --json --library ./library --name visit \
    --request "a bot that books a doctor visit: ask the patient's name, the day and the reason, then confirm" > build.json

# A workflow (steps that run existing executables), saved as ./library/executables/complaint_flow.json
fsm-llm-meta --type workflow --library ./library --name complaint_flow \
    --request "take a customer complaint, summarise it, classify how urgent it is, then draft a short reply"

# An agent (a task template over the plan_execute pattern), saved as ./library/executables/notes_agent.json
fsm-llm-meta --type agent --library ./library --name notes_agent \
    --request "turn meeting notes into a short list of decisions and action items"
```

- `--overwrite` replaces a saved name (otherwise a taken name is refused before the first model call).
  `--strict` makes any warning of the check a failed run: exit 1, nothing saved.
- A workflow step can run only what its allow-list offers: the built-in strategies and agent patterns,
  plus the one-input documents of `--executables DIR`; `--allow-executable ID` narrows the list. To use
  your own documents as steps, put them in `DIR/executables` and build with
  `--executables DIR/executables --library DIR`, the directory `fsm-llm-run --library DIR` reads.
- A refused build exits 1 and `validation_errors` in the JSON and the stderr lines say what was wrong.
  A library name is lowercase letters, digits, `-` and `_` (spaces become `-`).

### 2. List and validate

```bash
fsm-llm --library ./library --list             # the FSMs: name, states, valid
fsm-llm-run --library ./library --list         # the workflows and agents: name, kind, valid
fsm-llm-validate --fsm ./library/executables/notes_agent.json
```

`fsm-llm-validate` runs the loader and the validator, and for an executable document the load
sequence of [Executables](executables.md): a preset whose base pattern is not loaded there is valid
with one info line that says what was checked (its envelope) and what was not (the body, placeholders, names and data flow that the base supplies). It does not show the findings of the build check (a state that
passes on the first message, a state that says nothing, an edge that never fires); the dashboard's
Validate and `fsm-llm-meta --json` (`validation_warnings`) do.

### 3. Run

```bash
fsm-llm --library ./library --name visit                       # chat with the FSM
fsm-llm-run complaint_flow --library ./library --max-seconds 1800 \
    --input text="My order 4417 arrived late and damaged. I want a refund or a replacement by Friday."
fsm-llm-run notes_agent --library ./library --input request="Ship beta on Friday. Postpone the redesign. Mia ships the beta."
```

`fsm-llm-run` has a 900 second budget by default and a workflow of several strategies on a 27b needs
more (`--max-seconds`; the measurements are under [`fsm-llm-run`](#fsm-llm-run)). It exits 0
only when the run ended `ok`, and `ok` says the run reached its end, not that the answer is right.
An FSM with a `call` or `synthesize` state is refused by `fsm-llm` with one `Error:` line: a `call`
hands the chat to the child and your next messages drive it (a strategy is built for a run loop), so
run the target with `fsm-llm-run`, or as a workflow step.

### 4. The dashboard

```bash
fsm-llm-monitor --library ./library
```

In the Builder, chat until the first build, then keep going: the page is the
[design chat](#the-design-chat) with a workspace beside the conversation (Draft, Diagram, Diff, Checks,
Try and Versions), command chips and the same typed `/commands`. Describe a change in the input to make
it (the type stays, the same repair loop runs, and a draft is replaced only by a result that passes), undo
and redo through the versions, run the draft in the Try tab (typed messages), and Save to library (an FSM, or a workflow or agent the build
marks `runnable`). Save to library goes through the session like `/save` does, so there is no Overwrite
box: a name the session opened or created is replaced (unless somebody changed that entry since), any
other saved name is refused with its name in the line, and a draft with check errors is refused with
a "Save anyway" button (a draft that does not even load cannot be saved whatever the button says). The
typed `/save [NAME]` and `/save! [NAME]` of the chat work on the page as well. Cancel stops the page
waiting; in a design session it keeps the session and its versions (the server cannot stop the model
call, which runs on until the provider answers, so a command sent meanwhile is refused as busy; before
the first version Cancel ends the session as before). A typed `/command` before the first build is
answered on the page (`/help`, or "There is no draft yet") and never sent to the model as a requirement.
Starting another session, opening a saved artifact or resuming frees the design session the page
leaves (a session you want to keep is kept with Save session, in the library). Open saved brings a saved artifact back for
editing, with the reason when it opens read-only, and Resume reopens a session kept with Keep as; the
library work is on a monitor started with `--library`. A send or a command while another runs is a
409 busy. The Launch dialog
lists the library: an FSM opens a conversation, an agent runs with the text you give as its task, a workflow
has no Launch button (run it with `fsm-llm-run`), and each row has Validate. A host FSM with a
`synthesize` state launches only under `--library` (its procedures are compiled and stored under
`DIR/synthesis`, with no reviewer); an FSM with a `call` state launches with `--library` or
`--executables` (its targets are resolved there, and it runs as under `fsm-llm` above) and is refused
with the reason without them. The routes
are in the [monitor README](https://github.com/NikolasMarkou/fsm_llm/blob/main/src/fsm_llm/monitor/README.md).

### What to expect

Stated as measured and not as a guarantee. Live runs on a local ollama server, two models (bonsai-2 9b and
27b), three fixed tasks per type, N=3 per task and arm, repair rounds 2, one run per distinct document and
one model job at a time. The server is nearly deterministic, so the three runs of a task gave the same
document: every arm holds three distinct documents (synthesis: two goals), each seen up to three times,
and no confidence interval is claimed. Every document and transcript was read.

The whole-script rule is per type. FSM: it was built, saved, listed and run, a first "Hi" left the data
empty, every information turn stored its text, and the conversation ended inside the script plus one
confirming "yes". Workflow and agent: built, saved, listed, validated, run or launched, the run ended
`ok` and the declared outputs (workflow) or an answer (agent) were present. Synthesis: the compile
passed the gates, was saved and validated, and the scripted conversation passed as an FSM does (the host
FSM arm: four turns through a `synthesize` state).

| Arm | 9b whole script | 27b whole script |
| --- | --- | --- |
| FSM, command line | 9 of 9 | 9 of 9 |
| FSM, dashboard | 9 of 9 | 9 of 9 |
| Workflow, command line | 9 of 9 | 9 of 9 |
| Agent, command line | 9 of 9 | 9 of 9 |
| Agent, dashboard | 9 of 9 | 9 of 9 |
| Synthesis, command line (2 goals) | 4 of 6 | 6 of 6 |
| Synthesis, host FSM in the dashboard (2 goals) | 4 of 6 | 6 of 6 |

The unchecked build this replaces passed 0 of 9 of the FSM script on the same tasks, so the check still
rejects the known-wrong build. Passing the stricter rule that the conversation ends inside the information
turns, without the confirming turn, is lower (3 of 9 per FSM arm): a pizza order and an appointment ask the
user to confirm, which is a reading of the task, and only the ticket ends on its own.

A whole-script pass is not a verdict on the answers. Reading every document of the final run
(38 documents: 11 FSMs, 8 workflows, 9 agents, 10 compiled FSMs of the command line):

| Type | Good | Usable with flaws | Wrong |
| --- | --- | --- | --- |
| FSM | 8 | 3 | 0 |
| Workflow | 3 | 2 | 3 |
| Agent | 8 | 1 | 0 |
| Compiled FSM | 3 | 7 | 0 |

Every wrong answer ended with the status `ok`. After a workflow step was given every source it reads
(the original request and the earlier results, joined as labelled parts of its one input), the same
workflow tasks on both models and both surfaces, plus a chain from an empty directory, gave 3 wrong
answers where the run before had 6 (one answer per distinct document and surface, a small sample).

### Limits you will meet

- A 9b workflow or agent is a checked document, not a good one. A creative strategy of a 9b
  invents another problem, and a workflow built from built-ins only can restate where it should write
  (`adapt` and `reasoning.*` decompose and analyse, they do not write prose): the new-user chain
  (summarise, classify, draft with built-ins) answered wrongly in every measured run. For a step that
  must write, add a one-state FSM document that does to `--executables DIR`; with such a pack a 27b
  draft step wrote the reply. The allow-list is the operator's lever. Telling the model what each
  target gives did not move it: a build prompt that labelled every built-in target with its output
  (strategies "analyses the input and gives findings", patterns "plans or answers a task") and said
  "pick a step whose output kind is a written reply when the task asks to write or draft" still chose
  `adapt` for the draft step in 5 of 5 builds of the same complaint request on a 9b, the same document
  as before the label (a busy shared server made those builds slow, so the count is a small, loosely
  timed sample). The label was not kept, and a built-in-only workflow still cannot be told to write.
- An agent is a prompt over the `plan_execute` pattern with no tools: `ok` means its plan ran to the end
  and answered, and a small model is flaky at it. The agent document names no model.
- Synthesis on a 9b: the branching goal (a different follow-up for high urgency) failed its gates in 2 of
  3 runs, a designed refusal with the failure codes, and the one compile that passed stored a duplicate
  key and kept asking about symptoms. `verified` means the gates found no defect they know how to look
  for, not that the FSM is correct; 7 of the 10 compiled FSMs read were usable with flaws (a silent last
  state that never reads the details back, a duplicate key).
- A built FSM carries the extraction text of a state as one `field_extractions` entry per key (and no
  state-level `extraction_instructions`), so the engine's additive bulk call does not add keys no state
  declares: in 15 of 15 earlier 9b builds such a key was in the data and in 12 of 15 one value was stored
  twice, against 0 of 18 on the final tree. The cost: the bulk call was also a second chance for a key the
  per-key call missed. An FSM you write by hand keeps the bulk call.
- A closing reply no longer ends in a question by default: a state with no transitions of the ROOT
  conversation is told this is the last reply (a pushed child, a `call` target or a synthesized
  procedure keeps the old follow-up line, because its parent goes on after it), to confirm what was done and say goodbye (a 9b appointment closing reply ended in a
  question in 10 of 10 runs before and 2 of 10 after; a closing state whose instruction tells the model
  to ask still asks). A 9b still repeats a key name of the build to the user in a confirm reply ("reply
  with 'confirmed'"), and a 27b closing reply once promised a confirmation email nothing sends.
- A saved FSM keeps the check's warnings; the library refuses only what the loader or the validator calls
  an error.
- The first call to a model that is not loaded can take longer than the monitor's 120 second bound (the
  answer is a plain 504 that says to wait and retry), and a cold 27b load can pass the model server's own
  limit.
- Not verified: the build, save and run path above was checked with script probes on a stand-in DOM and
  HTTP calls, not in a browser, and nothing was run on Windows or on any model but the two above. The
  design workspace of the Builder (the design chat in the page) was driven in headless Chromium on the 27b
  only, one session at a time; the browser readings are the ones under
  [Measured limits of the design chat](#measured-limits-of-the-design-chat).

## Next steps

- The [Quick Start](quickstart.md) runs `fsm-llm` on a first definition.
- [Evaluation](evaluate.md) describes the scorer behind `fsm-llm-eval`.
