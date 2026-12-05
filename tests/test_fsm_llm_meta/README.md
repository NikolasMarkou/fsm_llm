# test_fsm_llm_meta

Pytest suite for the meta-builder in the `fsm-llm` repository: the part of `fsm_llm.agents` that turns a conversation or a text spec into an FSM, workflow, or agent definition. It lives at `tests/test_fsm_llm_meta/`.

## What it is for

The meta-builder (`MetaBuilderAgent`, CLI `fsm-llm-meta`) helps a user build one of the artifact types: an FSM (finite state machine, a JSON conversation definition), a workflow, or an agent. It collects requirements, fills a builder object, validates it, and emits JSON. This suite checks that each piece behaves as expected: the builder classes, the tools an LLM uses to edit a builder, the prompt text, the config and result models, the output helpers, and the agent's turn-by-turn lifecycle. It also pins several past bug fixes so they do not come back.

## How it works

Most tests work on plain builder objects with no LLM at all. The meta-builder itself is an FSM run by the core engine (classify the artifact type, collect requirements, build), so tests that touch the LLM give the agent a scripted LLM interface (`ScriptedMetaLLM` in `conftest.py`, passed as `llm_interface=`) that answers the classifier, the build call and the replies from prepared lists, or make core's one LLM call (`fsm_llm.llm.providers.litellm.completion`) fail and check the agent's keyword and canned-text fallback.

```mermaid
flowchart LR
    conftest[conftest.py fixtures] --> builders[test_builders*.py]
    conftest --> tools[test_tools.py]
    builders --> B[FSMArtifactBuilder / WorkflowArtifactBuilder / AgentArtifactBuilder]
    tools --> T[create_*_tools registries]
    agent[test_agent.py, test_meta_conversation.py, test_integration.py] --> M[MetaBuilderAgent on the meta FSM]
    fsm[test_meta_fsm.py] --> F[build_meta_builder_fsm]
    out[test_meta_output.py, test_meta_cli.py] --> O[save_artifact, fsm-llm-meta]
    prompts[test_prompts.py] --> P[meta_prompts]
    defs[test_definitions.py] --> D[ArtifactType, BuildProgress, MetaBuilderConfig, MetaBuilderResult]
```

## Files

- `conftest.py` - fixtures: empty `FSMArtifactBuilder`, `WorkflowArtifactBuilder`, `AgentArtifactBuilder`, a `populated_fsm_builder` ("GreetingBot"), a `meta_config`, and `offline_llm`, which makes every LLM call fail at once; the scripted interface `ScriptedMetaLLM`; and an autouse `_offline_network` fixture that calls `block_network` from `tests/conftest.py`, so any IPv4/IPv6 connect (loopback too) raises `ConnectionRefusedError` (`TestOfflineNetworkGuard` in `test_agent.py` pins this).
- `test_meta_fsm.py` - the meta FSM: structure, gates, the build request and its schemas, a run through the core engine.
- `test_meta_conversation.py` - whole conversations by behaviour: each artifact kind, a type switch, a failed then fixed build, outages, `max_turns`, what the monitor reads, build reply parsing (core JSON ladder), a retryable failed start, a malformed build reply as a validation error, no session state beside the FSM, a reclassification keeping the type, `start` never building, the build prompt never doubled, keyword hints and negation.
- `test_agent.py` - `MetaBuilderAgent`: config, start/send lifecycle, type detection, build triggers (also with trailing punctuation), result building, output helpers, schema-echo rejection, provider-failure handling, the workflow `run` enum, runs through core.
- `test_builders.py` - core behavior of the builders: add, remove, update, transitions, `to_dict`, validation, summaries at each detail level.
- `test_builders_elaborate.py` - builder edge cases (the compiled workflow and agent documents), exception attributes and hierarchy, `MetaBuilderConfig` range checks, summary content.
- `test_builder_roles.py`, `test_builder_roles_build.py`, `test_builder_prompt_bytes.py` - roles in the builders (plan 32019baf): the safety core, roles on in a build, and the byte differential with roles off (golden written from a `git archive` of the parent by `builder_bytes_corpus.py`).
- `test_meta_cli_roles.py` - the `fsm-llm-meta` flags `--allow-roles` and `--role-catalog FILE` (plan 32019baf, step 30): parse, one-line refusal of a bad file, one-shot build on and off, `--strict` on a role warning.
- `test_tools.py` - tool registries from `create_fsm_tools`, `create_workflow_tools`, `create_agent_tools`, `create_builder_tools`, plus the newer classes: `TestToolReplyText` pins the exact reply text of every meta tool as a golden script run on a fresh builder (so later replies depend on earlier calls), and `TestToolWarningIsolation` runs 8 threads against one registry and checks each call's reply carries only its own warnings, and that warnings left by direct builder mutators do not leak into a later reply.
- `test_integration.py` - reachability errors, workflow transitions, tool registries mutating a builder, `final_context` on the result, type alias ordering.
- `test_definitions.py` - `ArtifactType`, `BuildProgress`, `MetaBuilderConfig`, `MetaBuilderResult`.
- `test_prompts.py` - welcome, review and collect-turn messages from `fsm_llm.agents.meta_prompts`.
- `test_meta_output.py` - `save_artifact`: an atomic write, a failed replace keeps the old file, an unserialisable artifact creates no directory.
- `test_meta_cli.py` - the `fsm-llm-meta` script run in process on an ASCII terminal: the artifact printed with escapes, a domain error as one stderr line and exit 1.
- `test_meta_executables.py` - workflow and agent builds as executable documents: the allow-lists and the `--executables` and `--allow-executable` flags, the compiled shape, the request that carries the allow-list, the real check as the judge, the repair loop and the labels.
- `test_refine.py` - `MetaBuilderAgent.refine` on a scripted model: the build prompt of a refine, the type fixed against the change text, the change as one defanged capped line, the repair loop and `max_turns` inside a refine, a failed refine leaving the build as it was, the spec kept with its artifact, workflow and agent refines, and the `--strict` report rule.
- `test_workflow_reads.py` - a built workflow step reads every source its `reads` list names, joined as labelled parts of its one input (`ExecutableStep.input_parts`); one source stays a plain `inputs` entry; a dangling or forward source is refused; a real run through the registry.
- `test_field_extractions.py` - the emitted shape of a built FSM: one `field_extractions` entry per key (the model's text, the fixed clause and the sentence that a message answering another question gives null, both added by code), no state-level `extraction_instructions` where the state has keys or gated edges, `update_state` re-deriving the entries, and a scripted engine run that makes no bulk call and mints no key no state declares.
- `test_live_build.py` - the live check of the FSM build path (and, path `exec`, of the workflow and agent builds) against a real local model (`real_llm`, skipped unless `FSM_LLM_LIVE_BUILD_MODEL` names a model; also a script with `--runs`, `--model`, `--repair-rounds`, `--paths cli,monitor,baseline,exec,exec-cli,exec-monitor,synth-cli,synth-monitor`, `--out`, `--summarize`): three fixed tasks built by `fsm-llm-meta` or through a `fsm-llm-monitor --library` subprocess, saved, listed, run with scripted turns and judged on the context values; the judging helpers run in the default suite with no model. The FSM table also counts the builds whose final data holds a public key no state declares and the builds that store one value under two keys (`invented_keys`, `duplicate_keys`; step 12 of plan 276ef57a). The step 19 arms (iteration 2) run a workflow or agent task through `fsm-llm-meta --library`, `fsm-llm-validate`, `fsm-llm-run --list` and `fsm-llm-run` (`exec-cli`) or through the builder, library, validate and launch routes of a monitor (`exec-monitor`), and a synthesis goal through `python -m fsm_llm.synthesis` then `fsm-llm` (`synth-cli`) or through a host FSM with a `synthesize` state on a monitor (`synth-monitor`); a run is made once per distinct document of an arm (a repeat copies it), a build over 100 s is UNVERIFIED and run once more, and the whole script of a conversation is the information turns plus one confirming turn (`pass with the confirmation turn`; `full pass` is the stricter rule of step 9). `--summarize` prints a table per arm family.
- `test_design_*.py`, `test_agent_adopt.py` - the design session of the meta-builder (`fsm_llm.agents.meta_design`): versions and undo, the diff, the checker and suggestions, the op lane, saved artifacts opened for editing, try and `/try auto`, `/ask`, the model's ideas, progress, the slash-command chat and `--chat`, `--edit`, `--resume`, kept sessions and, with the operator's role facts, the role operations (`test_design_roles.py`). Every model is a scripted double; `test_design_docs.py` pins that the one-shot sentences are gone from the docs.
- `test_live_design.py`, `test_live_edit.py` - live checks on a real local model, opt-in (`real_llm`).
- `test_handlers.py`, `test_handlers_elaborate.py` - one import check each: `MetaBuilderAgent` imports from `fsm_llm.agents.meta_builder`. The old handlers module no longer exists.
- `__init__.py` - empty package marker.

## How to use it

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_meta/ -q
.venv/bin/python -m pytest tests/test_fsm_llm_meta/test_builders.py -q
```

## Things to know

- Run from the repo root with the project virtualenv.
- No test needs a live model or API key, and the autouse network guard enforces it (the one exception is the opt-in `test_live_build.py`). `TestStartSendFlow` and a test of `TestLlmCallProviderFailure` in `test_agent.py` use the `offline_llm` fixture: every LLM call raises at once, so the agent uses its keyword or canned-text fallback, which is what the assertions expect. The other agent tests use `ScriptedMetaLLM`.
- `test_enum_reaches_response_format_and_ollama_format` (`test_agent.py`) and `test_enums_reach_ollama_format` (`test_meta_fsm.py`) import `OllamaChatConfig` from `litellm.llms.ollama.chat.transformation`, so they depend on that litellm internal path.
- `test_save_artifact*` write only under pytest's `tmp_path`.
