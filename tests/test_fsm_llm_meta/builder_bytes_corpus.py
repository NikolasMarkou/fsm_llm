"""The byte differential of the meta-builder with roles OFF (plan 32019baf, steps 29 and 31, D-018).

The operator gate of roles is a constructor argument: with ``roles=None`` (the default) every
prompt, JSON schema, response format and output of a build must be BYTE-IDENTICAL to what the
parent commit produced, and a reply's ``roles`` and ``state.role`` keys must be ignored like any
unknown key. This module records, as sha256 digests, what the builder surfaces produce for a
fixed corpus, and ``test_builder_prompt_bytes.py`` recomputes the record on the working tree and
compares it with the golden ``fixtures/builder_prompt_bytes.json``, which was written from the
PARENT commit (a ``git archive`` of the commit before step 29, and again of the commit before
step 31 for the design cases and every older case), so the golden is proven to come from code that
had no role seam in that surface.

Interface contract (callers: ``test_builder_prompt_bytes.py`` and the regenerate command below):

- ``build_record() -> dict[str, str]``: ``{case name: sha256 hex}``. A digest is taken over the
  ORDER-SENSITIVE ``json.dumps`` of the thing (a dict reordered is a changed request), over the
  exact text of a string, or the text ``error:<exception class>`` when the call raised (the test refuses a golden that holds one). Never
  raises. Cases: ``schema/<type>``, ``format/<type>/<allow-list>``, ``prompt/<type>/<variant>``,
  ``repair/<n>``, ``request/<type>`` (the transcript of ``meta_build_request`` and the response
  format the driver writes with the build flag), ``assemble/<reply>`` and
  ``judge/<reply>/<repair_open>`` (the outputs of ``meta_build_judge``: outcome, artifact,
  errors, progress, summary, presentation), ``decompiled/<fixture>`` (every FSM
  document of the recorded builds and design fixtures, decompiled and assembled again) and
  ``run/<n>`` (a scripted ``MetaBuilderAgent.run`` on ``ScriptedMetaLLM``: the build request
  and the artifact) and, from step 31, the design session surfaces: ``design/ops``,
  ``design/response-format``, ``design/arg-schemas``, ``design/arg-table``, ``design/prompt/<fixture>``
  (the edit prompt, with and without a requirement), ``design/errors/<fixture>`` (the op refusal
  lines), ``design/lane/<fixture>`` (the request a scripted op lane sends and what it returns),
  ``design/show/<fixture>`` and ``design/diff/<a>-<b>`` of the three design fixtures.
- ``read_golden(path=GOLDEN_PATH) -> dict``: ``{"parent": <commit>, "cases": {...}}``.

Only the public calls of the surfaces are used, with the arguments the parent accepts, so the
SAME file runs on the parent archive and on the working tree.

Regenerate (never implicit, never in CI), ON THE PARENT: ``git archive <parent> | tar -x -C DIR``,
copy this file into ``DIR/tests/test_fsm_llm_meta/``, and from ``DIR`` run
``PYTHONPATH=DIR/src:DIR .venv/bin/python -m tests.test_fsm_llm_meta.builder_bytes_corpus
--write --parent <full hash> --out <repo>/tests/fixtures/builder_prompt_bytes.json``. The run
refuses to write when ``fsm_llm`` does not import from ``DIR/src`` (it prints the path). The file
is written with ``\\n`` line ends, UTF-8, sorted keys, no timestamp and no path.

The default definition version is written into every assembled document
(``MetaFSMBuilder.to_dict``), so a bump of ``SCHEMA_VERSION_DEFAULT`` moves the digest of each
case that assembles an FSM. Plan 31d45e86 step 3 (default 5.0) moved 38 digests that way and
nothing else: with ``FSMDefinition.model_fields["version"].default`` set back to "4.4" the
working tree equals the parent's golden for every case. The golden was then rewritten from the
working tree, keeping the ``parent`` field.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_PATH = ROOT / "tests" / "fixtures" / "builder_prompt_bytes.json"

#: Two hand-made allow-list entries (``Target``), so the digests do not move with the built-ins.
_HAND_TARGETS = (
    ("alpha", "input", "Does the first thing."),
    ("beta", "", "Does the second thing."),
)

#: Replies of the corpus: FSM specs the assembly reads. The last four carry what a roles-off
#: builder must IGNORE (a ``roles`` list, a ``role`` on a state, a wrong-typed ``roles``).
_REPLIES: dict[str, Any] = {
    "plain": {
        "name": "Bot",
        "description": "A support bot",
        "states": [
            {"state_id": "start", "description": "Greet", "purpose": "Greet"},
            {"state_id": "end", "description": "Bye", "purpose": "Close"},
        ],
        "transitions": [
            {"from_state": "start", "target_state": "end", "description": "Done"}
        ],
    },
    "gated": {
        "name": "Signup",
        "description": "Signs a user up",
        "persona": "friendly",
        "states": [
            {
                "state_id": "ask_email",
                "description": "Ask for the email",
                "purpose": "Learn the email address",
                "extraction_instructions": "Extract the email address as email",
                "response_instructions": "Ask for the email address",
                "required_context_keys": ["email"],
            },
            {
                "state_id": "done",
                "description": "Signed up",
                "purpose": "Close",
                "response_instructions": "Confirm and say goodbye",
            },
        ],
        "transitions": [
            {
                "from_state": "ask_email",
                "target_state": "done",
                "description": "Email given",
                "when": {"key": "email", "op": "exists", "value": ""},
            }
        ],
    },
    "refused-items": {
        "name": "Broken",
        "description": "Has refused items",
        "states": [
            {"state_id": "a", "description": "A", "purpose": "A"},
            {"state_id": "a", "description": "A again", "purpose": "A"},
            {
                "state_id": "b",
                "description": "B",
                "purpose": "B",
                "required_context_keys": ["_hidden"],
            },
        ],
        "transitions": [
            {"from_state": "a", "target_state": "nowhere", "description": "x"},
            {
                "from_state": "a",
                "target_state": "b",
                "description": "y",
                "when": {"key": "k", "op": "~~", "value": "v"},
            },
        ],
    },
    "wrong-type": {"name": ["not text"], "description": "x", "states": "nope"},
    "schema-echo": {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    },
    "roles-key": {
        "name": "Roled",
        "description": "Replies with roles it was never offered",
        "roles": [
            {"name": "writer", "persona": "Terse.", "model": "fast"},
            {"name": "tools", "tools": ["send_mail"]},
        ],
        "states": [
            {
                "state_id": "start",
                "description": "Start",
                "purpose": "Start",
                "role": "writer",
            },
            {"state_id": "end", "description": "End", "purpose": "End"},
        ],
        "transitions": [
            {"from_state": "start", "target_state": "end", "description": "Done"}
        ],
    },
    "roles-wrong-type": {
        "name": "Roled",
        "description": "roles of the wrong type",
        "roles": "writer",
        "states": [
            {"state_id": "start", "description": "S", "purpose": "S", "role": 5},
            {"state_id": "end", "description": "E", "purpose": "E"},
        ],
        "transitions": [
            {"from_state": "start", "target_state": "end", "description": "Done"}
        ],
    },
    "roles-unknown-role": {
        "name": "Roled",
        "description": "a state names a role that is nowhere",
        "states": [
            {"state_id": "start", "description": "S", "purpose": "S", "role": "ghost"},
            {"state_id": "end", "description": "E", "purpose": "E"},
        ],
        "transitions": [
            {"from_state": "start", "target_state": "end", "description": "Done"}
        ],
    },
}


def _digest(value: Any) -> str:
    """sha256 of ``value``: a ``str`` as its exact text, anything else as order-sensitive JSON."""
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, default=repr)
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe(call: Any) -> str:
    """The digest of ``call()``, or of the class name of what it raised."""
    try:
        return _digest(call())
    except Exception as e:  # a changed refusal must show as a difference
        return f"error:{type(e).__name__}"  # never a digest: the test refuses a recorded error


def _targets() -> dict[str, tuple[Any, ...]]:
    from fsm_llm.engine.executables import default_registry
    from fsm_llm.meta.builders.executables import Target, agent_bases, workflow_targets

    registry = default_registry()
    return {
        "none": (),
        "hand": tuple(Target(*t) for t in _HAND_TARGETS),
        "workflow-builtins": tuple(workflow_targets(registry)),
        "agent-builtins": tuple(agent_bases(registry)),
    }


def _prompt_cases(record: dict[str, str]) -> None:
    from fsm_llm.meta.definitions import ArtifactType
    from fsm_llm.meta.prompts import (
        artifact_schema,
        build_artifact_prompt,
        build_response_format,
        repair_message,
    )

    targets = _targets()
    for atype in ArtifactType:
        record[f"schema/{atype.value}"] = _safe(lambda a=atype: artifact_schema(a))
        for label, allowed in targets.items():
            record[f"format/{atype.value}/{label}"] = _safe(
                lambda a=atype, t=allowed: build_response_format(a, t)
            )
            record[f"prompt/{atype.value}/{label}"] = _safe(
                lambda a=atype, t=allowed: build_artifact_prompt(a, "a bot", t)
            )
    for n, text in enumerate(
        [
            "",
            "[error] state 'a' has no way out\n  fix: add an edge",
            "\n".join(f"[warning] line {i} <tag> [x]" for i in range(60)),
        ]
    ):
        record[f"repair/{n}"] = _safe(lambda t=text: repair_message(t))


def _agent(targets: tuple[Any, ...] = ()) -> Any:
    """An agent with roles off whose builds may name ``targets``, for calling its primitives."""
    from fsm_llm.meta.builder import MetaBuilderAgent
    from fsm_llm.meta.definitions import MetaBuilderConfig

    agent = MetaBuilderAgent(MetaBuilderConfig(model="m"))
    agent._targets_for = lambda _type: targets  # type: ignore[method-assign]
    return agent


def _request_cases(record: dict[str, str]) -> None:
    from fsm_llm.meta.constants import MetaContextKeys as K
    from fsm_llm.meta.definitions import ArtifactType

    targets = _targets()
    requirements = ["a bot that greets", "and says goodbye"]
    for atype in ArtifactType:

        def request(atype: ArtifactType = atype) -> Any:
            agent = _agent(targets["hand"] if atype != ArtifactType.FSM else ())
            hints = agent._turn_hints("", requirements, atype, build_requested=True)
            return {
                "_build_messages": agent._build_request(atype.value, requirements)[
                    "messages"
                ],
                K.BUILD_RESPONSE_FORMAT: hints[K.BUILD_RESPONSE_FORMAT],
            }

        record[f"request/{atype.value}"] = _safe(request)


def _judged(text: str, repair_open: bool) -> dict[str, Any]:
    """The outputs of the judge primitive in the shape the golden holds: the output keys in
    their order, ``None`` for no review text, and the progress without the totals of the run."""
    from fsm_llm.meta.constants import MetaContextKeys as K

    reply = {"status": "ok", "value": {"text": text, "calls": []}}
    out = _agent()._judge_build("fsm", reply, [], 0.0, repair_open, {})
    del out["verdict"], out["messages"]
    out[K.REVIEW_PRESENTATION] = out[K.REVIEW_PRESENTATION] or None
    progress = out[K.BUILD_PROGRESS]
    del progress["repair_rounds_used"], progress["repair_seconds"]
    return out


def _assembly_cases(record: dict[str, str]) -> None:
    from fsm_llm.meta.builder import assembly
    from fsm_llm.meta.builder.specs import _FSMSpec
    from fsm_llm.meta.builders.fsm import _FsmDocument
    from fsm_llm.meta.definitions import ArtifactType

    for name, reply in _REPLIES.items():
        text = json.dumps(reply)

        def assemble(text: str = text) -> Any:
            outcome, errors, draft = assembly.assemble_reply(ArtifactType.FSM, text)
            # the document itself, assembled again, for the two summary levels (a malformed
            # reply assembles nothing: an untouched document)
            builder = _FsmDocument()
            if outcome != "malformed":
                assembly._assemble_fsm(
                    _FSMSpec.model_validate(json.loads(text)), builder, None
                )
            return {
                "outcome": outcome,
                "errors": [*errors, *draft.errors],
                "artifact": draft.document,
                "summaries": [
                    builder.get_summary(detail_level=level)
                    for level in ("standard", "full")
                ],
            }

        record[f"assemble/{name}"] = _safe(assemble)
        for repair_open in (False, True):
            record[f"judge/{name}/{repair_open}"] = _safe(
                lambda t=text, r=repair_open: _judged(t, r)
            )


def _decompiled_cases(record: dict[str, str]) -> None:
    from fsm_llm.meta.builder import assembly
    from fsm_llm.meta.definitions import ArtifactType
    from fsm_llm_design import decompile

    for folder in ("meta_builds", "design"):
        for path in sorted((ROOT / "tests" / "fixtures" / folder).glob("*.json")):
            document = json.loads(path.read_text(encoding="utf-8"))
            if not (isinstance(document, dict) and "states" in document):
                continue  # a workflow or an agent document: not an FSM
            if "initial_state" not in document:
                continue

            def again(document: dict[str, Any] = document) -> Any:
                found = decompile("fsm", document)
                if not found.editable:
                    return {"refused": found.editable_reason}
                outcome, errors, draft = assembly.assemble_reply(
                    ArtifactType.FSM, json.dumps(found.spec)
                )
                return [outcome, [*errors, *draft.errors], draft.document]

            record[f"decompiled/{folder}/{path.name}"] = _safe(again)


def _run_cases(record: dict[str, str]) -> None:
    from fsm_llm.meta.builder import MetaBuilderAgent
    from fsm_llm.meta.definitions import MetaBuilderConfig
    from tests.test_fsm_llm_meta.conftest import ScriptedMetaLLM

    for n, reply in enumerate(("plain", "gated", "roles-key")):

        def run(reply: str = reply) -> Any:
            llm = ScriptedMetaLLM(builds=[json.dumps(_REPLIES[reply])])
            result = MetaBuilderAgent(
                MetaBuilderConfig(model="m", max_repair_rounds=0), llm_interface=llm
            ).run("A bot that greets users")
            (build,) = llm.build_requests()
            return {
                "messages": build.messages,
                "response_format": build.response_format,
                "tools": build.tools,
                "valid": result.is_valid,
                "artifact": result.artifact,
                "errors": result.validation_errors,
            }

        record[f"run/{n}-{reply}"] = _safe(run)


def _design_cases(record: dict[str, str]) -> None:
    """The design-session surfaces with roles off (plan 32019baf, step 31): the op constants, the
    edit prompt and the op refusals, the scripted op lane (the request it sends and what it
    returns) and ``show`` and ``diff`` of the three design fixtures. Only calls the PARENT of step
    31 accepts, so the golden is written from it."""
    from fsm_llm.testing import ScriptedLLM
    from fsm_llm_design import (
        EditLane,
        apply_ops,
        decompile,
        diff_artifacts,
        ops_fsm,
    )
    from fsm_llm_design.decompile import spec_text
    from fsm_llm_design.ops import dialect_for, prompt_for
    from fsm_llm_design.show import show_draft

    record["design/ops"] = _safe(lambda: list(ops_fsm.OPS))
    record["design/response-format"] = _safe(lambda: ops_fsm.RESPONSE_FORMAT)
    record["design/arg-schemas"] = _safe(lambda: ops_fsm._ARG_SCHEMAS)
    record["design/arg-table"] = _safe(lambda: ops_fsm._ARGS)
    documents: dict[str, Any] = {}
    for path in sorted((ROOT / "tests" / "fixtures" / "design").glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(document, dict) and "initial_state" in document:
            documents[path.stem] = document
    bad_lists: list[Any] = [
        [{"op": "add_role", "name": "x"}],
        [{"op": "bogus"}],
        [
            {
                "op": "add_state",
                "state_id": "s",
                "description": "d",
                "purpose": "p",
                "role": "x",
            }
        ],
        [{"op": "set_state_role", "state_id": "s", "role": "x"}],
        [{"op": "update_state", "state_id": "nowhere", "description": "d"}],
        "not a list",
    ]
    for name, document in documents.items():
        spec = decompile("fsm", document).spec
        change = "make the greeting friendlier"
        record[f"design/prompt/{name}"] = _safe(
            lambda s=spec, c=change: prompt_for(dialect_for("fsm"), spec_text(s), c)
        )
        record[f"design/prompt-requirement/{name}"] = _safe(
            lambda s=spec, c=change: prompt_for(
                dialect_for("fsm"), spec_text(s), c, "a bot"
            )
        )
        record[f"design/show/{name}"] = _safe(lambda d=document: show_draft("fsm", d))
        record[f"design/errors/{name}"] = _safe(
            lambda s=spec: [apply_ops(s, ops).errors for ops in bad_lists]
        )

        def lane(spec: dict[str, Any] = spec) -> Any:
            first = spec["states"][0]["state_id"]
            op = {
                "op": "update_state",
                "state_id": first,
                "response_instructions": "Hello there",
            }
            llm = ScriptedLLM([json.dumps({"note": "ok", "ops": [op]})])
            result = EditLane(llm).edit(spec, "greet", max_rounds=0)
            (request,) = llm.requests
            return {
                "messages": request.messages,
                "response_format": request.response_format,
                "outcome": result.outcome.value,
                "artifact": result.artifact,
                "spec": result.spec,
                "errors": result.errors,
                "warnings": result.warnings,
            }

        record[f"design/lane/{name}"] = _safe(lane)
    names = sorted(documents)
    for a, b in pairwise(names):
        record[f"design/diff/{a}-{b}"] = _safe(
            lambda x=documents[a], y=documents[b]: [
                diff_artifacts("fsm", x, y).as_dict(),
                diff_artifacts("fsm", x, y).render(),
            ]
        )


def build_record() -> dict[str, str]:
    """The digests of the whole corpus on the code that is imported; see the module contract."""
    record: dict[str, str] = {}
    for part in (
        _prompt_cases,
        _request_cases,
        _assembly_cases,
        _decompiled_cases,
        _run_cases,
        _design_cases,
    ):
        part(record)
    return dict(sorted(record.items()))


def read_golden(path: Path = GOLDEN_PATH) -> dict[str, Any]:
    """The stored file, ``{"parent": <commit>, "cases": {...}}``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--parent", required=True, help="the full hash of the parent")
    parser.add_argument("--out", type=Path, default=GOLDEN_PATH)
    args = parser.parse_args(argv)
    if not args.write:
        parser.error("--write is the only mode")
    import fsm_llm

    here = Path(__file__).resolve().parents[2] / "src"
    loaded = Path(fsm_llm.__file__).resolve()
    if here not in loaded.parents:
        print(f"refusing: fsm_llm is imported from {loaded}, not from {here}")
        return 2
    payload = {"parent": args.parent, "cases": build_record()}
    args.out.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {len(payload['cases'])} cases from {loaded}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
