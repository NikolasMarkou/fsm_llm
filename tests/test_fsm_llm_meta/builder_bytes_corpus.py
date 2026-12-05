"""The byte differential of the meta-builder with roles OFF (plan 32019baf, step 29, D-018).

The operator gate of roles is a constructor argument: with ``roles=None`` (the default) every
prompt, JSON schema, response format and output of a build must be BYTE-IDENTICAL to what the
parent commit produced, and a reply's ``roles`` and ``state.role`` keys must be ignored like any
unknown key. This module records, as sha256 digests, what the builder surfaces produce for a
fixed corpus, and ``test_builder_prompt_bytes.py`` recomputes the record on the working tree and
compares it with the golden ``fixtures/builder_prompt_bytes.json``, which was written from the
PARENT commit (a ``git archive`` of the commit before step 29), so the golden is proven to come
from code that had no role seam.

Interface contract (callers: ``test_builder_prompt_bytes.py`` and the regenerate command below):

- ``build_record() -> dict[str, str]``: ``{case name: sha256 hex}``. A digest is taken over the
  ORDER-SENSITIVE ``json.dumps`` of the thing (a dict reordered is a changed request), over the
  exact text of a string, or the text ``error:<exception class>`` when the call raised (the test refuses a golden that holds one). Never
  raises. Cases: ``schema/<type>``, ``format/<type>/<allow-list>``, ``prompt/<type>/<variant>``,
  ``repair/<n>``, ``request/<type>`` (the whole ``_write_build_request`` output),
  ``assemble/<reply>`` and ``judge/<reply>/<repair_open>`` (the whole judge output: outcome,
  artifact, errors, progress, summary, presentation), ``decompiled/<fixture>`` (every FSM
  document of the recorded builds and design fixtures, decompiled and assembled again) and
  ``run/<n>`` (a scripted ``MetaBuilderAgent.run`` on ``ScriptedMetaLLM``: the build request
  and the artifact).
- ``read_golden(path=GOLDEN_PATH) -> dict``: ``{"parent": <commit>, "cases": {...}}``.

Only the public calls of the surfaces are used, with the arguments the parent accepts, so the
SAME file runs on the parent archive and on the working tree.

Regenerate (never implicit, never in CI), ON THE PARENT: ``git archive <parent> | tar -x -C DIR``,
copy this file into ``DIR/tests/test_fsm_llm_meta/``, and from ``DIR`` run
``PYTHONPATH=DIR/src:DIR .venv/bin/python -m tests.test_fsm_llm_meta.builder_bytes_corpus
--write --parent <full hash> --out <repo>/tests/fixtures/builder_prompt_bytes.json``. The run
refuses to write when ``fsm_llm`` does not import from ``DIR/src`` (it prints the path). The file
is written with ``\\n`` line ends, UTF-8, sorted keys, no timestamp and no path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
    from fsm_llm.agents.meta_builders.executables import (
        Target,
        agent_bases,
        default_registry,
        workflow_targets,
    )

    registry = default_registry()
    return {
        "none": (),
        "hand": tuple(Target(*t) for t in _HAND_TARGETS),
        "workflow-builtins": tuple(workflow_targets(registry)),
        "agent-builtins": tuple(agent_bases(registry)),
    }


def _prompt_cases(record: dict[str, str]) -> None:
    from fsm_llm.agents.definitions import ArtifactType
    from fsm_llm.agents.meta_prompts import (
        artifact_schema,
        build_artifact_prompt,
        build_response_format,
        repair_message,
    )

    targets = _targets()
    refine = ('{"name": "Old"}', "make it friendlier")
    for atype in ArtifactType:
        record[f"schema/{atype.value}"] = _safe(lambda a=atype: artifact_schema(a))
        for label, allowed in targets.items():
            record[f"format/{atype.value}/{label}"] = _safe(
                lambda a=atype, t=allowed: build_response_format(a, t)
            )
            record[f"prompt/{atype.value}/{label}"] = _safe(
                lambda a=atype, t=allowed: build_artifact_prompt(a, "a bot", t)
            )
        record[f"prompt/{atype.value}/refine"] = _safe(
            lambda a=atype, t=targets["hand"]: build_artifact_prompt(
                a, "a bot", t, refine
            )
        )
    for n, text in enumerate(
        [
            "",
            "[error] state 'a' has no way out\n  fix: add an edge",
            "\n".join(f"[warning] line {i} <tag> [x]" for i in range(60)),
        ]
    ):
        record[f"repair/{n}"] = _safe(lambda t=text: repair_message(t))


def _request_cases(record: dict[str, str]) -> None:
    from fsm_llm.agents.constants import MetaContextKeys as K
    from fsm_llm.agents.definitions import ArtifactType
    from fsm_llm.agents.meta_builder import MetaBuilderAgent

    targets = _targets()
    for atype in ArtifactType:
        context = {
            K.ARTIFACT_TYPE: atype.value,
            K.REQUIREMENTS: ["a bot that greets", "and says goodbye"],
        }
        record[f"request/{atype.value}"] = _safe(
            lambda c=context, a=atype: MetaBuilderAgent._write_build_request(
                c, lambda _t, a=a: targets["hand"] if a != ArtifactType.FSM else ()
            )
        )


def _assembly_cases(record: dict[str, str]) -> None:
    from fsm_llm.agents.constants import MetaContextKeys as K
    from fsm_llm.agents.definitions import ArtifactType
    from fsm_llm.agents.meta_builder import MetaBuilderAgent

    for name, reply in _REPLIES.items():
        text = json.dumps(reply)

        def assemble(text: str = text) -> Any:
            builder = MetaBuilderAgent._create_builder(ArtifactType.FSM)
            outcome, errors = MetaBuilderAgent._assemble_reply(
                builder, ArtifactType.FSM, text
            )
            return {
                "outcome": outcome,
                "errors": errors,
                "artifact": builder.to_dict(),
                "summaries": [
                    builder.get_summary(detail_level=level)
                    for level in ("minimal", "standard", "full")
                ],
            }

        record[f"assemble/{name}"] = _safe(assemble)
        for repair_open in (False, True):
            context = {
                K.BUILD_REPLY: {"kind": "final", "text": text, "calls": []},
                K.ARTIFACT_TYPE: "fsm",
                K.REPAIR_OPEN: repair_open,
            }
            record[f"judge/{name}/{repair_open}"] = _safe(
                lambda c=context: MetaBuilderAgent._judge_build_reply(c)
            )


def _decompiled_cases(record: dict[str, str]) -> None:
    from fsm_llm.agents.definitions import ArtifactType
    from fsm_llm.agents.meta_builder import MetaBuilderAgent
    from fsm_llm.agents.meta_design import decompile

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
                builder = MetaBuilderAgent._create_builder(ArtifactType.FSM)
                outcome, errors = MetaBuilderAgent._assemble_reply(
                    builder, ArtifactType.FSM, json.dumps(found.spec)
                )
                return [outcome, errors, builder.to_dict()]

            record[f"decompiled/{folder}/{path.name}"] = _safe(again)


def _run_cases(record: dict[str, str]) -> None:
    from fsm_llm.agents.definitions import MetaBuilderConfig
    from fsm_llm.agents.meta_builder import MetaBuilderAgent
    from tests.test_fsm_llm_meta.conftest import ScriptedMetaLLM

    for n, reply in enumerate(("plain", "gated", "roles-key")):

        def run(reply: str = reply) -> Any:
            llm = ScriptedMetaLLM(intents=["fsm"], builds=[json.dumps(_REPLIES[reply])])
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


def build_record() -> dict[str, str]:
    """The digests of the whole corpus on the code that is imported; see the module contract."""
    record: dict[str, str] = {}
    for part in (
        _prompt_cases,
        _request_cases,
        _assembly_cases,
        _decompiled_cases,
        _run_cases,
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
