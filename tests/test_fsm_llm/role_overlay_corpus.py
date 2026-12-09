"""The request-bytes differential of the role overlay (plan 32019baf, step 10).

Step 10 routes the extraction and reply calls of a state through ``llm_for``. A definition with
no role must not move one request byte. ``kind_corpus.py`` already holds 114 definitions (the
examples, the builder outputs, the reasoning strategies, the bench and the fixtures); this module
runs EVERY one of them through two scripted drivers (``start_conversation`` and three ``converse``
turns, and ``start_conversation`` and one ``converse_stream`` turn) against ONE deterministic
double, and records the sha256 of every request the double received, per case. The golden
``fixtures/role_overlay_request_bytes.json`` was written from the PARENT commit (a ``git archive``
of ``474abff6``, the commit before the seams existed), and ``test_role_overlay.py`` recomputes the
record on the working tree, with no ``roles=`` and with an empty ``RoleCatalog``, and compares.

Interface contract (callers: ``test_role_overlay.py`` and the regenerate command below):

- ``record_case(definition, *, roles=None)``: the record of one case,
  ``{"turns": run, "stream": run}`` where a run is ``{"requests": ["<method>:<sha256 of the
  request body, first 24 hex>", ...], "error": "<exception class name>" | None}``. Never raises:
  a definition that cannot start (a ``call`` or ``synthesize`` state with no executor, a
  schema refusal) records its exception CLASS name, so a change of refusal shows as a
  difference. The clock is frozen at ``RECORDED_DAY`` (an extraction prompt names the day).
- ``build_record(roles_factory=None)``: ``{case name: record}`` over ``kind_corpus.corpus()``.
- ``read_golden(path)``: the stored file, ``{"parent": <commit>, "cases": {...}}``.

Regenerate (never implicit, never in CI), ON THE PARENT: extract the parent into an empty
directory with ``git archive 474abff6 | tar -x -C DIR``, copy this file into
``DIR/tests/test_fsm_llm/``, and from ``DIR`` run
``PYTHONPATH=DIR/src:DIR .venv/bin/python -m tests.test_fsm_llm.role_overlay_corpus --write
--parent 474abff6<full hash> --out <repo>/tests/fixtures/role_overlay_request_bytes.json``.
The run refuses to write when ``fsm_llm`` does not import from ``DIR/src`` (it prints the path).
The file is written with ``\\n`` line ends, UTF-8, sorted keys, no timestamp and no path.

One case was rewritten in place from the tree (plan e2f26d0e step 6.3): the calculator strategy
applies a primitive from a ``call`` state, so ``reasoning/simple_calculator`` on a bare ``API`` is
refused with ``MissingExecutorError``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tests.test_fsm_llm import kind_corpus as kc

GOLDEN_PATH = (
    Path(__file__).resolve().parent.parent
    / "fixtures"
    / "role_overlay_request_bytes.json"
)
#: The messages of the scripted drivers: the first names a person and an item (the plain
#: corpus extractions), the rest carry no new fact.
MESSAGES = ("I am Ada and I want a lamp", "yes please", "thanks")
#: The frozen day of the recorded prompts (the same as ``kind_corpus``).
RECORDED_DAY = kc.RECORDED_DAY


def _first_enum(node: Any) -> Any | None:
    """The first ``enum`` list found in a JSON schema, depth first, or ``None``."""
    if isinstance(node, dict):
        values = node.get("enum")
        if isinstance(values, list) and values:
            return values[0]
        for child in node.values():
            found = _first_enum(child)
            if found is not None:
                return found
    elif isinstance(node, list):
        for child in node:
            found = _first_enum(child)
            if found is not None:
                return found
    return None


def _typed_value(field_type: str) -> Any:
    return {
        "str": "alpha",
        "int": 1,
        "float": 1.5,
        "bool": True,
        "list": ["a"],
        "dict": {"k": "v"},
    }.get(str(field_type), "alpha")


def _echo_class() -> type:
    """The deterministic double: answers every call from the request alone, records each."""
    from fsm_llm.core.definitions import (
        DataExtractionResponse,
        FieldExtractionResponse,
        ResponseGenerationResponse,
    )
    from fsm_llm.testing import ScriptedLLM, final_reply, state_in_prompt

    class Echo(ScriptedLLM):
        def complete(self, request):  # type: ignore[no-untyped-def]
            self.call_history.append(("complete", request))
            body = request.model_dump(mode="json")
            intent = _first_enum(body.get("response_format"))
            if intent is None:
                return final_reply("ok")
            return final_reply(
                json.dumps(
                    {
                        "reasoning": "echo",
                        "intent": intent,
                        "confidence": 0.9,
                        "entities": {},
                    }
                )
            )

        def extract_field(self, request):  # type: ignore[no-untyped-def]
            self.call_history.append(("extract_field", request))
            return FieldExtractionResponse(
                field_name=request.field_name,
                value=_typed_value(request.field_type),
                confidence=1.0,
                reasoning="echo",
                is_valid=True,
            )

        def extract_bulk_data(self, request):  # type: ignore[no-untyped-def]
            self.call_history.append(("extract_bulk_data", request))
            return DataExtractionResponse(
                extracted_data={"name": "Ada", "item": "lamp"}
            )

        def generate_response(self, request):  # type: ignore[no-untyped-def]
            self.call_history.append(("generate_response", request))
            state = state_in_prompt(request.system_prompt) or "x"
            return ResponseGenerationResponse(
                message=f"reply from {state}",
                message_type="response",
                reasoning="echo",
            )

        def generate_response_stream(self, request):  # type: ignore[no-untyped-def]
            self.call_history.append(("generate_response_stream", request))
            state = state_in_prompt(request.system_prompt) or "x"
            yield "reply "
            yield f"from {state}"

    return Echo


def _lines(llm: Any) -> list[str]:
    out = []
    for method, request in llm.call_history:
        row = kc._request_dump(method, request)
        out.append(f"{method}:{row['sha256'][:24]}")
    return out


def _run(
    definition: dict[str, Any],
    stream: bool,
    roles_factory: Callable[[], Any] | None,
) -> dict[str, Any]:
    import copy

    from fsm_llm import API

    llm = _echo_class()([], extraction_data={}, default_response="ok")
    error: str | None = None
    try:
        kwargs: dict[str, Any] = {"llm_interface": llm}
        if roles_factory is not None:
            kwargs["roles"] = roles_factory()
        api = API.from_definition(copy.deepcopy(definition), **kwargs)
        conversation_id, _ = api.start_conversation()
        if stream:
            "".join(api.converse_stream(MESSAGES[0], conversation_id))
        else:
            for message in MESSAGES:
                if api.has_conversation_ended(conversation_id):
                    break
                api.converse(message, conversation_id)
        api.close()
    except Exception as exc:
        error = type(exc).__name__
    return {"requests": _lines(llm), "error": error}


def record_case(
    definition: dict[str, Any],
    *,
    roles_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """The record of one definition (see the module contract)."""
    return {
        "turns": _run(definition, False, roles_factory),
        "stream": _run(definition, True, roles_factory),
    }


def build_record(
    roles_factory: Callable[[], Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """The record of every corpus case, frozen at ``RECORDED_DAY``."""
    with kc._frozen_today():
        return {
            name: record_case(definition, roles_factory=roles_factory)
            for name, (definition, _options) in kc.corpus().items()
        }


def dumps(parent: str, cases: dict[str, dict[str, Any]]) -> str:
    """The file text: one line per case, sorted keys, one final ``\\n``."""
    rows = ",\n".join(
        f"{json.dumps(name)}: {kc._canonical(record)}"
        for name, record in sorted(cases.items())
    )
    return f'{{\n"parent": {json.dumps(parent)},\n"cases": {{\n{rows}\n}}\n}}\n'


def read_golden(path: Path = GOLDEN_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--parent", default="")
    parser.add_argument("--out", default=str(GOLDEN_PATH))
    args = parser.parse_args(argv)
    if not args.write or not args.parent:
        print("usage: ... --write --parent COMMIT [--out PATH]")
        return 2
    import fsm_llm

    print("fsm_llm imported from", fsm_llm.__file__)
    text = dumps(args.parent, build_record())
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(f"wrote {args.out} ({len(text)} bytes, sha256 {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
