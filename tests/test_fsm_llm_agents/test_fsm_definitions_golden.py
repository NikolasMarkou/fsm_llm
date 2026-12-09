"""Golden hashes of the fragment builders in ``agents/fsm_definitions/``.

Each case calls a builder with one representative argument set and pins the
canonical JSON (``json.dumps(d, sort_keys=True)``) sha256. The full FSM cases
are pinned by ``tests/fixtures/executables/index.json`` and its text fixtures
(same sha256 and ``fsm_id``, and a readable diff); only the fragments, which
have no ``fsm_id``, keep a row here. Captured at 7cb4c86, before the dict shapes
were collapsed into helpers (plan 5980fbb7 step 13).

The case table itself lives in ``tests/executables_corpus.py`` (plan ace7a8c8,
F1.2), beside the readable text fixtures built from it.

Do NOT regenerate a value to make a failure go away: a difference means a
builder now emits a different prompt or routing contract.

Re-pinned once for F-AR-05 (plan 0068b055 step 7, D-013): ``adapt``,
``adapt_depth``, ``orchestrator`` and ``orchestrator_keys`` moved because the
six intermediate states (orchestrate, delegate, collect; attempt, assess,
decompose) lost their ``response_instructions``. The dicts were diffed before
the re-pin: only those six fields changed, nothing else.

Plan e2f26d0e step 10.2: ``conclude_on_evidence_logic`` left with the code-backed ``parallel_react`` loop, so its two
rows (``conclude_logic``, ``conclude_logic_flag``) are gone with it; the rule lives in the file
``patterns/parallel_react.json`` and ``react.json`` as data.

Re-pinned once for the static description (plan a555dcfe step 2, D-002 and
D-008): ``finalize`` now takes the description as given (no task, no 200
character slice), so its row is the new call and ``finalize_default_description``
(the empty-slice fallback) is gone with the behaviour it pinned.
"""

from __future__ import annotations

import json

import pytest

from fsm_llm.core.definitions import FSMDefinition, fsm_id_of
from tests.executables_corpus import CASES, INDEX_PATH, canonical_sha256

#: The FRAGMENT cases only: case name -> (sha256 of the canonical JSON, "" for a fragment).
#: Every full FSM case is pinned by ``tests/fixtures/executables/index.json`` (same sha256,
#: ``fsm_id`` and digest, plus a text fixture that shows a diff), checked by
#: ``tests/test_fsm_llm/test_executables_corpus.py``; their rows were dropped here (plan
#: ace7a8c8 step 4, G2.3) after a one by one comparison found every literal equal.
_GOLDEN: dict[str, tuple[str, str]] = {
    "finalize": (
        "9d033e00d6acae19a449f06be01023fbca418ad1c5e0f655eb6658501a6fd7dd",
        "",
    ),
    "flag_condition": (
        "4c3e2fe7e763cfb8c6d187f6c717fad62551a50c4c7fd59e20816ab24641ad1b",
        "",
    ),
    "loop_field_context_keys": (
        "479befedfae79cf900993283f1fd2bc6041ceec6342de05c6413b0dcb360378c",
        "",
    ),
    "loop_field_context_keys_extra": (
        "3ab03b0c58a5c064ecedf093cfcd13f12f3c2f8af72cef3de498547a025bcecf",
        "",
    ),
}


def _measure(name: str) -> tuple[str, str]:
    build, is_fsm = CASES[name]
    value = build()
    return canonical_sha256(value), fsm_id_of(FSMDefinition(**value)) if is_fsm else ""


def test_every_case_has_a_pin():
    indexed = {
        key.split("/", 1)[1]
        for key in json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        if key.startswith("agents/")
    }
    assert not set(_GOLDEN) & indexed
    assert set(_GOLDEN) | indexed == set(CASES)


@pytest.mark.parametrize("name", sorted(_GOLDEN))
def test_builder_output_is_unchanged(name):
    assert _measure(name) == _GOLDEN[name]
