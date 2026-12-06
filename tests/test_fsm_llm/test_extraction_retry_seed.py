"""The extraction retry is seeded with the same-turn first-pass field values.

Plan 2026-12-01T194323-0bcc06f1 step 15 (audit claim 10): ``extracted_so_far``
was local to each ``_aexecute_field_extractions`` call, so the retry of a
still-missing dependent field lost the value of the field it depends on, which
the first pass had extracted in the same turn and not yet committed. The retry
now starts from the field values of the turn.
"""

from __future__ import annotations

import json
import re
from typing import Any

from tests.test_fsm_llm.support import _fake_response, _Prov

_ALPHA = "ALPHA-VAL"
_ALREADY = re.compile(r"^Already extracted: (.*)$", re.MULTILINE)


def _field(name: str, **extra: Any) -> dict[str, Any]:
    return {
        "field_name": name,
        "field_type": "str",
        "extraction_instructions": name,
        "required": True,
        **extra,
    }


def _fsm(fields: list[dict[str, Any]], retries: int = 1) -> dict[str, Any]:
    return {
        "name": "Dep",
        "description": "d",
        "version": "5.0",
        "initial_state": "s",
        "persona": "x",
        "states": {
            "s": {
                "id": "s",
                "description": "d",
                "purpose": "collect",
                "field_extractions": fields,
                "extraction_retries": retries,
                "response_instructions": "Reply.",
                "transitions": [
                    {
                        "target_state": "e",
                        "description": "never",
                        "priority": 100,
                        "conditions": [
                            {
                                "description": "never set",
                                "requires_context_keys": ["never_set"],
                                "logic": {"==": [{"var": "never_set"}, True]},
                            }
                        ],
                    }
                ],
            },
            "e": {
                "id": "e",
                "description": "end",
                "purpose": "end",
                "response_instructions": "bye",
                "transitions": [],
            },
        },
    }


class _Scripted(_Prov):
    """Per-field replies by attempt: ``script[name]`` is the list of values."""

    def __init__(self, fsm: dict[str, Any], script: dict[str, list[Any]]):
        super().__init__(fsm)
        self.script = script
        self.prompts: dict[str, list[str]] = {name: [] for name in script}

    def _completion(self, **kw: Any) -> Any:
        system = kw["messages"][0]["content"]
        if kw.get("response_format") is not None:
            for name, values in self.script.items():
                if f"Extract the field '{name}'" in system:
                    attempt = len(self.prompts[name])
                    self.prompts[name].append(system)
                    value = values[min(attempt, len(values) - 1)]
                    return _fake_response(
                        json.dumps(
                            {
                                "field_name": name,
                                "value": value,
                                "confidence": 0.9 if value else 0.0,
                            }
                        )
                    )
        return super()._completion(**kw)


def _already(prompt: str) -> dict[str, Any]:
    found = _ALREADY.search(prompt)
    return json.loads(found.group(1)) if found else {}


class TestRetrySeededWithTheTurnsFieldValues:
    def _dependent(self) -> _Scripted:
        fsm = _fsm(
            [
                _field("alpha"),
                _field("beta", context_keys=["alpha"]),
            ]
        )
        return _Scripted(fsm, {"alpha": [_ALPHA], "beta": [None, "BETA-VAL"]})

    def test_the_retry_prompt_of_a_dependent_field_has_the_first_pass_value(self):
        with self._dependent() as p:
            p.api.converse("hello there", p.cid)
            beta = p.prompts["beta"]
        assert len(beta) == 2
        # the first prompt had it (control) and the retry prompt has it too
        assert _already(beta[0]) == {"alpha": _ALPHA}
        assert _already(beta[1]) == {"alpha": _ALPHA}

    def test_the_final_data_is_correct(self):
        with self._dependent() as p:
            p.api.converse("hello there", p.cid)
            data = dict(p.api.get_data(p.cid))
        assert data == {"alpha": _ALPHA, "beta": "BETA-VAL"}

    def test_a_field_not_extracted_in_the_first_pass_is_not_in_the_seed(self):
        fsm = _fsm(
            [
                _field("alpha"),
                _field("gamma"),
                _field("beta", context_keys=["alpha", "gamma"]),
            ]
        )
        script = {
            "alpha": [_ALPHA],
            "gamma": [None],
            "beta": [None, "BETA-VAL"],
        }
        with _Scripted(fsm, script) as p:
            p.api.converse("hello there", p.cid)
            prompts = p.prompts
            data = dict(p.api.get_data(p.cid))
        # gamma stayed null on both attempts: only alpha is ever "already extracted"
        assert len(prompts["beta"]) == 2
        assert _already(prompts["beta"][1]) == {"alpha": _ALPHA}
        assert len(prompts["gamma"]) == 2
        assert _already(prompts["gamma"][1]) == {"alpha": _ALPHA}
        assert "gamma" not in data
        assert data == {"alpha": _ALPHA, "beta": "BETA-VAL"}

    def test_control_a_retry_with_nothing_extracted_in_the_first_pass_is_unchanged(
        self,
    ):
        # CONTROL (passes on the parent too): no first-pass value, so the seed
        # is empty and the retry prompt equals the first prompt.
        fsm = _fsm(
            [
                _field("alpha"),
                _field("beta", context_keys=["alpha"]),
            ]
        )
        with _Scripted(fsm, {"alpha": [None, _ALPHA], "beta": [None]}) as p:
            p.api.converse("hello there", p.cid)
            prompts = p.prompts
        assert len(prompts["alpha"]) == 2
        assert prompts["alpha"][0] == prompts["alpha"][1]
        assert _already(prompts["alpha"][1]) == {}
        # beta: the first attempt saw nothing, the retry sees alpha (extracted by
        # the retry's own earlier field, as in any single pass)
        assert _already(prompts["beta"][0]) == {}
        assert _already(prompts["beta"][1]) == {"alpha": _ALPHA}


class TestWhatASeededRetryMaySee:
    """Plan 0bcc06f1 step 15.1: probes of the seed (completion fix). PINS of the behaviour of
    HEAD unless a row says otherwise: a retry shows a field the values the same field's first
    prompt could have shown."""

    def test_a_narrow_context_keys_field_never_sees_a_later_listed_field(self):
        fsm = _fsm(
            [
                _field("alpha"),
                _field("beta", context_keys=["alpha"]),
                _field("gamma"),
            ]
        )
        script = {"alpha": [_ALPHA], "beta": [None, "BETA-VAL"], "gamma": ["GAMMA-VAL"]}
        with _Scripted(fsm, script) as p:
            p.api.converse("hello there", p.cid)
            beta = p.prompts["beta"]
        assert len(beta) == 2
        assert _already(beta[0]) == {"alpha": _ALPHA}  # the first prompt (control)
        assert _already(beta[1]) == {"alpha": _ALPHA}  # the retry: no gamma

    def test_a_field_without_context_keys_never_sees_a_later_listed_field(self):
        fsm = _fsm([_field("alpha"), _field("beta"), _field("gamma")])
        script = {"alpha": [_ALPHA], "beta": [None, "BETA-VAL"], "gamma": ["GAMMA-VAL"]}
        with _Scripted(fsm, script) as p:
            p.api.converse("hello there", p.cid)
            beta = p.prompts["beta"]
        assert _already(beta[0]) == {"alpha": _ALPHA}
        assert _already(beta[1]) == {"alpha": _ALPHA}

    def test_a_seeded_secret_looking_value_never_enters_a_retry_prompt(self):
        secret = "sk-live-0123456789abcdefghijklmnop"
        fsm = _fsm(
            [
                _field("api_token"),
                _field("beta", context_keys=["api_token"]),
            ]
        )
        script = {"api_token": [secret], "beta": [None, "BETA-VAL"]}
        with _Scripted(fsm, script) as p:
            p.api.converse("hello there", p.cid)
            beta = p.prompts["beta"]
        assert len(beta) == 2
        assert all(secret not in prompt for prompt in beta)

    def test_a_seeded_handler_only_value_is_shown_as_in_the_first_pass(self):
        fsm = _fsm([_field("hid"), _field("beta", context_keys=["hid"])])
        fsm["handler_only_keys"] = ["hid"]
        script = {"hid": ["HID-VAL"], "beta": [None, "BETA-VAL"]}
        with _Scripted(fsm, script) as p:
            p.api.converse("hello there", p.cid)
            beta, data = p.prompts["beta"], dict(p.api.get_data(p.cid))
        assert "hid" not in data  # the field channel drops a handler-only key
        # whatever the first prompt showed, the retry shows the same
        assert _already(beta[0]) == _already(beta[1])

    def test_an_empty_string_value_is_not_seeded(self):
        fsm = _fsm([_field("alpha"), _field("beta", context_keys=["alpha"])])
        script = {"alpha": [""], "beta": [None, "BETA-VAL"]}
        with _Scripted(fsm, script) as p:
            p.api.converse("hello there", p.cid)
            beta = p.prompts["beta"]
        assert _already(beta[0]) == _already(beta[1])
