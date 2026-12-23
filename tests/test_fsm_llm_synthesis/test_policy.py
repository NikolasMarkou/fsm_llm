"""
Tests for ``fsm_llm.synthesis.policy``: ``SynthesisPolicy``, the G5 policy gate
(``check_policy``, ``needs_approval``).
"""

import typing
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.synthesis import SynthesisError, run_gates
from fsm_llm.synthesis.policy import (
    SynthesisPolicy,
    check_policy,
    needs_approval,
)
from tests.test_fsm_llm_synthesis.conftest import good_fsm as _good


def _codes(data: Any, policy: SynthesisPolicy | None = None) -> list[str]:
    return [f.code for f in check_policy(data, policy or SynthesisPolicy())]


class TestCharacterizeNameOnlySecretCall:
    """`is_forbidden_context_entry(name, "")` is the name-only call G5 uses."""


class TestSynthesisPolicyLimits:
    def test_defaults(self):
        p = SynthesisPolicy()
        assert (p.max_states, p.max_transitions_per_state, p.max_text_chars) == (
            12,
            6,
            600,
        )
        assert p.max_fields_per_state == 10
        assert (p.max_repair_rounds, p.max_turns) == (3, 40)
        assert (p.max_compile_tokens, p.max_synthesis_seconds) == (8192, 300)
        assert p.reuse_min_score == 0.8 and p.trust_after_successes is None
        assert p.allowed_tools == frozenset() and p.require_approval is False
        assert (p.max_sim_turns, p.sim_trials) == (12, 2)
        assert (p.max_simulation_seconds, p.max_simulation_calls) == (300, 400)
        assert p.min_pass_rate == 0.5 and isinstance(p.min_pass_rate, float)
        assert p.max_simulation_rounds == 2 and p.require_simulation is False

    @pytest.mark.parametrize(
        "name",
        [
            "max_states",
            "max_transitions_per_state",
            "max_fields_per_state",
            "max_text_chars",
            "max_turns",
            "max_compile_tokens",
            "max_synthesis_seconds",
            "max_sim_turns",
            "sim_trials",
            "max_simulation_seconds",
            "max_simulation_calls",
            "max_simulation_rounds",
        ],
    )
    @pytest.mark.parametrize(
        "bad", [True, 3.0, "5", None, 0, -1, 10**30, float("nan"), [4]]
    )
    def test_a_bad_limit_is_refused_never_clamped(self, name, bad):
        with pytest.raises(SynthesisError):
            SynthesisPolicy(**{name: bad})

    def test_repair_rounds_accept_zero_and_refuse_below(self):
        assert SynthesisPolicy(max_repair_rounds=0).max_repair_rounds == 0
        for bad in (-1, True, 1.0, "1", 10**30):
            with pytest.raises(SynthesisError):
                SynthesisPolicy(max_repair_rounds=bad)

    def test_trust_after_successes(self):
        assert SynthesisPolicy(trust_after_successes=3).trust_after_successes == 3
        for bad in (0, -1, True, 2.0, "3"):
            with pytest.raises(SynthesisError):
                SynthesisPolicy(trust_after_successes=bad)


def _nested(**fields: Any) -> dict[str, Any]:
    """A nested ``synthesize`` block (judged at any depth, see ``_key_names``)."""
    block: dict[str, Any] = {
        "goal": "g",
        "return_keys": ["answer"],
        "on_failure": "done",
    }
    return block | fields


def _put(d: dict[str, Any], where: str, name: str) -> None:
    """Place the key name `name` at one of the positions G5 reads."""
    ask = d["states"]["ask"]
    if where == "field":
        ask["conversation"]["field_extractions"][0]["field_name"] = name
    elif where == "field_context_keys":
        ask["conversation"]["field_extractions"][0]["context_keys"] = [name]
    elif where == "classification":
        ask["conversation"]["classification_extractions"] = [
            {"field_name": name, "intents": []}
        ]
    elif where == "classification_context_keys":
        ask["conversation"]["classification_extractions"] = [
            {"field_name": "mood", "intents": [], "context_keys": [name]}
        ]
    elif where == "required":
        ask["conversation"]["required_context_keys"] = [name]
    elif where == "requires":
        ask["transitions"][0]["conditions"][0]["requires_context_keys"] = [name]
    elif where == "var":
        ask["transitions"][0]["conditions"][0]["logic"] = {"!!": [{"var": name}]}
    elif where in ("read_keys", "write_keys"):
        ask["context_scope"] = {where: [name]}
    elif where == "handler_only":
        d["handler_only_keys"] = [name]
    elif where in ("synth_inputs", "synth_return_keys", "synth_result_key"):
        block = _nested(result_key="synth_out")
        field = where.removeprefix("synth_")
        block[field] = name if field == "result_key" else [name]
        ask["synthesize"] = block
    else:  # pragma: no cover
        raise AssertionError(where)


WHERES = [
    "field",
    "field_context_keys",
    "classification",
    "classification_context_keys",
    "required",
    "requires",
    "var",
    "read_keys",
    "write_keys",
    "handler_only",
    "synth_inputs",
    "synth_return_keys",
    "synth_result_key",
]


class TestCheckPolicyOneHostileCasePerCode:
    def test_the_clean_compile_has_no_finding(self):
        assert check_policy(_good(), SynthesisPolicy()) == []

    def test_a_malformed_call_value_never_raises(self):
        for call in ("x", 3, None, [], {"choose": 5}, {"choose": {"targets": "x"}}):
            d = _good()
            d["states"]["ask"]["call"] = call
            check_policy(d, SynthesisPolicy())


def _fields(extra: int) -> dict[str, Any]:
    """The clean compile with ``extra`` more required keys on ``ask`` (answer is 1)."""
    d = _good()
    d["states"]["ask"]["conversation"]["required_context_keys"] = [
        f"f{i}" for i in range(extra)
    ]
    return d


class TestFieldsPerStateAreCapped:
    """Every extracted name is one cheap-model call per child step (review pass 2,
    concern 3: 60 required fields made 488 calls in two steps)."""

    def test_a_state_with_sixty_required_fields_is_refused(self):
        findings = check_policy(_fields(60), SynthesisPolicy())
        assert [(f.code, f.state, f.gate) for f in findings] == [
            ("too-many-fields", "ask", "G5")
        ]
        report = run_gates(
            _fields(60), SynthesisPolicy(), inputs=(), return_keys=("answer",)
        )
        assert "too-many-fields" in [f.code for f in report.findings]

    def test_exactly_at_the_limit_passes_and_one_over_is_refused(self):
        # `answer` (field_extractions and the edge's requires) is 1 name
        assert _codes(_fields(9)) == []
        assert _codes(_fields(10)) == ["too-many-fields"]
        assert _codes(_fields(1), SynthesisPolicy(max_fields_per_state=2)) == []
        assert _codes(_fields(2), SynthesisPolicy(max_fields_per_state=2)) == [
            "too-many-fields"
        ]


def _completion(*names: str) -> dict[str, Any]:
    tools = [{"type": "function", "function": {"name": n}} for n in names]
    return {"tools": tools}


class TestCompletionTools:
    def _with(self, completion: dict[str, Any]) -> dict[str, Any]:
        d = _good()
        d["states"]["ask"]["llm"] = completion
        return d

    def test_an_unlisted_tool_is_refused(self):
        findings = check_policy(self._with(_completion("web")), SynthesisPolicy())
        assert [f.code for f in findings] == ["completion-tool-not-allowed"]
        assert findings[0].state == "ask"

    def test_listed_tools_pass_and_need_approval(self):
        d = self._with(_completion("web"))
        policy = SynthesisPolicy(allowed_tools={"web"})
        assert check_policy(d, policy) == []
        assert needs_approval(d, policy) is True

    def test_one_unlisted_among_listed_is_refused(self):
        d = self._with(_completion("web", "shell"))
        assert "completion-tool-not-allowed" in _codes(
            d, SynthesisPolicy(allowed_tools={"web"})
        )

    def test_needs_approval_by_policy_or_by_tools_only(self):
        assert needs_approval(_good(), SynthesisPolicy()) is False
        assert needs_approval(_good(), SynthesisPolicy(require_approval=True)) is True
        structured = self._with({"response_format_key": "_shape"})
        assert needs_approval(structured, SynthesisPolicy()) is False
        assert needs_approval(None, SynthesisPolicy()) is False


class TestCheckPolicyNeverRaises:
    def test_a_shared_subtree_is_judged_and_a_hostile_string_in_it_is_found(self):
        shared = ["ok", "bad\x00text"]
        d = _good()
        d["states"]["ask"]["description"] = "fine"
        d["states"]["ask"]["extra"] = [shared, shared]
        assert "control-text" in _codes(d)

    def test_a_hostile_name_is_capped_in_the_message(self):
        d = _good()
        d["states"]["ask"]["conversation"]["required_context_keys"] = ["_" + "k" * 5000]
        assert all(len(f.message) < 400 for f in check_policy(d, SynthesisPolicy()))


# --- Step 6.1: model settings, coerced priorities, patterns, positions ------


def _classification(**extra: Any) -> dict[str, Any]:
    return {
        "field_name": "mood",
        "intents": [
            {"name": "happy", "description": "glad"},
            {"name": "sad", "description": "unhappy"},
        ],
        "fallback_intent": "happy",
        **extra,
    }


def _with_classification(**extra: Any) -> dict[str, Any]:
    d = _good()
    d["states"]["ask"]["conversation"]["classification_extractions"] = [
        _classification(**extra)
    ]
    return d


def _model_reachable(root: type[BaseModel]) -> set[type[BaseModel]]:
    """Every pydantic model reachable from ``root`` through field annotations."""

    def inside(annotation: Any) -> list[type[BaseModel]]:
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return [annotation]
        return [m for arg in typing.get_args(annotation) for m in inside(arg)]

    seen: set[type[BaseModel]] = set()
    todo = [root]
    while todo:
        model = todo.pop()
        if model not in seen:
            seen.add(model)
            for info in model.model_fields.values():
                todo.extend(inside(info.annotation))
    return seen


class TestModelSettings:
    """A compile may not pick a model, a provider or any LLM setting: the child
    classifies on the host's own interface (review iter 1, concern 1)."""

    def test_an_intent_with_a_stray_key_is_unknown(self):
        d = _with_classification()
        d["states"]["ask"]["conversation"]["classification_extractions"][0]["intents"][
            0
        ]["model"] = "openai/gpt-4o"
        assert _codes(d) == ["unknown-key"]

    def test_run_gates_refuses_a_compile_that_names_a_model(self):
        report = run_gates(
            _with_classification(model="openai/gpt-4o"),
            SynthesisPolicy(),
            inputs=(),
            return_keys=("answer",),
        )
        assert not report.passed
        assert [(f.gate, f.code) for f in report.findings] == [("G5", "model-setting")]


# --- Roles per phase (plan 32019baf, step 5): a model never writes one ---------


def _with_role_table(**fields: Any) -> dict[str, Any]:
    """A compile that loads (G1) and carries a roles table with one state wearing it."""
    d = _good()
    d["roles"] = {"r": fields or {"persona": "a careful reviewer"}}
    d["states"]["ask"]["role"] = "r"
    return d


class TestARoleIsNeverWrittenByAModel:
    """A role names a connection, tools and an approval object of the HOST and carries
    operator text, so G5 refuses the whole table (`roles-set`) and every state `role`
    (`role-set`). `roles` and `role` are known fields of the definition, so the unknown-key
    rule alone would have let them through."""

    def test_a_persona_only_role_is_refused_and_no_policy_lifts_it(self):
        """The one role that needs no catalog is no exception for a model."""
        loose = SynthesisPolicy(
            allowed_tools=frozenset({"send_mail"}),
            require_approval=False,
            max_text_chars=5000,
        )
        for policy in (SynthesisPolicy(), loose):
            findings = check_policy(_with_role_table(persona="x"), policy)
            assert [(f.code, f.state) for f in findings] == [
                ("roles-set", ""),
                ("role-set", "ask"),
            ]

    def test_a_role_on_a_call_state_is_refused_twice_over(self):
        d = _with_role_table(persona="x")
        d["states"]["ask"]["call"] = {"target": "react", "on_failure": "done"}

        codes = {f.code for f in check_policy(d, SynthesisPolicy())}

        assert {"roles-set", "role-set", "call-state"} <= codes

    def test_the_gates_refuse_a_compile_that_writes_a_role(self):
        report = run_gates(
            _with_role_table(), SynthesisPolicy(), inputs=(), return_keys=("answer",)
        )

        assert not report.passed
        assert [(f.gate, f.code) for f in report.findings] == [
            ("G5", "roles-set"),
            ("G5", "role-set"),
        ]


# What a compile may write, field by field, for every model reachable from the definition.
# A field is ALLOWED (its content is judged by the rule named, or it is inert) or REFUSED whole
# (any value earns the G5 code, and V7 at origin "model" a line naming the setting). A field
# that is in neither table fails `test_every_field_is_classified`, so a new field of the
# definition cannot reach a model-written compile unnoticed (plan 32019baf D6: `roles` and
# `role` were once silently accepted because G5 reads unknown keys from `model_fields`).
_ALLOWED_FIELDS: dict[str, dict[str, str]] = {
    "FSMDefinition": {
        "name": "inert text, text rules",
        "description": "inert text, text rules",
        "states": "each state judged below",
        "initial_state": "a state id, G1 and G2",
        "version": "inert",
        "handler_only_keys": "names judged: reserved, internal, secret",
    },
    "State": {
        "id": "a state id",
        "description": "text rules",
        "conversation": "judged below",
        "transitions": "edges judged: count, priority, target",
        "transition_classification": "shape checked by the loader, text rules",
        "context_scope": "names judged",
        "llm": "tools against policy.allowed_tools, names judged",
        "set": "keys and the keys its expressions read judged; handler-only keys refused",
        "clear": "keys judged; handler-only keys refused",
        "result": "labels a terminal state, the loader judges it, names no key",
    },
    "ConversationStateConfig": {
        "purpose": "text rules",
        "extraction_instructions": "text rules",
        "response_instructions": "text rules",
        "required_context_keys": "names judged",
        "extraction_retries": "inert number",
        "extraction_confidence_threshold": "inert number",
        "field_extractions": "count and names judged, pattern refused",
        "classification_extractions": "allow-list of keys",
        "say": "text rules (static text, no model call)",
        "result_key": "name judged",
    },
    "StateResult": {
        "status": "inert enum, a label and never an authorization",
        "reason": "inert enum, a label and never an authorization",
    },
    "LLMStateConfig": {
        "tools": "each tool against policy.allowed_tools",
        "tool_choice": "inert",
        "response_format_key": "name judged",
        "instructions": "text rules",
        "messages_key": "name judged",
        "result_key": "name judged",
    },
    "ContextScope": {
        "read_keys": "names judged",
        "write_keys": "names judged",
    },
    "FieldExtractionConfig": {
        "field_name": "name judged",
        "field_type": "inert",
        "extraction_instructions": "text rules",
        "context_keys": "names judged",
        "validation_rules": "pattern refused (regex-pattern), the rest inert",
        "required": "inert",
        "confidence_threshold": "inert number",
    },
    "ClassificationExtractionConfig": {
        "intents": "allow-list of keys",
        "fallback_intent": "allow-list",
        "confidence_threshold": "allow-list",
        "field_name": "name judged",
        "required": "allow-list",
        "context_keys": "names judged",
    },
    "IntentDefinition": {
        "name": "allow-list of keys",
        "description": "text rules",
    },
    "Transition": {
        "target_state": "a state id",
        "description": "text rules",
        "conditions": "names judged",
        "priority": "a real int from 1",
        "llm_description": "text rules",
    },
    "TransitionCondition": {
        "description": "text rules",
        "requires_context_keys": "names judged",
        "logic": "referenced names judged",
        "evaluation_priority": "inert number",
    },
}


def _set_top(field: str, value: Any) -> Callable[[dict[str, Any]], None]:
    return lambda d: d.__setitem__(field, value)


def _set_ask(field: str, value: Any) -> Callable[[dict[str, Any]], None]:
    return lambda d: d["states"]["ask"].__setitem__(field, value)


def _set_form(field: str, value: Any) -> Callable[[dict[str, Any]], None]:
    return lambda d: d["states"]["ask"]["conversation"].__setitem__(field, value)


# (model, field) -> (G5 code, a phrase of the V7 line or None when V7 judges it elsewhere,
# mutate): the field itself is refused whole.
_REFUSED_FIELDS: dict[
    tuple[str, str], tuple[str, str | None, Callable[[dict[str, Any]], None]]
] = {
    ("FSMDefinition", "persona"): (
        "persona-set",
        "sets a persona",
        _set_top("persona", "p"),
    ),
    ("FSMDefinition", "roles"): (
        "roles-set",
        "sets a roles table",
        _set_top("roles", {"r": {"persona": "p"}}),
    ),
    ("State", "role"): ("role-set", "names a role", _set_ask("role", "r")),
    # plan 31d45e86 step 3: `origin` is stamped by a macro expander only
    ("State", "origin"): ("origin-set", "sets an origin", _set_ask("origin", "e")),
    # V7 judges a call target against the allow-list instead (a compile never writes one)
    ("State", "call"): (
        "call-state",
        None,
        _set_ask("call", {"target": "t", "on_failure": "done"}),
    ),
    # plan e2f26d0e step 9.1: G5 reads a parallel state as one that names a target
    # (`KindSpec.raw_declared_targets`, whatever its shape); V7 refuses the form outright
    ("State", "parallel"): (
        "call-state",
        "is a parallel state",
        _set_ask("parallel", {"map": {"over": "xs", "target": "t"}, "on_failure": "x"}),
    ),
    # plan 9ee64bbc step 8 (D-027): G5 reads a wait state as one that names a target (the hook
    # answers one unreadable entry whatever the shape); V7 refuses the form outright
    ("State", "wait"): (
        "call-state",
        "is a wait state",
        _set_ask("wait", {"notice": "paid", "on_failure": "x"}),
    ),
    # plan b437dce8 step 23: the three fields of the llm form the compile document needs (a plain
    # turn, a token limit and a purpose label) are the operator's: refused by presence
    ("LLMStateConfig", "plain"): (
        "llm-setting",
        "an llm state sets plain",
        lambda d: d["states"]["ask"].__setitem__("llm", {"plain": True}),
    ),
    ("LLMStateConfig", "max_tokens"): (
        "llm-setting",
        "an llm state sets max_tokens",
        lambda d: d["states"]["ask"].__setitem__("llm", {"max_tokens": 5}),
    ),
    ("LLMStateConfig", "purpose"): (
        "llm-setting",
        "an llm state sets purpose",
        lambda d: d["states"]["ask"].__setitem__("llm", {"purpose": "compile"}),
    ),
    ("LLMStateConfig", "functions"): (
        "llm-setting",
        "an llm state sets functions",
        lambda d: d["states"]["ask"].__setitem__(
            "llm", {"functions": ["some.executable"]}
        ),
    ),
    ("LLMStateConfig", "say"): (
        "llm-setting",
        "an llm state sets say",
        lambda d: d["states"]["ask"].__setitem__("llm", {"say": True}),
    ),
    ("LLMStateConfig", "extract"): (
        "llm-setting",
        "an llm state sets extract",
        lambda d: d["states"]["ask"].__setitem__("llm", {"extract": ["answer"]}),
    ),
    ("ClassificationExtractionConfig", "model"): (
        "model-setting",
        "sets model",
        _set_form("classification_extractions", [_classification(model="m")]),
    ),
    ("ClassificationExtractionConfig", "prompt_config"): (
        "model-setting",
        "sets prompt_config",
        _set_form("classification_extractions", [_classification(prompt_config={})]),
    ),
}

# model -> (G5 code, V7 phrase, field -> mutate): the fields of a model that only lives inside
# a refused container, so each is refused with it. `Role.model` is refused because the whole
# `roles` table is: no role field is ever judged on its own.
_REFUSED_INSIDE: dict[
    str,
    tuple[
        str,
        str | None,
        Callable[[str], Callable[[dict[str, Any]], None]],
    ],
] = {
    "Role": (
        "roles-set",
        "sets a roles table",
        lambda f: _set_top("roles", {"r": {f: "x"}}),
    ),
    # a call state is refused when it names a target, so the probe names one
    "CallStateConfig": (
        "call-state",
        None,
        lambda f: _set_ask("call", {"target": "t", f: "x"}),
    ),
    "ParallelStateConfig": (
        "call-state",
        "is a parallel state",
        lambda f: _set_ask("parallel", {"map": {"over": "xs", "target": "t"}, f: "x"}),
    ),
    "ParallelMap": (
        "call-state",
        "is a parallel state",
        lambda f: _set_ask("parallel", {"map": {"target": "t", f: "x"}}),
    ),
    "ParallelBranch": (
        "call-state",
        "is a parallel state",
        lambda f: _set_ask("parallel", {"branches": [{"target": "t", f: "x"}]}),
    ),
    # an inline graph lives inside a branch, so it is refused with it (plan b437dce8 step 13)
    "InlineGraph": (
        "call-state",
        "is a parallel state",
        lambda f: _set_ask("parallel", {"branches": [{"graph": {f: "x"}}]}),
    ),
    "WaitStateConfig": (
        "call-state",
        "is a wait state",
        lambda f: _set_ask("wait", {f: "x"}),
    ),
    # a spawn inbox entry lives inside a call state, so it is refused with it (plan b437dce8 step 11)
    "SpawnInboxEntry": (
        "call-state",
        None,
        lambda f: _set_ask("call", {"target": "t", "spawn": True, "inbox": [{f: "x"}]}),
    ),
    "CallChoose": (
        "call-state",
        None,
        lambda f: _set_ask("call", {"choose": {"targets": ["t"], f: "x"}}),
    ),
    # a call that evaluates a graph value (plan b437dce8 step 21): G5 reads it as a state that
    # names a target, V7 refuses the key by presence
    "CallEval": (
        "call-state",
        "a model may not evaluate a graph",
        lambda f: _set_ask("call", {"eval": {f: "x"}}),
    ),
    "CallTargetsFrom": (
        "call-state",
        None,
        lambda f: _set_ask(
            "call", {"choose": {"targets": ["t"], "targets_from": {f: "x"}}}
        ),
    ),
}


def _reachable_models() -> dict[str, type[BaseModel]]:
    return {m.__name__: m for m in _model_reachable(FSMDefinition)}


def _refusals() -> dict[
    tuple[str, str], tuple[str, str | None, Callable[[dict[str, Any]], None]]
]:
    """Every refused field with its probe: the whole ones and those of a refused container."""
    out = dict(_REFUSED_FIELDS)
    models = _reachable_models()
    for name, (code, word, probe) in _REFUSED_INSIDE.items():
        for field in models[name].model_fields:
            out[(name, field)] = (code, word, probe(field))
    return out


def _as_executable(fsm: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "classified",
        "body": {"fsm": fsm},
    }


class TestEveryModelOriginFieldIsClassified:
    """The field walk of plan 32019baf step 5: every field of every model a compile can write
    is listed as allowed or refused, and the refused ones really are."""

    def test_every_field_is_classified(self):
        reachable = {
            (name, field)
            for name, model in _reachable_models().items()
            for field in model.model_fields
        }
        allowed = {(m, f) for m, fields in _ALLOWED_FIELDS.items() for f in fields}
        refused = set(_refusals())

        assert not allowed & refused, "a field is both allowed and refused"
        assert reachable - allowed - refused == set(), (
            "a field of the definition is not classified for model origin: add it to "
            "_ALLOWED_FIELDS (and say how its content is judged) or refuse it in G5 and V7"
        )
        assert (allowed | refused) - reachable == set(), "a classified field is gone"

    def test_a_container_that_is_refused_whole_is_not_also_listed_as_allowed(self):
        for name in _REFUSED_INSIDE:
            assert name not in _ALLOWED_FIELDS

    def test_a_call_that_hands_over_history_is_refused_by_g5_and_v7(self):
        """``call.preserve_history`` (plan b437dce8 step 9) hands the caller's exchanges to the
        callee: a model never sets it, even beside a target it may call. G5 refuses the call state
        and V7 refuses the key by presence on an allow-listed target. Kills: a V7 that judges the
        target alone and lets the history through."""
        d = _good()
        _set_ask(
            "call",
            {"target": "t", "on_failure": "done", "preserve_history": True},
        )(d)

        findings = check_policy(d, SynthesisPolicy())
        envelope = _as_executable(d)
        envelope["requires"] = {"executables": ["t"]}
        _, result = load_executable(
            envelope, origin="model", allow={"executables": ["t"]}
        )

        assert "call-state" in [f.code for f in findings]
        assert any(
            m.startswith("[model]") and "preserve_history" in m for m in result.errors
        ), result.errors


_PRIORITY_CODES: list[tuple[Any, str | None]] = [
    (0, "priority-reserved"),
    (-5, "priority-reserved"),
    (0.0, "priority-type"),
    (-0.0, "priority-type"),
    ("0", "priority-type"),
    ("00", "priority-type"),
    (False, "priority-type"),
    (True, "priority-type"),
    (1.0, "priority-type"),
    ("5", "priority-type"),
    (None, "priority-type"),
    (1, None),
    (2, None),
    (1000, None),
]  # a list: 0, 0.0, False (and 1, 1.0, True) are equal dict keys


class TestPriorityMustBeARealInt:
    """G1's lax load coerces 0.0, "0" and False to 0 (a priority G5
    refuses); G5 reads the raw value, so it must not accept those shapes."""


class TestNoModelAuthoredRegex:
    """A model-written pattern runs on user text in the child: ReDoS."""

    def test_the_gates_refuse_the_redos_compile(self):
        d = _good()
        d["states"]["ask"]["conversation"]["field_extractions"][0][
            "validation_rules"
        ] = {"pattern": "^(a+)+$"}
        report = run_gates(d, SynthesisPolicy(), inputs=(), return_keys=("answer",))
        assert not report.passed
        assert [(f.gate, f.code) for f in report.findings] == [("G5", "regex-pattern")]


class TestNestedSynthesizeNames:
    """A compiled synthesize block is refused, and the names inside it are judged as well."""

    DEEP = SynthesisPolicy()

    def _d(self, **fields: Any) -> dict[str, Any]:
        d = _good()
        d["states"]["ask"]["synthesize"] = _nested(**fields)
        return d

    def test_a_clean_block_passes(self):
        assert _codes(self._d(result_key="synth_out"), self.DEEP) == [
            "nested-synthesize"
        ]

    def test_a_non_object_block_is_a_shape_finding(self):
        d = _good()
        d["states"]["ask"]["synthesize"] = ["x"]
        assert "bad-shape" in _codes(d, self.DEEP)


class TestCompletionKeyNames:
    """``messages_key`` and ``response_format_key`` are internal by design, so
    only a reserved or secret-looking name is refused there."""

    def _with(self, **fields: Any) -> dict[str, Any]:
        d = _good()
        ask = d["states"]["ask"]
        del ask["conversation"]["field_extractions"]
        ask["llm"] = {"response_format_key": "_fmt", **fields}
        return d


class TestACompileMayCallAnExecutableThePolicyLists:
    """The review of 2026-12-18 reopened D-003 of plan 8525c797: ``allowed_executables`` admits a
    ``call`` state, with the rule V7 applies to an envelope. Nothing else a call can carry."""

    def _doc(self, call: dict[str, Any]) -> dict[str, Any]:
        d = _good()
        d["states"]["ask"]["call"] = call
        return d

    def _call_codes(self, call: dict[str, Any], *executables: str) -> list[str]:
        policy = SynthesisPolicy(allowed_executables=frozenset(executables))
        return [
            c
            for c in _codes(self._doc(call), policy)
            if c in {"call-state", "call-setting", "call-key"}
        ]

    def test_an_unlisted_target_is_refused_by_the_default_policy_too(self):
        assert self._call_codes({"target": "helper"}) == ["call-state"]
        assert self._call_codes({"target": "other"}, "helper") == ["call-state"]

    def test_a_secret_looking_input_parameter_is_refused(self):
        call = {"target": "helper", "inputs": {"api_key": {"var": "x"}}}
        assert "call-key" in self._call_codes(call, "helper")

    def test_a_return_key_that_is_internal_is_refused(self):
        call = {"target": "helper", "returns": {"_secret": "answer"}}
        assert "call-key" in self._call_codes(call, "helper")

    def test_a_parallel_state_is_refused_even_when_its_target_is_listed(self):
        d = _good()
        d["states"]["ask"]["parallel"] = {
            "branches": [{"target": "helper"}],
            "on_failure": "done",
        }
        policy = SynthesisPolicy(allowed_executables=frozenset({"helper"}))
        assert "call-state" in _codes(d, policy)
