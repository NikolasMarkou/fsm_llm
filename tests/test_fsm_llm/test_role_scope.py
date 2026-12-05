"""The context scope of a role (plan 32019baf, step 12).

The effective read scope of a conversation state is the INTERSECTION of the ``read_keys`` of its
``context_scope`` and of its role's when both are set, else whichever is set. ``None`` and ``[]``
both mean "not set" (``ContextScope``: "None or [] means all user-visible context"), on the
state and on the role. Two disjoint lists give an empty read set: the prompts see no key. The
rule lives in ONE helper (``MessagePipeline._apply_context_scope``, keyword ``role=``) that every
call site reaches: the reply prompts (and their rejected corrections), field extraction (with
its own ``context_keys`` narrowing after the scope), bulk extraction and the classifier. A role
never widens what the state hides; a pushed child reads its own roles table; a state with no
role is byte-identical (``TestNoRoleBytesAreUnchanged`` of ``test_role_overlay.py``). The
planted-mutant proofs are in the step log.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition, Role
from fsm_llm.engine.turn import MessagePipeline
from fsm_llm.memory import WorkingMemory
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm import role_overlay_corpus as roc

_Echo = roc._echo_class()
_NEVER = [{"description": "never", "logic": {"==": [1, 2]}}]
_KEYS = ("alpha", "beta", "gamma", "delta")
_CONTEXT = {key: f"VAL_{key.upper()}" for key in _KEYS}


def _state(sid: str, **fields: Any) -> dict[str, Any]:
    return {"id": sid, "description": sid, "purpose": sid, **fields}


def _double() -> Any:
    return _Echo([], extraction_data={}, default_response="ok")


def _scoped_fsm(
    state_keys: list[str] | None, role_keys: list[str] | None, **state_fields: Any
) -> dict[str, Any]:
    """``talk`` (state scope ``state_keys``, role ``r`` with scope ``role_keys``) -> ``end``."""
    role: dict[str, Any] = {"persona": "A scoped speaker"}
    if role_keys is not None:
        role["context_scope"] = {"read_keys": role_keys}
    talk = _state(
        "talk",
        role="r",
        response_instructions="Talk",
        transitions=[{"target_state": "end", "description": "x", "conditions": _NEVER}],
        **state_fields,
    )
    if state_keys is not None:
        talk["context_scope"] = {"read_keys": state_keys}
    return {
        "name": "Scoped",
        "description": "A state scope and a role scope",
        "initial_state": "talk",
        "roles": {"r": role},
        "states": {"talk": talk, "end": _state("end", response_instructions="Bye")},
    }


def _seen(text: str) -> set[str]:
    """The context keys whose value marker appears in *text*."""
    return {key for key, value in _CONTEXT.items() if value in text}


_MATRIX = [
    # (state read_keys, role read_keys, the keys the prompts see)
    (None, None, {"alpha", "beta", "gamma", "delta"}),
    (["alpha", "beta"], None, {"alpha", "beta"}),
    (None, ["beta", "gamma"], {"beta", "gamma"}),
    (["alpha", "beta"], ["beta", "gamma"], {"beta"}),
    (["alpha", "beta", "gamma"], ["gamma", "beta", "delta"], {"beta", "gamma"}),
    # the role never widens what the state hides
    (["alpha"], ["alpha", "beta", "gamma", "delta"], {"alpha"}),
    # disjoint: an empty read set (nothing is read, nothing falls back to everything)
    (["alpha"], ["gamma"], set()),
    # a role key the context does not hold: still an empty read set
    (None, ["not_in_context"], set()),
    # `[]` is "not set", on the state and on the role
    ([], ["gamma"], {"gamma"}),
    (["alpha", "beta"], [], {"alpha", "beta"}),
    ([], [], {"alpha", "beta", "gamma", "delta"}),
]


class TestTheReplyPromptReadsTheEffectiveScope:
    @pytest.mark.parametrize(("state_keys", "role_keys", "expected"), _MATRIX)
    def test_the_greeting_and_the_reply_see_the_intersection(
        self,
        state_keys: list[str] | None,
        role_keys: list[str] | None,
        expected: set[str],
    ) -> None:
        llm = _double()
        api = API.from_definition(_scoped_fsm(state_keys, role_keys), llm_interface=llm)
        cid, _ = api.start_conversation(initial_context=dict(_CONTEXT))
        api.converse("hello", cid)
        prompts = [r.system_prompt for m, r in llm.call_history if "generate" in m]
        assert len(prompts) == 2
        for prompt in prompts:
            assert _seen(prompt) == expected

    def test_the_stream_sees_the_same(self) -> None:
        llm = _double()
        api = API.from_definition(
            _scoped_fsm(["alpha", "beta"], ["beta", "gamma"]), llm_interface=llm
        )
        cid, _ = api.start_conversation(initial_context=dict(_CONTEXT))
        llm.call_history.clear()
        "".join(api.converse_stream("hello", cid))
        (prompt,) = [
            r.system_prompt for m, r in llm.call_history if m.endswith("_stream")
        ]
        assert _seen(prompt) == {"beta"}

    def test_a_state_with_no_role_keeps_its_own_scope_alone(self) -> None:
        definition = _scoped_fsm(["alpha", "beta"], ["gamma"])
        del definition["roles"]
        del definition["states"]["talk"]["role"]
        llm = _double()
        api = API.from_definition(definition, llm_interface=llm)
        api.start_conversation(initial_context=dict(_CONTEXT))
        (prompt,) = [r.system_prompt for m, r in llm.call_history]
        assert _seen(prompt) == {"alpha", "beta"}

    def test_working_memory_buffers_merge_as_before_and_the_scope_applies_to_them(
        self,
    ) -> None:
        def seen(role_keys: list[str] | None) -> set[str]:
            llm = _double()
            api = API.from_definition(_scoped_fsm(None, role_keys), llm_interface=llm)
            cid, _ = api.start_conversation(initial_context={"alpha": "VAL_ALPHA"})
            memory = WorkingMemory()
            memory.set("scratch", "beta", "VAL_BETA")
            api.fsm_manager.instances[cid].context.working_memory = memory
            llm.call_history.clear()
            api.converse("hello", cid)
            (prompt,) = [r.system_prompt for m, r in llm.call_history]
            return _seen(prompt)

        assert seen(None) == {"alpha", "beta"}  # the buffer merges in, unscoped
        assert seen(["beta"]) == {
            "beta"
        }  # a buffer key may be read through a role scope
        assert seen(["alpha"]) == {"alpha"}  # and one the scope omits is hidden


class TestTheOneHelper:
    @staticmethod
    def _state_and_role(
        state_keys: list[str] | None, role_keys: list[str] | None
    ) -> tuple[Any, Role]:
        definition = FSMDefinition.model_validate(_scoped_fsm(state_keys, role_keys))
        return definition.states["talk"], definition.roles["r"]

    def test_the_helper_takes_the_role_and_a_call_with_no_role_is_as_before(
        self,
    ) -> None:
        state, role = self._state_and_role(["alpha", "beta"], ["beta", "gamma"])
        context = dict(_CONTEXT)
        scoped = MessagePipeline._apply_context_scope
        assert scoped(context, state, "c") == {"alpha": "VAL_ALPHA", "beta": "VAL_BETA"}
        assert scoped(context, state, "c", role=None) == scoped(context, state, "c")
        assert scoped(context, state, "c", role=role) == {"beta": "VAL_BETA"}
        # `context_keys` narrows AFTER the intersection and never widens it
        assert scoped(context, state, "c", ["alpha", "beta"], role=role) == {
            "beta": "VAL_BETA"
        }
        assert scoped(context, state, "c", ["alpha", "gamma"], role=role) == {}

    def test_a_scope_free_state_and_role_return_the_context_itself(self) -> None:
        state, role = self._state_and_role(None, None)
        context = dict(_CONTEXT)
        assert (
            MessagePipeline._apply_context_scope(context, state, "c", role=role)
            is context
        )

    @staticmethod
    def _engine_files_naming_the_scope(root: Any) -> list[str]:
        """Posix paths, relative to ``root``, of the files under an ``engine`` folder that read
        ``role.context_scope`` (no separator assumption: ``Path`` parts, never a string split)."""
        import re

        return [
            path.relative_to(root).as_posix()
            for path in sorted(root.rglob("*.py"))
            if re.search(r"role\.context_scope", path.read_text(encoding="utf-8"))
            and "engine" in path.relative_to(root).parts[:-1]
        ]

    def test_the_intersection_is_written_once(self) -> None:
        from pathlib import PurePosixPath

        import fsm_llm

        root = Path(fsm_llm.__file__).resolve().parent
        hits = self._engine_files_naming_the_scope(root)
        assert hits, "the scan found no source file: it walked the wrong root"
        assert [PurePosixPath(p).name for p in hits] == ["pass2.py"]

    def test_the_scan_sees_a_second_writer(self, tmp_path: Path) -> None:
        """Kills: a scan that finds nothing on every platform (a path split on one separator)
        or one that cannot tell a second copy of the rule from the first."""
        pkg = tmp_path / "engine" / "turn"
        pkg.mkdir(parents=True)
        (pkg / "pass2.py").write_text("x = role.context_scope\n", encoding="utf-8")
        assert self._engine_files_naming_the_scope(tmp_path) == ["engine/turn/pass2.py"]
        (pkg / "copy.py").write_text("y = role.context_scope\n", encoding="utf-8")
        assert self._engine_files_naming_the_scope(tmp_path) == [
            "engine/turn/copy.py",
            "engine/turn/pass2.py",
        ]


def _field(name: str, **extra: Any) -> dict[str, Any]:
    return {
        "field_name": name,
        "field_type": "str",
        "extraction_instructions": f"the {name}",
        **extra,
    }


class TestTheExtractionPathsObeyIt:
    def test_field_extraction_with_and_without_its_own_context_keys(self) -> None:
        definition = _scoped_fsm(
            ["alpha", "beta", "gamma"],
            ["beta", "gamma", "delta"],
            field_extractions=[
                _field("plain"),
                _field("narrow", context_keys=["alpha", "beta"]),
                _field("wide", context_keys=["alpha", "beta", "gamma", "delta"]),
            ],
        )
        llm = _double()
        api = API.from_definition(definition, llm_interface=llm)
        cid, _ = api.start_conversation(initial_context=dict(_CONTEXT))
        llm.call_history.clear()
        api.converse("hello", cid)
        seen = {
            r.field_name: _seen(r.system_prompt)
            for m, r in llm.call_history
            if m == "extract_field"
        }
        assert seen["plain"] == {"beta", "gamma"}
        assert seen["narrow"] == {"beta"}
        assert seen["wide"] == {"beta", "gamma"}

    def test_a_role_scope_alone_narrows_field_extraction(self) -> None:
        definition = _scoped_fsm(None, ["delta"], field_extractions=[_field("plain")])
        llm = _double()
        api = API.from_definition(definition, llm_interface=llm)
        cid, _ = api.start_conversation(initial_context=dict(_CONTEXT))
        llm.call_history.clear()
        api.converse("hello", cid)
        (request,) = [r for m, r in llm.call_history if m == "extract_field"]
        assert _seen(request.system_prompt) == {"delta"}

    def test_the_bulk_extraction_of_a_step_without_a_message_obeys_it(self) -> None:
        definition = _scoped_fsm(
            ["alpha", "beta"],
            ["beta", "gamma"],
            extraction_instructions="Extract the topic",
            required_context_keys=["topic"],
        )
        llm = _double()
        api = API.from_definition(definition, llm_interface=llm)
        cid, _ = api.start_conversation(initial_context=dict(_CONTEXT))
        llm.call_history.clear()
        api.advance(cid)
        bulk = [r for m, r in llm.call_history if m == "extract_bulk_data"]
        assert bulk, "the step made no bulk call"
        for request in bulk:
            assert _seen(request.system_prompt) == {"beta"}

    def test_the_classifier_snapshot_is_scoped_by_the_intersection_then_narrowed(
        self,
    ) -> None:
        classification = {
            "field_name": "mood",
            "intents": [
                {"name": "happy", "description": "glad"},
                {"name": "sad", "description": "unhappy"},
            ],
            "fallback_intent": "sad",
            "confidence_threshold": 0.5,
        }
        for field_keys, expected in (
            (None, {"beta", "gamma"}),
            (["alpha", "beta"], {"beta"}),
            (["delta"], set()),
        ):
            entry = dict(classification)
            if field_keys is not None:
                entry["context_keys"] = field_keys
            llm = _double()
            api = API.from_definition(
                _scoped_fsm(
                    ["alpha", "beta", "gamma"],
                    ["beta", "gamma", "delta"],
                    classification_extractions=[entry],
                ),
                llm_interface=llm,
            )
            cid, _ = api.start_conversation(initial_context=dict(_CONTEXT))
            api.converse("hello", cid)
            metadata = api.fsm_manager.get_complete_conversation(cid)["metadata"]
            record = metadata["classification_results"]["mood"]
            if (
                field_keys is not None
            ):  # the record holds a snapshot only for `context_keys`
                assert set(record["context_snapshot"]) & set(_KEYS) == expected
            # and the classifier request itself saw only those keys
            sent = [r for m, r in llm.call_history if m == "complete"]
            assert sent
            assert all(
                _seen(kc._canonical(r.model_dump(mode="json"))) == expected
                for r in sent
            )

    def test_the_tie_break_classifier_sees_the_scoped_context(self) -> None:
        definition = _scoped_fsm(["alpha", "beta"], ["beta", "gamma"])
        definition["states"]["talk"]["transitions"] = [
            {"target_state": "left", "description": "left", "priority": 100},
            {"target_state": "right", "description": "right", "priority": 100},
        ]
        for name in ("left", "right"):
            definition["states"][name] = _state(name, response_instructions=name)
        del definition["states"]["end"]
        llm = _double()
        api = API.from_definition(definition, llm_interface=llm)
        cid, _ = api.start_conversation(initial_context=dict(_CONTEXT))
        llm.call_history.clear()
        api.converse("hello", cid)
        sent = [r for m, r in llm.call_history if m == "complete"]
        assert sent, "the tie never reached the classifier"
        for request in sent:
            assert _seen(kc._canonical(request.model_dump(mode="json"))) == {"beta"}


class TestAPushedChildReadsItsOwnRoleScope:
    @staticmethod
    def _child(role_keys: list[str] | None) -> dict[str, Any]:
        return {
            "name": "Kid",
            "description": "A child with its own roles table",
            "initial_state": "kid",
            "roles": {"r": {"context_scope": {"read_keys": role_keys}}},
            "states": {
                "kid": _state(
                    "kid",
                    role="r",
                    response_instructions="Kid reply",
                    transitions=[
                        {
                            "target_state": "done",
                            "description": "x",
                            "conditions": _NEVER,
                        }
                    ],
                ),
                "done": _state("done", response_instructions="Done"),
            },
        }

    def test_the_child_scope_of_the_same_role_name_is_the_childs(self) -> None:
        llm = _double()
        api = API.from_definition(_scoped_fsm(None, ["alpha"]), llm_interface=llm)
        cid, _ = api.start_conversation(initial_context=dict(_CONTEXT))
        llm.call_history.clear()
        api.push_fsm(cid, self._child(["gamma"]), shared_context_keys=list(_KEYS))
        api.converse("to the kid", cid)
        prompts = [r.system_prompt for m, r in llm.call_history if "generate" in m]
        assert len(prompts) == 2
        for prompt in prompts:
            assert _seen(prompt) == {"gamma"}  # never the parent's {"alpha"}
