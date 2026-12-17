"""State executors and kind dispatch in the turn pipeline (plan d454fd62 steps 53 and 80).

Row 0.14: the turn pipeline has no kind-specific branch. At the one Pass-1 seam
it asks ``fsm_llm.engine.kinds.executor_for(state)`` for the executor of the
state's kind. These tests pin the AST ban (no kind config read in the engine
files, and since step 80 no conversation extraction config read in
``engine/turn/``), the executor table (an unregistered kind is passive: the conversation
executor), the three hooks (``extract``, ``cleans_extracted``,
``after_transition``) and the dispatch through a real turn. The byte equality of
every request and result is held by ``test_kind_equality.py`` and
``test_llm_state.py``; this file only adds what the move is about.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import fsm_llm
from fsm_llm.core import state_kinds as sk
from fsm_llm.core.definitions import DataExtractionResponse
from fsm_llm.engine import kinds
from fsm_llm.engine.kinds import registry as ex
from fsm_llm.testing import final_reply
from tests.test_fsm_llm.support import _plain_state
from tests.test_fsm_llm.support import executor_table_copy as copy_of_table
from tests.test_fsm_llm.test_llm_state import (
    _RESULT,
    _api,
    _context,
    _ScriptedLLM,
    _start,
    _to_call_model,
    _tool_fsm,
)

_SRC = Path(fsm_llm.__file__).parent
# Every module of the turn pipeline package (step 79 split the old pipeline.py), found on
# disk so a module added later is scanned too; ``test_the_turn_scan_sees_the_whole_package``
# pins that the list is not a facade alone.
_TURN_FILES = tuple(
    sorted(
        p.relative_to(_SRC).as_posix() for p in (_SRC / "engine" / "turn").glob("*.py")
    )
)
# Every module of the kind executors package (step 80), found on disk.
_KINDS_FILES = tuple(
    sorted(
        p.relative_to(_SRC).as_posix()
        for p in (_SRC / "engine" / "kinds").rglob("*.py")
    )
)
# Every module of the API package (step 81 split the old api.py), found on disk.
_API_FILES = tuple(
    sorted(
        p.relative_to(_SRC).as_posix() for p in (_SRC / "engine" / "api").glob("*.py")
    )
)
_ENGINE_FILES = (
    *_TURN_FILES,
    # the kind executors package, except the completion executor, which IS the completion
    # kind's code (the conversation machinery was under this ban while it sat in engine/turn/)
    *(name for name in _KINDS_FILES if name != "engine/kinds/llm.py"),
    *_API_FILES,
    "engine/fsm/helpers.py",
    "engine/fsm/manager.py",
    "engine/fsm/snapshots.py",
    "engine/fsm/starts.py",
    "engine/fsm/turns.py",
    "core/verify/flow.py",
    "synthesis/dryrun.py",
)
_BANNED_ATTRIBUTES = {"llm", "synthesize"}
_BANNED_NAMES = {"LLMStateConfig", "SynthesizeConfig"}


def _kind_config_mentions(source: str) -> list[str]:
    """Every read of a kind config in *source*: `.llm`, `.synthesize`, or
    a name or import of `LLMStateConfig` / `SynthesizeConfig`."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in _BANNED_ATTRIBUTES:
            found.append(f"line {node.lineno}: .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in _BANNED_NAMES:
            found.append(f"line {node.lineno}: {node.id}")
        elif isinstance(node, ast.alias) and node.name in _BANNED_NAMES:
            found.append(f"import {node.name}")
    return found


_COMPLETION = {"tools": [{"type": "function", "function": {"name": "f"}}]}


class TestNoKindBranchInTheEngine:
    """The roadmap done-when: the pipeline and the files around it read no kind
    config; only an executor (or a registry hook) does."""

    def test_the_file_reads_no_kind_config(self, subtests):
        for name in _ENGINE_FILES:
            with subtests.test(name=name):
                source = (_SRC / name).read_text(encoding="utf-8")
                assert _kind_config_mentions(source) == []

    def test_the_turn_scan_sees_the_whole_package(self):
        """Guards the derivation: an empty or facade-only list would make the scan
        above vacuous (the pipeline is 8 modules since step 80 moved the conversation
        machinery out, the facade holds none of the code)."""
        names = {Path(n).name for n in _TURN_FILES}
        assert len(_TURN_FILES) >= 8
        assert {
            "message_pipeline.py",
            "driver.py",
            "pass1.py",
            "transitions.py",
            "pass2.py",
            "records.py",
            "surface.py",
        } <= names

    def test_the_api_scan_sees_the_whole_package(self):
        """Guards the derivation: the API is 8 modules since step 81 (the facade holds
        none of the code), so a facade-only list would make the scan vacuous."""
        names = {Path(n).name for n in _API_FILES}
        assert len(_API_FILES) >= 8
        assert {
            "conversation.py",
            "run.py",
            "stack.py",
            "lifecycle.py",
            "sessions.py",
            "helpers.py",
            "surface.py",
        } <= names

    def test_the_scan_sees_a_violation(self):
        """Guards the guard: each banned shape is found in a snippet."""
        snippet = (
            "from x import LLMStateConfig\n"
            "a = state.llm\n"
            "b = state.synthesize\n"
            "c = SynthesizeConfig\n"
        )
        assert len(_kind_config_mentions(snippet)) == 4

    def test_the_completion_turn_left_the_pipeline(self):
        from fsm_llm.engine.turn.message_pipeline import MessagePipeline

        assert not hasattr(MessagePipeline, "_execute_completion_turn")
        assert hasattr(ex.LLMExecutor, "turn")


# The conversation Pass-1 machinery (step 56, D-015; moved into
# ``engine/kinds/conversation/`` at step 80, D-030): the real bodies the conversation
# executor owns, bound to one pipeline's services by ``ConversationPass1``. ONE path reaches
# them: ``ConversationExecutor`` (``conversation/executor.py``). Do NOT call one from the
# kind-agnostic part of the pipeline: that re-introduces a conversation branch at the seam
# the executors exist to own.
_CONVERSATION_PASS_1 = frozenset(
    {
        "_extract_after_transition",
        "_aextract_after_transition",
        "_execute_data_extraction",
        "_aexecute_data_extraction",
        "_build_field_configs_from_state",
        "_abulk_extract_from_instructions",
        "_aexecute_field_extractions",
        "_validate_field_extraction",
        "_aexecute_classification_extractions",
        "_handler_only_keys",
    }
)
_CONVERSATION_DIR = "engine/kinds/conversation/"
_EXTRACTION_CONFIG = {
    "field_extractions",
    "classification_extractions",
    "extraction_instructions",
}


_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _readers_of(source: str, names: frozenset[str]) -> dict[str, set[str]]:
    """``{method: names it reads}``: every method of ``MessagePipeline`` or of one of its
    mixins (``<Group>Mixin``, step 79) in *source* that reaches one of *names* through
    ``self.<name>``; a read at module level or in another class is keyed ``"<module>"``."""
    found: dict[str, set[str]] = {}
    tree = ast.parse(source)
    for top in tree.body:
        owners = (
            [(f.name, f) for f in top.body if isinstance(f, _DEFS)]
            if isinstance(top, ast.ClassDef)
            and (top.name == "MessagePipeline" or top.name.endswith("Mixin"))
            else [("<module>", top)]
        )
        for owner, node in owners:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in names:
                    found.setdefault(owner, set()).add(sub.attr)
    return found


def _extraction_config_mentions(source: str) -> list[str]:
    """Every read of a conversation extraction config in *source*: an attribute or a name
    ``field_extractions``, ``classification_extractions`` or ``extraction_instructions``."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in _EXTRACTION_CONFIG:
            found.append(f"line {node.lineno}: .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in _EXTRACTION_CONFIG:
            found.append(f"line {node.lineno}: {node.id}")
    return found


class TestNoConversationExtractionInTheTurn:
    """Step 80 (D-004 stage 2): the conversation executor OWNS its Pass 1, so the turn
    pipeline holds no conversation extraction method and reads no extraction config."""

    def test_the_turn_module_reads_no_extraction_config(self, subtests):
        for name in _TURN_FILES:
            with subtests.test(name=name):
                source = (_SRC / name).read_text(encoding="utf-8")
                assert _extraction_config_mentions(source) == []

    def test_the_turn_defines_no_conversation_pass_1_method(self):
        defined: dict[str, list[str]] = {}
        for name in _TURN_FILES:
            tree = ast.parse((_SRC / name).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, _DEFS) and node.name in _CONVERSATION_PASS_1:
                    defined.setdefault(name, []).append(node.name)
        assert defined == {}

    def test_the_machinery_is_defined_in_the_conversation_package(self):
        defined = set()
        for name in _KINDS_FILES:
            if not name.startswith(_CONVERSATION_DIR):
                continue
            tree = ast.parse((_SRC / name).read_text(encoding="utf-8"))
            defined |= {node.name for node in ast.walk(tree) if isinstance(node, _DEFS)}
        assert _CONVERSATION_PASS_1 <= defined

    def test_the_scan_sees_a_violation(self):
        snippet = (
            "a = state.field_extractions\n"
            "b = x.classification_extractions\n"
            "c = extraction_instructions\n"
        )
        assert len(_extraction_config_mentions(snippet)) == 3


class TestConversationMachineryIsReachedThroughTheExecutor:
    def test_the_kind_agnostic_pipeline_never_calls_it(self):
        outside = {}
        for name in _TURN_FILES:
            readers = _readers_of(
                (_SRC / name).read_text(encoding="utf-8"), _CONVERSATION_PASS_1
            )
            if readers:
                outside[name] = {owner: sorted(n) for owner, n in readers.items()}
        assert outside == {}

    def test_no_other_module_reads_it(self):
        readers = {
            str(p.relative_to(_SRC)): _readers_of(
                p.read_text(encoding="utf-8"), _CONVERSATION_PASS_1
            )
            for p in _SRC.rglob("*.py")
            if not p.relative_to(_SRC).as_posix().startswith(_CONVERSATION_DIR)
        }
        assert {path: found for path, found in readers.items() if found} == {}

    def test_the_conversation_executor_is_the_reader(self):
        readers = _readers_of(
            (_SRC / _CONVERSATION_DIR / "executor.py").read_text(encoding="utf-8"),
            _CONVERSATION_PASS_1,
        )
        assert readers == {
            "<module>": {
                "_execute_data_extraction",
                "_aexecute_data_extraction",
                "_extract_after_transition",
                "_aextract_after_transition",
            }
        }

    def test_the_scan_sees_a_violation(self):
        snippet = (
            "class MessagePipeline:\n"
            "    def _run_turn(self):\n"
            "        return self._execute_data_extraction()\n"
            "    async def _execute_data_extraction(self):\n"
            "        return await self._abulk_extract_from_instructions()\n"
        )
        assert _readers_of(snippet, _CONVERSATION_PASS_1) == {
            "_run_turn": {"_execute_data_extraction"},
            "_execute_data_extraction": {"_abulk_extract_from_instructions"},
        }

    def test_the_scan_reads_the_mixins_of_the_pipeline(self):
        """The turn pipeline is mixins (step 79): a method of a ``<Group>Mixin`` class is
        keyed by its own name, so a kind-agnostic mixin method that calls the
        conversation machinery is reported (not hidden under ``<module>``)."""
        snippet = (
            "class DriverMixin:\n"
            "    def _run_turn(self):\n"
            "        return self._execute_data_extraction()\n"
            "class ConversationBulkMixin:\n"
            "    def _abulk_extract_from_instructions(self):\n"
            "        return self._handler_only_keys()\n"
        )
        assert _readers_of(snippet, _CONVERSATION_PASS_1) == {
            "_run_turn": {"_execute_data_extraction"},
            "_abulk_extract_from_instructions": {"_handler_only_keys"},
        }

    def test_the_executor_is_bound_to_the_services_of_the_calling_pipeline(self):
        """``ConversationExecutor`` is a shared singleton: each call builds the machinery
        over the ``pipeline`` it was given (two pipelines never share services)."""
        from fsm_llm.engine.kinds.conversation.executor import ConversationPass1

        first, second = SimpleNamespace(name="a"), SimpleNamespace(name="b")
        assert ConversationPass1(first)._services is first  # type: ignore[arg-type]
        assert ConversationPass1(second)._services is second  # type: ignore[arg-type]


class TestExecutorModule:
    def _imports(self, name: str) -> list[str]:
        tree = ast.parse((_SRC / name).read_text(encoding="utf-8"))
        found: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                found.append(("." * node.level) + (node.module or ""))
        return found

    def test_the_package_holds_the_expected_modules(self):
        assert {
            "engine/kinds/__init__.py",
            "engine/kinds/base.py",
            "engine/kinds/llm.py",
            "engine/kinds/records.py",
            "engine/kinds/registry.py",
            "engine/kinds/services.py",
            "engine/kinds/conversation/__init__.py",
            "engine/kinds/conversation/executor.py",
            "engine/kinds/conversation/bulk.py",
            "engine/kinds/conversation/extraction.py",
            "engine/kinds/conversation/fields.py",
            "engine/kinds/conversation/classification.py",
            "engine/kinds/conversation/post_transition.py",
        } <= set(_KINDS_FILES)

    def test_it_never_imports_the_turn_or_anything_above_it(self, subtests):
        """The pipeline imports the executors; an import back (even under
        ``TYPE_CHECKING``, which the import-linter contract does not see) is a cycle."""
        for name in _KINDS_FILES:
            with subtests.test(name=name):
                forbidden = {
                    "turn",
                    "pipeline",
                    "api",
                    "session",
                    "fsm",
                }
                for imported in self._imports(name):
                    parts = imported.lstrip(".").split(".")
                    assert not (set(parts) & forbidden), (name, imported)
                    assert imported.split(".")[0] in {"", "fsm_llm"} | set(
                        __import__("sys").stdlib_module_names
                    ) | {"pydantic"} or imported.startswith("."), (name, imported)

    def test_the_package_init_does_not_load_it(self):
        tree = ast.parse((_SRC / "__init__.py").read_text(encoding="utf-8"))
        names = {
            node.module or ""
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        }
        assert not any("executors" in n or "kinds" in n for n in names)

    def test_every_name_in_all_exists(self):
        for name in kinds.__all__:
            assert hasattr(kinds, name), name

    def test_the_old_module_is_gone(self):
        import importlib

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("fsm_llm.executors")


class TestExecutorTable:
    def test_each_kind_has_its_executor(self):
        assert type(ex.executor_for(_plain_state())) is ex.ConversationExecutor
        assert type(ex.executor_for(_plain_state(llm=_COMPLETION))) is ex.LLMExecutor

    def test_cleans_extracted_is_false_only_for_completion(self):
        assert ex.ConversationExecutor().cleans_extracted is True
        assert ex.LLMExecutor().cleans_extracted is False

    def test_a_kind_without_an_executor_runs_as_conversation(self, monkeypatch):
        marker = sk.KindSpec(name="marker", config_field="marker")
        monkeypatch.setattr(sk, "KINDS", (*sk.KINDS, marker))
        state = SimpleNamespace(llm=None, marker={"x": 1})
        assert sk.kind_of(state).name == "marker"
        assert type(ex.executor_for(state)) is ex.ConversationExecutor

    def test_register_executor_adds_and_replaces(self, monkeypatch):
        monkeypatch.setattr(ex, "_EXECUTORS", copy_of_table())
        marker = sk.KindSpec(name="marker", config_field="marker")
        monkeypatch.setattr(sk, "KINDS", (*sk.KINDS, marker))
        state = SimpleNamespace(llm=None, marker={"x": 1})
        mine = ex.StateExecutor()
        ex.register_executor("marker", mine)
        assert ex.executor_for(state) is mine
        other = ex.StateExecutor()
        ex.register_executor("marker", other)
        assert ex.executor_for(state) is other

    def test_the_base_hooks(self):
        base = ex.StateExecutor()
        assert base.cleans_extracted is True
        with pytest.raises(NotImplementedError):
            base.extract(None, None, "m", "c", _plain_state())  # type: ignore[arg-type]
        response = DataExtractionResponse(extracted_data={}, confidence=1.0)
        # after_transition of the base (and of completion) runs nothing: a
        # pipeline of None would raise on any call.
        for executor in (base, ex.LLMExecutor()):
            assert (
                executor.after_transition(
                    None,
                    None,
                    "m",
                    "c",
                    response,
                    "a",
                    _plain_state(),  # type: ignore[arg-type]
                )
                is None
            )


class _Recorder(ex.LLMExecutor):
    """The real completion executor, recording each hook call."""

    def __init__(self, log: list[tuple[str, str]], cleans: bool = False) -> None:
        self.log = log
        self.cleans_extracted = cleans

    def extract(self, pipeline, instance, user_message, conversation_id, state):
        self.log.append(("extract", state.id))
        return super().extract(pipeline, instance, user_message, conversation_id, state)

    def after_transition(self, *args):
        self.log.append(("after_transition", args[-1].id))
        return super().after_transition(*args)


class TestDispatchThroughATurn:
    def _run(self, monkeypatch, executor, replies):
        monkeypatch.setattr(ex, "_EXECUTORS", copy_of_table())
        ex.register_executor("llm", executor)
        llm = _ScriptedLLM(*replies)
        api = _api(_tool_fsm(), llm)
        conv_id = _start(api)
        _to_call_model(api, conv_id)
        return api, conv_id

    def test_the_pipeline_asks_the_state_kind_executor(self, monkeypatch):
        log: list[tuple[str, str]] = []
        api, conv_id = self._run(monkeypatch, _Recorder(log), [final_reply("5")])
        # arriving in the completion state runs the NEW state's after_transition
        # and no call; the next turn runs its extract.
        assert log == [("after_transition", "call_model")]
        api.advance(conv_id)
        assert log == [
            ("after_transition", "call_model"),
            ("extract", "call_model"),
        ]
        assert _context(api, conv_id)[_RESULT]["text"] == "5"

    def test_the_flag_decides_whether_the_result_is_cleaned(self, monkeypatch):
        """D-021: the completion result commits as is (a None text survives);
        an executor that cleans drops it, which is the only difference."""
        reply = final_reply(None)
        api, conv_id = self._run(monkeypatch, _Recorder([], cleans=False), [reply])
        api.advance(conv_id)
        assert "text" in _context(api, conv_id)[_RESULT]
        assert _context(api, conv_id)[_RESULT]["text"] is None

        api, conv_id = self._run(monkeypatch, _Recorder([], cleans=True), [reply])
        api.advance(conv_id)
        assert "text" not in _context(api, conv_id)[_RESULT]

    def test_a_cut_completion_reply_is_recorded_by_the_executor(self, monkeypatch):
        api, conv_id = self._run(
            monkeypatch,
            ex.LLMExecutor(),
            [final_reply("part", finish_reason="length")],
        )
        api.advance(conv_id)
        assert _context(api, conv_id)["_cut_off"] == {"fields": [_RESULT]}


class TestCompletionExecutorNeedsACompletionConfig:
    """Review gate 1, concern 15: an explicit error, never ``assert`` (which
    ``python -O`` strips and which would then fail one line later with an
    ``AttributeError``)."""

    def test_a_state_without_a_completion_config_raises_fsm_error(self):
        from fsm_llm.core.definitions import FSMError

        with pytest.raises(FSMError, match="state 's' has none"):
            ex.LLMExecutor().extract(
                SimpleNamespace(llm_interface=None),
                None,  # type: ignore[arg-type]
                "m",
                "c",
                _plain_state(),
            )

    def test_the_failure_makes_no_call_and_writes_nothing(self):
        from fsm_llm.core.definitions import FSMError

        instance = SimpleNamespace(last_extraction_response="untouched")
        pipeline = SimpleNamespace(llm_interface=None)
        with pytest.raises(FSMError):
            ex.LLMExecutor().extract(
                pipeline,
                instance,  # type: ignore[arg-type]
                "m",
                "c",
                _plain_state(),
            )
        assert instance.last_extraction_response == "untouched"

    def test_the_module_has_no_assert_statement(self, subtests):
        for name in _KINDS_FILES:
            with subtests.test(name=name):
                tree = ast.parse((_SRC / name).read_text(encoding="utf-8"))
                assert [
                    n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)
                ] == []


def _completion_into_a_field_extracting_conversation_state() -> dict[str, Any]:
    fsm = _tool_fsm()
    fsm["states"]["done"] = {
        **fsm["states"]["done"],
        "response_instructions": "Tell the user the answer.",
        "field_extractions": [
            {
                "field_name": "city",
                "field_type": "str",
                "extraction_instructions": "The city the user lives in",
            }
        ],
    }
    return fsm


class TestPostTransitionExtractionBelongsToTheTargetKind:
    """Review gate 1, concern 14: ``after_transition`` is the TARGET state's
    executor's. A completion state that transitions into a conversation state
    hands the same user message to that state's extraction; dispatching by the
    SOURCE state's executor (the completion one, a no-op here) would leave
    ``city`` unset while 500 other tests still pass."""

    def test_a_completion_state_into_a_conversation_state_extracts_for_the_target(
        self,
    ):
        from fsm_llm.testing import ScriptedLLM

        llm = ScriptedLLM(
            [final_reply("Noted.")],
            default_response="Thanks.",
            extraction_data={"city": "Paris"},
        )
        api = _api(_completion_into_a_field_extracting_conversation_state(), llm)
        conv_id = _start(api)
        _to_call_model(api, conv_id)
        api.converse("I live in Paris", conv_id)
        assert api.get_current_state(conv_id) == "done"
        assert _context(api, conv_id)["city"] == "Paris"
        extraction = llm.calls("extract_field") + llm.calls("extract_bulk_data")
        assert len(extraction) >= 1
        llm.assert_exhausted()

    def test_the_source_completion_state_runs_no_field_extraction_itself(self):
        from fsm_llm.testing import ScriptedLLM

        llm = ScriptedLLM([final_reply("Noted.")], default_response="Thanks.")
        api = _api(_completion_into_a_field_extracting_conversation_state(), llm)
        conv_id = _start(api)
        _to_call_model(api, conv_id)
        api.converse("I live in Paris", conv_id)
        # no extraction was scripted: the only extraction is the target's, and
        # it fails softly (logged, swallowed), so the city stays unset
        assert "city" not in _context(api, conv_id)


def test_a_record_kind_refuses_a_state_with_no_config_in_its_own_words() -> None:
    from fsm_llm.core.definitions import FSMError, State
    from fsm_llm.engine.kinds.call import CallExecutor
    from fsm_llm.engine.kinds.parallel import ParallelExecutor
    from fsm_llm.engine.kinds.wait import WaitExecutor

    bare = State(id="bare", description="d", purpose="p")
    tail = " config; state 'bare' has none"
    for executor, extract, arrive in (
        (
            CallExecutor(),
            "CallExecutor.extract needs a state with a call",
            "CallExecutor.after_transition needs a state with a call",
        ),
        (
            ParallelExecutor(),
            "ParallelExecutor needs a state with a parallel",
            "ParallelExecutor needs a state with a parallel",
        ),
        (
            WaitExecutor(),
            "WaitExecutor needs a state with a wait",
            "WaitExecutor needs a state with a wait",
        ),
    ):
        with pytest.raises(FSMError) as first:
            executor.extract(None, None, "hi", "c", bare)
        with pytest.raises(FSMError) as second:
            executor.after_transition(None, None, "hi", "c", None, None, bare)
        assert str(first.value) == extract + tail
        assert str(second.value) == arrive + tail
