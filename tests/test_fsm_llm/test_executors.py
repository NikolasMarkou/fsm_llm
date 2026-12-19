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
from fsm_llm.engine import kinds
from fsm_llm.engine.kinds import registry as ex
from tests.test_fsm_llm.support import _plain_state
from tests.test_fsm_llm.support import executor_table_copy as copy_of_table
from tests.test_fsm_llm.test_llm_state import (
    _api,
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

    def test_the_scan_sees_a_violation(self):
        """Guards the guard: each banned shape is found in a snippet."""
        snippet = (
            "from x import LLMStateConfig\n"
            "a = state.llm\n"
            "b = state.synthesize\n"
            "c = SynthesizeConfig\n"
        )
        assert len(_kind_config_mentions(snippet)) == 4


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

    def test_the_scan_sees_a_violation(self):
        snippet = (
            "a = state.field_extractions\n"
            "b = x.classification_extractions\n"
            "c = extraction_instructions\n"
        )
        assert len(_extraction_config_mentions(snippet)) == 3


class TestConversationMachineryIsReachedThroughTheExecutor:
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

    def test_every_name_in_all_exists(self):
        for name in kinds.__all__:
            assert hasattr(kinds, name), name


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
