"""Contract of the promoted doubles `MockLLM2Interface` and `PromptGroundedLLM`.

Step 22 of plan d454fd62 moved both classes out of `tests/conftest.py` into
`fsm_llm.testing` (step 26 then moved every importer to the public module). The move is byte-equivalent apart from one dead parameter
(`MockLLM2Interface(transition_target=)`, stored and never read), so these tests
pin what the repo's own tests rely on: mutable attributes, subclassing,
`call_history.clear()`, the cut-off flags, evidence grounding, bulk quoting and
`complete` raising. `TestPromptGroundedLLM` in
`tests/test_fsm_llm_agents/test_grounded_patterns.py` stays the second oracle.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import pytest

import fsm_llm.testing as public
import tests.conftest as conftest
from fsm_llm import API
from fsm_llm.aio import iterate_sync, run_sync
from fsm_llm.core.definitions import (
    BulkExtractionRequest,
    CompletionRequest,
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    FSMDefinition,
    LLMResponseError,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.llm import LLMInterface, implements_complete
from fsm_llm.testing import MockLLM2Interface, PromptGroundedLLM, ScriptedLLM
from tests.test_fsm_llm_regression.workflow_support import passthrough_env

_REPO = Path(__file__).resolve().parents[2]


def _field(name: str = "city", **overrides: object) -> FieldExtractionRequest:
    fields: dict[str, object] = {
        "system_prompt": "extract",
        "user_message": "hello",
        "field_name": name,
    }
    fields.update(overrides)
    return FieldExtractionRequest.model_validate(fields)


def _reply(system_prompt: str = "reply") -> ResponseGenerationRequest:
    return ResponseGenerationRequest(system_prompt=system_prompt, user_message="hi")


def _bulk(system_prompt: str, user_message: str = "hi") -> BulkExtractionRequest:
    return BulkExtractionRequest(system_prompt=system_prompt, user_message=user_message)


def _two_state_fsm() -> dict:
    return {
        "name": "doubles_probe",
        "description": "start asks for a name, done ends",
        "initial_state": "start",
        "states": {
            "start": {
                "id": "start",
                "description": "ask",
                "conversation": {
                    "purpose": "collect the name",
                    "required_context_keys": ["user_name"],
                    "response_instructions": "Ask for the name",
                },
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "name known",
                        "priority": 100,
                        "conditions": [
                            {
                                "description": "name present",
                                "requires_context_keys": ["user_name"],
                            }
                        ],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "end",
                "conversation": {
                    "purpose": "wrap up",
                    "response_instructions": "Say goodbye",
                },
            },
        },
    }


class TestExports:
    def test_both_names_are_public_and_static(self) -> None:
        assert {"MockLLM2Interface", "PromptGroundedLLM"} <= set(public.__all__)
        tree = ast.parse(inspect.getsource(public))
        (assign,) = [
            n
            for n in tree.body
            if isinstance(n, ast.Assign)
            and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["__all__"]
        ]
        assert isinstance(assign.value, (ast.List, ast.Tuple))

    def test_no_test_module_imports_the_doubles_from_conftest(self) -> None:
        # Step 26 of plan d454fd62 moved every importer to `fsm_llm.testing` and
        # removed the re-exports: a test imports the doubles from the public module.
        moved = {"MockLLM2Interface", "PromptGroundedLLM", "_CURRENT_STATE_TAG"}
        offenders = []
        for path in sorted((_REPO / "tests").rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (
                    (node.module or "").rsplit(".", 1)[-1] == "conftest"
                ):
                    hit = moved & {alias.name for alias in node.names}
                elif isinstance(node, ast.Attribute) and node.attr in moved:
                    hit = (
                        {node.attr}
                        if isinstance(node.value, ast.Name)
                        and node.value.id == "conftest"
                        else set()
                    )
                else:
                    continue
                if hit:
                    where = f"{path.relative_to(_REPO).as_posix()}:{node.lineno}"
                    offenders.append(f"{where} {sorted(hit)}")
        assert offenders == []
        assert not hasattr(conftest, "PromptGroundedLLM")
        assert not hasattr(conftest, "_CURRENT_STATE_TAG")

    def test_conftest_defines_no_class_of_its_own_double(self) -> None:
        tree = ast.parse(inspect.getsource(conftest))
        classes = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
        assert classes == set()

    @pytest.mark.parametrize("cls", [MockLLM2Interface, PromptGroundedLLM])
    def test_class_carries_an_interface_contract(self, cls: type) -> None:
        assert cls.__module__ == "fsm_llm.testing.doubles"
        assert "Interface contract" in (inspect.getdoc(cls) or "")
        assert issubclass(cls, LLMInterface)

    def test_the_dead_transition_target_is_gone(self) -> None:
        assert (
            "transition_target" not in inspect.signature(MockLLM2Interface).parameters
        )
        with pytest.raises(TypeError):
            MockLLM2Interface(transition_target="x")  # type: ignore[call-arg]
        assert not hasattr(MockLLM2Interface(), "transition_target")

    def test_no_call_site_passes_transition_target(self) -> None:
        offenders = []
        for root in ("tests", "scripts", "src", "examples", "evaluation"):
            for path in sorted((_REPO / root).rglob("*.py")):
                if "__pycache__" in path.parts or path == Path(__file__).resolve():
                    continue
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    named_keyword = (
                        isinstance(node, ast.keyword)
                        and node.arg == "transition_target"
                    )
                    named_attribute = (
                        isinstance(node, ast.Attribute)
                        and node.attr == "transition_target"
                    )
                    hit = named_keyword or named_attribute
                    if hit:
                        offenders.append(f"{path.relative_to(_REPO)}:{node.lineno}")
        assert offenders == []


class TestMockLLM2Interface:
    def test_defaults(self) -> None:
        llm = MockLLM2Interface()
        assert llm.extraction_data == {}
        assert llm.response_text == "Hello! How can I help you?"
        assert llm.call_history == []
        assert llm.cut_reply is False
        assert llm.cut_fields == set()

    def test_none_and_empty_extraction_data_are_both_an_empty_dict(self) -> None:
        assert MockLLM2Interface(extraction_data=None).extraction_data == {}
        assert MockLLM2Interface(extraction_data={}).extraction_data == {}

    def test_a_known_field_comes_back_valid(self) -> None:
        llm = MockLLM2Interface(extraction_data={"city": "Paris"})

        response = llm.extract_field(_field("city"))

        assert (response.value, response.confidence, response.is_valid) == (
            "Paris",
            1.0,
            True,
        )
        assert response.truncated is False

    def test_an_unknown_field_is_null_invalid_and_not_cut(self) -> None:
        response = MockLLM2Interface(extraction_data={"a": 1}).extract_field(
            _field("b")
        )

        assert (response.value, response.confidence, response.is_valid) == (
            None,
            0.0,
            False,
        )
        assert response.truncated is False

    def test_a_cut_field_is_null_and_truncated_even_when_known(self) -> None:
        llm = MockLLM2Interface(extraction_data={"city": "Paris"}, cut_fields=["city"])

        response = llm.extract_field(_field("city"))

        assert (response.value, response.is_valid, response.truncated) == (
            None,
            False,
            True,
        )

    def test_cut_fields_is_copied_into_a_set(self) -> None:
        names = ["a", "a", "b"]
        assert MockLLM2Interface(cut_fields=names).cut_fields == {"a", "b"}

    def test_the_reply_is_the_fixed_text_and_carries_the_cut_flag(self) -> None:
        plain = MockLLM2Interface(response_text="fixed").generate_response(_reply())
        cut = MockLLM2Interface(response_text="fixed", cut_reply=True)

        assert (plain.message, plain.message_type, plain.truncated) == (
            "fixed",
            "response",
            False,
        )
        assert cut.generate_response(_reply()).truncated is True

    def test_call_history_records_both_calls_in_order_and_can_be_cleared(
        self,
    ) -> None:
        llm = MockLLM2Interface()
        field_request, reply_request = _field(), _reply()

        llm.extract_field(field_request)
        llm.generate_response(reply_request)

        assert llm.call_history == [
            ("extract_field", field_request),
            ("generate_response", reply_request),
        ]
        history = llm.call_history
        llm.call_history.clear()
        assert llm.call_history == [] and llm.call_history is history

    def test_attributes_changed_between_turns_take_effect(self) -> None:
        llm = MockLLM2Interface(extraction_data={"city": "Paris"})

        assert llm.extract_field(_field("city")).value == "Paris"
        llm.extraction_data = {"city": "Rome"}
        assert llm.extract_field(_field("city")).value == "Rome"
        llm.cut_fields.add("city")
        assert llm.extract_field(_field("city")).truncated is True
        llm.cut_reply = True
        llm.response_text = "changed"
        reply = llm.generate_response(_reply())
        assert (reply.message, reply.truncated) == ("changed", True)

    def test_a_subclass_can_wrap_the_calls_and_forward_args_and_kwargs(self) -> None:
        class Counting(MockLLM2Interface):
            def __init__(self, *args: object, step: int = 1, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)  # type: ignore[arg-type]
                self.step = step
                self.seen = 0

            def extract_field(self, request: FieldExtractionRequest):  # type: ignore[no-untyped-def]
                self.seen += self.step
                return super().extract_field(request)

        llm = Counting({"city": "Paris"}, "text", step=3)

        assert llm.extract_field(_field("city")).value == "Paris"
        assert llm.seen == 3
        assert llm.response_text == "text"
        assert [name for name, _ in llm.call_history] == ["extract_field"]

    def test_it_implements_neither_bulk_nor_complete_nor_a_meter(self) -> None:
        llm = MockLLM2Interface()

        assert implements_complete(llm) is False
        with pytest.raises(NotImplementedError):
            llm.extract_bulk_data(_bulk("p"))
        with pytest.raises(NotImplementedError):
            llm.complete(CompletionRequest(messages=[{"role": "user", "content": "x"}]))
        assert not hasattr(llm, "usage")
        assert not hasattr(llm, "model")

    def test_it_drives_a_real_conversation_and_records_the_turns(self) -> None:
        llm = MockLLM2Interface(
            extraction_data={"user_name": "Ada"}, response_text="hi"
        )
        api = API(fsm_definition=_two_state_fsm(), llm_interface=llm)
        conversation_id, _greeting = api.start_conversation()

        api.converse("I am Ada", conversation_id)

        assert api.get_current_state(conversation_id) == "done"
        assert api.get_data(conversation_id)["user_name"] == "Ada"
        kinds = {name for name, _ in llm.call_history}
        assert kinds == {"extract_field", "generate_response"}


class TestPromptGroundedLLM:
    FACTS: ClassVar[dict[str, tuple[object, str]]] = {
        "city": ("Paris", "capital of France")
    }

    def test_defaults_and_the_model_attribute(self) -> None:
        llm = PromptGroundedLLM()
        assert llm.model == "prompt-grounded-fake"
        assert (llm.facts, llm.responses, llm.default_response) == ({}, {}, "ok")
        assert llm.requests == []

    def test_arguments_are_copied(self) -> None:
        facts, responses = dict(self.FACTS), {"s": "r"}
        llm = PromptGroundedLLM(facts=facts, responses=responses)
        facts["x"] = ("y", "z")
        responses["t"] = "u"
        assert set(llm.facts) == {"city"} and set(llm.responses) == {"s"}

    def test_evidence_in_prompt_message_or_context_grounds_a_field(self) -> None:
        llm = PromptGroundedLLM(facts=self.FACTS)
        seen = [
            llm.extract_field(_field(system_prompt="the capital of France")).value,
            llm.extract_field(_field(user_message="the capital of France?")).value,
            llm.extract_field(_field(context={"k": "capital of France"})).value,
        ]
        assert seen == ["Paris"] * 3

    def test_no_evidence_or_empty_evidence_or_unknown_field_is_null(self) -> None:
        llm = PromptGroundedLLM(facts={**self.FACTS, "blank": ("v", "")})

        for name in ("city", "blank", "other"):
            response = llm.extract_field(_field(name))
            assert (response.value, response.is_valid, response.confidence) == (
                None,
                False,
                0.0,
            )

    def test_bulk_returns_only_quoted_names_with_evidence_in_prompt_or_message(
        self,
    ) -> None:
        llm = PromptGroundedLLM(
            facts={
                "city": ("Paris", "capital of France"),
                "pet": ("cat", "my cat"),
                "hidden": ("x", "secret"),
            }
        )

        out = llm.extract_bulk_data(
            _bulk('Extract "city" and "pet" and "hidden"', "the capital of France")
        )
        assert out.extracted_data == {"city": "Paris"}
        assert llm.extract_bulk_data(_bulk("Extract things")).extracted_data == {}
        # the field-extraction context is not searched in bulk mode
        quoted_only = llm.extract_bulk_data(_bulk('"hidden"', "secret"))
        assert quoted_only.extracted_data == {"hidden": "x"}

    def test_the_reply_follows_the_current_state_tag(self) -> None:
        llm = PromptGroundedLLM(responses={"a": "reply a"}, default_response="dflt")

        tagged = llm.generate_response(_reply("<current_state>a</current_state> x"))
        other = llm.generate_response(_reply("<current_state>b</current_state>"))
        none = llm.generate_response(_reply("no tag"))

        assert (tagged.message, other.message, none.message) == (
            "reply a",
            "dflt",
            "dflt",
        )

    def test_complete_raises_and_is_not_recorded(self) -> None:
        llm = PromptGroundedLLM()
        request = CompletionRequest(messages=[{"role": "user", "content": "x"}])

        with pytest.raises(LLMResponseError, match="no completion replies"):
            llm.complete(request)
        assert llm.requests == []
        # an override exists, so core accepts it for a classifying FSM
        assert implements_complete(llm) is True

    def test_requests_record_every_other_call_and_calls_filters_by_kind(self) -> None:
        llm = PromptGroundedLLM(facts=self.FACTS)
        field_request, bulk_request, reply_request = _field(), _bulk("p"), _reply()

        llm.extract_field(field_request)
        llm.extract_bulk_data(bulk_request)
        llm.generate_response(reply_request)

        assert [kind for kind, _ in llm.requests] == [
            "extract_field",
            "extract_bulk_data",
            "generate_response",
        ]
        assert llm.calls("extract_field") == [field_request]
        assert llm.calls("generate_response") == [reply_request]
        assert llm.calls("nothing") == []

    def test_attributes_changed_between_turns_take_effect(self) -> None:
        llm = PromptGroundedLLM()
        assert (
            llm.extract_field(_field(system_prompt="capital of France")).value is None
        )
        llm.facts["city"] = ("Paris", "capital of France")
        assert (
            llm.extract_field(_field(system_prompt="capital of France")).value
            == "Paris"
        )

    def test_a_subclass_overriding_one_method_inherits_the_rest(self) -> None:
        class Broken(PromptGroundedLLM):
            def generate_response(self, request: ResponseGenerationRequest):  # type: ignore[no-untyped-def]
                raise LLMResponseError("down")

        llm = Broken(facts=self.FACTS)

        with pytest.raises(LLMResponseError, match="down"):
            llm.generate_response(_reply())
        assert llm.extract_field(_field(system_prompt="capital of France")).value == (
            "Paris"
        )

    def test_it_drives_a_real_conversation_through_grounded_bulk_extraction(
        self,
    ) -> None:
        definition = FSMDefinition.model_validate(_two_state_fsm())
        llm = PromptGroundedLLM(
            responses={"start": "asking", "done": "bye"}, default_response="ok"
        )
        api = API(fsm_definition=definition, llm_interface=llm)
        conversation_id, greeting = api.start_conversation()

        reply = api.converse("hello", conversation_id)

        assert greeting == "asking" and reply == "asking"
        assert api.get_current_state(conversation_id) == "start"
        assert llm.calls("generate_response")


class TestNoNetworkNoPytest:
    def test_both_doubles_run_with_every_socket_refused_and_without_pytest(
        self,
    ) -> None:
        code = (
            "import socket, sys\n"
            "def refuse(*a, **k):\n"
            "    raise AssertionError('socket used')\n"
            "socket.socket.connect = refuse\n"
            "socket.create_connection = refuse\n"
            "from fsm_llm.testing import MockLLM2Interface, PromptGroundedLLM\n"
            "from fsm_llm.core.definitions import ResponseGenerationRequest\n"
            "r = ResponseGenerationRequest(system_prompt='s', user_message='u')\n"
            "assert MockLLM2Interface().generate_response(r).message\n"
            "assert PromptGroundedLLM().generate_response(r).message == 'ok'\n"
            "assert 'pytest' not in sys.modules\n"
            "print('ok')\n"
        )

        result = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=_REPO,
            env={
                "PATH": "",
                "OLLAMA_API_BASE": "http://127.0.0.1:9",
                "OLLAMA_HOST": "http://127.0.0.1:9",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                **passthrough_env(),  # Windows: `import asyncio` needs SYSTEMROOT
            },
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "ok"


# --- the async twins (plan 51fde95b, step 5) --------------------------------------

_TWINS = {  # sync name -> a request that every double below can take
    "complete": lambda: CompletionRequest(messages=[{"role": "user", "content": "hi"}]),
    "generate_response": lambda: _reply(),
    "extract_field": lambda: _field(),
    "extract_bulk_data": lambda: _bulk('"city"'),
}


class _SyncOnly(LLMInterface):
    """Implements the sync methods only, and notes the thread each one ran on."""

    def __init__(self) -> None:
        self.threads: dict[str, int] = {}
        self.closed = threading.Event()

    def complete(self, request: CompletionRequest) -> Any:
        self.threads["complete"] = threading.get_ident()
        return "completed"

    def generate_response(self, request: ResponseGenerationRequest) -> Any:
        self.threads["generate_response"] = threading.get_ident()
        return ResponseGenerationResponse(message="m", message_type="response")

    def extract_field(self, request: FieldExtractionRequest) -> Any:
        self.threads["extract_field"] = threading.get_ident()
        return FieldExtractionResponse(field_name=request.field_name, value="v")

    def extract_bulk_data(self, request: BulkExtractionRequest) -> Any:
        self.threads["extract_bulk_data"] = threading.get_ident()
        return DataExtractionResponse(extracted_data={"k": 1})

    def generate_response_stream(
        self, request: ResponseGenerationRequest
    ) -> Iterator[str]:
        try:
            for chunk in "abc":
                self.threads["stream"] = threading.get_ident()
                yield chunk
        finally:
            self.closed.set()


class _Blocking(_SyncOnly):
    """Every sync method blocks until ``release`` is set (the stream blocks in its second step)."""

    def __init__(self) -> None:
        super().__init__()
        self.entered, self.release = threading.Event(), threading.Event()
        self.finished = threading.Event()
        self.inside = 0
        self.held: Iterator[str] | None = None

    def _block(self) -> None:
        self.inside += 1
        self.entered.set()
        self.release.wait(5)
        self.finished.set()

    def complete(self, request: CompletionRequest) -> Any:
        self._block()
        return super().complete(request)

    def generate_response(self, request: ResponseGenerationRequest) -> Any:
        self._block()
        return super().generate_response(request)

    def extract_field(self, request: FieldExtractionRequest) -> Any:
        self._block()
        return super().extract_field(request)

    def extract_bulk_data(self, request: BulkExtractionRequest) -> Any:
        self._block()
        return super().extract_bulk_data(request)

    def generate_response_stream(
        self, request: ResponseGenerationRequest
    ) -> Iterator[str]:
        self.held = self._stream()  # held here, so only an explicit close() ends it
        return self.held

    def _stream(self) -> Iterator[str]:
        try:
            yield "a"
            self._block()
            yield "b"
        finally:
            self.closed.set()


def _outcome(call: Any) -> tuple[Any, ...]:
    try:
        return ("ok", call())
    except Exception as exc:
        return ("raised", type(exc), str(exc))


class TestAsyncDefaults:
    async def test_a_sync_only_interface_runs_on_a_worker_thread(
        self, subtests
    ) -> None:
        for name in sorted(_TWINS):
            with subtests.test(name=name):
                llm, request = _SyncOnly(), _TWINS[name]()
                result = await getattr(llm, f"a{name}")(request)
                assert llm.threads[name] != threading.get_ident()
                assert result == getattr(_SyncOnly(), name)(request)

    async def test_the_stream_default_steps_on_workers_and_closes_on_early_exit(
        self,
    ) -> None:
        llm, request = _SyncOnly(), _reply()
        assert [c async for c in llm.agenerate_response_stream(request)] == list("abc")
        assert llm.threads["stream"] != threading.get_ident()
        assert llm.closed.is_set()
        llm = _SyncOnly()
        stream = llm.agenerate_response_stream(request)
        assert await anext(stream) == "a"
        assert not llm.closed.is_set()
        await stream.aclose()
        assert llm.closed.is_set()  # the sync generator ran its finally

    def test_in_sync_mode_a_default_runs_the_sync_method_inline(self, subtests) -> None:
        for name in sorted(_TWINS):
            with subtests.test(name=name):
                llm, request = _SyncOnly(), _TWINS[name]()
                result = run_sync(
                    getattr(llm, f"a{name}")(request)
                )  # no event loop here
                assert llm.threads[name] == threading.get_ident()
                assert result == getattr(_SyncOnly(), name)(request)

    def test_in_sync_mode_the_stream_default_is_read_inline_and_closed(self) -> None:
        llm = _SyncOnly()
        assert list(iterate_sync(llm.agenerate_response_stream(_reply()))) == list(
            "abc"
        )
        assert llm.threads["stream"] == threading.get_ident()
        assert llm.closed.is_set()

    async def test_sync_mode_on_a_loop_thread_starts_no_worker_and_runs_once(
        self,
    ) -> None:
        runs: list[int] = []

        class Counting(_SyncOnly):
            def generate_response(self, request: ResponseGenerationRequest) -> Any:
                runs.append(threading.get_ident())
                return super().generate_response(request)

        run_sync(Counting().agenerate_response(_reply()))  # a sync helper on the loop
        await asyncio.sleep(0.05)  # a stray worker would have run by now
        assert runs == [threading.get_ident()]

    @pytest.mark.parametrize("name", sorted(_TWINS))
    async def test_a_cancelled_default_returns_at_once_and_the_worker_runs_on(
        self, name: str
    ) -> None:
        llm = _Blocking()
        task = asyncio.ensure_future(getattr(llm, f"a{name}")(_TWINS[name]()))
        assert await asyncio.to_thread(llm.entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (
            not llm.finished.is_set()
        )  # the documented hazard: the call is not stopped
        llm.release.set()
        assert await asyncio.to_thread(llm.finished.wait, 5)  # a late result lands

    @pytest.mark.parametrize("how", ["cancel", "timeout"])
    async def test_a_cancel_or_timeout_during_a_stream_step_is_not_a_value_error(
        self, how: str
    ) -> None:
        llm = _Blocking()

        async def read() -> None:
            async for _ in llm.agenerate_response_stream(_reply()):
                pass

        if how == "cancel":
            task = asyncio.ensure_future(read())
            assert await asyncio.to_thread(llm.entered.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.2):
                    await read()
        assert not llm.closed.is_set()  # a worker is still inside the generator
        llm.release.set()
        assert await asyncio.to_thread(llm.closed.wait, 5)  # closed when the step ended

    async def test_concurrent_awaits_run_the_sync_method_on_several_threads(
        self,
    ) -> None:
        llm = _Blocking()
        calls = [
            asyncio.ensure_future(llm.agenerate_response(_reply())) for _ in range(3)
        ]
        for _ in range(200):  # all three are inside the sync method at once
            if llm.inside == 3:
                break
            await asyncio.sleep(0.01)
        assert llm.inside == 3
        llm.release.set()
        await asyncio.gather(*calls)

    async def test_the_unimplemented_sync_methods_still_raise_through_the_twins(
        self,
    ) -> None:
        class Bare(LLMInterface):
            def generate_response(self, request: Any) -> Any:
                raise AssertionError("unused")

        for name in ("complete", "extract_field", "extract_bulk_data"):
            with pytest.raises(NotImplementedError):
                await getattr(Bare(), f"a{name}")(_TWINS[name]())


def _doubles() -> list[Any]:
    scripted = dict(
        replies=["r"], extraction_data={"city": "Oslo"}, default_response="reply"
    )
    return [
        pytest.param(lambda: MockLLM2Interface({"city": "Oslo"}), id="mock"),
        pytest.param(
            lambda: PromptGroundedLLM({"city": ("Oslo", "hi")}), id="grounded"
        ),
        pytest.param(lambda: ScriptedLLM(**scripted), id="scripted"),
    ]


def _records(llm: Any) -> list[Any]:
    return list(llm.call_history if hasattr(llm, "call_history") else llm.requests)


class TestAsyncMirror:
    @pytest.mark.parametrize("make", _doubles())
    @pytest.mark.parametrize("name", sorted(_TWINS))
    def test_the_twin_gives_the_sync_outcome_and_records(
        self, make: Any, name: str
    ) -> None:
        sync_llm, async_llm, request = make(), make(), _TWINS[name]()
        expected = _outcome(lambda: getattr(sync_llm, name)(request))
        actual = asyncio.run(_outcome_async(async_llm, name, request))
        assert actual == expected
        assert _records(async_llm) == _records(sync_llm)
        usage = getattr(sync_llm, "usage", None)
        if usage is not None:
            assert async_llm.usage() == usage()

    @pytest.mark.parametrize("make", _doubles())
    @pytest.mark.parametrize("name", sorted(_TWINS))
    async def test_the_twins_run_on_the_calling_thread(
        self, make: Any, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        llm, seen = make(), []
        real = getattr(type(llm), name)

        def spy(self: Any, request: Any) -> Any:
            seen.append(threading.get_ident())
            return real(self, request)

        monkeypatch.setattr(type(llm), name, spy)
        await _outcome_async(llm, name, _TWINS[name]())
        assert seen == [threading.get_ident()]

    async def test_the_stream_twin_is_lazy_and_inline(self) -> None:
        threads: list[int] = []

        class Probe(ScriptedLLM):
            def generate_response_stream(self, request: Any) -> Iterator[str]:
                for chunk in super().generate_response_stream(request):
                    threads.append(threading.get_ident())
                    yield chunk

        llm = Probe(stream_chunks=["a", "b", "c"])
        stream = llm.agenerate_response_stream(_reply())
        assert llm.call_history == []  # lazy, like the sync generator
        assert await anext(stream) == "a"
        await stream.aclose()
        assert [name for name, _ in llm.call_history] == ["generate_response_stream"]
        assert llm.usage().by_kind["stream"].calls == 1
        assert threads == [threading.get_ident()]
        rest = [c async for c in llm.agenerate_response_stream(_reply())]
        assert rest == ["a", "b", "c"]
        assert set(threads) == {threading.get_ident()}


async def _outcome_async(llm: Any, name: str, request: Any) -> tuple[Any, ...]:
    try:
        return ("ok", await getattr(llm, f"a{name}")(request))
    except Exception as exc:
        return ("raised", type(exc), str(exc))


class TestRunUnlessFifoBlocks:
    """Plan 0bcc06f1 step 14.2: the watchdog helper of ``tests/conftest.py``."""

    def test_work_that_finished_in_time_returns_true(self, tmp_path: Path) -> None:
        ran: list[int] = []
        assert conftest.run_unless_fifo_blocks(lambda: ran.append(1), tmp_path / "f")
        assert ran == [1]

    def test_an_exception_of_finished_work_propagates(self, tmp_path: Path) -> None:
        def work() -> None:
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            conftest.run_unless_fifo_blocks(work, tmp_path / "f")

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no os.mkfifo here")
    def test_blocked_then_released_is_false_even_if_the_worker_then_raises(
        self, tmp_path: Path
    ) -> None:
        fifo = tmp_path / "f"
        os.mkfifo(fifo)

        def work() -> None:
            os.close(os.open(fifo, os.O_RDONLY))  # blocks until a writer end opens
            raise RuntimeError("an artifact of the release")

        assert conftest.run_unless_fifo_blocks(work, fifo, seconds=0.2) is False

    def test_the_wait_is_scaled_by_the_timing_factor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(conftest.TIMING_FACTOR_ENV, "40")
        done = threading.Event()
        # 0.05 s x 40 = 2 s: work that takes 0.3 s finishes inside a scaled wait
        finished = conftest.run_unless_fifo_blocks(
            lambda: done.wait(0.3), tmp_path / "f", seconds=0.05
        )
        assert finished is True


class TestRefuseEndOnce:
    """Plan 0bcc06f1 step 14.2: the one refuse-the-first-end patch of ``tests/conftest.py``."""

    def test_the_first_end_of_the_id_is_refused_and_every_other_call_is_real(
        self,
    ) -> None:
        from fsm_llm.core.definitions import ConversationBusyError

        class Manager:
            def __init__(self) -> None:
                self.ended: list[str] = []

            def end_conversation(self, conversation_id: str, flag: bool = False) -> str:
                self.ended.append(conversation_id)
                return f"ended {conversation_id} {flag}"

        manager = Manager()
        conftest.refuse_end_once(manager, "child")
        assert manager.end_conversation("other") == "ended other False"
        with pytest.raises(ConversationBusyError):
            manager.end_conversation("child")
        assert manager.end_conversation("child", flag=True) == "ended child True"
        assert manager.ended == ["other", "child"]


def _roles_fsm() -> dict:
    """``start`` (no role) -> ``draft`` (role ``writer``) -> ``review`` (role ``reviewer``)."""

    def state(name: str, role: str | None, nxt: str | None) -> dict:
        data: dict = {
            "id": name,
            "description": name,
            "conversation": {
                "purpose": f"do {name}",
                "response_instructions": f"say {name}",
            },
        }
        if role:
            data["role"] = role
        if nxt:
            data["transitions"] = [
                {"target_state": nxt, "description": "go", "priority": 100}
            ]
        return data

    return {
        "name": "role_pipeline",
        "description": "a draft by one connection, a review by another",
        "initial_state": "start",
        "roles": {
            "writer": {"model": "writer", "persona": "A careful writer"},
            "reviewer": {"model": "reviewer"},
        },
        "states": {
            "start": state("start", None, "draft"),
            "draft": state("draft", "writer", "review"),
            "review": state("review", "reviewer", None),
        },
    }


class TestARoleCatalogOfScriptedConnectionsIsThePerRoleDouble:
    """Plan 32019baf D-011: no new double. A real ``RoleCatalog`` whose connections are
    ``ScriptedLLM`` objects gives each role its own script, call records and meter; the recipe is
    ``docs/testing.md`` ("Testing roles")."""

    def _run(self, async_mode: bool = False):
        from fsm_llm import RoleCatalog

        base = ScriptedLLM(responses={"start": "Hello."})
        writer = ScriptedLLM(responses={"draft": "A draft."})
        reviewer = ScriptedLLM(responses={"review": "Looks fine."})
        catalog = RoleCatalog(connections={"writer": writer, "reviewer": reviewer})
        api = API.from_definition(_roles_fsm(), llm_interface=base, roles=catalog)
        replies: list[str] = []
        if async_mode:

            async def body() -> None:
                cid, hello = await api.astart_conversation()
                replies.extend([hello, await api.aconverse("go", cid)])
                replies.append(await api.aconverse("go", cid))

            asyncio.run(body())
        else:
            cid, hello = api.start_conversation()
            replies.extend([hello, api.converse("go", cid), api.converse("go", cid)])
        return replies, base, writer, reviewer, catalog

    @pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
    def test_each_script_answers_its_own_calls_and_each_call_is_counted_once(
        self, async_mode: bool
    ) -> None:
        replies, base, writer, reviewer, catalog = self._run(async_mode)
        assert replies == ["Hello.", "A draft.", "Looks fine."]
        # every double saw exactly the calls of its own states
        for double, state in ((base, "start"), (writer, "draft"), (reviewer, "review")):
            assert [m for m, _ in double.call_history] == ["generate_response"]
            assert (
                public.state_in_prompt(double.call_history[0][1].system_prompt) == state
            )
            double.assert_exhausted()
        # one count per call: the base meter holds the base call, the catalog the two role calls
        assert base.usage().calls == 1
        assert (writer.usage().calls, reviewer.usage().calls) == (1, 1)
        assert catalog.usage().calls == 2
        assert catalog.usage().calls + base.usage().calls == 3

    def test_the_role_persona_reaches_its_own_connection_only(self) -> None:
        _, base, writer, reviewer, _ = self._run()
        prompt = lambda d: d.call_history[0][1].system_prompt  # noqa: E731
        assert "A careful writer" in prompt(writer)
        assert "A careful writer" not in prompt(base) + prompt(reviewer)

    def test_a_role_script_that_is_missing_a_state_is_an_unscripted_call(self) -> None:
        from fsm_llm import RoleCatalog

        base = ScriptedLLM(responses={"start": "Hello."})
        writer = ScriptedLLM(
            responses={"review": "wrong state"}
        )  # `draft` is not scripted
        catalog = RoleCatalog(
            connections={
                "writer": writer,
                "reviewer": ScriptedLLM(default_response="ok"),
            }
        )
        api = API.from_definition(_roles_fsm(), llm_interface=base, roles=catalog)
        cid, _ = api.start_conversation()
        from fsm_llm.core.definitions import FSMError

        with pytest.raises(FSMError, match="nothing scripted"):  # the turn rolls back
            api.converse("go", cid)
        assert writer.unexpected, "the role's own double recorded the unscripted call"
        assert not base.unexpected
