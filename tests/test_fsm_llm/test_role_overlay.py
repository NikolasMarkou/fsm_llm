"""The role overlay of a conversation state: model routing and the byte-identity proof (plan
32019baf, step 10).

A state that names a role whose ``model`` is a connection of the host's ``RoleCatalog`` has its
EXTRACTION and REPLY calls (field extraction, bulk extraction, the Ollama memo gate, the reply,
the stream and the greeting) served by that connection; the classifier and the tie-break keep the
conversation's own interface (944e2692 D-006). A state with no role, or a role with no model,
uses ``MessagePipeline.llm_interface`` ITSELF. A pushed child reads ITS OWN roles table. The role
name is a label in a ContextVar (``role_scope``), set only around the calls of a state that has a
role and never held across a ``yield``.

``TestNoRoleBytesAreUnchanged`` is the guard of the whole step: every definition of
``kind_corpus.py`` is replayed through ``role_overlay_corpus.py`` and the sha256 of every request
is compared with ``fixtures/role_overlay_request_bytes.json``, which was written from a
``git archive`` of the PARENT commit (the commit before the seams), with no ``roles=`` and with an
empty ``RoleCatalog``. That class passes on the parent by design (it is the guard, not a RED
row); the routing and scope rows fail there. The planted-mutant proofs are in the step log.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import API, RoleCatalog
from fsm_llm.core.definitions import FSMError, FSMInstance
from fsm_llm.llm.purpose import current_role, role_scope
from tests.state_shapes import raw_state
from tests.test_fsm_llm import role_overlay_corpus as roc

_Echo = roc._echo_class()


class _Seen(_Echo):  # type: ignore[misc, valid-type]
    """The deterministic double of the corpus, noting ``(method, current_role())`` per call."""

    def __init__(self, label: str, *, model: str | None = None) -> None:
        super().__init__([], extraction_data={}, default_response="ok", model=model)
        self.label = label
        self.seen: list[tuple[str, str | None]] = []

    def _note(self, method: str) -> None:
        self.seen.append((method, current_role()))

    def complete(self, request):  # type: ignore[no-untyped-def]
        self._note("complete")
        return super().complete(request)

    def extract_field(self, request):  # type: ignore[no-untyped-def]
        self._note("extract_field")
        return super().extract_field(request)

    def extract_bulk_data(self, request):  # type: ignore[no-untyped-def]
        self._note("extract_bulk_data")
        return super().extract_bulk_data(request)

    def generate_response(self, request):  # type: ignore[no-untyped-def]
        self._note("generate_response")
        return super().generate_response(request)

    def generate_response_stream(self, request):  # type: ignore[no-untyped-def]
        self._note("generate_response_stream")
        return super().generate_response_stream(request)

    def methods(self) -> list[str]:
        return sorted(m for m, _ in self.seen)


def _state(sid: str, **fields: Any) -> dict[str, Any]:
    return raw_state({"id": sid, "description": sid, "purpose": sid, **fields})


_NEVER = [{"description": "never", "logic": {"==": [1, 2]}}]


def _overlay_fsm() -> dict[str, Any]:
    """``first`` (role ``ra``: field extraction) -> ``second`` (role ``rb``: field then bulk
    extraction, and a tie of two edges, so the tie-break runs) -> ``left`` (persona-only role
    ``rc``, with a classification extraction) or ``right`` (no role)."""
    return {
        "name": "Overlay",
        "description": "Two role models, a persona-only role and a tie",
        "initial_state": "first",
        "persona": "The base persona",
        "roles": {
            "ra": {"model": "conn_a", "persona": "Speaker A"},
            "rb": {"model": "conn_b"},
            "rc": {"persona": "Only a persona"},
        },
        "states": {
            "first": _state(
                "first",
                role="ra",
                response_instructions="Greet",
                field_extractions=[
                    {
                        "field_name": "name",
                        "field_type": "str",
                        "extraction_instructions": "the user's name",
                    }
                ],
                transitions=[
                    {
                        "target_state": "second",
                        "description": "named",
                        "conditions": [
                            {
                                "description": "name known",
                                "requires_context_keys": ["name"],
                                "logic": {"!=": [{"var": "name"}, ""]},
                            }
                        ],
                    }
                ],
            ),
            "second": _state(
                "second",
                role="rb",
                extraction_instructions="Extract the topic",
                required_context_keys=["topic"],
                response_instructions="Discuss",
                transitions=[
                    {"target_state": "left", "description": "left", "priority": 100},
                    {"target_state": "right", "description": "right", "priority": 100},
                ],
            ),
            "left": _state(
                "left",
                role="rc",
                response_instructions="Left",
                classification_extractions=[
                    {
                        "field_name": "mood",
                        "intents": [
                            {"name": "happy", "description": "glad"},
                            {"name": "sad", "description": "unhappy"},
                        ],
                        "fallback_intent": "sad",
                        "confidence_threshold": 0.5,
                    }
                ],
                transitions=[
                    {"target_state": "end", "description": "x", "conditions": _NEVER}
                ],
            ),
            "right": _state(
                "right",
                response_instructions="Right",
                transitions=[
                    {"target_state": "end", "description": "x", "conditions": _NEVER}
                ],
            ),
            "end": _state("end", response_instructions="Bye"),
        },
    }


def _overlay() -> tuple[API, _Seen, _Seen, _Seen]:
    base, conn_a, conn_b = _Seen("base"), _Seen("a"), _Seen("b")
    api = API.from_definition(
        _overlay_fsm(),
        llm_interface=base,
        roles=RoleCatalog({"conn_a": conn_a, "conn_b": conn_b}),
    )
    return api, base, conn_a, conn_b


def _walk(api: API) -> str:
    cid, _ = api.start_conversation()
    for message in ("I am Ada", "tea", "happy"):
        api.converse(message, cid)
    return cid


def _kid(model: str, state: str = "kid") -> dict[str, Any]:
    return {
        "name": "Kid",
        "description": "A child with its own roles table",
        "initial_state": state,
        "roles": {"r1": {"model": model}},
        "states": {
            state: _state(
                state,
                role="r1",
                response_instructions="Kid reply",
                transitions=[
                    {"target_state": "done", "description": "x", "conditions": _NEVER}
                ],
            ),
            "done": _state("done", response_instructions="Done"),
        },
    }


def _parent() -> dict[str, Any]:
    return {
        "name": "Parent",
        "description": "A root whose role r1 is served by conn1",
        "initial_state": "chat",
        "roles": {"r1": {"model": "conn1"}},
        "states": {
            "chat": _state(
                "chat",
                role="r1",
                response_instructions="Root reply",
                transitions=[
                    {"target_state": "end", "description": "x", "conditions": _NEVER}
                ],
            ),
            "end": _state("end", response_instructions="Bye"),
        },
    }


class TestTheMemoGateReadsTheInterfaceOfTheCall:
    @staticmethod
    def _fsm() -> dict[str, Any]:
        return {
            "name": "Gate",
            "description": "One required field that is never found",
            "initial_state": "ask",
            "roles": {"r": {"model": "conn"}},
            "states": {
                "ask": _state(
                    "ask",
                    role="r",
                    response_instructions="Ask",
                    required_context_keys=["name"],
                    extraction_retries=1,
                    transitions=[
                        {
                            "target_state": "end",
                            "description": "x",
                            "conditions": _NEVER,
                        }
                    ],
                ),
                "end": _state("end", response_instructions="Bye"),
            },
        }

    class _Null(_Seen):
        def extract_field(self, request):  # type: ignore[no-untyped-def]
            self._note("extract_field")
            from fsm_llm.core.definitions import FieldExtractionResponse

            return FieldExtractionResponse(
                field_name=request.field_name,
                value=None,
                confidence=0.0,
                reasoning="none",
                is_valid=False,
            )

    def _calls(self, base_model: str, role_model: str) -> tuple[int, int]:
        base = self._Null("base", model=base_model)
        conn = self._Null("conn", model=role_model)
        api = API.from_definition(
            self._fsm(), llm_interface=base, roles=RoleCatalog({"conn": conn})
        )
        cid, _ = api.start_conversation()
        api.converse("my name is unknown", cid)
        return (
            sum(1 for m, _ in conn.seen if m == "extract_field"),
            sum(1 for m, _ in base.seen if m == "extract_field"),
        )

    def test_an_ollama_role_connection_memoises_the_identical_null_retry(self) -> None:
        # the base interface is not Ollama: only the gate reading the role interface memoises
        assert self._calls("openai/gpt", "ollama_chat/m") == (1, 0)


def _pipeline_and_instance(api: API) -> tuple[Any, FSMInstance]:
    pipeline = api.fsm_manager._pipeline
    instance = FSMInstance(fsm_id=api.fsm_id, current_state="first")
    return pipeline, instance


class TestTheSeams:
    def test_a_model_role_with_no_catalog_is_an_error_naming_the_role(self) -> None:
        api, *_ = _overlay()
        pipeline, instance = _pipeline_and_instance(api)
        pipeline.role_catalog = None  # impossible after API construction (step 9)
        state = pipeline.fsm_resolver(instance.fsm_id).states["first"]
        with pytest.raises(FSMError, match="ra") as raised:
            pipeline.llm_for(instance, state)
        assert raised.value.details["connection"] == "conn_a"
        # a persona-only role needs none: it still answers with the base interface
        left = pipeline.fsm_resolver(instance.fsm_id).states["left"]
        assert pipeline.llm_for(instance, left) is pipeline.llm_interface

    def test_a_role_the_table_lacks_is_an_error_never_a_fallback(self) -> None:
        api, *_ = _overlay()
        pipeline, instance = _pipeline_and_instance(api)
        state = pipeline.fsm_resolver(instance.fsm_id).states["first"]
        ghost = state.model_copy(update={"role": "ghost"})
        with pytest.raises(FSMError, match="ghost"):
            pipeline.role_for(instance, ghost)

    def test_a_factory_that_fails_fails_the_turn_loudly(self) -> None:
        def broken() -> Any:
            raise RuntimeError("secret-token-in-a-message")

        base = _Seen("base")
        api = API.from_definition(
            _overlay_fsm(),
            llm_interface=base,
            roles=RoleCatalog({"conn_a": broken, "conn_b": _Seen("b")}),
        )
        with pytest.raises(FSMError) as raised:
            api.start_conversation()
        assert "secret-token" not in str(raised.value)
        assert base.seen == []


class TestRoleScope:
    def test_none_sets_nothing_and_a_name_sets_and_resets(self) -> None:
        assert current_role() is None
        with role_scope(None):
            assert current_role() is None
        with role_scope("a"):
            assert current_role() == "a"
            with role_scope("b"):
                assert current_role() == "b"
            assert current_role() == "a"
        assert current_role() is None

    def test_the_scope_resets_when_the_body_raises(self) -> None:
        with pytest.raises(RuntimeError), role_scope("a"):
            raise RuntimeError("boom")
        assert current_role() is None

    def test_none_is_one_shared_manager(self) -> None:
        assert role_scope(None) is role_scope(None)


_GOLDEN = roc.read_golden()


@pytest.fixture(scope="module")
def plain() -> dict[str, Any]:
    return roc.build_record()


@pytest.fixture(scope="module")
def with_empty_catalog() -> dict[str, Any]:
    return roc.build_record(RoleCatalog)


@pytest.mark.parametrize("name", sorted(_GOLDEN["cases"]))
def test_a_role_free_document_sends_its_recorded_requests(
    plain: dict[str, Any], with_empty_catalog: dict[str, Any], name: str
) -> None:
    assert plain[name] == _GOLDEN["cases"][name]
    assert with_empty_catalog[name] == _GOLDEN["cases"][name]
