"""Phase 6 spike (plan b437dce8, step 29, D-007): is `conversation` a derived form?

The epic (docs/2026_one_graph.md 2.6 and Phase 6) says a `conversation` state is `llm` (say),
`wait` (a message arrives as a notice), `llm` (extract), then the transitions, and that Phase 6
may delete `engine/turn/` only if that expansion holds at equal request bytes (6.2), else
`conversation` stays a native form and the phase closes with a recorded no-go (6.3).

This module hand-expands two real states of the `plain` scenario of `kind_corpus.py` with the
forms that exist today (`llm` with a structured turn, `wait`, the transitions) and drives the
native state and its expansion on the REAL code with the recording doubles of `fsm_llm.testing`
(and, for the wire bytes, with the real `LiteLLMInterface` over a patched provider call). Nothing
in `src/` was changed: the expansion is written as generously as the language allows (the host
seeds the transcript, the instructions are copied from the native prompt when bytes are
compared). Each row asserts a MEASURED difference and names the blocker it proves. A row going
red later means the blocker moved: read it, then re-decide.

Blockers measured (B1 to B8):

- B1 methods and bytes: the native turn calls `generate_response`, `extract_field`,
  `extract_bulk_data` and `generate_response_stream`; every `llm` state calls `complete`. The
  corpus rows (656 in `role_overlay_request_bytes.json`) are `<method>:<sha256 of the request
  body>`, and only 15 are `complete` (the classifier), so no row of the other 641 can match.
- B2 order and greeting: the native greeting is spoken by `start_conversation`; an llm state
  makes no call until the first step, so the opening is empty. A notice never reaches the
  transcript of the extract state declaratively (a `wait` return key may not be internal, and
  `messages_key` is): the message is absent from the extraction request unless the host writes
  the transcript.
- B3 history and typed data: the `llm` form writes no history and the reply is the raw JSON text
  in a result record; it has no `extract` field, so `name`, `item` and `user_intent` are never
  context keys and no edge can gate on them (Phase 1.4 is unbuilt).
- B4 handlers: PRE_PROCESSING, POST_PROCESSING, PRE_TRANSITION and POST_TRANSITION fire once per
  message natively and once per hop (three per message here) in the expansion; keeping the
  native moments needs a turn-group marker, which is a turn driver under another name.
- B5 streaming: `converse_stream` has no `llm` equivalent; the stream of the expansion is empty.
- B6 classification: the classifier schema, the confidence threshold and the fallback intent
  are native only; an `llm` state returns the model's text.
- B7 prompt content: the native prompt is built at run time from the state context, history,
  persona and data (`context/layout`, 1,876 lines); `instructions` is static text, so equal wire
  bytes hold only when the native prompt is copied in. Provider options also move (Ollama
  reply temperature 0.5 native against 0 for a structured `complete`), and the one-time
  apology retry of `generate_response` has no equivalent.
- B8 roles: the Tier A role overlay is refused on an `llm` and on a `wait` state.

Not a blocker: `check_fsm` accepts the expansion (hollow and silent states are a static rule).

Verdict: NO-GO. `conversation` stays a native form (6.3). No row of the whole corpus can be
equal, and every native feature that the corpus pins (extraction, classification thresholds,
history, handler moments, streaming, roles) would have to be re-implemented inside an `llm`
executor, so a derived form would MOVE `engine/turn/` and `kinds/conversation/`, not delete
them. See decisions.md D-025 of the plan.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import MagicMock, patch

import pytest

from fsm_llm import API
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.handlers import HandlerTiming, create_handler
from fsm_llm.llm import LiteLLMInterface
from fsm_llm.testing import ScriptedLLM, final_reply
from tests.test_fsm_llm import kind_corpus as kc

GOLDEN = (
    Path(__file__).resolve().parent.parent
    / "fixtures"
    / "role_overlay_request_bytes.json"
)
MESSAGE = "I am Ada"
WANT = "I want a lamp"
PERSONA = "A friendly shop assistant"


@pytest.fixture(autouse=True)
def _frozen_day() -> Iterator[None]:
    """An extraction prompt names the day: freeze it as the corpus does."""
    with kc._frozen_today():
        yield


# --------------------------------------------------------------
# The definitions: the native state and its hand expansion
# --------------------------------------------------------------


def _format(name: str, field: str) -> dict[str, Any]:
    """A provider response format of one string field (the `llm` form needs one)."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "schema": {
                "type": "object",
                "properties": {field: {"type": "string"}},
                "required": [field],
            },
        },
    }


SEED = {
    "_say_format": _format("reply", "message"),
    "_name_format": _format("extract", "name"),
    "_item_format": _format("item", "item"),
    "_intent_format": _format("intent", "intent"),
}


def _llm_state(
    state_id: str,
    instructions: str,
    format_key: str,
    result_key: str,
    messages_key: str,
    target: str,
) -> dict[str, Any]:
    """One silent `llm` state (a structured turn) that moves on to *target*."""
    return kc._state(
        state_id,
        response_instructions="",
        llm={
            "instructions": instructions,
            "response_format_key": format_key,
            "result_key": result_key,
            "messages_key": messages_key,
        },
        transitions=[kc._go(target)],
    )


def _wait_state(state_id: str, target: str, **wait: Any) -> dict[str, Any]:
    """The `wait` state that takes the message notice and returns its text."""
    ok = kc._when("wait_result", {"==": [{"var": "wait_result.status"}, "ok"]})
    bad = kc._when(
        "wait_result", {"in": [{"var": "wait_result.status"}, ["failed", "aborted"]]}
    )
    return kc._state(
        state_id,
        response_instructions="",
        wait={
            "notice": "message",
            "on_failure": "failed",
            "returns": {"last_message": "value.text"},
            **wait,
        },
        transitions=[
            kc._go(target, priority=1, conditions=ok),
            kc._go("failed", priority=2, conditions=bad),
        ],
    )


def _native_greet() -> dict[str, Any]:
    """`greet` of the plain scenario, with a field extraction, then a speaking end state."""
    return kc._fsm(
        "NativeGreet",
        "greet",
        kc._state(
            "greet",
            response_instructions="Greet the user by name.",
            field_extractions=[
                {
                    "field_name": "name",
                    "field_type": "str",
                    "extraction_instructions": "The user's first name",
                }
            ],
            transitions=[
                kc._go(
                    "done",
                    conditions=kc._when(
                        "name", {"!=": [{"var": "name"}, ""]}, "name known"
                    ),
                )
            ],
        ),
        kc._state("done", response_instructions="Say goodbye."),
        persona=PERSONA,
    )


def _derived_greet() -> dict[str, Any]:
    """`greet` expanded: say, wait for the message, extract, then `done` as a say state."""
    return kc._fsm(
        "DerivedGreet",
        "greet_say",
        _llm_state(
            "greet_say",
            "Greet the user by name.",
            "_say_format",
            "greet_result",
            "_say_messages",
            "greet_wait",
        ),
        _wait_state("greet_wait", "greet_extract"),
        _llm_state(
            "greet_extract",
            "Extract the first name.",
            "_name_format",
            "extract_result",
            "_extract_messages",
            "done_say",
        ),
        _llm_state(
            "done_say",
            "Say goodbye.",
            "_say_format",
            "done_result",
            "_done_messages",
            "end",
        ),
        kc._state("end", response_instructions=""),
        kc._state("failed", response_instructions=""),
        persona=PERSONA,
    )


def _native_choose() -> dict[str, Any]:
    """`choose` of the plain scenario: bulk extraction, a classification, a threshold."""
    return kc._fsm(
        "NativeChoose",
        "choose",
        kc._state(
            "choose",
            extraction_instructions="Extract what the user wants to buy as item.",
            required_context_keys=["item"],
            response_instructions="Ask what the user wants.",
            classification_extractions=[
                {
                    "field_name": "user_intent",
                    "intents": [
                        {"name": "buy", "description": "The user wants to purchase"},
                        {"name": "browse", "description": "The user is looking around"},
                    ],
                    "fallback_intent": "browse",
                    "confidence_threshold": 0.5,
                }
            ],
            transitions=[
                kc._go(
                    "confirm",
                    priority=1,
                    conditions=kc._when(
                        "user_intent", {"==": [{"var": "user_intent"}, "buy"]}, "buying"
                    ),
                ),
                kc._go("choose", priority=2),
            ],
        ),
        kc._state("confirm", response_instructions="Confirm the order."),
        persona=PERSONA,
    )


def _derived_choose() -> dict[str, Any]:
    """`choose` expanded: say, wait, extract the item, classify, back to say."""
    return kc._fsm(
        "DerivedChoose",
        "choose_say",
        _llm_state(
            "choose_say",
            "Ask what the user wants.",
            "_say_format",
            "say_result",
            "_say_messages",
            "choose_wait",
        ),
        _wait_state("choose_wait", "choose_item"),
        _llm_state(
            "choose_item",
            "Extract what the user wants to buy as item.",
            "_item_format",
            "item_result",
            "_choose_messages",
            "choose_intent",
        ),
        _llm_state(
            "choose_intent",
            "Classify the intent: buy or browse.",
            "_intent_format",
            "intent_result",
            "_choose_messages",
            "choose_say",
        ),
        kc._state("failed", response_instructions=""),
        persona=PERSONA,
    )


# --------------------------------------------------------------
# The drivers
# --------------------------------------------------------------


class Run(NamedTuple):
    api: API
    conversation_id: str
    llm: ScriptedLLM
    opening: str
    started_calls: list[str]
    reply: str | None


def _methods(llm: ScriptedLLM) -> list[str]:
    return [method for method, _request in llm.call_history]


def _attach_timings(api: API, log: list[str]) -> None:
    """One handler per timing, each noting its own name when it fires."""
    for timing in HandlerTiming:
        api.register_handler(
            create_handler(f"note_{timing.name}")
            .at(timing)
            .do(lambda _ctx, name=timing.name: (log.append(name), {})[1])
        )


def _native_run(
    definition: dict[str, Any],
    llm: ScriptedLLM,
    message: str,
    *,
    log: list[str] | None = None,
) -> Run:
    api = API.from_definition(definition, llm_interface=llm)
    if log is not None:
        _attach_timings(api, log)
    conversation_id, opening = api.start_conversation()
    started = _methods(llm)
    if log is not None:
        log.append("--message")
    reply = api.converse(message, conversation_id)
    return Run(api, conversation_id, llm, opening, started, reply)


def _derived_run(
    definition: dict[str, Any],
    llm: ScriptedLLM,
    message: str,
    *,
    seed: dict[str, list[dict[str, str]]] | None,
    log: list[str] | None = None,
) -> Run:
    """Start, run to the wait, send the notice, run on. *seed*: the host writes the transcript
    of the extract state (the only way the message can reach it, B2)."""
    api = API.from_definition(definition, llm_interface=llm)
    if log is not None:
        _attach_timings(api, log)
    conversation_id, opening = api.start_conversation(initial_context=dict(SEED))
    started = _methods(llm)
    api.run_until_terminal(conversation_id, max_steps=10)
    assert api.get_suspension(conversation_id) is Reason.AWAITING_NOTICE
    if log is not None:
        log.append("--message")
    api.notify(conversation_id, "message", {"text": message})
    if seed is not None:
        api.update_context(conversation_id, seed)
    steps = api.run_until_terminal(conversation_id, max_steps=10)
    reply = next((s.response for s in steps if s.response), None)
    return Run(api, conversation_id, llm, opening, started, reply)


def _native_greet_run(log: list[str] | None = None, **llm_args: Any) -> Run:
    llm = ScriptedLLM(
        extraction_data={"name": "Ada"},
        responses={"greet": "Hello", "done": "Bye"},
        **llm_args,
    )
    return _native_run(_native_greet(), llm, MESSAGE, log=log)


def _derived_greet_run(*, seed: bool = True, log: list[str] | None = None) -> Run:
    llm = ScriptedLLM(
        [
            final_reply('{"message":"Hello"}'),
            final_reply('{"name":"Ada"}'),
            final_reply('{"message":"Bye"}'),
        ]
    )
    transcript = (
        {"_extract_messages": [{"role": "user", "content": MESSAGE}]} if seed else None
    )
    return _derived_run(_derived_greet(), llm, MESSAGE, seed=transcript, log=log)


def _classifier_reply(confidence: float) -> Any:
    return final_reply(
        json.dumps(
            {
                "reasoning": "r",
                "intent": "buy",
                "confidence": confidence,
                "entities": {},
            }
        )
    )


def _native_choose_run() -> Run:
    llm = ScriptedLLM(
        [_classifier_reply(0.2)],
        extraction_data={"item": "lamp"},
        responses={"choose": "What would you like?", "confirm": "Done."},
    )
    return _native_run(_native_choose(), llm, WANT)


def _derived_choose_run() -> Run:
    llm = ScriptedLLM(
        [
            final_reply('{"message":"What would you like?"}'),
            final_reply('{"item":"lamp"}'),
            final_reply('{"intent":"buy","confidence":0.2}'),
            final_reply('{"message":"What would you like?"}'),
        ]
    )
    seed = {"_choose_messages": [{"role": "user", "content": WANT}]}
    return _derived_run(_derived_choose(), llm, WANT, seed=seed)


# --------------------------------------------------------------
# B1: the corpus is keyed by method
# --------------------------------------------------------------


class TestTheCorpusIsKeyedByMethod:
    def test_641_of_656_golden_rows_are_not_complete(self) -> None:
        """B1: the rows of the role-overlay golden are `<method>:<sha256>`; the `llm` form
        speaks `complete` only, and `complete` is the classifier in 15 rows."""
        cases = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]
        counts: Counter[str] = Counter(
            row.split(":")[0]
            for record in cases.values()
            for run in ("turns", "stream")
            for row in record[run]["requests"]
        )
        assert len(cases) == 114
        assert counts["extract_field"] > 0
        assert counts["generate_response"] > 0
        assert counts["extract_bulk_data"] > 0
        assert counts["generate_response_stream"] > 0
        total = sum(counts.values())
        assert counts["complete"] * 20 < total, counts  # under 5 percent
        assert total - counts["complete"] > 600, counts

    def test_the_plain_scenario_calls_complete_only_for_the_classifier(self) -> None:
        """B1: in the plain scenario the one `complete` row of each run is the classification;
        extraction, reply and stream are the other four methods."""
        record = kc._scenario_plain()
        turns = Counter(row["method"] for row in record["requests"])
        stream = Counter(row["method"] for row in record["stream"]["requests"])
        assert turns == {
            "generate_response": 3,
            "extract_field": 2,
            "complete": 2,
            "extract_bulk_data": 1,
        }
        assert stream["generate_response_stream"] == 1
        assert stream["complete"] == 1

    def test_the_expansion_sends_other_methods_and_other_bytes(self) -> None:
        """B1: the greet state, native and expanded, on the same message."""
        native = _native_greet_run()
        derived = _derived_greet_run()
        assert _methods(native.llm) == [
            "generate_response",
            "extract_field",
            "generate_response",
        ]
        assert _methods(derived.llm) == ["complete", "complete", "complete"]
        assert not set(_methods(native.llm)) & set(_methods(derived.llm))
        for (n_method, n_req), (d_method, d_req) in zip(
            native.llm.call_history, derived.llm.call_history, strict=True
        ):
            assert (
                kc._request_dump(n_method, n_req)["sha256"]
                != (kc._request_dump(d_method, d_req)["sha256"])
            )
        native_body = native.llm.call_history[0][1].model_dump(mode="json")
        derived_body = derived.llm.call_history[0][1].model_dump(mode="json")
        assert "system_prompt" in native_body and "messages" not in native_body
        assert "messages" in derived_body and "system_prompt" not in derived_body

    def test_the_choose_state_has_five_native_calls_and_four_complete(self) -> None:
        """B1 and B6: bulk extraction, the classifier and the reply are separate native methods."""
        native = _native_choose_run()
        derived = _derived_choose_run()
        assert _methods(native.llm) == [
            "generate_response",
            "extract_field",
            "complete",
            "extract_bulk_data",
            "generate_response",
        ]
        assert _methods(derived.llm) == ["complete"] * 4


# --------------------------------------------------------------
# B2, B3: greeting, order, history, typed data
# --------------------------------------------------------------


class TestOrderHistoryAndData:
    def test_the_greeting_is_spoken_at_start_natively_and_at_the_first_step_otherwise(
        self,
    ) -> None:
        """B2: `start_conversation` returns the greeting natively; an llm state makes no call
        until the first step, so the opening is empty and no request was made."""
        native = _native_greet_run()
        derived = _derived_greet_run()
        assert native.opening == "Hello" and native.started_calls == [
            "generate_response"
        ]
        assert derived.opening == "" and derived.started_calls == []

    def test_the_message_does_not_reach_the_extraction_request_by_itself(self) -> None:
        """B2: native extraction carries the user message; the expanded extract state sends only
        its system turn unless the host writes the transcript."""
        native = _native_greet_run()
        unseeded = _derived_greet_run(seed=False)
        seeded = _derived_greet_run(seed=True)
        native_extract = native.llm.call_history[1][1]
        assert native_extract.user_message == MESSAGE
        bare = unseeded.llm.call_history[1][1].model_dump(mode="json")
        assert [m["role"] for m in bare["messages"]] == ["system"]
        assert MESSAGE not in json.dumps(bare)
        written = seeded.llm.call_history[1][1].model_dump(mode="json")
        assert [m["role"] for m in written["messages"]] == ["system", "user"]

    def test_no_declarative_route_writes_the_transcript_from_a_notice(self) -> None:
        """B2: a wait return key is never internal and `messages_key` is internal, so the
        notice cannot be returned into a transcript by the document."""
        definition = _derived_greet()
        definition["states"]["greet_wait"]["wait"]["returns"] = {
            "_extract_messages": "value.text"
        }
        with pytest.raises(ValueError, match="internal"):
            FSMDefinition(**definition)

    def test_the_reply_is_in_no_history_and_is_raw_json_text(self) -> None:
        """B3: the native reply is in `Conversation.exchanges`; the `llm` form keeps the reply
        as the JSON text of a result record, writes no history and returns no response."""
        native = _native_greet_run()
        derived = _derived_greet_run()
        assert native.reply == "Bye"
        assert [
            next(iter(turn))
            for turn in native.api.get_conversation_history(native.conversation_id)
        ] == ["system", "user", "system"]
        assert derived.api.get_conversation_history(derived.conversation_id) == []
        assert derived.reply is None
        record = derived.api.get_data(derived.conversation_id)["done_result"]
        assert record["text"] == '{"message":"Bye"}'

    def test_extraction_is_text_in_a_record_and_never_a_context_key(self) -> None:
        """B3: native `name` is a context key an edge can gate on; the expanded extract state
        has no `extract` field (Phase 1.4 unbuilt): the value is inside a JSON string."""
        native = _native_greet_run()
        derived = _derived_greet_run()
        assert native.api.get_data(native.conversation_id)["name"] == "Ada"
        data = derived.api.get_data(derived.conversation_id)
        assert "name" not in data
        assert json.loads(data["extract_result"]["text"]) == {"name": "Ada"}

    def test_the_choose_state_loses_its_typed_keys(self) -> None:
        """B3 and B6: after the same message the native state holds `item`; the expansion holds
        none of `item` and `user_intent`, only two result records."""
        native = _native_choose_run()
        derived = _derived_choose_run()
        assert native.api.get_data(native.conversation_id) == {"item": "lamp"}
        data = derived.api.get_data(derived.conversation_id)
        assert not {"item", "user_intent"} & set(data)
        assert json.loads(data["item_result"]["text"]) == {"item": "lamp"}


# --------------------------------------------------------------
# B4: handler timings
# --------------------------------------------------------------


def _after_message(log: list[str]) -> Counter[str]:
    return Counter(log[log.index("--message") + 1 :])


class TestHandlerTimings:
    def test_pre_and_post_processing_fire_once_per_message_natively_and_once_per_hop(
        self,
    ) -> None:
        """B4: the moments the host's handlers see move; a derived turn needs a turn-group
        marker to restore them."""
        native_log: list[str] = []
        derived_log: list[str] = []
        _native_greet_run(log=native_log)
        _derived_greet_run(log=derived_log)
        native = _after_message(native_log)
        derived = _after_message(derived_log)
        for timing in ("PRE_PROCESSING", "POST_PROCESSING"):
            assert native[timing] == 1, native
            assert derived[timing] == 3, derived
        for timing in ("PRE_TRANSITION", "POST_TRANSITION"):
            assert native[timing] == 1, native
            assert derived[timing] == 3, derived
        assert native != derived


# --------------------------------------------------------------
# B5: streaming
# --------------------------------------------------------------


class TestStreaming:
    def test_the_native_reply_streams_and_the_expansion_streams_nothing(self) -> None:
        """B5: `generate_response_stream` is native only; `complete` is one non-streamed call."""
        native_llm = ScriptedLLM(
            extraction_data={"name": "Ada"},
            responses={"greet": "Hello", "done": "Bye"},
            stream_chunks=("By", "e!"),
        )
        native_api = API.from_definition(_native_greet(), llm_interface=native_llm)
        native_id, _ = native_api.start_conversation()
        native_text = "".join(native_api.converse_stream(MESSAGE, native_id))
        assert native_text == "Bye!"
        assert "generate_response_stream" in _methods(native_llm)

        derived_llm = ScriptedLLM(
            [
                final_reply('{"message":"Hello"}'),
                final_reply('{"name":"Ada"}'),
                final_reply('{"message":"Bye"}'),
            ],
            stream_chunks=("By", "e!"),
        )
        derived_api = API.from_definition(_derived_greet(), llm_interface=derived_llm)
        derived_id, _ = derived_api.start_conversation(initial_context=dict(SEED))
        derived_api.run_until_terminal(derived_id, max_steps=10)
        derived_api.notify(derived_id, "message", {"text": MESSAGE})
        derived_api.update_context(
            derived_id,
            {"_extract_messages": [{"role": "user", "content": MESSAGE}]},
        )
        derived_text = "".join(
            derived_api.run_until_terminal_stream(derived_id, max_steps=10)
        )
        assert derived_text == ""
        assert "generate_response_stream" not in _methods(derived_llm)


# --------------------------------------------------------------
# B6: classification
# --------------------------------------------------------------


class TestClassification:
    def test_the_native_classifier_has_a_schema_a_threshold_and_a_fallback(
        self,
    ) -> None:
        """B6: native sends an intent enum schema and applies the 0.5 threshold: a 0.2 `buy`
        stays in `choose`. The expansion keeps the model text, with no threshold and no key."""
        native = _native_choose_run()
        classifier = next(
            request
            for method, request in native.llm.call_history
            if method == "complete"
        ).model_dump(mode="json")
        schema = json.dumps(classifier["response_format"])
        assert '"enum": ["buy", "browse"]' in schema
        assert native.api.get_current_state(native.conversation_id) == "choose"
        assert "user_intent" not in native.api.get_data(native.conversation_id)

        derived = _derived_choose_run()
        text = derived.api.get_data(derived.conversation_id)["intent_result"]["text"]
        assert json.loads(text) == {"intent": "buy", "confidence": 0.2}
        # no gate can read the intent: the state moved on only because a reply came back
        assert derived.api.get_current_state(derived.conversation_id) == "choose_wait"


# --------------------------------------------------------------
# B7: the bytes the provider receives
# --------------------------------------------------------------


def _fake_provider_response(content: str) -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    response.choices[0].message.tool_calls = None
    response.choices[0].finish_reason = "stop"
    return response


def _wire(
    model: str, replies: list[str], drive: Callable[[LiteLLMInterface], None]
) -> list[dict[str, Any]]:
    """The keyword arguments of every provider call that *drive* makes (no network)."""
    seen: list[dict[str, Any]] = []
    queue = list(replies)

    def completion(**kwargs: Any) -> MagicMock:
        seen.append(kwargs)
        return _fake_provider_response(queue.pop(0))

    with (
        patch("fsm_llm.llm.providers.litellm.completion", side_effect=completion),
        patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params",
            return_value=["response_format"],
        ),
    ):
        drive(LiteLLMInterface(model=model))
    return seen


def _native_wire(model: str) -> list[dict[str, Any]]:
    def drive(llm: LiteLLMInterface) -> None:
        api = API.from_definition(_native_greet(), llm_interface=llm)
        conversation_id, _ = api.start_conversation()
        api.converse(MESSAGE, conversation_id)

    replies = [
        '{"message":"Hello"}',
        '{"field_name":"name","value":"Ada","confidence":1.0,"reasoning":"x"}',
        '{"message":"Bye"}',
    ]
    return _wire(model, replies, drive)


def _bare(text: str) -> str:
    """Drop the Ollama `/nothink` marker the provider prepends to the last user turn."""
    return text.removeprefix("/nothink\n")


def _derived_wire_with_native_prompts(
    model: str, native: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The best case: instructions and transcripts are COPIED from the native wire."""
    definition = _derived_greet()
    states = definition["states"]
    for state_id, call in (("greet_say", 0), ("greet_extract", 1), ("done_say", 2)):
        states[state_id]["llm"]["instructions"] = native[call]["messages"][0]["content"]

    def drive(llm: LiteLLMInterface) -> None:
        api = API.from_definition(definition, llm_interface=llm)
        conversation_id, _ = api.start_conversation(initial_context=dict(SEED))
        api.run_until_terminal(conversation_id, max_steps=10)
        api.notify(conversation_id, "message", {"text": MESSAGE})
        api.update_context(
            conversation_id,
            {
                "_extract_messages": [
                    {
                        "role": "user",
                        "content": _bare(native[1]["messages"][1]["content"]),
                    }
                ],
                "_done_messages": [
                    {
                        "role": "user",
                        "content": _bare(native[2]["messages"][1]["content"]),
                    }
                ],
            },
        )
        api.run_until_terminal(conversation_id, max_steps=10)

    replies = ['{"message":"Hello"}', '{"name":"Ada"}', '{"message":"Bye"}']
    return _wire(model, replies, drive)


class TestTheWireBytes:
    def test_equal_messages_need_the_native_prompt_copied_in_and_the_greeting_still_differs(
        self,
    ) -> None:
        """B7 and B2: with the native system prompts and user turns copied into `instructions`
        and the transcript, the extraction and the reply messages reach the provider equal.
        The greeting does not: the native one adds the neutral user turn, an llm state sends
        none. The copy is the point: the native prompt is built at run time."""
        native = _native_wire("test-model")
        derived = _derived_wire_with_native_prompts("test-model", native)
        assert len(native) == len(derived) == 3
        assert derived[1]["messages"] == native[1]["messages"]
        assert derived[2]["messages"] == native[2]["messages"]
        assert [m["role"] for m in native[0]["messages"]] == ["system", "user"]
        assert [m["role"] for m in derived[0]["messages"]] == ["system"]

    def test_the_native_prompt_holds_run_time_content_a_static_instruction_cannot(
        self,
    ) -> None:
        """B7: the reply prompt of the post-transition state carries the user message and the
        history; the author's `instructions` of the expansion is fixed text in the definition."""
        native = _native_wire("test-model")
        assert MESSAGE in native[2]["messages"][0]["content"]
        assert "<conversation_history>" in native[2]["messages"][0]["content"]
        definition_text = json.dumps(_derived_greet())
        assert MESSAGE not in definition_text
        assert "conversation_history" not in definition_text

    def test_ollama_reply_temperature_moves(self) -> None:
        """B7: a native reply runs at the Pass-2 temperature (0.5); a structured `complete`
        runs at 0, so the reply of the expansion is sampled differently."""
        native = _native_wire("ollama_chat/test")
        derived = _derived_wire_with_native_prompts("ollama_chat/test", native)
        assert [call["temperature"] for call in native] == [0.5, 0, 0.5]
        assert [call["temperature"] for call in derived] == [0, 0, 0]

    def test_the_apology_retry_has_no_equivalent(self) -> None:
        """B7: a reply that is JSON with no `message` is replaced by the generic apology and
        retried once (D-020 of plan 21cd7f8e): two provider calls. The `llm` form records the
        bad text as an `ok` result after one call."""

        def native_drive(llm: LiteLLMInterface) -> None:
            api = API.from_definition(_native_greet(), llm_interface=llm)
            _, opening = api.start_conversation()
            assert opening == "Hello"

        native = _wire(
            "test-model", ['{"oops":1}', '{"message":"Hello"}'], native_drive
        )
        assert len(native) == 2

        records: list[dict[str, Any]] = []

        def derived_drive(llm: LiteLLMInterface) -> None:
            api = API.from_definition(_derived_greet(), llm_interface=llm)
            conversation_id, _ = api.start_conversation(initial_context=dict(SEED))
            api.run_until_terminal(conversation_id, max_steps=10)
            records.append(api.get_data(conversation_id)["greet_result"])

        derived = _wire(
            "test-model", ['{"oops":1}', '{"message":"Hello"}'], derived_drive
        )
        assert len(derived) == 1
        assert records[0]["status"] == "ok" and records[0]["text"] == '{"oops":1}'


# --------------------------------------------------------------
# B8: roles, and what is not a blocker
# --------------------------------------------------------------


class TestRolesAndChecks:
    def test_the_tier_a_role_is_refused_only_on_a_wait_state(self) -> None:
        """B8: a role on a conversation state loads; the expansion's `llm` state now takes one
        too (persona, instructions, model; plan 2026-12-18 D-006), while its `wait` state still
        cannot wear a role."""
        role = {"writer": {"persona": "A careful writer", "model": "fast"}}
        native = _native_greet()
        native["roles"] = role
        native["states"]["greet"]["role"] = "writer"
        FSMDefinition(**native)
        derived = _derived_greet()
        derived["roles"] = role
        derived["states"]["greet_say"]["role"] = "writer"
        FSMDefinition(**derived)  # an `llm` state takes the role
        refused = _derived_greet()
        refused["roles"] = role
        refused["states"]["greet_wait"]["role"] = "writer"
        with pytest.raises(ValueError, match="a wait state cannot wear a role"):
            FSMDefinition(**refused)

    def test_check_fsm_accepts_the_expansion(self) -> None:
        """Not a blocker: the hollow and silent state rules are static and run on the document."""
        assert check_fsm(_derived_greet()).as_dict()["errors"] == []
        assert check_fsm(_derived_choose()).as_dict()["errors"] == []
