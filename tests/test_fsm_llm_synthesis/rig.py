"""The rig of the synthesis host rows: a real ``API`` on a host with one ``synthesize`` state and a
``SynthesisRegistry``, and what a row reads back.

Interface of ``make_rig(valid_fsm, tmp_path=None, **options)``: ``valid_fsm`` is the compile the
strong model returns (unless ``replies`` is given); ``tmp_path`` makes a library when given;
``extraction``, ``policy``, ``config`` (keys of the host's ``synthesize`` state), ``context``,
``cheap`` (a replacement cheap model), ``reviewer``, ``event_log``, ``host_edit`` (a callable that
edits the host definition dict before the API is built) and ``strong`` (a replacement strong model)
shape the run. It returns a ``Rig``. ``Rig.converse`` is one user turn followed by
``SynthesisRegistry.drive``; ``Rig.run`` is a bounded ``run_until_terminal``.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fsm_llm.engine.api.conversation import API
from fsm_llm.runtime import EventLog
from fsm_llm.synthesis import FSMLibrary, SynthesisPolicy, SynthesisRegistry
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm_synthesis.conftest import ScriptedRunnerLLM, host_fsm

GOAL = "Book a table for two"
PERSONA = "A calm hotel concierge"
NOISE = "PARENT-ONLY-NOISE"
CONTEXT = {"topic": "tables", "noise_note": NOISE, "db_password": "hunter2"}
REPLIES = {
    "start": "Hello",
    "ask": "What is the answer?",
    "done": "Thanks",
    "booked": "Booked!",
    "apology": "Sorry",
}


def make_host(**synthesize: Any) -> dict[str, Any]:
    """greet -> solve (synthesize) -> booked on ok, apology on failed/aborted."""
    return host_fsm(
        name="Concierge",
        description="Host conversation",
        persona=PERSONA,
        states=("start", "solve", "booked", "apology"),
        goal=GOAL,
        inputs=["topic"],
        return_keys=["answer"],
        greet_text="Say hello",
        work_description="run the procedure",
        ok_text="Say booked",
        fail_text="Apologise",
        edge_prefix="go to ",
        synthesize=synthesize,
    )


@dataclass
class Rig:
    api: API
    conv: str
    cheap: ScriptedRunnerLLM
    strong: ScriptedLLM
    registry: SynthesisRegistry
    library: FSMLibrary | None

    def run(self, max_steps: int = 120) -> list[Any]:
        return list(self.api.run_until_terminal(self.conv, max_steps=max_steps))

    def converse(self, message: str) -> str:
        replies = [self.api.converse(message, self.conv)]
        steps = self.api.run_until_terminal(
            self.conv, max_steps=120, stop_at_conversation=True
        )
        replies += [step.response or "" for step in steps]
        return "\n".join(r for r in replies if r)

    def step_until(self, done: Callable[["Rig"], bool], max_steps: int = 120) -> None:
        for _ in range(max_steps):
            if done(self):
                return
            self.api.advance(self.conv)
        raise AssertionError(f"not reached; at {self.state!r}, depth {self.depth}")

    def to_procedure(self) -> None:
        """Message-free steps until the obtained procedure's first state is on top."""
        self.step_until(lambda rig: rig.depth == 2 and rig.state == "ask")

    @property
    def state(self) -> str:
        return self.api.get_current_state(self.conv)

    @property
    def depth(self) -> int:
        return self.api.get_stack_depth(self.conv)

    @property
    def data(self) -> dict[str, Any]:
        return self.api.get_data(self.conv)

    @property
    def result(self) -> dict[str, Any]:
        return self.data["synthesis_result"]

    def extractions(self) -> int:
        return sum(1 for kind, _ in self.cheap.call_history if kind == "extract_field")


def make_rig(
    valid_fsm: dict[str, Any],
    tmp_path: Any = None,
    *,
    replies: list[Any] | None = None,
    extraction: dict[str, Any] | None = None,
    policy: SynthesisPolicy | None = None,
    config: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
    cheap: ScriptedRunnerLLM | None = None,
    strong: ScriptedLLM | None = None,
    reviewer: Any = None,
    event_log: EventLog | None = None,
    host_edit: Callable[[dict[str, Any]], None] | None = None,
    **api_options: Any,
) -> Rig:
    cheap = cheap or ScriptedRunnerLLM(
        {"answer": "42"} if extraction is None else extraction, dict(REPLIES)
    )
    strong = strong or ScriptedLLM(
        [json.dumps(valid_fsm)] if replies is None else replies, model="compiler"
    )
    library = FSMLibrary(tmp_path / "lib") if tmp_path is not None else None
    registry = SynthesisRegistry(
        strong, policy=policy, library=library, reviewer=reviewer
    )
    definition = make_host(**(config or {}))
    if host_edit is not None:
        host_edit(definition)
    api = API.from_definition(
        definition=definition,
        llm_interface=cheap,
        event_log=event_log,
        **registry.api_options(),
        **api_options,
    )
    conv, _ = api.start_conversation(CONTEXT if context is None else context)
    return Rig(api, conv, cheap, strong, registry, library)
