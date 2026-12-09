"""The run hooks on ``Agent`` (plan f2de25c6 step 4.1, D-011 and D-026).

``Agent.arun`` is the one seam of the hooks of a pattern file on the engine body: ``before_run`` once, then
attempts (each with its own ``HookContext``) whose ``after_run`` hooks may reject with a ``Retry``, and
``on_iteration`` hooks that run at every step after the agent's own upkeep and write through a writer that
refuses an internal-prefixed key. The rows below are the rows of ``test_hooks.py`` (the class path) for the
``Agent`` path; the request bytes and outcomes of the presets are held by ``test_preset_graphs.py`` (the
``preset_agent_cases`` rows against ``pattern_graph_request_bytes.json``).
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent, SemanticMemoryStore
from fsm_llm.agents import agent as agent_module
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.run_hooks import hooks as hook_lib
from fsm_llm.agents.run_hooks.drive import hook_write
from fsm_llm.agents.run_hooks.seam import RUN_ATTEMPT, RUN_RESULT, RUN_TASK, Retry
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import PatternEnvelope, parse_executable
from fsm_llm.core.definitions.executable_pattern import HookBinding
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import CancelToken, RunContext
from fsm_llm.engine.executables.namespaces import HANDLERS
from tests import pattern_runs as runs

_REFLECTION = "[Reflection] Pause and assess"


def _result(answer: str = "ok", ok: bool = True) -> RunResult:
    return RunResult(
        status=Status.OK if ok else Status.FAILED,
        answer=answer,
        detail={"stop_reason": "answered" if ok else "no_result"},
    )


def _loop(monkeypatch: pytest.MonkeyPatch, answers: Any, tasks: Any = None) -> None:
    """Replace the inner attempt: each call returns the next answer (an exception is raised)."""
    queue = iter(answers)

    async def attempt(self: Any, task: str, initial_context: Any, scope: Any) -> Any:
        if tasks is not None:
            tasks.append(task)
        value = next(queue)
        if isinstance(value, BaseException):
            raise value
        return _result(value)

    monkeypatch.setattr(Agent, "_arun_once", attempt)


def _bound(monkeypatch: pytest.MonkeyPatch, name: str, factory: Any) -> None:
    monkeypatch.setitem(HANDLERS._objects, name, factory)


def _hooked(hooks: list[tuple[str, str]], **kw: Any) -> Agent:
    """An ``Agent`` over a copy of the react document that binds *hooks* ``(name, at)``."""
    doc = pf.load_document("react")
    doc["id"] = "user.hooked"
    doc["lifecycle"] = "draft"
    doc["body"]["run"] = {"hooks": [{"hook": n, "at": at} for n, at in hooks]}
    envelope = parse_executable(doc)
    assert isinstance(envelope, PatternEnvelope)
    kw.setdefault("llm_interface", runs.ScriptedModel())
    return Agent(envelope, runs._tools(), **kw)


def _verified(verify: Any, retries: int = 1, **kw: Any) -> Agent:
    return Agent(
        "verified_react",
        runs._tools(),
        verification_fn=verify,
        max_verify_retries=retries,
        llm_interface=runs.ScriptedModel(),
        **kw,
    )


def _embed(text: str) -> list[float]:
    t = text.lower()
    return [float(t.count("python") + t.count("language") + t.count("zephyr")), 0.0]


def _store() -> SemanticMemoryStore:
    return SemanticMemoryStore(embed_fn=_embed)


def _memory_agent(store: Any = None, **kw: Any) -> Agent:
    return Agent(
        "auto_memory",
        runs._tools(),
        memory=store if store is not None else _store(),
        llm_interface=runs.ScriptedModel(),
        **kw,
    )


class TestVerifyRetryOnAgent:
    def test_a_rejected_answer_reruns_with_the_feedback_up_to_the_option(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tasks: list[str] = []
        _loop(monkeypatch, ["bad", "bad", "good"], tasks)
        agent = _verified(lambda a, c: {"ok": a == "good", "feedback": "say good"}, 2)

        result = agent.run("q")

        assert result.answer == "good" and result.success
        assert tasks[0] == "q" and len(tasks) == 3
        # the note is folded into the BASE task each time, never into the previous attempt
        assert tasks[1] == tasks[2]
        assert tasks[1].startswith("q\n\n[A previous answer was rejected")
        assert (
            tasks[1].count("rejected by verification") == 1 and "say good" in tasks[1]
        )

    def test_the_last_rejected_answer_ships_as_verification_failed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tasks: list[str] = []
        _loop(monkeypatch, ["a", "b", "c"], tasks)

        result = _verified(lambda a, c: False, 1).run("q")

        assert len(tasks) == 2  # one extra attempt, as max_verify_retries says
        assert result.answer == "b" and result.success is False
        assert result.status is Status.FAILED
        assert result.detail["stop_reason"] == "verification_failed"

    def test_the_verifier_reads_the_answer_and_the_public_context(self) -> None:
        seen: list[Any] = []

        def verify(answer: Any, context: Any) -> bool:
            seen.append((answer, context))
            return True

        result = _verified(verify).run("q")

        ((answer, context),) = seen
        assert answer == result.answer and isinstance(answer, str)
        assert dict(context) == dict(result.outputs)

    def test_a_raising_verifier_is_a_rejection_never_a_pass(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tasks: list[str] = []
        _loop(monkeypatch, ["x", "x"], tasks)

        def boom(answer: Any, context: Any) -> Any:
            raise RuntimeError("verifier crashed")

        result = _verified(boom, 1).run("q")

        assert len(tasks) == 2 and "verifier crashed" in tasks[1]
        assert result.success is False
        assert result.detail["stop_reason"] == "verification_failed"

    def test_zero_retries_means_one_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tasks: list[str] = []
        _loop(monkeypatch, ["a", "b"], tasks)

        result = _verified(lambda a, c: False, 0).run("q")

        assert len(tasks) == 1
        assert result.detail["stop_reason"] == "verification_failed"

    def test_no_verifier_runs_once_and_a_raising_loop_is_not_retried(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tasks: list[str] = []
        _loop(monkeypatch, [RuntimeError("provider down")], tasks)

        with pytest.raises(RuntimeError, match="provider down"):
            _verified(lambda a, c: False, 3).run("q")

        assert tasks == ["q"]  # nothing to verify, so nothing to retry
        tasks.clear()
        _loop(monkeypatch, ["a", "b"], tasks)
        assert _verified(None, 3).run("q").answer == "a" and tasks == ["q"]

    def test_each_attempt_has_its_own_context_with_the_attempt_number(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        scopes: list[dict[str, Any]] = []

        async def attempt(
            self: Any, task: str, initial_context: Any, scope: Any
        ) -> Any:
            scopes.append(scope)
            return _result("x")

        monkeypatch.setattr(Agent, "_arun_once", attempt)
        _verified(lambda a, c: False, 2).run("caller task")

        assert len({id(s) for s in scopes}) == 3
        assert [s[RUN_ATTEMPT] for s in scopes] == [0, 1, 2]
        assert {s[RUN_TASK] for s in scopes} == {"caller task"}
        assert all(RUN_RESULT in s for s in scopes)

    def test_a_negative_retry_count_and_a_bool_are_refused(self) -> None:
        for bad in (-1, True):
            with pytest.raises(AgentError, match="max_verify_retries"):
                _verified(None, bad)

    def test_a_bounded_retry_is_a_value_on_a_real_run(self) -> None:
        # no patched attempt: the scripted model answers, the verifier rejects twice, the last answer ships
        agent = _verified(lambda a, c: False, 1, max_iterations=5)
        result = agent.run(runs._TASK)
        assert isinstance(result, RunResult)
        assert (result.status, result.reason) == (Status.FAILED, None)
        assert result.detail["stop_reason"] == "verification_failed"
        assert result.answer


class TestRecallAndRememberOnAgent:
    def test_recall_rewrites_the_task_before_and_remember_stores_the_original(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = _store()
        store.add("My favorite language is Python")
        tasks: list[str] = []
        _loop(monkeypatch, ["Python"], tasks)

        _memory_agent(store).run("what language do I like?")

        assert tasks[0].startswith("[Relevant things you remember]")
        assert "Python" in tasks[0]
        added = [text for text, _, _ in store.search("what language do I like?", k=5)]
        assert any(
            t.startswith("Q: what language do I like?\nA: Python") for t in added
        )
        assert not any("[Relevant things" in t for t in added)

    def test_remember_runs_in_a_finally_when_the_run_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = _store()
        _loop(monkeypatch, [RuntimeError("budget exhausted")])

        with pytest.raises(RuntimeError, match="budget exhausted"):
            _memory_agent(store).run("remember: my name is Nikolas")

        assert len(store) == 1  # the raw task, as the class did

    def test_the_options_switch_remember_and_recall_off(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = _store()
        store.add("zephyr fact")
        tasks: list[str] = []
        _loop(monkeypatch, ["a", "b"], tasks)

        _memory_agent(store, auto_remember=False, recall_k=0).run("zephyr?")
        assert len(store) == 1 and tasks == ["zephyr?"]
        agent = _memory_agent(store, remember_only_on_success=True)

        async def failing(self: Any, task: str, ic: Any, scope: Any) -> Any:
            return _result("n", False)

        monkeypatch.setattr(Agent, "_arun_once", failing)
        agent.run("q")
        assert len(store) == 1  # a failed run is not stored when opted in

    def test_a_retry_chain_remembers_once_for_the_final_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = _store()
        _loop(monkeypatch, ["bad", "good"])
        # the flat `verified_react` file with the two memory hooks added after its verify hook
        flat = pf.load_envelope("verified_react")
        run = flat.body.run
        hooks = [
            *run.hooks,
            HookBinding(hook="agents.memory_recall", at="before_run"),
            HookBinding(hook="agents.memory_remember", at="after_run"),
        ]
        envelope = flat.model_copy(
            update={
                "body": flat.body.model_copy(
                    update={"run": run.model_copy(update={"hooks": hooks})}
                )
            }
        )
        agent = Agent(
            envelope,
            runs._tools(),
            verification_fn=lambda a, c: a == "good",
            max_verify_retries=2,
            memory=store,
            llm_interface=runs.ScriptedModel(),
        )

        assert agent.run("q").answer == "good"
        assert len(store) == 1  # the rejected attempt stopped the chain before remember

    def test_a_store_is_made_when_none_is_given_and_a_file_without_the_hook_takes_none(
        self,
    ) -> None:
        agent = Agent("auto_memory", runs._tools(), llm_interface=runs.ScriptedModel())
        assert isinstance(agent._callables["memory"], SemanticMemoryStore)
        with pytest.raises(TypeError, match="memory"):
            Agent(
                "react",
                runs._tools(),
                memory=_store(),
                llm_interface=runs.ScriptedModel(),
            )

    def test_the_respond_tool_is_registered_on_the_callers_registry_unless_refused(
        self,
    ) -> None:
        tools = runs._tools()
        _memory_agent(enable_respond=False)
        Agent(
            "auto_memory",
            tools,
            memory=_store(),
            enable_respond=False,
            llm_interface=runs.ScriptedModel(),
        )
        assert "respond" not in tools
        Agent("auto_memory", tools, memory=_store(), llm_interface=runs.ScriptedModel())
        assert "respond" in tools
        # a react agent never gets it, and a `respond` of the caller is kept
        plain = runs._tools()
        Agent("react", plain, llm_interface=runs.ScriptedModel())
        assert "respond" not in plain
        own = runs._tools()
        own.register_function(lambda p: "mine", name="respond", description="own")
        before = own.get("respond")
        Agent("auto_memory", own, memory=_store(), llm_interface=runs.ScriptedModel())
        assert own.get("respond") is before

    def test_a_missing_memory_object_is_a_named_error(self) -> None:
        for factory in (hook_lib.memory_recall, hook_lib.memory_remember):
            with pytest.raises(AgentError, match="'memory'"):
                factory(hook_lib.HookContext(), None)


class TestTheSeamShapesOnAgent:
    def test_an_after_run_hook_returning_something_else_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _loop(monkeypatch, ["a"])
        _bound(monkeypatch, "test.odd", lambda ctx, b: lambda: "again")

        with pytest.raises(AgentError, match="not a Retry"):
            _hooked([("test.odd", "after_run")]).run("go")

    def test_a_handler_factory_is_no_hook_at_any_position(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _bound(monkeypatch, "test.list", lambda ctx, b: [])
        for at in ("before_run", "after_run", "on_iteration"):
            if at != "on_iteration":  # a step hook is reached only by a real run
                _loop(monkeypatch, ["a"])
            with pytest.raises(AgentError, match="is not a hook"):
                _hooked([("test.list", at)]).run("go")
            monkeypatch.undo()
            _bound(monkeypatch, "test.list", lambda ctx, b: [])

    def test_the_first_retry_ends_the_chain_of_its_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        _loop(monkeypatch, ["a", "b"])
        counter = iter([Retry("again"), None])
        _bound(monkeypatch, "test.judge", lambda ctx, b: lambda: next(counter))
        _bound(monkeypatch, "test.last", lambda ctx, b: lambda: events.append("last"))

        agent = _hooked([("test.judge", "after_run"), ("test.last", "after_run")])

        assert agent.run("go").answer == "b"
        assert events == ["last"]  # only the accepted attempt reached the second hook

    def test_before_run_hooks_apply_in_declared_order_once_per_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tasks: list[str] = []
        _loop(monkeypatch, ["x", "y"], tasks)
        built: list[str] = []

        def one(ctx: Any, binding: Any) -> Any:
            built.append("one")
            return lambda t: t + "1"

        _bound(monkeypatch, "test.one", one)
        _bound(monkeypatch, "test.two", lambda ctx, b: lambda t: t + "2")
        counter = iter([Retry("n"), None])
        _bound(monkeypatch, "test.judge", lambda ctx, b: lambda: next(counter))
        agent = _hooked(
            [
                ("test.one", "before_run"),
                ("test.two", "before_run"),
                ("test.judge", "after_run"),
            ]
        )

        agent.run("t")

        assert built == ["one"]  # built and applied once, not once per attempt
        assert tasks == ["t12", "t12\n\nn"]  # retried on the rewritten base

    def test_the_two_hooks_the_agent_serves_itself_never_run_through_the_seam(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # a file that binds the cut-off hook runs it natively (agent_verdict); the seam would hand it an
        # AgentResult-shaped read of a RunResult
        built: list[str] = []
        _loop(monkeypatch, ["a"])
        for name in hook_lib.NATIVE_HOOKS:
            monkeypatch.setitem(
                HANDLERS._objects,
                name,
                lambda ctx, b, n=name: built.append(n) or (lambda: None),
            )
        _hooked([(name, "after_run") for name in sorted(hook_lib.NATIVE_HOOKS)]).run(
            "go"
        )
        assert built == []

    def test_the_hook_helpers_are_the_ones_of_the_class_path(self) -> None:
        assert PatternAgent._hook_write is hook_write


class TestOnIterationOnAgent:
    def test_a_hook_gets_the_step_a_reader_and_a_writer_at_every_step(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        steps: list[int] = []
        read_back: list[Any] = []

        def hook(step: int, read: Any, write: Any) -> None:
            steps.append(step)
            write({"note": step})
            read_back.append(read().get("note"))

        _bound(monkeypatch, "test.step", lambda ctx, b: hook)
        agent = _hooked([("test.step", "on_iteration")], max_iterations=5)

        result = agent.run(runs._TASK)

        assert steps and steps == sorted(set(steps))
        assert read_back == steps  # the writer's value is what the reader sees
        assert result.outputs["note"] == steps[-1]

    def test_a_hook_runs_after_the_agents_own_upkeep_of_the_same_step(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[tuple[str, int]] = []
        real = agent_module.graph_upkeep

        def spy(api: Any, envelope: Any, **kw: Any) -> Any:
            inner = real(api, envelope, **kw)

            def upkeep(conversation_id: str, step: int) -> None:
                events.append(("upkeep", step))
                inner(conversation_id, step)

            return upkeep

        monkeypatch.setattr(agent_module, "graph_upkeep", spy)
        _bound(
            monkeypatch,
            "test.step",
            lambda ctx, b: lambda step, read, write: events.append(("hook", step)),
        )

        _hooked([("test.step", "on_iteration")], max_iterations=4).run(runs._TASK)

        steps = sorted({step for _, step in events})
        assert len(steps) > 2
        assert events == [(kind, step) for step in steps for kind in ("upkeep", "hook")]

    def test_a_cancel_outranks_the_hook_of_the_next_step(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        token = CancelToken()
        calls: list[int] = []

        def hook(step: int, read: Any, write: Any) -> None:
            calls.append(step)
            token.cancel()

        _bound(monkeypatch, "test.step", lambda ctx, b: hook)
        agent = _hooked(
            [("test.step", "on_iteration")], context=RunContext(cancel=token)
        )

        result = agent.run(runs._TASK)

        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert len(calls) == 1  # the next step's own check ran first

    @pytest.mark.parametrize(
        "key", ["_approval_granted", "_run_output_keys", "__x", "_anything"]
    )
    def test_a_hook_has_no_path_to_the_grant(
        self, monkeypatch: pytest.MonkeyPatch, key: str
    ) -> None:
        _bound(
            monkeypatch,
            "test.grant",
            lambda ctx, b: lambda step, read, write: write({"fine": 1, key: True}),
        )
        agent = _hooked([("test.grant", "on_iteration")])

        with pytest.raises(AgentError, match="internal keys"):
            agent.run(runs._TASK)

    def test_no_hooks_means_no_context_is_built_per_step(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = Agent("react", runs._tools(), llm_interface=runs.ScriptedModel())
        calls: list[int] = []
        real = Agent._hook_context

        def counted(self: Any) -> Any:
            calls.append(1)
            return real(self)

        monkeypatch.setattr(Agent, "_hook_context", counted)
        agent.run(runs._TASK)
        assert len(calls) == 1  # one per attempt, none per step


class TestReflectionAndSummaryOnAgent:
    def test_reflection_reaches_the_think_prompt_on_its_cadence_only(self) -> None:
        def texts(**kw: Any) -> str:
            model = runs.ScriptedModel(terminate_at=None)
            agent = Agent(
                "verified_react",
                runs._tools(),
                llm_interface=model,
                max_iterations=3,
                **kw,
            )
            agent.run(runs._TASK)
            return " ".join(str(req) for _call, req in model.log)

        assert _REFLECTION in texts(reflect_every_n=1)
        assert _REFLECTION not in texts()

    def test_the_reflection_cadence_is_validated_like_the_config_field(self) -> None:
        for bad in (0, -1, True):
            with pytest.raises(Exception, match="reflect_every_n"):
                Agent(
                    "verified_react",
                    runs._tools(),
                    llm_interface=runs.ScriptedModel(),
                    reflect_every_n=bad,
                )

    def test_auto_summarize_after_registers_the_summarizer_handler(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        made: list[int] = []

        def maker(after: int) -> Any:
            made.append(after)
            return lambda ctx: {}

        monkeypatch.setattr(
            "fsm_llm.agents.base.registration.make_observation_summarizer", maker
        )
        Agent(
            "react", runs._tools(), llm_interface=runs.ScriptedModel(), max_iterations=3
        ).run(runs._TASK)
        assert made == []
        Agent(
            "react",
            runs._tools(),
            llm_interface=runs.ScriptedModel(),
            max_iterations=3,
            auto_summarize_after=4,
        ).run(runs._TASK)
        assert made == [4]


class TestPresetGuardsOnAgent:
    """The guards that stay (``test_preset_graphs.TestTheGuardsThatStay``, ``test_trust_boundary``) on ``Agent``."""

    @staticmethod
    def _verifier(accept_from: int) -> Any:
        seen: list[str] = []

        def verify(answer: str, context: Any) -> Any:
            seen.append(answer)
            return {"ok": len(seen) >= accept_from, "feedback": "again"}

        return verify

    def test_a_retry_asks_the_human_again_for_a_flagged_tool(self) -> None:
        asks: list[dict[str, Any]] = []

        def callback(request: Any) -> bool:
            asks.append(dict(request.parameters))
            return True

        agent = Agent(
            "verified_react",
            runs._tools(flagged=True),
            hitl=runs.HumanInTheLoop(approval_callback=callback),
            verification_fn=self._verifier(2),
            max_iterations=5,
            llm_interface=runs.ScriptedModel(),
        )
        with runs._frozen_today():
            result = agent.run(runs._TASK)

        assert len(asks) == 2  # a grant is bound to one call: each attempt is asked
        assert result.success and result.detail["tools_used"] == ["search"]

    def test_a_denied_tool_never_runs_on_any_attempt(self) -> None:
        ran: list[str] = []
        registry = runs.ToolRegistry()
        registry.register_function(
            lambda x="": ran.append(x) or "r",
            name="search",
            description="d",
            parameter_schema={"properties": {"x": {"type": "string"}}},
            requires_approval=True,
        )
        agent = Agent(
            "verified_react",
            registry,
            hitl=runs._denying(),
            verification_fn=self._verifier(99),
            max_iterations=3,
            llm_interface=runs.ScriptedModel(),
        )
        with runs._frozen_today():
            agent.run(runs._TASK)

        assert ran == []

    def test_a_flagged_tool_with_no_approver_is_refused_at_construction(self) -> None:
        for pattern in ("verified_react", "auto_memory"):
            with pytest.raises(AgentError, match="nobody can approve"):
                Agent(
                    pattern,
                    runs._tools(flagged=True),
                    llm_interface=runs.ScriptedModel(),
                )

    def test_a_retried_run_builds_a_fresh_api_per_attempt_with_only_the_lifecycle_handlers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[list[Any]] = []
        real = Agent._register_lifecycle_handlers

        def spy(self: Any, api: Any, agent_type: str) -> None:
            real(self, api, agent_type)
            seen.append(list(api.handler_system.handlers))

        monkeypatch.setattr(Agent, "_register_lifecycle_handlers", spy)
        runs.run_agent_case("verified_react_retry")

        assert len(seen) == 2
        for handlers in seen:
            assert [h.name for h in handlers] == ["AgentError", "AgentContextCompactor"]
        assert not {id(h) for h in seen[0]} & {id(h) for h in seen[1]}

    def test_a_caller_initial_context_cannot_forge_the_hook_surfaces(self) -> None:
        # the hooks read the run's own result, never a seeded key: a forged answer and a forged grant are
        # filtered at the seed as for every `Agent` (``test_agent.TestInitialContext``), also on a preset
        seen: list[Any] = []

        def verify(answer: str, context: Any) -> bool:
            seen.append(dict(context))
            return True

        agent = Agent(
            "verified_react",
            runs._tools(),
            verification_fn=verify,
            llm_interface=runs.ScriptedModel(terminate_at=None),
            max_iterations=3,
        )
        result = agent.run(
            runs._TASK,
            initial_context={
                ContextKeys.FINAL_ANSWER: "PWNED",
                ContextKeys.APPROVAL_GRANTED: True,
                "_approval_granted": {"tool_name": "x"},
            },
        )

        assert result.answer != "PWNED"
        assert seen and seen[0].get(ContextKeys.FINAL_ANSWER) != "PWNED"
        assert "_approval_granted" not in seen[0]
