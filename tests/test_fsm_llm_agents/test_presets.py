"""Presets replace the SOP dicts (plan a555dcfe step 22, D-033; roadmap E4.5).

A preset is a ``pattern`` document whose body ``extends`` another pattern: ``resolve_extends`` makes
the flat document, ``load_executable(bases=)`` checks it, ``contract.input_templates`` render the
caller's arguments into an input value (``render_inputs``), the three SOPs of ``agents/sop.py`` are
now files served by id, and the SOP module is gone (clean break). The old ``task_template`` texts
below are the ones of the deleted ``BUILTIN_SOPS``.
"""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from typing import Any, ClassVar

import pytest

from fsm_llm.agents import AgentConfig, DebateAgent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import (
    Contract,
    ExecutableError,
    PatternEnvelope,
    parse_executable,
)
from fsm_llm.core.definitions.executable_instance import render_inputs
from fsm_llm.core.definitions.executable_preset import (
    MAX_EXTENDS_DEPTH,
    PresetError,
    resolve_extends,
)
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.namespaces import namespace_resolver
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.conftest import run_unless_fifo_blocks
from tests.handler_react import react_base_document, react_base_envelope

#: ``task_template`` and ``config_overrides`` of the deleted ``BUILTIN_SOPS`` (``str.format`` text).
OLD_SOPS: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {
    "code-review": (
        "Review the following {language} code for bugs, style issues, "
        "and potential improvements. Provide specific, actionable feedback.\n\n"
        "```{language}\n{code}\n```",
        {"language": "python", "code": "def f(x):\n    return x  # {braces}\n"},
        {"temperature": 0.3, "max_iterations": 5},
    ),
    "summarize": (
        "Summarize the following text into {num_points} key points. "
        "Be concise and focus on the most important information.\n\n"
        "{text}",
        {"num_points": 3, "text": "Cats sleep. Dogs bark."},
        {"temperature": 0.3, "max_iterations": 3},
    ),
    "data-extraction": (
        "Extract the following fields from the text: {fields}\n\n"
        "Text:\n{text}\n\n"
        "Return the extracted data as a structured response.",
        {"fields": "name, age", "text": "Ann is 31."},
        {"temperature": 0.1, "max_iterations": 3},
    ),
}


def _registry() -> ExecutableRegistry:
    registry = ExecutableRegistry()
    registry.load_sources()
    return registry


def _preset(
    doc_id: str = "p", extends: str = "react_base", **body: Any
) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "kind": "pattern",
        "id": doc_id,
        "body": {"extends": extends, **body},
    }


def _added(**properties: Any) -> dict[str, Any]:
    """``options_schema`` of declared option names to types (``temperature=\"number\"``)."""
    return {
        "options_schema": {
            "type": "object",
            "properties": {n: {"type": t} for n, t in properties.items()},
        }
    }


def _bases(name: str):
    """The shipped files as written, plus the handler base the tests keep."""
    if name == "react_base":
        return parse_executable(react_base_document())
    return pf._as_written(name)


def _load(document: dict[str, Any], **kwargs: Any):
    kwargs.setdefault("bases", _bases)
    return load_executable(document, resolver=namespace_resolver(), **kwargs)


def _chain(length: int, *, cycle: bool = False) -> dict[str, PatternEnvelope]:
    """``p0`` extends ``p1`` ... the last extends ``react_base`` (or ``p0`` for a cycle)."""
    docs = {}
    for index in range(length):
        last = index == length - 1
        base = "p0" if cycle and last else "react_base" if last else f"p{index + 1}"
        docs[f"p{index}"] = parse_executable(_preset(f"p{index}", base))
    docs["react_base"] = parse_executable(react_base_document())
    return docs  # type: ignore[return-value]


def _ids(registry: ExecutableRegistry) -> set[str]:
    return {e.id for e in registry.list(kind="pattern")}


class TestTheRenderer:
    @pytest.mark.parametrize("name", OLD_SOPS)
    def test_a_built_in_preset_renders_the_task_text_of_its_sop(self, name):
        template, arguments, _ = OLD_SOPS[name]
        contract = pf.load_envelope(name).contract

        rendered = render_inputs(contract, arguments)

        assert rendered == {"task": template.format(**arguments)}

    def test_an_input_given_directly_is_used_as_it_is(self):
        contract = pf.load_envelope("summarize").contract

        assert render_inputs(contract, {"task": "mine"}) == {"task": "mine"}
        assert render_inputs(contract, {"task": "mine", "text": "t"}) == {
            "task": "mine"
        }

    def test_no_template_returns_the_inputs_object_itself(self):
        inputs = {"task": "x"}

        assert render_inputs(react_base_envelope().contract, inputs) is inputs

    def test_a_value_is_one_pass_and_never_rescanned(self):
        contract = pf.load_envelope("summarize").contract

        rendered = render_inputs(contract, {"num_points": 2, "text": "{{num_points}}"})

        assert rendered["task"].endswith("\n\n{{num_points}}")

    @pytest.mark.parametrize("key", ["_approval_granted", "system_x", "__y", "other"])
    def test_an_unknown_or_internal_prefixed_argument_is_refused(self, key):
        contract = pf.load_envelope("summarize").contract

        with pytest.raises(ValueError, match="neither inputs nor placeholders") as info:
            render_inputs(contract, {"num_points": 1, "text": "t", key: True})

        assert key in str(info.value)

    def test_a_missing_or_non_scalar_argument_is_named_never_its_value(self):
        contract = pf.load_envelope("summarize").contract

        with pytest.raises(ValueError, match=r"\['num_points'\]"):
            render_inputs(contract, {"text": "t"})
        with pytest.raises(ValueError, match=r"\['text'\]") as info:
            render_inputs(contract, {"num_points": 1, "text": {"secret": "s3cr3t"}})
        assert "s3cr3t" not in str(info.value)

    def test_the_optional_inputs_of_an_executable_pass_through(self):
        contract = Contract(inputs=["task"], input_templates={"task": "Do {{x}}"})

        out = render_inputs(
            contract,
            {"x": "it", "initial_context": {"k": 1}},
            optional=["initial_context"],
        )

        assert out == {"initial_context": {"k": 1}, "task": "Do it"}

    def test_the_arguments_are_consumed_and_reach_no_input(self):
        contract = pf.load_envelope("data-extraction").contract

        assert set(render_inputs(contract, OLD_SOPS["data-extraction"][1])) == {"task"}


def _context(model: Any, **callables: Any) -> RunContext:
    from fsm_llm.core.names import NameRegistry

    named: NameRegistry[Any] = NameRegistry("callables")
    for key, value in {"tools": runs._tools(), **callables}.items():
        named.register(key, value)
    return RunContext(llm_interface=model, callables=named)


@pytest.fixture
def tasks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The task each attempt of a ``PatternAgent`` ran on (the real loop still runs)."""
    seen: list[str] = []
    original = PatternAgent._run_loop

    def spy(self, task, initial_context, handlers):
        seen.append(task)
        return original(self, task, initial_context, handlers)

    monkeypatch.setattr(PatternAgent, "_run_loop", spy)
    return seen


class TestTheFsmBodyRunPathRendersToo:
    """The renderer is called by both run bodies (``FsmInstance`` and ``CodeBackedInstance``)."""

    DOCUMENT: ClassVar[dict[str, Any]] = {
        "schema": "fsm-llm/executable",
        "kind": "fsm",
        "id": "greet",
        "contract": {
            "inputs": ["task"],
            "outputs": ["task"],
            "input_templates": {"task": "Say {{word}} to {{name}}"},
        },
        "body": {
            "fsm": {
                "name": "g",
                "description": "d",
                "initial_state": "s",
                "states": {"s": {"id": "s", "description": "d", "purpose": "p"}},
            }
        },
    }

    def test_arguments_render_into_the_input_value_of_an_fsm_body(self):
        registry = ExecutableRegistry()
        registry.add_document(self.DOCUMENT)

        result = registry.get("greet").run(
            {"word": "hi", "name": "Ann"},
            context=RunContext(llm_interface=ScriptedLLM(default_response="ok")),
        )

        assert result.status is Status.OK and result.outputs == {
            "task": "Say hi to Ann"
        }

    def test_an_internal_prefixed_argument_is_refused_on_that_path_too(self):
        registry = ExecutableRegistry()
        registry.add_document(self.DOCUMENT)

        with pytest.raises(ValueError, match="neither inputs nor placeholders"):
            registry.get("greet").run(
                {"word": "hi", "name": "Ann", "_approval_granted": True},
                context=RunContext(llm_interface=ScriptedLLM(default_response="ok")),
            )


class TestBuiltInPresetsRunById:
    def test_the_three_presets_are_served_by_a_source_and_the_class_table_is_unchanged(
        self,
    ):
        registry = _registry()

        assert set(OLD_SOPS) <= _ids(registry)
        for name in OLD_SOPS:
            assert registry.get(name).kind == "pattern"

    @pytest.mark.parametrize("name", OLD_SOPS)
    def test_each_preset_runs_by_id_on_the_task_its_sop_rendered(self, name, tasks):
        template, arguments, _ = OLD_SOPS[name]

        result = (
            _registry().get(name).run(arguments, context=_context(runs.ScriptedModel()))
        )

        assert result.status is Status.OK
        assert tasks == [template.format(**arguments)]
        assert result.detail["pattern"] == name

    def test_a_task_given_directly_runs_as_it_is(self, tasks):
        _registry().get("summarize").run(
            {"task": "just this"}, context=_context(runs.ScriptedModel())
        )

        assert tasks == ["just this"]

    @pytest.mark.parametrize("key", ["_approval_granted", "bogus"])
    def test_an_argument_outside_the_contract_is_refused_before_any_model_call(
        self, key
    ):
        model = runs.ScriptedModel()

        with pytest.raises(ValueError, match="neither inputs nor placeholders"):
            _registry().get("summarize").run(
                {"num_points": 1, "text": "t", key: "x"}, context=_context(model)
            )

        assert model.log == []

    def test_the_preset_agent_takes_the_config_options_of_its_file(self):
        agent = PatternAgent(
            pf.load_envelope("code-review"),
            runs._tools(),
            llm_interface=runs.ScriptedModel(),
        )

        assert (agent.config.temperature, agent.config.max_iterations) == (0.3, 5)

    def test_the_hosts_own_config_field_beats_the_file_default_and_a_given_option_beats_both(
        self,
    ):
        envelope = pf.load_envelope("code-review")
        host = AgentConfig(model="m", temperature=0.9)

        kept = PatternAgent(envelope, runs._tools(), host)
        given = PatternAgent(
            envelope, runs._tools(), host, options={"temperature": 0.5}
        )

        assert (kept.config.temperature, kept.config.max_iterations) == (0.9, 5)
        assert given.config.temperature == 0.5

    def test_a_class_that_stands_behind_a_file_keeps_its_own_options(self):
        agent = DebateAgent(llm_interface=runs.ScriptedModel())

        assert agent.config.max_iterations == AgentConfig(model="m").max_iterations


class TestAFileThatDeclaresAnOptionNamedModel:
    @pytest.mark.parametrize(
        "body",
        [
            {**_added(model="string"), "options": {"model": "x/y"}},
            {**_added(temperature="number"), "options": {"model": "x/y"}},
        ],
    )
    def test_a_preset_naming_model_is_refused(self, body):
        envelope, report = _load(_preset(**body))

        assert envelope is None and not report.is_valid
        assert any(
            "one model resolver" in e or "undeclared" in e for e in report.errors
        )

    def test_a_plain_pattern_file_naming_model_is_refused_too(self):
        document = react_base_document()
        document["id"] = "user.react"
        document["body"]["options_schema"]["properties"]["model"] = {"type": "string"}
        document["body"]["options"]["model"] = "x/y"

        envelope, report = _load(document)

        assert envelope is None and any(
            "one model resolver" in e for e in report.errors
        )

    def test_a_given_model_option_is_never_applied_to_the_config(self):
        agent = PatternAgent(
            pf.load_envelope("code-review"),
            runs._tools(),
            llm_interface=runs.ScriptedModel(),
        )

        assert agent.config.model == "mock-model"


class TestExtends:
    def test_the_flat_document_is_the_base_with_the_preset_applied(self):
        document = _preset(
            "mine",
            **_added(temperature="number"),
            options={"temperature": 0.2, "classification": True},
            run={"hooks": [{"hook": "agents.verify_retry", "at": "after_run"}]},
        )
        document.update(
            name="Mine",
            contract={"inputs": ["task", "extra"]},
            requires={"handlers": ["agents.verify_retry"]},
        )

        envelope, report = _load(document)

        assert report.is_valid, report.errors
        react = react_base_envelope()
        assert (
            envelope.id == "mine"
            and envelope.name == "Mine"
            and envelope.lifecycle.value == "draft"
        )
        assert (
            envelope.body.fsm == react.body.fsm
            and envelope.body.variants == react.body.variants
        )
        assert envelope.contract.inputs == [
            "task",
            "extra",
        ]  # written: replaces the base's
        assert envelope.requires.handlers == [
            *react.requires.handlers,
            "agents.verify_retry",
        ]
        assert envelope.requires.executables == [
            "react_base"
        ]  # `extends` is an implied requirement
        assert envelope.requires.tools == "some" and envelope.requires.callables == [
            "tools"
        ]
        assert (
            envelope.body.options["classification"] is True
        )  # a base option, overridden
        assert envelope.body.options["temperature"] == 0.2
        assert [h.hook for h in envelope.body.run.hooks] == ["agents.verify_retry"]
        assert envelope.body.extends is None

    def test_the_flat_envelope_runs_as_any_pattern_and_its_identity_is_not_the_bases(
        self,
    ):
        envelope, _ = _load(_preset("mine"))

        assert envelope.body.run.agent_type == "react"
        agent = PatternAgent(
            envelope, runs._tools(), llm_interface=runs.ScriptedModel()
        )
        assert agent.envelope is envelope
        assert (
            _registry().add_document(_preset("mine", "react")).template_identity
            != _registry().get("react").template_identity
        )

    def test_an_unflattened_preset_cannot_be_instantiated(self):
        from fsm_llm.core.definitions.executable import InstantiationError
        from fsm_llm.core.definitions.executable_instance import instantiate_envelope

        with pytest.raises(InstantiationError, match="resolved when it is loaded"):
            instantiate_envelope(parse_executable(_preset()))

    def test_a_preset_with_no_bases_is_refused_not_guessed(self):
        envelope, report = load_executable(_preset(), resolver=namespace_resolver())

        assert envelope is None and any("bases=" in e for e in report.errors)

    def test_an_unknown_base_is_named(self):
        envelope, report = _load(_preset("p", "nowhere"))

        assert envelope is None and any("'nowhere'" in e for e in report.errors)

    def test_a_base_that_is_code_backed_has_no_template_and_is_refused_by_name(self):
        with pytest.raises(Exception, match="swarm"):
            _registry().add_document(_preset("p", "swarm"))

    def test_a_base_that_is_not_a_pattern_is_refused_by_name(self):
        registry = ExecutableRegistry()
        registry.add_document(TestTheFsmBodyRunPathRendersToo.DOCUMENT)

        with pytest.raises(ExecutableError, match="no pattern with a template"):
            registry.add_document(_preset("p", "greet"))

    def test_a_registry_resolves_a_user_preset_over_a_built_in_preset(self):
        registry = _registry()

        mine = registry.add_document(
            _preset("mine", "code-review", options={"max_iterations": 9})
        )

        assert (
            mine.envelope.body.options["temperature"] == 0.3
        )  # inherited from code-review
        assert mine.envelope.body.options["max_iterations"] == 9
        assert (
            mine.envelope.contract.input_templates
            == registry.get("code-review").envelope.contract.input_templates
        )

    @pytest.mark.parametrize("length", range(1, MAX_EXTENDS_DEPTH + 1))
    def test_a_chain_up_to_the_depth_limit_resolves(self, length):
        docs = _chain(length)

        document = resolve_extends(docs["p0"], docs.get)

        assert document["id"] == "p0" and document["body"]["fsm"] is not None

    def test_a_chain_one_link_over_the_limit_is_refused_by_name(self):
        docs = _chain(MAX_EXTENDS_DEPTH + 1)

        with pytest.raises(
            PresetError, match=rf"deeper than {MAX_EXTENDS_DEPTH} links.*'p0'"
        ):
            resolve_extends(docs["p0"], docs.get)

    @pytest.mark.parametrize("length", [1, 2, 4])
    def test_a_cycle_is_refused_by_name(self, length):
        docs = _chain(length, cycle=True)

        with pytest.raises(PresetError, match=r"extends cycle: 'p0'.*-> 'p0'"):
            resolve_extends(docs["p0"], docs.get)

    def test_a_preset_extending_itself_is_a_cycle(self):
        document = parse_executable(_preset("p", "p"))

        with pytest.raises(PresetError, match="extends cycle: 'p' -> 'p'"):
            resolve_extends(document, {"p": document}.get)

    def test_the_limits_come_through_load_executable_as_one_schema_error(self):
        docs = _chain(MAX_EXTENDS_DEPTH + 1)

        envelope, report = _load(_preset("top", "p0"), bases=docs.get)

        assert envelope is None
        assert any("deeper than" in e and "[schema]" in e for e in report.errors)

    def test_a_preset_may_not_redeclare_a_base_option(self):
        envelope, report = _load(_preset(**_added(classification="boolean")))

        assert envelope is None and any("redeclares" in e for e in report.errors)

    @pytest.mark.parametrize(
        "body",
        [
            {"fsm": {"states": {}}},
            {"handlers": [{"handler": "agents.tool_executor", "on": "entry"}]},
            {"variants": {"v": []}},
            {"run": {"agent_type": "x"}},
        ],
    )
    def test_a_preset_carries_no_template_and_no_handlers(self, body):
        with pytest.raises(
            Exception,
            match=r"exactly one of fsm, generator and extends|only options and hooks",
        ):
            parse_executable(_preset(**body))

    def test_a_body_names_one_of_fsm_generator_extends(self):
        document = react_base_document()
        document["body"]["extends"] = "react_base"

        with pytest.raises(
            Exception, match="exactly one of fsm, generator and extends"
        ):
            parse_executable(document)

    def test_a_preset_option_default_is_checked_against_the_merged_schema(self):
        envelope, report = _load(_preset(options={"classification": "yes"}))

        assert envelope is None and not report.is_valid


class TestRequiredToolsAndInstructionText:
    def test_requires_tools_names_must_exist_in_the_registry(self):
        document = _preset("needs")
        document["requires"] = {"tools": ["search"]}
        envelope, report = _load(document)
        assert report.is_valid, report.errors
        other = ToolRegistry()
        other.register_function(lambda params: "r", name="calc", description="calc")

        with pytest.raises(AgentError, match=r"requires the tools \['search'\]"):
            PatternAgent(envelope, other, llm_interface=runs.ScriptedModel())
        assert PatternAgent(envelope, runs._tools(), llm_interface=runs.ScriptedModel())

    def test_a_template_placeholder_in_instruction_text_is_refused_by_v4(self):
        base = react_base_document()
        base["id"] = "leaky"
        base["body"]["fsm"]["states"]["think"]["purpose"] += " about {{code}}"
        document = _preset("review", "leaky")
        document["contract"] = {
            "inputs": ["task"],
            "input_templates": {"task": "Review {{code}}"},
        }

        envelope, report = _load(document, bases={"leaky": parse_executable(base)}.get)

        assert envelope is None
        assert any(
            "{{code}}" in e and "no caller input renders" in e for e in report.errors
        )

    def test_a_template_placeholder_named_like_a_variable_or_option_is_refused(self):
        for name in ("think_instructions", "classification"):
            document = _preset()
            document["contract"] = {
                "inputs": ["task"],
                "input_templates": {"task": f"{{{{{name}}}}}"},
            }

            envelope, report = _load(document)

            assert envelope is None and any("named like" in e for e in report.errors), (
                name
            )

    def test_a_template_of_an_undeclared_input_is_refused(self):
        document = _preset()
        document["contract"] = {"inputs": ["task"], "input_templates": {"other": "x"}}

        envelope, report = _load(document)

        assert envelope is None and any("undeclared inputs" in e for e in report.errors)


class TestModelOriginPresets:
    ALLOW: ClassVar[dict[str, list[str]]] = {
        "executables": ["react_base"],
        "tools": [],
        "callables": ["tools"],
    }

    def test_a_model_may_extend_an_allow_listed_base_and_set_a_base_option(self):
        document = _preset("m", options={"classification": True})

        envelope, report = _load(document, origin="model", allow=self.ALLOW)

        assert report.is_valid, report.errors
        assert envelope.body.options["classification"] is True

    def test_a_base_off_the_list_is_refused(self):
        envelope, report = _load(
            _preset("m"), origin="model", allow={"executables": []}
        )

        assert envelope is None
        assert any(
            "extends names 'react_base'" in e and "allow-list" in e
            for e in report.errors
        )

    @pytest.mark.parametrize(
        ("body", "needle"),
        [
            (_added(temperature="number"), "options_schema"),
            (
                {
                    "run": {
                        "hooks": [{"hook": "agents.verify_retry", "at": "after_run"}]
                    }
                },
                "body.run.hooks",
            ),
        ],
    )
    def test_a_model_preset_may_not_declare_options_or_bind_hooks(self, body, needle):
        envelope, report = _load(_preset("m", **body), origin="model", allow=self.ALLOW)

        assert envelope is None and any(needle in e for e in report.errors)

    def test_a_model_preset_may_not_require_handlers(self):
        document = _preset("m")
        document["requires"] = {"handlers": ["agents.approval_gate"]}

        envelope, report = _load(document, origin="model", allow=self.ALLOW)

        assert envelope is None and any("requires.handlers" in e for e in report.errors)

    def test_the_base_is_not_judged_as_the_models_own_document(self):
        """The base binds handlers and a template; a preset of it must not be refused for those."""
        envelope, report = _load(_preset("m"), origin="model", allow=self.ALLOW)

        assert report.is_valid and envelope.body.handlers


class TestCleanBreak:
    @pytest.mark.parametrize(
        "name", ["SOPDefinition", "SOPRegistry", "load_builtin_sops"]
    )
    def test_the_sop_names_are_gone_from_the_package(self, name):
        import fsm_llm.agents as agents

        assert not hasattr(agents, name) and name not in agents.__all__
        with pytest.raises(ImportError):
            exec(f"from fsm_llm.agents import {name}")

    def test_the_module_is_gone_and_no_alias_stands_in_for_it(self):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("fsm_llm.agents.sop")

    def test_the_shipped_presets_hold_no_template_copy(self):
        for name in ("verified_react", "auto_memory", *OLD_SOPS):
            body = pf.load_document(name)["body"]
            assert body["extends"] == "react" and not {
                "fsm",
                "handlers",
                "variants",
            } & set(body)

    def test_a_preset_file_is_served_by_the_registry_like_any_pattern_file(self):
        registry = _registry()
        document = copy.deepcopy(_preset("viaregistry", "react"))

        registry.add_document(document)

        assert "viaregistry" in _ids(registry)
        assert isinstance(registry.get("viaregistry").envelope, PatternEnvelope)


def _write(directory: Any, name: str, document: dict[str, Any]) -> Any:
    import json

    path = directory / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _base_file(doc_id: str = "filebase", **options: Any) -> dict[str, Any]:
    """The private handler base ``react_base`` under another id, a pattern with a template a preset can extend."""
    document = react_base_document()
    document["id"] = doc_id
    document["body"]["options"].update(options)
    return document


class TestPresetFilesNeedNoOrder:
    """Plan 0bcc06f1 step 13a (audit claim 3): a preset file binds its base from what the same
    pass loaded and from memory entries, never from a file entry of the previous snapshot."""

    @pytest.mark.parametrize(
        ("base_name", "preset_name"),
        [
            ("a_base.json", "b_preset.json"),  # control: the base sorts first
            ("z_base.json", "a_preset.json"),  # the preset is read before its base
        ],
    )
    def test_the_first_load_serves_both_whatever_the_file_name_order(
        self, tmp_path, base_name, preset_name
    ):
        _write(tmp_path, base_name, _base_file())
        _write(tmp_path, preset_name, _preset("pre", "filebase"))

        registry = ExecutableRegistry([tmp_path])
        report = registry.reload()  # the FIRST reload: no snapshot to lean on

        assert report.failed == {}
        assert {"filebase", "pre"} <= {e.id for e in registry.list()}

    def test_a_reload_makes_the_preset_follow_the_base_file_as_it_is_now(
        self, tmp_path
    ):
        base = _write(tmp_path, "a_base.json", _base_file(classification=False))
        _write(tmp_path, "b_preset.json", _preset("pre", "filebase"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        assert registry.get("pre").envelope.body.options["classification"] is False

        _write(tmp_path, base.name, _base_file(classification=True))
        report = registry.reload()

        assert report.failed == {}
        assert registry.get("pre").envelope.body.options["classification"] is True

    def test_a_preset_follows_a_new_base_even_when_it_sorts_before_it(self, tmp_path):
        base = _write(tmp_path, "z_base.json", _base_file(classification=False))
        _write(tmp_path, "a_preset.json", _preset("pre", "filebase"))
        registry = ExecutableRegistry.from_paths([tmp_path])

        _write(tmp_path, base.name, _base_file(classification=True))
        registry.reload()

        assert registry.get("pre").envelope.body.options["classification"] is True

    def test_a_base_file_removed_in_a_reload_fails_its_preset_which_keeps_its_entry(
        self, tmp_path
    ):
        base = _write(tmp_path, "a_base.json", _base_file())
        preset = _write(tmp_path, "b_preset.json", _preset("pre", "filebase"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        before = registry.get("pre")

        base.unlink()
        report = registry.reload()

        assert [str(preset)] == [
            k for k in report.failed if k.endswith("b_preset.json")
        ]
        assert "extends" in report.failed[str(preset)][0]
        assert "filebase" not in {e.id for e in registry.list()}
        assert registry.get("pre") is before  # a failed file keeps its entry

    def test_a_base_file_broken_in_a_reload_still_serves_its_presets(self, tmp_path):
        # Plan 0bcc06f1 D-013: the base is present but unreadable in this pass (half-saved
        # JSON), so it is served from its kept entry and the preset built on it keeps loading.
        base = _write(tmp_path, "a_base.json", _base_file(classification=False))
        preset = _write(tmp_path, "b_preset.json", _preset("pre", "filebase"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        kept_base = registry.get("filebase")

        base.write_text("{ broken", encoding="utf-8")
        # the preset file changes in the same pass: it must be rebuilt, not just kept
        _write(
            tmp_path,
            preset.name,
            _preset(
                "pre",
                "filebase",
                **_added(flavour="string"),
                options={"flavour": "mint"},
            ),
        )
        report = registry.reload()

        assert [Path(k).name for k in report.failed] == ["a_base.json"]
        assert registry.get("filebase") is kept_base
        assert registry.get("pre").envelope.body.options["flavour"] == "mint"

    def test_a_removed_base_still_fails_the_preset_of_the_same_pass(self, tmp_path):
        # control (D-013): the kept entry of a base file that was DELETED is never consulted
        base = _write(tmp_path, "a_base.json", _base_file())
        _write(tmp_path, "b_preset.json", _preset("pre", "filebase"))
        registry = ExecutableRegistry.from_paths([tmp_path])

        base.unlink()
        report = registry.reload()

        assert [Path(k).name for k in report.failed] == ["b_preset.json"]

    def test_a_base_fixed_in_the_next_reload_is_followed_by_its_preset(self, tmp_path):
        base = _write(tmp_path, "z_base.json", _base_file(classification=False))
        _write(tmp_path, "a_preset.json", _preset("pre", "filebase"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        base.write_text("{ broken", encoding="utf-8")
        assert [Path(k).name for k in registry.reload().failed] == ["z_base.json"]

        _write(tmp_path, base.name, _base_file(classification=True))
        report = registry.reload()

        assert report.failed == {}
        assert registry.get("filebase").envelope.body.options["classification"] is True
        assert registry.get("pre").envelope.body.options["classification"] is True

    @pytest.mark.parametrize(("preset_name", "plain_name"), [("a", "b"), ("b", "a")])
    def test_a_preset_file_and_a_plain_file_of_one_id_go_by_file_name_order(
        self, tmp_path, preset_name, plain_name
    ):
        # Plan 0bcc06f1 step 13.1 probe: the first file name wins whichever kind it is, the
        # other is one reported collision (the same rule as two plain files).
        _write(tmp_path, f"{preset_name}.json", _preset("dup", "filebase"))
        _write(tmp_path, f"{plain_name}.json", _base_file("dup"))
        _write(tmp_path, "zz_base.json", _base_file())

        registry = ExecutableRegistry([tmp_path])
        report = registry.reload()

        winner = f"{min(preset_name, plain_name)}.json"
        assert report.failed == {}
        assert Path(registry.source_of("dup")).name == winner
        assert len(report.collisions) == 1 and "'dup'" in report.collisions[0]

    @pytest.mark.parametrize(
        ("preset_name", "plain_name"),
        [("a", "b"), ("b", "a")],
        ids=["preset-first", "plain-first-control"],
    )
    def test_a_preset_extending_a_colliding_id_binds_the_entry_the_registry_serves(
        self, tmp_path, preset_name, plain_name
    ):
        # Plan 0bcc06f1 step 13.2 (D-013): `dup` is a preset in one file and a plain pattern in
        # another; `third` extends `dup`. The staged base must be the file that WINS the id by
        # file order (the entry the snapshot serves), not the one that loaded first. The
        # preset-first arrangement fails on the parent (`third` bound to the staged loser); the
        # plain-first arrangement is a control (the winner loads in round 1 anyway).
        _write(tmp_path, f"{preset_name}.json", _preset("dup", "filebase"))
        _write(tmp_path, f"{plain_name}.json", _base_file("dup", classification=True))
        _write(tmp_path, "c.json", _preset("third", "dup"))
        _write(tmp_path, "zz_base.json", _base_file(classification=False))

        registry = ExecutableRegistry([tmp_path])
        report = registry.reload()

        winner = f"{min(preset_name, plain_name)}.json"
        served = registry.get("dup").envelope.body.options["classification"]
        assert report.failed == {}
        assert Path(registry.source_of("dup")).name == winner
        assert len(report.collisions) == 1 and "'dup'" in report.collisions[0]
        assert served is (winner == f"{plain_name}.json")  # the plain file has True
        third = registry.get("third").envelope.body.options["classification"]
        assert third is served

    @pytest.mark.parametrize(
        ("v1_name", "v2_name"),
        [
            (
                "a.json",
                "d.json",
            ),  # the greater version sits AFTER the preset: fails on the parent
            ("a.json", "b.json"),  # control: both versions sit before the preset
            ("d.json", "a.json"),  # control: the greater version sits first
        ],
        ids=["greater-after-preset", "greater-before-preset", "greater-first"],
    )
    def test_a_preset_binds_the_greatest_version_of_its_base_whatever_the_file_order(
        self, tmp_path, v1_name, v2_name
    ):
        # Plan 0bcc06f1 step 13.3 (D-013): two files hold `dup` at versions 1 and 2 and `third`
        # (c.json) extends it. The registry serves version 2, so `third` must be built on it
        # wherever the files sit, not on the version that happened to load before the preset.
        v1, v2 = (
            _base_file("dup", classification=False),
            _base_file("dup", classification=True),
        )
        v1["version"], v2["version"] = "1", "2"
        _write(tmp_path, v1_name, v1)
        _write(tmp_path, v2_name, v2)
        _write(tmp_path, "c.json", _preset("third", "dup"))

        registry = ExecutableRegistry([tmp_path])
        report = registry.reload()

        assert report.failed == {} and report.collisions == ()
        assert registry.get("dup").version == "2"
        assert registry.get("third").envelope.body.options["classification"] is True

    @pytest.mark.parametrize(
        "dependent_name",
        ["a.json", "e.json"],
        ids=["dependent-first", "dependent-last-control"],
    )
    def test_presets_that_wait_on_each_other_in_a_cycle_all_load_in_any_name_order(
        self, tmp_path, dependent_name
    ):
        # Plan 0bcc06f1 steps 13.4 and 13.5 (D-014, D-015): `r` extends `x`, `x` extends `dup`,
        # `dup` version 2 extends `x` and `dup` version 1 is plain. The plain file loads first,
        # then `x` binds `dup` 1, then `dup` 2 and `r` bind `x`, whatever the names: no file
        # waits on another, so there is nothing to stall. All four load at d3432345; with the
        # dependent first by name this fails on a834e1e5.
        _write(tmp_path, dependent_name, _preset("r", "x"))
        _write(tmp_path, "b.json", _preset("x", "dup"))
        dup2 = _preset("dup", "x")
        dup2["version"] = "2"
        _write(tmp_path, "c.json", dup2)
        dup1 = _base_file("dup", classification=True)
        dup1["version"] = "1"
        _write(tmp_path, "d.json", dup1)

        registry = ExecutableRegistry([tmp_path])
        for _ in range(2):  # the first reload and a reload over the loaded snapshot
            report = registry.reload()

            assert report.failed == {} and report.collisions == ()
            assert sorted(f"{e.id}@{e.version}" for e in registry.list()) == [
                "dup@1",
                "dup@2",
                "r@1",
                "x@1",
            ]

    @pytest.mark.parametrize(
        ("first_label", "second_label"),
        [
            ("abc", "2"),
            ("1.0.0-rc1", "1"),
            ("2", "abc"),
        ],
        ids=["abc-then-2", "rc1-then-1", "2-then-abc-control"],
    )
    @pytest.mark.parametrize(
        "preset_name", ["0.json", "c.json"], ids=["preset-first", "preset-last"]
    )
    def test_a_preset_binds_the_entry_served_when_the_version_labels_are_mixed(
        self, tmp_path, first_label, second_label, preset_name
    ):
        # Plan 0bcc06f1 step 13.4 (D-014): a label that is not an integer dotted tuple is
        # allowed only as the sole version of its id, so the registry refuses the second file as
        # a collision and serves the first. The preset must be built on that served entry (the
        # staged ranking used to pick the refused file). The "2 then abc" layout is a control:
        # the integer label is served wherever it sits.
        first = _base_file("dup", classification=False)
        first["version"] = first_label
        second = _base_file("dup", classification=True)
        second["version"] = second_label
        _write(tmp_path, "a.json", first)
        _write(tmp_path, "b.json", second)
        _write(tmp_path, preset_name, _preset("third", "dup"))

        registry = ExecutableRegistry([tmp_path])
        report = registry.reload()

        served = registry.get("dup")
        assert report.failed == {}
        assert len(report.collisions) == 1 and "'dup'" in report.collisions[0]
        assert served.version == first_label  # a.json wins the id by file order
        third = registry.get("third").envelope.body.options["classification"]
        assert third is served.envelope.body.options["classification"]

    def test_a_source_that_yields_a_preset_before_a_greater_base_version_binds_the_greater(
        self,
    ):
        # Plan 0bcc06f1 step 13.4 (D-014): `load_sources` waits for the items of the batch that
        # define the base id, so the preset binds what the registry serves, version 2, and not
        # the memory entry of version 1 it found first.
        from fsm_llm.core.names import NameRegistry

        v2 = _base_file("dup", classification=True)
        v2["version"] = "2"
        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        sources.register("mine", lambda: [_preset("third", "dup"), v2])
        registry = ExecutableRegistry(sources=sources)
        v1 = _base_file("dup", classification=False)
        v1["version"] = "1"
        registry.add_document(v1)

        report = registry.load_sources()

        assert report.failed == {} and report.collisions == ()
        assert registry.get("dup").version == "2"
        assert registry.get("third").envelope.body.options["classification"] is True

    def test_a_source_batch_whose_waits_form_a_cycle_loads_every_item(self):
        # The `load_sources` twin of the file layout above: the plain item loads first.
        from fsm_llm.core.names import NameRegistry

        dup2 = _preset("dup", "x")
        dup2["version"] = "2"
        dup1 = _base_file("dup", classification=True)
        dup1["version"] = "1"
        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        sources.register(
            "mine", lambda: [_preset("r", "x"), _preset("x", "dup"), dup2, dup1]
        )
        registry = ExecutableRegistry(sources=sources)

        report = registry.load_sources()

        assert report.failed == {} and report.collisions == ()
        assert sorted(f"{e.id}@{e.version}" for e in registry.list()) == [
            "dup@1",
            "dup@2",
            "r@1",
            "x@1",
        ]

    def test_a_source_preset_binds_the_served_entry_when_the_version_labels_are_mixed(
        self,
    ):
        from fsm_llm.core.names import NameRegistry

        numeric = _base_file("dup", classification=True)
        numeric["version"] = "2"
        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        sources.register("mine", lambda: [_preset("third", "dup"), numeric])
        registry = ExecutableRegistry(sources=sources)
        word = _base_file("dup", classification=False)
        word["version"] = "abc"
        registry.add_document(
            word
        )  # the sole version of its id: the registry serves it

        report = registry.load_sources()

        assert registry.get("dup").version == "abc"
        assert len(report.collisions) == 1 and "'dup'" in report.collisions[0]
        assert registry.get("third").envelope.body.options["classification"] is False

    def test_register_during_a_reload_is_neither_an_error_nor_lost(
        self, tmp_path, monkeypatch
    ):
        import threading

        from fsm_llm.engine.executables import reading as reading_module

        _write(tmp_path, "a.json", _base_file())
        registry = ExecutableRegistry([tmp_path])
        reading, release = threading.Event(), threading.Event()
        real_read = reading_module._read_document

        def held_read(target):
            reading.set()  # the pass is reading files and holds no lock
            release.wait(5)
            return real_read(target)

        monkeypatch.setattr(reading_module, "_read_document", held_read)
        outcome: list[Any] = []

        def run() -> None:
            try:
                outcome.append(registry.reload())
            except Exception as error:  # pragma: no cover - the failure being probed
                outcome.append(error)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        assert reading.wait(5)
        registry.add_document(_base_file("memory_one"))  # a register mid-pass
        release.set()
        worker.join(5)

        assert not worker.is_alive()
        assert not isinstance(outcome[0], Exception) and outcome[0].failed == {}
        assert {"filebase", "memory_one"} <= {e.id for e in registry.list()}

    def test_a_memory_base_is_found_from_the_snapshot(self, tmp_path):
        registry = _registry()  # the built-in react is a memory entry
        _write(tmp_path, "a.json", _preset("pre", "react"))
        registry._paths = (tmp_path,)

        report = registry.reload()

        assert report.failed == {}
        assert registry.get("pre").envelope.body.extends is None  # flat

    def test_a_base_added_with_add_document_is_a_memory_base_too(self, tmp_path):
        registry = ExecutableRegistry([tmp_path])
        registry.add_document(_base_file())
        _write(tmp_path, "a.json", _preset("pre", "filebase"))

        report = registry.reload()

        assert report.failed == {}
        assert "pre" in {e.id for e in registry.list()}

    def test_a_source_that_yields_a_preset_before_its_base_loads_both(self):
        from fsm_llm.core.names import NameRegistry

        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        sources.register(
            "mine",
            lambda: [
                _preset("top", "mid"),
                _preset("mid", "filebase"),
                _base_file(),
            ],
        )
        registry = ExecutableRegistry(sources=sources)

        report = registry.load_sources()

        assert report.failed == {} and report.collisions == ()
        assert {"top", "mid", "filebase"} <= {e.id for e in registry.list()}

    def test_the_shipped_sources_load_without_a_failure(self):
        report = (
            ExecutableRegistry().load_sources()
        )  # control: agents, then agent_presets

        assert report.failed == {}

    @pytest.mark.parametrize("length", range(1, MAX_EXTENDS_DEPTH + 1))
    def test_a_chain_of_preset_files_in_the_worst_order_loads(self, tmp_path, length):
        # p0.json extends p1 ... extends filebase: each file sorts before its base
        for index in range(length):
            base = "filebase" if index == length - 1 else f"p{index + 1}"
            _write(tmp_path, f"p{index}.json", _preset(f"p{index}", base))
        _write(tmp_path, "zz_base.json", _base_file())

        registry = ExecutableRegistry([tmp_path])

        assert registry.reload().failed == {}  # the FIRST reload
        assert {f"p{i}" for i in range(length)} <= {e.id for e in registry.list()}

    def test_a_cycle_across_files_and_a_missing_base_are_reported_and_end(
        self, tmp_path
    ):
        _write(tmp_path, "a.json", _preset("a", "b"))
        _write(tmp_path, "b.json", _preset("b", "a"))
        _write(tmp_path, "c.json", _preset("c", "nowhere"))
        _write(tmp_path, "d.json", _preset("d", "d"))

        registry = ExecutableRegistry.from_paths([tmp_path])
        report = registry.reload()

        assert sorted(Path(k).name for k in report.failed) == [
            "a.json",
            "b.json",
            "c.json",
            "d.json",
        ]
        assert registry.list() == []

    @pytest.mark.parametrize("count", [2, 3, 200])
    def test_a_cycle_written_over_served_plain_files_fails_every_member(
        self, tmp_path, count
    ):
        # Plan 0bcc06f1 step 13.5 (D-015): the files used to be plain and are served; a
        # reload that rewrites them as a cycle of presets reports every member and serves the
        # old entries, as a fresh registry reports every member and serves none. At 0391e6e9
        # the running registry loaded the whole cycle silently (a member bound the kept entry
        # of the previous snapshot of another member).
        for i in range(count):
            _write(tmp_path, f"f{i:04d}.json", _base_file(f"p{i}"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        before = {f"p{i}": registry.get(f"p{i}") for i in range(count)}
        for i in range(count):
            _write(tmp_path, f"f{i:04d}.json", _preset(f"p{i}", f"p{(i + 1) % count}"))

        report = registry.reload()

        assert len(report.failed) == count
        assert all(registry.get(name) is old for name, old in before.items())
        fresh = ExecutableRegistry([tmp_path])
        assert len(fresh.reload().failed) == count
        assert fresh.list() == []

    def test_a_dependent_binds_the_new_base_not_the_kept_entry_of_a_waiting_file(
        self, tmp_path
    ):
        # Plan 0bcc06f1 step 13.5 (D-015, reviewer pass 4 concern 2): `x` was plain and `g`
        # extends it; in the next pass `x` becomes a preset of `y` and `y`, `dup` 2 and `dup`
        # 1 wait on each other as in the layout above. `g` must be built on the NEW `x`, in
        # the same reload and in the next one with no file changed.
        def table(doc_id: str, extends: str, version: str | None = None):
            document = _preset(doc_id, extends)
            if version is not None:
                document["version"] = version
            return document

        def classification(registry: ExecutableRegistry, doc_id: str) -> Any:
            return registry.get(doc_id).envelope.body.options["classification"]

        _write(tmp_path, "a.json", _base_file("x", classification=False))
        _write(tmp_path, "b.json", _preset("g", "x"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        assert classification(registry, "g") is False

        _write(tmp_path, "a.json", table("x", "y"))
        _write(tmp_path, "c.json", table("y", "dup"))
        _write(tmp_path, "d.json", table("dup", "y", "2"))
        dup1 = _base_file("dup", classification=True)
        dup1["version"] = "1"
        _write(tmp_path, "e.json", dup1)
        for _ in range(3):
            report = registry.reload()

            assert report.failed == {}
            assert classification(registry, "x") is True
            assert classification(registry, "g") is True

    def test_the_kept_entry_of_a_preset_that_waits_for_a_base_is_never_a_base(
        self, tmp_path
    ):
        # Plan 0bcc06f1 step 13.5 (D-013, D-015): `x` was plain, `g` extends it; now `x`
        # extends an id nobody defines, so `x` fails and keeps its old entry. `g` must not
        # bind that old entry (it would be built on a file that no longer says that): it
        # fails too and keeps its own.
        _write(tmp_path, "a.json", _base_file("x"))
        _write(tmp_path, "b.json", _preset("g", "x"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        old_x, old_g = registry.get("x"), registry.get("g")

        _write(tmp_path, "a.json", _preset("x", "nowhere"))
        report = registry.reload()

        assert sorted(Path(k).name for k in report.failed) == ["a.json", "b.json"]
        assert registry.get("x") is old_x and registry.get("g") is old_g

    def test_a_preset_that_fails_for_its_own_reason_still_serves_its_dependents(
        self, tmp_path
    ):
        # Plan 0bcc06f1 step 13.5 (D-013, D-015): `mid` is rewritten into an invalid preset
        # and fails HARD (not for want of a base), so it is served from its kept entry and
        # `top`, which sorts before it, binds that entry in the next round of the same pass.
        _write(tmp_path, "a_top.json", _preset("top", "mid"))
        _write(tmp_path, "b_mid.json", _preset("mid", "filebase"))
        _write(tmp_path, "c_base.json", _base_file())
        registry = ExecutableRegistry.from_paths([tmp_path])
        kept = registry.get("mid")

        _write(tmp_path, "b_mid.json", _preset("mid", "filebase", variants={"v": {}}))
        report = registry.reload()

        assert [Path(k).name for k in report.failed] == ["b_mid.json"]
        assert registry.get("mid") is kept
        assert "top" in {e.id for e in registry.list()}

    def test_a_greater_base_version_defined_by_a_later_preset_is_not_followed(
        self, tmp_path
    ):
        # Plan 0bcc06f1 step 13.5 (D-015), the documented residual: `dup` 1 is plain and `dup`
        # 2 is a preset of `q`; `third`, which sorts before it, is bound in the first round,
        # when only `dup` 1 is there. The registry then serves `dup` 2 and `third` stays on
        # `dup` 1, on every reload of the same files. Pinned so the text of the docs stays true.
        _write(tmp_path, "a_third.json", _preset("third", "dup"))
        dup1 = _base_file("dup", classification=False)
        dup1["version"] = "1"
        _write(tmp_path, "b_dup1.json", dup1)
        _write(tmp_path, "y_dup2.json", dict(_preset("dup", "q"), version="2"))
        _write(tmp_path, "z_q.json", _base_file("q", classification=True))

        registry = ExecutableRegistry([tmp_path])
        for _ in range(2):
            assert registry.reload().failed == {}

            assert registry.get("dup").version == "2"
            assert (
                registry.get("third").envelope.body.options["classification"] is False
            )

    def test_a_source_batch_that_is_a_cycle_reports_every_item_and_adds_none(self):
        from fsm_llm.core.names import NameRegistry

        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        sources.register(
            "mine",
            lambda: [_preset("a", "b"), _preset("b", "a"), _preset("c", "nowhere")],
        )
        registry = ExecutableRegistry(sources=sources)

        report = registry.load_sources()

        assert len(report.failed["mine"]) == 3
        assert all("extends" in message for message in report.failed["mine"])
        assert registry.list() == []

    def test_a_casing_clash_is_never_the_base(self, tmp_path):
        # Plan 0bcc06f1 step 13.5 (D-015, reviewer pass 4 concern 4): `X` (a preset of `q`) and
        # `x` (plain) differ only in case; the registry serves `X` and refuses `x`, so `third`,
        # which extends `x`, has no base and fails; it is not built on the refused file.
        _write(tmp_path, "a.json", dict(_preset("X", "q"), version="1"))
        _write(tmp_path, "b.json", dict(_base_file("x"), version="2"))
        _write(tmp_path, "c.json", _preset("third", "x"))
        _write(tmp_path, "e.json", _base_file("q"))

        registry = ExecutableRegistry([tmp_path])
        report = registry.reload()

        assert [Path(k).name for k in report.failed] == ["c.json"]
        assert (
            len(report.collisions) == 1
            and "differs only in case" in (report.collisions[0])
        )
        assert {e.id for e in registry.list()} == {"X", "q"}

    @pytest.mark.parametrize("order", ["bad-last", "bad-first"])
    def test_a_source_item_that_raises_is_reported_by_class_and_never_raised(
        self, order
    ):
        # Plan 0bcc06f1 step 13.5 (D-015, reviewer pass 4 concern 3): an item whose `id` raises
        # beside a preset whose base is held. `load_sources` reports the item by the class name
        # (an exception text may carry a secret) and still adds the preset; at 0391e6e9 the
        # check that decides whether the preset waits read the id outside the guard and the
        # error escaped.
        from collections.abc import Mapping

        from fsm_llm.core.names import NameRegistry

        class BadId:
            @property
            def id(self) -> str:
                raise RuntimeError("secret-token-123")

        class BadMapping(dict):
            def get(self, key, default=None):
                raise KeyError("secret-token-456")

        assert isinstance(BadMapping(), Mapping)
        items = [_preset("third", "filebase"), BadId(), BadMapping()]
        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        sources.register("one", lambda: items if order == "bad-last" else items[::-1])
        registry = ExecutableRegistry(sources=sources)
        registry.add_document(_base_file())

        report = registry.load_sources()

        assert sorted(report.failed["one"]) == ["KeyError", "RuntimeError"]
        assert "secret-token" not in repr(report)
        assert {"filebase", "third"} <= {e.id for e in registry.list()}

    def test_an_item_that_raises_an_executable_error_is_reported_with_its_message(
        self,
    ):
        # Plan 0bcc06f1 step 13.6 (D-016, reviewer pass 5 concern 5): the text says "by class
        # name" for any other exception and the registry's own text for an `ExecutableError`
        # raised when the item is added (the same text an invalid document gets).
        from fsm_llm.core.names import NameRegistry
        from fsm_llm.engine.executables import ExecutableError

        class BadId:
            @property
            def id(self) -> str:
                raise ExecutableError("registry-own-text")

        class BadValue:
            @property
            def id(self) -> str:
                raise ValueError("secret-token-789")

        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        sources.register("one", lambda: [BadId(), BadValue()])
        registry = ExecutableRegistry(sources=sources)

        report = registry.load_sources()

        assert sorted(report.failed["one"]) == ["ValueError", "registry-own-text"]
        assert "secret-token" not in repr(report)


class TestDocumentedResidualsOfPresetBinding:
    """Plan 0bcc06f1 step 13.6 (D-016): a dependent preset is bound to its base BEFORE the pass
    knows which entry the registry finally serves for that id. Each row pins a layout that the
    docs and the CHANGELOG name as a documented residual. A row is NOT a desirable behaviour: if
    the code ever binds the served entry in one of these layouts, update the row and the text
    together (the permanent one of step 13.5, `dup` 2 defined by a later preset, is
    `test_a_greater_base_version_defined_by_a_later_preset_is_not_followed` above)."""

    @staticmethod
    def _tag(registry: ExecutableRegistry, doc_id: str) -> Any:
        return registry.get(doc_id).envelope.body.options["classification"]

    @pytest.mark.parametrize(("kept", "other"), [("2", "1"), ("abc", "1")])
    def test_a_waiting_file_that_keeps_serving_its_entry_leaves_the_dependent_elsewhere(
        self, tmp_path, kept, other
    ):
        """Documented residual (D-016), layout 1: `a.json` served `x` and now waits for a base
        that does not exist, so it fails at the stall and keeps serving its old entry, while
        `b.json` defines `x` with another version; `g` is built on `b.json`. With the label
        `abc` the registry refuses `b.json` and `g` stays built on the refused entry."""
        _write(
            tmp_path, "a.json", dict(_base_file("x", classification=True), version=kept)
        )
        registry = ExecutableRegistry([tmp_path])
        registry.reload()
        _write(tmp_path, "a.json", dict(_preset("x", "missing"), version=kept))
        _write(
            tmp_path,
            "b.json",
            dict(_base_file("x", classification=False), version=other),
        )
        _write(tmp_path, "g.json", _preset("g", "x"))

        for _ in range(2):  # the same on every reload of the unchanged files
            report = registry.reload()

            assert [Path(k).name for k in report.failed] == ["a.json"]
            assert (registry.get("x").version, self._tag(registry, "x")) == (kept, True)
            assert self._tag(registry, "g") is False
            assert len(report.collisions) == (1 if kept == "abc" else 0)
        fresh = ExecutableRegistry([tmp_path])
        fresh.reload()
        assert (fresh.get("x").version, self._tag(fresh, "g")) == (other, False)

    @pytest.mark.parametrize(
        ("name", "served", "pid", "pversion", "bid", "bversion"),
        [
            ("case", ("X", "1"), "X", "1", "x", "2"),
            ("label", ("x", "abc"), "x", "abc", "x", "1"),
            ("same-version", ("x", "1"), "x", "1", "x", "1"),
        ],
    )
    def test_a_variant_of_the_base_defined_by_a_later_preset_leaves_the_dependent_on_the_plain_file(
        self, tmp_path, name, served, pid, pversion, bid, bversion
    ):
        """Documented residual (D-016), layout 2: `a.json` is a preset that defines the base id
        (a case variant, a label beside a numeric version, the same version from an earlier
        file) and loads in a later round than `third`, which binds the plain `b.json`; the
        registry refuses `b.json` in the same reload and serves `a.json`'s entry."""
        _write(tmp_path, "a.json", dict(_preset(pid, "y"), version=pversion))
        _write(
            tmp_path,
            "b.json",
            dict(_base_file(bid, classification=False), version=bversion),
        )
        _write(tmp_path, "c.json", _preset("third", "x"))
        _write(tmp_path, "d.json", _preset("y", "z"))
        _write(tmp_path, "e.json", _base_file("z", classification=True))
        registry = ExecutableRegistry([tmp_path])

        for _ in range(2):  # the first load and a reload of the same files
            report = registry.reload()

            assert report.failed == {}, name
            assert len(report.collisions) == 1, name
            assert "b.json" in report.collisions[0], name
            entry = registry.get(served[0])
            assert (entry.id, entry.version) == served, name
            assert self._tag(registry, served[0]) is True
            assert self._tag(registry, "third") is False

    def test_a_kept_base_refused_in_the_reload_that_bound_it_is_rebound_by_the_next_reload(
        self, tmp_path
    ):
        """Documented residual (D-016), layout 3: `b_f.json` (the base `x`) breaks, so its kept
        entry is offered to `g` in round 1; `a_c.json`, which sorts first, defines the same id
        and version as a preset in round 2, and the assembly of the SAME reload refuses the kept
        entry. `g` stays on the refused entry in that reload; the next reload, with no file
        change, finds no kept entry and binds the entry now served."""
        _write(tmp_path, "b_f.json", _base_file("x", classification=False))
        _write(tmp_path, "c_g.json", _preset("g", "x"))
        _write(tmp_path, "e_z.json", _base_file("z", classification=True))
        registry = ExecutableRegistry([tmp_path])
        assert registry.reload().failed == {}
        assert (self._tag(registry, "x"), self._tag(registry, "g")) == (False, False)

        (tmp_path / "b_f.json").write_text("{ half", encoding="utf-8")
        _write(tmp_path, "a_c.json", _preset("x", "y"))
        _write(tmp_path, "d_y.json", _preset("y", "z"))

        second = registry.reload()
        assert [Path(k).name for k in second.failed] == ["b_f.json"]
        assert len(second.collisions) == 1
        assert Path(registry.source_of("x")).name == "a_c.json"
        assert (self._tag(registry, "x"), self._tag(registry, "g")) == (True, False)

        for _ in range(2):
            third = registry.reload()
            assert [Path(k).name for k in third.failed] == ["b_f.json"]
            assert third.collisions == ()
            assert (self._tag(registry, "x"), self._tag(registry, "g")) == (True, True)


class TestAMemberThatIsNotARegularFileIsNotRead:
    """Plan 0bcc06f1 step 13b (audit claim 4): a FIFO named x.json hung the load."""

    def test_a_fifo_is_skipped_with_a_report_and_the_other_files_load(self, tmp_path):
        import os

        if not hasattr(os, "mkfifo"):
            pytest.skip("no os.mkfifo on this platform")
        _write(tmp_path, "a.json", _base_file())
        fifo = tmp_path / "x.json"
        os.mkfifo(fifo)
        outcome: list[Any] = []

        finished = run_unless_fifo_blocks(
            lambda: outcome.append(ExecutableRegistry.from_paths([tmp_path]).reload()),
            fifo,
        )

        assert finished, "loading a directory with a FIFO member blocked"
        report = outcome[0]
        assert {"filebase"} == {i for i, _ in report.ids}
        assert report.failed == {
            str(tmp_path.resolve() / "x.json"): ("a special file is skipped",)
        }
