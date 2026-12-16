"""The shipped pattern files and their loader (plan a555dcfe step 9, D-015).

``agents/patterns/<name>.json`` are executable documents of kind ``pattern``; ``pattern_files``
reads them as package data. These rows hold the loader contract (order, canonical text, deep
copies, one parse), what a file must say beside the FSM (names that equal the library and the
constants, no description text that carries a task), that the wheel ships the directory, and that
``import fsm_llm.agents`` does not load the loader or the adapter.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.core.definitions.executable import adapter_label

REPO = Path(__file__).resolve().parents[2]
PATTERNS = REPO / "src" / "fsm_llm" / "agents" / "patterns"


def _doc() -> dict:
    """The shipped ``react`` graph document, a fresh copy."""
    return pf.load_document("react")


class TestTheLoader:
    def test_the_order_names_exactly_the_files_on_disk(self):
        on_disk = sorted(p.stem for p in PATTERNS.glob("*.json"))

        assert sorted(pf.PATTERN_ORDER) == on_disk
        assert len(set(pf.PATTERN_ORDER)) == len(pf.PATTERN_ORDER)

    @pytest.mark.parametrize("name", pf.PATTERN_ORDER)
    def test_every_file_is_canonical_text(self, name):
        raw = (PATTERNS / f"{name}.json").read_bytes()
        text = raw.decode("utf-8")
        parsed = json.loads(text)

        assert text == json.dumps(parsed, indent=2, ensure_ascii=True) + "\n"
        assert b"\r" not in raw and raw.isascii()

    def test_every_file_loads_and_is_a_pattern_envelope_with_its_own_id(self, subtests):
        for name in pf.PATTERN_ORDER:
            with subtests.test(name=name):
                envelope = pf.load_envelope(name)

                assert adapter_label(envelope) == "pattern"
                assert envelope.id == name
                assert pf.load_envelope(name) is envelope  # parsed once per process

    def test_a_document_is_a_deep_copy_each_time(self):
        first = _doc()
        first["description"] = "changed"
        first["body"]["options"]["context_keys"].append("x")

        again = _doc()

        assert again["description"] != "changed"
        assert "x" not in again["body"]["options"]["context_keys"]

    @pytest.mark.parametrize("name", ["", "nope", "../react", "react.json", "REACT"])
    def test_an_unknown_name_is_a_key_error_and_never_a_path(self, name):
        with pytest.raises(KeyError):
            pf.load_document(name)
        with pytest.raises(KeyError):
            pf.load_envelope(name)


class TestTheGraphFiles:
    @pytest.mark.parametrize("name", ["react", "reflexion"])
    def test_a_graph_file_is_a_template_with_no_handler(self, name):
        document = pf.load_document(name)

        assert "handlers" not in document["body"]
        assert "handlers" not in document["requires"]
        assert "template" in document["body"]["fsm"]
        assert document["contract"]["inputs"] == ["task"]
        assert "hitl" in document["capabilities"]

    def test_no_handler_base_ships(self):
        with pytest.raises(KeyError):
            pf.load_document("react_base")
        assert {"react", "reflexion"} <= set(pf.PATTERN_ORDER)

    def test_the_five_presets_extend_the_graph_react(
        self,
    ):
        """Plan 791517ca step 3: ``code-review``, ``data-extraction``, ``summarize``, ``verified_react`` and
        ``auto_memory`` extend the graph ``react``."""
        extended = {
            name: pf.load_document(name)["body"].get("extends")
            for name in pf.PATTERN_ORDER
        }
        assert {n for n, e in extended.items() if e == "react"} == {
            "code-review",
            "data-extraction",
            "summarize",
            "verified_react",
            "auto_memory",
        }
        assert set(extended.values()) <= {None, "react", "plan_execute"}


class TestWhatTheReactFileSays:
    def test_the_approval_variant_flags_every_call_state(self):
        ops = _doc()["body"]["variants"]["approval"]

        flagged = [op for op in ops if op["path"].endswith("/set/approval_required")]
        assert flagged and all(op["value"] is True for op in flagged)
        assert "hitl" in _doc()["capabilities"]

    def test_the_description_never_carries_a_task_and_the_task_is_the_only_input(self):
        document = _doc()

        assert document["contract"]["inputs"] == ["task"]
        assert "{{" not in document["description"]
        assert "{{" not in document["body"]["fsm"]["description"]
        assert document["variables"] == [
            "think_instructions",
            "context_names",
            "tool_names",
        ]

    def test_the_literals_equal_the_constants_they_stand_for(self):
        classify = next(
            op
            for op in _doc()["body"]["variants"]["classification"]
            if op["op"] == "add"
        )["value"][0]

        assert classify["fallback_intent"] == ContextKeys.NO_TOOL
        assert classify["confidence_threshold"] == Defaults.TOOL_CONFIDENCE_THRESHOLD

    def test_the_approval_and_classification_options_are_not_variants_by_name(self):
        document = _doc()

        assert "approval" not in document["body"]["options_schema"]["properties"]
        assert list(document["body"]["variants"]) == [
            "approval",
            "classification",
            "structured",
            "reflect",
            "memory",
            "verify",
            "memory_verify",
        ]
        assert "classification" in document["body"]["options_schema"]["properties"]
        # the reflect variant is derived from the setting of the period, never selected by an option of its name
        assert "reflect" not in document["body"]["options_schema"]["properties"]
        # and the memory variant by the file that takes a store (`auto_memory_steps.is_memory_file`)
        assert "memory" not in document["body"]["options_schema"]["properties"]

    def test_a_json_file_holds_no_decision_anchor(self):
        for path in PATTERNS.glob("*.json"):
            assert "DECISION" not in path.read_text(encoding="utf-8"), path.name


class TestThePackageShipsTheDirectory:
    def test_the_package_data_lists_the_patterns_glob(self):
        config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
        data = config["tool"]["setuptools"]["package-data"]

        assert data["fsm_llm.agents"] == ["patterns/*.json", "teams/*.json"]

    def test_the_wheel_expectation_lists_it_too(self):
        text = (REPO / "tests" / "test_packaging.py").read_text(encoding="utf-8")

        assert '"agents/patterns/*.json"' in text

    def test_a_non_python_data_file_has_no_init_module_beside_it(self):
        assert not (PATTERNS / "__init__.py").exists()


class TestImportingTheAgentsPackageIsLazy:
    def test_the_loader_and_the_adapter_are_not_loaded_by_import(self):
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(REPO / 'src')!r})\n"
            "import fsm_llm.agents\n"
            "for name in ('fsm_llm.agents.pattern_files', 'fsm_llm.agents.executables'):\n"
            "    assert name not in sys.modules, name\n"
            "fsm_llm.agents.Agent  # the class is there; the file is read on the first agent\n"
        )
        done = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
        )

        assert done.returncode == 0, done.stderr

    def test_the_first_agent_reads_the_file(self):
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(REPO / 'src')!r})\n"
            "import fsm_llm.agents as a\n"
            "from fsm_llm.tools import ToolRegistry\n"
            "r = ToolRegistry(); r.register_function(lambda p: 'ok', name='t', description='d')\n"
            "a.Agent('react', r, llm_interface=object())\n"
            "assert 'fsm_llm.agents.pattern_files' in sys.modules\n"
            "assert 'fsm_llm.agents.executables' not in sys.modules\n"
        )
        done = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
        )

        assert done.returncode == 0, done.stderr
