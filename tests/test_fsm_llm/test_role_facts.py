"""Consumer prerequisites of the roles in core (plan 32019baf, step 22, D-019).

The monitor and the builders must check a definition against a host catalog and hold no live
connection, tool or approval object, so core gives them:

- ``RoleFacts`` (``core/verify/roles.py``): the names-only plain data of a catalog, read from a
  catalog, a dict or a data-only JSON file, accepted wherever a catalog is (``check_fsm``,
  ``check_executable``, ``save_fsm``) with the same report;
- ``core/verify/role_file.py``: the one file format (``read_role_file``,
  ``read_role_document``, ``read_connection_records``), which refuses an inline credential, an
  unknown field and every malformed part, naming the part and never a value or a path;
- ``save_fsm(catalog=)``: a role the host cannot serve is refused at save, nothing written;
- ``role`` in the ``current_state`` dict of ``get_complete_conversation`` (absent, never ``None``,
  for a state with no role) and ``LLMUsage.by_role`` (a field with a default that leaves every
  existing dump unchanged).

The planted-mutant and red-on-parent proofs are in the step log.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API, RoleCatalog
from fsm_llm.core.definitions import FSMDefinition, LLMCallCounts, LLMUsage
from fsm_llm.core.definitions.errors import MissingExecutorError
from fsm_llm.core.fsm_library import LibraryError, list_fsms, save_fsm
from fsm_llm.core.verify.check import check_executable, check_fsm
from fsm_llm.core.verify.role_file import (
    ROLE_FILE_MAX_BYTES,
    ROLE_FILE_MAX_DEPTH,
    ConnectionRecord,
    read_connection_records,
    read_role_document,
    read_role_file,
)
from fsm_llm.core.verify.roles import RoleFacts, ToolFacts, read_facts
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.runtime.usage import usage_by_role
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolAnnotations, ToolRegistry
from tests.test_fsm_llm import role_overlay_corpus as roc
from tests.test_fsm_llm.test_role_catalog_rules import (
    CODES,
    _call,
    _catalog_facts,
    _doc,
    _fsm,
    _one_role,
)

SECRET = "sk-proj-Zk3Qw9Lm2Xv8Rt5Yh1Bn7Cd4Fg6Js0Pa"


def _document() -> dict[str, Any]:
    """A role file with every part, valid."""
    return {
        "connections": {
            "fast": {
                "model": "ollama_chat/qwen3.5:4b",
                "temperature": 0.2,
                "max_tokens": 800,
                "api_base": "http://localhost:11434",
                "api_key_env": "MY_PROVIDER_KEY",
            },
            "slow": {"model": "anthropic/claude-sonnet-4-20250514"},
        },
        "tools": {
            "reader": {"requires_approval": False, "read_only": True},
            "sender": {
                "requires_approval": True,
                "read_only": False,
                "open_world": True,
            },
        },
        "approvals": {"asks": "flagged", "policy": "policy", "inert": "none"},
    }


def _write(tmp_path: Path, document: Any, name: str = "roles.json") -> Path:
    path = tmp_path / name
    path.write_text(
        document if isinstance(document, str) else json.dumps(document),
        encoding="utf-8",
    )
    return path


def _refusal(tmp_path: Path, document: Any) -> str:
    """The message of the one ValueError the file is refused with."""
    with pytest.raises(ValueError) as caught:
        read_role_file(_write(tmp_path, document))
    return str(caught.value)


def _real_catalog() -> RoleCatalog:
    registry = ToolRegistry()
    registry.register_function(
        lambda **_: "ok",
        name="reader",
        description="reads",
        parameter_schema={},
        annotations=ToolAnnotations(read_only=True),
    )
    return RoleCatalog(
        {"fast": ScriptedLLM(["x"]), "slow": ScriptedLLM(["y"])},
        tools=registry,
        approvals={"asks": HumanInTheLoop(approval_callback=lambda r: True)},
    )


class TestRoleFactsTypes:
    def test_from_catalog_is_the_facts_of_the_catalog(self) -> None:
        catalog = _real_catalog()
        facts = RoleFacts.from_catalog(catalog)
        assert facts.facts() == catalog.facts()
        assert facts == RoleFacts.from_dict(catalog.facts())
        assert facts.connections == ("fast", "slow")
        assert facts.tools["reader"] == ToolFacts(False, True, None)
        assert facts.approvals == {"asks": "flagged"}

    def test_it_holds_no_live_object(self) -> None:
        facts = RoleFacts.from_catalog(_real_catalog())
        assert json.loads(json.dumps(facts.facts())) == facts.facts()
        parts = (*facts.connections, *facts.tools.values(), *facts.approvals.values())
        assert all(isinstance(part, (str, ToolFacts)) for part in parts)

    def test_facts_is_a_fresh_copy_every_time(self) -> None:
        facts = RoleFacts.from_dict(_catalog_facts())
        one = facts.facts()
        one["connections"].append("ghost")
        one["tools"]["reader"]["read_only"] = False
        one["approvals"]["asks"] = "none"
        assert facts.facts() == _catalog_facts()

    def test_it_is_frozen_and_its_tables_are_read_only(self) -> None:
        facts = RoleFacts.from_dict(_catalog_facts())
        with pytest.raises(dataclasses.FrozenInstanceError):
            facts.connections = ()  # type: ignore[misc]
        with pytest.raises(TypeError):
            facts.tools["x"] = ToolFacts(False, None, None)  # type: ignore[index]
        with pytest.raises(TypeError):
            facts.approvals["x"] = "none"  # type: ignore[index]

    def test_from_dict_never_changes_its_input(self) -> None:
        data = _catalog_facts()
        before = copy.deepcopy(data)
        RoleFacts.from_dict(data)
        assert data == before

    def test_a_catalog_is_not_a_dict_and_a_dict_is_not_a_catalog(self) -> None:
        with pytest.raises(ValueError, match="facts"):
            RoleFacts.from_catalog(_catalog_facts())
        with pytest.raises(ValueError, match="mapping"):
            RoleFacts.from_dict(_real_catalog())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="facts"):
            RoleFacts.from_catalog(object())

    @pytest.mark.parametrize(
        "bad",
        [
            {"connections": "fast", "tools": {}, "approvals": {}},
            {
                "connections": [],
                "tools": {"t": {"requires_approval": True}},
                "approvals": {},
            },
            {"connections": [], "tools": {}, "approvals": {"a": "everything"}},
            {"connections": [], "tools": {}, "approvals": {}, "extra": 1},
        ],
    )
    def test_every_constructor_fails_closed(self, bad: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            RoleFacts.from_dict(bad)

    def test_a_hand_built_instance_is_read_again_and_refused_when_malformed(
        self,
    ) -> None:
        rigged = RoleFacts(
            ("fast",),
            {"reader": {"requires_approval": False}},  # type: ignore[dict-item]
            {},
        )
        with pytest.raises(ValueError, match="malformed"):
            read_facts(rigged)
        with pytest.raises(ValueError, match="malformed"):
            check_fsm(_one_role(), catalog=rigged)
        wrong_mode = RoleFacts(("fast",), {}, {"asks": "all"})
        with pytest.raises(ValueError, match="asks"):
            read_facts(wrong_mode)

    def test_a_valid_hand_built_instance_reads_as_its_equal(self) -> None:
        built = RoleFacts(("fast",), {"t": ToolFacts(True, False, None)}, {"a": "none"})
        again = read_facts(built)
        assert again == built
        assert again.facts() == built.facts()


class TestRoleFactsStandInForACatalog:
    def test_check_fsm_gives_the_same_report_for_facts_and_for_a_catalog(self) -> None:
        catalog = _real_catalog()
        facts = RoleFacts.from_catalog(catalog)
        bodies = [
            _one_role(model="ghost", tools=["reader", "missing"], approval="nope"),
            _one_role(model="fast", tools=["reader"], approval="asks"),
            _one_role(model="slow"),
            _fsm({"idle": {"model": "ghost"}}),
            _fsm(),
        ]
        for body in bodies:
            by_catalog = check_fsm(body, catalog=catalog)
            assert check_fsm(body, catalog=facts) == by_catalog
            assert check_fsm(body, catalog=facts.facts()) == by_catalog
        # not vacuous: the first body has findings of the catalog rules
        found = {f.code for f in check_fsm(bodies[0], catalog=facts).findings}
        assert {"role-connection-unknown", "role-tool-unknown"} <= found

    def test_check_executable_gives_the_same_report_for_facts_and_for_a_catalog(
        self,
    ) -> None:
        catalog = _real_catalog()
        facts = RoleFacts.from_catalog(catalog)
        body = _fsm(
            {"r": {"model": "ghost", "tools": ["reader"]}}, work=_call("work", role="r")
        )
        doc = _doc(body, requires={"tools": ["reader"]})
        by_catalog = check_executable(doc, origin="operator", catalog=catalog)
        assert check_executable(doc, origin="operator", catalog=facts) == by_catalog
        assert [f.code for f in by_catalog.findings if f.code in CODES] == [
            "role-connection-unknown"
        ]

    def test_a_facts_object_from_a_file_stands_for_the_catalog_of_the_same_names(
        self, tmp_path: Path
    ) -> None:
        path = _write(
            tmp_path,
            {
                "connections": {
                    "fast": {"model": "m1"},
                    "slow": {"model": "m2"},
                },
                "tools": {"reader": {"requires_approval": False, "read_only": True}},
                "approvals": {"asks": "flagged"},
            },
        )
        from_file = RoleFacts.from_json(path)
        assert from_file == RoleFacts.from_catalog(_real_catalog())
        body = _one_role(model="ghost", tools=["reader"])
        assert check_fsm(body, catalog=from_file) == check_fsm(
            body, catalog=_real_catalog()
        )


class TestRoleFileFormat:
    def test_a_complete_file_reads(self, tmp_path: Path) -> None:
        parsed = read_role_file(_write(tmp_path, _document()))
        assert list(parsed.connections) == ["fast", "slow"]
        assert parsed.connections["fast"] == ConnectionRecord(
            model="ollama_chat/qwen3.5:4b",
            temperature=0.2,
            max_tokens=800,
            api_base="http://localhost:11434",
            api_key_env="MY_PROVIDER_KEY",
        )
        assert parsed.connections["slow"] == ConnectionRecord(
            model="anthropic/claude-sonnet-4-20250514"
        )
        assert parsed.facts.facts() == {
            "connections": ["fast", "slow"],
            "tools": {
                "reader": {
                    "requires_approval": False,
                    "read_only": True,
                    "open_world": None,
                },
                "sender": {
                    "requires_approval": True,
                    "read_only": False,
                    "open_world": True,
                },
            },
            "approvals": {"asks": "flagged", "inert": "none", "policy": "policy"},
        }
        assert (
            RoleFacts.from_json(_write(tmp_path, _document(), "b.json")) == parsed.facts
        )

    def test_every_part_is_optional_and_an_empty_file_names_nothing(
        self, tmp_path: Path
    ) -> None:
        facts = RoleFacts.from_json(_write(tmp_path, {}))
        assert facts.facts() == {"connections": [], "tools": {}, "approvals": {}}
        only = read_role_file(_write(tmp_path, {"connections": {"a": {"model": "m"}}}))
        assert only.facts.connections == ("a",) and not only.facts.tools

    def test_a_tool_must_say_whether_it_needs_approval(self, tmp_path: Path) -> None:
        text = _refusal(tmp_path, {"tools": {"t": {"read_only": True}}})
        assert "requires_approval" in text
        # the other two flags default to unannotated, never to a safe value
        facts = RoleFacts.from_json(
            _write(tmp_path, {"tools": {"t": {"requires_approval": False}}}, "ok.json")
        )
        assert facts.tools["t"] == ToolFacts(False, None, None)

    def test_the_document_reader_is_pure_and_matches_the_file_reader(
        self, tmp_path: Path
    ) -> None:
        data = _document()
        before = copy.deepcopy(data)
        assert read_role_document(data) == read_role_file(_write(tmp_path, data))
        assert data == before

    def test_the_connection_rules_stand_alone_for_the_monitor(self) -> None:
        records = read_connection_records(_document()["connections"])
        assert list(records) == ["fast", "slow"]
        assert records["fast"].api_key_env == "MY_PROVIDER_KEY"
        with pytest.raises(ValueError, match="model"):
            read_connection_records({"a": {}})
        with pytest.raises(ValueError, match="object"):
            read_connection_records([])

    def test_a_real_provider_id_is_not_taken_for_a_key(self, tmp_path: Path) -> None:
        # the generic shape judge flags ``claude-sonnet-4-20250514``: the model is judged by
        # structure and by published key prefixes only
        for model in (
            "anthropic/claude-sonnet-4-20250514",
            "claude-sonnet-4-20250514",
            "vertex_ai/gemini-2.0-flash-001",
            "huggingface/meta-llama/Llama-3.3-70B-Instruct",
            "ollama_chat/frob/ternary-bonsai-2.5",
        ):
            read_role_file(_write(tmp_path, {"connections": {"a": {"model": model}}}))


_CONNECTION = {"model": "m"}


def _with_connection(**fields: Any) -> dict[str, Any]:
    return {"connections": {"a": {**_CONNECTION, **fields}}}


_REFUSED: list[tuple[str, Any, str]] = [
    # an inline credential, by name, at every level
    ("inline api_key", _with_connection(api_key=SECRET), "credential"),
    ("inline key", _with_connection(key=SECRET), "credential"),
    ("inline token", _with_connection(token=SECRET), "credential"),
    ("inline password", _with_connection(password="hunter2hunter2"), "credential"),
    ("inline secret", _with_connection(secret=SECRET), "credential"),
    ("camel apiKey", _with_connection(apiKey=SECRET), "credential"),
    ("api_key at the top", {"api_key": SECRET}, "credential"),
    (
        "token in a tool",
        {"tools": {"t": {"requires_approval": False, "token": SECRET}}},
        "credential",
    ),
    # a key-shaped value under an unexpected field is an unknown field, never kept
    ("key-shaped value, odd field", _with_connection(note=SECRET), "unknown field"),
    ("key as a field name", {SECRET: 1}, "unknown field"),
    # a key-shaped value where a value is allowed
    ("key in api_key_env", _with_connection(api_key_env=SECRET), "api_key_env"),
    (
        "hex key in api_key_env",
        _with_connection(api_key_env="ABCDEF0123456789ABCDEF0123456789"),
        "credential",
    ),
    ("key as the model", {"connections": {"a": {"model": SECRET}}}, "credential"),
    (
        "userinfo in api_base",
        _with_connection(api_base="http://user:pw@host/v1"),
        "api_base",
    ),
    (
        "query in api_base",
        _with_connection(api_base="http://host/v1?key=abc"),
        "api_base",
    ),
    (
        "fragment in api_base",
        _with_connection(api_base="http://host/v1#frag"),
        "api_base",
    ),
    # unknown fields, everywhere
    ("unknown top field", {"prompts": []}, "unknown field"),
    ("unknown connection field", _with_connection(region="eu"), "unknown field"),
    (
        "unknown tool field",
        {"tools": {"t": {"requires_approval": False, "code": "x"}}},
        "unknown field",
    ),
    # malformed types
    ("connections a list", {"connections": []}, "object"),
    ("connections null", {"connections": None}, "object"),
    ("tools a list", {"tools": []}, "object"),
    ("approvals a list", {"approvals": []}, "object"),
    ("connection a string", {"connections": {"a": "m"}}, "object"),
    ("no model", {"connections": {"a": {}}}, "model"),
    ("model an int", _with_connection(model=3), "model"),
    ("model empty", _with_connection(model=""), "model"),
    ("model with space", _with_connection(model="two words"), "token"),
    ("model with a newline", _with_connection(model="a\nb"), "token"),
    ("model too long", _with_connection(model="m" * 201), "model"),
    ("temperature a string", _with_connection(temperature="hot"), "temperature"),
    ("temperature a bool", _with_connection(temperature=True), "temperature"),
    ("temperature too high", _with_connection(temperature=2.5), "temperature"),
    ("temperature negative", _with_connection(temperature=-0.1), "temperature"),
    ("max_tokens a bool", _with_connection(max_tokens=True), "max_tokens"),
    ("max_tokens zero", _with_connection(max_tokens=0), "max_tokens"),
    ("max_tokens a float", _with_connection(max_tokens=1.5), "max_tokens"),
    ("api_base not http", _with_connection(api_base="ftp://host"), "api_base"),
    ("api_base no host", _with_connection(api_base="http://"), "api_base"),
    ("api_base not a string", _with_connection(api_base=3), "api_base"),
    ("api_key_env with a dash", _with_connection(api_key_env="MY-KEY"), "api_key_env"),
    ("api_key_env a number", _with_connection(api_key_env=7), "api_key_env"),
    (
        "flag not boolean",
        {"tools": {"t": {"requires_approval": "yes"}}},
        "requires_approval",
    ),
    (
        "read_only not boolean",
        {"tools": {"t": {"requires_approval": False, "read_only": 1}}},
        "read_only",
    ),
    ("approval mode unknown", {"approvals": {"a": "everything"}}, "mode"),
    ("approval mode null", {"approvals": {"a": None}}, "mode"),
    # names no role can write
    (
        "connection name with a slash",
        {"connections": {"a/b": _CONNECTION}},
        "connection name",
    ),
    (
        "connection name with a colon",
        {"connections": {"a:b": _CONNECTION}},
        "connection name",
    ),
    ("connection name empty", {"connections": {"": _CONNECTION}}, "connection name"),
    (
        "connection name starts with a digit",
        {"connections": {"1a": _CONNECTION}},
        "connection name",
    ),
    (
        "connection name too long",
        {"connections": {"a" * 65: _CONNECTION}},
        "connection name",
    ),
    (
        "tool name with a space",
        {"tools": {"a b": {"requires_approval": False}}},
        "tool name",
    ),
    ("approval name with a slash", {"approvals": {"a/b": "none"}}, "approval name"),
    # a document that is not an object
    ("a list", [], "object"),
    ("a string", "just text", "JSON"),
    ("a number", 3, "object"),
]


class TestTheFileRefuses:
    @pytest.mark.parametrize(
        ("document", "needle"),
        [pytest.param(d, n, id=label) for label, d, n in _REFUSED],
    )
    def test_each_refusal_names_the_part_and_never_a_value(
        self, tmp_path: Path, document: Any, needle: str
    ) -> None:
        text = _refusal(tmp_path, document)
        assert text.startswith("role file: ") and text.count("role file:") == 1
        assert needle in text
        assert SECRET not in text and "hunter2" not in text and "pw@" not in text
        assert str(tmp_path) not in text

    def test_too_many_names_are_refused(self, tmp_path: Path) -> None:
        names = {f"c{i}": _CONNECTION for i in range(257)}
        assert "256" in _refusal(tmp_path, {"connections": names})

    def test_the_credential_message_points_to_the_env_var_name(
        self, tmp_path: Path
    ) -> None:
        text = _refusal(tmp_path, _with_connection(api_key=SECRET))
        assert "api_key_env" in text

    def test_a_missing_path_is_one_line_naming_the_class_and_not_the_path(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "nope" / "roles.json"
        with pytest.raises(ValueError) as caught:
            RoleFacts.from_json(missing)
        assert "FileNotFoundError" in str(caught.value)
        assert str(tmp_path) not in str(caught.value) and "\n" not in str(caught.value)

    def test_a_directory_is_not_a_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="regular file"):
            read_role_file(tmp_path)

    def test_bytes_that_are_not_utf8_are_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "roles.json"
        path.write_bytes(b'{"connections": {"\xff\xfe": {}}}')
        with pytest.raises(ValueError, match="UTF-8"):
            read_role_file(path)

    def test_a_file_over_the_cap_is_refused_before_it_is_parsed(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "big.json"
        path.write_bytes(b" " * (ROLE_FILE_MAX_BYTES + 1) + b"{}")
        with pytest.raises(ValueError, match=str(ROLE_FILE_MAX_BYTES)):
            read_role_file(path)
        path.write_bytes(b" " * (ROLE_FILE_MAX_BYTES - 2) + b"{}")
        assert read_role_file(path).facts.connections == ()

    def test_json_that_does_not_parse_says_where_and_nothing_else(
        self, tmp_path: Path
    ) -> None:
        text = _refusal(tmp_path, '{"connections": {"a": SECRET_TOKEN_HERE}}')
        assert "line 1" in text and "SECRET_TOKEN_HERE" not in text

    @pytest.mark.parametrize(
        "text",
        [
            '{"connections": {}, "connections": {}}',
            '{"connections": {"a": {"model": "m", "model": "n"}}}',
            '{"tools": {"t": {"requires_approval": true, "requires_approval": false}}}',
        ],
    )
    def test_a_duplicate_key_is_refused_at_any_depth(
        self, tmp_path: Path, text: str
    ) -> None:
        assert "repeats the key" in _refusal(tmp_path, text)

    @pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity"])
    def test_a_number_that_is_not_finite_is_refused(
        self, tmp_path: Path, number: str
    ) -> None:
        text = f'{{"connections": {{"a": {{"model": "m", "temperature": {number}}}}}}}'
        assert "NaN" in _refusal(tmp_path, text)

    def test_an_integer_over_the_digit_limit_is_the_one_line_refusal(
        self, tmp_path: Path
    ) -> None:
        """A-05 / C-08: Python's own ``ValueError`` of ``json.loads`` (more than 4300 digits)
        used to escape the ``role file: ...`` contract. Kills: the arm dropped."""
        digits = "9" * 5000
        text = f'{{"connections": {{"a": {{"model": "m", "max_tokens": {digits}}}}}}}'
        message = _refusal(tmp_path, text)
        assert message == "role file: the document holds a number too long to read"
        assert digits[:50] not in message and "4300" not in message
        # the file's own refusals raised inside json.loads still say their own line
        assert "repeats the key" in _refusal(tmp_path, '{"tools": {}, "tools": {}}')

    @pytest.mark.parametrize(
        "path",
        ["secret\x00name.json", b"secret\x00name.json", "secret\ud800name.json"],
        ids=["nul-str", "nul-bytes", "lone-surrogate"],
    )
    def test_a_path_that_cannot_be_used_is_the_one_line_refusal(
        self, path: Any
    ) -> None:
        with pytest.raises(ValueError) as caught:
            read_role_file(path)
        message = str(caught.value)
        assert message.startswith("role file: the ") and "\n" not in message
        assert "secret" not in message
        assert caught.value.__suppress_context__

    def test_a_temperature_too_large_for_a_float_is_the_one_line_refusal(
        self, tmp_path: Path
    ) -> None:
        document = _with_connection(temperature=10**400)
        path = _write(tmp_path, document)
        readers = [
            lambda: read_role_file(path),
            lambda: read_role_document(document),
            lambda: read_connection_records(document["connections"]),
            lambda: RoleFacts.from_json(path),
        ]
        for read in readers:
            with pytest.raises(ValueError) as caught:
                read()
            message = str(caught.value)
            assert message.startswith("role file: connection ")
            assert message.endswith("'temperature' must be a finite number from 0 to 2")
            assert "0" * 20 not in message and str(tmp_path) not in message

    @pytest.mark.parametrize("value", [2**1023, float("nan"), float("inf")])
    def test_a_temperature_outside_the_range_keeps_its_refusal(
        self, value: float
    ) -> None:
        with pytest.raises(ValueError, match="must be a finite number from 0 to 2"):
            read_role_document(_with_connection(temperature=value))

    @pytest.mark.parametrize(
        ("table", "needle"),
        [("connections", "a connection name"), ("tools", "a tool name")],
    )
    def test_a_name_too_long_to_stringify_gets_the_name_refusal(
        self, table: str, needle: str
    ) -> None:
        with pytest.raises(ValueError) as caught:
            read_role_document({table: {10**5000: {}}})
        assert str(caught.value).startswith(f"role file: {needle} must match ")

    def test_a_document_nested_too_deeply_is_refused_not_crashed(
        self, tmp_path: Path
    ) -> None:
        text = '{"a":' * 30_000 + "1" + "}" * 30_000
        assert (
            _refusal(tmp_path, text) == "role file: the document is nested too deeply"
        )

    @pytest.mark.parametrize("depth", [ROLE_FILE_MAX_DEPTH + 1, 200, 900])
    def test_the_depth_rule_does_not_depend_on_the_interpreter(
        self, tmp_path: Path, depth: int
    ) -> None:
        """Python 3.14 and later parse a 30000-deep text without a ``RecursionError``, so the
        refusal is an iterative depth check of the parsed document (dict and list levels), never
        the parser's failure. Kills: the check dropped (the document then fails as an unknown
        field, a different line, on every Python; the CI run of 3.14 and 3.15 found it)."""
        text = '{"a":' * depth + "1" + "}" * depth
        assert (
            _refusal(tmp_path, text) == "role file: the document is nested too deeply"
        )
        listed = '{"connections": ' + "[" * depth + "]" * depth + "}"
        assert _refusal(tmp_path, listed) == (
            "role file: the document is nested too deeply"
        )
        nested: Any = 1
        for _ in range(depth):
            nested = {"a": nested}
        with pytest.raises(ValueError, match="nested too deeply"):
            read_role_document(nested)

    def test_a_document_at_the_depth_cap_is_read_by_the_other_rules(
        self, tmp_path: Path
    ) -> None:
        """The cap is not off by one: a document of exactly the cap reaches the field rules,
        one level more is refused."""
        depth = ROLE_FILE_MAX_DEPTH
        text = '{"a":' * depth + "1" + "}" * depth
        assert "unknown field" in _refusal(tmp_path, text)
        deeper = '{"a":' * (depth + 1) + "1" + "}" * (depth + 1)
        assert "nested too deeply" in _refusal(tmp_path, deeper)


class TestSaveFsmWithACatalog:
    def test_an_unknown_connection_is_refused_and_nothing_is_written(
        self, tmp_path: Path
    ) -> None:
        body = _one_role(model="ghost")
        facts = RoleFacts.from_dict(_catalog_facts())
        with pytest.raises(LibraryError) as caught:
            save_fsm(tmp_path, "bot", body, catalog=facts)
        assert caught.value.code == "invalid"
        assert "ghost" in str(caught.value)
        assert list_fsms(tmp_path) == []
        assert not (tmp_path / "fsms").exists()

    def test_the_same_refusal_by_a_real_catalog(self, tmp_path: Path) -> None:
        with pytest.raises(LibraryError) as caught:
            save_fsm(tmp_path, "bot", _one_role(model="ghost"), catalog=_real_catalog())
        assert caught.value.code == "invalid"

    def test_with_no_catalog_the_same_fsm_is_saved_as_before(
        self, tmp_path: Path
    ) -> None:
        body = _one_role(model="ghost")
        saved = save_fsm(tmp_path, "bot", body)
        assert [row["name"] for row in list_fsms(tmp_path)] == ["bot"]
        assert saved.warnings == save_fsm(tmp_path, "bot2", body, catalog=None).warnings

    @pytest.mark.parametrize(
        "role",
        [
            {"tools": ["missing"]},
            {"approval": "nope"},
            {"tools": ["flagged"], "model": "fast"},
        ],
        ids=["unknown tool", "unknown approval", "flagged tool, no approval"],
    )
    def test_every_error_of_the_catalog_rules_refuses_the_save(
        self, tmp_path: Path, role: dict[str, Any]
    ) -> None:
        with pytest.raises(LibraryError) as caught:
            save_fsm(
                tmp_path,
                "bot",
                _one_role(**role),
                catalog=RoleFacts.from_dict(_catalog_facts()),
            )
        assert caught.value.code == "invalid"
        assert list_fsms(tmp_path) == []

    def test_an_fsm_the_catalog_serves_is_saved_and_its_warnings_come_back(
        self, tmp_path: Path
    ) -> None:
        facts = RoleFacts.from_dict(_catalog_facts())
        body = _one_role(model="fast", tools=["sender"])  # side-effecting, no approval
        saved = save_fsm(tmp_path, "bot", body, catalog=facts)
        assert any("sender" in w for w in saved.warnings)
        assert [row["name"] for row in list_fsms(tmp_path)] == ["bot"]

    def test_the_refusal_text_is_defanged_like_the_others(self, tmp_path: Path) -> None:
        # a role name is an identifier (the loader), a connection name matches the name
        # pattern: no control character or markup can reach the message through them
        with pytest.raises(LibraryError) as caught:
            save_fsm(
                tmp_path,
                "bot",
                _one_role(model="ghost"),
                catalog=RoleFacts.from_dict(_catalog_facts()),
            )
        message = str(caught.value)
        assert message.startswith("the FSM does not load: ")
        assert len(message) < 400 and "\n" not in message

    def test_a_malformed_catalog_is_a_host_bug_and_writes_nothing(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="top-level"):
            save_fsm(tmp_path, "bot", _one_role(), catalog={"connections": []})
        assert not (tmp_path / "fsms").exists()

    def test_a_catalog_changes_nothing_for_an_fsm_with_no_roles(
        self, tmp_path: Path
    ) -> None:
        facts = RoleFacts.from_dict(_catalog_facts())
        plain = save_fsm(tmp_path, "one", _fsm())
        checked = save_fsm(tmp_path, "two", _fsm(), catalog=facts)
        assert plain.warnings == checked.warnings

    def test_a_catalog_error_is_in_load_errors_so_the_list_and_the_validate_route_agree(
        self,
    ) -> None:
        report = check_fsm(
            _one_role(model="ghost"), catalog=RoleFacts.from_dict(_catalog_facts())
        )
        assert any("ghost" in m for m in report.load_errors)


def _state(sid: str, **fields: Any) -> dict[str, Any]:
    return {"id": sid, "description": sid, "purpose": sid, **fields}


_NEVER = [{"description": "never", "logic": {"==": [1, 2]}}]
_GO = [{"target_state": "end", "description": "x", "conditions": _NEVER}]


def _chat(role: str | None, *, roles: bool = True) -> dict[str, Any]:
    talk = _state("talk", response_instructions="Talk", transitions=_GO)
    if role is not None:
        talk["role"] = role
    body: dict[str, Any] = {
        "name": "Chat",
        "description": "d",
        "initial_state": "talk",
        "states": {"talk": talk, "end": _state("end", response_instructions="Bye")},
    }
    if roles:
        body["roles"] = {"writer": {"persona": "A writer"}}
    return body


def _snapshot(api: API, conversation_id: str) -> dict[str, Any]:
    return api.fsm_manager.get_complete_conversation(conversation_id)


class TestTheRoleInTheConversationSnapshot:
    _Echo = roc._echo_class()

    def _api(self, body: dict[str, Any]) -> tuple[API, str]:
        api = API.from_definition(
            body,
            llm_interface=self._Echo([], extraction_data={}, default_response="ok"),
        )
        conversation_id, _ = api.start_conversation()
        return api, conversation_id

    def test_a_state_with_a_role_names_it(self) -> None:
        api, cid = self._api(_chat("writer"))
        assert _snapshot(api, cid)["current_state"] == {
            "id": "talk",
            "description": "talk",
            "purpose": "talk",
            "is_terminal": False,
            "role": "writer",
        }

    def test_a_state_with_no_role_has_no_key_not_a_none(self) -> None:
        for body in (_chat(None, roles=False), _chat(None, roles=True)):
            api, cid = self._api(body)
            state = _snapshot(api, cid)["current_state"]
            assert "role" not in state
            assert set(state) == {"id", "description", "purpose", "is_terminal"}

    def test_a_snapshot_with_no_role_is_what_it_was_before_roles(self) -> None:
        api, cid = self._api(_chat(None, roles=False))
        assert _snapshot(api, cid)["current_state"] == {
            "id": "talk",
            "description": "talk",
            "purpose": "talk",
            "is_terminal": False,
        }

    def test_the_role_follows_the_state_after_a_transition(self) -> None:
        body = _chat("writer")
        body["states"]["talk"]["transitions"] = [
            {"target_state": "end", "description": "go", "priority": 1}
        ]
        api, cid = self._api(body)
        api.converse("hello", cid)
        state = _snapshot(api, cid)["current_state"]
        assert state["id"] == "end" and "role" not in state

    def test_a_pushed_child_answers_from_its_own_definition(self) -> None:
        api, cid = self._api(_chat("writer"))
        child = _chat("editor", roles=False)
        child["roles"] = {"editor": {"persona": "An editor"}}
        api.push_fsm(cid, child)
        parent_frame, child_frame = api.conversation_stacks[cid]
        assert (
            _snapshot(api, parent_frame.conversation_id)["current_state"]["role"]
            == "writer"
        )
        assert (
            _snapshot(api, child_frame.conversation_id)["current_state"]["role"]
            == "editor"
        )

    def test_a_roleless_child_has_no_key_though_its_parent_has_a_role(self) -> None:
        api, cid = self._api(_chat("writer"))
        api.push_fsm(cid, _chat(None, roles=False))
        _, child_frame = api.conversation_stacks[cid]
        assert (
            "role" not in _snapshot(api, child_frame.conversation_id)["current_state"]
        )


class TestLLMUsageByRole:
    def test_it_defaults_to_empty_and_changes_no_dump(self) -> None:
        usage = LLMUsage(calls=2, total_tokens=5)
        assert usage.by_role == {}
        assert "by_role" not in usage.model_dump()
        assert "by_role" not in json.loads(usage.model_dump_json())
        assert LLMUsage.model_validate(usage.model_dump()) == usage
        # the same dump as a model with only the fields that existed before
        assert set(usage.model_dump()) == {
            "calls",
            "errors",
            "usage_missing",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "by_kind",
        }

    def test_a_filled_by_role_is_dumped_and_read_back(self) -> None:
        usage = LLMUsage(
            calls=3,
            by_role={"writer": LLMCallCounts(calls=2), "-": LLMCallCounts(calls=1)},
        )
        dumped = usage.model_dump()
        assert dumped["by_role"]["writer"]["calls"] == 2
        assert LLMUsage.model_validate(dumped) == usage
        assert json.loads(usage.model_dump_json())["by_role"]["-"]["calls"] == 1

    def test_the_log_fold_has_the_shape_of_by_role(self) -> None:
        events = [
            {
                "type": "llm/request",
                "seq": 1,
                "call_type": "response_generation",
                "role": "writer",
            },
            {
                "type": "llm/response",
                "seq": 2,
                "request_seq": 1,
                "call_type": "response_generation",
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "total_tokens": 3,
            },
        ]
        folded = usage_by_role(events)
        usage = LLMUsage(calls=1, by_role=folded)
        assert usage.by_role["writer"].total_tokens == 3

    def test_the_catalog_sum_counts_a_shared_interface_once_and_attributes_no_role(
        self,
    ) -> None:
        shared = ScriptedLLM(["x"])
        catalog = RoleCatalog({"a": shared, "b": shared, "c": ScriptedLLM(["y"])})
        shared.generate_response  # noqa: B018  (the double meters calls; none are made here)
        usage = catalog.usage()
        assert isinstance(usage, LLMUsage)
        assert usage.by_role == {}
        assert len(catalog.built_interfaces()) == 2


class TestRoleNeedingACatalogIsAValueError:
    def test_missing_executor_error_is_a_value_error(self) -> None:
        assert issubclass(MissingExecutorError, ValueError)

    def test_a_definition_whose_role_names_a_connection_is_refused_as_a_value_error(
        self,
    ) -> None:
        body = _chat("writer")
        body["roles"] = {"writer": {"model": "fast"}}
        with pytest.raises(ValueError) as caught:
            API.from_definition(body, llm_interface=ScriptedLLM(["x"]))
        assert isinstance(caught.value, MissingExecutorError)
        assert "fast" in str(caught.value)

    def test_the_loader_of_the_definition_is_unchanged_by_the_facts_type(self) -> None:
        FSMDefinition(**_chat("writer"))


_FLAGS = {"requires_approval": False, "read_only": True, "open_world": None}


def _codes(report) -> list[str]:
    return [f.code for f in report.findings if f.code in CODES]


class TestAllowListFacts:
    """Step 39.9 (C-04): the facts of ``fsm-llm-meta --allow-roles`` are what a builder may write,
    not a host catalog: the catalog rules judge nothing against them."""

    def test_a_role_that_names_a_connection_is_clean_against_the_allow_list(
        self,
    ) -> None:
        body = _one_role(model="fast")
        assert _codes(check_fsm(body, catalog=RoleFacts.allow_list())) == []
        # the same facts as a HOST catalog with no connection do refuse it
        host = RoleFacts.from_dict({"connections": [], "tools": {}, "approvals": {}})
        assert _codes(check_fsm(body, catalog=host)) == ["role-connection-unknown"]

    def test_the_allow_list_offers_nothing_and_saves_what_a_catalog_less_save_saves(
        self, tmp_path: Path
    ) -> None:
        facts = RoleFacts.allow_list()
        assert facts.connections == () and not facts.tools and not facts.approvals
        save_fsm(tmp_path, "kept", _one_role(model="fast"), catalog=facts)
        assert [row["name"] for row in list_fsms(tmp_path)] == ["kept"]

    def test_the_flag_survives_a_second_read(self) -> None:
        assert read_facts(RoleFacts.allow_list()).host is False
        assert read_facts(RoleFacts.from_dict(_catalog_facts())).host is True
        with pytest.raises(ValueError, match="malformed"):
            read_facts(RoleFacts((), {}, {}, host="no"))  # type: ignore[arg-type]

    def test_a_persona_only_document_is_judged_the_same_either_way(self) -> None:
        body = _one_role(persona="Calm.")
        assert check_fsm(body, catalog=RoleFacts.allow_list()).as_dict() == (
            check_fsm(body).as_dict()
        )


class TestFactsNames:
    """Step 39.9 (C-07): a name no role can carry is refused by ``from_dict`` as the role file
    refuses it, in one line that names the kind and the position and never the name."""

    @pytest.mark.parametrize(
        ("facts", "line"),
        [
            (
                {"connections": ["fast", "ollama_chat/qwen3:4b"]},
                "connection name no. 2",
            ),
            ({"connections": ["a b"]}, "connection name no. 1"),
            ({"tools": {"ok": _FLAGS, "a b": _FLAGS}}, "tool name no. 2"),
            ({"approvals": {"bad/name": "none"}}, "approval name no. 1"),
        ],
    )
    def test_each_kind_is_refused_by_position(self, facts, line) -> None:
        data = {"connections": [], "tools": {}, "approvals": {}, **facts}
        with pytest.raises(ValueError) as caught:
            RoleFacts.from_dict(data)
        message = str(caught.value)
        assert line in message and "must match" in message
        assert "qwen3" not in message and "a b" not in message and "bad/" not in message

    def test_from_json_and_from_dict_agree(self, tmp_path: Path) -> None:
        for name in ("ollama_chat/x", "a b"):
            data = {"connections": {name: {"model": "ollama_chat/x"}}}
            with pytest.raises(ValueError):
                read_role_file(_write(tmp_path, data))
            with pytest.raises(ValueError):
                RoleFacts.from_dict(
                    {"connections": [name], "tools": {}, "approvals": {}}
                )

    def test_the_names_a_role_can_carry_are_accepted(self) -> None:
        facts = RoleFacts.from_dict(
            {
                "connections": ["fast", "a.b-c_1"],
                "tools": {"read_it-2": _FLAGS},
                "approvals": {"asks": "flagged"},
            }
        )
        assert facts.connections == ("fast", "a.b-c_1")
