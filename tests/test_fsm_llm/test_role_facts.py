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

import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API, RoleCatalog
from fsm_llm.core.definitions import LLMUsage
from fsm_llm.core.definitions.errors import MissingExecutorError
from fsm_llm.core.fsm_library import LibraryError, list_fsms, save_fsm
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.core.verify.role_file import (
    ROLE_FILE_MAX_BYTES,
    read_connection_records,
    read_role_document,
    read_role_file,
)
from fsm_llm.core.verify.roles import RoleFacts, ToolFacts, read_facts
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolAnnotations, ToolRegistry
from tests.state_shapes import raw_state
from tests.test_fsm_llm import role_overlay_corpus as roc
from tests.test_fsm_llm.test_role_catalog_rules import (
    CODES,
    _catalog_facts,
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


class TestRoleFileFormat:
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
    def test_too_many_names_are_refused(self, tmp_path: Path) -> None:
        names = {f"c{i}": _CONNECTION for i in range(257)}
        assert "256" in _refusal(tmp_path, {"connections": names})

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

    def test_a_document_nested_too_deeply_is_refused_not_crashed(
        self, tmp_path: Path
    ) -> None:
        text = '{"a":' * 30_000 + "1" + "}" * 30_000
        assert (
            _refusal(tmp_path, text) == "role file: the document is nested too deeply"
        )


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

    def test_a_catalog_error_is_in_load_errors_so_the_list_and_the_validate_route_agree(
        self,
    ) -> None:
        report = check_fsm(
            _one_role(model="ghost"), catalog=RoleFacts.from_dict(_catalog_facts())
        )
        assert any("ghost" in m for m in report.load_errors)


def _state(sid: str, **fields: Any) -> dict[str, Any]:
    return raw_state({"id": sid, "description": sid, "purpose": sid, **fields})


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

    def test_a_state_with_no_role_has_no_key_not_a_none(self) -> None:
        for body in (_chat(None, roles=False), _chat(None, roles=True)):
            api, cid = self._api(body)
            state = _snapshot(api, cid)["current_state"]
            assert "role" not in state
            assert set(state) == {"id", "description", "purpose", "is_terminal"}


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


_FLAGS = {"requires_approval": False, "read_only": True, "open_world": None}


def _codes(report) -> list[str]:
    return [f.code for f in report.findings if f.code in CODES]


class TestAllowListFacts:
    """Step 39.9 (C-04): the facts of ``fsm-llm-meta --allow-roles`` are what a builder may write,
    not a host catalog: the catalog rules judge nothing against them."""


class TestFactsNames:
    """Step 39.9 (C-07): a name no role can carry is refused by ``from_dict`` as the role file
    refuses it, in one line that names the kind and the position and never the name."""
