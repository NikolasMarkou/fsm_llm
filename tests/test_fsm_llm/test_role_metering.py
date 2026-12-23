"""Metering of role connections (plan 32019baf, step 13).

A role that names a model is served by a connection of the host's ``RoleCatalog``: a second
interface with its own meter. Two readers must see it and one must not:

- ``RoleCatalog.usage()`` reports it (and ``built_interfaces()`` lists it, once per object);
- the usage fold of the event log (``usage_by_role``) groups a call by the ``role`` label of its
  ``llm/request`` (these rows fold hand-built events; the label of a real log is proven in
  ``test_event_log_role.py``);
- the API's own meter does NOT absorb a role call: ``api.llm_interface.usage()`` counts the base
  interface only, and the two sums are never added.
"""

from __future__ import annotations

from typing import Any

from fsm_llm import API, RoleCatalog
from fsm_llm.core.definitions import LLMUsage
from fsm_llm.llm.usage import _meter_of
from fsm_llm.testing import ScriptedLLM
from tests.state_shapes import raw_state


def _request(seq: int, role: Any = None, *, call_type: str = "response_generation"):
    event: dict[str, Any] = {
        "type": "llm/request",
        "seq": seq,
        "call_type": call_type,
        "purpose": "reply",
    }
    if role is not None:
        event["role"] = role
    return event


def _response(seq: int, request_seq: Any, tokens: int = 3, **extra: Any):
    return {
        "type": "llm/response",
        "seq": seq,
        "request_seq": request_seq,
        "call_type": "response_generation",
        "purpose": "reply",
        "prompt_tokens": tokens,
        "completion_tokens": tokens,
        "total_tokens": 2 * tokens,
        **extra,
    }


def _error(seq: int, request_seq: Any):
    return {
        "type": "provider/error",
        "seq": seq,
        "request_seq": request_seq,
        "call_type": "response_generation",
        "purpose": "reply",
    }


def _fail(llm: ScriptedLLM, kind: str = "extract") -> None:
    _meter_of(llm).record_error(kind)


class _Duck:
    """An interface with its own ``usage()`` and no ledger."""

    def __init__(self) -> None:
        self.errors = 0

    def usage(self) -> LLMUsage:
        return LLMUsage(errors=self.errors)


class TestBuiltInterfaces:
    def test_an_empty_catalog_lists_nothing(self) -> None:
        assert RoleCatalog().built_interfaces() == ()


def _fsm() -> dict[str, Any]:
    def state(sid: str, **fields: Any) -> dict[str, Any]:
        return raw_state({"id": sid, "description": sid, "purpose": sid, **fields})

    return {
        "name": "Meter",
        "description": "one plain state then one that wears a role with a model",
        "initial_state": "plain",
        "roles": {"ra": {"model": "conn_a", "persona": "Speaker A"}},
        "states": {
            "plain": state(
                "plain",
                response_instructions="Greet",
                field_extractions=[
                    {
                        "field_name": "name",
                        "field_type": "str",
                        "extraction_instructions": "the name",
                    }
                ],
                transitions=[
                    {
                        "target_state": "talk",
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
            "talk": state(
                "talk",
                role="ra",
                response_instructions="Talk",
                transitions=[
                    {
                        "target_state": "end",
                        "description": "never",
                        "conditions": [
                            {"description": "never", "logic": {"==": [1, 2]}}
                        ],
                    }
                ],
            ),
            "end": state("end", response_instructions="Bye"),
        },
    }


def _scripted(text: str) -> ScriptedLLM:
    return ScriptedLLM(extraction_data={"name": "Ada"}, default_response=text)


class TestARoleCallIsMeteredOnItsOwnConnection:
    def _walk(self) -> tuple[API, RoleCatalog, ScriptedLLM, ScriptedLLM]:
        base, conn = _scripted("base says"), _scripted("role says")
        catalog = RoleCatalog({"conn_a": conn})
        api = API.from_definition(_fsm(), llm_interface=base, roles=catalog)
        cid, _ = api.start_conversation()
        api.converse("I am Ada", cid)  # plain -> talk: the reply is the role's
        api.converse("more", cid)
        return api, catalog, base, conn


class TestARoleNameTheLoaderAcceptsIsAttributed:
    """The fold and the loader share ONE rule (``is_role_name``): a role named with a leading
    underscore, or 100 characters long, is a legal role and must not fall in the unattributed
    bucket (``ROLE_NAME_PATTERN`` is the narrower connection-name rule)."""
