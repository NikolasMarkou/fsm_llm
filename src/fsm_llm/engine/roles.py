"""``RoleCatalog``: the host's objects behind the names a role uses.

Design record ``docs/agents_in_fsm.md``. A definition
holds NAMES (``Role.model``, ``Role.tools``, ``Role.approval``) and a role authorizes nothing;
the catalog is where authority lives, and it is host code. It gives a connection name an
``LLMInterface``, a tool name a definition in one ``ToolRegistry`` (the superset a role may
narrow) and an approval name a ``HumanInTheLoop``. The host hands it to ``API(roles=)``,
``FSMManager(roles=)`` or ``MessagePipeline(roles=)`` (checked by ``check_roles``); ``API``
refuses a definition it cannot serve by the rules of ``core/verify/roles.py``
(``engine/api/helpers.py`` ``_require_roles``).

Interface contract:

- ``RoleCatalog(connections=None, *, tools=None, approvals=None)``: ``connections`` maps a name to
  an ``LLMInterface`` or to a zero-argument FACTORY returning one. A connection or approval name
  must match ``ROLE_NAME_PATTERN`` (``ValueError``; a provider model id such as ``ollama_chat/m``
  is refused as in a ``Role``), a wrong type is a ``TypeError``. The mappings are copied; the
  ``tools`` registry is the host's live object (a tool registered later is seen by the next
  ``facts()``); ``approvals`` is a read-only view.
- ``interface(name) -> LLMInterface``: a given interface is returned as is. A factory is called
  ONCE, lazily, at the first use of its name under the lock of THAT name, and its result is cached
  (one factory behind two names is two interfaces). A factory may ask for ANOTHER connection; one
  that asks for its own name on its own thread gets an ``FSMError`` naming it, and a wait for a
  factory another thread runs ends after ``ROLE_FACTORY_WAIT_SECONDS`` with an ``FSMError`` (two
  factories that ask for each other end there) and nothing stays held. An unknown name is a
  ``MissingExecutorError`` (a ``ValueError`` too, ``details`` ``connection`` and ``known``). A
  factory that raised or returned a non-interface is an ``FSMError`` naming the connection and the
  exception CLASS only, raised ``from None``: a factory closes over credentials and a provider
  error may quote them. A failed factory caches nothing. ``KeyboardInterrupt`` and ``SystemExit``
  pass through.
- ``facts() -> dict``: a FROZEN plain-data contract, built fresh, JSON-serializable, ordered by
  name, read duck-typed by ``core.verify.roles`` and by ``RoleFacts``::

      {"connections": ["name", ...],
       "tools": {"tool_name": {"requires_approval": bool,
                               "read_only": bool | None, "open_world": bool | None}},
       "approvals": {"name": "flagged" | "policy" | "none"}}

  ``None`` is unannotated (not ``False``); ``tools`` is ``{}`` with no registry. The approval mode
  is DERIVED from the object: a policy gives ``policy`` (the host's predicate decides),
  a callback and no policy ``flagged``, neither ``none``.
- ``built_interfaces() -> tuple[LLMInterface, ...]``: the interfaces built so far, one per distinct
  OBJECT, in order of first use; a snapshot read under the leaf lock, never behind a factory.
- ``usage() -> LLMUsage``: the sum of ``usage()`` of ``built_interfaces()``, one count per
  object (an interface under two names, or also the API's own, counts once). An interface with no
  ``usage()``, a raising one, or a non-``LLMUsage`` result contributes nothing; ``reset_usage()`` is
  never called. ``by_role`` is empty: a connection is not a role, the split is the event log's.
- ``check_roles(value) -> RoleCatalog | None``: the one check of the ``roles=`` argument.
- ``AmbientRole`` and ``ambient_role(name, role, catalog, outer=None)``: the role of a ``call`` state
  as it travels with the frame that call pushes (the ambient role, design record
  ``docs/agents_in_fsm.md``): persona, instructions and connection NAME for the prompt and the
  model of the frame's conversation states, the tool names the frame may resolve (``None``: the
  host binding) and the approvers of its tool calls, read from the HOST catalog. ``outer`` is the
  ambient role of the frame that holds the call: tools are the intersection (never wider), the
  approvers add up (outermost first: every one of them must grant), and text and connection of the
  inner role win when set.
  ``FSMError`` when the catalog cannot give what the role names.

Threads: one lock PER connection name (made at construction) and one short LEAF table lock held
only for the small dicts, never across a factory call, so ``usage()``, ``built_interfaces()`` and
the cached read never wait behind a factory. A factory runs on the calling thread, which may be
the event loop thread (a slow factory blocks it). Concurrent first uses of one name call the
factory once.

Import rule: ``tools`` and ``policy`` are imported inside ``__init__`` only when a registry or an
approval is given, so ``import fsm_llm`` loads neither (``test_import_laziness.py``,
``test_role_catalog.py``). ``fsm_llm.RoleCatalog`` is the public name.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import ROLE_FACTORY_WAIT_SECONDS
from fsm_llm.core.definitions import FSMError, LLMUsage, MissingExecutorError
from fsm_llm.core.definitions.role import (
    ROLE_APPROVAL_MODE_FLAGGED,
    ROLE_APPROVAL_MODE_NONE,
    ROLE_APPROVAL_MODE_POLICY,
    ROLE_NAME_PATTERN,
    Role,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.llm.usage import add_usage

if TYPE_CHECKING:
    from fsm_llm.policy import HumanInTheLoop
    from fsm_llm.tools import ToolRegistry

__all__ = ["AmbientRole", "RoleCatalog", "ambient_role", "check_roles"]

_NAME = re.compile(ROLE_NAME_PATTERN)


def _checked_names(mapping: Any, what: str) -> dict[str, Any]:
    """A copy of *mapping* whose keys all match ``ROLE_NAME_PATTERN`` (``ValueError`` if not)."""
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{what} must be a mapping of name to object")
    copy: dict[str, Any] = {}
    for name, value in mapping.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(
                f"{what} name {name!r} must match {ROLE_NAME_PATTERN} (a letter first, at most "
                "64 characters, no '/' or ':', so a provider model id is not a name)"
            )
        copy[name] = value
    return copy


# DECISION plan-2026-12-04T145454-32019baf/D-010
# the mode of an approval is DERIVED from the object (policy, else
# callback, else none), never declared beside it: a declared mode could disagree with the
# object and the static check would trust the claim. Do NOT add an `all` mode (no static check
# can prove a predicate approves every call) and do NOT let the catalog build an approver.
def _approval_mode(approval: HumanInTheLoop) -> str:
    """The mode of an approval object, read from what it holds (see the module contract)."""
    if approval.has_approval_policy:
        return ROLE_APPROVAL_MODE_POLICY
    if approval.has_approval_callback:
        return ROLE_APPROVAL_MODE_FLAGGED
    return ROLE_APPROVAL_MODE_NONE


def _hint(value: Any) -> bool | None:
    """A tool hint as ``True``, ``False`` or ``None`` (anything else is unannotated)."""
    return value if isinstance(value, bool) else None


class RoleCatalog:
    """The host's connections, tools and approvals behind the names of a definition's roles.

    See the module docstring for the interface contract, the ``facts()`` shape and the lock.
    """

    def __init__(
        self,
        connections: Mapping[str, LLMInterface | Callable[[], LLMInterface]]
        | None = None,
        *,
        tools: ToolRegistry | None = None,
        approvals: Mapping[str, HumanInTheLoop] | None = None,
    ) -> None:
        sources = _checked_names(
            {} if connections is None else connections, "connection"
        )
        self._built: dict[str, LLMInterface] = {}
        self._factories: dict[str, Callable[[], LLMInterface]] = {}
        for name, source in sources.items():
            if isinstance(source, LLMInterface):
                self._built[name] = source
            elif callable(source):
                self._factories[name] = source
            else:
                raise TypeError(
                    f"connection {name!r} must be an LLMInterface or a zero-argument factory, "
                    f"not {type(source).__name__}"
                )
        self._names = tuple(sorted(sources))
        # one lock per factory name (fixed here, so the dict is never mutated) and a short leaf
        # table lock for the dicts that change: see the module docstring
        self._name_locks = {name: threading.Lock() for name in self._factories}
        self._table_lock = threading.Lock()
        self._builder: dict[
            str, int
        ] = {}  # name -> ident of the thread running its factory

        if tools is not None:
            from fsm_llm.tools import ToolRegistry

            if not isinstance(tools, ToolRegistry):
                raise TypeError(
                    f"tools must be a ToolRegistry, not {type(tools).__name__}"
                )
        self.tools: ToolRegistry | None = tools

        checked = _checked_names({} if approvals is None else approvals, "approval")
        if checked:
            from fsm_llm.policy import HumanInTheLoop

            for name, approval in checked.items():
                if not isinstance(approval, HumanInTheLoop):
                    raise TypeError(
                        f"approval {name!r} must be a HumanInTheLoop, "
                        f"not {type(approval).__name__}"
                    )
        self.approvals: Mapping[str, HumanInTheLoop] = MappingProxyType(checked)

    def interface(self, name: str) -> LLMInterface:
        """The interface of connection *name*, built on first use (see the module docstring)."""
        built = self._built.get(name) if isinstance(name, str) else None
        if built is not None:
            return built
        if not isinstance(name, str) or name not in self._factories:
            raise MissingExecutorError(
                f"role connection {name!r} is not in the catalog",
                details={"connection": name, "known": list(self._names)},
            )
        me = threading.get_ident()
        if self._builder.get(name) == me:
            # this thread is already inside the factory of `name` (the entry is only ever written
            # by the thread it names, so the read needs no lock): waiting would be forever
            raise FSMError(
                f"the factory of role connection {name!r} asked the catalog for {name!r} "
                "again: a factory must not ask for its own connection",
                {"connection": name, "error_type": "reentry"},
            )
        # DECISION plan-2026-12-04T145454-32019baf/D-030
        # one lock per connection NAME and a BOUNDED wait (B-05). A factory may
        # ask for another connection, so one catalog-wide lock would deadlock on that re-entry, and a
        # waits-for graph is more machinery than the case needs: own-name re-entry on the same thread is
        # an FSMError (above) and any other cycle ends after ROLE_FACTORY_WAIT_SECONDS with an FSMError.
        # Do NOT use one catalog lock or an unbounded `acquire()`: a cycle would hang a turn.
        lock = self._name_locks[name]
        if not lock.acquire(timeout=ROLE_FACTORY_WAIT_SECONDS):
            # another thread has run the factory of `name` for the whole bound: two factories
            # that ask for each other, or a factory stuck for good
            raise FSMError(
                f"role connection {name!r} is still being built by another thread after "
                f"{ROLE_FACTORY_WAIT_SECONDS:g} seconds: factories that ask for each other "
                "cannot be served",
                {"connection": name, "error_type": "wait_timeout"},
            )
        try:
            built = self._built.get(name)
            if built is not None:
                return built
            with self._table_lock:
                self._builder[name] = me
            try:
                try:
                    made = self._factories[name]()
                except Exception as exc:
                    raise self._failed(name, exc) from None
                if not isinstance(made, LLMInterface):
                    raise FSMError(
                        f"the factory of role connection {name!r} returned "
                        f"{type(made).__name__}, not an LLMInterface",
                        {"connection": name, "error_type": type(made).__name__},
                    )
                with self._table_lock:
                    self._built[name] = made
                return made
            finally:
                with self._table_lock:
                    self._builder.pop(name, None)
        finally:
            lock.release()

    @staticmethod
    def _failed(name: str, exc: Exception) -> FSMError:
        # `from None` at the raise: the message and cause of a factory error may quote a credential
        return FSMError(
            f"the factory of role connection {name!r} failed ({type(exc).__name__})",
            {"connection": name, "error_type": type(exc).__name__},
        )

    def facts(self) -> dict[str, Any]:
        """Plain data for the catalog rules: names, tool flags and approval modes."""
        tools: dict[str, dict[str, Any]] = {}
        if self.tools is not None:
            for tool in sorted(self.tools.list_tools(), key=lambda t: t.name):
                tools[tool.name] = {
                    "requires_approval": bool(tool.requires_approval),
                    "read_only": _hint(tool.annotations.read_only),
                    "open_world": _hint(tool.annotations.open_world),
                }
        return {
            "connections": list(self._names),
            "tools": tools,
            "approvals": {
                name: _approval_mode(self.approvals[name])
                for name in sorted(self.approvals)
            },
        }

    def built_interfaces(self) -> tuple[LLMInterface, ...]:
        """The interfaces built so far, one per distinct object (see the module docstring)."""
        distinct: dict[int, LLMInterface] = {}
        with self._table_lock:  # one copy of the dict, never behind a factory
            built = list(self._built.values())
        for llm in built:
            distinct.setdefault(id(llm), llm)
        return tuple(distinct.values())

    def usage(self) -> LLMUsage:
        """The summed usage of the interfaces built so far, one count per distinct object."""
        total: LLMUsage | None = None
        for llm in self.built_interfaces():
            read = getattr(llm, "usage", None)
            if not callable(read):
                continue
            try:
                one = read()
            except Exception:
                continue
            if isinstance(one, LLMUsage):
                total = add_usage(total, one)
        return total if total is not None else LLMUsage()


def check_roles(roles: Any) -> RoleCatalog | None:
    """Return *roles* when it is ``None`` or a ``RoleCatalog``, else raise ``TypeError``."""
    if roles is None or isinstance(roles, RoleCatalog):
        return roles
    raise TypeError(
        f"roles must be a RoleCatalog (or None), got {type(roles).__name__}: wrap "
        "the connections, tools and approvals in RoleCatalog(...)"
    )


@dataclass(frozen=True)
class AmbientRole:
    """The role a ``call`` state hands to the frame it pushes (see the module docstring)."""

    name: str
    persona: str | None = None
    instructions: str | None = None
    model: str | None = None
    tools: frozenset[str] | None = None
    approvers: tuple[Any, ...] = ()
    #: the budget the role gives the frame it was pushed with (read once, at the push)
    max_seconds: float | None = None
    #: the catalog that serves ``model`` when it is not the pipeline's own: a spawned run wears
    #: a role of its spawner, whose connections are the spawner's host's
    catalog: RoleCatalog | None = None

    def overlay(self, own: Role | None) -> Role:
        """The ``Role`` a conversation state of the frame speaks with: its OWN role field by field
        when it wears one (persona, instructions, connection, scope, all its own), else this."""
        if own is None:
            return Role(
                persona=self.persona, instructions=self.instructions, model=self.model
            )
        return own.model_copy(
            update={
                "persona": own.persona or self.persona,
                "instructions": own.instructions or self.instructions,
                "model": own.model or self.model,
            }
        )


def ambient_role(
    name: str,
    role: Role,
    catalog: RoleCatalog | None,
    outer: AmbientRole | None = None,
) -> AmbientRole:
    """The ambient role of the frame a call wearing *role* (*name* in the PARENT's table) pushes.

    Contract: reads the role from the parent's own definition (the caller's duty), never from a
    record. A connection or approval the *catalog* lacks, or a role that needs a catalog and
    got none, is an ``FSMError`` (``API`` construction refuses such a definition first, so this
    is the fail-closed backstop). ``tools`` narrows: with an *outer* role the result is the
    intersection, never wider. The approvers of an *outer* role are kept and the role's own is
    added to them (an inner role cannot loosen what encloses it)."""
    if role.model is not None:
        if catalog is None:
            raise FSMError(
                f"role '{name}' names the connection '{role.model}' and this API has no role "
                "catalog",
                {"role": name, "connection": role.model},
            )
    approvers = () if outer is None else outer.approvers
    if role.approval is not None:
        found = None if catalog is None else catalog.approvals.get(role.approval)
        if found is None:
            raise FSMError(
                f"role '{name}' names the approval '{role.approval}', which the role catalog "
                "does not hold",
                {"role": name, "approval": role.approval},
            )
        approvers = (*approvers, found)
    tools = None if role.tools is None else frozenset(role.tools)
    if outer is not None and outer.tools is not None:
        tools = outer.tools if tools is None else tools & outer.tools
    return AmbientRole(
        name=name,
        persona=role.persona or (None if outer is None else outer.persona),
        instructions=role.instructions
        or (None if outer is None else outer.instructions),
        model=role.model or (None if outer is None else outer.model),
        tools=tools,
        approvers=approvers,
        max_seconds=role.max_seconds,
        catalog=None if role.model or outer is None else outer.catalog,
    )
