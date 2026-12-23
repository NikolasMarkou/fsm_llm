"""``RoleCatalog``: the host's objects behind the names a role uses.

A definition holds NAMES (``Role.model``, ``Role.tools``, ``Role.approval``) and a role
authorizes nothing; the catalog is where authority lives, and it is host code. The host hands
it to ``API(roles=)``, ``FSMManager(roles=)`` or ``MessagePipeline(roles=)``; ``API`` refuses a
definition it cannot serve by the rules of ``core/verify/roles.py``.

Threads: one lock PER connection name and one short LEAF table lock held only for the small
dicts, never across a factory call, so ``usage()``, ``built_interfaces()`` and the cached read
never wait behind a factory. A factory runs on the calling thread, which may be the event loop
thread.

``tools`` and ``policy`` are imported inside ``__init__`` only when a registry or an approval
is given, so ``import fsm_llm`` loads neither.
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


# The mode of an approval is derived from the object (policy, else callback, else none), never declared; no `all` mode, and the catalog builds no approver.
def _approval_mode(approval: HumanInTheLoop) -> str:
    """The mode of an approval object, read from what it holds."""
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

    ``connections`` maps a name to an ``LLMInterface`` or to a zero-argument FACTORY returning
    one. ``tools`` is the one ``ToolRegistry`` a role may narrow: the host's live object, so a
    tool registered later is seen. ``approvals`` maps a name to a ``HumanInTheLoop`` and is
    kept as a read-only view. A connection or approval name must match ``ROLE_NAME_PATTERN``
    (``ValueError``: a provider model id such as ``ollama_chat/m`` is not a name); a wrong
    type is a ``TypeError``.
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
        """The interface of connection *name*, built on first use.

        A given interface is returned as is. A factory is called ONCE, lazily, under the lock
        of THAT name, and its result is cached (one factory behind two names is two
        interfaces); a failed factory caches nothing. A factory may ask for ANOTHER
        connection.

        Raises ``MissingExecutorError`` for an unknown name, and ``FSMError`` when the factory
        raised or returned a non-interface (the error names the exception CLASS only: a
        provider error may quote a credential), when a factory asks for its own name, or when
        another thread still runs the factory after ``ROLE_FACTORY_WAIT_SECONDS``.
        """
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
        # One lock per connection name with a bounded wait; a catalog-wide lock or an unbounded acquire would hang a turn on a factory cycle.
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
        """Plain data for the catalog rules, built fresh, JSON-serializable, ordered by name::

            {"connections": ["name", ...],
             "tools": {"tool_name": {"requires_approval": bool,
                                     "read_only": bool | None, "open_world": bool | None}},
             "approvals": {"name": "flagged" | "policy" | "none"}}

        ``None`` is unannotated (not ``False``); ``tools`` is ``{}`` with no registry. The
        approval mode is DERIVED from the object: a policy gives ``policy``, a callback and
        no policy ``flagged``, neither ``none``.
        """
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
        """The interfaces built so far, one per distinct OBJECT, in order of first use."""
        distinct: dict[int, LLMInterface] = {}
        with self._table_lock:  # one copy of the dict, never behind a factory
            built = list(self._built.values())
        for llm in built:
            distinct.setdefault(id(llm), llm)
        return tuple(distinct.values())

    def usage(self) -> LLMUsage:
        """The summed usage of the interfaces built so far, one count per distinct object.

        An interface with no ``usage()``, a raising one or a non-``LLMUsage`` result
        contributes nothing; ``reset_usage()`` is never called.
        """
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
    """The role a ``call`` state hands to the frame it pushes.

    Persona, instructions and connection NAME for the conversation states of the frame, the
    tool names the frame may resolve (``None``: the host binding) and the approvers of its
    tool calls, outermost first: every one of them must grant.
    """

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

    The caller reads *role* from the parent's own definition, never from a record. *outer* is
    the ambient role of the frame that holds the call: ``tools`` are the intersection (never
    wider), the approvers of *outer* are kept and the role's own is added, and the text and
    connection of the inner role win when set. An approval the *catalog* lacks, or a role
    that names a connection with no catalog, is an ``FSMError`` (the fail-closed backstop of
    the check at ``API`` construction)."""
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
