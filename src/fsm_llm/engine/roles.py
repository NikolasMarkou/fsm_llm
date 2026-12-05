"""``RoleCatalog``: the host's objects behind the names a role uses.

Layer ``engine`` (plan 32019baf, step 7; design record ``docs/agents_in_fsm.md``). A definition
holds NAMES (``Role.model``, ``Role.tools``, ``Role.approval``) and a role authorizes nothing;
the catalog is where authority lives, and it is host code. It gives a connection name an
``LLMInterface``, a tool name a definition in one ``ToolRegistry`` (the superset a role may
narrow) and an approval name a ``HumanInTheLoop``. The host hands it to ``API(roles=)``,
``FSMManager(roles=)`` or ``MessagePipeline(roles=)`` (checked by ``check_roles``); ``API`` refuses
a definition it cannot serve (``engine/api/helpers.py`` ``_require_roles``, step 9) by the rules of
``core/verify/roles.py``.

Interface contract:

- ``RoleCatalog(connections=None, *, tools=None, approvals=None)``. ``connections`` maps a
  name to an ``LLMInterface`` or to a zero-argument FACTORY that returns one; ``tools`` is a
  ``ToolRegistry`` or ``None``; ``approvals`` maps a name to a ``HumanInTheLoop``. A connection
  or approval name must match ``ROLE_NAME_PATTERN`` (a name no role can write is dead, and a
  provider model id such as ``ollama_chat/m`` is refused here as it is in a ``Role``), else
  ``ValueError``; a wrong type is a ``TypeError``. The mappings are copied: editing the
  caller's dict afterwards changes nothing. ``tools`` and ``approvals`` (a read-only view)
  are readable attributes; the registry is the host's live object, so a tool registered after
  construction is seen by the next ``facts()`` call.
- ``interface(name) -> LLMInterface``: the interface of a connection. An interface given
  directly is returned as is. A factory is called ONCE, lazily, at the first use of its name,
  under the lock of THAT name, and the interface it built is cached (the same object every time,
  so one factory behind two names is two interfaces, and one interface behind two names is one).
  A factory may ask the catalog for ANOTHER connection (a "cheap" connection that falls back to
  the "strong" one): that name has its own lock. A factory that asks for its OWN name again, on
  the thread that is running it, gets an ``FSMError`` naming the connection (a clear error, not
  a wait for itself). Failures are ``MissingExecutorError`` (a ``ValueError`` too) for an unknown
  name, with ``details={"connection": name, "known": [...]}``, and ``FSMError`` for a factory
  that raised or returned a non-``LLMInterface``, naming the connection and the exception CLASS
  only: the message of the exception, its cause and the factory's closure never reach the
  error (a factory often closes over a credential, and a provider error may quote it), so the
  exception is raised ``from None``. A failed factory caches nothing; the next use calls it
  again. ``KeyboardInterrupt`` and ``SystemExit`` pass through.
- ``facts() -> dict``: a FROZEN plain-data contract, JSON-serializable, ordered by name, built
  fresh on every call, read by ``core.verify.roles`` (duck-typed) and by RoleFacts, the names-only facts
  object of the monitor and the builders::

      {"connections": ["name", ...],
       "tools": {"tool_name": {"requires_approval": bool,
                               "read_only": bool | None,
                               "open_world": bool | None}, ...},
       "approvals": {"name": "flagged" | "policy" | "none", ...}}

  ``requires_approval`` is ``ToolDefinition.requires_approval``; ``read_only`` and
  ``open_world`` are ``ToolDefinition.annotations.read_only`` and ``.open_world``
  (``ToolAnnotations``, the MCP hints) and ``None`` means unannotated, which is not the same as
  ``False``. ``tools`` is ``{}`` for a catalog with no registry. The approval mode is DERIVED
  from the object and never declared (D-010): a policy gives ``policy`` (the host's predicate
  decides, so no check can prove cover), a callback and no policy gives ``flagged`` (a tool's own
  ``requires_approval`` flag decides what is asked), an object holding neither gives ``none``
  (it can approve nothing); an absent entry is simply not in the map. The strings are the
  ``ROLE_APPROVAL_MODE_*`` constants of ``core.definitions.role``.
- ``built_interfaces() -> tuple[LLMInterface, ...]``: a snapshot of the interfaces built so far,
  one per distinct OBJECT (de-duplicated by ``id``, in connection order of first use), read
  under ``_table_lock`` for one copy of the dict (so a build on another thread cannot change it
  during the read, free-threaded builds included) and never behind a factory. A factory not yet called contributes nothing. The outage watch of
  ``settle`` (``runtime.usage.watch_provider_errors(..., more=)``) and ``usage()`` read it.
- ``usage() -> LLMUsage``: the sum of ``usage()`` of every interface built so far, ONE count
  per distinct interface OBJECT (de-duplicated by ``id``, so one interface under two names, or
  the API's own interface also given as a connection, counts once). A factory not yet called
  contributes nothing; an interface with no ``usage()``, one whose ``usage()`` raises and one
  that returns anything but an ``LLMUsage`` contribute nothing (a read-only meter never raises).
  Only ``usage()`` is called, never ``reset_usage()`` (that moves the owner's marker). The
  API's own meter is a different object and is not in this sum. ``by_role`` of the result is
  empty: a connection is not a role (two roles may share one), so the per-role split is the
  event log's (``runtime.usage.usage_by_role``), never this sum's.

Threads: there is one lock PER connection name (``_name_locks``, made at construction, never
changed) and one short table lock (``_table_lock``). The table lock is a LEAF: it is held only
for an access to the three small dicts (the built interfaces, the thread running each factory) and
never across a factory call, so a slow factory blocks nothing but the first use of its own name,
and ``usage()``, ``built_interfaces()`` and the cached read path never wait behind a factory. The
factory runs on the calling thread under the lock of its name, which may be the loop thread (a
slow factory blocks the loop). Concurrent first uses of one name call the factory once; the
others wait and get the same object, for at most ``ROLE_FACTORY_WAIT_SECONDS``: past that bound
the waiter gets an ``FSMError`` naming the connection and nothing stays held. A factory may ask
for another connection; two factories that ask for each other on two threads end by that bound,
so a connection must not depend on one that depends on it.

- ``check_roles(value) -> RoleCatalog | None``: the one check of the ``roles=`` argument of
  ``API``, ``FSMManager`` and ``MessagePipeline``: ``None`` or a ``RoleCatalog``, returned as is;
  anything else (a mapping of connections included) raises ``TypeError``.

Import rule: ``tools`` and ``policy`` are imported inside ``__init__`` only when a registry or an
approval is given, so ``import fsm_llm`` and ``import fsm_llm.engine.roles`` load neither
(``tests/test_fsm_llm_regression/test_import_laziness.py`` pins the first, ``test_role_catalog.py``
the second). ``fsm_llm.RoleCatalog`` is the public name.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import ROLE_FACTORY_WAIT_SECONDS
from fsm_llm.core.definitions import FSMError, LLMUsage, MissingExecutorError
from fsm_llm.core.definitions.role import (
    ROLE_APPROVAL_MODE_FLAGGED,
    ROLE_APPROVAL_MODE_NONE,
    ROLE_APPROVAL_MODE_POLICY,
    ROLE_NAME_PATTERN,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.llm.usage import add_usage

if TYPE_CHECKING:
    from fsm_llm.policy import HumanInTheLoop
    from fsm_llm.tools import ToolRegistry

__all__ = ["RoleCatalog", "check_roles"]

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
