"""Registration, ending and teardown of instances of ``InstanceManager``, and the one
thread start and stop of a background run (an agent, a Steps run).

Eviction, ``api.close()`` and a thread join always run outside ``_lock``.
"""

from __future__ import annotations

import contextlib
import threading
from typing import Any

from fsm_llm.llm.usage import add_usage
from fsm_llm.logging import logger

from ..collector import EventCollector
from ..constants import (
    ACTIVE_AGENT_STATUSES,
    EVENT_INSTANCE_DESTROYED,
    EVENT_INSTANCE_LAUNCHED,
    MAX_ROOM_ATTEMPTS,
    TERMINAL_STATUSES,
)
from ..exceptions import (
    MonitorCapacityError,
)
from .handlers import unregister_monitor_handlers
from .managed import (
    ManagedAgent,
    ManagedFSM,
    ManagedInstance,
    api_usage,
    catalog_usage,
    hosted_run,
)
from .surface import _InstanceSurface


class LifecycleMixin(_InstanceSurface):
    """Adding, ending and tearing down managed instances."""

    def _close_fsm_api(self, inst: ManagedFSM, instance_id: str) -> None:
        """End every live conversation of a manager-owned FSM API, then detach
        the global collector's handlers.

        Close before unregistering: ``api.close()`` fires END_CONVERSATION and an
        inactive handler records nothing.
        """
        api = inst.api
        try:
            for conversation_id in api.list_active_conversations():
                self._cache_ended_conversation(api, conversation_id, instance_id)
            api.close()
        except Exception as e:
            logger.debug(f"Failed to close FSM API of instance {instance_id}: {e}")
        finally:
            unregister_monitor_handlers(api, self._global_collector)

    def _register_instance(
        self,
        managed: ManagedInstance,
        collector: EventCollector,
        noun: str,
        **launched_data: Any,
    ) -> None:
        """Make room for ``managed``, add it with its collector and announce
        the launch.

        Callers build and validate everything that can fail before this, so a refused
        request never evicts the oldest finished instance. The capacity checks and the
        insert are one ``_lock`` hold while eviction (``_make_room``) stays outside it; a
        launch that finds its room taken makes room again, at most ``MAX_ROOM_ATTEMPTS``
        times.
        """
        instance_id = managed.instance_id
        for attempt in range(1, MAX_ROOM_ATTEMPTS + 1):
            self._make_room()
            with self._lock:
                if (
                    attempt < MAX_ROOM_ATTEMPTS
                    and len(self._instances) >= self._config.max_instances
                ):
                    continue  # another launch took the room: make it again, outside the lock
                self._check_instance_room()
                if hosted_run(managed) is not None:  # an agent or a Steps run
                    self._check_agent_capacity()
                self._instances[instance_id] = managed
                self._collectors[instance_id] = collector
            break
        self._emit_event(
            EVENT_INSTANCE_LAUNCHED,
            message=f"{noun} launched: {managed.label}",
            data={
                "instance_type": managed.instance_type,
                "instance_id": instance_id,
                **launched_data,
            },
        )
        logger.info(
            f"Launched {managed.instance_type} instance {instance_id}: {managed.label}"
        )

    # Start the thread BEFORE publishing it as `thread` (a published thread that is not alive reads as dead); a start that raises ends the instance, so no ghost run stays.
    def _start_thread(
        self, name: str, managed: ManagedInstance, target: Any, *args: Any
    ) -> None:
        """Run ``target(managed, *args)`` on the daemon thread of the run *managed* hosts."""
        run = hosted_run(managed)
        assert run is not None
        thread = threading.Thread(
            target=target,
            args=(managed, *args),
            name=f"{name}-{managed.instance_id}",
            daemon=True,
        )
        try:
            thread.start()
        except BaseException:
            with contextlib.suppress(KeyError):  # ended meanwhile by another caller
                self.end_instance(managed.instance_id)
            raise
        with self._lock:
            run.thread = thread

    def end_instance(self, instance_id: str) -> None:
        """End a managed instance (the ``end_*`` verb) and clean up resources."""
        # An FSM's usage is read ONCE, before the pop (it is still listed, so a metrics
        # read counts it through its own meter), and folded in the pop's scope: a read
        # between the two would see it twice or not at all. A launched FSM builds its
        # own interface, so the fold never repeats a live one; ``close`` folds nothing.
        with self._lock:
            listed = self._instances.get(instance_id)
        found = api_usage(listed.api) if isinstance(listed, ManagedFSM) else None
        # The role connections of its catalog are shared with the manager and the other
        # instances (still read, once, by a metrics read): they are folded only when this
        # was the last holder, and never twice with the API's own interface.
        roles = catalog_usage(listed.roles) if isinstance(listed, ManagedFSM) else []
        with self._lock:
            inst = self._instances.pop(instance_id, None)
            self._collectors.pop(instance_id, None)
            if inst is not None:
                if found is not None:
                    self._ended_usage = add_usage(self._ended_usage, found[1])
                if isinstance(inst, ManagedFSM) and not self._catalog_held(inst.roles):
                    for key, usage in roles:
                        if found is None or key != found[0]:
                            self._ended_usage = add_usage(self._ended_usage, usage)
                if isinstance(inst, ManagedAgent):
                    inst.cancel.cancel()
                    if inst.status in ACTIVE_AGENT_STATUSES:
                        inst.status = "cancelled"
                elif inst.status == "running":
                    inst.status = "completed"

        if inst is None:
            raise KeyError(f"Instance not found: {instance_id}")

        self._teardown(inst, join_agent=True)
        self._emit_event(
            EVENT_INSTANCE_DESTROYED,
            message=f"Instance destroyed: {inst.label}",
            data={
                "instance_type": inst.instance_type,
                "instance_id": instance_id,
            },
        )

    def _teardown(self, inst: ManagedInstance, *, join_agent: bool) -> None:
        """Release what an instance holds: signal its background run, then end an
        FSM's conversations. ``end_instance`` and ``close`` share it; only
        ``end_instance`` waits for the thread."""
        run = hosted_run(inst)
        if run is not None:
            # The token is set BEFORE the conversations are ended and the run reads it between steps only: a call in flight is not interrupted, so bound the wait with a short join.
            run.cancel.cancel()
            if join_agent and run.thread is not None and run.thread.is_alive():
                run.thread.join(timeout=1.5)
                if run is inst and run.thread.is_alive():
                    logger.warning(
                        f"Agent {inst.instance_id} did not stop within timeout "
                        "after cancellation; background thread still running"
                    )
        if isinstance(inst, ManagedFSM):
            # End every conversation while the global handlers are still
            # active, then detach them (see ``_close_fsm_api``).
            self._close_fsm_api(inst, inst.instance_id)

    def _make_room(self) -> None:
        """Keep at most ``max_instances`` instances: evict the oldest
        finished ones, and refuse a launch when everything is still active."""
        with self._lock:
            excess = len(self._instances) + 1 - self._config.max_instances
            if excess <= 0:
                return
            finished = sorted(
                (
                    inst
                    for inst in self._instances.values()
                    if inst.status in TERMINAL_STATUSES
                ),
                key=lambda i: i.created_at,
            )
            victims = [i.instance_id for i in finished[:excess]]
        for victim in victims:
            try:
                self.end_instance(victim)
            except KeyError:
                pass
        self._check_instance_room()

    def _check_instance_room(self) -> None:
        """Refuse a launch when ``max_instances`` instances are listed."""
        with self._lock:
            if len(self._instances) >= self._config.max_instances:
                raise MonitorCapacityError(
                    f"{len(self._instances)} instances are active "
                    f"(max_instances={self._config.max_instances}); destroy one first"
                )
