"""Steps pipelines of ``InstanceManager``: save to the library and open for editing.

``PipelineMixin``: ``save_pipeline`` and ``open_pipeline`` (the run side is added by a later
step). The compile, the read-back and the tool rules are ``monitor.pipeline``'s; this mixin only
reads and writes the library with them.

Interface contract (both need a library, else ``LibraryNotConfiguredError``; both read the
registry, so call them from a worker thread):

- ``save_pipeline(name, description, cards) -> {name, presets, warnings}``: compiles the cards,
  refuses a tool the operator source cannot serve, checks every tool preset (V7 against the
  operator's own allow-list) and the FSM (``check_fsm`` with the input ``request``, no error),
  then writes the presets, the FSM and reloads the registry. A name that exists is replaced only
  when it is itself a Steps pipeline (``read_pipeline`` accepts it) and each preset file that
  exists is exactly a tool preset of that step; anything else is ``LibraryError`` ``exists``
  (409), naming why. ``ValueError`` (400) for a card the compiler or a check refuses.
- ``open_pipeline(name) -> {name, description, cards}``: ``read_pipeline`` of the stored FSM,
  or ``ValueError("not a Steps pipeline: ...")``; ``LibraryError`` for a name that is not there.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from fsm_llm.core.executable_library import load_executable_doc, save_executable
from fsm_llm.core.fsm_library import LibraryError, load_fsm, save_fsm
from fsm_llm.core.verify.check import check_fsm

from ..exceptions import LibraryNotConfiguredError
from ..pipeline import (
    check_preset,
    check_tool_steps,
    compile_pipeline,
    is_tool_preset,
    preset_policy,
    read_pipeline,
)
from .surface import _InstanceSurface

_REQUEST_INPUTS = ("request",)
# One lock for the check and the write of a save: two saves of one name must not both pass the
# "may I replace it" test and then write over each other's presets.
_SAVE_LOCK = threading.Lock()


def _stored(root: Any, load: Any, name: str) -> Any:
    """What ``load(root, name)`` reads, or ``None`` when nothing is stored under *name*."""
    try:
        return load(root, name)
    except LibraryError as e:
        if e.code == "not_found":
            return None
        raise


class PipelineMixin(_InstanceSurface):
    """Saving and opening Steps pipelines in the attached library."""

    def _library_root(self) -> Any:
        root = self._library
        if root is None:
            raise LibraryNotConfiguredError("library not configured")
        return root

    def open_pipeline(self, name: str) -> dict[str, Any]:
        """The cards of the saved pipeline *name* (see the module contract)."""
        root = self._library_root()
        fsm_data = load_fsm(root, name)
        return read_pipeline(
            name,
            fsm_data,
            lambda preset_id: load_executable_doc(root, preset_id),
            self.executable_registry(),
        )

    def save_pipeline(
        self, name: str, description: str, cards: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        """Compile and save a pipeline (see the module contract)."""
        root = self._library_root()
        registry, tools = self.executable_registry(), self.tools
        fsm, presets = compile_pipeline(name, description, cards, registry)
        name = fsm["name"]
        check_tool_steps(cards, tools)
        for preset_id, doc in presets.items():
            report = check_preset(doc, registry, tools)
            if report.errors:
                raise ValueError(f"{preset_id}: {report.errors[0]}")
        report = check_fsm(fsm, inputs=_REQUEST_INPUTS)
        if report.errors:
            raise ValueError(f"the pipeline does not load: {report.errors[0]}")
        warnings = list(report.warnings)
        with _SAVE_LOCK:
            stored = _stored(root, load_fsm, name)
            if stored is not None:
                try:
                    read_pipeline(
                        name,
                        stored,
                        lambda preset_id: load_executable_doc(root, preset_id),
                        registry,
                    )
                except ValueError as e:
                    raise LibraryError(
                        f"an FSM named {name} exists and cannot be replaced from Steps: {e}",
                        code="exists",
                    ) from e
            replaced = {}
            for preset_id in presets:
                found = _stored(root, load_executable_doc, preset_id)
                step = preset_id[len(name) + 1 :]
                if found is not None and not is_tool_preset(found, name, step):
                    raise LibraryError(
                        f"an executable named {preset_id} exists and is not a tool preset "
                        "of this step",
                        code="exists",
                    )
                replaced[preset_id] = found is not None
            reserved = self.library_reserved_ids()
            for preset_id, doc in presets.items():
                save_executable(
                    root,
                    preset_id,
                    doc,
                    **preset_policy(registry, tools),
                    reserved=reserved,
                    overwrite=replaced[preset_id],
                )
            result = save_fsm(
                root, name, fsm, overwrite=stored is not None, inputs=_REQUEST_INPUTS
            )
            warnings += result.warnings
        self.reload_executables()  # a saved preset is in the registry, as a non-frame
        return {"name": name, "presets": list(presets), "warnings": warnings}
