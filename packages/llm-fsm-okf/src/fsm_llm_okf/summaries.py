"""``create_okf_tool``: capped concept summaries of a bundle, for a ``call`` state.

OKF text is untrusted third-party prose: a summary is control-stripped and capped, never
a body, and nothing a bundle names is executed. The tool is read-only and its description
is a module constant. Imports no subpackage and no provider SDK.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fsm_llm.text import capped_line, strip_unsafe_text
from fsm_llm.tools import ToolDefinition
from fsm_llm.tools.models import READ_ONLY_ANNOTATIONS
from fsm_llm_okf import OKFBundle
from fsm_llm_okf.constants import OKF_SUMMARY_MAX_ITEMS
from fsm_llm_okf.errors import OKFError

__all__ = ["create_okf_tool"]

OKF_CONCEPTS_DESCRIPTION = (
    "Summaries of the concepts of the knowledge bundle (id, type, title, description, "
    "flags): the best matches of a query, or the first ones by id."
)


def create_okf_tool(
    bundle: OKFBundle,
    *,
    name: str = "okf_concepts",
    max_items: int = OKF_SUMMARY_MAX_ITEMS,
    include_deprecated: bool = False,
) -> ToolDefinition:
    """Build the read-only tool that returns capped concept summaries of *bundle*.

    - A ``call`` state applies it and names where the list goes, for example
      ``{"target": "okf_concepts", "inputs": {"query": {"var": ["question", ""]}},
      "returns": {"okf_concepts": "value"}}`` (the default keeps a missing key from
      failing the call); give the tool to the host with ``API(tools=...)``.
    - The value is a list of at most ``max_items`` dicts ``{id, type, title,
      description, trust_claimed, flags}`` (JSON-native; strings control-stripped and
      capped; ``flags`` sorted from stale, draft, deprecated). NEVER a body.
    - Concepts: with a non-blank ``query``, the best ``bundle.search`` hits; else the
      first ``max_items`` by id. Deprecated ones only with ``include_deprecated``.
    - Raises ``OKFError`` at build time for ``max_items`` outside
      ``1..OKF_SUMMARY_MAX_ITEMS`` (never clamped) and for a bad tool name.
    """
    if not isinstance(max_items, int) or isinstance(max_items, bool):
        raise OKFError(f"max_items must be an int, got {max_items!r}")
    if not 1 <= max_items <= OKF_SUMMARY_MAX_ITEMS:
        raise OKFError(f"max_items must be 1..{OKF_SUMMARY_MAX_ITEMS}, got {max_items}")

    def summarize(query: Any = "") -> list[dict[str, Any]]:
        text = strip_unsafe_text(query[:1000]).strip() if isinstance(query, str) else ""
        if text:
            found = [c for c, _ in bundle.search(text, max_items, include_deprecated)]
        else:
            found = bundle.list(include_deprecated=include_deprecated)[:max_items]
        now = datetime.now(UTC)
        return [
            {
                "id": capped_line(c.id),
                "type": capped_line(c.type),
                "title": capped_line(c.display_title),
                "description": capped_line(c.description),
                "trust_claimed": c.trust.value,
                "flags": sorted(c.flags(now)),
            }
            for c in found
        ]

    try:
        return ToolDefinition(
            name=name,
            description=OKF_CONCEPTS_DESCRIPTION,
            parameter_schema={
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords to look for (empty for the first concepts).",
                    }
                },
                "required": [],
            },
            annotations=READ_ONLY_ANNOTATIONS,
            execute_fn=summarize,
        )
    except ValueError as error:
        raise OKFError(f"bad tool name {name!r}: {error}") from None
