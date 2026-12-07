"""The enumerated differences between a graph run and the handler path of the same pattern (plan 984b4c50, D-002).

A graph twin sends the scripted model the same requests as the handler path except for a closed list of
named differences. ``explain(handler_request, graph_request)`` names the differences it finds between
ONE pair of requests and returns them as a set of kinds; anything it cannot explain is the kind
``unexplained``, so a test that pins the expected kinds of a row fails on a difference outside the list.

The kinds (the only ones ``explain`` ever returns besides ``unexplained``):

- ``trace_timestamp``: a handler ``agent_trace`` entry carries the wall-clock ``timestamp`` of its
  ``AgentStep``; a graph entry is built by ``obj`` and an expression has no clock.
- ``memory_timestamp``: a handler ``episodic_memory`` entry (reflexion) carries the ``timestamp`` of its
  ``ReflexionMemory``; a graph entry is built by ``obj``, with the same keys and no clock (the same cause
  as ``trace_timestamp``, in the context an extraction or a reply prompt shows).
- ``call_result_visible``: the uniform record a ``call`` state writes under its ``result_key`` shows in
  the context of a reply prompt; the handler path has no such key and ``set``/``clear`` may not hide one.
- ``timeout_sentence``: the handler path writes the registry's failure text of a timed-out tool (the
  timeout value and the "may still be running" sentence); a graph holds only the closed reason
  ``tool_timeout`` of the record and writes one fixed sentence.
- ``context_key_order``: the same context keys with the same values in another order (the refusal keys of
  a denied call are written at another point of the turn).
- ``input_values_dropped`` (plan b6b24aef, D-001): a graph never writes the VALUES of a tool input into an
  observation, a trace entry or a refusal text; it writes the key names the call passed. The handler
  path's ``Input: {'x': '1'}`` is the graph's ``Input: your earlier tool_input (keys ['x'], values not
  repeated here)``, ``search({'x': '1'})`` is ``search(['x'])`` (an ``action``, a denied-call feedback, a
  ``refused_actions`` entry) and a trace entry's ``tool_input`` dict is its ``tool_input_keys`` list.
  Because the model no longer reads what it asked, the graph's denied-call feedback also ends in its own
  sentence (plan 791517ca, D-017); the handler's exact sentence is the only one read as that. Only a dict
  repr or JSON object with no nested braces and no escape is read; anything else is left as it is and so
  is ``unexplained``.
- ``counter_visible`` (plan b6b24aef, step 4): the stall counter ``no_tool_streak`` a graph keeps in the
  context (the handler path keeps its own inside the handler object). A typed-field extraction shows only the
  context keys it names, so only a request that shows the whole context shows it: the bulk extraction of
  the ``classification`` variant of react (``conclude`` clears the counter before the reply).
- ``approval_flag``: the value of the context key ``approval_required`` at one point of the run. The
  handler path's approval driver rewrites it at every ask; the graph's flagged call states set it to true
  when they are entered and nothing else touches it. Only a request that shows the whole context shows
  it (a bulk extraction, a reply); a run with no approver has no such key on either path.

Interface contract:

- ``explain(handler, graph) -> frozenset[str]``: ``handler`` and ``graph`` are the ``request`` dicts of
  ``pattern_runs`` (``run["texts"][i]["request"]``: normalised, JSON friendly). Equal requests give the
  empty set. Pure, never raises, never mutates its arguments.
- ``explain_run(handler_run, graph_run) -> dict[int, frozenset[str]]``: the kinds per request index, only
  for the indexes that differ; both runs must hold the same number of requests (``AssertionError``).

A kind is reported only when the request really shows it AND the request is equal once the kind is
undone, so one difference cannot hide another: the check ends with a comparison of what is left.
"""

from __future__ import annotations

import ast
import copy
import json
import re
from typing import Any

__all__ = ["KINDS", "explain", "explain_run"]

KINDS = frozenset(
    {
        "trace_timestamp",
        "memory_timestamp",
        "call_result_visible",
        "timeout_sentence",
        "context_key_order",
        "input_values_dropped",
        "counter_visible",
        "approval_flag",
    }
)

_CONTEXT_BLOCK = re.compile(
    r"(<current_context><!\[CDATA\[\n)(.*?)(\n\]\]></current_context>)", re.S
)
#: the failure text of a timed-out tool on the handler path (``ToolResult.summary``) and the fixed
#: sentence of a graph (the document ``recorded_failed`` state)
_HANDLER_TIMEOUT = re.compile(
    r"timed out after [0-9.]+ s; its outcome is unknown: it may still be running and its side "
    r"effects may still happen\. Do not assume it did not run"
)
_GRAPH_TIMEOUT = "stopped waiting; its outcome is unknown"
#: the last key of a ``ReflexionMemory`` entry as the ``Already extracted:`` JSON of an extraction prompt
#: shows it, inside the dumped request text (keys sorted there, so ``timestamp`` is last; the quotes are
#: escaped because the JSON is a string of the request)
_MEMORY_TIMESTAMP_TEXT = re.compile(r', \\"timestamp\\": \\"<ts>\\"')
#: the places a handler writes the VALUES of a tool input, in the flat text of a dumped request (a dict
#: repr has no nested braces and no backslash here: a value that has either is not read)
_REPR = r"(\{[^{}\\]*\})"
_OBSERVED_INPUT = re.compile(r"\| Input: " + _REPR + r" \| Result: ")
_CALL_AFTER_ACTION = re.compile(r'(\\*"action\\*": \\*")(\w+)\(' + _REPR + r"\)")
_CALL_DENIED = re.compile(
    r"(denied the call )(\w+)\("
    + _REPR
    + r"\)\. Do not repeat it; choose another tool or approach\."
)
#: what follows ``name([keys])`` in the denied-call feedback of a graph (plan 791517ca, D-017)
_GRAPH_DENIAL = (
    " made with your earlier tool_input. Do not repeat that same call: it counts as your tool "
    "selection and is closed. Choose none, unless another tool or different arguments are needed."
)
_CALL_REFUSED = re.compile(
    r"()(\w+)\(" + _REPR + r"\)(?=: was refused by the human approver)"
)
_TRACE_INPUT_TEXT = re.compile(
    r'(\\*"tool_input)(\\*": )(\{[^{}\\]*\})(?=, \\*"tool_status)'
)


def _keys_of(text: str) -> list[str] | None:
    """The key names of a dict repr or a JSON object written as *text*, or ``None`` (not read)."""
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None
    return [str(key) for key in value] if isinstance(value, dict) else None


def _drop_values_text(text: str) -> tuple[str, bool]:
    """*text* with every handler-path tool input value written as the graph writes it (and whether any was)."""
    changed = False

    def observed(found: re.Match[str]) -> str:
        nonlocal changed
        keys = _keys_of(found.group(1))
        if keys is None:
            return found.group(0)
        changed = True
        return (
            f"| Input: your earlier tool_input (keys {keys}, values not repeated here) "
            "| Result: "
        )

    def call(found: re.Match[str]) -> str:
        nonlocal changed
        keys = _keys_of(found.group(3))
        if keys is None:
            return found.group(0)
        changed = True
        return f"{found.group(1)}{found.group(2)}({keys})"

    def entry(found: re.Match[str]) -> str:
        nonlocal changed
        try:
            value = json.loads(found.group(3))
        except ValueError:
            return found.group(0)
        if not isinstance(value, dict):
            return found.group(0)
        changed = True
        return f"{found.group(1)}_keys{found.group(2)}{json.dumps(list(value))}"

    def denial(found: re.Match[str]) -> str:
        written = call(found)
        return written if written == found.group(0) else written + _GRAPH_DENIAL

    text = _OBSERVED_INPUT.sub(observed, text)
    for pattern in (_CALL_AFTER_ACTION, _CALL_REFUSED):
        text = pattern.sub(call, text)
    text = _CALL_DENIED.sub(denial, text)
    return _TRACE_INPUT_TEXT.sub(entry, text), changed


def _drop_trace_inputs(entries: Any) -> bool:
    """Rename ``tool_input`` (a dict) of each trace entry to ``tool_input_keys`` (its key list), in place."""
    changed = False
    if not isinstance(entries, list):
        return False
    for position, item in enumerate(entries):
        if isinstance(item, dict) and isinstance(item.get("tool_input"), dict):
            entries[position] = {
                ("tool_input_keys" if key == "tool_input" else key): (
                    list(value) if key == "tool_input" else value
                )
                for key, value in item.items()
            }
            changed = True
    return changed


def _context_of(request: dict[str, Any]) -> tuple[dict[str, Any], re.Match[str]] | None:
    prompt = request.get("system_prompt")
    if not isinstance(prompt, str):
        return None
    found = _CONTEXT_BLOCK.search(prompt)
    if found is None:
        return None
    try:
        context = json.loads(found.group(2))
    except ValueError:
        return None
    return (context, found) if isinstance(context, dict) else None


def _canonical(request: dict[str, Any], context: dict[str, Any] | None) -> str:
    """The request as text, its context block (when there is one) rendered in its own key order."""
    working = copy.deepcopy(request)
    if context is not None:
        found = _CONTEXT_BLOCK.search(working["system_prompt"])
        assert found is not None
        rendered = json.dumps(context, ensure_ascii=True)
        working["system_prompt"] = (
            working["system_prompt"][: found.start(2)]
            + rendered
            + working["system_prompt"][found.end(2) :]
        )
    return json.dumps(working, sort_keys=True, ensure_ascii=True)


def explain(handler: dict[str, Any], graph: dict[str, Any]) -> frozenset[str]:
    """The named differences between one handler request and one graph request (see the module)."""
    if handler == graph:
        return frozenset()
    kinds: set[str] = set()
    handler_text = json.dumps(handler, sort_keys=True, ensure_ascii=True)
    if _HANDLER_TIMEOUT.search(handler_text):
        kinds.add("timeout_sentence")
        handler_text = _HANDLER_TIMEOUT.sub(_GRAPH_TIMEOUT, handler_text)
    if _MEMORY_TIMESTAMP_TEXT.search(handler_text):
        kinds.add("memory_timestamp")
        handler_text = _MEMORY_TIMESTAMP_TEXT.sub("", handler_text)
    handler_text, dropped = _drop_values_text(handler_text)
    if dropped:
        kinds.add("input_values_dropped")
    handler = json.loads(handler_text)
    shown = handler.get(
        "context"
    )  # an extraction request carries the context it shows, as a dict
    if isinstance(shown, dict) and _drop_trace_inputs(shown.get("agent_trace")):
        kinds.add("input_values_dropped")
    if isinstance(shown, dict) and isinstance(shown.get("episodic_memory"), list):
        for entry in shown["episodic_memory"]:
            if isinstance(entry, dict) and "timestamp" in entry:
                del entry["timestamp"]
                kinds.add("memory_timestamp")
    handler_context = _context_of(handler)
    graph_context = _context_of(graph)
    h_data = handler_context[0] if handler_context else None
    g_data = copy.deepcopy(graph_context[0]) if graph_context else None
    if h_data is not None and g_data is not None:
        h_data = copy.deepcopy(h_data)
        if _drop_trace_inputs(h_data.get("agent_trace")):
            kinds.add("input_values_dropped")
        if "call_result" in g_data and "call_result" not in h_data:
            del g_data["call_result"]
            kinds.add("call_result_visible")
        if "no_tool_streak" in g_data and "no_tool_streak" not in h_data:
            del g_data["no_tool_streak"]
            kinds.add("counter_visible")
        if "approval_required" in g_data and g_data["approval_required"] != h_data.get(
            "approval_required", g_data["approval_required"]
        ):
            g_data["approval_required"] = h_data["approval_required"]
            kinds.add("approval_flag")
        for key, kind in (
            ("agent_trace", "trace_timestamp"),
            ("episodic_memory", "memory_timestamp"),
        ):
            entries = h_data.get(key)
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and "timestamp" in entry:
                        del entry["timestamp"]
                        kinds.add(kind)
        if list(h_data) != list(g_data) and h_data == g_data:
            kinds.add("context_key_order")
            g_data = {key: g_data[key] for key in h_data}
    left = _canonical(handler, h_data)
    right = _canonical(graph, g_data)
    if left != right:
        kinds.add("unexplained")
    return frozenset(kinds)


def explain_run(
    handler: dict[str, Any], graph: dict[str, Any]
) -> dict[int, frozenset[str]]:
    """``request index -> kinds`` of the requests that differ between two runs (``texts`` of a run)."""
    want, got = handler["texts"], graph["texts"]
    assert len(want) == len(got), f"{len(want)} handler requests against {len(got)}"
    found: dict[int, frozenset[str]] = {}
    for index, (a, b) in enumerate(zip(want, got, strict=True)):
        assert a["call"] == b["call"], f"request {index}: {a['call']} vs {b['call']}"
        kinds = explain(a["request"], b["request"])
        if kinds:
            found[index] = kinds
    return found
