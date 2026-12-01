"""
``suggest_more`` and ``apply_idea`` of a design session (plan 030aea07, step 18): ``IdeasMixin``.

``/suggest more`` asks the model ONCE for ideas beyond what the checker found and shows the ones that
pass ``ideas.filter_ideas`` as a numbered list labelled the model's opinion. Nothing is applied: an
idea becomes a change only when the user names it with ``/apply N`` (``apply_idea``), and then it is
ONE ordinary change request through the same edit path as free text (the op lane for an FSM,
``refine`` for a workflow or agent).

Interface contract
------------------
``suggest_more() -> DesignReply``
  ONE model call over the current draft (its spec text, the requirement lines and the checker's
  suggestions as fenced data, ``ideas.ideas_prompt``). No draft, a draft the builder cannot edit
  (an idea could not be applied) and a draft too long to show are ``refused`` with no call. An
  outage (``LLMResponseError``) and an answer that holds no list of ideas are ``refused`` with a
  plain line and the ideas of before are kept; a list that the filter empties is a ``command`` reply
  that says so in one sentence. Otherwise the reply is ``command``: the numbered ideas, each with its
  reason, the measured-rate note ``IDEAS_NOTE`` and the line ``/apply N`` that makes one a change.
  The ideas are held with the version OBJECT they were made for and are shown (``snapshot().ideas``)
  only while it is the current version; a new version, an undo to another one or a second call
  replaces them. They never enter ``suggestions``, ``/fix all`` or a requirement. A model that is
  not configured raises ``ModelNotConfiguredError`` as an edit does.
``apply_idea(number) -> DesignReply``
  the idea ``number`` of the CURRENT version as ONE edit whose change text is ``IDEA_HEAD`` plus the
  idea text, source ``idea``; the version carries ``IDEA_CARRY`` as its requirement, never the
  idea text (D-024). The reply names the idea, tells the outcome of the edit as a free-text change
  does and re-states the check result. A number that is not there, no ideas for this version and no
  draft are ``refused`` with no model call.
``ideas_of(version) -> list[dict]``
  the ideas held for ``version`` as wire dicts (``{number, text, why, label}``); empty unless
  ``version`` is the one they were made for.
``IDEA_HEAD``, ``IDEA_CARRY``
  code's own words: the lead of the change text and the requirement line a later change carries.
"""

from __future__ import annotations

import json
from typing import Any

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.core.definitions import CompletionRequest, LLMResponseError

from .checks import plain
from .decompile import spec_text
from .history import DraftVersion
from .ideas import (
    IDEAS_FORMAT,
    IDEAS_NOTE,
    IdeaResult,
    draft_names,
    filter_ideas,
    ideas_prompt,
    parse_ideas,
)
from .reply import DesignReply, ReplyKind
from .session_fix import FixMixin
from .session_surface import NO_DRAFT, count
from .suggest import suggestions_from

__all__ = ["IDEA_CARRY", "IDEA_HEAD", "IdeasMixin"]

IDEA_HEAD = "Make this change to the draft and change nothing else: "
# What a later change carries as the requirement of an applied idea: code's own line, never the
# text of the idea (model-written text must not reach a ``<requirement>``, D-024).
IDEA_CARRY = "Applied an idea the user chose from the model's suggestions."
_LISTED_CHARS = 2000
_HEAD_CHARS = 300
_NONE_KEPT = (
    "The model had no idea that the checks kept: there is nothing here beyond what the "
    "checker already lists."
)


class IdeasMixin(FixMixin):
    """``suggest_more`` and ``apply_idea`` of ``DesignSession``."""

    def suggest_more(self) -> DesignReply:
        """Ask for ideas beyond the checker's list; see the module contract."""
        current = self._history.current
        if current is None:
            return self._reply(NO_DRAFT, ReplyKind.REFUSED)
        seen = self._ideas_seed(current)
        if isinstance(seen, str):
            return self._reply(
                f"No ideas were asked for: the builder cannot edit this draft, so it "
                f"could not apply one ({seen}).",
                ReplyKind.REFUSED,
            )
        shown = spec_text(seen) if isinstance(seen, dict) else seen[0]
        if len(shown) > MetaDefaults.REFINE_ARTIFACT_CHARS:
            return self._reply(
                f"No ideas were asked for: the draft is {len(shown)} characters and "
                f"the model is shown at most {MetaDefaults.REFINE_ARTIFACT_CHARS}.",
                ReplyKind.REFUSED,
            )
        spec = seen if isinstance(seen, dict) else seen[1]
        listed = suggestions_from(self._check_of(current))
        config = self._agent.meta_config
        llm = self._model()
        try:
            with self.progress.call("ideas"):
                reply = llm.complete(
                    CompletionRequest(
                        messages=[
                            {
                                "role": "user",
                                "content": ideas_prompt(
                                    current.kind, shown, current.requirements, listed
                                ),
                            }
                        ],
                        response_format=IDEAS_FORMAT,
                        temperature=config.temperature,
                        max_tokens=config.max_tokens,
                    )
                )
        except LLMResponseError as e:
            return self._reply(
                f"The model could not be reached, so there are no ideas: "
                f"{plain(str(e), 200)}",
                ReplyKind.REFUSED,
            )
        raw = parse_ideas(reply.text or "")
        if raw is None:
            cut = " It was cut off at the token limit." if reply.truncated else ""
            return self._reply(
                f"The model's answer could not be read as a list of ideas.{cut} "
                "Nothing was kept.",
                ReplyKind.REFUSED,
            )
        found = filter_ideas(raw, draft_names(current.kind, spec), listed)
        self._ideas = (current, found.ideas)
        return self._reply(_listing(found), ReplyKind.COMMAND)

    def apply_idea(self, number: int) -> DesignReply:
        """The idea ``number`` as one change; see the module contract."""
        current = self._history.current
        if current is None:
            return self._reply(NO_DRAFT, ReplyKind.REFUSED)
        held = self._ideas
        if held is None or held[0] is not current or not held[1]:
            return self._reply(
                "There are no ideas for this version: ask with /suggest more first.",
                ReplyKind.REFUSED,
            )
        if isinstance(number, bool) or not isinstance(number, int):
            return self._reply(
                f"An idea number is a whole number, not {plain(str(number), 30)!r}.",
                ReplyKind.REFUSED,
            )
        chosen = next((i for i in held[1] if i.number == number), None)
        if chosen is None:
            return self._reply(
                f"There is no idea {number} (the numbers are 1 to {len(held[1])}).",
                ReplyKind.REFUSED,
            )
        # DECISION plan-2026-11-30T235344-030aea07/D-024
        # A model's idea is a change only because the USER chose it by number: it is never added to
        # `suggestions` (so `/fix all` and the page's Fix all cannot apply it), never sent without
        # `/apply N`, and carried by later changes as code's own line (IDEA_CARRY), because its
        # text is model-written and `<requirement>` sits outside the data fences of every later
        # prompt (the same rule as D-018). Do NOT merge ideas into the checker's list, do NOT
        # apply one automatically after a build, and do NOT carry the idea text as a requirement.
        head = plain(f"Applying idea {chosen.number}: {chosen.text}", _HEAD_CHARS)
        edit = self._edit(IDEA_HEAD + chosen.text, source="idea", carry=IDEA_CARRY)
        return self._after(head, edit, what="change")

    def ideas_of(self, version: DraftVersion) -> list[dict[str, object]]:
        """The ideas held for ``version``; see the module contract."""
        held = self._ideas
        if held is None or held[0] is not version:
            return []
        return [i.as_dict() for i in held[1]]

    def _ideas_seed(
        self, version: DraftVersion
    ) -> dict[str, Any] | tuple[str, Any] | str:
        """What the ideas call shows: the compact spec dict of an FSM, ``(text, spec)`` of a workflow
        or agent, or the plain reason (a string) when the builder cannot edit the draft."""
        if version.kind == "fsm":
            spec, why = self._fsm_spec(version)
            return spec if spec is not None else why
        text, why = self._seed_text(version)
        if text is None:
            return why
        try:
            return text, json.loads(text)
        except ValueError:
            return text, None


def _listing(found: IdeaResult) -> str:
    left = f"{count(found.dropped, 'idea')} did not pass the checks"
    if not found.ideas:
        return _NONE_KEPT + (f" ({left}.)" if found.dropped else "")
    lines = [
        f"{i.number}. {i.text}" + (f" (why: {i.why})" if i.why else "")
        for i in found.ideas
    ]
    more = (
        f" {left} and {'is' if found.dropped == 1 else 'are'} not shown."
        if found.dropped
        else ""
    )
    return (
        f"More ideas, the model's opinion ({count(len(found.ideas), 'idea')}):\n"
        f"{chr(10).join(lines)[:_LISTED_CHARS]}\n{IDEAS_NOTE}{more}\n"
        "/apply N makes one of them a change request; nothing is applied until you choose."
    )
