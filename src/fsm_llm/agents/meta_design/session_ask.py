"""
``ask`` of a design session (plan 030aea07, step 19): ``AskMixin``.

``/ask QUESTION`` asks the model ONE question about the current draft and returns its answer as the
model's reading, with its label. It is a read: no version is added, nothing enters the history, the
requirements, the suggestions or the ideas, and the answer never reaches ``/fix`` or an edit.

Interface contract
------------------
``ask(question) -> DesignReply``
  ONE model call over the current draft (its spec text, else the drawn draft for a draft the builder
  cannot edit, so a read-only draft can be asked about), the checker's findings and the question,
  all as fenced data (``ask.ask_prompt``), plain text back (no response format). The reply is
  ``command`` and its text is ``ASK_LABEL``, the cleaned answer (``ask.clean_answer``: defanged,
  capped in words, characters and lines) and ``ASK_FOOTER``. No draft yet, an empty question, a
  question over ``ASK_QUESTION_CHARS``, an outage (``LLMResponseError``) and an answer with nothing
  in it are ``refused`` with a plain line and no change; the first two make no call. A model that is
  not configured raises ``ModelNotConfiguredError`` as an edit does. A draft longer than
  ``MetaDefaults.REFINE_ARTIFACT_CHARS`` is shown to the model as its drawing (at most
  ``show.MAX_SHOW_CHARS``) instead of its spec text.
"""

from __future__ import annotations

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.core.definitions import CompletionRequest, LLMResponseError

from .ask import (
    ASK_FOOTER,
    ASK_LABEL,
    ask_prompt,
    ask_refusal,
    clean_answer,
)
from .checks import plain
from .decompile import spec_text
from .history import DraftVersion
from .reply import DesignReply, ReplyKind
from .session_surface import NO_DRAFT, _SessionSurface
from .show import show_draft

__all__ = ["AskMixin"]

_FINDINGS_RENDER_CHARS = 1200
_NO_ANSWER = "The model gave no answer to read. Nothing was changed."


class AskMixin(_SessionSurface):
    """``ask`` of ``DesignSession``."""

    def ask(self, question: str) -> DesignReply:
        """Answer a question about the current draft; see the module contract."""
        current = self._history.current
        if current is None:
            return self._reply(NO_DRAFT, ReplyKind.REFUSED)
        # DECISION plan-2026-11-30T235344-030aea07/D-026
        # A question is a READ. Its answer is the model's reading of the draft, shown with its label
        # and never as the checker's verdict (a 27b once promised a confirmation e-mail nothing
        # sends): it adds no version, no history line, no requirement and no suggestion, and it is
        # never fed to /fix or an edit. The draft, the findings and the question are data between
        # fences. Do NOT route a question-looking message through here (D-004: a free-text line
        # after a build is a change request), do NOT carry the answer as a requirement or an idea
        # (model text outside the data fences, the D-018 leak) and do NOT call it a finding.
        refusal = ask_refusal(question)
        if refusal:
            return self._reply(refusal, ReplyKind.REFUSED)
        config = self._agent.meta_config
        llm = self._model()
        try:
            with self.progress.call("ask"):
                reply = llm.complete(
                    CompletionRequest(
                        messages=[
                            {
                                "role": "user",
                                "content": ask_prompt(
                                    current.kind,
                                    self._ask_draft(current),
                                    self._check_of(current).render(
                                        _FINDINGS_RENDER_CHARS
                                    ),
                                    question.strip(),
                                ),
                            }
                        ],
                        temperature=config.temperature,
                        max_tokens=config.max_tokens,
                    )
                )
        except LLMResponseError as e:
            return self._reply(
                f"The model could not be reached, so there is no answer: "
                f"{plain(str(e), 200)}",
                ReplyKind.REFUSED,
            )
        answer = clean_answer(reply.text or "")
        if not answer:
            return self._reply(_NO_ANSWER, ReplyKind.REFUSED)
        cut = " It was cut off at the token limit." if reply.truncated else ""
        return self._reply(
            f"{ASK_LABEL}\n\n{answer}\n\n{ASK_FOOTER}{cut}", ReplyKind.COMMAND
        )

    def _ask_draft(self, version: DraftVersion) -> str:
        """The draft as text for the model: its spec text when the builder can read it and it is
        short enough, else the drawing of the draft (defanged), which also serves a read-only one."""
        text = self._ask_spec_text(version)
        if text is None or len(text) > MetaDefaults.REFINE_ARTIFACT_CHARS:
            return show_draft(version.kind, version.artifact)
        return text

    def _ask_spec_text(self, version: DraftVersion) -> str | None:
        if version.kind == "fsm":
            spec, _ = self._fsm_spec(version)
            return spec_text(spec) if spec is not None else None
        text, _ = self._seed_text(version)
        return text
