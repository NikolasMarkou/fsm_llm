"""``WaveModel``: a scripted model whose fields and reply move by call number."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from tests import pattern_runs as R


class WaveModel(R.ScriptedModel):
    """A ``ScriptedModel`` whose fields and reply a scenario can move by call number.

    ``answers`` maps a field name to ``fn(n) -> value`` where ``n`` is how many times that field was asked
    (1 on the first ask); ``reply`` is ``fn(n) -> text`` for the n-th reply request. Every other field
    answers as ``ScriptedModel`` does, so a scenario states only what it changes.
    """

    def __init__(
        self,
        tool: str = "search",
        *,
        answers: Mapping[str, Callable[[int], Any]] | None = None,
        reply: Callable[[int], str] | None = None,
        **script: Any,
    ) -> None:
        super().__init__(tool, **script)
        self.answers = dict(answers or {})
        self.reply = reply
        self.replies = 0

    def extract_field(self, request: Any) -> Any:
        response = super().extract_field(request)
        fn = self.answers.get(request.field_name)
        if fn is None:
            return response
        return response.model_copy(
            update={"value": fn(self.counts[request.field_name])}
        )

    def generate_response(self, request: Any) -> Any:
        response = super().generate_response(request)
        self.replies += 1
        if self.reply is None:
            return response
        return response.model_copy(update={"message": self.reply(self.replies)})
