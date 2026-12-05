"""The byte differential of the meta-builder with roles off (plan 32019baf, step 29, D-018).

``builder_bytes_corpus.py`` records the sha256 of every prompt, schema, response format, build
request, assembled document and judge verdict of a fixed corpus (replies that carry a ``roles``
key and a ``state.role`` included). The golden ``fixtures/builder_prompt_bytes.json`` was written
from a ``git archive`` of the PARENT commit (the one before the role seams existed), so equality
here proves a builder with ``roles=None`` is byte-identical to the one that never knew roles and
that a reply's roles are ignored like any unknown key.
"""

from __future__ import annotations

import re

from tests.test_fsm_llm_meta.builder_bytes_corpus import (
    GOLDEN_PATH,
    build_record,
    read_golden,
)


class TestRolesOffIsByteIdenticalToTheParent:
    def test_the_golden_names_a_parent_commit_and_a_corpus(self):
        golden = read_golden()

        assert re.fullmatch(r"[0-9a-f]{40}", golden["parent"])
        assert len(golden["cases"]) >= 60
        assert GOLDEN_PATH.read_bytes().endswith(b"}\n")

    def test_no_recorded_case_is_a_swallowed_error(self):
        """A case that raised is recorded as ``error:<class>``: a corpus that errors proves
        nothing (the first golden of this step had every ``run`` case erroring for want of a
        model name, and the digests of an error are equal on both sides)."""
        assert [
            n for n, v in read_golden()["cases"].items() if v.startswith("error:")
        ] == []
        assert [n for n, v in build_record().items() if v.startswith("error:")] == []

    def test_every_case_of_the_working_tree_equals_the_golden(self):
        golden = read_golden()["cases"]
        now = build_record()

        assert sorted(now) == sorted(golden)
        assert [name for name in now if now[name] != golden[name]] == []

    def test_the_corpus_holds_replies_that_carry_roles(self):
        names = set(read_golden()["cases"])

        assert {
            "assemble/roles-key",
            "assemble/roles-wrong-type",
            "assemble/roles-unknown-role",
            "judge/roles-key/True",
            "run/2-roles-key",
        } <= names
