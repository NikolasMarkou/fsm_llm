"""
Agent Skills: folders with a ``SKILL.md`` (YAML frontmatter plus markdown body).

The format layer, a layer package: ``catalog`` (the tolerant parser, bounded
loading, the progressive-disclosure catalog and confined reads), ``editing`` (the one
writer: byte-faithful reads, checks, saves and deletes of one file of a skill folder,
with a digest, plan f6945fe6 D-001) and ``cli`` (the ``fsm-llm-skills`` command). The
agents-side tools are ``fsm_llm.agents.agent_skills``. Skill text is untrusted prose:
content never raises (a defect becomes a ``SkillIssue``), nothing in a skill folder
is executed or imported, ``allowed-tools`` is reported, never enforced, the body is
never kept. A save writes only what the loader lists back.

Imports the kernel (``constants``, ``frontmatter``, ``security``, ``text``,
``cli_support``) and ``core`` only, never ``okf``, the engine or a subpackage.

This ``__init__`` is the one import surface of the package (a static ``__all__``);
a private name is imported from the module that defines it.
"""

from __future__ import annotations

from fsm_llm.core.definitions import SkillError

from .catalog import (
    AgentSkill,
    SkillCatalog,
    SkillIssue,
    SkillLimits,
    incomplete_note,
    load_skills,
    parse_skill_text,
    skipped_note,
)
from .editing import (
    check_skill_file,
    create_skill,
    delete_skill_file,
    read_skill_file,
    save_skill_file,
    skill_path,
)

__all__ = [
    "AgentSkill",
    "SkillCatalog",
    "SkillError",
    "SkillIssue",
    "SkillLimits",
    "check_skill_file",
    "create_skill",
    "delete_skill_file",
    "incomplete_note",
    "load_skills",
    "parse_skill_text",
    "read_skill_file",
    "save_skill_file",
    "skill_path",
    "skipped_note",
]
