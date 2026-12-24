#!/usr/bin/env python
"""Check the form of CHANGELOG.md, or print the notes of one release.

    changelog_check.py check [--file PATH]
    changelog_check.py extract VERSION [--file PATH]

`check` judges `[Unreleased]`, or the newest release while `[Unreleased]` is empty. Findings are
`path:line: CODE: message`: CL001 a `## ` heading of another form, CL002 `###` headings out of
order or repeated, CL004 a wrong or missing `[Unreleased]:` compare reference, CL005 a breaking
marker that is not exactly `**BREAKING:**`, CL010 an unknown `###` heading.

Exit codes: 0 clean, 1 findings or a version with no notes, 2 usage error or an unreadable file.
Standard library only; reads files and writes none.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
HEADINGS = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security")

_SECTION = re.compile(
    r"^## \[(Unreleased|\d+\.\d+\.\d+)\](?: - \d{4}-\d{2}-\d{2}(?: \[YANKED\])?)?$"
)
_REFERENCE = re.compile(r"^\[[^\]]+\]:\s+\S")
_CODE = re.compile(r"(`+).+?\1", re.S)
_BREAKING = re.compile(r"\*\*[ \t]*breaking\b[^*\n]*\*\*", re.I)


def sections(lines: list[str]) -> list[tuple[int, str, list[str]]]:
    """Every `## ` section as (line number, version, body); the version is "" for a bad heading."""
    starts, fenced = [], False
    for index, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif line.startswith("## ") and not fenced:
            starts.append(index)
    end = len(lines)
    while end and (not lines[end - 1].strip() or _REFERENCE.match(lines[end - 1])):
        end -= 1
    found = []
    for start, stop in zip(starts, [*starts[1:], end], strict=True):
        match = _SECTION.match(lines[start].rstrip())
        found.append(
            (start + 1, match.group(1) if match else "", lines[start + 1 : stop])
        )
    return found


def findings(text: str) -> Iterator[tuple[int, str, str]]:
    lines = text.splitlines()
    parts = sections(lines)
    if not parts or parts[0][1] != "Unreleased":
        yield 1, "CL001", "the first section must be `## [Unreleased]`"
        return
    for number, version, _ in parts:
        if not version:
            yield number, "CL001", "write `## [X.Y.Z] - YYYY-MM-DD`"
    empty = not any(line.strip() for line in parts[0][2])
    number, _, body = parts[1] if empty and len(parts) > 1 else parts[0]
    ranks = []
    for offset, line in enumerate(body, number + 1):
        if not line.startswith("### "):
            continue
        name = line[4:].strip()
        if name not in HEADINGS:
            yield offset, "CL010", f"`### {name}` is none of {', '.join(HEADINGS)}"
            continue
        if ranks and HEADINGS.index(name) <= ranks[-1]:
            yield offset, "CL002", f"`### {name}` is repeated or out of order"
        ranks.append(HEADINGS.index(name))
    prose = _CODE.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), "\n".join(body))
    for match in _BREAKING.finditer(prose):
        if match.group() != "**BREAKING:**":
            line_number = number + 1 + prose.count("\n", 0, match.start())
            yield line_number, "CL005", "write the marker exactly `**BREAKING:**`"
    newest = next((version for _, version, _ in parts[1:] if version), None)
    if newest and not re.search(
        rf"^\[Unreleased\]: \S+/compare/v{re.escape(newest)}\.\.\.HEAD$", text, re.M
    ):
        yield 1, "CL004", f"`[Unreleased]:` must compare v{newest}...HEAD"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or read CHANGELOG.md.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="check the form of the changelog")
    extract = commands.add_parser("extract", help="print the notes of one release")
    extract.add_argument("version", help="0.13.0, v0.13.0 or Unreleased")
    for command in (check, extract):
        command.add_argument("--file", type=Path, default=DEFAULT_FILE)
    args = parser.parse_args(argv)
    try:
        text = args.file.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        print(f"cannot read {args.file}: {exc}", file=sys.stderr)
        return 2
    if args.command == "extract":
        wanted = args.version.removeprefix("v")
        bodies = {version: body for _, version, body in sections(text.splitlines())}
        notes = "\n".join(bodies.get(wanted, [])).strip("\n")
        if not notes.strip():
            print(f"no notes for [{wanted}] in {args.file}", file=sys.stderr)
            return 1
        print(notes)
        return 0
    found = sorted(findings(text))
    for number, code, message in found:
        print(f"{args.file.name}:{number}: {code}: {message}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
