#!/usr/bin/env python
"""Print the public API of `fsm_llm`, one deterministic text, for `tests/fixtures/api_snapshot.txt`.

Run `.venv/bin/python scripts/api_snapshot.py` (stdout) or
`.venv/bin/python scripts/api_snapshot.py --write tests/fixtures/api_snapshot.txt` (`make
api-snapshot`). `tests/test_fsm_llm_regression/test_api_snapshot.py` compares
the stdout with the committed file, so a removed or renamed name in the
listed `__all__` lists, or a changed signature, model field, default or enum
member, fails the build until the file is regenerated and reviewed in the same
commit. Not covered: module functions outside `__all__`, `model_config`, the
values of plain constant classes, the contents of factory defaults and
property types.

Public means the names in the static `__all__` of the modules in `MODULES`,
plus the names listed in `EXPLICIT` for a module that has no `__all__`
(`core.verify.flow`, public by the AGENTS.md key-files row). `__version__` is left
out: the release version is pinned elsewhere and would force a regeneration
every release. The text is stable across Python 3.11 to 3.15, the environment,
the working directory and the hash seed: types are rendered by one formatter,
set defaults are sorted, classes are named by `__qualname__` only (so a later
module split does not change the file), and nothing prints an address.

A class is read through its MRO (`members`, `declared_bases`): the members of a
base whose name starts with `_` (a private mixin, from any package) or of a
`<Group>Mixin` of the same package (the first two dotted parts of `__module__`,
`package_of`) are listed under the class, an override beats the mixin's
version, and only the other bases are named in the class line. Any other base,
even one of the same package, stays a named base with its own entry. The rule
reads names only, so a mixin that moves to another module of its package
leaves the text unchanged.

Interface: `snapshot() -> str` (the whole text, ends with one newline) and
`main(argv) -> int` (0, or 2 on a usage error). An unimportable module raises.
Run it through the installed `fsm_llm` (an editable install is enough).
"""

from __future__ import annotations

import argparse
import enum
import importlib
import inspect
import re
import sys
import typing

MODULES = (
    "fsm_llm",
    "fsm_llm.core.codes",
    "fsm_llm.core.names",
    "fsm_llm.core.results",
    "fsm_llm.core.verify.executable",
    "fsm_llm.core.verify.flow",
    "fsm_llm.frontmatter",
    "fsm_llm.engine.context",
    "fsm_llm.engine.executables",
    "fsm_llm.core.definitions.executable",
    "fsm_llm.core.definitions.executable_instance",
    "fsm_llm.core.definitions.executable_pattern",
    "fsm_llm.core.definitions.schema",
    "fsm_llm.agents",
    "fsm_llm.eval",
    "fsm_llm.meta",
    "fsm_llm.reasoning",
    "fsm_llm.simulation",
    "fsm_llm.synthesis",
    "fsm_llm.testing",
    "fsm_llm.workflows",
    # the distributions of packages/
    "fsm_llm_design",
    "fsm_llm_monitor",
    "fsm_llm_okf",
    "fsm_llm_okf.agent_tools",
    "fsm_llm_okf.summaries",
    "fsm_llm_skills",
    "fsm_llm_skills.agent_tools",
)

# Modules with no `__all__`: the public names are listed here.
EXPLICIT = {
    "fsm_llm.core.verify.flow": (
        "FlowFinding",
        "analyze_data_flow",
        "analyze_liveness",
        "declared_available",
        "strongly_connected_components",
    ),
}

_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")
_TYPING = re.compile(r"\btyping\.")


def _t(a) -> str:
    """Render a runtime type object the same way on Python 3.11 to 3.15."""
    import collections.abc as cabc
    import types as _types

    if a is None or a is type(None):
        return "None"
    if a is Ellipsis:
        return "..."
    if isinstance(a, str):
        return a
    if isinstance(a, typing.ForwardRef):
        return a.__forward_arg__
    origin, args = typing.get_origin(a), typing.get_args(a)
    if origin is typing.Union or origin is getattr(_types, "UnionType", None):
        return " | ".join(_t(x) for x in args)
    if origin is typing.Literal:
        return "Literal[" + ", ".join(repr(x) for x in args) + "]"
    if origin is not None:
        name = getattr(origin, "__qualname__", repr(origin))
        if origin is cabc.Callable and args and isinstance(args[0], list):
            return f"Callable[[{', '.join(_t(x) for x in args[0])}], {_t(args[1])}]"
        return f"{name}[{', '.join(_t(x) for x in args)}]" if args else name
    if isinstance(a, type):
        return a.__qualname__
    return _ADDR.sub("", _TYPING.sub("", repr(a)))


def ann(a) -> str:
    if a is inspect.Parameter.empty:
        return ""
    return _t(a)


def default(v) -> str:
    if isinstance(v, (set, frozenset)):
        return "{" + ", ".join(sorted(repr(x) for x in v)) + "}"
    if isinstance(v, enum.Enum):
        return f"{type(v).__name__}.{v.name}"
    if callable(v) and hasattr(v, "__qualname__"):
        return v.__qualname__
    return _ADDR.sub("", repr(v))


def sig(obj) -> str:
    try:
        s = inspect.signature(obj)
    except (TypeError, ValueError):
        return "(...)"
    parts, star, prev = [], False, None
    for p in s.parameters.values():
        if (
            prev is not None
            and prev.kind is p.POSITIONAL_ONLY
            and p.kind is not p.POSITIONAL_ONLY
        ):
            parts.append("/")
        if (
            p.kind is p.KEYWORD_ONLY
            and not star
            and not any(q.kind is q.VAR_POSITIONAL for q in s.parameters.values())
        ):
            parts.append("*")
            star = True
        prev = p
        t = p.name
        if p.kind is p.VAR_POSITIONAL:
            t = "*" + t
        elif p.kind is p.VAR_KEYWORD:
            t = "**" + t
        if p.annotation is not p.empty:
            t += f": {ann(p.annotation)}"
        if p.default is not p.empty:
            t += (" = " if p.annotation is not p.empty else "=") + default(p.default)
        parts.append(t)
    r = f" -> {ann(s.return_annotation)}" if s.return_annotation is not s.empty else ""
    return "(" + ", ".join(parts) + ")" + r


def is_pydantic(c) -> bool:
    return any(
        b.__module__.startswith("pydantic") and b.__name__ == "BaseModel"
        for b in c.__mro__
    )


def package_of(module: str) -> str:
    """The package of a dotted module name: its first two parts.

    `fsm_llm.engine.api.conversation` and `fsm_llm.engine` are both
    `fsm_llm.engine`; `fsm_llm.llm` is its own package. Pure string rule, so a
    module that moves inside its package keeps its package.
    """
    return ".".join(module.split(".")[:2])


def is_composition_base(base: type, cls: type) -> bool:
    """Whether *base* is a part of *cls* (its members are *cls* members).

    True for a base whose name starts with `_` (a private mixin, from any
    package) and for a `<Group>Mixin` of the same package as *cls* (the shape
    that splitting an oversized class produces). Such a base is not a declared
    base: it is never named in the class line. Any other base is a declared
    base and stays named, with its members under its own entry (a public
    same-package base such as `TimestampedModel` is one: naming it keeps today's
    text). Both rules read only names, so moving a mixin to another module of
    its package leaves the snapshot unchanged.
    """
    if base.__name__.startswith("_"):
        return True
    return base.__name__.endswith("Mixin") and package_of(base.__module__) == (
        package_of(cls.__module__)
    )


def declared_bases(cls: type, of: type | None = None) -> list[str]:
    """The names printed in the class line: *cls*'s public bases, in MRO order.

    A composition base is replaced by its own declared bases (recursively),
    de-duplicated, first occurrence kept. `object` is never named.
    """
    of = of or cls
    names: list[str] = []
    for b in cls.__bases__:
        if b is object:
            continue
        found = (
            declared_bases(b, of) if is_composition_base(b, of) else [b.__qualname__]
        )
        names += [n for n in found if n not in names]
    return names


def members(cls: type) -> list[tuple[str, object]]:
    """`(name, raw attribute)` pairs that count as *cls*'s own, sorted by name.

    Walks the MRO: *cls* and its composition bases contribute their `vars()`,
    the first class in MRO order that defines a name wins (an override beats
    the mixin's version), and a name already defined by a declared base ahead
    of a mixin in the MRO is not claimed, because that base has its own entry.
    """
    claimed: set[str] = set()
    found: dict[str, object] = {}
    for k in cls.__mro__:
        own = k is cls or is_composition_base(k, cls)
        for mname, raw in vars(k).items():
            if mname not in claimed:
                claimed.add(mname)
                if own:
                    found[mname] = raw
    return sorted(found.items())


def cls_lines(prefix: str, name: str, c: type) -> list[str]:
    bases = declared_bases(c)
    out = [
        f"{prefix}.{name} class({', '.join(bases)})"
        if bases
        else f"{prefix}.{name} class"
    ]
    if issubclass(c, enum.Enum):
        for m in c:
            out.append(f"  {name}.{m.name} = {m.value!r}")
        return out
    if is_pydantic(c):
        for fname, f in c.model_fields.items():  # declaration order
            req = (
                "required"
                if f.is_required()
                else f"= {default(f.get_default(call_default_factory=False)) if f.default_factory is None else 'factory'}"
            )
            out.append(f"  field {fname}: {ann(f.annotation)} {req}")
    for mname, raw in members(c):
        if mname.startswith("_") and mname != "__init__":
            continue
        if mname == "__init__" and is_pydantic(c):
            continue
        fn = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
        if isinstance(raw, property):
            out.append(f"  property {mname}")
        elif inspect.isfunction(fn):
            kind = (
                "static "
                if isinstance(raw, staticmethod)
                else "classmethod "
                if isinstance(raw, classmethod)
                else ""
            )
            out.append(f"  {kind}def {mname}{sig(fn)}")
    return out


def module_lines(modname: str) -> list[str]:
    m = importlib.import_module(modname)
    out = [f"# {modname}"]
    for name in sorted(EXPLICIT.get(modname) or m.__all__):
        if name == "__version__":
            continue
        obj = getattr(m, name)
        if typing.get_origin(obj) is not None:
            out.append(f"{modname}.{name} alias {_t(obj)}")
        elif inspect.isclass(obj):
            out += cls_lines(modname, name, obj)
        elif inspect.isroutine(obj):
            out.append(f"{modname}.{name} def{sig(obj)}")
        elif inspect.ismodule(obj):
            out.append(f"{modname}.{name} module")
        elif isinstance(obj, (str, int, float, bool, tuple, frozenset, type(None))):
            out.append(f"{modname}.{name} = {default(obj)}")
        else:
            out.append(f"{modname}.{name} {type(obj).__qualname__}")
    return out


def snapshot() -> str:
    lines: list[str] = []
    for mod in MODULES:
        lines += module_lines(mod)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--write", metavar="PATH", help="write the text to PATH instead of stdout"
    )
    args = parser.parse_args(argv)
    text = snapshot()
    if args.write:
        with open(args.write, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
