"""Source rules of the Builder design workspace (plan 030aea07 steps 15 and 16, D-016).

The behaviour is proved by the node probes of `test_static_js.py` and by a real browser run recorded in
the plan; these rows pin what a probe on a stub DOM cannot see: the markup contract between the template,
`builder_design.js` and `app.js`, and the stylesheet rules (tokens only, a narrow layout, reduced motion).
"""

import re

from tests.test_fsm_llm_regression.support import package_dirs

_MONITOR = package_dirs()["fsm_llm_monitor"]
_HTML = (_MONITOR / "templates" / "index.html").read_text(encoding="utf-8")
_CSS = (_MONITOR / "static" / "style.css").read_text(encoding="utf-8")
_DESIGN = (_MONITOR / "static" / "pages" / "builder_design.js").read_text(
    encoding="utf-8"
)
_BUILDER = (_MONITOR / "static" / "pages" / "builder.js").read_text(encoding="utf-8")
_APP = (_MONITOR / "static" / "app.js").read_text(encoding="utf-8")

_MARK = "/* === BUILDER DESIGN WORKSPACE"
_BLOCK = _CSS[_CSS.index(_MARK) :]
_TABS = ["draft", "diagram", "diff", "checks", "try", "versions"]


class TestTheStylesheetBlock:
    def test_the_block_uses_tokens_and_no_colour_literal(self):
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b", _BLOCK)
        assert not re.search(r"\b(?:rgb|hsl|hsla)\(", _BLOCK)
        every = len(re.findall(r"rgba\(", _BLOCK))
        tokens = len(re.findall(r"rgba\(var\(--[\w-]+-rgb\),", _BLOCK))
        assert every == tokens  # a translucent colour is always built from a -rgb token
        assert not re.search(r"\b(?:white|black|red|green|blue)\b\s*[;}]", _BLOCK)

    def test_every_variable_the_block_reads_is_defined_in_root(self):
        root = _CSS[_CSS.index(":root {") : _CSS.index("/* === RESET")]
        defined = set(re.findall(r"(--[\w-]+)\s*:", root))
        used = set(re.findall(r"var\((--[\w-]+)", _BLOCK))
        assert sorted(used - defined) == []

    def test_no_external_font_cdn_or_url_in_the_block(self):
        assert "url(" not in _BLOCK and "@import" not in _BLOCK
        assert "http" not in _BLOCK


class TestTheBuilderRoleSurfacesAreConditional:
    """Plan 32019baf step 32: what the probes of `test_static_js.py` cannot see in the source."""

    def test_the_roles_row_and_section_are_guarded_by_the_documents_roles(self):
        assert "if (roleNames.length) html +=" in _BUILDER
        assert "isObject(artifact.roles)" in _BUILDER
        assert "kind === 'fsm' ? _obj(a.roles) : {}" in _DESIGN
        assert "typeof st.role === 'string' && st.role ?" in _DESIGN
