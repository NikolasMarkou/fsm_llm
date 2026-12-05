"""Source rules of the Builder design workspace (plan 030aea07 steps 15 and 16, D-016).

The behaviour is proved by the node probes of `test_static_js.py` and by a real browser run recorded in
the plan; these rows pin what a probe on a stub DOM cannot see: the markup contract between the template,
`builder_design.js` and `app.js`, and the stylesheet rules (tokens only, a narrow layout, reduced motion).
"""

import re
from pathlib import Path

import pytest

_MONITOR = Path(__file__).parent.parent.parent / "src" / "fsm_llm" / "monitor"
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


class TestTheTemplateAndTheModuleAgree:
    def test_every_static_id_the_module_reads_is_in_the_template(self):
        ids = set(re.findall(r"""\$\('([a-z][\w-]*)'\)""", _DESIGN))
        ids |= set(re.findall(r"""_(?:show|paint|move)\('([a-z][\w-]*)'""", _DESIGN))
        ids |= set(re.findall(r"""_move\('[\w-]+', '([a-z][\w-]*)'""", _DESIGN))
        assert ids, "the scan found nothing"
        missing = sorted(i for i in ids if f'id="{i}"' not in _HTML)
        assert missing == []

    def test_the_tab_ids_are_built_from_the_one_tab_list(self):
        for tab in _TABS:
            assert f'id="dtab-{tab}"' in _HTML and f'id="dpane-{tab}"' in _HTML
        assert re.search(r"export const TABS = \[[^\]]*\]", _DESIGN)
        listed = re.search(r"export const TABS = \[([^\]]*)\]", _DESIGN).group(1)
        assert re.findall(r"'(\w+)'", listed) == _TABS

    def test_the_tablist_is_wired_for_a_screen_reader(self):
        assert 'role="tablist"' in _HTML
        for tab in _TABS:
            assert re.search(
                rf'<button[^>]*role="tab"[^>]*id="dtab-{tab}"[^>]*aria-controls="dpane-{tab}"',
                _HTML,
            )
            assert re.search(
                rf'<section[^>]*role="tabpanel"[^>]*id="dpane-{tab}"[^>]*aria-labelledby="dtab-{tab}"',
                _HTML,
            )

    def test_the_live_regions_are_marked(self):
        assert re.search(r'id="builder-chat"[^>]*aria-live="polite"', _HTML)
        # only the words of the stage are live; the ticking seconds are hidden from assistive technology (N-3)
        assert re.search(r'id="builder-progress-live"[^>]*aria-live="polite"', _HTML)
        assert not re.search(r'id="builder-progress"[^>]*aria-live', _HTML)
        assert re.search(r'id="builder-progress-time"[^>]*aria-hidden="true"', _HTML)
        assert re.search(r'id="design-try-report"[^>]*aria-live="polite"', _HTML)

    def test_an_id_appears_once(self):
        ids = re.findall(r'\sid="([^"]+)"', _HTML)
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        assert dupes == []

    def test_every_data_design_name_the_module_emits_has_a_handler(self):
        emitted = set(re.findall(r'data-design="([\w-]+)"', _DESIGN + _HTML))
        handled = set(re.findall(r"case '([\w-]+)':", _DESIGN))
        assert emitted, "the scan found nothing"
        assert sorted(emitted - handled) == []

    def test_app_js_routes_the_one_design_action_and_the_page_show_hook(self):
        assert "import * as design from './pages/builder_design.js'" in _APP
        assert re.search(r"'design':\s+\(el\) => design\.onAction\(el\)", _APP)
        assert "builder: () => builder.onShowBuilder()" in _APP

    def test_builder_js_imports_the_module_and_the_module_imports_no_page(self):
        assert "import * as design from './builder_design.js'" in _BUILDER
        imports = re.findall(r"^import .* from '([^']+)';", _DESIGN, re.M)
        assert sorted(imports) == [
            "../services/api.js",
            "../utils/dom.js",
        ]  # no page, so no import cycle with builder.js


class TestTheStaleTextsAreGone:
    def test_the_template_no_longer_says_a_complete_build_takes_no_message(self):
        assert "cannot take another message" not in _HTML
        assert "guide you through designing states" not in _HTML
        assert "undo or redo" in _HTML and "Open saved" in _HTML

    def test_the_spec_note_says_what_the_server_flag_means(self):
        assert "Spec only, not runnable by the framework yet" not in _BUILDER
        assert "This draft is not valid yet" in _BUILDER
        # `runnable` is the server's `is_valid` (routes_builder.py: "always is_valid, kept for the wire")
        assert "the server's word" in _BUILDER

    def test_no_script_or_template_names_a_python_dsl(self):
        for text in (_DESIGN, _BUILDER, _HTML):
            assert "Python DSL" not in text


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

    def test_the_layout_stacks_under_900px_and_motion_can_be_reduced(self):
        assert re.search(
            r"@media \(max-width: 900px\) \{[^@]*builder-design-on[^@]*grid-template-columns: 1fr",
            _BLOCK,
        )
        assert "@media (prefers-reduced-motion: reduce)" in _BLOCK
        assert re.search(
            r"prefers-reduced-motion: reduce\) \{[^@]*animation: none", _BLOCK
        )

    @pytest.mark.parametrize(
        "selector", [".ws-tab:focus-visible", ".dchipbtn:focus-visible"]
    )
    def test_the_keyboard_controls_have_a_focus_ring(self, selector):
        assert selector in _BLOCK

    def test_the_hidden_attribute_wins_over_the_display_rules(self):
        assert "#page-builder [hidden] { display: none !important; }" in _BLOCK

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

    def test_the_role_text_goes_through_esc_and_the_badge_class_has_a_rule(self):
        assert '<span class="role-badge">${esc(_text(st.role, 40))}</span>' in _DESIGN
        assert ".role-badge {" in _CSS
        # no role value is written outside esc() (the page builds every card with _card and _badge)
        for line in _DESIGN.splitlines():
            if "role-badge" in line:
                assert "${esc(" in line
