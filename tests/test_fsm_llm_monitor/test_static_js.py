"""Node probes of the monitor's plain ES modules (plan 52ce5464 D-009).

`static_probes/*.mjs` import the real modules from a copy of `monitor/static` that carries
a `package.json` of `"type": "module"`, run on a DOM stand-in, and print one JSON line each.
No bundler, no npm, no network. Without `node` 18 or newer the probes skip; on a Linux GitHub Actions
leg that fails instead, so a CI skip cannot hide a regression.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_STATIC = Path(__file__).parent.parent.parent / "src" / "fsm_llm" / "monitor" / "static"
_PROBES = Path(__file__).parent / "static_probes"
_DESIGN_JS = (_STATIC / "pages" / "builder_design.js").read_text(encoding="utf-8")


def _usable_node() -> str | None:
    """The `node` on PATH when it is 18 or newer (the modules use ?. and top-level await)."""
    path = shutil.which("node")
    if path is None:
        return None
    try:
        out = subprocess.run(
            [path, "--version"], capture_output=True, encoding="utf-8", timeout=20
        ).stdout
        return path if int(out.strip().lstrip("v").split(".")[0]) >= 18 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


_NODE = _usable_node()


def test_node_is_present_on_linux_ci():
    if os.environ.get("GITHUB_ACTIONS") == "true" and sys.platform == "linux":
        assert _NODE, (
            "node 18 or newer is missing on a Linux CI leg: the JS probes would all skip"
        )


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    if _NODE is None:
        pytest.skip("node 18 or newer is not installed")
    root = tmp_path_factory.mktemp("monitor_js")
    (root / "package.json").write_text('{"type": "module"}', encoding="utf-8")
    shutil.copytree(
        _STATIC,
        root / "static",
        ignore=shutil.ignore_patterns("*.json", "*.md", "*.css"),
    )
    shutil.copytree(_PROBES, root / "probes")

    seen: dict[str, dict] = {}

    def run(name: str) -> dict:
        if name in seen:
            return seen[name]
        done = subprocess.run(
            [_NODE, "--no-warnings", str(root / "probes" / f"{name}.mjs")],
            capture_output=True,
            encoding="utf-8",
            timeout=60,
            cwd=root,
        )
        assert done.returncode == 0, done.stderr
        seen[name] = json.loads(done.stdout.strip().splitlines()[-1])
        return seen[name]

    return run


class TestMarkdown:
    def test_code_survives_the_inline_passes(self, probe):
        out = probe("markdown")
        assert out["fence_keeps_code"]
        assert out["inline_keeps_code"] == (
            '<p>use <code class="md-code-inline">snake_case_a</code> and '
            '<code class="md-code-inline">a*b*c</code> now</p>'
        )

    def test_ordered_runs_are_an_ol(self, probe):
        out = probe("markdown")
        assert "<ol><li>first</li><li>second</li></ol>" in out["ordered"]
        assert out["unordered"] == "<ul><li>a</li><li>b</li></ul>"

    def test_escape_still_comes_first(self, probe):
        out = probe("markdown")
        assert "<img" not in out["xss_fence"] and "&lt;img" in out["xss_fence"]
        assert "<script" not in out["xss_inline"]
        assert "\x00" not in out["nul_forged"] and out["nul_forged"].startswith(
            "<p>a0b "
        )


class TestChatAndTargets:
    def test_a_reply_changes_only_the_conversation_still_shown(self, probe):
        out = probe("chat_switch")
        assert out["stay"] == {"badge": "END_A", "input_display": "none", "bubbles": 1}
        assert out["switched"] == {
            "badge": "stateB",
            "input_display": "block",
            "bubbles": 0,
        }

    def test_an_attached_api_conversation_opens_read_only_and_binds_to_no_fsm(
        self, probe
    ):
        """Plan 9283c1fd step 6 (O3, D-010): no instance id means no chat input, no End and no
        POST, with a managed FSM listed (the first-FSM fallback bound it to that FSM)."""
        out = probe("chat_switch")["attached"]
        assert out["chat_input"] == "none" and out["end_button"] is False
        assert out["conv_inst"] == "" and out["read_only"] is True
        assert out["posts"] == []
        assert out["detail_id"] is None  # no stale instance stays selected

    def test_the_read_only_flag_is_up_before_the_snapshot_is_back_and_stops_both_senders(
        self, probe
    ):
        out = probe("chat_switch")
        assert out["during_load"] is True
        assert out["read_only_guards"] == []  # no POST of a message, no POST of an end

    def test_back_from_an_attached_conversation_shows_no_stale_panel(self, probe):
        out = probe("chat_switch")["attached"]
        assert out["after_back"] == {
            "read_only": False,
            "detail_id": None,
            "panel": "",
            "events": "",
            "gets": [],
        }
        assert out["after_open_drawer"] is False

    def test_an_attached_conversation_leaves_no_selected_row_and_no_back_to_nothing(
        self, probe
    ):
        """Plan c9d908d4 step 2 (C5): the row the user had open in the Control table is cleared (the
        early return of `openDrawer` used to skip it), the title has no empty instance prefix while the
        snapshot loads, and Back (which leads to no panel) is hidden for an entry with no instance id."""
        out = probe("chat_switch")["drawer_rows"]["attached"]
        assert out["row_before"] == ["managedFSM"]
        assert out["selected_rows"] == []
        assert out["title_loading"] == "Conversation"
        assert out["back_display"] == "none"

    def test_a_managed_conversation_keeps_its_row_title_and_back(self, probe):
        out = probe("chat_switch")["drawer_rows"]["managed"]
        assert out["selected_rows"] == ["managedFSM"]
        assert out["title_loading"] == "M \u2192 Conversation"
        assert out["back_display"] == "inline-block"

    def test_a_managed_conversation_keeps_chat_and_end_on_its_own_instance(self, probe):
        out = probe("chat_switch")["managed"]
        assert out == {
            "chat_input": "block",
            "end_button": True,
            "end_target": "managedFSM",
            "conv_inst": "managedFSM",
            "read_only": False,
            "detail_id": "managedFSM",
            "posts": ["/api/fsm/managedFSM/converse", "/api/fsm/managedFSM/end"],
        }

    def test_without_an_explicit_id_the_owner_is_the_snapshots_instance(self, probe):
        out = probe("chat_switch")["snapshot_owner"]
        assert out["chat_input"] == "block" and out["read_only"] is False
        assert out["end_target"] == "OWN" and out["conv_inst"] == "OWN"
        assert out["posts"] == ["/api/fsm/OWN/converse", "/api/fsm/OWN/end"]
        assert out["detail_id"] is None

    def test_a_failed_send_is_a_toast_and_the_text_returns_only_where_the_user_is(
        self, probe
    ):
        """B4: the toast is unconditional; the error bubble and the restored text need the
        conversation to be the one shown, and typed text is never overwritten."""
        send = probe("chat_switch")["send"]
        for name in ("stay", "stay_typed", "away", "away_typed"):
            assert len(send[name]["toasts"]) == 1, name
            assert "LLM down" in send[name]["toasts"][0], name
            assert send[name]["disabled"] is False, name
        assert (send["stay"]["error_bubbles"], send["stay"]["input"]) == (1, "hello")
        assert (send["stay_typed"]["error_bubbles"], send["stay_typed"]["input"]) == (
            1,
            "draft",
        )
        assert (send["away"]["error_bubbles"], send["away"]["input"]) == (0, "")
        assert (send["away_typed"]["error_bubbles"], send["away_typed"]["input"]) == (
            0,
            "draft B",
        )

    def test_a_successful_send_is_unchanged(self, probe):
        assert probe("chat_switch")["send"]["ok"] == {
            "error_bubbles": 0,
            "reply_bubbles": 1,
            "toasts": [],
            "input": "",
            "disabled": False,
        }

    def test_an_activity_row_opens_its_conversation_once(self):
        app = (_STATIC / "app.js").read_text(encoding="utf-8")
        block = app.split("'activity-row-click'")[1].split("// Control Center")[0]
        assert "setTimeout" not in block
        assert block.count("showConversationInDrawer(instanceId, itemId)") == 1


class TestDashboard:
    def test_a_new_config_replaces_the_whole_custom_section(self, probe):
        out = probe("custom_panels")
        assert out["one"] == {
            "section": True,
            "title": "Config ONE",
            "desc": True,
            "panels": ["P1"],
            "alerts": ["ALERT ONE"],
        }
        assert out["two"] == {
            "section": True,
            "title": "Config TWO",
            "desc": False,
            "panels": ["P2"],
            "alerts": None,
        }
        assert out["three"]["section"] is False


class TestLaunchModal:
    def test_the_button_stays_disabled_until_the_modal_closes(self, probe):
        out = probe("launch_modal")
        for name, posts in (("agent", 1), ("fsm", 2)):
            assert out[f"{name}_ok"]["returned"] is True
            assert out[f"{name}_ok"]["window"] == [True, posts]
            assert out[f"{name}_ok"]["end"][0] is False

    def test_a_refused_launch_re_enables_the_button_at_once(self, probe):
        out = probe("launch_modal")
        for name in ("agent", "fsm"):
            assert out[f"{name}_failed"]["returned"] is False

    def test_the_launch_body_carries_the_selected_executable_id(self, probe):
        assert probe("launch_modal")["agent_body"]["agent_type"] == "debate"


class TestBuilderAgentLaunch:
    def test_a_refused_launch_keeps_the_form_open_for_a_retry(self, probe):
        out = probe("builder_launch")
        assert out["opened"] == ["block", "Confirm Launch"]
        assert out["failed"] == {
            "form": "block",
            "label": "Confirm Launch",
            "disabled": False,
            "posts": 1,
        }

    def test_an_accepted_launch_closes_the_form_and_holds_the_button(self, probe):
        # Plan 9283c1fd step 8: the button stays disabled until the redirect (it was freed at once).
        out = probe("builder_launch")
        assert out["retried"] == {
            "form": "none",
            "label": "Launch AGENT",
            "disabled": True,
            "posts": 2,
        }
        assert out["g3a"]["window_over"] == {"disabled": False, "pages": ["control"]}

    def test_four_clicks_inside_the_window_make_one_post(self, probe):
        g3a = probe("builder_launch")["g3a"]
        assert g3a["four_clicks"] == {"posts": 1, "disabled": True, "form": "none"}
        assert g3a["after_window"] == {"disabled": False, "pages": ["control"]}

    def test_a_refused_launch_frees_the_button_and_the_guard_at_once(self, probe):
        g3a = probe("builder_launch")["g3a"]
        assert g3a["refused"]["disabled"] is False
        assert g3a["refused"]["form"] == "block"
        assert g3a["retry_posts"] == 1  # the guard is released, a retry posts

    def test_the_redirect_follows_only_the_session_and_page_it_came_from(self, probe):
        g3a = probe("builder_launch")["g3a"]
        for kind in ("agent", "fsm"):
            assert g3a[f"{kind}_stays"]["pages"] == ["control"]
            for left in ("reset", "navigated"):
                moved = g3a[f"{kind}_{left}"]
                assert (
                    moved["pages"] == []
                )  # no redirect after a Reset or a page change
                assert moved["disabled"] is False  # and the button is free again
        assert (
            g3a["fsm_stays"]["conv"] == "c1"
        )  # the conversation opens only with the redirect
        assert g3a["fsm_reset"]["conv"] is None
        assert g3a["fsm_navigated"]["conv"] is None


class TestBuilderAgentLaunchFields:
    """Plan 51fde95b step 13.1: the model of a launched built agent is the
    Builder field, then the launch form value, never ``artifact.config.model``
    (a template value of every built agent); the label and the two limits are
    editable fields pre-filled from the artifact."""

    def test_the_model_is_the_builder_field_not_the_artifact_config(self, probe):
        out = probe("builder_agent_fields")["fromBuilderField"]
        assert out["prefilled"]["model"] == "ollama_chat/my-local-model"
        assert out["sent"]["model"] == "ollama_chat/my-local-model"

    def test_the_form_value_wins_and_every_field_is_sent_as_typed(self, probe):
        sent = probe("builder_agent_fields")["typedInForm"]["sent"]
        assert sent["model"] == "ollama_chat/other"
        assert (sent["label"], sent["max_iterations"], sent["timeout_seconds"]) == (
            "Mine",
            3,
            45,
        )

    def test_an_empty_model_sends_none_so_the_server_default_applies(self, probe):
        sent = probe("builder_agent_fields")["emptyField"]["sent"]
        assert "model" not in sent  # not gpt-4o-mini from the artifact

    def test_the_fields_are_pre_filled_from_the_artifact(self, probe):
        pre = probe("builder_agent_fields")["emptyField"]["prefilled"]
        assert pre == {
            "label": "Weather bot",
            "model": "",
            "iters": 7,
            "timeout": 300,
        }

    def test_a_bad_artifact_limit_falls_back_to_the_default(self, probe):
        pre = probe("builder_agent_fields")["badConfig"]["prefilled"]
        assert (pre["iters"], pre["timeout"]) == (10, 120)

    def test_the_posted_type_is_the_artifact_id_as_it_is(self, probe):
        sent = probe("builder_agent_fields")["fromBuilderField"]["sent"]
        assert sent["agent_type"] == "react"  # an executable id, never a class name

    def test_a_type_that_needs_a_tool_is_refused_without_one_and_sends_nothing(
        self, probe
    ):
        assert probe("builder_agent_fields")["noTool"]["sent"] is None


class TestBuilderAgentLaunchGate:
    """Plan 51fde95b step 13.2: Launch is disabled, with a note, for an agent
    type ``/api/capabilities`` does not list; unknown capabilities leave it on."""

    def test_a_listed_type_stays_launchable(self, probe):
        out = probe("builder_agent_gate")
        assert out["listed"]["disabled"] is False
        assert out["listed"]["noteShown"] == "none"
        assert out["backToListed"]["disabled"] is False  # a later result re-enables it

    def test_an_unlisted_type_is_disabled_with_a_note_and_no_request(self, probe):
        out = probe("builder_agent_gate")
        for key in ("unlisted", "unlistedPromptChain"):
            assert out[key]["disabled"] is True
            assert out[key]["noteShown"] == "block"
            assert "cannot be launched" in out[key]["note"]
            assert out[key]["posts"] == 0

    def test_a_capabilities_reply_after_a_reset_is_dropped(self, probe):
        stale = probe("builder_agent_gate")["staleAfterReset"]
        assert stale == {"disabled": False, "note": ""}

    def test_an_inherited_key_is_no_agent_type_and_names_itself_in_the_note(
        self, probe
    ):
        out = probe("builder_agent_gate")
        assert out["inherited"]["disabled"] is True
        assert out["inherited"]["note"].startswith("constructor cannot be launched")
        assert out["protoKey"]["disabled"] is True
        assert out["protoKey"]["note"].startswith("__proto__ cannot be launched")

    def test_a_capabilities_reply_for_the_pre_edit_artifact_is_dropped(self, probe):
        stale = probe("builder_agent_gate")["staleAfterEdit"]
        assert stale == {"disabled": False, "note": ""}

    def test_a_missing_list_or_a_failed_lookup_leaves_launch_on(self, probe):
        out = probe("builder_agent_gate")
        assert out["noList"]["disabled"] is False
        assert out["capsDown"]["disabled"] is False


class TestBuilderRefusalNamesEditJson:
    """Plan 9283c1fd step 8 (G3b): the refusal of a tool-less artifact names the control that adds a tool."""

    def test_the_refusal_names_edit_json_and_posts_nothing(self, probe):
        out = probe("builder_agent_gate")["needsTools"]
        assert out["posts"] == 0
        assert "requires at least one tool" in out["status"]
        assert "Edit JSON" in out["status"]

    def test_the_name_is_the_label_of_the_button_in_the_template(self):
        html = (_STATIC.parent / "templates" / "index.html").read_text(encoding="utf-8")
        label = re.search(r'id="builder-edit-btn"[^>]*>([^<]*)<', html).group(1)
        assert label == "Edit JSON"  # the refusal text quotes it as written


class TestKeyPromptLateClose:
    """Plan 9283c1fd step 8 (G7): a 4401 close after the user dismissed the prompt does not open it again."""

    def test_a_4401_after_cancel_keeps_the_modal_closed(self, probe):
        late = probe("dialog_focus")["late"]
        assert late == {"open": False, "opens": 1, "status": "API key required"}

    def test_a_4401_before_the_boot_prompt_is_one_modal(self, probe):
        early = probe("dialog_focus")["early"]
        assert early == {
            "open_after_4401": True,
            "opens": 1,
            "status": "API key required",
            "open_after_cancel": False,
        }

    def test_saving_a_key_after_the_dismissal_reconnects(self, probe):
        assert probe("dialog_focus")["save"] == {"reconnects": 1, "open": False}

    def test_a_4401_with_no_dismissal_still_prompts(self, probe):
        undismissed = probe("dialog_focus")["undismissed"]
        assert undismissed == {
            "open": True,
            "opens": 1,
            "status": "API key required",
        }

    def test_the_settings_page_keeps_its_own_key_field(self):
        html = (_STATIC.parent / "templates" / "index.html").read_text(encoding="utf-8")
        assert 'id="set-api-key"' in html  # the way back in after a dismissal


class TestDialogFocusTrap:
    """Plan 9283c1fd step 9 (O4, D-007): Tab and Shift+Tab stay inside the open dialog or drawer.

    Proven over the stub DOM only (a keydown handed to the registered listeners): no real browser
    ran here, so a browser's own Tab order is not claimed.
    """

    @pytest.fixture
    def trap(self, probe):
        return probe("dialog_focus")["trap"]

    def test_tab_on_the_last_wraps_to_the_first(self, trap):
        assert trap["opened"] == {"focused": "ta", "listeners": 1}
        assert trap["tab_on_last_wraps_to_first"] == {
            "prevented": True,
            "focused": "ta",
        }

    def test_shift_tab_on_the_first_wraps_to_the_last(self, trap):
        # the last focusable, not the hidden or disabled elements after it
        assert trap["shift_tab_on_first_wraps_to_last"] == {
            "prevented": True,
            "focused": "tc",
        }

    def test_tab_in_the_middle_is_left_to_the_browser(self, trap):
        stayed = {"prevented": False, "focused": "tb"}
        assert trap["tab_in_middle_not_prevented"] == {
            "tab": stayed,
            "shift": stayed,
            "listeners": 1,
        }

    def test_tab_with_focus_outside_enters_the_dialog(self, trap):
        assert trap["tab_with_focus_outside_enters_dialog"] == {
            "tab": {"prevented": True, "focused": "ta"},
            "shift": {"prevented": True, "focused": "tc"},
        }

    def test_an_empty_dialog_keeps_focus_on_the_container(self, trap):
        held = {"prevented": True, "focused": "ctrl-drawer"}
        assert trap["empty_dialog_keeps_focus_on_container"] == {
            "tab": held,
            "shift": held,
            "tabindex": "-1",
        }

    def test_the_drawer_traps_like_a_dialog(self, trap):
        assert trap["drawer_traps_like_a_dialog"] == {
            "wrap": {"prevented": True, "focused": "dx"},
            "back": {"prevented": True, "focused": "dy"},
        }

    def test_stacked_dialogs_the_top_traps_then_the_lower_after_it_closes(self, trap):
        assert trap["stacked_dialogs_top_traps_then_lower_after_close"] == {
            "top": {"prevented": True, "focused": "k1"},
            "lowerFocusEntersTop": {"prevented": True, "focused": "k1"},
            "lower": {"prevented": True, "focused": "ta"},
            "listeners": 1,
        }

    def test_the_stack_survives_a_dialog_closed_out_of_order(self, trap):
        assert trap["stack_survives_out_of_order_close"] == {
            "top": {"prevented": True, "focused": "k1"},
            "listeners": 1,
        }

    def test_a_dialog_hidden_by_hand_is_popped_and_never_stacked_twice(self, trap):
        assert trap["hidden_by_hand_is_popped"] == {"reopened": 0, "closed": 0}

    def test_a_dialog_opened_twice_is_one_listener(self, trap):
        assert trap["reopen_one_listener"] == 1

    def test_closing_removes_the_listener_and_a_closed_dialog_traps_nothing(self, trap):
        closed = trap["close_removes_listener"]
        assert closed["listeners"] == 0 and closed["adds"] == closed["removes"] > 0
        assert closed["after_close"]["prevented"] is False

    def test_the_focus_return_of_a_closed_dialog_is_unchanged(self, trap):
        assert trap["existing_focus_return_unchanged"] == {
            "focused": "t-out",
            "listeners": 0,
            "display": "none",
        }

    def test_tab_from_a_summary_reaches_the_next_control(self, trap):
        # the Context Data toggle of the workflow drawer is a <summary>: in the trap list
        row = trap["tab_from_summary_reaches_next_control"]
        assert row["sumMid"] == {"prevented": False, "focused": "wsum"}
        assert row["sendWraps"] == {"prevented": True, "focused": "wclose"}

    def test_a_summary_as_the_last_control_is_part_of_the_wrap(self, trap):
        assert trap["summary_last_is_in_the_trap"] == {
            "lastWraps": {"prevented": True, "focused": "wclose"},
            "firstBack": {"prevented": True, "focused": "wsum"},
        }

    def test_tab_from_an_unlisted_focusable_inside_is_not_redirected(self, trap):
        # inside is decided by the dialog subtree, not by list membership: the browser moves focus
        kept = {"prevented": False, "focused": "scroller"}
        assert trap["tab_from_unlisted_focusable_inside_is_not_redirected"] == {
            "unlistedTab": kept,
            "unlistedShift": kept,
            "focused_after": "scroller",
        }
        assert trap["tab_from_outside_still_enters"] == {
            "prevented": True,
            "focused": "ta",
        }

    def test_every_dialog_the_trap_covers_is_a_modal_dialog_in_the_template(self):
        html = (_STATIC.parent / "templates" / "index.html").read_text(encoding="utf-8")
        for dialog_id in (
            "ctrl-drawer",
            "shortcuts-overlay",
            "launch-modal",
            "apikey-modal",
        ):
            tag = re.search(rf'<div id="{dialog_id}"[^>]*>', html).group(0)
            assert 'role="dialog"' in tag and 'aria-modal="true"' in tag


_HOSTILE = "<img src=x onerror=alert(1)>"


class TestAgentSelectsAreFilledFromTheTypesRoute:
    """Plan 659c07c3 step 6: both agent selects are built from GET /api/agent/types
    with createElement and textContent, never from a list in the page or markup."""

    def test_the_launch_select_offers_only_launchable_ids_in_two_groups(self, probe):
        launch = probe("agent_select")["launchSelect"]
        assert launch["shape"] == [
            {
                "group": "Needs tools",
                "options": [["auto_memory", "auto_memory"], ["react", "react"]],
            },
            {
                "group": "No tools needed",
                "options": [
                    ["debate", "debate"],
                    ["adapt", "adapt"],
                    [_HOSTILE, _HOSTILE],
                ],
            },
        ]
        assert launch["value"] == "react"  # the default id

    def test_a_hostile_id_is_text_and_never_markup(self, probe):
        out = probe("agent_select")
        assert out["launchSelect"]["innerHTML"] == ""
        assert out["viz"]["innerHTML"] == ""
        assert [_HOSTILE, _HOSTILE] in [o for o in out["viz"]["shape"]]

    def test_the_visualizer_select_offers_the_drawable_ids_and_defaults_to_react(
        self, probe
    ):
        viz = probe("agent_select")["viz"]
        assert [o[0] for o in viz["shape"]] == [
            "debate",
            "auto_memory",
            "react",
            "adapt",
            _HOSTILE,
            "evaluator_optimizer",
        ]  # no_graph is listed with drawable false: absent
        assert viz["value"] == "react"
        assert viz["drawn"] == ["/api/agent/visualize?agent_type=react"]

    def test_the_tools_wrapper_follows_takes_tools(self, probe):
        out = probe("agent_select")
        assert out["launchSelect"]["wrapper"] == ""  # react
        assert out["noTools"] == "none"  # debate
        assert out["optionalTools"] == ""  # adapt takes optional tools

    def test_a_second_opening_asks_once_and_keeps_the_choice(self, probe):
        assert probe("agent_select")["reopened"] == {"value": "adapt", "fetches": 1}

    def test_a_type_that_needs_a_tool_is_refused_unless_the_file_names_its_tools(
        self, probe
    ):
        out = probe("agent_select")
        assert out["needsOne"]["posts"] == 0
        assert "Add at least one tool for react" in out["needsOne"]["status"]
        assert out["namedTools"]["posts"] == 1
        assert out["namedTools"]["body"]["agent_type"] == "auto_memory"

    @pytest.mark.parametrize("mode", ["empty", "junk", "badrows", "fail"])
    def test_no_rows_leave_one_disabled_option_and_no_stale_choice(self, probe, mode):
        out = probe("agent_select_empty")[mode]
        if mode != "fail":
            assert out["toast"] == []  # a payload with no usable row is no failure
        none = [["", "No agent types available", True]]
        assert out["launch"] == none
        assert out["viz"] == none
        assert (out["launchValue"], out["vizValue"]) == ("", "")

    def test_a_failed_fetch_toasts_once_and_the_next_opening_asks_again(self, probe):
        out = probe("agent_select_empty")
        assert out["fail"]["toast"] == ["Agent types failed to load: down"]
        assert out["recovered"]["asked"] == 1
        assert out["recovered"]["launchValue"] == "react"
        assert out["recovered"]["vizValue"] == "react"

    def test_with_no_agent_type_nothing_is_posted(self, probe):
        out = probe("agent_select_empty")["nothingToLaunch"]
        assert out["posted"] == 0
        assert "No agent type available" in out["status"]
        none = [
            ["", "No agent types available", True]
        ]  # after a filled select: no stale choice
        assert (out["launch"], out["viz"]) == (none, none)
        assert (out["launchValue"], out["vizValue"]) == ("", "")


class TestBuilderFsmLaunchOpensTheConversation:
    """Plan 51fde95b step 13.3: the conversation the launch starts opens in the drawer."""

    def test_the_started_conversation_is_selected_after_the_switch_to_control(
        self, probe
    ):
        out = probe("builder_fsm_launch")["withConversation"]
        assert (out["instance"], out["conv"]) == ("inst-1", "conv-77")
        assert "control" in out["pages"]

    def test_a_start_reply_with_no_conversation_only_switches_page(self, probe):
        out = probe("builder_fsm_launch")["withoutConversation"]
        assert (out["instance"], out["conv"], out["pages"]) == (None, None, ["control"])


class TestBuilderStartSendsMaxTokens:
    """Plan 51fde95b step 13.4: the Max Tokens field reaches the start request."""

    def test_the_field_is_sent_and_an_unusable_value_falls_back_to_the_default(
        self, probe
    ):
        assert probe("builder_start")["tokens"] == [8000, 4096, 4096]


class TestBuilderCancel:
    """Plan 51fde95b step 13.5: Cancel aborts the send and drops the session with
    ``?force=true``; the elapsed timer runs only while a send is in flight."""

    def test_a_running_send_shows_cancel_and_the_elapsed_time(self, probe):
        out = probe("builder_cancel")["whileSending"]
        assert out["cancelShown"] == ""
        assert re.search(r"Building artifact\.\.\. \d+ s", out["status"])

    def test_cancel_aborts_the_request_and_force_deletes_the_session(self, probe):
        out = probe("builder_cancel")["cancelled"]
        assert out["deletes"] == ["/api/builder/s1?force=true"]
        assert (out["aborted"], out["cancelBtn"], out["input"]) == (
            True,
            "none",
            "none",
        )
        assert out["bubble"] and "Cancelled" in out["status"]
        assert out["noAbortBubble"]  # the aborted request is not shown as an error

    def test_a_reset_during_a_send_aborts_and_force_deletes_too(self, probe):
        out = probe("builder_cancel")["reset"]
        assert out["deletes"] == ["/api/builder/s2?force=true"]
        assert (out["aborted"], out["cancelBtn"]) == (True, "none")

    def test_starting_again_during_a_send_aborts_and_force_deletes_the_old_session(
        self, probe
    ):
        out = probe("builder_cancel")["restart"]
        assert out == {"deletes": ["/api/builder/s3?force=true"], "aborted": True}

    def test_a_finished_send_stops_the_timer_and_cancel_is_then_a_no_op(self, probe):
        out = probe("builder_cancel")
        assert out["finished"] == {"cancelBtn": "none", "timerStopped": True}
        assert out["deletesAfterNoop"] == 4  # cancel, reset, restart, the next start


class TestBuilderEditJson:
    """Plan 51fde95b step 13.6: Edit JSON, Apply, then Launch sends the edited artifact."""

    def test_edit_opens_an_editor_on_the_artifact_text(self, probe):
        out = probe("builder_edit")["opened"]
        assert out == {
            "label": "Apply JSON",
            "editor": "block",
            "pre": "none",
            "text": "Built",
        }

    def test_a_parse_error_or_a_non_object_is_shown_and_the_editor_stays_open(
        self, probe
    ):
        out = probe("builder_edit")
        assert "Invalid JSON" in out["bad"]["status"]
        assert (out["bad"]["stillEditing"], out["bad"]["preUnchanged"]) == (
            "block",
            True,
        )
        assert "must be a JSON object" in out["array"]["status"]

    def test_launch_waits_for_the_edit_and_then_sends_the_edited_object(self, probe):
        out = probe("builder_edit")
        assert (
            out["openLaunch"]["posts"] == 0
            and "Apply the JSON edit" in out["openLaunch"]["status"]
        )
        assert out["applied"] == {
            "label": "Edit JSON",
            "editor": "none",
            "pre": "Edited",
            "launchLabel": "Launch FSM",  # the launch button is re-derived from the edit
            "summary": True,
        }
        assert (out["launched"], out["label"]) == (["Edited"], "Edited")


class TestBuilderEditAdopts:
    """Plan 030aea07 step 16: in a design session Apply tells the server, so a hand edit is a version."""

    def test_a_design_session_turns_the_workspace_on(self, probe):
        assert probe("builder_edit")["adopt"]["designOn"] is True

    def test_a_parse_error_sends_no_command(self, probe):
        out = probe("builder_edit")["adopt"]["parseError"]
        assert out == {"commands": 0, "editor": "block"}

    def test_a_refused_adopt_keeps_the_editor_and_the_old_text_and_says_why(
        self, probe
    ):
        out = probe("builder_edit")["adopt"]["refused"]
        assert out["commands"] == 1 and out["editor"] == "block"
        assert (
            out["text"] == "Built"
        )  # the page still shows the artifact the server holds
        assert out["bubble"] is True  # the server's reason reached the chat
        assert out["slotFree"] == "flex"  # the one request slot is free again

    def test_an_accepted_adopt_posts_the_document_and_paints_the_servers_copy(
        self, probe
    ):
        out = probe("builder_edit")["adopt"]["adopted"]
        command = out["commands"][-1]
        assert (command["sid"], command["command"]) == ("sd", "adopt")
        assert command["args"]["document"]["name"] == "Edited by hand"
        assert out["editor"] == "none" and out["label"] == "Edit JSON"
        assert (
            out["shown"]["normalized_by_server"] is True
        )  # the page shows the server's version
        assert out["designVersions"] is True and out["bubble"] is True

    def test_launch_after_an_adopt_sends_what_the_server_holds(self, probe):
        launched = probe("builder_edit")["adopt"]["adopted"]["launched"]
        assert [d["name"] for d in launched] == ["Edited by hand"]
        assert launched[0]["normalized_by_server"] is True


_TABS = ["draft", "diagram", "diff", "checks", "try", "versions"]


class TestBuilderDesignWorkspace:
    """Plan 030aea07 steps 15 and 16 (D-016): the two-pane Builder, on the stub DOM."""

    def test_a_start_reply_with_a_design_turns_the_workspace_on(self, probe):
        out = probe("builder_design")["collect"]
        assert out["on"] and out["workspace"] and out["header"] and out["chips"]
        assert (
            out["statePanelHidden"] is True
        )  # the internal-state panel gives way to the workspace
        assert out["selected"] == ["true", "false", "false", "false", "false", "false"]
        assert "FSM" in out["chipsRow"] and "m/x" in out["chipsRow"]
        assert out["bannerShown"] and "a measured limit" in out["banner"]

    def test_the_collect_phase_shows_what_is_still_needed_and_no_command_works(
        self, probe
    ):
        out = probe("builder_design")["collect"]
        assert out["emptyShown"] is True and "No draft yet" in out["empty"]
        assert "40% of the requirements collected" in out["empty"]
        assert "a thing &lt;i&gt;x&lt;/i&gt;" in out["empty"]  # escaped
        assert (
            out["chipsDisabled"] == 6
        )  # nothing to show, diff, check, undo, redo or try yet

    def test_a_build_moves_the_result_panel_and_the_graph_into_the_panes(self, probe):
        out = probe("builder_design")["built"]
        assert out["draftSlot"] == ["builder-result-panel"]
        assert out["diagramSlot"] == ["builder-result-graph"]
        assert out["statusSlot"] == ["builder-status"]
        assert out["emptyShown"] is False and out["cards"] is True
        assert out["checksBadge"] == "3"  # one error and two warnings

    def test_the_tabs_are_a_tablist_one_pane_at_a_time_with_one_tab_stop(self, probe):
        tabs = probe("builder_design")["tabs"]
        for name in ("initial", "checks", "right", "left", "home", "end"):
            one = tabs[name]
            assert len(one["selected"]) == 1 and one["selected"] == one["panes"]
            assert one["tabindex0"] == one["selected"]  # roving tabindex
        assert tabs["initial"]["selected"] == ["draft"]
        assert tabs["checks"]["selected"] == ["checks"]

    def test_arrow_keys_home_and_end_move_between_tabs(self, probe):
        tabs = probe("builder_design")["tabs"]
        assert tabs["right"]["selected"] == ["try"] and tabs["right"]["prevented"]
        assert tabs["left"]["selected"] == ["versions"]  # wraps from the first
        assert tabs["home"]["selected"] == ["draft"]
        assert tabs["end"]["selected"] == ["versions"]
        assert tabs["other"] is False  # another key is left alone
        assert tabs["unknown"]["selected"] == [
            "versions"
        ]  # an unknown tab changes nothing

    def test_checks_are_cards_with_a_fix_button_per_suggestion_and_fix_all(self, probe):
        html = probe("builder_design")["checks"]["html"]
        assert html.count("dfinding-error") == 1 and html.count("dfinding-warning") == 2
        assert 'data-design="fix" data-number="1"' in html
        assert 'data-design="fix" data-number="2"' in html
        assert 'data-design="fix-all"' in html
        assert "dwhere" in html and "hollow-state" in html and "name a key" in html
        # the finding no suggestion covers has no button of its own
        assert html.count('data-design="fix" ') == 2

    def test_a_clean_check_says_all_checks_pass(self):
        # the markup of the pass state is a string of builder_design.js (no request needed)
        assert "All checks pass" in _DESIGN_JS

    def test_versions_show_the_current_marker_and_undo_redo_follow_the_flags(
        self, probe
    ):
        html = probe("builder_design")["versionsHtml"]
        assert html.count("dver-current") == 1 and 'aria-current="step"' in html
        assert 'data-cmd="undo" data-fk="v-undo">' in html  # can_undo true: enabled
        assert 'data-cmd="redo" data-fk="v-redo" disabled' in html  # can_redo false
        assert html.index("v3") < html.index("v2") < html.index("v1")  # newest first
        assert "ddot-bad" in html and "ddot-ok" in html
        assert "second &lt;img" in html  # a change text is text

    def test_every_command_sends_its_name_args_and_session(self, probe):
        out = probe("builder_design")
        assert out["commands"] == [
            {"command": "fix", "args": {"numbers": [2]}, "sid": "s1"},
            {"command": "fix", "args": {"all": True}, "sid": "s1"},
            {"command": "fix", "args": {"run": True}, "sid": "s1"},
            {"command": "goto", "args": {"number": 1}, "sid": "s1"},
            {"command": "undo", "args": {}, "sid": "s1"},
            {"command": "show", "args": {}, "sid": "s1"},
            {"command": "check", "args": {}, "sid": "s1"},
            {"command": "diff", "args": {}, "sid": "s1"},
            {"command": "save_session", "args": {}, "sid": "s1"},
        ]
        assert out["userEcho"] is True  # the chat shows what was asked

    def test_the_try_chip_opens_the_tab_and_sends_nothing(self, probe):
        out = probe("builder_design")["chipsNoRequest"]
        assert out == {"requests": 0, "tab": ["try"]}

    def test_the_diff_tab_compares_the_previous_version_once_when_it_is_opened(
        self, probe
    ):
        """Live reading of step 17: the tab used to open on "Pick two versions" with a Compare
        button even though the last change was one click away."""
        out = probe("builder_design")["autoDiff"]
        assert out["noRepeat"] == 0  # a diff the user asked for is not asked again
        assert out["opened"] == [{"command": "diff", "args": {}, "sid": "s1"}]
        assert out["total"] == 1  # a second visit to the tab sends nothing

    def test_typed_slash_commands_map_to_commands(self, probe):
        typed = probe("builder_design")["typed"]
        assert typed == [
            {"command": "fix", "args": {"numbers": [1, 3]}},
            {"command": "fix", "args": {"all": True}},
            {"command": "diff", "args": {"a": 1, "b": 3}},
            {"command": "diff", "args": {}},
            {"command": "try", "args": {"messages": ["a", "b"]}},
            {"command": "undo", "args": {}},
            {"command": "redo", "args": {}},
            {"command": "save_session", "args": {}},
            {"command": "save_session", "args": {"name": "my draft"}},
            {"command": "goto", "args": {"number": 2}},
            {"command": "show", "args": {}},
            {"command": "check", "args": {}},
            {"command": "save", "args": {}},
            {"command": "save", "args": {"name": "my-name"}},
            {"command": "save", "args": {"name": "my-name", "allow_invalid": True}},
            {"command": "save", "args": {"allow_invalid": True}},
        ]

    def test_a_bad_slash_line_is_answered_in_the_chat_with_no_request(self, probe):
        out = probe("builder_design")["typedBad"]
        assert out["requests"] == 0 and out["text"] and out["help"]
        assert out["bubbles"] == 12  # six lines, each a user bubble and an answer
        assert out["saveHelp"] is True  # /help lists /save, /save! and /save-session

    def test_the_parser(self, probe):
        parse = probe("builder_design")["parse"]
        assert parse["fix"] == {"numbers": [2, 4]} and parse["fixAll"] == {"all": True}
        assert parse["diff"] == {"a": 2, "b": 5} and parse["tryNone"] == {}
        assert parse["goto"] == {"number": 3}
        assert "Use /diff" in parse["err"] and "starts with /" in parse["none"]

    def test_the_diff_tab_sends_the_chosen_versions_and_shows_rows_as_text(self, probe):
        out = probe("builder_design")["diff"]
        assert out["sent"] == [
            {"command": "diff", "args": {"a": 1, "b": 3}, "sid": "s1"}
        ]
        assert out["tab"] == ["diff"]
        body = out["body"]
        assert (
            "ddiff-added" in body
            and "ddiff-removed" in body
            and "ddiff-changed" in body
        )
        assert "1 added" in body and "1 removed" in body and "1 changed" in body
        assert "<img" not in body and "&lt;img" in body
        assert "Plain text" in body  # the text form stays reachable
        assert "selected" in out["controls"] and "Compare" in out["controls"]

    def test_a_diff_with_no_changes_shows_its_text(self, probe):
        assert "No change." in probe("builder_design")["diffEmpty"]

    def test_the_try_composer_is_a_model_and_an_empty_run_sends_nothing(self, probe):
        out = probe("builder_design")
        assert out["tryEmpty"] == {"requests": 0, "bubble": True}
        assert (
            'value="hello there"' in out["tryRows"]
        )  # a row added later keeps what was typed
        assert out["tryRows"].count('data-try="msg"') == 2
        assert out["tryRemoved"] == 1

    def test_an_fsm_try_sends_messages_and_shows_the_transcript(self, probe):
        out = probe("builder_design")["tryRun"]
        assert out["sent"]["args"] == {"messages": ["hello there", "second"]}
        assert out["tab"] == ["try"]
        report = out["report"]
        for part in (
            "dstatus-bad",
            "2.5 s",
            "States visited",
            "Ended in",
            "state a",
            "Data collected",
        ):
            assert part in report
        assert (
            "<img" not in report and "&lt;img" in report
        )  # greeting, turn, error and data

    def test_fix_what_failed_shows_only_for_a_run_that_did_not_pass(self, probe):
        out = probe("builder_design")
        assert 'data-design="fix-run"' in out["tryRun"]["report"]
        assert out["tryOk"] == {"fixButton": False, "status": True}

    def test_a_workflow_try_takes_inputs_and_shows_outputs_and_the_answer(self, probe):
        out = probe("builder_design")
        assert (
            'data-try="k"' in out["wfComposer"]
            and "workflow its inputs" in out["wfComposer"]
        )
        assert out["wfRun"]["sent"]["args"] == {"inputs": {"task": "do it"}}
        report = out["wfRun"]["report"]
        assert "dstatus-warn" in report and "Outputs" in report and "Answer" in report
        assert "&lt;img" in report and "<img" not in report

    def test_a_reply_that_comes_after_a_reset_paints_nothing(self, probe):
        out = probe("builder_design")["stale"]
        assert out["busy"] == {"show": True, "second": True}  # one request at a time
        assert out["late"] is False and out["onAfterReset"] is False
        assert out["workspace"] is False

    def test_progress_is_polled_while_a_request_runs_and_stops_with_it(self, probe):
        out = probe("builder_design")["progress"]
        # two polls in 1.45 s: one at 0.25 s (the stage shows at once) and one at the 1.2 s interval
        assert out["polls"] == 2
        assert "Repairing the draft" in out["line"] and "round 1 of 2" in out["line"]
        assert (
            out["time"].endswith(" s") and "s</span>" not in out["line"]
        )  # the seconds are outside the live words
        assert "aria-live" not in out["container"] and "role=" not in out["container"]
        assert out["shown"] is True and out["chipsOff"] is True
        assert out["ended"] == {"shown": False, "showOn": True}
        assert out["stopped"] == {"pollsAfterEnd": 0, "latePaint": False}

    def test_every_stage_word_is_painted_with_its_fixed_text_and_detail(self, probe):
        out = probe("builder_design")["stages"]
        assert "Writing the change" in out["edit"]
        assert "Running the try" in out["run"]
        assert "Building the draft" in out["build"]
        assert (
            "Repairing the draft" in out["repair"] and "round 2 of 2" in out["repair"]
        )
        # a stage outside the table is painted as plain Working, and its markup is escaped
        hostile = out["<img src=x onerror=alert(1)>"]
        assert "Working" in hostile and "<img" not in hostile

    def test_a_404_stops_the_poll_of_that_session_only(self, probe):
        out = probe("builder_design")["pollOff"]
        assert out["stoppedAfterFirst404"] is True
        assert out["afterResetPolls"] >= 1  # a new session polls again

    def test_a_read_only_artifact_says_why_and_refuses_what_the_model_would_write(
        self, probe
    ):
        out = probe("builder_design")["readonly"]
        assert out["noticeShown"] and "Read-only." in out["notice"]
        assert (
            "hand logic &lt;img" in out["notice"]
            or "The builder cannot edit" in out["notice"]
        )
        assert out["freeText"] == {"requests": 0, "bubble": True}
        assert out["writes"] == 0  # /fix all sent nothing
        assert out["history"] == [
            "undo",
            "goto",
        ]  # no model call: the server takes them
        assert out["reads"] == ["show", "check", "diff", "try"]
        assert out["placeholder"].startswith("Read-only:")
        assert "Changes written by the builder are off" in out["hint"]
        assert out["editBtn"] != "none" and out["adopt"] is True  # Edit JSON stays
        assert 'data-cmd="show" data-fk="chip-show" title' in out["chipsRow"]  # enabled

    def test_a_reply_with_no_design_is_todays_layout(self, probe):
        out = probe("builder_design")
        assert out["beforeDegrade"] is True
        assert out["degrade"] == {
            "on": False,
            "workspace": "",
            "chips": "",
            "header": "",
            "resultShown": "block",
            "active": False,
        }
        assert out["noDesignAtStart"]["on"] is False
        assert out["noDesignAtStart"]["workspace"] == ""  # still hidden
        assert out["noDesignAtStart"]["placeholder"].startswith(
            "Describe what you want"
        )
        # a message is a plain send: the body is exactly the old one
        assert out["noDesignSend"] == {"session_id": "s1", "message": "hello"}

    def test_the_banner_can_be_dismissed_and_a_new_text_shows_again(self, probe):
        out = probe("builder_design")["banner"]
        assert out["shown"] is False and out["html"] == ""
        assert out["sameStays"] is False and out["newShows"] is True

    def test_open_saved_and_resume_list_escaped_names_and_start_a_session(self, probe):
        out = probe("builder_design")
        assert out["open"]["btn"] is True
        assert "saved &lt;b&gt;one&lt;/b&gt;" in out["open"]["body"]
        assert "<b>one</b>" not in out["open"]["body"]
        assert (
            "read-only" in out["open"]["body"]
            and "Resume a design session" in out["open"]["body"]
        )
        starts = out["starts"]
        assert starts[1]["library_name"] == "wf1" and starts[1]["kind"] == "workflow"
        assert starts[2] == {
            "temperature": 0.7,
            "max_tokens": 4096,
            "resume_name": "draft-a",
        }
        assert (
            starts[3]["library_name"] == "saved <b>one</b>"
        )  # sent as data, shown escaped
        assert "library_name" not in starts[0]  # a plain start has no new field

    def test_a_saved_agent_is_listed_and_opened_as_an_agent(self, probe):
        """Live reading of step 17: the library names an agent's document kind `pattern`, which
        the list used to draw (and open) as an FSM."""
        out = probe("builder_design")
        body = out["open"]["body"]
        assert body.count("dchip-kind-agent") == 1 and 'data-kind="agent"' in body
        assert body.count("dchip-kind-workflow") == 1
        assert "pattern" not in body
        assert out["starts"][4]["library_name"] == "ag1"
        assert out["starts"][4]["kind"] == "agent"

    def test_a_loaded_artifact_is_offered_its_own_name_and_no_overwrite_box(
        self, probe
    ):
        out = probe("builder_design")
        # the name is offered; no Overwrite box is ticked or shown in a design session (D-051)
        assert out["savePrefill"] == {
            "name": "my-saved",
            "overwrite": False,
            "boxHidden": True,
        }
        assert out["savePrefillNew"] == {
            "name": "Bot",
            "overwrite": False,
            "boxHidden": True,
        }

    def test_hostile_text_in_cards_and_reports_stays_text(self, probe):
        out = probe("builder_design")
        for key in ("cards", "cardsAgent", "report"):
            assert "<img" not in out[key] and "&lt;img" in out[key], key
        assert out["cardsEmpty"] == ""  # no states: no card section

    def test_every_text_field_of_a_hostile_design_stays_text(self, probe):
        out = probe("builder_design")["hostileAll"]
        assert out["shown"] is True
        assert (
            out["bad"] == [] and out["chat"] is False
        )  # no pane or bubble holds a raw tag
        assert out["escapedSomewhere"] is True  # and the text is there, escaped


class TestChatInputAndMarkdownBlocks:
    """Plan 51fde95b step 12.1: the two quirks plan 52ce5464 carried."""

    def test_the_input_is_disabled_only_for_the_conversation_being_answered(
        self, probe
    ):
        out = probe("input_state")
        assert out["sendingA"] is True
        assert out["shownB"] is False
        assert out["after"] is False

    def test_a_send_in_another_conversation_is_refused_and_keeps_the_text(self, probe):
        refused = probe("input_state")["refused"]
        assert refused == {
            "value": "typed in B",
            "posts": 1,
            "toast": "Another message is still being answered",
        }

    def test_text_after_a_block_opens_its_own_paragraph(self, probe):
        out = probe("markdown_blocks")
        assert out["html"]["list_then_text"] == (
            "<ul><li>a</li><li>b</li></ul><p>After the list</p>"
        )
        assert out["html"]["ordered_then_text"].endswith("</ol><p>rest</p>")
        assert out["html"]["code_then_text"].endswith("</pre><p>after</p>")
        assert out["html"]["rule_then_text"] == '<hr class="md-hr"><p>foo</p>'
        assert all(
            out["balanced"][name]
            for name in ("list_then_text", "ordered_then_text", "code_then_text")
        )

    def test_blocks_alone_and_plain_paragraphs_are_unchanged(self, probe):
        out = probe("markdown_blocks")
        assert out["html"]["list_only"] == "<ul><li>a</li></ul>"
        assert out["html"]["plain_paragraphs"] == "<p>Para one</p><p>Para two</p>"

    def test_no_paragraph_is_opened_where_one_is_open_or_a_block_follows(self, probe):
        html = probe("markdown_blocks")["html"]
        assert html["list_gap_text"] == "<ul><li>a</li></ul><p>After</p>"
        assert html["block_run"] == (
            '<pre class="md-code-block"><code>x</code></pre><ul><li>a</li></ul>'
            '<ol><li>b</li></ol><hr class="md-hr">'
            '<pre class="md-code-block"><code>y</code></pre>'
        )


class TestUsageTiles:
    """Plan 51fde95b step 12.2: the LLM usage row of the dashboard."""

    def test_the_tiles_show_once_a_meter_reports_and_hide_when_none_does(self, probe):
        out = probe("usage_tiles")
        assert out["withUsage"] == {"display": "", "tiles": ["7", "12", "2"]}
        assert out["without"]["display"] == "none"


class TestConversationSignals:
    """Plan 51fde95b step 12.3a: the drawer shows the cut-off flag and the classifier records."""

    def test_the_drawer_shows_them_escaped_and_only_when_present(self, probe):
        out = probe("conv_signals")
        assert out["none"] == [False, False, False]
        assert out["some"] == [True, True, True, True]
        assert out["raw_tags"] is False


class TestEventLogView:
    """Plan 51fde95b step 12.3b: the Event log panel of the Logs page."""

    def test_the_list_says_when_there_is_no_log_and_escapes_ids(self, probe):
        out = probe("eventlog_view")
        # the whole panel is hidden while the monitor has no event log, and shown once it has one
        assert out["unavailable"] == "none" and out["available_panel"] == ""
        assert out["list"] == [True, True, False]

    def test_the_timeline_is_escaped_summarised_and_says_when_cut(self, probe):
        out = probe("eventlog_view")
        # summary, cut note, escaped text, no raw tag, header row plus two events
        assert out["view"] == [True, True, True, False, 3]
        assert out["complete"] is True

    def test_a_damaged_log_says_where_the_reading_stopped(self, probe):
        assert probe("eventlog_view")["damaged"] == [True, False]

    def test_a_refusal_and_the_id_in_the_path(self, probe):
        out = probe("eventlog_view")
        assert out["failure"] is True
        assert out["path"] == "/api/eventlog/a%20b%2Fc"


class TestLaunchFlows:
    """A created instance is never a failed launch; no stale timer."""

    def test_a_failed_first_start_says_the_instance_was_launched(self, probe):
        out = probe("stale_state")["fsm_partial"]
        text = out["after"]["status"]
        assert "Launch failed" not in text
        assert "Launched: L1, but starting the first conversation failed" in text
        assert "LLM operation timed out" in text
        # G4: the button stays disabled in the window; one launch POST; then Control, modal closed.
        assert out["after"]["disabled"] is True
        assert (out["launches"], out["ran"], out["pages"]) == (1, 1, ["control"])
        assert (out["modal"], out["disabled"]) == ("none", False)

    def test_a_refused_first_post_is_still_launch_failed(self, probe):
        out = probe("stale_state")["fsm_first_failed"]
        assert "Launch failed: bad preset" in out["status"]
        assert (out["disabled"], out["timers"], out["pages"], out["posts"]) == (
            False,
            0,
            [],
            1,
        )

    @pytest.mark.parametrize("name", ["fsm", "agent"])
    def test_a_close_in_the_window_cancels_the_navigation(self, probe, name):
        out = probe("stale_state")
        assert out[f"{name}_stays_open"]["pages"] == ["control"]
        for mode in ("closed", "closed_and_reopened"):
            row = out[f"{name}_{mode}"]
            assert row["pages"] == [] and row["drawer"] == 0, mode
            assert row["disabled_in_window"] is True and row["disabled"] is False
        assert out[f"{name}_closed"]["modal"] == "none"
        assert out[f"{name}_closed_and_reopened"]["modal"] == "flex"

    def test_a_close_while_the_start_is_in_flight_navigates_nowhere(self, probe):
        out = probe("stale_state")["fsm_closed_during_start"]
        assert (out["pages"], out["drawer"], out["disabled"]) == ([], 0, False)

    def test_a_failed_capabilities_fetch_blocks_nothing_and_is_shown_once(self, probe):
        out = probe("stale_state")["capabilities"]
        assert out["defaults"] == {"fsm": True, "agents": True}
        assert out["kept"] == out["defaults"]
        assert out["toasts"] == 1
        assert out["agent_posts"] == 1
        assert "not installed" not in out["agent_status"]

    def test_the_tool_template_options_are_built_with_textcontent(self, probe):
        out = probe("stale_state")["tool_templates"]
        assert out["count"] == 16 and out["innerHTML"] == ""
        assert out["first"] == ["", "-- Add a tool from templates --"]
        assert out["search"] == [
            "search",
            "search \u2014 Search the web for information on a topic",
        ]

    def test_the_builder_fsm_launch_keeps_the_launched_wording(self, probe):
        out = probe("stale_state")["builder_partial"]
        assert "Launch failed" not in out["status"]
        assert (
            "Launched: L1, but starting the first conversation failed" in out["status"]
        )
        assert (out["disabled"], out["pages_before"]) == (True, [])
        assert (out["pages"], out["disabled_after"], out["launches"]) == (
            ["control"],
            False,
            1,
        )

    def test_two_clicks_on_the_builder_launch_make_one_fsm(self, probe):
        out = probe("stale_state")["builder_double"]
        assert out["inFlight"] == {"disabled": True, "launches": 1}
        assert (out["launches"], out["disabled_after"]) == (1, False)

    def test_a_refused_builder_launch_re_enables_the_button_for_a_retry(self, probe):
        out = probe("stale_state")["builder_first_failed"]
        assert out["disabled"] is True and out["disabled_after"] is False
        assert "Launch failed: bad definition" in out["status"]
        assert (out["timers"], out["retry_launches"]) == (0, 2)

    def test_the_launch_page_has_one_timer_and_builds_no_options_with_markup(self):
        text = (_STATIC / "pages" / "launch.js").read_text(encoding="utf-8")
        assert (
            text.count("setTimeout(") == 1
        )  # _afterLaunch: every path shares its guard
        assert "innerHTML +=" not in text


class TestConversationDetailRaces:
    """A superseded failure paints nothing, a failure says why, focus follows the view."""

    def test_a_superseded_failure_does_not_replace_the_newer_view(self, probe):
        out = probe("stale_state")["detail_superseded"]
        assert out["before"]["live"] is True and out["before"]["input"] == "block"
        assert out["after"] == out["before"]
        assert out["selected"] == "B"

    def test_the_current_failure_shows_the_server_reason_escaped_and_hides_the_input(
        self, probe
    ):
        out = probe("stale_state")["detail_current_fails"]
        assert out["error"] == "Failed to load conversation: ended &lt;b&gt;A&lt;/b&gt;"
        assert out["input"] == "none"

    def test_a_failure_after_the_drawer_went_back_paints_nothing(self, probe):
        out = probe("stale_state")["detail_after_back"]
        assert out["prior"] is True and out["error"] is None and out["input"] == "block"

    def test_focus_moves_only_while_the_same_visible_conversation_is_shown(self, probe):
        out = probe("stale_state")["focus"]
        assert out["stays"] == {"focused": 1, "disabled": False}
        # the shared input is released in every case, focused only when it is this reply's to take
        assert out["switched"] == {"focused": 0, "disabled": False}
        assert out["terminal"] == {"focused": 0, "disabled": False}


class TestEventLogLoadMore:
    """Load more by `since_seq`, a request token, errors keep the earlier pages."""

    def test_load_more_appends_the_next_pages_and_ends_with_a_marker(self, probe):
        out = probe("stale_state")["eventlog_more"]
        # the first page is not asked again; each later page starts after the last seq shown
        assert out["asked"] == [
            "GET /api/eventlog/abc",
            "GET /api/eventlog/abc?since_seq=200",
            "GET /api/eventlog/abc?since_seq=400",
        ]
        assert out["first"] == {
            "seqs": 200,
            "more": True,
            "notice": True,
            "end": False,
        }
        assert out["second"]["seqs"] == 400 and out["second"]["more"] is True
        # page 2 is no longer "the first events only" (plan bae35b90 step 11, g)
        assert out["second"]["notice"] is False and out["second"]["headers"] == 1
        third = out["third"]
        assert (third["rows"], third["unique"], third["last"]) == (450, 450, 450)
        assert third["more"] is False and third["notice"] is False
        assert third["end"] is True and third["headers"] == 1
        assert out["asked_after_end"] == 0

    def test_hostile_text_in_a_later_page_is_escaped(self, probe):
        second = probe("stale_state")["eventlog_more"]["second"]
        assert second["escaped"] is True and second["raw"] is False

    def test_a_second_click_while_a_page_is_in_flight_asks_once(self, probe):
        out = probe("stale_state")["eventlog_double_click"]
        assert out["asked"] == [
            "GET /api/eventlog/abc",
            "GET /api/eventlog/abc?since_seq=200",
        ]
        assert out["rows"] == 400

    def test_a_failed_page_keeps_the_earlier_pages_and_can_be_retried(self, probe):
        out = probe("stale_state")["eventlog_error"]
        assert out["rows"] == 200 and out["error"] is True and out["raw"] is False
        assert out["more"] is True
        assert out["rows_after"] == 400 and out["error_after"] is False

    def test_a_slow_log_never_paints_over_a_newer_one(self, probe):
        out = probe("stale_state")["eventlog_open_race"]
        assert out["b_shown"] is True and out["final_b"] is True
        assert out["final_rows"] == 200

    def test_a_late_page_of_a_replaced_log_is_dropped_and_logs_are_never_mixed(
        self, probe
    ):
        out = probe("stale_state")["eventlog_more_race"]
        assert out["rows"] == 200 and out["b_only"] is True
        assert out["next_rows"] == 400 and out["next_b_only"] is True
        assert out["asked"] == [
            "GET /api/eventlog/A?since_seq=200",
            "GET /api/eventlog/B?since_seq=200",
        ]

    def test_a_stale_failed_open_paints_nothing(self, probe):
        assert probe("stale_state")["eventlog_stale_failure"] == {"b_only": True}

    def test_every_column_of_a_row_and_the_head_are_escaped(self, probe):
        out = probe("stale_state")["eventlog_hostile"]
        assert out == {"raw": [], "escaped": 5}

    def test_a_load_more_click_while_another_log_opens_does_not_supersede_that_open(
        self, probe
    ):
        out = probe("stale_state")["eventlog_more_during_open"]
        assert out["b_only"] is True
        assert out["asked"] == ["GET /api/eventlog/A", "GET /api/eventlog/B"]

    def test_the_rendered_rows_are_bounded_and_the_view_says_where_the_log_continues(
        self, probe
    ):
        out = probe("stale_state")["eventlog_cap"]
        assert out["rows"] == 2000 and out["more"] is False
        assert (
            out["line"]
            == "Showing the first 2000 events; the log continues after seq 2000"
        )
        assert out["asked"] == 10  # the open and nine pages: no request past the cap

    def test_a_failed_open_leaves_no_load_more_to_click(self, probe):
        out = probe("stale_state")["eventlog_failed_open"]
        assert out == {"error": True, "more": False, "asked_more": 0}

    def test_the_action_is_wired_and_the_row_cap_is_one_named_constant(self):
        app = (_STATIC / "app.js").read_text(encoding="utf-8")
        assert "'eventlog-more':" in app and "eventlog.loadMoreEventLog()" in app
        text = (_STATIC / "pages" / "eventlog.js").read_text(encoding="utf-8")
        assert text.count("EVENTLOG_MAX_ROWS") >= 2
        assert "innerHTML +=" not in text


class TestBuilderStartInputAndStatusTiming:
    """The input waits for the start reply, an edit with no states hides the graph."""

    def test_the_input_area_is_shown_only_after_the_start_reply(self, probe):
        out = probe("stale_state")["builder_input_start"]
        assert out == {"pending": "none", "after": "flex"}

    def test_a_failed_start_leaves_the_input_hidden_and_shows_the_error(self, probe):
        out = probe("stale_state")["builder_input_failed"]
        assert out == {"input": "none", "error": True}

    def test_a_superseded_start_reply_never_shows_the_input(self, probe):
        out = probe("stale_state")["builder_input_superseded"]
        assert out == {"after_stale": "none", "after_current": "flex"}

    def test_a_finished_build_keeps_the_input_for_a_refine(self, probe):
        assert probe("stale_state")["builder_input_complete"] == "flex"

    def test_the_build_status_paints_at_once_and_the_reply_replaces_it(self, probe):
        out = probe("stale_state")["builder_status_first"]
        assert re.search(r"Building artifact\.\.\. 0 s", out["first"])
        assert "Session active" in out["after"]

    def test_an_edit_with_no_states_hides_the_old_result_graph(self, probe):
        out = probe("stale_state")["builder_edit_graph"]
        assert out == {
            "before": "block",
            "with_states": "block",
            "no_states": "none",
            "again": "block",
            "empty_states": "none",
        }
        assert probe("stale_state")["builder_edit_workflow_graph"] == "none"


class TestSmallUiFixes:
    """Graph rows, empty graph, CRLF markdown, six metric columns."""

    def test_a_row_starts_below_the_previous_rows_own_height(self, probe):
        out = probe("stale_state")["graph_rows"]
        assert out == {"overlaps": [], "row1_minus_row0": 860, "row2_minus_row1": 220}

    def test_a_taller_second_row_does_not_move_the_row_above_it(self, probe):
        out = probe("stale_state")["graph_rows_tall_second"]
        assert out == {"overlaps": [], "row1_minus_row0": 220, "row2_minus_row1": 540}

    def test_graphs_of_one_row_and_of_equal_rows_keep_every_byte(self, probe):
        # The sha1 of the whole svg markup and the viewBox were computed once for the layout of a one-row graph.
        assert probe("stale_state")["graph_unmoved"] == {
            "one": ["f263de7bd06eb1280c2d5f36c1708c720105b48d", "0 0 900 400"],
            "two": ["776132f4d6d901c5be55d72d187e5e1091a2511a", "0 0 1500 460"],
        }

    def test_an_empty_graph_clears_the_svg_and_never_writes_an_infinite_viewbox(
        self, probe
    ):
        out = probe("stale_state")["graph_empty"]
        assert out["html"] == "" and out["viewBox"] is None and out["bad"] is False
        assert out["threw"] is None and out["no_nodes_key"] is None

    def test_crlf_and_cr_text_render_as_lf_text(self, probe):
        out = probe("stale_state")["markdown_crlf"]
        assert out["fence"] and out["same_as_lf"] and out["cr_same_as_lf"]
        assert out["stray_cr"] is False and out["lists"] == [True, True]
        assert out["paragraphs"] is True

    def test_the_escape_still_comes_first_in_a_crlf_fence(self, probe):
        out = probe("stale_state")["markdown_crlf_hostile"]
        assert out == {"raw": False, "fence": True, "img": True}

    def test_the_markdown_normalisation_runs_after_the_escape(self):
        text = (_STATIC / "utils" / "markdown.js").read_text(encoding="utf-8")
        line = next(ln for ln in text.splitlines() if "let s = esc(text)" in ln)
        assert line.index("esc(text)") < line.index(r"/\r\n?/g")

    def test_the_first_metrics_row_has_a_column_for_every_card(self):
        html = (_STATIC.parent / "templates" / "index.html").read_text(encoding="utf-8")
        row = html.split('<div class="metrics-row">')[1].split(
            '<div class="metrics-row"'
        )[0]
        cards = row.count('<div class="metric-card')
        css = (_STATIC / "style.css").read_text(encoding="utf-8")
        rule = re.search(r"\n\.metrics-row \{([^}]*)\}", css)[1]
        template = re.search(r"grid-template-columns:\s*([^;]+);", rule)[1]

        def tracks(text: str) -> int:
            total = 0
            for repeat, _token in re.findall(r"repeat\((\d+),\s*[^)]+\)|(\S+)", text):
                total += int(repeat) if repeat else 1
            return total

        assert cards == 5 and tracks(template) == cards
        # the two breakpoint rules are unchanged: 3 columns hold five cards in two rows, 2 columns the hero apart
        assert (
            "@media (max-width: 1200px) {\n    .metrics-row { grid-template-columns: repeat(3, 1fr); }"
            in css
        )
        assert ".metrics-row { grid-template-columns: repeat(2, 1fr); }" in css


class TestVisualizerEmptyOption:
    """The empty option clears the view and a late reply cannot undo it."""

    def test_the_empty_agent_option_clears_the_svg_info_and_table(self, probe):
        out = probe("stale_state")["viz_empty_agent"]
        assert out["drawn"] is True and out["drew"] is True and out["cleared"] is None
        assert out["svg"] == "" and out["rows"] == ""
        # The tab has the layout of the FSM tab: an empty view shows the hint over the graph and hides the
        # details panel.
        assert out["info"] == "" and out["source_after_clear"] == ""
        assert out["hint"] == "Select an agent type to visualize"
        assert out["hint_display"] == ""
        assert out["details_after_draw"] == "" and out["details_after_clear"] == "none"

    def test_a_reply_that_lands_after_the_clear_paints_nothing(self, probe):
        out = probe("stale_state")["viz_late_after_clear"]
        assert out == {"svg": "", "rows": "", "info": False, "returned": None}

    def test_a_reply_of_an_older_request_never_paints_over_a_newer_one(self, probe):
        out = probe("stale_state")["viz_late_after_newer"]
        assert out == {"info_is_b": True, "info_is_a": False}

    def test_the_empty_info_texts_are_the_words_of_the_template(self):
        html = (_STATIC.parent / "templates" / "index.html").read_text(encoding="utf-8")
        text = (_STATIC / "pages" / "visualizer.js").read_text(encoding="utf-8")
        words = "Select an agent type to visualize"
        assert words in html and words in text


class TestLogsClearCursor:
    """Clear survives every rebuild of the stream; a later record shows."""

    def test_cleared_records_stay_hidden_after_a_pill_a_search_and_a_page_show(
        self, probe
    ):
        out = probe("stale_state")["logs_clear"]
        assert out["refreshed"] == 3 and out["cleared"] == 0
        for key in (
            "refresh_after_clear",
            "pill_off",
            "pill_on",
            "search",
            "page_show",
            "sync",
        ):
            assert out[key] == 0, key

    def test_a_record_that_arrives_after_the_clear_shows_and_stays(self, probe):
        out = probe("stale_state")["logs_clear"]
        assert out["new_by_refresh"] == 1 and out["new_by_append"] == 2
        assert out["new_after_toggles"] == 2 and out["pill_text"] == "Info (2)"

    def test_a_second_clear_hides_those_too_and_a_later_record_shows(self, probe):
        out = probe("stale_state")["logs_clear"]
        assert out["second_clear"] == 0 and out["after_second_clear"] == 1


class TestLaunchAndVisualizerNotes:
    def test_the_first_start_failure_is_also_a_toast(self, probe):
        out = probe("stale_state")
        assert out["fsm_partial"]["toast"] == 1
        assert out["builder_partial"]["toast"] == 1

    def test_the_window_of_an_earlier_launch_never_frees_the_button_of_a_newer_one(
        self, probe
    ):
        out = probe("stale_state")["launch_newer_owns_button"]
        assert out["posts"] == 2 and out["before"] is True
        assert out["afterA"] == {"disabled": True, "text": "Launching..."}
        assert out["afterB"] == {"disabled": False, "text": "Launch Agent"}

    def test_a_superseded_visualizer_failure_shows_no_toast(self, probe):
        out = probe("stale_state")["viz_late_failure"]
        assert out["returned"] is None and out["late_toasts"] == 0
        assert out["current_returned"] is False and out["current_toasts"] == 1


class TestLogsClearAcrossLevels:
    """Clear holds across a pill that lowers the minimum level (the server filters by level)."""

    def test_a_debug_record_from_before_the_clear_stays_hidden(self, probe):
        out = probe("stale_state")["logs_clear_levels"]
        assert out["shown_before"] == 2 and out["after_clear"] == 0
        assert (
            out["cursor_request"] == 1
        )  # one unfiltered request for the newest record
        assert out["debug_on"] == 0

    def test_an_info_record_from_before_the_clear_stays_hidden(self, probe):
        out = probe("stale_state")["logs_clear_levels"]
        assert out["info_off_shown"] == 1 and out["info_on"] == 0

    def test_a_record_after_the_clear_shows_at_any_level(self, probe):
        out = probe("stale_state")["logs_clear_levels"]
        assert out["new_debug"] == 1 and out["new_info"] == 2
        assert out["info_new"] == 1

    def test_a_late_reply_of_an_earlier_clear_never_moves_the_cursor_back(self, probe):
        assert probe("stale_state")["logs_clear_levels"]["late_reply"] == 0

    def test_a_failed_cursor_request_leaves_the_keys_as_the_guard(self, probe):
        assert probe("stale_state")["logs_clear_levels"]["cursor_failed"] == 0


class TestLogsClearWaitsAndSearchMatchesWhatIsShown:
    """Plan 9283c1fd step 7 (B5a, B5b): Clear waits for its cursor before a rebuild filters, and the
    search reads the one text the entry shows (module:line, [conversation id], message)."""

    def test_a_pill_toggled_while_the_clear_cursor_is_held_shows_nothing_old(
        self, probe
    ):
        out = probe("stale_state")["logs_clear_pending"]
        assert out["shown_before"] == 1
        assert out["during"] == 0  # the rebuild waits for the cursor
        assert out["after_landing"] == 0  # and drops the record from before the Clear

    def test_a_cursor_request_that_never_answers_does_not_freeze_a_refresh(self, probe):
        out = probe("stale_state")["logs_clear_hung_cursor"]
        # while the bounded timer is pending the refresh waits; once it fires the refresh fetches and settles
        assert out["ms_in_range"] is True
        assert out["settled_before_timer"] is False
        assert out["requests_before_timer"] == 0
        assert out["settled_after_timer"] is True
        assert out["requests_after_timer"] == 1

    def test_the_search_matches_the_module_and_the_conversation_id_and_the_message(
        self, probe
    ):
        out = probe("stale_state")["logs_search"]
        assert out["module"] == 2 and out["module_highlight"] is True
        assert out["conversation"] == 1 and out["conversation_upper"] == 1
        assert out["conversation_highlight"] is True
        assert out["message"] == 1 and out["line_and_message"] == 1
        assert out["no_match"] == 0

    def test_a_search_with_regex_characters_matches_and_highlights_and_never_fails(
        self, probe
    ):
        out = probe("stale_state")["logs_search"]
        assert out["regex_chars"] == 1 and out["regex_highlight"] is True
        assert out["regex_toasts"] == 0

    def test_the_websocket_append_path_filters_with_the_same_text(self, probe):
        out = probe("stale_state")["logs_search"]
        assert out["append_before"] == 0
        assert out["append_by_conversation"] == 1 and out["append_by_module"] == 2

    def test_the_highlight_and_both_filters_read_one_function(self):
        text = (_STATIC / "pages" / "logs.js").read_text(encoding="utf-8")
        assert (
            text.count("_logText(") >= 4
        )  # the definition, the highlight, two filters
        assert "r.message ?? ''" not in text  # no filter reads the message alone


class TestMarkdownFencesAndItalicRuns:
    """Plan 9283c1fd step 7 (B6a, B6b); `markdown.mjs` and `markdown_blocks.mjs` stay as they were."""

    CODE = '<pre class="md-code-block"><code>*a* **b** _c_ __d__</code></pre>'

    @pytest.mark.parametrize(
        "info",
        ["c++", "c#", "ts-node", "objective-c", "js  ", "js", ""],
    )
    def test_a_fence_with_any_info_string_is_a_code_block_and_the_body_stays_raw(
        self, probe, info
    ):
        assert probe("markdown_fences")["fence"][info] == self.CODE

    @pytest.mark.parametrize(
        "info",
        ["<script>alert(1)</script>", "<img src=x onerror=alert(1)>"],
    )
    def test_a_hostile_info_string_is_dropped_never_emitted(self, probe, info):
        html = probe("markdown_fences")["fence"][info]
        assert html == self.CODE
        assert "<script" not in html and "<img" not in html and "alert" not in html

    def test_a_fence_info_string_with_a_trailing_space_before_crlf_is_a_block(
        self, probe
    ):
        out = probe("markdown_fences")
        assert out["fence_crlf_info"] == (
            '<pre class="md-code-block"><code>int x;</code></pre>'
        )
        assert "<code>int *p;</code>" in out["fence_after_text"]
        assert "<em>" not in out["fence_after_text"]

    def test_a_backtick_in_the_info_string_is_not_a_fence(self, probe):
        html = probe("markdown_fences")["backtick_in_info"]
        assert "md-code-block" not in html and html.endswith("```</p>")

    def test_the_nested_fence_inside_backticks_is_unchanged(self, probe):
        assert probe("markdown_fences")["nested_unchanged"] == (
            '<p>`a <pre class="md-code-block"><code>x&lt;b&gt;</code></pre><p> b`</p>'
        )

    def test_runs_of_italic_all_render(self, probe):
        out = probe("markdown_fences")
        assert out["italic_pair"] == "<p><em>a</em> <em>b</em></p>"
        assert out["italic_three"] == "<p><em>a</em> <em>b</em> <em>c</em></p>"
        assert out["italic_lines"] == "<p><em>a</em><br><em>b</em></p>"
        assert out["italic_punct"] == "<p>(<em>a</em>), <em>b</em>.</p>"

    def test_identifiers_with_underscores_stay_text(self, probe):
        assert probe("markdown_fences")["identifiers"] == [
            "<p>snake_case_here</p>",
            "<p>foo_bar_baz</p>",
            "<p>http://x/a_b_c</p>",
            "<p>a_b_ c</p>",
        ]


class TestMarkdownStarEmphasisAndRule:
    """Plan c9d908d4 step 2 (C1): a star opens emphasis before a non-space and closes after one; the rule
    pass runs before the list passes. `markdown.mjs` and `markdown_blocks.mjs` stay as they were."""

    def test_a_list_marker_star_is_not_an_emphasis_opener(self, probe):
        out = probe("markdown_fences")
        assert out["star_item"] == (
            "<ul><li>item with <em>emph</em></li><li>two</li></ul>"
        )
        assert out["star_bold"] == "<ul><li><strong>b</strong> x</li></ul>"

    def test_spaced_stars_stay_text_and_tight_ones_still_emphasise(self, probe):
        out = probe("markdown_fences")
        assert out["star_spaced"] == "<p>2 * 3 * 4</p>"
        assert out["star_inside"] == "<p>a<em>b</em>c</p>"
        assert out["star_pair"] == "<p><em>a</em> <em>b</em></p>"
        # a star beside a space opens nothing and closes nothing, whichever side the space is on
        assert out["star_flank"] == ["<p>x * a* y</p>", "<p>x *a * b</p>"]

    @pytest.mark.parametrize(
        "key", ["rule_dash_list", "rule_star_list", "rule_ordered"]
    )
    def test_a_rule_between_two_lists_is_a_rule(self, probe, key):
        html = probe("markdown_fences")[key]
        assert html.count('<hr class="md-hr">') == 1
        assert html.count("<ul>") + html.count("<ol>") == 2
        assert "---" not in html and "***" not in html
        assert "<p>" not in html

    def test_hostile_text_beside_stars_is_still_escaped(self, probe):
        for html in probe("markdown_fences")["star_hostile"]:
            assert "<script" not in html and "<img" not in html and "<b>" not in html

    def test_a_seeded_fuzz_keeps_every_inline_and_list_tag_paired(self, probe):
        assert probe("markdown_fences")["fuzz"] == {"unpaired": 0, "rawTag": 0}


class TestMarkdownBlocks:
    """Plan f6945fe6 step 6: GFM tables and `>` blockquotes, after the escape (probe
    `markdown_tables.mjs`; `markdown.mjs`, `markdown_blocks.mjs` and `markdown_fences.mjs`
    stay as they were)."""

    TABLE = '<table class="md-table">'
    QUOTE = '<blockquote class="md-quote">'

    @staticmethod
    def _table(head, rows=None):
        body = "".join(rows or [])
        return (
            f'<table class="md-table"><thead>{head}</thead>'
            + (f"<tbody>{body}</tbody>" if rows else "")
            + "</table>"
        )

    def test_a_table_has_a_head_and_a_body(self, probe):
        html = probe("markdown_tables")["html"]
        expected = self._table(
            "<tr><th>a</th><th>b</th></tr>", ["<tr><td>1</td><td>2</td></tr>"]
        )
        assert html["table_basic"] == expected
        assert html["table_no_outer_pipes"] == expected

    def test_the_alignment_comes_from_the_delimiter_as_a_fixed_class(self, probe):
        html = probe("markdown_tables")["html"]
        assert html["table_align"] == self._table(
            '<tr><th class="md-al-left">l</th><th class="md-al-center">c</th>'
            '<th class="md-al-right">r</th><th>n</th></tr>',
            [
                '<tr><td class="md-al-left">1</td><td class="md-al-center">2</td>'
                '<td class="md-al-right">3</td><td>4</td></tr>'
            ],
        )

    def test_a_pipe_in_inline_code_or_escaped_stays_in_its_cell(self, probe):
        html = probe("markdown_tables")["html"]
        assert html["table_code_pipe"] == self._table(
            "<tr><th>k</th><th>v</th></tr>",
            ['<tr><td><code class="md-code-inline">a|b</code></td><td>x</td></tr>'],
        )
        assert html["table_escaped_pipe"] == self._table(
            "<tr><th>a | b</th><th>c</th></tr>"
        )

    def test_a_short_row_is_padded_and_a_long_row_is_cut(self, probe):
        html = probe("markdown_tables")["html"]
        assert html["table_short_row"] == self._table(
            "<tr><th>a</th><th>b</th><th>c</th></tr>",
            ["<tr><td>1</td><td></td><td></td></tr>"],
        )
        assert html["table_long_row"] == self._table(
            "<tr><th>a</th><th>b</th></tr>", ["<tr><td>1</td><td>2</td></tr>"]
        )
        assert html["table_head_only"] == self._table("<tr><th>a</th></tr>")

    def test_cells_get_bold_and_italic(self, probe):
        assert probe("markdown_tables")["html"]["table_inline"] == self._table(
            "<tr><th><strong>b</strong></th><th><em>i</em></th></tr>",
            ["<tr><td><em>e</em></td><td><strong>s</strong></td></tr>"],
        )

    def test_a_table_between_text_closes_and_opens_paragraphs(self, probe):
        out = probe("markdown_tables")
        one = self._table("<tr><th>a</th></tr>", ["<tr><td>1</td></tr>"])
        assert out["html"]["table_between_text"] == f"<p>before</p>{one}<p>after</p>"
        assert out["html"]["table_blank_after"] == f"{one}<p>after</p>"
        assert out["html"]["table_after_list"] == (
            "<ul><li>x</li></ul>" + self._table("<tr><th>a</th></tr>")
        )
        assert out["balanced"]["table_between_text"] is True

    def test_without_a_delimiter_row_of_as_many_cells_it_stays_text(self, probe):
        html = probe("markdown_tables")["html"]
        assert html["no_delimiter"] == "<p>a | b<br>c | d</p>"
        assert html["delimiter_no_pipe"] == '<p>a | b<br><hr class="md-hr">'
        assert html["count_mismatch"] == "<p>| a | b |<br>|---|</p>"
        assert html["fence_pipe"] == (
            '<pre class="md-code-block"><code>| a |\n|---|</code></pre>'
        )

    def test_consecutive_quote_lines_are_one_quote(self, probe):
        html = probe("markdown_tables")["html"]
        assert html["quote_simple"] == f"{self.QUOTE}<p>a<br>b</p></blockquote>"
        assert html["quote_indented"] == f"{self.QUOTE}<p>a</p></blockquote>"
        assert html["quote_code"] == (
            f'{self.QUOTE}<p>use <code class="md-code-inline">x &gt; y</code></p>'
            "</blockquote>"
        )
        assert html["not_quote"] == "<p>a &gt; b</p>"

    def test_a_quote_renders_a_list_a_table_and_a_nested_quote(self, probe):
        out = probe("markdown_tables")
        html = out["html"]
        assert html["quote_list"] == (
            f"{self.QUOTE}<p>intro<ul><li>x</li><li>y</li></ul></blockquote>"
        )
        assert html["quote_table"] == (
            self.QUOTE
            + self._table("<tr><th>a</th></tr>", ["<tr><td>1</td></tr>"])
            + "</blockquote>"
        )
        assert html["quote_nested"] == (
            f"{self.QUOTE}<p>a</p>{self.QUOTE}<p>b</p></blockquote></blockquote>"
        )
        assert out["quote_inner_same"] is True

    def test_text_around_a_quote_is_its_own_paragraph(self, probe):
        html = probe("markdown_tables")["html"]
        quote = f"{self.QUOTE}<p>q</p></blockquote>"
        assert html["quote_then_text"] == f"{quote}<p>after</p>"
        assert html["quote_blank_then_text"] == f"{quote}<p>after</p>"
        assert html["text_then_quote"] == f"<p>para</p>{quote}"

    def test_a_deep_quote_stops_nesting_and_keeps_the_rest_as_text(self, probe):
        assert probe("markdown_tables")["deep"] == {"quotes": 8, "text": True}

    def test_hostile_text_in_cells_and_quotes_renders_escaped(self, probe):
        out = probe("markdown_tables")
        hostile = (
            "&lt;script&gt;alert(1)&lt;/script&gt; &lt;img src=x onerror=alert(1)&gt;"
        )
        for key in ("hostile_table", "hostile_quote", "hostile_align"):
            assert "<script" not in out["html"][key]
            assert "<img" not in out["html"][key]
            assert "onclick=y>" not in out["html"][key]
        assert out["html"]["hostile_table"].count(hostile) == 2
        assert out["html"]["hostile_quote"].count(hostile) == 2
        assert "&lt;b class=&quot;x&quot; onclick=y&gt;" in out["html"]["hostile_align"]
        assert out["no_raw_tag"] is True and out["paired"] is True

    def test_text_with_no_table_or_quote_renders_as_before(self, probe):
        # Captured from the renderer before this step (the parent commit's markdown.js).
        out = probe("markdown_tables")
        assert out["plain"] == {
            "a > b": "<p>a &gt; b</p>",
            "x | y": "<p>x | y</p>",
            "5 > 3 and 2 < 4 | ok": "<p>5 &gt; 3 and 2 &lt; 4 | ok</p>",
            "a | b\nc | d": "<p>a | b<br>c | d</p>",
            "a | b\n---": '<p>a | b<br><hr class="md-hr">',
            "Title\n---": '<p>Title<br><hr class="md-hr">',
            "| a |": "<p>| a |</p>",
            "# H\n**b** _i_ `c|d`\n- l\n1. o\n\n```\nq | r\n```\nend": (
                '<p><strong class="md-h1">H</strong><br><strong>b</strong> '
                '<em>i</em> <code class="md-code-inline">c|d</code><ul><li>l</li>'
                '</ul><p>1. o</p><pre class="md-code-block"><code>q | r</code>'
                "</pre><p>end</p>"
            ),
            "x > y\n\n- a > b\n1. c | d": (
                "<p>x &gt; y</p><ul><li>a &gt; b</li></ul><p>1. c | d</p>"
            ),
        }
        assert out["fuzz"] == {
            "a": "9af0f3cadbbdeefde4d8cf35348db94326c9f137",
            "b": "0246ec49521e15fb335eb96bc8da0b65fd318aff",
        }

    def test_a_wide_or_long_table_renders_in_linear_time(self, probe):
        # Review B1: a row is split once and at most 64 columns are drawn. Before, every row
        # was split once per column: 16000 columns took 99 s and 64 x 3000 rows about 2 s.
        big = probe("markdown_tables")["big"]
        assert big["wide"]["ms"] < 1000 and big["long"]["ms"] < 1000, big
        assert (big["wide"]["th"], big["wide"]["td"], big["wide"]["tr"]) == (64, 0, 1)
        assert (big["long"]["th"], big["long"]["td"], big["long"]["tr"]) == (
            64,
            192000,
            3001,
        )
        # a 70-column table draws its first 64 columns, the rest dropped like extra cells
        assert big["capped"] == {"th": 64, "td": 64, "last": True}

    def test_the_stored_text_box_draws_no_ligatures(self):
        # Review B1, measured in headless Chromium: with the mono font's ligatures the text box
        # took 22 s to lay out a 64 KB table line, 0.24 s without (no probe can lay out text)
        css = (_STATIC / "style.css").read_text(encoding="utf-8")
        block = css[css.index(".knowledge-editor {") :]
        assert "font-variant-ligatures: none;" in block[: block.index("}")]


class TestDrawerDirectOpen:
    """A conversation opened straight in the drawer fetches no hidden detail."""

    def test_the_request_census_is_the_conversation_alone(self, probe):
        out = probe("stale_state")["drawer_direct"]
        assert out["census"] == ["/api/conversations/c"]
        # the owning FSM is still the drawer selection and the 2 s poll still runs
        assert out["chosen"] == {"id": "I", "type": "fsm", "conv": "c", "polling": True}

    def test_back_asks_for_the_instance_detail(self, probe):
        out = probe("stale_state")["drawer_back"]
        assert out["census"] == [
            "/api/fsm/I/conversations",
            "/api/instances/I/events?limit=100",
        ]
        assert out["chosen"]["id"] == "I" and out["chosen"]["conv"] is None

    def test_a_plain_open_and_an_already_selected_instance_are_as_before(self, probe):
        out = probe("stale_state")
        assert out["drawer_plain_open"] == [
            "/api/fsm/I/conversations",
            "/api/instances/I/events?limit=100",
        ]
        assert out["drawer_already_selected"] == ["/api/conversations/c"]


class TestInstanceList:
    """Plan 9283c1fd step 5 (B3, O1, the dead trace path): `refreshInstances`, `hashInstances`
    and the drawer of a finished agent, over the stub DOM (no browser)."""

    def test_a_failed_first_fetch_leaves_no_spinner_and_one_toast(self, probe):
        out = probe("instance_list")["failed_first"]
        assert out == {
            "grid": "",
            "spinner": False,
            "toasts": ["Failed to refresh instances"],
        }

    def test_an_empty_monitor_polled_twice_never_keeps_the_spinner(self, probe):
        out = probe("instance_list")
        assert out["empty_first"] == "" and out["empty_second"] == ""
        assert out["empty_hint"] == "block"

    def test_an_older_slow_reply_never_overwrites_a_newer_one(self, probe):
        out = probe("instance_list")
        assert out["late_ok"] == {
            "ids": ["new"],
            "grid_old": False,
            "grid_new": True,
            "spinner": False,
        }

    def test_an_older_failure_after_a_newer_success_toasts_nothing(self, probe):
        out = probe("instance_list")["late_fail"]
        assert out == {"ids": ["new2"], "toasts": [], "spinner": False}

    def test_only_the_latest_request_clears_the_spinner(self, probe):
        out = probe("instance_list")
        assert out["latest_clears"] == {"grid": "", "toasts": []}
        assert out["superseded_keeps_spinner"] == {
            "whileLatestOut": True,
            "afterLatest": "",
        }

    def test_a_count_change_alone_refreshes_the_grid_and_the_table(self, probe):
        out = probe("instance_list")
        assert out["counts_before"] == {
            "grid": ["0 conversations"],
            "table": ["0 convs"],
        }
        assert out["conversation_count_change"] == {
            "grid": ["3 conversations"],
            "table": ["3 convs"],
        }

    def test_an_attached_api_conversation_row_has_an_action_and_others_keep_theirs(
        self, probe
    ):
        """O3: a row of `fsm_conversation` with no instance id is clickable (read-only view); an
        agent or workflow row with none stays inert; the item id is escaped."""
        rows = probe("instance_list")["activity_rows"]
        assert [(r["action"], r["instance"], r["item"]) for r in rows] == [
            (True, "", "att1"),
            (True, "F1", "c1"),
            (True, "", "&lt;b&gt;x&lt;/b&gt;"),
            (False, None, None),
        ]
        assert not any(r["raw_tag"] for r in rows)

    def test_a_poll_with_the_same_data_writes_nothing_to_the_page(self, probe):
        """Plan fbd481b2 step 11: the 10 second poll rebuilt the activity table (and the grid
        while a search is typed) every time, which drops the hover and flickers; a changed row
        is still painted."""
        out = probe("instance_list")
        assert out["same_activity_writes"] == 0
        assert out["changed_activity_writes"] == 1
        assert out["same_grid_search_writes"] == 0
        assert out["empty_poll_writes"] == {"grid": 0, "activity": 0}

    def test_the_websocket_gate_passes_a_count_change(self, probe):
        out = probe("instance_list")["ws_gate"]
        # first list, the same list again (gated), a count change
        assert out == {"paints": [1, 1, 2], "count": 3}

    def test_a_finished_agent_drawer_has_the_tool_call_fallback_and_no_trace_block(
        self, probe
    ):
        out = probe("instance_list")["agent_drawer"]
        assert out["tool_calls"] and out["escaped"]
        assert out["same_with_steps_in_result"] is True
        assert out["trace_block"] is False
        assert out["result_fetches"] == 0  # the result route fed only the trace block

    def test_no_page_or_action_table_names_the_deleted_trace_handlers(self):
        names = ("toggle-trace-step", "expand-all-trace", "collapse-all-trace")
        names += ("toggleTraceStep", "toggleAllTraceSteps", "_TRACE_STATES")
        for path in _STATIC.rglob("*.js"):
            text = path.read_text(encoding="utf-8")
            assert [n for n in names if n in text] == [], path.name


class TestJsonColouring:
    """Plan 51fde95b step 14 (D-040): `utils/json_highlight.js` and every page that shows JSON."""

    @pytest.mark.parametrize("name", ["json_highlight", "json_surfaces"])
    def test_every_check_of_the_probe_holds(self, probe, name):
        # json_highlight: bytes kept, token types, key vs string, numbers, escapes, invalid text plain,
        # the size cap, deep nesting, HTML stays text. json_surfaces: the event log, the conversation
        # drawer, the Builder result and state, the workflow and agent drawers.
        assert [k for k, v in probe(name).items() if v is not True] == []

    def test_the_colours_have_4_5_to_1_contrast_on_every_surface(self):
        # style.css has one (dark) theme: no prefers-color-scheme and no data-theme rule, so the six
        # variables live in :root. A second theme must restate them, and this test must then cover it.
        css = (_STATIC / "style.css").read_text(encoding="utf-8")
        assert "prefers-color-scheme" not in css and "data-theme" not in css
        root = css.split(":root {")[1].split("\n}")[0]

        def colour(name: str) -> float:
            hex_ = re.search(rf"--{name}:\s*#([0-9a-fA-F]{{6}})", root)[1]
            rgb = [int(hex_[i : i + 2], 16) / 255 for i in (0, 2, 4)]
            lin = [
                c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb
            ]
            return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

        surfaces = ("bg", "bg-secondary", "surface", "surface-alt", "surface-hover")
        for kind in ("key", "string", "number", "bool", "null", "punct"):
            assert f".json-{kind}" in css and f"color: var(--json-{kind})" in css
            lum = colour(f"json-{kind}")
            for surface in surfaces:
                hi, lo = sorted((lum, colour(surface)), reverse=True)
                assert (hi + 0.05) / (lo + 0.05) >= 4.5, (kind, surface)


class TestCosmeticSourceRows:
    """Plan c9d908d4 step 2 (C2, C3): rows over the source text, no browser."""

    def test_the_json_overlay_draws_no_webkit_scrollbar_thumb(self):
        css = (_STATIC / "style.css").read_text(encoding="utf-8")
        rule = re.search(r"\.json-overlay::-webkit-scrollbar-thumb\s*\{([^}]*)\}", css)
        assert rule and re.search(r"background:\s*transparent", rule[1])
        # its scroll gutter must equal the textarea's: the overlay is never taken out of the layout
        for block in re.findall(r"\.json-overlay\s*\{([^}]*)\}", css):
            assert "display: none" not in block and "scrollbar-width: none" not in block

    def test_the_builder_state_panel_has_no_requirements_branch(self):
        src = (_STATIC / "pages" / "builder.js").read_text(encoding="utf-8")
        assert "requirements" not in src and "state.context" not in src


class TestBuilderSaveToLibrary:
    """Plan 276ef57a step 8: Save to library beside Download, on the real module and a DOM stand-in.

    Rendering is not verified in a browser (none exists here): these rows run the page code
    and read the elements the stand-in holds.
    """

    def test_a_valid_fsm_shows_the_form_with_its_name_and_the_notes(self, probe):
        out = probe("builder_library")["valid"]
        assert (out["panel"], out["form"], out["noteShown"]) == ("block", "", "none")
        assert out["name"] == "My Bot" and out["overwrite"] is False
        assert out["libraryCalls"] == 1
        # warnings and the repair rounds show, the warning text escaped
        assert "Warnings (1)" in out["notes"]
        assert "w1 &lt;b&gt;x&lt;/b&gt;" in out["notes"] and "<b>" not in out["notes"]
        assert "2 extra rounds" in out["notes"]
        assert out["spec"] == "none"

    def test_a_finished_build_keeps_its_input_and_a_message_is_a_refine(self, probe):
        out = probe("builder_library")
        assert out["valid"]["inputArea"] == "flex"
        sent = out["completed_send"]
        assert (sent["sends"], sent["input"]) == (1, "flex")
        assert "refine" in sent["placeholder"] and "refine" not in out["after_reset"]
        assert "Refining artifact" in sent["refining"] and sent["whileSending"] is True
        assert sent["after"] == {"disabled": False, "value": "", "panel": "block"}
        # the refined artifact is what the save box now holds and posts
        assert out["refined_save"] == {
            "name": "Refined Bot",
            "saved": "Refined Bot",
            "document": "Refined Bot",
        }

    def test_the_save_posts_the_artifact_name_and_the_overwrite_flag(self, probe):
        out = probe("builder_library")
        save = out["save"]
        assert save["posts"] == 1  # a second click while the first is in flight
        assert save["body"]["name"] == "My Bot"
        assert save["body"]["overwrite"] is False  # sent, false, never omitted
        assert save["body"]["fsm_json"]["initial_state"] == "a"
        assert (save["during"], save["after"]) == (True, False)
        assert "Saved as my-bot (fsms/my-bot.json)" in save["status"]
        assert "Warnings (1)" in save["status"]
        assert "State &lt;i&gt;a&lt;/i&gt; is silent" in save["status"]
        assert out["overwrite"] == {"name": "renamed", "overwrite": True}

    def test_a_409_says_to_tick_overwrite_and_a_refusal_is_escaped_text(self, probe):
        out = probe("builder_library")
        assert "an FSM named my-bot exists" in out["exists"]["status"]
        assert "Tick Overwrite" in out["exists"]["status"]
        assert "Tick Overwrite" not in out["refused"]["status"]
        assert "&lt;script&gt;" in out["refused"]["status"]
        assert "<script>" not in out["refused"]["status"]

    def test_an_empty_name_and_an_open_editor_post_nothing(self, probe):
        guards = probe("builder_library")["guards"]
        assert guards["emptyName"]["posts"] == 0
        assert "Enter a name" in guards["emptyName"]["status"]
        assert guards["editorOpen"]["posts"] == 0
        assert "Apply the JSON edit first" in guards["editorOpen"]["status"]

    def test_no_library_is_a_note_that_says_how_to_turn_it_on_not_an_error(self, probe):
        for key in ("no_library", "save_404"):
            out = probe("builder_library")[key]
            assert out["panel"] == "block", key
            assert out["form"] == "none", key
            assert out["noteShown"] == "block", key
            assert "--library DIR" in out["note"], key
        assert probe("builder_library")["no_library"]["posts"] == 0
        # a 404 of the save paints the note and no error line
        assert probe("builder_library")["save_404"]["status"] == ""

    def test_a_failed_lookup_keeps_the_form(self, probe):
        out = probe("builder_library")["lookup_failed"]
        assert (out["panel"], out["form"]) == ("block", "")

    def test_an_invalid_fsm_offers_no_save_and_asks_nothing(self, probe):
        out = probe("builder_library")["invalid"]
        assert out["panel"] == "none" and out["libraryCalls"] == 0

    def test_a_reset_hides_it_and_a_late_lookup_paints_nothing(self, probe):
        out = probe("builder_library")
        assert out["reset"] == {"panel": "none", "notes": "", "spec": "none"}
        assert out["late_lookup"] == {"panel": "none"}


# The note of a workflow or agent draft the server did not mark `runnable` (it is exactly an invalid one, plan 030aea07 D-016).
_NOT_VALID_NOTE = (
    "This draft is not valid yet, so it cannot be saved or run as it is. "
    "Describe a change below to fix it."
)


class TestBuilderSpecOnlyLabels:
    """Plan 276ef57a step 8: a workflow or agent artifact is a spec, and Launch says so (from the server's flag)."""

    def test_a_workflow_is_labelled_has_no_launch_and_says_nothing_about_python(
        self, probe
    ):
        out = probe("builder_library")["workflow"]
        assert out["specShown"] == "block"
        assert out["spec"].startswith(_NOT_VALID_NOTE)
        assert out["launchShown"] == "none"
        assert out["panel"] == "none"  # no save for a spec
        assert out["launchNote"] == ""
        for text in (out["spec"], out["launchNote"]):
            assert "Python" not in text and "DSL" not in text

    def test_an_agent_is_labelled_and_launch_says_what_it_starts(self, probe):
        out = probe("builder_library")["agent"]
        assert out["specShown"] == "block"
        assert out["spec"].startswith(_NOT_VALID_NOTE)
        assert "built-in react agent with stub tools, not this spec" in out["spec"]
        assert out["title"] == _NOT_VALID_NOTE
        assert out["launchDisabled"] is False  # the built-in agent still launches
        assert "Python" not in out["spec"] + out["launchNote"]

    def test_a_server_with_no_flag_is_read_as_a_spec(self, probe):
        assert probe("builder_library")["agent_no_flag"]["specShown"] == "block"

    def test_a_runnable_fsm_carries_no_spec_label(self, probe):
        out = probe("builder_library")["valid"]
        assert out["spec"] == "none" and out["launchDisabled"] is False


class TestLaunchLibraryList:
    """Plan 276ef57a step 8: the Library list of the FSM launch tab, on the real module."""

    def test_a_row_has_name_states_a_valid_mark_and_both_buttons(self, probe):
        html = probe("launch_library")["rows"]
        first = html.split('<div class="library-row"')[1]
        assert ">greeter</span>" in first and "3 states" in first
        assert 'badge-completed">valid<' in first
        assert 'data-action="launch-library-fsm" data-name="greeter">Launch<' in first
        assert (
            'data-action="validate-library-fsm" data-name="greeter">Validate<' in first
        )

    def test_a_hostile_name_and_description_are_escaped(self, probe):
        html = probe("launch_library")["rows"]
        assert "<img" not in html and "onerror=alert(1)>" not in html.replace(
            "&gt;", ""
        )
        assert (
            html.count("&lt;img src=x onerror=alert(1)&gt;") >= 3
        )  # title, name, two data-name
        second = html.split('<div class="library-row"')[2]
        assert 'badge-failed">invalid<' in second
        assert (
            " disabled" in second.split("Validate")[0]
        )  # Launch is off for an FSM the loader refuses

    def test_no_library_and_empty_are_lines_of_text_not_errors(self, probe):
        out = probe("launch_library")
        assert "No library configured" in out["not_configured"]
        assert "--library DIR" in out["not_configured"]
        assert "failed" not in out["not_configured"]
        assert "Library is empty" in out["empty"]
        assert "failed" not in out["empty"]

    def test_another_failure_is_named(self, probe):
        out = probe("launch_library")["failed"]
        assert "The library failed to load: library operation timed out" in out

    def test_the_newest_load_owns_the_list(self, probe):
        assert probe("launch_library")["newest_wins"] is True

    def test_launch_by_name_sends_library_name_and_the_tab_settings(self, probe):
        out = probe("launch_library")["launch"]
        (url, body), (start_url, start_body) = out["posts"]
        assert url == "/api/fsm/launch"
        assert body == {
            "library_name": "greeter",
            "temperature": 0.7,
            "label": "greeter",
            "model": "m1",
        }
        assert start_url == "/api/fsm/i1/start" and start_body == {
            "initial_context": {}
        }
        # the button holds through the 500 ms window and comes back with its label
        assert (out["during"], out["afterReturn"]) == (True, True)
        assert out["end"] == [False, "Launch"]
        assert "Launched: greeter" in out["status"]

    def test_a_refused_launch_frees_the_button_and_says_why_escaped(self, probe):
        out = probe("launch_library")
        refused = out["refused"]
        assert refused["posts"] == 1 and refused["disabled"] is False
        assert refused["label"] == "Launch"
        assert "Launch failed: Unknown FSM: &lt;b&gt;x&lt;/b&gt;" in refused["status"]
        assert (
            out["no_name"] == 1
        )  # a button with no name sends nothing (still the one POST above)

    def test_validate_lists_errors_and_warnings_escaped_and_capped(self, probe):
        out = probe("launch_library")
        bad = out["validate_bad"]
        assert bad["posts"] == [["/api/fsm/validate", {"library_name": "greeter"}]]
        assert (bad["during"], bad["after"]) == (True, False)
        assert "INVALID" in bad["html"] and "Errors (1)" in bad["html"]
        assert "State &lt;u&gt;a&lt;/u&gt; has no terminal" in bad["html"]
        assert "Warnings (2)" in bad["html"] and "<li>w2</li>" in bad["html"]
        assert ">VALID<" in out["validate_ok"] and "Errors" not in out["validate_ok"]
        assert "Validate failed: no FSM named greeter" in out["validate_failed"]
        many = out["validate_many"]
        assert "<li>e19</li>" in many and "<li>e20</li>" not in many
        assert "and 5 more" in many


class TestBuilderSavesAWorkflowOrAnAgent:
    """Plan 276ef57a step 16.4: a RUNNABLE workflow or agent document saves with its kind and is
    launched from the library; a spec stays a spec (no save, the old label)."""

    def test_a_runnable_document_carries_no_spec_label_and_shows_its_body(self, probe):
        out = probe("builder_library")
        for key in ("doc_workflow", "doc_agent"):
            assert out[key]["spec"] == "none", key
        # a workflow's graph is not drawn or counted; an agent names its base
        assert "Steps" not in out["doc_workflow"]["summary"]
        assert (
            'Base</span><span class="val">plan_execute<' in out["doc_agent"]["summary"]
        )
        assert "Flow &lt;i&gt;1&lt;/i&gt;" in out["doc_workflow"]["summary"]  # escaped

    def test_the_save_panel_shows_for_a_runnable_document_only(self, probe):
        out = probe("builder_library")
        assert out["doc_workflow"]["panel"] == out["doc_agent"]["panel"] == "block"
        assert out["doc_workflow"]["libraryCalls"] == 1
        # an invalid or spec-only artifact offers no save and asks the library nothing
        for key in ("doc_invalid", "doc_spec"):
            assert (out[key]["panel"], out[key]["libraryCalls"]) == ("none", 0), key
        assert out["doc_spec"]["spec"] == "block"

    def test_the_save_posts_the_kind_and_the_document(self, probe):
        out = probe("builder_library")
        save = out["doc_workflow_save"]
        assert save["posts"] == 1
        assert save["body"]["kind"] == "workflow" and save["body"]["overwrite"] is False
        assert save["body"]["document"]["body"]["fsm"]["initial_state"] == "think"
        assert "fsm_json" not in save["body"]
        assert "Saved as flow (executables/flow.json)." in save["status"]
        assert "Launch it from the Launch dialog (Library)." in save["status"]
        assert "w &lt;b&gt;" in save["status"] and "<b>" not in save["status"]
        agent = out["doc_agent_exists"]["body"]
        assert agent["kind"] == "agent"
        assert agent["document"]["body"] == {"extends": "plan_execute"}
        assert "Tick Overwrite" in out["doc_agent_exists"]["status"]

    def test_launch_points_at_the_library_and_posts_nothing(self, probe):
        out = probe("builder_library")
        note = (
            "Save it to the library, then launch it from the Launch dialog (Library)."
        )
        agent = out["doc_agent"]
        assert agent["launchDisabled"] is True
        assert agent["title"] == agent["launchNote"] == note
        click = out["doc_agent_click"]
        assert (
            note in click["status"]
            and click["form"] == "none"
            and click["launches"] == 0
        )

    def test_a_runnable_workflow_has_no_launch_and_names_the_command(self, probe):
        workflow = probe("builder_library")["doc_workflow"]
        assert workflow["launchShown"] == "none"
        assert workflow["launchNote"] == (
            "Save it to the library, then run it with fsm-llm-run NAME --library DIR."
        )
        assert workflow["noteShown"] == "block"

    def test_a_spec_and_an_fsm_are_unchanged(self, probe):
        out = probe("builder_library")
        assert (
            out["workflow"]["launchNote"] == ""
            and out["agent"]["launchDisabled"] is False
        )
        assert out["save"]["body"]["fsm_json"]["initial_state"] == "a"
        assert "kind" not in out["save"]["body"]  # an FSM save keeps its old body


class TestLaunchLibraryExecutables:
    """Plan 276ef57a step 16.4: the saved workflows and agents under the FSM rows of the Library list."""

    def test_rows_carry_the_kind_and_only_an_agent_can_launch(self, probe):
        html = probe("launch_library")["exec_rows"]
        assert html.count('id="launch-library-input"') == 1
        assert "Workflows and agents" in html
        flow, helper = html.split('<div class="library-row"')[2:4]
        assert ">flow</span>" in flow and ">workflow</span>" in flow
        assert "launch-library-executable" not in flow
        assert (
            'data-action="validate-library-fsm" data-name="flow" data-kind="workflow">Validate<'
            in flow
        )
        assert ">agent</span>" in helper
        assert 'data-action="launch-library-executable" data-name="helper">Launch<' in (
            helper
        )
        assert (
            'data-action="validate-library-fsm" data-name="helper" data-kind="agent">Validate<'
            in helper
        )
        assert 'data-name="greeter">Launch<' in html  # the FSM row is as before

    def test_a_hostile_name_and_description_are_escaped_and_an_invalid_row_cannot_launch(
        self, probe
    ):
        html = probe("launch_library")["exec_rows"]
        assert "<img" not in html
        last = html.split('<div class="library-row"')[4]
        assert 'badge-failed">invalid<' in last
        assert " disabled" in last.split("Validate")[0]

    def test_only_executables_is_not_empty_and_nothing_at_all_is(self, probe):
        out = probe("launch_library")
        only = out["exec_only"]  # a workflow alone: no task box, no Launch
        assert "library-row" in only and "Library is empty" not in only
        assert "launch-library-executable" not in only
        assert "launch-library-input" not in only
        assert "launch-library-executable" in out["agent_only"]
        assert "launch-library-input" in out["agent_only"]
        assert "Library is empty" in out["exec_none"]

    def test_a_row_with_no_text_name_is_dropped(self, probe):
        html = probe("launch_library")["nameless"]
        assert "library-row" not in html and "Library is empty" in html

    def test_an_agent_launches_by_id_with_its_task_and_no_tool(self, probe):
        out = probe("launch_library")
        assert out["agent_no_task"] == {
            "posts": 0,
            "disabled": False,
            "status": '<span class="error-message">Enter a task for the agent</span>',
        }
        launch = out["agent_launch"]
        assert launch["posts"] == [
            [
                "/api/agent/launch",
                {
                    "agent_type": "helper",
                    "task": "plan <b>a</b> trip",
                    "tools": [],
                    "label": "helper",
                    "model": "m1",
                },
            ]
        ]
        assert launch["during"] is True and launch["end"] == [False, "Launch"]
        assert "Launched: helper" in launch["status"]

    def test_a_refused_launch_frees_the_button_and_a_bad_button_sends_nothing(
        self, probe
    ):
        out = probe("launch_library")
        refused = out["exec_refused"]
        assert (refused["posts"], refused["disabled"], refused["label"]) == (
            1,
            False,
            "Launch",
        )
        assert (
            "Launch failed: no library executable named &lt;u&gt;x&lt;/u&gt;"
            in refused["status"]
        )
        assert out["exec_ignored"] == 0

    def test_validate_sends_the_kind_of_a_workflow_or_agent_only(self, probe):
        assert probe("launch_library")["validate_kinds"] == [
            ["/api/fsm/validate", {"library_name": "flow", "kind": "workflow"}],
            ["/api/fsm/validate", {"library_name": "greeter"}],
        ]


class TestDurableSessionsOnThePage:
    """Plan 030aea07 step 22: the session name field, Save session with a name, the Kept as chip, the
    typed forms and Resume; every name is text, a refusal is a line, nothing is sent unasked."""

    def test_the_versions_bar_has_a_name_field_and_a_save_button(self, probe):
        out = probe("builder_design")["sessField"]
        assert out == {"input": True, "label": True, "empty": True, "noKept": True}

    def test_save_session_sends_the_typed_name_as_data_and_shows_it_as_text(
        self, probe
    ):
        out = probe("builder_design")
        sent = out["sessSaved"]["sent"]
        assert sent == [
            {
                "command": "save_session",
                "args": {"name": "my <b>draft</b>"},
                "sid": "s1",
            }
        ]
        assert "Kept as my &lt;b&gt;draft&lt;/b&gt;" in out["sessSaved"]["chips"]
        assert out["sessSavedChipRaw"] is False

    def test_the_field_starts_with_the_loaded_name_and_the_button_sends_it(self, probe):
        out = probe("builder_design")
        assert out["sessLoadedDefault"] is True
        assert out["sessLoadedSent"] == [
            {"command": "save_session", "args": {"name": "loaded-one"}, "sid": "s1"}
        ]

    def test_once_kept_the_bar_and_the_header_say_so(self, probe):
        assert probe("builder_design")["sessKept"] == {"bar": True, "chip": True}

    def test_a_blank_field_sends_no_name(self, probe):
        assert probe("builder_design")["sessBlank"] == [
            {"command": "save_session", "args": {}, "sid": "s1"}
        ]

    def test_the_typed_forms(self, probe):
        parse = probe("builder_design")["sessParse"]
        assert parse["plain"] == {"command": "save_session", "args": {}}
        assert parse["named"] == {
            "command": "save_session",
            "args": {"name": "my draft"},
        }
        assert parse["long"] == 200  # cut, the library judges the name
        # /save and /save! are the CLI's two forms of the one `save` command (D-051), not an error
        assert parse["save"] == {"command": "save", "args": {}}
        assert parse["saveNamed"] == {"command": "save", "args": {"name": "My Pizza"}}
        assert parse["saveAnyway"] == {
            "command": "save",
            "args": {"name": "My Pizza", "allow_invalid": True},
        }
        assert parse["saveAnywayBare"] == {
            "command": "save",
            "args": {"allow_invalid": True},
        }
        assert parse["help"] is True

    def test_the_field_follows_the_kept_name_the_server_reports(self, probe):
        out = probe("builder_design")["sessFieldFollows"]
        assert out == {"field": True, "stale": False}

    def test_a_refusal_of_the_server_is_a_line_of_text(self, probe):
        out = probe("builder_design")["sessRefused"]
        assert out == {"shown": True, "raw": False}

    def test_resume_starts_a_session_with_only_the_name_and_shows_it_kept(self, probe):
        out = probe("builder_design")["sessResumed"]
        assert out["start"] == [
            {"temperature": 0.7, "max_tokens": 4096, "resume_name": "draft-a"}
        ]
        assert out["chip"] is True and out["field"] is True

    def test_a_refused_resume_is_an_escaped_error_and_no_session(self, probe):
        out = probe("builder_design")["sessRefusedStart"]
        assert "Failed to start: that design session cannot be read" in out["status"]
        assert "&lt;img" in out["status"] and "<img" not in out["status"]
        assert out["active"] is False

    def test_the_resume_list_comes_first_and_shows_the_time_readably(self, probe):
        body = probe("builder_design")["sessList"]
        assert body.index("Resume a design session") < body.index(
            "Saved in the library"
        )
        assert "2026-12-01 11:06 UTC" in body and "11:06:30Z" not in body

    def test_the_page_has_no_not_built_text_for_sessions(self):
        assert "not built" not in _DESIGN_JS
        assert "/save: save the design session" not in _DESIGN_JS


class TestReviewRoundPartB:
    """Plan 030aea07 step 24, part B: the page rows of the web review (W-1 to W-5, N-1, N-3, N-6).

    `builder_review_b.mjs` answers like the real server: a refused command is a 200 with
    `reply_kind: "refused"`, never an HTTP error (the old probe of the refused edit used an error the
    server never sends, so it passed for the wrong reason)."""

    def test_cancel_keeps_a_design_session_and_says_the_call_runs_on(self, probe):
        out = probe("builder_review_b")["cancelKept"]
        assert out["slotBusy"] is True
        assert out["deletes"] == []  # W-1: no DELETE, the versions stay on the server
        assert out["inputArea"] == "flex" and out["inputDisabled"] is False
        assert out["cancelBtn"] == "none"
        assert out["kept"] is True and out["noAbortBubble"] is True
        # the next command is sent for the same session and answered
        assert out["nextCommandSid"] == [out["expectedSid"]] and out["repliedAfter"]

    def test_cancel_of_a_build_with_no_version_still_abandons_the_session(self, probe):
        out = probe("builder_review_b")["cancelBeforeFirstVersion"]
        assert out["deletes"] == [f"/api/builder/{out['sid']}?force=true"]

    def test_a_refused_hand_edit_keeps_the_editor_the_text_and_the_reason(self, probe):
        out = probe("builder_review_b")["refusedAdopt"]
        assert out["command"] == "adopt"
        assert out["editor"] == "block" and out["label"] == "Apply JSON"  # W-2
        assert json.loads(out["text"]) == {"kind": "workflow", "mine": "my edit"}
        assert "cannot change the kind" in out["status"] and out["bubble"] is True
        assert out["thenAccepted"] == {"editor": "none", "label": "Edit JSON"}

    def test_a_design_session_saves_through_the_save_command_with_no_overwrite(
        self, probe
    ):
        out = probe("builder_review_b")
        loaded = out["saveLoaded"]
        assert loaded["name"] == "my-saved" and loaded["panel"] == "block"
        assert loaded["overwriteTicked"] is False and loaded["boxHidden"] is True
        assert loaded["hint"] is True
        changed = out["saveChangedName"]  # W-3: another name never replaces anything
        assert changed["commands"] == [
            {"command": "save", "args": {"name": "damaged2_fixed"}}
        ]
        assert changed["libraryPosts"] == 0 and changed["echo"] is True
        assert (
            "already exists" in changed["status"]
            and "damaged2_fixed" in changed["status"]
        )
        assert "error-message" in changed["status"]
        own = out["saveOwnName"]
        assert own["commands"] == [{"command": "save", "args": {"name": "my-saved"}}]
        assert "Saved the fsm as" in own["status"] and own["plain"] is True

    def test_a_draft_with_errors_is_refused_plainly_and_can_be_saved_anyway(
        self, probe
    ):
        out = probe("builder_review_b")
        assert out["invalidPanel"]["panel"] == "block"
        anyway = out["saveAnyway"]
        assert anyway["first"] == [{"name": "Bot"}]  # no allow_invalid at first
        assert anyway["panelHasButton"] and anyway["chatHasGroup"]
        assert anyway["panelNote"] and anyway["panelReason"]
        assert anyway["second"] == {"name": "Bot", "allow_invalid": True}
        assert "still has 1 error" in anyway["done"]
        assert (
            anyway["staleSent"] == 0
        )  # a button drawn for version 1 is not version 2's

    def test_typed_save_and_save_bang_are_the_save_command(self, probe):
        assert probe("builder_review_b")["typedSave"] == [
            {"command": "save", "args": {}},
            {"command": "save", "args": {"name": "Other", "allow_invalid": True}},
        ]

    def test_old_suggestion_cards_are_disabled_and_a_stale_fix_never_sends(self, probe):
        out = probe("builder_review_b")["staleCards"]
        assert out["marked"] is True
        assert out["disabled"] is True and out["aria"] == "true"  # W-4
        assert out["newCardVersioned"] is True
        assert out["staleSent"] == 0
        assert out["currentSent"] == [{"command": "fix", "args": {"numbers": [1]}}]

    def test_the_answer_of_a_command_keeps_every_line_and_its_first_character(
        self, probe
    ):
        out = probe("builder_review_b")
        assert out["diffBubble"] == {
            "pre": True,
            "minus": True,  # W-5: "- edge ..." is not a bullet
            "noList": True,
            "box": True,
        }
        assert out["refusedBubble"] == {"markdown": True}  # only command replies

    def test_a_typed_command_before_the_first_build_is_answered_on_the_page(
        self, probe
    ):
        out = probe("builder_review_b")["beforeBuild"]
        assert out["sends"] == 0 and out["commands"] == 0  # N-1
        assert out["help"] and out["noDraft"] and out["unknown"]
        assert out["plainTextSent"] == ["a pizza bot"]  # plain text still goes on

    def test_a_server_with_no_design_object_still_gets_the_slash_text(self, probe):
        assert probe("builder_review_b")["beforeBuildLegacy"]["sends"] == ["/help"]

    def test_the_live_words_are_written_when_they_change_not_every_second(self, probe):
        out = probe("builder_review_b")["progressLive"]
        assert out["words"] is True
        assert (
            out["live"] == 2
        )  # N-3: "Working", then the stage word, then nothing for 3 s
        assert out["time"] >= 3  # the seconds still tick, outside the live region

    def test_the_page_frees_a_design_session_it_abandons(self, probe):
        out = probe("builder_review_b")["discard"]
        first = out["first"]
        assert out["afterStart"] == [f"/api/builder/{first}?force=true"]  # N-6
        assert len(out["afterReset"]) == 2
        assert (
            out["plainDeletes"] == []
        )  # a finished plain build stays (D-025 of plan 276ef57a)
        assert len(out["unfinishedDeletes"]) == 1  # an unfinished build as before


class TestPagesRoundA:
    """Plan bae35b90 step 11: the page fixes of the second monitor audit (Control, launch, drawer, graph, event log).

    The checks run on the stub DOM, not in a browser."""

    def test_the_filter_chip_counts_follow_the_whole_list_under_a_type_filter(
        self, probe
    ):
        out = probe("control_page")
        assert out["a_before"] == {
            "all": "All (2)",
            "fsm": "FSMs (2)",
            "agent": "Agents (0)",
        }
        # an agent is launched while the FSM filter is on: the rows stand, the counts move
        assert out["a_after_launch"] == {
            "all": "All (3)",
            "fsm": "FSMs (2)",
            "agent": "Agents (1)",
            "rows_unchanged": True,
        }
        assert out["a_after_destroy"] == {
            "all": "All (1)",
            "fsm": "FSMs (1)",
            "agent": "Agents (0)",
        }

    def test_control_paints_the_websocket_rows_before_the_fetch_is_back(self, probe):
        out = probe("control_page")
        assert out["b_before_fetch"] == {
            "fetches": 1,
            "ws_row_painted": True,
            "rest_row_painted": False,
        }
        assert out["b_after_fetch"] == {"ws_row": False, "rest_row": True}

    def test_the_visualizer_tab_is_looked_up_inside_its_own_page(self):
        app = (_STATIC / "app.js").read_text(encoding="utf-8")
        assert "document.querySelector('#page-visualizer .tab-content.active')" in app
        assert "document.querySelector('.tab-content.active')" not in app

    def test_a_preset_label_is_replaced_until_the_user_types_one(self, probe):
        out = probe("launch_preset")
        assert out == {
            "first": "Preset A",
            "second_replaces_the_filled_one": "Preset B",
            "typed_is_kept": "mine",
            "cleared_gets_the_name": "Preset B",
            "then_replaced_again": "Preset A",
        }

    def test_reopening_a_conversation_whose_send_is_out_shows_and_selects_it(
        self, probe
    ):
        out = probe("conv_reopen")
        # the DOM already shows the sending conversation: left alone, selected
        assert out["same_view_untouched"] == {
            "detail": "IN-FLIGHT-LOG",
            "selected": "C1",
        }
        assert out["on_c2"] == {"selected": "C2", "shows": "C2"}
        assert out["back_on_c1"] == {
            "selected": "C1",
            "shows": "C1",
            "input_disabled": True,  # C1 is still being answered
        }
        assert out["direct_refresh"] == {"selected": "C1", "shows": "C1"}
        assert out["after_reply"] == {
            "selected": "C1",
            "shows": "C1",
            "reply_shown": True,
            "input_disabled": False,
        }

    def test_a_graph_answer_without_edges_or_nodes_does_not_throw(self, probe):
        out = probe("graph_defaults")
        assert out["no_edges"] == {"threw": None, "rects": 2}
        assert out["null_edges"] == {"threw": None, "rects": 1}
        assert out["no_nodes"] == {"threw": None, "rects": 0}
        assert out["no_data"] == {"threw": None, "rects": 0}
        assert out["both"] == {"threw": None, "rects": 2}

    def test_only_the_first_event_log_page_says_it_is_the_first_events(self, probe):
        out = probe("eventlog_head")
        assert out["one"].endswith("(from the log); the first events only")
        assert out["two"].endswith("(from the log); 6 events loaded, more follow")
        assert "first events" not in out["two"]
        assert out["three"].endswith("(from the log)")


class TestPagesRoundB:
    """Plan bae35b90 step 12: the Builder page fixes of the second monitor audit (shape guards, Save after Apply, discard).

    The checks run on the stub DOM, not in a browser."""

    @staticmethod
    def _cells(html: str) -> dict[str, str]:
        return dict(
            re.findall(r'class="key">([^<]*)</span><span class="val">([^<]*)', html)
        )

    def test_a_build_with_a_null_state_or_a_non_list_transitions_still_paints(
        self, probe
    ):
        out = probe("builder_shapes")["fsmBuild"]
        assert "Failed to start" not in out["status"]
        cells = self._cells(out["summary"])
        assert cells["Name"] == "Bad" and cells["States"] == "2"
        assert cells["Terminal"] == "s2"  # the null state is skipped, 5 is no list
        assert cells["Transitions"] == "0"

    def test_applying_a_state_table_with_a_null_state_does_not_throw(self, probe):
        out = probe("builder_shapes")["fsmApply"]
        assert out["threw"] is None
        assert self._cells(out["summary"])["Name"] == "Hand"
        assert "Edited JSON applied" in out["status"]

    def test_agent_tools_that_are_no_list_or_hold_a_null_never_throw(self, probe):
        out = probe("builder_shapes")
        assert out["agentObject"]["threw"] is None
        assert "Tools" not in self._cells(out["agentObject"]["summary"])
        assert out["agentLaunchObject"] == {"threw": None, "form": "block"}
        assert out["agentNull"]["threw"] is None
        cells = self._cells(out["agentNull"]["summary"])
        assert cells["Tools"] == "1" and cells["Tool List"] == "t1"
        assert out["agentNullFirst"] == {"threw": None, "form": "block"}
        assert out["agentNullSecond"]["threw"] is None
        assert out["agentNullSecond"]["tools"] == [
            {
                "name": "t1",
                "description": "d1",
                "stub_response": "Tool executed successfully",
            }
        ]

    def test_apply_json_offers_the_save_panel_after_an_invalid_first_build(self, probe):
        out = probe("builder_apply_save")
        assert out["invalidFirst"]["panel"] == "none"
        assert out["invalidThenApplied"] == {
            "panel": "block",
            "form": "",
            "name": "Fixed Bot",  # prefilled from the edited artifact
        }

    def test_apply_json_keeps_the_save_panel_of_a_valid_build_and_clears_its_old_status(
        self, probe
    ):
        out = probe("builder_apply_save")
        assert out["validFirst"]["panel"] == "block"
        assert out["validThenApplied"]["panel"] == "block"
        assert (
            out["validThenApplied"]["status"] == ""
        )  # "Saved as my-bot" was the old text

    def test_apply_json_keeps_the_runnable_rule_for_a_workflow(self, probe):
        out = probe("builder_apply_save")
        assert out["specFirst"]["panel"] == "none"
        assert out["specThenApplied"]["panel"] == "none"
        assert out["runnableWorkflowApplied"]["panel"] == "block"

    def test_reset_or_start_during_a_refine_frees_the_server_session(self, probe):
        out = probe("builder_discard_inflight")
        assert out["resetDuringRefine"] == {
            "deletes": ["/api/builder/s1?force=true"],
            "aborted": True,
        }
        assert out["startDuringRefine"] == {
            "deletes": ["/api/builder/s2?force=true"],
            "aborted": True,
        }

    def test_a_finished_plain_build_with_nothing_in_flight_stays(self, probe):
        out = probe("builder_discard_inflight")
        assert out["resetIdle"] == {"deletes": []}  # D-052 unchanged
        assert out["startIdle"] == {"deletes": []}


class TestBuilderDiagramFollows:
    """Plan bae35b90 step 14 (D-013): in build mode the diagram follows the draft.

    `builder_diagram_follows.mjs` draws through the real `renderGraph` and answers like the server: undo,
    redo, goto and adopt are model-free and taken on a draft the builder cannot write again. Two causes of
    a diagram that stopped following were found in a browser: that lock, and a slow graph reply of an
    older draft painting over a newer one.
    """

    def test_a_hand_edit_the_builder_cannot_read_back_keeps_the_way_out_open(
        self, probe
    ):
        out = probe("builder_diagram_follows")["handEdit"]
        assert out["command"] == "adopt" and out["drawn"] == ["a", "b", "c"]
        assert out["readOnly"] is True  # the builder cannot write this draft again
        assert out["editButton"] != "none" and out["canAdopt"] is True
        assert out["undoChipOff"] is False  # can_undo is true
        assert (
            out["versionButtons"] == [False, False] and out["versionsUndoOff"] is False
        )

    def test_undo_and_redo_change_the_diagram_on_such_a_draft(self, probe):
        out = probe("builder_diagram_follows")
        assert out["undo"] == {
            "commands": ["undo"],
            "drawn": ["a", "b"],
            "readOnly": False,
        }
        assert out["redo"] == {"commands": ["redo"], "drawn": ["a", "b", "c"]}

    def test_the_commands_the_model_would_write_stay_refused_and_send_nothing(
        self, probe
    ):
        out = probe("builder_diagram_follows")
        assert out["modelRefused"] == {"requests": 0, "refusedBubble": True}

    def test_a_second_hand_edit_on_such_a_draft_goes_to_the_server(self, probe):
        out = probe("builder_diagram_follows")["secondEdit"]
        assert out == {"command": "adopt", "editor": "none"}

    def test_a_late_graph_reply_of_an_older_draft_does_not_paint_over_the_newer_one(
        self, probe
    ):
        out = probe("builder_diagram_follows")["staleGraph"]
        assert out["afterUndo"] == ["a", "b"]
        assert out["afterLateReply"] == ["a", "b"]  # not a, b, c

    def test_a_late_graph_reply_does_not_fill_a_hidden_diagram(self, probe):
        out = probe("builder_diagram_follows")["lateAfterHide"]
        assert out == {"graph": "none", "drawn": ["a", "b"]}


class TestKnowledgePage:
    """Plan f6945fe6 step 7: the Knowledge page, viewer half (`knowledge_page.mjs`).

    The lists, the bundle overview, the concept and skill views and the file tree run on the stub DOM through
    the real modules: hostile names stay text everywhere, only the exact `<what> not configured` 404 is the
    one-line empty state, every pane drops a reply that is not its latest, and ids and paths are encoded.
    """

    _TEMPLATE = (_STATIC.parent / "templates" / "index.html").read_text(
        encoding="utf-8"
    )
    _APP = (_STATIC / "app.js").read_text(encoding="utf-8")

    def test_not_configured_is_one_line_only_for_the_exact_detail(self, probe):
        out = probe("knowledge_page")
        assert out["not_configured"] == {"okf": True, "skills": True}
        assert out["other_404"] is True  # a 404 with another detail is an error line
        assert out["empty"] == [True, True]

    def test_a_failed_list_or_open_is_one_failure_line(self, probe):
        out = probe("knowledge_page")
        assert out["list_504"] == {"lines": 1, "text": True}
        assert out["open_504"] == {"lines": 1, "text": True, "doc": None}

    def test_hostile_names_stay_text_in_the_lists(self, probe):
        lists = probe("knowledge_page")["lists"]
        assert lists["okf"] == [True, True, False, True]
        assert lists["skills"] == [True, True, False, True, True]
        assert lists["issue_classes"] == [
            "error"
        ]  # an unknown severity falls back to the whitelist

    def test_the_overview_renders_index_issues_rows_and_the_type_filter(self, probe):
        out = probe("knowledge_page")["overview"]
        assert out["index"] and out["issue"] and out["reserved"] and out["filter_shown"]
        assert out["rows"] == [True, True, False, True]
        # the options are built with textContent: the hostile type is option text, not markup
        assert out["types"] == [
            ["", "All types"],
            ["note", "note"],
            [_HOSTILE, _HOSTILE],
        ]

    def test_a_search_encodes_its_values_and_keeps_the_open_detail(self, probe):
        out = probe("knowledge_page")["search"]
        assert out == {
            "url": "/api/okf/demo?type=note&q=a%26b%20c",
            "detail_kept": True,
            "rows": 1,
        }

    def test_the_concept_view(self, probe):
        out = probe("knowledge_page")["concept"]
        assert out["url"] == "/api/okf/demo/concept?id=concepts%2Falpha"
        assert out["escaped"] and out["trust"] and out["table"] and out["back"]
        assert out["links"] == [True, True, True, True]
        assert out["editor"] == [
            True,
            True,
        ]  # the stored text exactly (CRLF kept), and editable (step 8)
        assert out["doc"] == "d1"
        assert probe("knowledge_page")["back_to_overview"] is True

    def test_index_md_opens_view_only_with_no_save(self, probe):
        assert probe("knowledge_page")["index"] == {
            "view_only": True,
            "no_save": True,
            "readonly": True,
            "editable": False,
        }

    def test_ids_and_paths_are_encoded(self, probe):
        out = probe("knowledge_page")
        assert out["encoded"] == "/api/okf/my%20b%2Fx/concept?id=a%2Fb%20c%26d"
        assert (
            out["file"]["url"]
            == "/api/skills/pdf-tools/file?path=scripts%2Fextract%20x.py"
        )

    def test_a_slow_older_reply_never_replaces_a_newer_one(self, probe):
        out = probe("knowledge_page")
        assert out["list_newest_wins"] is True
        assert out["overview_newest_wins"] is True
        assert out["open_newest_wins"] is True

    def test_the_skill_view_and_its_files(self, probe):
        out = probe("knowledge_page")
        skill = out["skill"]
        assert (
            skill["allowed"] and skill["escaped"] and skill["issue"] and skill["editor"]
        )
        assert skill["tree"] == [True, True, True]
        assert skill["doc"] == {"folder": "pdf-tools", "path": "SKILL.md"}
        assert out["file"]["editor"] is True and out["file"]["tree_kept"] is True
        assert out["binary"] is True
        assert out["no_ref"] == 0
        assert out["active_tab"] == ["/api/skills"]

    def test_the_page_is_wired_in_the_template_and_app(self):
        html, app = self._TEMPLATE, self._APP
        assert '<div id="page-knowledge" class="page">' in html
        assert (
            html.count('data-page="knowledge"') == 2
        )  # the sidebar and the mobile nav
        assert html.count("<kbd>7</kbd> Knowledge") == 2  # both shortcut lists
        for tab in ("knowledge-tab-okf", "knowledge-tab-skills"):
            assert f'data-tab="{tab}" data-action="switch-tab"' in html
        assert "'knowledge'" in re.search(r"const VALID_PAGES = \[[^\]]*\]", app).group(
            0
        )
        assert "knowledge: () => knowledge.loadKnowledge()" in app
        assert "'knowledge':         (el) => knowledge.onAction(el)" in app
        assert "'7': 'knowledge'" in app

    def test_the_hidden_rule_is_scoped_to_the_page(self):
        css = (_STATIC / "style.css").read_text(encoding="utf-8")
        assert "#page-knowledge [hidden] { display: none !important; }" in css


class TestKnowledgeEditor:
    """Plan f6945fe6 step 8: the Knowledge page, editor half (`knowledge_editor.mjs`), and D-023.

    The probe's text boxes normalise CR LF and a lone CR to LF on every `.value` write, as a browser
    `<textarea>` does, so the posted bodies are what a browser would send: a CR LF file saves as CR LF
    exactly, an LF file as LF, and a mixed file opens view only. The rest: the debounced validate, one
    save at a time, the 409 that keeps the text, the leave guard, create and delete.
    """

    _APP = (_STATIC / "app.js").read_text(encoding="utf-8")
    _TEMPLATE = (_STATIC.parent / "templates" / "index.html").read_text(
        encoding="utf-8"
    )

    def test_line_ends_round_trip_through_a_normalising_text_box(self, probe):
        out = probe("knowledge_editor")
        crlf = out["crlf"]
        assert crlf["box_is_lf"] and crlf["eol"] == "crlf"
        assert crlf["dirty"] is False  # opening a CR LF file is not an edit
        # open then check: the stored bytes exactly; an edit adds CR LF lines
        assert crlf["unchanged_save"] is True
        assert crlf["digest"] == "d-crlf"
        assert crlf["keys"] == ["expected_digest", "id", "text"]
        assert out["crlf_edit"] == {"text": True, "digest": "d-saved"}
        assert out["lf"] is True
        assert out["mixed"] == {
            "editable": False,
            "reason": "mixed line endings cannot round-trip through a browser text box",
            "view_only": True,
            "readonly": True,
            "no_save": True,
            "sent": 0,
        }

    def test_a_save_stores_the_new_digest_and_clears_the_mark(self, probe):
        assert probe("knowledge_editor")["after_save"] == {
            "digest": "d-saved",
            "dirty": False,
            "status": True,
            "button": False,
            "readonly": False,
        }

    def test_validate_is_debounced_and_paints_issues_and_diff_rows(self, probe):
        out = probe("knowledge_editor")["validate"]
        assert out["marked"] is True and out["early"] == 0 and out["count"] == 1
        assert out["crlf"] is True and out["body"]["id"] == "a"
        assert out["escaped"] is True and out["issue"] is True
        # hunk, del, add through the whitelist; ctx, 'constructor', an unknown kind and more: a plain row
        assert out["rows"] == [
            "ddiff-changed",
            "ddiff-removed",
            "ddiff-added",
            "",
            "",
            "",
            "",
        ]
        assert probe("knowledge_editor")["validate_newest_wins"] is True

    def test_one_save_at_a_time(self, probe):
        # the box stays editable during a save (review B2), only the button is disabled
        assert probe("knowledge_editor")["one_save"] == {
            "disabled": True,
            "readonly": False,
            "posts": 1,
            "after": False,
        }

    def test_a_save_keeps_the_text_box_and_text_typed_during_it(self, probe):
        # Review B2: the pane is not redrawn on a 200, so a browser keeps the focus, caret,
        # selection and scroll; what was typed during the save stays an edit, against the new digest
        assert probe("knowledge_editor")["save_in_place"] == {
            "readonly": False,
            "paints": 0,
            "kept": True,
            "dirty": True,
            "mark": True,
            "digest": "d-s1",
            "status": True,
            "next_digest": "d-s1",
            "next_text": True,
            "clean": True,
        }

    def test_typing_drops_a_validate_sent_for_older_text(self, probe):
        # Review B3: onInput moves the check token
        assert probe("knowledge_editor")["typing_drops_old_check"] is True

    def test_a_save_stops_the_check_and_needs_an_edit(self, probe):
        # Review B5: no validate during a save; Save or Ctrl+S with no edits sends nothing
        assert probe("knowledge_editor")["save_rules"] == {
            "validates_during_save": 0,
            "no_edit_posts": 0,
            "no_edit_line": True,
        }

    def test_create_and_delete_run_one_at_a_time(self, probe):
        # Review B4: a repeat while one runs sends nothing; the deleted document closes
        out = probe("knowledge_editor")
        assert out["double_create"] == {
            "posts": 1,
            "busy": True,
            "after": False,
            "refused": False,
        }
        assert out["double_delete"] == {
            "second_ask": False,
            "deletes": 1,
            "busy": True,
            "refused": False,
            "open": None,
        }

    def test_a_conflict_keeps_the_text_and_offers_reload(self, probe):
        out = probe("knowledge_editor")
        assert out["conflict"] == {
            "line": True,
            "reload": True,
            "kept": True,
            "digest": "d-crlf",
            "dirty": True,
            "overwrite": False,
        }
        assert out["reload"] is True

    def test_a_refused_or_too_large_save(self, probe):
        out = probe("knowledge_editor")
        assert out["invalid"] == {"status": True, "issue": True}
        assert out["too_large"] == {"lines": 1, "text": True}

    def test_the_leave_guard(self, probe):
        out = probe("knowledge_editor")
        assert out["guard_cancel"] == {
            "open": True,
            "msg": "You have unsaved edits. Leave and discard them?",
            "shown": "flex",
            "closed": True,
            "gets": 0,
            "ref": "a",
            "kept": True,
        }
        assert out["guard_ok"] == {"gets": 1, "ref": "b", "text": True}
        assert out["page_guard"] == {
            "went": False,
            "stayed": True,
            "dirty": True,
            "discard": {"result": "went", "dirty": False},
        }

    def test_create_and_delete(self, probe):
        out = probe("knowledge_editor")
        assert out["delete"] == {
            "asked": True,
            "url": ["/api/okf/demo/concept?id=b&digest=d%2Flf"],
            "reopened": True,
        }
        assert out["new_button"] is True
        assert out["unnamed"] == {"sent": 0, "line": True}
        assert out["create_concept"] == {
            "input": True,
            "no_delete": True,
            "body": {
                "id": "concepts/new",
                "text": "---\ntype: Concept\ntitle: New concept\n---\n# New concept\n",
                "expected_digest": None,
            },
            "after": "d-n",
        }
        assert out["create_group"] == {
            "empty": 0,
            "bundle": [{"name": "fresh"}],
            "skill": [{"folder": "pdf-tools"}],
            "opened": True,
            "skill_refused": True,
        }
        assert out["skills"] == {
            "skill_md_save": True,
            "skill_md_delete": False,  # SKILL.md goes with its folder, never alone
            "file_body": {
                "path": "notes/usage.md",
                "text": "Use it.\n",
                "expected_digest": None,
            },
            "delete_url": "/api/skills/pdf-tools/file?path=notes%2Fusage.md&digest=f9",
        }

    def test_ctrl_s_escape_input_and_navigation_are_wired_in_app(self):
        app = self._APP
        keydown = app[app.index("document.addEventListener('keydown'") :]
        ctrl_s = re.search(
            r"if \(\(e\.ctrlKey \|\| e\.metaKey\) && String\(e\.key\)\.toLowerCase\(\) === 's'"
            r" && state\.currentPage === 'knowledge'\) \{\s*e\.preventDefault\(\);\s*knowledge\.save\(\);\s*return;",
            keydown,
        )
        assert ctrl_s and ctrl_s.start() < keydown.index("if (e.key === 'Escape')")
        assert (
            "if (knowledge.confirmOpen()) { knowledge.answerConfirm(false); return; }"
            in keydown
        )
        assert "else if (el.id.startsWith('knowledge-')) knowledge.onInput(el);" in app
        # every page change from a click, a number key or a hash change goes through the guard
        assert "'show-page':        (_el, e) => navigate(" in app
        assert "if (pageKeys[e.key]) { navigate(pageKeys[e.key]); return; }" in app
        assert "hash !== state.currentPage) navigate(hash);" in app
        assert (
            "knowledge.afterLeave(() => showPage(page), () => history.replaceState(null, '', '#knowledge'))"
            in app
        )
        assert re.search(
            r"addEventListener\('beforeunload', \(e\) => \{ if \(knowledge\.isDirty\(\)\)",
            app,
        )
        assert (
            "knowledge.afterLeave(() => switchTab(tab, btn), null, [knowledge.activeTab()])"
            in app
        )

    def test_page_keys_and_page_changes_cancel_an_open_confirm(self):
        # Review B5: app.js has no probe. A number key does nothing while the confirm is open,
        # and every page change (click, key, hash change) answers an open confirm no first.
        app = self._APP
        keydown = app[app.index("document.addEventListener('keydown'") :]
        guard = "if (isApiKeyModalOpen() || knowledge.confirmOpen()) return;"
        assert guard in keydown
        assert keydown.index(guard) < keydown.index("if (pageKeys[e.key])")
        nav = app[app.index("function navigate(page) {") :]
        nav = nav[: nav.index("\n}\n")]
        assert nav.index("knowledge.answerConfirm(false);") < nav.index(
            "showPage(page)"
        )

    def test_the_template_has_the_confirm_modal_and_the_create_rows(self):
        html = self._TEMPLATE
        for wanted in (
            'id="knowledge-confirm" class="modal-overlay" style="display:none;" data-action="knowledge-confirm-backdrop"',
            'id="knowledge-confirm-ok" class="btn btn-danger" data-action="knowledge" data-k="confirm-ok"',
            'id="knowledge-confirm-cancel" class="btn" data-action="knowledge" data-k="confirm-cancel"',
            'id="knowledge-okf-new"',
            'data-k="create-group" data-tab="okf"',
            'id="knowledge-skills-new"',
            'data-k="create-group" data-tab="skills"',
        ):
            assert wanted in html
        # the API key modal stays on top of the confirm
        assert html.index('id="knowledge-confirm"') < html.index('id="apikey-modal"')
        assert html.count("<kbd>Ctrl</kbd>+<kbd>S</kbd>") == 2

    def test_no_overwrite_control_in_the_knowledge_page(self):
        # D-004: a save carries the opened digest; no control may bypass the conflict rule
        for name in ("knowledge.js", "knowledge_views.js"):
            text = (_STATIC / "pages" / name).read_text(encoding="utf-8")
            code = "\n".join(
                line for line in text.splitlines() if not line.lstrip().startswith("//")
            )
            assert "overwrite" not in code.lower(), name


class TestRolesOnThePage:
    """Plan 32019baf step 27: roles on the pages. Each role surface draws only when the server
    sent a role (the DOM and the SVG of a role-free run keep their bytes) and escapes every text."""

    _TEMPLATE = (_STATIC.parent / "templates" / "index.html").read_text(
        encoding="utf-8"
    )
    _CSS = (_STATIC / "style.css").read_text(encoding="utf-8")

    def test_the_roleless_svg_keeps_its_pinned_bytes_and_a_role_adds_only_a_pill(
        self, probe
    ):
        g = probe("roles_page")["graph"]
        # the same graph and the same hash as `graph_unmoved` of stale_state.mjs
        assert g["sha1"] == "f263de7bd06eb1280c2d5f36c1708c720105b48d"
        assert g["viewBox"] == "0 0 900 400"
        assert g["plain_pills"] == 0 and g["empty_role_same"] is True
        assert g["pills"] == 2 and g["boxes_same"] is True and g["pill_text"] is True

    def test_a_hostile_role_name_is_escaped_in_the_pill_and_its_title(self, probe):
        g = probe("roles_page")["graph"]
        assert g["hostile_escaped"] is True and g["hostile_title"] is True

    def test_the_role_row_and_the_conv_card_badge_exist_only_with_a_role(self, probe):
        out = probe("roles_page")
        assert out["conversation"] == {"plain": False, "role": True, "raw": False}
        assert out["card"] == {
            "plain": False,
            "role": True,
            "raw": False,
            "state_kept": True,
        }

    def test_the_roles_tab_follows_the_drawn_fsm_and_escapes_every_cell(self, probe):
        v = probe("roles_page")["visualizer"]
        assert v["none"] == {"tab": "none", "html": ""}
        assert v["roles"]["tab"] == "" and v["roles"]["raw"] is False
        assert v["roles"]["html"] == (
            "<tr><td>&lt;img onerror=x&gt;</td><td>fast</td><td>a, &lt;script&gt;t</td>"
            "<td>none</td><td>k</td><td>30</td><td>&lt;img onerror=x&gt; be kind</td></tr>"
        )
        # a graph with no roles hides the tab and leaves it when it was the open one (and only then)
        assert v["back_to_info"] == {"tab": "none", "html": "", "switched": [0, 1]}

    def test_the_catalog_line_shows_only_with_a_catalog(self, probe):
        s = probe("roles_page")["settings"]
        assert s["none"] == {"display": "none", "names": ""}
        assert s["catalog"] == {"display": "", "names": "fast, <img onerror=x>"}
        assert s["names_inner_html"] == ""  # set as text, never as markup
        assert s["many"]["names"] == "c0, c1, c2, c3, c4, c5, c6, c7 (+2 more)"

    def test_the_role_usage_line_shows_only_with_by_role(self, probe):
        out = probe("roles_page")
        assert (
            "dashboard" not in out
        )  # a meter knows no roles: the dashboard has no such line
        assert out["eventlog"] == {"plain": False, "role": True, "raw": False}

    def test_the_static_contract_names_what_the_pages_read(self):
        html = self._TEMPLATE
        # a section inside the visualizer page: no new page, the page keys stay
        assert html.count('id="viz-roles-tab"') == 1
        assert 'data-detail="roles" style="display:none">Roles</button>' in html
        assert (
            'id="viz-detail-roles" data-detail-panel="roles" style="display:none"'
            in (html)
        )
        assert 'id="viz-roles-body"' in html
        assert 'id="set-roles" style="display:none"' in html
        assert "m-role-usage" not in html  # step 39.10 (C-02): nothing fills it
        for rule in (".role-pill {", ".role-pill-text {", ".role-badge {"):
            assert rule in self._CSS, rule
        # every role pill, badge and line class the code emits has a rule
        for name in ("graph.js", "dom.js"):
            text = (_STATIC / "utils" / name).read_text(encoding="utf-8")
            for cls in re.findall(r'class="(role-[a-z-]+)', text):
                assert f".{cls}" in self._CSS, cls

    def test_every_role_surface_is_conditional_in_the_source(self):
        pages = _STATIC / "pages"
        assert "if (n.role) {" in (_STATIC / "utils" / "graph.js").read_text(
            encoding="utf-8"
        )
        assert "if (data.role) html +=" in (pages / "conversations.js").read_text(
            encoding="utf-8"
        )
        assert "if (c.role) html +=" in (pages / "control.js").read_text(
            encoding="utf-8"
        )


class TestRolesOnTheBuilderPage:
    """Plan 32019baf step 32: the Builder page shows the roles of a document. Each surface draws
    only when the document has a role, a roleless document keeps its bytes (the hashes were taken
    on the parent commit), and every role text is escaped."""

    def test_a_roleless_document_keeps_its_bytes(self, probe):
        out = probe("builder_roles")
        assert out["cards"]["plain_sha1"] == "881724c9f379b7a815834ba33812d299f01351c1"
        assert out["page"]["plain"] == {
            "summary_roles": False,
            "cards_roles": False,
            "summary_sha1": "90e912dde8ba1ffd43c3fb75c4b277a4874dca62",
            "cards_sha1": "881724c9f379b7a815834ba33812d299f01351c1",
        }
        # an empty or malformed `roles` is no section either
        assert out["cards"]["same_with_empty_roles"] is True
        assert out["cards"]["malformed_same"] is True
        assert out["cards"]["plain_roles"] is False

    def test_the_result_summary_has_a_roles_row_only_with_roles(self, probe):
        page = probe("builder_roles")["page"]
        assert page["role"]["summary"] is True
        assert page["many"] is True  # eight names at most, the count is the whole

    def test_the_summary_cards_get_a_roles_section_and_a_badge_on_the_wearing_state(
        self, probe
    ):
        c = probe("builder_roles")["cards"]["role"]
        assert c["section"] is True and c["badges"] == 1 and c["badge"] is True
        assert c["model"] is True and c["persona"] is True and c["meta"] is True

    def test_the_roles_section_is_capped_and_only_for_an_fsm_with_states(self, probe):
        c = probe("builder_roles")["cards"]
        assert c["many"] == {"shown": 40, "n": True, "more": True}
        assert c["agent"] is False and c["roles_only"] == ""

    def test_hostile_role_text_stays_text_on_every_surface(self, probe):
        out = probe("builder_roles")
        assert out["cards"]["role"]["raw"] is False
        assert out["cards"]["role"]["name_escaped"] is True
        assert out["cards"]["hostile"] == {"badge": True, "raw": False}
        assert out["page"]["role"]["raw"] is False
        assert out["page"]["hostile_state"] == {"raw": False}

    def test_the_diff_draws_the_role_area_as_text_and_a_refused_launch_keeps_its_text(
        self, probe
    ):
        out = probe("builder_roles")
        assert out["page"]["role"]["diff_area"] is True
        assert out["page"]["role"]["diff_row"] is True
        assert out["launch"] == {
            "html": '<span class="error-message">Launch failed: this FSM has role '
            "&#39;&lt;img onerror=x&gt;&#39; that names connection &#39;strong&#39;; "
            "start the monitor with --roles FILE</span>",
            "raw": False,
        }


class TestSharedMarkup:
    """What a page draws through a helper the pages share (plan f5f132be step 4b): the three pagers,
    the chat bubbles and panels, the agent cards and Reset, as each drew them before the helpers."""

    @staticmethod
    def _pager(page, last):
        return (
            f'<button class="btn btn-sm" data-action="{page}-page-prev">&laquo; Prev</button>'
            f'<span class="pagination-info">Page {last} of {last}</span>'
            f'<button class="btn btn-sm" data-action="{page}-page-next" disabled>Next &raquo;</button>'
        )

    def test_each_pager_clamps_at_the_ends_and_draws_its_buttons(self, probe):
        out = probe("shared_markup")
        assert (out["grid"]["first"], out["grid"]["last"]) == (12, 6)
        assert (out["table"]["first"], out["table"]["last"]) == (25, 5)
        assert (out["activity"]["first"], out["activity"]["last"]) == (20, 5)
        for name, action, last in (
            ("grid", "inst", 3),
            ("table", "ctrl", 2),
            ("activity", "activity", 2),
        ):
            assert out[name]["pager"] == {
                "html": self._pager(action, last),
                "shown": "flex",
            }

    def test_a_conversation_shows_its_panels_in_order_and_the_bubbles_of_a_send(
        self, probe
    ):
        out = probe("shared_markup")
        assert out["panels"] == [
            "Last Extraction",
            "Last Response Generation",
            "Transition Classifier",
            "Message History",
        ]
        assert out["history"] == (
            '<div class="chat-bubble assistant"><div class="chat-role-tag">system</div>'
            '<div class="md-body"><p><strong>hi</strong></p></div></div>'
            '<div class="chat-bubble user"><div class="chat-role-tag">user</div>&lt;b&gt;</div></div>'
        )
        assert out["sent"] == [
            '<div class="chat-bubble user"><div class="chat-role-tag">user</div>&lt;hi&gt;</div>',
            '<div class="chat-bubble assistant"><div class="chat-role-tag">assistant</div>'
            '<div class="md-body"><p><em>yo</em></p></div></div>',
        ]

    def test_an_agent_conversation_draws_dividers_and_edged_cards(self, probe):
        card = 'style="background:var(--surface-alt,#1a1c24);border-left:3px solid '
        assert probe("shared_markup")["agent"] == (
            '<div class="chat-container" style="max-height:500px;overflow-y:auto;">'
            '<div style="text-align:center;padding:0.5rem 0;font-size:0.75rem;">'
            '<span class="text-dim">Agent started \u2014 init</span></div>'
            '<div style="text-align:center;padding:0.15rem 0;font-size:0.7rem;">'
            '<span class="text-dim">── Iteration 1 ──</span></div>'
            f'<div class="chat-bubble assistant" {card}var(--danger);">'
            '<div class="chat-role-tag" style="color:var(--danger);">⚠ Error</div>'
            '<div class="error-message">&lt;boom&gt;</div></div>'
            '<div style="text-align:center;padding:0.5rem 0;font-size:0.75rem;">'
            '<span class="text-dim">Agent completed</span></div>'
            f'<div class="chat-bubble assistant" {card}var(--success);">'
            '<div class="chat-role-tag" style="color:var(--success);">✔ Final State</div>'
            '<div style="margin-top:0.25rem;"><span class="text-dim">done:</span> y</div></div></div>'
        )

    def test_reset_puts_the_defaults_in_the_form(self, probe):
        assert probe("shared_markup")["reset"] == [
            "1.0",
            "1000",
            "5000",
            "INFO",
            False,
            True,
        ]


class TestBuilderTryInputsAndAgentBase:
    """Audit B19: `/try` parses KEY=VALUE for a workflow or agent draft, like the CLI, and a
    built agent document names its pattern in `body.extends`."""

    @pytest.mark.parametrize("kind", ["workflow", "agent"])
    def test_a_pair_is_sent_as_an_input(self, probe, kind):
        out = probe("builder_try_and_base")["tries"][kind]
        assert out["one"]["sent"] == [
            {"command": "try", "args": {"inputs": {"request": "hello"}}}
        ]
        assert out["many"]["sent"] == [
            {"command": "try", "args": {"inputs": {"task": "write it", "rule": "a=b"}}}
        ]
        assert out["bare"]["sent"] == [{"command": "try", "args": {}}]
        assert out["proto"]["sent"] == [
            {"command": "try", "args": {"inputs": {"__proto__": "x"}}}
        ]

    @pytest.mark.parametrize("kind", ["workflow", "agent"])
    def test_a_part_that_is_no_pair_is_refused_on_the_page(self, probe, kind):
        out = probe("builder_try_and_base")["tries"][kind]
        for key in ("noKey", "emptyKey"):
            assert out[key]["sent"] == []
            assert "Use /try KEY=VALUE | KEY=VALUE" in out[key]["chat"]

    def test_an_fsm_draft_still_takes_messages(self, probe):
        out = probe("builder_try_and_base")["tries"]["fsm"]
        assert out["one"]["sent"] == [
            {"command": "try", "args": {"messages": ["request=hello"]}}
        ]
        assert out["many"]["sent"] == [
            {"command": "try", "args": {"messages": ["task = write it", "rule=a=b"]}}
        ]
        assert out["noKey"]["sent"] == [
            {"command": "try", "args": {"messages": ["hello"]}}
        ]

    def test_an_agent_document_launches_as_the_pattern_it_extends(self, probe):
        out = probe("builder_try_and_base")["agents"]["extends"]
        assert out["posted"] == ["debate"]
        assert "built-in debate agent" in out["note"]

    def test_an_explicit_agent_type_wins(self, probe):
        out = probe("builder_try_and_base")["agents"]["explicit"]
        assert out["posted"] == ["reflexion"]

    @pytest.mark.parametrize("key", ["neither", "notText", "empty", "nullBody"])
    def test_a_document_that_names_no_pattern_is_react(self, probe, key):
        assert probe("builder_try_and_base")["agents"][key]["posted"] == ["react"]


class TestBuilderSteps:
    """Plan 6790f902 step 6: the Steps editor of the Builder (`pages/builder_steps.js`)."""

    def test_the_mode_switch_shows_one_side_and_chat_is_the_default(self, probe):
        out = probe("builder_steps")["mode"]
        assert out["steps_shown"] is False and out["class"] is True
        assert (out["pressed"], out["chat_pressed"]) == ("true", "false")
        assert out["one_card"] and out["select_default"] == "react"
        assert out["groups"] == [
            "With tools",
            "Decompose and reason",
            "Reasoning",
            "Other",
        ]
        chat = probe("builder_steps")["chat"]
        assert chat == {"hidden": True, "class": False, "pressed": "true"}
        html = (_STATIC.parent / "templates" / "index.html").read_text(encoding="utf-8")
        assert re.search(
            r'id="builder-mode-chat"[^>]*aria-pressed="true"', html
        ) and re.search(r'id="builder-steps"[^>]*\shidden', html)

    def test_add_remove_and_reorder_change_the_order_of_the_payload(self, probe):
        out = probe("builder_steps")
        assert out["edited"]["ids"] == ["c", "b", "step3"]
        assert out["edited"]["third_card_gone"]  # a removed card leaves no field
        body = out["saved"]["body"]
        assert [c["id"] for c in body["cards"]] == ["c", "b", "z"]

    def test_save_posts_the_exact_card_list_once(self, probe):
        out = probe("builder_steps")["saved"]
        assert out["posts"] == 1  # a second click while the first is in flight
        assert out["body"] == {
            "name": "pipe",  # trimmed
            "description": "three steps",
            "cards": [
                {"id": "c", "agent": "adapt", "task": "task c <script>", "tools": []},
                {
                    "id": "b",
                    "agent": "orchestrator",
                    "task": "task b",
                    "tools": ["memo"],
                },
                {"id": "z", "agent": "react", "task": "z task", "tools": ["lookup"]},
            ],
        }
        assert out["btn_after"] is False and "Saved pipe" in out["status"]
        assert "&lt;i&gt;1&lt;/i&gt;" in out["warnings"]

    def test_a_flagged_tool_is_disabled_and_never_sent(self, probe):
        out = probe("builder_steps")
        assert out["flagged"] == {
            "disabled": True,
            "note": True,
            "others_enabled": True,
            "desc_escaped": True,
        }
        # the probe forced the flagged box on: the payload of the third card still holds only `lookup`
        assert out["saved"]["body"]["cards"][2]["tools"] == ["lookup"]
        # a tool box under an agent that takes no tools is not sent either
        assert out["saved"]["body"]["cards"][0]["tools"] == []

    def test_a_refusal_is_shown_escaped_next_to_the_form(self, probe):
        out = probe("builder_steps")
        assert (
            "step b: the tool memo is not offered &lt;b&gt;x&lt;/b&gt;"
            in (out["refused"]["status"])
        )
        assert out["refused"]["kept"] == "c"  # what was typed stays
        assert "cannot be replaced from Steps" in out["conflict"]
        assert out["no_name"]["posts"] == 0 and "name" in out["no_name"]["status"]

    def test_a_stale_save_or_open_reply_paints_nothing(self, probe):
        out = probe("builder_steps")
        stale_save = out["stale_save"]
        assert stale_save["saved_text"] is False
        assert (stale_save["id0"], stale_save["name"]) == ("f1", "fast")
        assert stale_save["btn"] is False  # the newer request owns the button
        assert (out["stale_open"]["id0"], out["stale_open"]["name"]) == (
            "f1",
            "fast",
        )  # the slow Open, begun first, ended last and painted nothing

    def test_open_fills_the_cards_and_keeps_a_tool_the_monitor_lost_visible(
        self, probe
    ):
        out = probe("builder_steps")["open"]
        assert out["task"] == "fast <task>" and out["task_not_in_html"]
        assert out["cards"] == 1 and out["gone_row"]
        assert (out["lookup"], out["memo"], out["gone"]) == (True, False, True)

    def test_a_non_pipeline_shows_its_refusal_and_the_hint_to_use_chat(self, probe):
        out = probe("builder_steps")["open_refused"]
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out["status"]
        assert "open it in Chat" in out["status"]
        assert out["id0"] == "f1"  # the form is as it was

    def test_the_saved_list_is_escaped_and_the_cap_and_a_dropped_agent_are_said(
        self, probe
    ):
        out = probe("builder_steps")
        assert "<script>" not in out["list"]["html"]
        assert 'data-name="a&quot;&gt;&lt;script&gt;' in out["list"]["html"]
        assert out["list_hidden"] is True
        assert out["cap"]["cards"] == 20 and "at most 20 steps" in out["cap"]["status"]
        assert out["dropped"]["groups"][-1] == "Not offered by this monitor"

    def test_the_markup_wires_every_action_and_value_through_the_rules(self):
        js = (_STATIC / "pages" / "builder_steps.js").read_text(encoding="utf-8")
        html = (_STATIC.parent / "templates" / "index.html").read_text(encoding="utf-8")
        app = (_STATIC / "app.js").read_text(encoding="utf-8")
        ids = set(re.findall(r"""\$\('([a-z][\w-]*)'\)""", js))
        assert ids and [i for i in ids if f'id="{i}"' not in html] == []
        emitted = set(re.findall(r'data-steps="([\w-]+)"', js + html))
        handled = set(re.findall(r"case '([\w-]+)':", js))
        assert emitted and sorted(emitted - handled) == []
        assert "'steps':" in app and "steps.onAction(el)" in app
        assert not re.search(r"\bon(click|change|input)\s*=", js + html)
        assert "outerHTML" not in js and "document.write" not in js


class TestBuilderRun:
    """Plan 6790f902 step 7: the Run panel of the Steps editor (`pages/builder_steps_run.js`)."""

    def test_run_waits_for_a_saved_form_and_its_own_fields_do_not_unsave_it(
        self, probe
    ):
        out = probe("builder_run")
        assert out["unsaved"]["run_disabled"] is True
        assert "Save first" in out["unsaved"]["hint"]
        assert out["unsaved"]["cancel_disabled"] is True
        assert out["unsaved_posts"] == 0
        # typing in the request box after a Save leaves the form saved and Run enabled
        assert out["saved"] == {"run_disabled": False, "hint": "", "dirty": False}

    def test_run_posts_one_request_with_only_the_fields_that_were_filled(self, probe):
        out = probe("builder_run")
        assert out["no_request"]["posts"] == 0
        assert "request" in out["no_request"]["status"]
        assert out["started"]["posts"] == 1  # a second click while it started
        assert out["started"]["body"] == {
            "name": "pipe",
            "request": "go on",
            "seconds": 30,
        }  # a blank model and a blank token limit are left to the server
        assert out["started"]["stored"] == "inst-1"
        assert out["started"]["run_disabled"] is True

    def test_status_rows_render_escaped_with_the_answer_in_a_details(self, probe):
        out = probe("builder_run")
        view = out["running"]["view"]
        assert "<img" not in view and "&lt;img src=x onerror=alert(1)&gt;" in view
        assert view.count("<details") == 1 and "<pre" in view
        assert "badge-running" in view and "badge-pending" in view
        assert out["running"]["cancel_disabled"] is False
        assert out["polling"] is True

    def test_cancel_posts_once_and_the_button_disables(self, probe):
        out = probe("builder_run")
        assert out["cancel_btn"] is True
        assert out["cancel"]["posts"] == 1
        assert (
            "CANCELLED" in out["cancel"]["view"]
            and "badge-aborted" in (out["cancel"]["view"])
        )
        assert out["cancel"]["cancel_disabled"] is True
        assert out["cancel"]["run_disabled"] is False

    def test_a_poll_stops_when_the_run_reaches_a_terminal_status(self, probe):
        out = probe("builder_run")["stopped"]
        assert out["extra_gets"] == 0 and out["stored"] == "inst-1"

    def test_a_reply_for_an_older_run_paints_nothing(self, probe):
        out = probe("builder_run")["stale"]
        assert out["has_old"] is False and "second" in out["view"]

    def test_a_404_clears_the_stored_run(self, probe):
        out = probe("builder_run")["gone"]
        assert out["stored"] is None and out["view"] == ""
        assert "gone" in out["status"]

    def test_leaving_the_builder_stops_the_poll_and_coming_back_resumes_it(self, probe):
        out = probe("builder_run")["leave"]
        assert out["quiet"] == 0 and out["resumed"] >= 2

    def test_a_run_works_with_no_session_storage(self, probe):
        out = probe("builder_run")["no_storage"]
        assert out == {"posts": 1, "view": True}

    def test_the_run_panel_wires_every_id_and_action_through_the_rules(self):
        run_js = (_STATIC / "pages" / "builder_steps_run.js").read_text(
            encoding="utf-8"
        )
        steps_js = (_STATIC / "pages" / "builder_steps.js").read_text(encoding="utf-8")
        html = (_STATIC.parent / "templates" / "index.html").read_text(encoding="utf-8")
        ids = set(re.findall(r"""\$\('([a-z][\w-]*)'\)""", run_js))
        assert ids and [i for i in ids if f'id="{i}"' not in html] == []
        assert {"run", "cancel"} <= set(re.findall(r"case '([\w-]+)':", steps_js))
        assert 'data-steps="run"' in html and 'data-steps="cancel"' in html
        assert not re.search(r"\bon(click|change|input)\s*=", run_js + html)
        assert "outerHTML" not in run_js and "localStorage" not in run_js
        # every value of the status reaches the page through esc(); the one id string goes into a URL encoded
        assert "encodeURIComponent(id)" in run_js
        assert len(steps_js.splitlines()) <= 400 and len(run_js.splitlines()) <= 400
