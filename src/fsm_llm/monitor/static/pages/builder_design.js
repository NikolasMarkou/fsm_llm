// FSM-LLM Monitor: the Builder design workspace (plan 030aea07 steps 15 and 16, D-016).
//
// A reply that carries a `design` object (findings/design-contract.md) turns the Builder into a two-pane
// workspace: the chat stays on the left, and the right pane has the tabs Draft, Diagram, Diff, Checks, Try
// and Versions. A reply with no `design` leaves, or restores, today's layout: nothing here runs then.
//
// builder.js owns the session (id, token, the request in flight, the artifact); this module owns the
// design state and every design request. It talks to builder.js through the host object of `setHost`
// and imports nothing from it, so there is no import cycle. Rules kept from the page:
//   - every async path compares the session token (and its own generation counter) before it paints;
//   - every server text goes through `esc()` or `textContent`, never raw into markup;
//   - class names built from server values go through a whitelist.

import { fetchJson, postJson, listLibrary } from '../services/api.js';
import { $, esc, showError, showStatus, showToast, asArray as _list, asObject as _obj } from '../utils/dom.js';

// --- Vocabulary ---------------------------------------------------------------------------------------

export const TABS = ['draft', 'diagram', 'diff', 'checks', 'try', 'versions'];
const KINDS = ['fsm', 'workflow', 'agent'];
const SEVERITIES = ['error', 'warning', 'info'];
const SOURCES = ['build', 'refine', 'fix', 'idea', 'undo', 'redo', 'load', 'adopt'];
const RUN_STATUS = { ok: 'ok', failed: 'bad', error: 'bad', refused: 'bad', timeout: 'warn' };
const OPS = ['added', 'removed', 'changed'];
const STAGES = {
    collect: 'Collecting requirements',
    build: 'Building the draft',
    edit: 'Writing the change',
    repair: 'Repairing the draft',
    judge: 'Checking the draft',
    run: 'Running the try',
    write: 'Writing user scripts',
    ask: 'Thinking about your question',
    ideas: 'Thinking of more ideas',
};
// What the status line says while a command is in flight (the model-free ones finish at once).
const VERBS = {
    show: 'Reading the draft', diff: 'Comparing versions', check: 'Checking the draft', undo: 'Undoing',
    redo: 'Redoing', goto: 'Moving to a version', fix: 'Fixing the draft', try: 'Running a try',
    adopt: 'Applying your edit', suggest_more: 'Asking the model for ideas', apply_idea: 'Applying an idea', ask: 'Thinking about your question', save: 'Saving to the library', save_session: 'Saving the session',
};
// DECISION plan-2026-12-01T144430-bae35b90/D-013
// A draft the builder cannot write again (`editable: false`) refuses only what needs the builder to write it: these
// three. Undo, redo, goto and adopt (Edit JSON) call no model and the server takes them on ANY draft; its own reply
// to a refused /fix names them as the way out ("correct the JSON by hand and apply it again, or go back to an
// earlier version"). Do NOT refuse them on the page: a hand edit the builder cannot read back (a priority it would
// number differently, a dangling edge) made every later change impossible, so the diagram could never follow again.
const MODEL_COMMANDS = ['fix', 'apply_idea', 'suggest_more'];
const PROGRESS_POLL_MS = 1200;
const FIRST_POLL_MS = 250;
const MAX_CARDS = 40;
const MAX_IDEAS = 8;
const MAX_TRY_ROWS = 8;
const AUTO_MAX = 5;          // scripts of /try auto at most (the server's AUTO_MAX)
const AUTO_DEFAULT = 3;
const AUTO_KINDS = ['normal', 'invalid_answer', 'off_topic', 'correction', 'missing_info'];
const HELP = [
    '/show: print the draft',
    '/diff [a b]: what changed between two versions',
    '/check: run the checks',
    '/undo, /redo: move through the versions',
    '/goto N: open version N',
    '/fix N [M ...] or /fix all: apply suggestions',
    '/suggest more: ask the model for ideas of its own (its opinion, one model call)',
    '/apply N: make idea N of /suggest more one change request',
    '/try message one | message two: run the draft (an FSM)',
    '/try auto [N]: the model writes N user scripts (default 3, at most 5) and each is played on the draft (N+1 model sessions, a few minutes)',
    '/ask question: ask about the draft',
    '/save [NAME]: write the draft to the library (a draft with errors is refused; a name this session did not open or create is not replaced)',
    '/save! [NAME]: the same, even with check errors (a draft that does not load is still refused)',
    '/save-session [NAME]: keep this design session in the library, so it can be resumed later (the artifact itself goes to the library with Save to library)',
].join('\n');

const _svg = body => `<svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${body}</svg>`;
const ICON = {
    error: _svg('<circle cx="8" cy="8" r="6.25"/><path d="M8 4.6v4M8 11.2v.2"/>'),
    warning: _svg('<path d="M8 2.2 14.3 13.2H1.7z"/><path d="M8 6.6v3.1M8 11.7v.2"/>'),
    info: _svg('<circle cx="8" cy="8" r="6.25"/><path d="M8 7.2v4M8 4.8v.2"/>'),
    check: _svg('<circle cx="8" cy="8" r="6.25"/><path d="M5.2 8.2l2 2 3.6-4"/>'),
    undo: _svg('<path d="M5 3 2.2 5.8 5 8.6"/><path d="M2.6 5.8H9a4.4 4.4 0 0 1 0 8.8H5.5"/>'),
    redo: _svg('<path d="M11 3l2.8 2.8L11 8.6"/><path d="M13.4 5.8H7a4.4 4.4 0 0 0 0 8.8h3.5"/>'),
    plus: _svg('<path d="M8 3v10M3 8h10"/>'),
    x: _svg('<path d="M4 4l8 8M12 4l-8 8"/>'),
    play: _svg('<path d="M5 3.2v9.6L12.6 8z"/>'),
    eye: _svg('<path d="M1.5 8S4 3.5 8 3.5 14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8z"/><circle cx="8" cy="8" r="2"/>'),
    diff: _svg('<path d="M5 2.5v8M2.5 5H7.5M11 13.5v-8M8.5 11h5"/>'),
    ask: _svg('<path d="M2.5 3.5h11v7h-6L4.5 13.5v-3h-2z"/>'),
    lock: _svg('<rect x="3.2" y="7" width="9.6" height="6.5" rx="1.2"/><path d="M5.2 7V5a2.8 2.8 0 0 1 5.6 0v2"/>'),
    save: _svg('<path d="M3 2.5h8l2.5 2.5v8.5H3z"/><path d="M5.5 2.5v3.5h4V2.5M5.5 13.5V9.5h5v4"/>'),
    wand: _svg('<path d="M3 13 11 5M10 2.5v2M13.5 6h-2M12.5 3.5l-1.2 1.2M5.5 3v1.6M4.7 3.8H6.3"/>'),
};

// --- State ------------------------------------------------------------------------------------------

let _host = null;
let _design = null;          // the last `design` object of a reply
let _mounted = false;
let _known = false;          // the last reply carried a design object, active or not (a command typed before the first build is answered here)
let _tab = 'draft';
let _busy = false;
let _bannerShown = '';       // the banner text the user dismissed
let _suggestKey = null;      // the version the chat suggestion cards were drawn for
let _internal = null;        // the last internal_state of a collect reply (the Draft empty state reads it)
let _progress = null;        // {stage, detail}
let _began = 0;
let _progressGen = 0;
let _pollTimer = null;
let _clockTimer = null;
let _pollInFlight = false;
let _pollOff = false;        // the server has no progress route (404)
let _listGen = 0;            // the Open saved and Resume lists
let _autoCount = AUTO_DEFAULT;   // the number of simulated users /try auto asks for
let _keptName = null;        // the session_name of the last design (a change of it clears what was typed)
let _sessName = null;        // the text typed in the session name field (null: untouched, the field shows the kept or loaded name)
let _tryMessages = [''];
let _tryInputs = [{ k: '', v: '' }];
let _diffSel = { a: null, b: null };
let _autoDiffed = -1;   // the version number the Diff tab already compared with its predecessor on opening
let _moved = [];             // [{node, parent, next}] for the nodes mounted into the workspace
const _sig = {};

/** The functions of builder.js this module needs (see the call in builder.js; none is optional). */
export function setHost(host) {
    _host = host;
}

export function isActive() {
    return _mounted && !!_design;
}

export function isReadOnly() {
    return isActive() && _design.editable === false;
}

const _num = v => (Number.isFinite(Number(v)) ? Number(v) : 0);
const _pick = (v, allowed, fallback) => (allowed.includes(v) ? v : fallback);
const _text = (v, max = 400) => { const s = v == null ? '' : String(v); return s.length > max ? `${s.slice(0, max)}...` : s; };

/** Write `html` into the element `id` unless it is what the element already shows; keep the focus on a `data-fk` control. */
function _paint(id, html) {
    const el = $(id);
    if (!el || _sig[id] === html) return;
    const active = document.activeElement;
    const key = active?.dataset?.fk;
    el.innerHTML = html;
    _sig[id] = html;
    if (key && el.querySelector) el.querySelector(`[data-fk="${key}"]`)?.focus?.();
}

function _show(id, on) {
    const el = $(id);
    if (!el) return;
    if (on) el.removeAttribute('hidden'); else el.setAttribute('hidden', '');
}

// --- Mount and unmount: today's layout comes back untouched ----------------------------------------------

function _move(nodeId, slotId) {
    const node = $(nodeId), slot = $(slotId);
    if (!node || !slot) return;
    _moved.push({ node, parent: node.parentNode, next: node.nextSibling });
    slot.appendChild(node);
}

function mount() {
    _mounted = true;
    _move('builder-result-graph', 'builder-diagram-slot');
    _move('builder-result-panel', 'builder-draft-slot');
    _move('builder-status', 'builder-status-slot');
    $('page-builder')?.classList.add('builder-design-on');
    _show('builder-workspace', true);
    _show('builder-design-header', true);
    _show('builder-chips', true);
    _show('builder-hint', true);
    $('builder-state-panel')?.setAttribute('hidden', '');
}

function unmount() {
    for (const { node, parent, next } of _moved.reverse()) parent?.insertBefore?.(node, next ?? null);
    _moved = [];
    _mounted = false;
    _stopProgress();
    $('page-builder')?.classList.remove('builder-design-on');
    for (const id of ['builder-workspace', 'builder-design-header', 'builder-chips', 'builder-hint', 'builder-progress']) _show(id, false);
    $('builder-state-panel')?.removeAttribute('hidden');
    const cards = $('builder-design-cards');
    if (cards) cards.innerHTML = '';
    for (const k of Object.keys(_sig)) delete _sig[k];
}

/** A new or reset session: forget everything of the old one. */
export function reset() {
    _stopProgress();
    _pollOff = false;       // a 404 of the old session (deleted, expired) says nothing of the next one
    _design = null;
    _known = false;
    _busy = false;
    _tab = 'draft';
    _suggestKey = null;
    _internal = null;
    _bannerShown = '';
    _sessName = null;
    _keptName = null;
    _tryMessages = [''];
    _tryInputs = [{ k: '', v: '' }];
    _diffSel = { a: null, b: null };
    _autoDiffed = -1;
    _progressGen++;
    if (_mounted) unmount();
    _design = null;
}

/** The session is gone (Cancel): the workspace stays readable, no command can run. */
export function onSessionEnded() {
    _stopProgress();
    _busy = false;
    if (_mounted) { _renderChips(); }
}

export function setInternalState(state) {
    _internal = state && typeof state === 'object' ? state : null;
    if (_mounted) _renderDraftEmpty();
}

// --- Entry from builder.js ---------------------------------------------------------------------------

/** Take the `design` of a reply. Returns true when the workspace is on (the page shows it), false when the reply has none. */
export function applyReply(data) {
    const d = data?.design;
    _known = !!d && typeof d === 'object' && !Array.isArray(d);
    if (!d || typeof d !== 'object' || Array.isArray(d) || d.active === false) {
        if (_mounted) unmount();
        _design = null;
        return false;
    }
    const kept = typeof d.session_name === 'string' ? d.session_name : null;
    if (kept !== _keptName) { _keptName = kept; _sessName = null; }   // the field follows the name the server says, not a stale typed one
    _design = d;
    if (d.diff && typeof d.diff === 'object') _diffSel = { a: _num(d.diff.from), b: _num(d.diff.to) };
    if (!_mounted) mount();
    if (data.internal_state) _internal = data.internal_state;
    _render();
    return true;
}

/** Called by builder.js after it painted a result: the pieces of the result panel the workspace overrides. */
export function afterPaint() {
    if (!_mounted) return;
    _renderCards();
    _show('builder-design-cards', true);
}

/** `{name}` the save panel starts with: the name an artifact was opened under, else the artifact's own. Never an overwrite flag (D-051). */
export function savePrefill(artifact) {
    const base = { name: typeof artifact?.name === 'string' ? artifact.name.slice(0, 64) : '' };
    if (!isActive()) return base;
    const loaded = _design.loaded_name;
    if (typeof loaded !== 'string' || !loaded) return base;
    return { name: loaded.slice(0, 64) };
}

/** The status line after a result was painted: a read-only artifact does not say it can be refined. */
export function completeStatus(fallback) {
    if (!isActive()) return fallback;
    if (isReadOnly()) return 'The builder cannot change this draft. Edit the JSON by hand, or use the commands below to look at it.';
    return typeof _design.loaded_name === 'string' && _design.loaded_name
        ? 'Opened for editing. Describe a change below, then save it under its name or another one.'
        : fallback;
}

/** The input placeholder: the design workspace says what it takes, a read-only artifact says what it refuses. */
export function placeholder(fallback) {
    if (!isActive()) return fallback;
    if (isReadOnly()) return 'Read-only: /show /diff /check /try /ask /undo /redo';
    return _design.versions?.length ? 'Describe a change, or type a /command (Enter to send)' : fallback;
}

// --- Rendering ---------------------------------------------------------------------------------------

function _currentVersion() {
    const versions = _list(_design?.versions);
    return versions.find(v => v?.current) || versions[versions.length - 1] || null;
}

function _render() {
    _renderHeader();
    _renderTabs();
    _renderDraftEmpty();
    _renderDiagramEmpty();
    _renderCards();
    _renderChecks();
    _renderDiff();
    _renderTry();
    _renderVersions();
    _renderChips();
    _syncInput();
}

function _chip(cls, inner, title = '') {
    return `<span class="dchip ${cls}"${title ? ` title="${esc(title)}"` : ''}>${inner}</span>`;
}

function _renderHeader() {
    const d = _design;
    const kind = _pick(d.kind, KINDS, 'fsm');
    const cur = _currentVersion();
    let chips = _chip(`dchip-kind dchip-kind-${kind}`, esc(kind === 'fsm' ? 'FSM' : kind));
    if (typeof d.loaded_name === 'string' && d.loaded_name) {
        chips += _chip('dchip-name', `${ICON.save}<span>${esc(_text(d.loaded_name, 64))}</span>`, 'Opened from the library');
    }
    if (typeof d.session_name === 'string' && d.session_name) {
        chips += _chip('dchip-name', `${ICON.save}<span>Kept as ${esc(_text(d.session_name, 64))}</span>`, 'This design session is kept in the library and written after every change');
    }
    if (typeof d.model_label === 'string' && d.model_label) chips += _chip('dchip-model', esc(_text(d.model_label, 80)), 'Model of this session');
    if (cur) {
        chips += _chip('dchip-version', `Version ${esc(_num(cur.number))} of ${esc(_list(d.versions).length)}`);
        chips += cur.is_valid
            ? _chip('dchip-ok', `${ICON.check}<span>Valid</span>`, 'The draft passes the checks')
            : _chip('dchip-bad', `${ICON.error}<span>Not valid</span>`, 'The draft fails the checks');
    }
    _paint('design-header-chips', chips);

    const ro = d.editable === false;
    const reason = typeof d.editable_reason === 'string' ? d.editable_reason.trim() : '';
    _show('design-readonly', ro);
    _paint('design-readonly', ro
        ? `${ICON.lock}<div><strong>Read-only.</strong> ${esc(_text(reason || 'The builder cannot edit this artifact.', 400))} You can still edit the JSON by hand, go back with /undo, and use /show, /diff, /check, /try and /ask.</div>`
        : '');

    const banner = typeof d.banner === 'string' ? d.banner.trim() : '';
    const showBanner = !!banner && banner !== _bannerShown;
    _show('design-banner', showBanner);
    _paint('design-banner', showBanner
        ? `${ICON.info}<div>${esc(_text(banner, 600))}</div><button class="dbtn-ghost" type="button" data-action="design" data-design="dismiss-banner" data-fk="banner" aria-label="Dismiss this note">${ICON.x}</button>`
        : '');
}

function _setTab(tab, focus = false) {
    if (!TABS.includes(tab)) return;
    _tab = tab;
    _renderTabs();
    if (tab === 'diagram') _host?.redrawGraph?.();  // the graph is laid out against a visible pane
    if (tab === 'diff') _autoDiff();
    if (focus) $(`dtab-${tab}`)?.focus?.();
}

/** Opening the Diff tab with at least two versions compares the previous with the current one (no model call), once per version. */
function _autoDiff() {
    const versions = _list(_design?.versions);
    const cur = versions.find(v => v && v.current);
    if (!cur || versions.length < 2 || _design?.diff || _autoDiffed === cur.number) return;
    if (!_host?.sessionId?.() || _host.isBusy()) return;
    _autoDiffed = cur.number;
    runCommand('diff', {});
}

function _renderTabs() {
    const checks = _design?.check;
    const nErr = _list(checks?.errors).length, nWarn = _list(checks?.warnings).length;
    for (const t of TABS) {
        const btn = $(`dtab-${t}`);
        const on = t === _tab;
        if (btn) {
            btn.setAttribute('aria-selected', on ? 'true' : 'false');
            btn.setAttribute('tabindex', on ? '0' : '-1');
            btn.classList.toggle('active', on);
        }
        _show(`dpane-${t}`, on);
    }
    const badge = $('dtab-checks-count');
    if (badge) {
        const n = nErr + nWarn;
        badge.textContent = n ? String(n) : '';
        badge.className = `ws-count${nErr ? ' ws-count-bad' : n ? ' ws-count-warn' : ''}`;
        if (n) badge.removeAttribute('hidden'); else badge.setAttribute('hidden', '');
    }
}

function _renderDiagramEmpty() {
    const fsm = _pick(_design?.kind, KINDS, 'fsm') === 'fsm';
    _show('design-diagram-empty', !fsm);
    _paint('design-diagram-empty', fsm ? '' : '<h3>No diagram for this kind</h3><p>Diagrams are drawn for FSM drafts. The Draft tab lists the steps or options in order.</p>');
}

function _renderDraftEmpty() {
    const has = _list(_design?.versions).length > 0;
    _show('design-draft-empty', !has);
    if (has) return;
    const prog = _obj(_internal?.builder_progress);
    const pct = Math.max(0, Math.min(100, _num(prog.percentage)));
    const missing = _list(prog.missing).map(m => `<li>${esc(_text(m, 80))}</li>`).join('');
    _paint('design-draft-empty', `
        <div class="ws-empty-art" aria-hidden="true">${_svg('<path d="M3 2.5h7l3 3v8H3z"/><path d="M10 2.5v3h3M5.5 8.5h5M5.5 11h3"/>')}</div>
        <h3>No draft yet</h3>
        <p>Describe what you want in the chat. When the requirements are clear, say <strong>build it</strong> and the first version appears here.</p>
        ${_internal?.builder_progress ? `<div class="ws-progress" role="img" aria-label="Requirements collected: ${pct.toFixed(0)} percent"><div class="ws-progress-bar" style="width:${pct}%"></div></div>
        <p class="ws-hint">${pct.toFixed(0)}% of the requirements collected.</p>${missing ? `<p class="ws-hint">Still needed:</p><ul class="ws-missing">${missing}</ul>` : ''}` : ''}`);
}

// Draft: the readable summary, as cards. The JSON view, Edit JSON, Save and Launch are the result panel builder.js owns.

function _firstText(obj, keys) {
    for (const k of keys) if (typeof obj?.[k] === 'string' && obj[k].trim()) return obj[k].trim();
    return '';
}

function _card(title, badges, text, meta) {
    return `<article class="dcard"><header class="dcard-head"><h4 class="dcard-title">${esc(_text(title, 80))}</h4>${badges}</header>`
        + (text ? `<p class="dcard-text">${esc(_text(text, 180))}</p>` : '')
        + (meta ? `<p class="dcard-meta">${esc(_text(meta, 160))}</p>` : '') + '</article>';
}

const _badge = (cls, text) => `<span class="dbadge dbadge-${cls}">${esc(text)}</span>`;

/** The summary cards of an artifact: states of an FSM, steps of a workflow, options of an agent. Text is escaped and capped. */
export function summaryCardsHtml(artifact, kind) {
    const a = _obj(artifact);
    let title = '', cards = [], total = 0;
    if (kind === 'fsm' && _obj(a.states) && Object.keys(_obj(a.states)).length) {
        title = 'States';
        const ids = Object.keys(a.states);
        total = ids.length;
        cards = ids.slice(0, MAX_CARDS).map(id => {
            const st = _obj(a.states[id]);
            const trans = _list(st.transitions);
            const role = typeof st.role === 'string' && st.role ? `<span class="role-badge">${esc(_text(st.role, 40))}</span>` : '';  // only a state that wears a role
            const badges = (id === a.initial_state ? _badge('initial', 'start') : '') + (trans.length ? '' : _badge('terminal', 'end')) + role;
            const targets = [...new Set(trans.map(t => _obj(t).target_state).filter(Boolean))];
            return _card(id, badges, _firstText(st, ['purpose', 'description']), targets.length ? `to ${targets.join(', ')}` : 'ends here');
        });
    } else if (kind === 'workflow') {
        const body = _obj(a.body || a);
        const steps = _obj(body.steps);
        title = 'Steps';
        const ids = Object.keys(steps);
        total = ids.length;
        cards = ids.slice(0, MAX_CARDS).map(id => {
            const st = _obj(steps[id]);
            const badges = (id === body.initial_step_id ? _badge('initial', 'start') : '') + (st.step_type ? _badge('type', String(st.step_type)) : '');
            const next = _firstText(st, ['next_step_id', 'next_step']);
            return _card(id, badges, _firstText(st, ['description', 'message', 'executable', 'callable', 'prompt', 'name']), next ? `then ${next}` : '');
        });
    } else if (kind === 'agent') {
        const body = _obj(a.body || a);
        title = 'Options';
        const rows = [];
        if (body.extends) rows.push(['base pattern', String(body.extends)]);
        for (const [k, v] of Object.entries(_obj(body.options || body.variables))) rows.push([k, typeof v === 'string' ? v : JSON.stringify(v)]);
        for (const k of ['task', 'prompt', 'agent_type']) if (typeof a[k] === 'string') rows.push([k, a[k]]);
        total = rows.length;
        cards = rows.slice(0, MAX_CARDS).map(([k, v]) => _card(k, '', v, ''));
    }
    if (!cards.length) return '';
    const roles = kind === 'fsm' ? _obj(a.roles) : {};  // a Roles section only when the document has roles
    const rids = Object.keys(roles);
    return _section(title, cards, total) + _section('Roles', rids.slice(0, MAX_CARDS).map(id => {
        const r = _obj(roles[id]), scope = _list(_obj(r.context_scope).read_keys).join(', ');
        const meta = [_firstText(r, ['instructions']) && `instructions: ${_text(_firstText(r, ['instructions']), 80)}`, scope && `reads ${scope}`].filter(Boolean).join('; ');
        return _card(id, typeof r.model === 'string' && r.model ? _badge('type', r.model) : '', _firstText(r, ['persona']), meta);
    }), rids.length);
}

function _section(title, cards, total) {
    if (!cards.length) return '';
    const more = total > cards.length ? `<p class="ws-hint">and ${total - cards.length} more</p>` : '';
    return `<section class="dcards" aria-label="${esc(title)}"><h3 class="dsection">${esc(title)} <span class="dsection-n">${total}</span></h3><div class="dcards-grid">${cards.join('')}</div>${more}</section>`;
}

function _renderCards() {
    if (!_design) return;
    const art = _host?.getArtifact?.();
    let parsed = null;
    try { parsed = art?.text ? JSON.parse(art.text) : null; } catch { parsed = null; }
    _paint('builder-design-cards', parsed ? summaryCardsHtml(parsed, _pick(art.type, KINDS, _pick(_design.kind, KINDS, 'fsm'))) : '');
}

// Checks

function _suggestionFor(finding, suggestions) {
    return suggestions.find(s => s.code && s.code === finding.code && (s.where || '') === (finding.where || ''))
        || suggestions.find(s => s.code && s.code === finding.code) || null;
}

function _findingCard(f, suggestion, canFix) {
    const sev = _pick(f.severity, SEVERITIES, 'error');
    const fix = typeof f.fix === 'string' && f.fix.trim() ? `<p class="dfinding-fix"><span>Suggested</span> ${esc(_text(f.fix, 300))}</p>` : '';
    const btn = suggestion
        ? `<button class="btn btn-sm" type="button" data-action="design" data-design="fix" data-number="${esc(_num(suggestion.number))}" data-fk="fix-${esc(_num(suggestion.number))}"${canFix && !_busy ? '' : ' disabled'} title="Apply this suggestion as one change request">${ICON.wand}<span>Fix</span></button>`
        : '';
    return `<article class="dfinding dfinding-${sev}"><span class="dfinding-icon">${ICON[sev]}</span>
        <div class="dfinding-body"><div class="dfinding-top">${f.where ? `<span class="dwhere">${esc(_text(f.where, 80))}</span>` : ''}${f.code ? `<span class="dcode">${esc(_text(f.code, 60))}</span>` : ''}</div>
        <p class="dfinding-msg">${esc(_text(f.message, 500))}</p>${fix}</div>${btn}</article>`;
}

/** The "More ideas" group of the Checks tab: the model's own ideas, labelled its opinion, each applied only by a click. */
export function ideasHtml(design, canApply, busy) {
    const d = _obj(design);
    const ideas = _list(d.ideas).map(i => _obj(i)).filter(i => Number.isInteger(i.number) && i.number > 0 && typeof i.text === 'string' && i.text.trim()).slice(0, MAX_IDEAS);
    const ask = `<button class="btn btn-sm" type="button" data-action="design" data-design="cmd" data-cmd="suggest_more" data-fk="ideas-more"${canApply && !busy ? '' : ' disabled'} title="One model call: ideas the checker did not list">${ICON.wand}<span>${ideas.length ? 'Ask again' : 'More ideas'}</span></button>`;
    const note = typeof d.ideas_note === 'string' && d.ideas_note.trim() ? `<p class="dideas-note">${esc(_text(d.ideas_note, 500))}</p>` : '';
    const cards = ideas.map(i => `<article class="dfinding dfinding-info dfinding-idea"><span class="dfinding-icon">${ICON.wand}</span>
        <div class="dfinding-body"><div class="dfinding-top"><span class="dbadge dbadge-opinion">${esc(_text(i.label || "Model's opinion", 40))}</span></div>
        <p class="dfinding-msg">${esc(_text(i.text, 400))}</p>${i.why ? `<p class="dfinding-fix"><span>Why</span> ${esc(_text(i.why, 300))}</p>` : ''}</div>
        <button class="btn btn-sm" type="button" data-action="design" data-design="apply-idea" data-number="${esc(_num(i.number))}" data-fk="idea-${esc(_num(i.number))}"${canApply && !busy ? '' : ' disabled'} title="Make this one change request">${ICON.plus}<span>Apply</span></button></article>`).join('');
    return `<h3 class="dsection">More ideas (the model's opinion)</h3><div class="dideas-head">${ask}</div>${note}${cards ? `<div class="dfindings">${cards}</div>` : ''}`;
}

function _ideasHtml(d, canApply) {
    return ideasHtml(d, canApply, _busy);
}

function _renderChecks() {
    const d = _design;
    const check = _obj(d.check);
    if (!d.check) {
        _paint('design-checks', `<div class="ws-empty"><h3>No checks yet</h3><p>Run <strong>Check</strong> to look for problems in the draft.</p></div>`);
        return;
    }
    const errors = _list(check.errors), warnings = _list(check.warnings), info = _list(check.info);
    const suggestions = _list(d.suggestions).map(s => _obj(s));
    const canFix = d.editable !== false;
    const used = new Set();
    const cards = [...errors, ...warnings].map(raw => {
        const f = _obj(raw);
        const s = _suggestionFor(f, suggestions);
        if (s) used.add(s);
        return _findingCard(f, s, canFix);
    }).join('');
    const rest = suggestions.filter(s => !used.has(s));
    const restHtml = rest.length ? `<h3 class="dsection">Other suggestions</h3>${rest.map(s => `<article class="dfinding dfinding-${_pick(s.severity, SEVERITIES, 'info')}"><span class="dfinding-icon">${ICON[_pick(s.severity, SEVERITIES, 'info')]}</span><div class="dfinding-body"><div class="dfinding-top">${s.where ? `<span class="dwhere">${esc(_text(s.where, 80))}</span>` : ''}${s.code ? `<span class="dcode">${esc(_text(s.code, 60))}</span>` : ''}</div><p class="dfinding-msg">${esc(_text(s.title || s.detail, 300))}</p>${s.detail && s.title ? `<p class="dfinding-fix">${esc(_text(s.detail, 300))}</p>` : ''}</div><button class="btn btn-sm" type="button" data-action="design" data-design="fix" data-number="${esc(_num(s.number))}" data-fk="fix-${esc(_num(s.number))}"${canFix && !_busy ? '' : ' disabled'}>${ICON.wand}<span>Apply</span></button></article>`).join('')}` : '';
    const clean = !errors.length && !warnings.length;
    const head = clean
        ? `<div class="dpass">${ICON.check}<div><strong>All checks pass</strong><p>${check.is_valid === false ? 'The loader still refuses this draft.' : 'No errors and no warnings on this version.'}</p></div></div>`
        : `<div class="dchecks-head"><div class="dchecks-count"><span class="dnum dnum-bad">${errors.length}</span> error${errors.length === 1 ? '' : 's'}<span class="dnum dnum-warn">${warnings.length}</span> warning${warnings.length === 1 ? '' : 's'}</div>
           <button class="btn btn-sm btn-primary" type="button" data-action="design" data-design="fix-all" data-fk="fix-all"${canFix && !_busy && suggestions.length ? '' : ' disabled'}>${ICON.wand}<span>Fix all</span></button></div>`;
    const ideasHtml = _ideasHtml(d, canFix);
    const infoHtml = info.length ? `<h3 class="dsection">Notes</h3><ul class="dnotes">${info.map(i => `<li>${esc(_text(i, 300))}</li>`).join('')}</ul>` : '';
    _paint('design-checks', `${head}${cards ? `<div class="dfindings">${cards}</div>` : ''}${restHtml}${ideasHtml}${infoHtml}`);
}

// Diff

function _versionOptions(selected) {
    return _list(_design?.versions).map(v => {
        const n = _num(v?.number);
        return `<option value="${n}"${n === selected ? ' selected' : ''}>v${n} ${esc(_pick(v?.source, SOURCES, 'build'))}${v?.current ? ' (current)' : ''}</option>`;
    }).join('');
}

function _renderDiff() {
    const versions = _list(_design?.versions);
    const diff = _design?.diff;
    const cur = _currentVersion();
    const numbers = versions.map(x => _num(x?.number));
    // The user's choice wins while both versions still exist; else the last diff, else previous and current.
    const kept = _diffSel.a != null && numbers.includes(_diffSel.a) && numbers.includes(_diffSel.b);
    const to = kept ? _diffSel.b : diff ? _num(diff.to) : cur ? _num(cur.number) : (numbers[numbers.length - 1] ?? 0);
    const from = kept ? _diffSel.a : diff ? _num(diff.from) : Math.max(numbers[0] ?? 1, to - 1);
    const canCompare = versions.length > 1 && !_busy;
    _paint('design-diff-controls', `<label class="dsel"><span>From</span><select data-diff-sel="a" aria-label="Compare from version">${_versionOptions(from)}</select></label>
        <span class="dsel-arrow" aria-hidden="true">${_svg('<path d="M2.5 8h11M9.5 4l4 4-4 4"/>')}</span>
        <label class="dsel"><span>To</span><select data-diff-sel="b" aria-label="Compare to version">${_versionOptions(to)}</select></label>
        <button class="btn btn-sm btn-primary" type="button" data-action="design" data-design="diff-run" data-fk="diff-run"${canCompare ? '' : ' disabled'}>${ICON.diff}<span>Compare</span></button>`);
    if (!diff || typeof diff !== 'object') {
        _paint('design-diff-body', `<div class="ws-empty"><h3>${versions.length > 1 ? 'Pick two versions' : 'Nothing to compare yet'}</h3><p>${versions.length > 1 ? 'Choose a start and an end version, then press Compare.' : 'The first change you make creates a second version to compare with.'}</p></div>`);
        return;
    }
    const changes = _list(diff.changes).map(c => _obj(c));
    const count = op => changes.filter(c => c.op === op).length;
    const rows = changes.map(c => {
        const op = _pick(c.op, OPS, 'changed');
        const sign = op === 'added' ? '+' : op === 'removed' ? '-' : '~';
        const fields = _list(c.fields).map(f => `<li><span class="ddiff-fname">${esc(_text(_obj(f).name, 60))}</span> <span class="ddiff-fsum">${esc(_text(_obj(f).summary, 240))}</span></li>`).join('');
        return `<div class="ddiff-row ddiff-${op}"><span class="ddiff-sign" aria-hidden="true">${sign}</span><div class="ddiff-main"><div class="ddiff-top"><span class="ddiff-op">${esc(op)}</span><span class="dwhere">${esc(_text(c.area, 40))}</span><code class="ddiff-key">${esc(_text(c.key, 80))}</code></div>${fields ? `<ul class="ddiff-fields">${fields}</ul>` : ''}</div></div>`;
    }).join('');
    const text = typeof diff.text === 'string' ? diff.text : '';
    const summary = changes.length
        ? `<div class="ddiff-summary"><strong>v${esc(_num(diff.from))}</strong> to <strong>v${esc(_num(diff.to))}</strong><span class="dnum dnum-ok">${count('added')} added</span><span class="dnum dnum-bad">${count('removed')} removed</span><span class="dnum dnum-warn">${count('changed')} changed</span></div>`
        : `<div class="ddiff-summary"><strong>v${esc(_num(diff.from))}</strong> to <strong>v${esc(_num(diff.to))}</strong></div>`;
    const plain = changes.length && text ? `<details class="ddiff-plain"><summary>Plain text</summary><pre>${esc(_text(text, 4000))}</pre></details>` : '';
    const empty = !changes.length ? `<div class="ws-empty ws-empty-compact"><h3>${esc(_text(text || 'No change.', 200))}</h3></div>` : '';
    _paint('design-diff-body', `${summary}${empty}<div class="ddiff-rows">${rows}</div>${plain}`);
}

// Try

function _tryKind() {
    return _pick(_design?.kind, KINDS, 'fsm');
}

function _renderTryComposer() {
    const kind = _tryKind();
    let rows = '';
    if (kind === 'fsm') {
        rows = _tryMessages.map((m, i) => `<div class="dtry-row"><span class="dtry-n">${i + 1}</span><input type="text" class="flex-1" data-try="msg" data-i="${i}" data-fk="try-m-${i}" value="${esc(m)}" maxlength="2000" placeholder="What the user says" aria-label="Message ${i + 1}" autocomplete="off">${_tryMessages.length > 1 ? `<button class="dbtn-ghost" type="button" data-action="design" data-design="try-remove" data-i="${i}" aria-label="Remove message ${i + 1}">${ICON.x}</button>` : ''}</div>`).join('');
    } else {
        rows = _tryInputs.map((r, i) => `<div class="dtry-row"><input type="text" data-try="k" data-i="${i}" data-fk="try-k-${i}" value="${esc(r.k)}" maxlength="64" placeholder="input name" aria-label="Input name ${i + 1}" autocomplete="off" class="dtry-key"><input type="text" class="flex-1" data-try="v" data-i="${i}" data-fk="try-v-${i}" value="${esc(r.v)}" maxlength="2000" placeholder="value" aria-label="Value ${i + 1}" autocomplete="off">${_tryInputs.length > 1 ? `<button class="dbtn-ghost" type="button" data-action="design" data-design="try-remove" data-i="${i}" aria-label="Remove input ${i + 1}">${ICON.x}</button>` : ''}</div>`).join('');
    }
    const max = kind === 'fsm' ? _tryMessages.length : _tryInputs.length;
    const intro = kind === 'fsm'
        ? 'Type what a user would say, one message per row. The draft answers each in order.'
        : `Give the ${kind === 'agent' ? 'agent its task' : 'workflow its inputs'}. Each row is one input name and its value.`;
    _paint('design-try-composer', `<p class="dtry-intro">${esc(intro)}</p><div class="dtry-rows">${rows}</div>
        <div class="dtry-actions"><button class="btn btn-sm" type="button" data-action="design" data-design="try-add" data-fk="try-add"${max >= MAX_TRY_ROWS ? ' disabled' : ''}>${ICON.plus}<span>${kind === 'fsm' ? 'Add message' : 'Add input'}</span></button>
        <button class="btn btn-sm btn-primary" type="button" data-action="design" data-design="try-run" data-fk="try-run"${_busy ? ' disabled' : ''}>${ICON.play}<span>Run try</span></button></div>${kind === 'fsm' ? _autoBlock() : ''}`);
}

/** The "simulated users" block of the Try tab (an FSM only: a workflow or an agent has no user). */
function _autoBlock() {
    const options = Array.from({ length: AUTO_MAX }, (_, i) => i + 1).map(n => `<option value="${n}"${n === _autoCount ? ' selected' : ''}>${n}</option>`).join('');
    return `<div class="dauto"><p class="dtry-intro">Or let the model play the user: it writes short user scripts, one normal and the rest awkward (a wrong answer, an off-topic one), and each is played on the draft. This is one model call for the scripts and one conversation per script, so it takes a few minutes.</p>
        <div class="dtry-actions"><label class="dsel"><span>Scripts</span><select data-try="count" data-fk="try-count" aria-label="Number of simulated users">${options}</select></label>
        <button class="btn btn-sm" type="button" data-action="design" data-design="try-auto" data-fk="try-auto"${_busy ? ' disabled' : ''} title="${_autoCount + 1} model sessions: one to write the scripts, ${_autoCount} to play them">${ICON.wand}<span>Auto (simulated users)</span></button></div></div>`;
}

function _bubble(role, text) {
    return `<div class="dbubble dbubble-${role}"><span class="dbubble-who">${role === 'user' ? 'User' : 'Draft'}</span><div class="dbubble-text">${esc(_text(text, 3000))}</div></div>`;
}

function _kvTable(obj, cls) {
    const rows = Object.entries(_obj(obj)).slice(0, 40).map(([k, v]) => `<div class="dkv-row"><dt>${esc(_text(k, 60))}</dt><dd>${v === '' || v == null ? '<span class="dkv-empty">empty</span>' : esc(_text(typeof v === 'string' ? v : JSON.stringify(v), 1200))}</dd></div>`).join('');
    return rows ? `<dl class="dkv ${cls}">${rows}</dl>` : '';
}

/** The markup of a run report (escaped, capped; a hostile text stays text). */
export function runReportHtml(run, canFix) {
    const r = _obj(run);
    const status = typeof r.status === 'string' ? r.status : 'error';
    const tone = RUN_STATUS[status] || 'bad';
    if (r.mode === 'auto') return _autoReportHtml(r, status, tone, canFix);
    const head = `<div class="drun-head"><span class="dstatus dstatus-${tone}">${esc(_text(status, 20))}</span>${r.seconds != null ? `<span class="dchip">${esc(_num(r.seconds).toFixed(1))} s</span>` : ''}${r.model ? `<span class="dchip dchip-model">${esc(_text(r.model, 80))}</span>` : ''}</div>`;
    const why = r.reason || r.error
        ? `<div class="dalert" role="alert">${ICON.error}<div>${r.reason ? `<p>${esc(_text(r.reason, 400))}</p>` : ''}${r.error ? `<p>${esc(_text(r.error, 600))}</p>` : ''}</div></div>` : '';
    let body = '';
    if (r.kind === 'fsm' || _list(r.turns).length || r.greeting) {
        const turns = _list(r.turns).map(t => {
            const o = _obj(t);
            const keys = _list(o.keys).map(k => `<span class="dkey">${esc(_text(k, 40))}</span>`).join('');
            return `${_bubble('user', o.message)}${_bubble('draft', o.reply)}<div class="dturn-state"><span class="dchip dchip-state">state ${esc(_text(o.state, 60))}</span>${keys ? `<span class="dturn-keys">saved ${keys}</span>` : ''}</div>`;
        }).join('');
        const visited = _list(r.states);
        const path = visited.length ? `<div class="dpath" aria-label="States visited">${visited.map(s => `<span class="dchip dchip-state">${esc(_text(s, 60))}</span>`).join('<span class="dpath-sep" aria-hidden="true">&rarr;</span>')}</div>` : '';
        const ended = r.final_state ? `<p class="dfinal">${r.terminal ? 'Ended' : 'Stopped'} in <strong>${esc(_text(r.final_state, 60))}</strong>${r.terminal ? ' (a terminal state)' : ''}.</p>` : '';
        body = `${r.greeting ? _bubble('draft', r.greeting) : ''}${turns}${path ? `<h4 class="dsection">States visited</h4>${path}` : ''}${ended}${_kvTable(r.data, 'dkv-data') ? `<h4 class="dsection">Data collected</h4>${_kvTable(r.data, 'dkv-data')}` : ''}`;
    } else {
        const out = _kvTable(r.outputs, 'dkv-out');
        body = `${out ? `<h4 class="dsection">Outputs</h4>${out}` : ''}${r.answer ? `<h4 class="dsection">Answer</h4><div class="danswer">${esc(_text(r.answer, 4000))}</div>` : ''}`;
        if (!out && !r.answer) body = '<p class="ws-hint">The run produced no output.</p>';
    }
    const fix = status !== 'ok' && canFix
        ? `<div class="dtry-actions"><button class="btn btn-sm btn-primary" type="button" data-action="design" data-design="fix-run" data-fk="fix-run">${ICON.wand}<span>Fix what failed</span></button></div>` : '';
    return `${head}${why}<div class="drun-body">${body}</div>${fix}`;
}

/** The markup of a /try auto report: the summary code computed, then every script as its own transcript. */
function _autoReportHtml(r, status, tone, canFix) {
    const head = `<div class="drun-head"><span class="dstatus dstatus-${tone}">${esc(_text(status, 20))}</span><span class="dchip">auto</span>${r.seconds != null ? `<span class="dchip">${esc(_num(r.seconds).toFixed(1))} s</span>` : ''}${r.model ? `<span class="dchip dchip-model">${esc(_text(r.model, 80))}</span>` : ''}</div>`;
    const summary = r.summary ? `<p class="dauto-summary">${esc(_text(r.summary, 900))}</p>` : '';
    const unreached = _list(r.unreached).slice(0, 24);
    const never = unreached.length ? `<div class="dpath dauto-never" aria-label="States no script reached"><span class="dauto-never-label">Never reached</span>${unreached.map(x => `<span class="dchip dchip-state">${esc(_text(x, 60))}</span>`).join('')}</div>` : '';
    const scripts = _list(r.scripts).slice(0, AUTO_MAX).map(x => {
        const o = _obj(x);
        const kind = _pick(o.kind, AUTO_KINDS, 'normal').replace('_', ' ');
        return `<section class="dscript"><h4 class="dsection dscript-head">Script ${esc(_num(o.number))}<span class="dchip">${esc(kind)}</span></h4>${runReportHtml(o.report, false)}</section>`;
    }).join('');
    const fix = status !== 'ok' && canFix
        ? `<div class="dtry-actions"><button class="btn btn-sm btn-primary" type="button" data-action="design" data-design="fix-run" data-fk="fix-run">${ICON.wand}<span>Fix what failed</span></button></div>` : '';
    return `${head}${summary}${never}<div class="dauto-scripts">${scripts}</div>${fix}`;
}

function _renderTry() {
    _renderTryComposer();
    const run = _design?.run;
    _paint('design-try-report', run && typeof run === 'object'
        ? `<h3 class="dsection">Result</h3>${runReportHtml(run, _design.editable !== false && !_busy)}`
        : '<div class="ws-empty ws-empty-compact"><h3>No try yet</h3><p>Run the draft to see how it behaves before you save it.</p></div>');
}

// Versions

/** What the session name field shows: what was typed, else the kept name, else the loaded one. */
function _sessionField(d) {
    if (_sessName !== null) return _sessName;
    return typeof d.session_name === 'string' && d.session_name ? d.session_name : (typeof d.loaded_name === 'string' ? d.loaded_name : '');
}

function _renderVersions() {
    const d = _design;
    const versions = _list(d.versions).map(v => _obj(v));
    const canEdit = !_busy;   // history moves call no model: they stay on a draft the builder cannot write (D-013)
    const bar = `<div class="dver-bar"><button class="btn btn-sm" type="button" data-action="design" data-design="cmd" data-cmd="undo" data-fk="v-undo"${canEdit && d.can_undo ? '' : ' disabled'}>${ICON.undo}<span>Undo</span></button>
        <button class="btn btn-sm" type="button" data-action="design" data-design="cmd" data-cmd="redo" data-fk="v-redo"${canEdit && d.can_redo ? '' : ' disabled'}>${ICON.redo}<span>Redo</span></button>
        <span class="dver-save dsess"><input type="text" class="dsess-name" data-sess="name" data-fk="sess-name" value="${esc(_sessionField(d))}" maxlength="64" placeholder="Session name" aria-label="Name to keep this design session under" autocomplete="off">
        <button class="btn btn-sm" type="button" data-action="design" data-design="cmd" data-cmd="save_session" data-fk="v-save"${_busy ? ' disabled' : ''} title="Keep this design session in the library so it can be resumed later; every change is written to it from then on">${ICON.save}<span>${d.session_name ? 'Keep as' : 'Save session'}</span></button></span></div>${d.session_name ? `<p class="ws-hint">Kept as <strong>${esc(_text(d.session_name, 64))}</strong>: every change is written to the library's design folder. Save to library still writes the artifact.</p>` : ''}`;
    if (!versions.length) {
        _paint('design-versions', `${bar}<div class="ws-empty"><h3>No versions yet</h3><p>Every accepted build, change, fix and undo becomes a version you can return to.</p></div>`);
        return;
    }
    const items = [...versions].reverse().map(v => {
        const n = _num(v.number);
        const src = _pick(v.source, SOURCES, 'build');
        const warn = _num(v.warning_count);
        const valid = v.is_valid ? '<span class="ddot ddot-ok" role="img" aria-label="valid"></span>' : '<span class="ddot ddot-bad" role="img" aria-label="not valid"></span>';
        return `<li class="dver${v.current ? ' dver-current' : ''}"><button class="dver-btn" type="button" data-action="design" data-design="goto" data-number="${n}" data-fk="goto-${n}"${v.current ? ' aria-current="step"' : ''}${canEdit ? '' : ' disabled'}>
            <span class="dver-node" aria-hidden="true"></span>
            <span class="dver-main"><span class="dver-top"><strong>v${n}</strong><span class="dbadge dbadge-src-${src}">${esc(src)}</span>${valid}${warn ? `<span class="dwarn-n" title="${warn} warning${warn === 1 ? '' : 's'}">${ICON.warning}${warn}</span>` : ''}${v.current ? '<span class="dbadge dbadge-current">current</span>' : ''}</span>
            ${v.change ? `<span class="dver-change">${esc(_text(v.change, 220))}</span>` : ''}</span></button></li>`;
    }).join('');
    _paint('design-versions', `${bar}<ol class="dtimeline" aria-label="Versions, newest first">${items}</ol>`);
}

// Chat side: command chips, suggestion cards, the input hint

function _chipBtn(cmd, label, icon, disabled, title) {
    return `<button class="dchipbtn" type="button" data-action="design" data-design="cmd" data-cmd="${cmd}" data-fk="chip-${cmd}"${disabled ? ' disabled' : ''} title="${esc(title)}">${icon}<span>${label}</span></button>`;
}

function _renderChips() {
    if (!_design) return;
    const d = _design, ro = d.editable === false;
    const off = _busy || !_host?.sessionId?.() || !_list(d.versions).length;
    _paint('builder-chips',
        _chipBtn('show', 'Show', ICON.eye, off, 'Print the draft')
        + _chipBtn('diff', 'Diff', ICON.diff, off, 'What changed since the previous version')
        + _chipBtn('check', 'Check', ICON.check, off, 'Run the checks')
        + _chipBtn('undo', 'Undo', ICON.undo, off || !d.can_undo, 'Go back one version')
        + _chipBtn('redo', 'Redo', ICON.redo, off || !d.can_redo, 'Go forward one version')
        + _chipBtn('suggest_more', 'More ideas', ICON.wand, off || ro, ro ? 'Read-only artifact' : 'Ask the model for ideas of its own (its opinion, one model call)')
        + _chipBtn('try', 'Try', ICON.play, off, 'Open the Try tab')
        + _chipBtn('ask', 'Ask', ICON.ask, off, 'Ask a question about the draft'));
    // The other panes hold buttons that follow the busy flag too.
    _renderChecks();
    _renderVersions();
    _renderTryComposer();
    _renderDiff();
    if (_design.run) _renderTry();
}

/**
 * Take the groups of the chat that match `selector` out of use: marked old, and their buttons DISABLED with
 * `aria-disabled`, so the keyboard and assistive technology cannot reach them either (the style alone,
 * `pointer-events: none`, left Tab and Enter working: review W-4).
 */
function _retire(selector) {
    $('builder-chat')?.querySelectorAll?.(selector).forEach(n => {
        n.classList.add('is-old');
        n.querySelectorAll?.('button').forEach(b => { b.disabled = true; b.setAttribute('aria-disabled', 'true'); });
    });
}

/** A card or button drawn for another version than the current one never acts: `Fix 1` of an old card would fix suggestion 1 of the NEW version. */
function _isStale(ds) {
    if (ds?.version === undefined) return false;
    const cur = _currentVersion();
    return !cur || _num(ds.version) !== _num(cur.number);
}

/** Draw the suggestion cards of the current version into the chat, once per version (builder.js calls it after the reply bubble). */
export function showSuggestions() {
    if (!isActive()) return;
    const d = _design;
    const cur = _currentVersion();
    const list = _list(d.suggestions).map(s => _obj(s));
    const key = cur ? `${_num(cur.number)}:${list.map(s => `${s.code}@${s.where}`).join(',')}` : null;
    if (!cur || !list.length || key === _suggestKey) return;
    _suggestKey = key;
    const chat = $('builder-chat');
    if (!chat) return;
    _retire('.chat-suggest');
    const canFix = d.editable !== false;
    const ver = _num(cur.number);
    const cards = list.slice(0, 6).map(s => {
        const sev = _pick(s.severity, SEVERITIES, 'info');
        return `<div class="dsug dsug-${sev}"><span class="dfinding-icon">${ICON[sev]}</span><div class="dsug-body"><div class="dsug-title">${esc(_text(s.title || s.code, 120))}</div>${s.detail ? `<div class="dsug-detail">${esc(_text(s.detail, 240))}</div>` : ''}${s.where ? `<span class="dwhere">${esc(_text(s.where, 60))}</span>` : ''}</div>${canFix ? `<button class="btn btn-sm" type="button" data-action="design" data-design="fix" data-number="${esc(_num(s.number))}" data-version="${ver}">Fix</button>` : ''}</div>`;
    }).join('');
    const all = canFix && list.length > 1 ? `<button class="btn btn-sm btn-primary" type="button" data-action="design" data-design="fix-all" data-version="${ver}">Fix all</button>` : '';
    chat.insertAdjacentHTML('beforeend', `<div class="chat-suggest" role="group" aria-label="Suggestions for version ${esc(_num(cur.number))}"><div class="chat-suggest-head"><span>${ICON.wand} Suggestions for v${esc(_num(cur.number))}</span>${all}</div>${cards}</div>`);
    chat.scrollTo?.({ top: chat.scrollHeight, behavior: 'smooth' });
}

function _syncInput() {
    const input = $('builder-message-input');
    if (input && !input.disabled) input.placeholder = placeholder(input.placeholder);
    const hint = $('builder-hint');
    if (hint) {
        hint.textContent = isReadOnly()
            ? 'Read-only: /show  /diff  /check  /try  /ask  /undo  /redo, or Edit JSON. Changes written by the builder are off.'
            : '/show  /diff  /check  /undo  /redo  /fix N|all  /suggest more  /apply N  /try a | b  /ask question  /save NAME  /save-session NAME';
    }
}

// --- Requests ---------------------------------------------------------------------------------------

/** The builder.js request began: show the progress line and poll the server for the stage. */
export function onRequestStart(token) {
    _busy = true;
    if (!_mounted) return;
    _renderChips();
    _began = Date.now();
    _progress = { stage: '', detail: '' };
    _paintProgress();
    _show('builder-progress', true);
    const gen = ++_progressGen;
    clearInterval(_pollTimer); clearInterval(_clockTimer);
    if (!_pollOff) _pollTimer = setInterval(() => _poll(gen, token), PROGRESS_POLL_MS);
    if (!_pollOff) setTimeout(() => _poll(gen, token), FIRST_POLL_MS);  // the stage word shows within a quarter second, not after a full interval
    _clockTimer = setInterval(_paintProgress, 1000);
}

/** The request ended (reply, error or cancel): stop the poll, hide the line. */
export function onRequestEnd() {
    _busy = false;
    _stopProgress();
    if (_mounted && _design) _renderChips();
}

function _stopProgress() {
    _progressGen++;
    clearInterval(_pollTimer); clearInterval(_clockTimer);
    _pollTimer = _clockTimer = null;
    _pollInFlight = false;
    delete _sig['builder-progress-live'];
    _show('builder-progress', false);
}

async function _poll(gen, token) {
    const sid = _host?.sessionId?.();
    if (!sid || _pollInFlight || gen !== _progressGen) return;
    _pollInFlight = true;
    try {
        const r = await fetchJson(`/api/builder/progress/${encodeURIComponent(sid)}`);
        if (gen !== _progressGen || token !== _host.sessionToken()) return;
        const p = _obj(r?.progress);
        if (p.stage || p.detail) {
            _progress = { stage: typeof p.stage === 'string' ? p.stage : '', detail: typeof p.detail === 'string' ? p.detail : '' };
            _paintProgress();
        }
    } catch (e) {
        if (e?.status === 404) { _pollOff = true; clearInterval(_pollTimer); }  // an older server, or the session is gone: the elapsed timer is all there is
    } finally {
        if (gen === _progressGen) _pollInFlight = false;
    }
}

/**
 * The progress line. The words (stage, detail) sit in the one live region and are written only when they change,
 * so a screen reader hears each stage once; the seconds are outside it (`aria-hidden`) and tick every second (review N-3).
 */
function _paintProgress() {
    const live = $('builder-progress-live'), time = $('builder-progress-time');
    if (!live || !time) return;
    const stage = STAGES[_progress?.stage] || 'Working';
    const detail = _progress?.detail ? `<span class="dprog-detail">${esc(_text(_progress.detail, 120))}</span>` : '';
    const words = `<span class="dprog-stage">${esc(stage)}</span>${detail}`;
    if (_sig['builder-progress-live'] !== words) { live.innerHTML = words; _sig['builder-progress-live'] = words; }
    time.textContent = `${Math.max(0, Math.round((Date.now() - _began) / 1000))} s`;
}

/** Parse a typed `/command`; `{error}` for a line that cannot be one. */
export function parseCommand(text) {
    const m = /^\/([\w-]+!?)\s*([\s\S]*)$/.exec(text.trim());
    if (!m) return { error: 'A command starts with / and a name. Type /help to list them.' };
    const name = m[1].toLowerCase(), rest = m[2].trim();
    const ints = rest.split(/[\s,]+/).filter(Boolean).map(Number);
    switch (name) {
        case 'help': return { help: true };
        case 'show': case 'check': case 'undo': case 'redo': return { command: name, args: {} };
        case 'save': case 'save!': {
            // the CLI's /save [NAME] and /save! [NAME]: the same command as Save to library (D-051); /save-session keeps the session itself
            const args = rest ? { name: rest.slice(0, 200) } : {};
            if (name === 'save!') args.allow_invalid = true;
            return { command: 'save', args };
        }
        case 'save-session': return { command: 'save_session', args: rest ? { name: rest.slice(0, 200) } : {} };
        case 'diff':
            if (!rest) return { command: 'diff', args: {} };
            if (ints.length === 2 && ints.every(n => Number.isInteger(n) && n > 0)) return { command: 'diff', args: { a: ints[0], b: ints[1] } };
            return { error: 'Use /diff, or /diff 1 3 to compare two versions.' };
        case 'goto':
            return ints.length === 1 && Number.isInteger(ints[0]) && ints[0] > 0 ? { command: 'goto', args: { number: ints[0] } } : { error: 'Use /goto N with a version number.' };
        case 'fix':
            if (rest.toLowerCase() === 'all') return { command: 'fix', args: { all: true } };
            if (rest.toLowerCase() === 'run') return { command: 'fix', args: { run: true } };
            if (ints.length && ints.every(n => Number.isInteger(n) && n > 0)) return { command: 'fix', args: { numbers: ints } };
            return { error: 'Use /fix 2, /fix 1 3 or /fix all.' };
        case 'try': {
            const auto = /^auto(?:\s+(\S+))?$/i.exec(rest);
            if (auto) {
                if (auto[1] === undefined) return { command: 'try', args: { auto: true } };
                const n = /^\d+$/.test(auto[1]) ? Number(auto[1]) : 0;
                return n >= 1 && n <= AUTO_MAX ? { command: 'try', args: { auto: true, count: n } } : { error: `Use /try auto or /try auto N with N from 1 to ${AUTO_MAX}.` };
            }
            const messages = rest.split('|').map(s => s.trim()).filter(Boolean);
            return { command: 'try', args: messages.length ? { messages } : {} };
        }
        case 'suggest':
            if (rest.toLowerCase() === 'more') return { command: 'suggest_more', args: {} };
            return rest ? { error: 'Use /suggest more.' } : { command: 'check', args: {} };
        case 'apply':
            return ints.length === 1 && Number.isInteger(ints[0]) && ints[0] > 0 ? { command: 'apply_idea', args: { number: ints[0] } } : { error: 'Use /apply N with an idea number.' };
        case 'ask':
            return rest ? { command: 'ask', args: { question: rest.slice(0, 2000) } } : { error: 'Use /ask followed by your question.' };
        default:
            return { error: `Unknown command /${name}. Type /help to list them.` };
    }
}

const NO_DRAFT = 'There is no draft yet: finish the build first. Describe what you want, then say build it.';

/** A typed /command before the first build is answered here, as the CLI does: never sent to the model as a requirement (review N-1). */
function _beforeBuild(text) {
    if (!_known || !text.startsWith('/')) return false;
    const p = parseCommand(text);
    _host.appendBubble('user', text);
    if (p.help) _host.appendBubble('assistant', HELP);
    else if (p.error) _host.appendBubble('error', p.error);
    else _host.appendBubble('error', NO_DRAFT);
    return true;
}

/**
 * builder.js calls this before it sends the typed text as a change request. Returns true when the text was
 * taken here (a command, or a change refused because the artifact is read-only).
 */
export function interceptInput(text) {
    if (!isActive()) return _beforeBuild(text);
    if (text.startsWith('/')) {
        const p = parseCommand(text);
        if (p.help) { _host.appendBubble('user', text); _host.appendBubble('assistant', HELP); return true; }
        if (p.error) { _host.appendBubble('user', text); _host.appendBubble('error', p.error); return true; }
        runCommand(p.command, p.args, { echo: text });
        return true;
    }
    if (isReadOnly()) {
        _host.appendBubble('user', text);
        _host.appendBubble('error', 'This artifact is read-only here, so a change request would be refused. Edit the JSON by hand, or use /show, /diff, /check, /try, /ask or /undo.');
        return true;
    }
    return false;
}

/**
 * POST one design command under the session's one request slot. Resolves to the reply, or null when the
 * request was refused, failed or belongs to an abandoned session. `opts.echo` is the user bubble text.
 */
export async function runCommand(command, args = {}, opts = {}) {
    if (!isActive()) return null;
    const sid = _host.sessionId();
    if (!sid) { _host.appendBubble('error', 'There is no open session. Start a new build.'); return null; }
    if (MODEL_COMMANDS.includes(command) && isReadOnly()) {
        _host.appendBubble('error', 'This artifact is read-only here: the builder cannot write a change to it. Edit the JSON by hand or go back with /undo.');
        return null;
    }
    if (_host.isBusy()) { showToast('A request is still running. Wait for it to finish.', 'error'); return null; }
    _retire('.chat-anyway');   // a new action supersedes an old "Save anyway"
    if (command === 'diff') _autoDiffed = _list(_design?.versions).find(v => v && v.current)?.number ?? -1;   // a diff the user asked for is never repeated by the Diff tab
    if (opts.echo) _host.appendBubble('user', opts.echo);
    const req = _host.begin(opts.verb || VERBS[command] || 'Working');
    if (!req) return null;
    let data;
    try {
        data = await postJson('/api/builder/command', { session_id: sid, command, args }, { signal: req.signal });
    } catch (e) {
        if (req.token !== _host.sessionToken()) return null;   // abandoned: the host already cleaned up
        _host.finish();
        _host.appendBubble('error', e?.message || 'The command failed');
        return null;
    }
    if (req.token !== _host.sessionToken()) return null;
    _host.finish();
    _host.afterReply(data);
    if (command === 'save') _afterSave(data, args);
    const goTo = { show: 'draft', diff: 'diff', check: 'checks', try: 'try', suggest_more: 'checks' }[command];
    if (goTo && isActive()) _setTab(goTo);
    return data;
}

/** The Edit JSON apply of builder.js: the hand edit becomes a new version on the server (never only on the page). */
export function canAdopt() {
    return isActive() && !!_host?.sessionId?.();
}

export async function adoptEdit(doc) {
    const data = await runCommand('adopt', { document: doc }, { echo: 'Edited the JSON by hand' });
    // DECISION plan-2026-11-30T235344-030aea07/D-050
    // A refused edit is a 200 whose reply_kind is `refused` (another kind, not an object, too large): the editor
    // STAYS open with the user's text and the reason is shown beside it. Close it only when the server took the
    // edit. Do NOT close it for any 200, and do NOT model the refusal as an HTTP error in the probe (review W-2).
    if (data && data.reply_kind === 'refused') _host.showReason(_text(data.reply, 400));
    else if (data) _host.closeEditor();
    return data;
}

// --- Save to the library through the session (D-051) --------------------------------------------------------------

const ANYWAY_NOTE = 'A draft that does not even load cannot be saved whatever this button says: the library still refuses it.';

/** A design session with a draft saves through its `save` command, not through POST /api/library. */
export function canSave() {
    return isActive() && _list(_design.versions).length > 0 && !!_host?.sessionId?.();
}

/** The panel also stands for an FSM with check errors in a design session (its Save is refused with the reason and a "Save anyway"). */
export function canSaveInvalid(kind) {
    return canSave() && kind === 'fsm';
}

function _anywayHtml(name) {
    const ver = _num(_currentVersion()?.number);
    return `<span class="dsave-anyway"><span class="dsave-anyway-note">${esc(ANYWAY_NOTE)}</span><button class="btn btn-sm" type="button" data-action="design" data-design="save-anyway" data-name="${esc(name || '')}" data-version="${ver}">Save anyway</button></span>`;
}

/** Paint the answer of the `save` command in the Save panel, and ask "Save anyway" in the chat when only the check errors refused it. */
function _afterSave(data, args) {
    const refused = data.reply_kind === 'refused';
    const anyway = refused && data.reason === 'invalid';
    const box = $('builder-save-status');
    if (box) {
        box.innerHTML = `<span class="${refused ? 'error-message' : 'status-msg status-success'} dsave-text">${esc(_text(data.reply, 900))}</span>${anyway ? _anywayHtml(args?.name) : ''}`;
    }
    if (anyway) {
        const chat = $('builder-chat');
        chat?.insertAdjacentHTML?.('beforeend', `<div class="chat-anyway" role="group" aria-label="Save the draft anyway">${_anywayHtml(args?.name)}</div>`);
        chat?.scrollTo?.({ top: chat.scrollHeight, behavior: 'smooth' });
    }
}

/**
 * Save the current draft under `name` (or the name the session knows) with the `save` command. Resolves to the
 * reply, or null when nothing was sent or the answer belongs to an abandoned session.
 */
export async function saveDraft(name, allowInvalid = false) {
    const args = {};
    if (name) args.name = name;
    if (allowInvalid) args.allow_invalid = true;
    const token = _host?.sessionToken?.();
    showStatus('builder-save-status', 'Saving...', 'info');
    const data = await runCommand('save', args, { echo: `/save${allowInvalid ? '!' : ''}${name ? ` ${name}` : ''}` });
    if (token !== _host?.sessionToken?.()) return null;
    if (!data) showError('builder-save-status', 'Not saved: the request did not complete (the chat says why).');
    return data;
}

// --- Actions (one data-action="design" in app.js, the rest by data-design) -----------------------------

function _fix(args, echo) {
    runCommand('fix', args, { echo });
}

/** Click handler for every `data-design` control. */
export function onAction(el) {
    const ds = el?.dataset || {};
    if (el?.disabled === true || el?.getAttribute?.('aria-disabled') === 'true') return;   // an old card (W-4)
    if (['fix', 'fix-all', 'save-anyway'].includes(ds.design) && _isStale(ds)) {
        showToast('That button belongs to an older version of the draft: nothing was sent.', 'error');
        return;
    }
    switch (ds.design) {
        case 'tab': _setTab(ds.tab); break;
        case 'dismiss-banner': _bannerShown = typeof _design?.banner === 'string' ? _design.banner.trim() : ''; _renderHeader(); break;
        case 'cmd': _onChip(ds.cmd); break;
        case 'goto': runCommand('goto', { number: _num(ds.number) }, { echo: `/goto ${_num(ds.number)}` }); break;
        case 'fix': _fix({ numbers: [_num(ds.number)] }, `/fix ${_num(ds.number)}`); break;
        case 'fix-all': _fix({ all: true }, '/fix all'); break;
        case 'save-anyway': saveDraft(ds.name || null, true); break;
        case 'apply-idea': runCommand('apply_idea', { number: _num(ds.number) }, { echo: `/apply ${_num(ds.number)}` }); break;
        case 'fix-run': _fix({ run: true }, 'Fix what failed in the try'); break;
        case 'diff-run': runCommand('diff', { a: _diffSel.a, b: _diffSel.b }, { echo: `/diff ${_diffSel.a} ${_diffSel.b}` }); break;
        case 'try-add': _tryAdd(); break;
        case 'try-remove': _tryRemove(_num(ds.i)); break;
        case 'try-run': _tryRun(); break;
        case 'try-auto': _tryAuto(); break;
        case 'open-toggle': _toggleOpen(); break;
        case 'open-saved': _host.startSession({ library_name: ds.name, kind: ds.kind }); _toggleOpen(false); break;
        case 'resume': _host.startSession({ resume_name: ds.name }); _toggleOpen(false); break;
        default: break;
    }
}

function _onChip(cmd) {
    if (cmd === 'try') { _setTab('try', false); $('design-try-composer')?.querySelector?.('input')?.focus?.(); return; }
    if (cmd === 'ask') {
        const input = $('builder-message-input');
        if (input) { input.value = '/ask '; input.focus(); }
        return;
    }
    if (cmd === 'save_session') {
        const name = _sessionField(_design || {}).trim();
        runCommand(cmd, name ? { name } : {}, { echo: name ? `/save-session ${name}` : '/save-session' });
        return;
    }
    runCommand(cmd, {}, { echo: { suggest_more: '/suggest more' }[cmd] || `/${cmd}` });
}

function _tryAdd() {
    if (_tryKind() === 'fsm') { if (_tryMessages.length < MAX_TRY_ROWS) _tryMessages.push(''); }
    else if (_tryInputs.length < MAX_TRY_ROWS) _tryInputs.push({ k: '', v: '' });
    _renderTryComposer();
}

function _tryRemove(i) {
    if (_tryKind() === 'fsm') { if (_tryMessages.length > 1) _tryMessages.splice(i, 1); }
    else if (_tryInputs.length > 1) _tryInputs.splice(i, 1);
    _renderTryComposer();
}

function _tryAuto() {
    if (_tryKind() !== 'fsm') { _host.appendBubble('error', 'Simulated users are for an FSM: a workflow or an agent has no user to simulate.'); return; }
    const count = _autoCount;
    runCommand('try', { auto: true, count }, { echo: `/try auto ${count}`, verb: `Writing ${count} user script${count === 1 ? '' : 's'} and playing them (${count + 1} model sessions)` });
}

function _tryRun() {
    if (_tryKind() === 'fsm') {
        const messages = _tryMessages.map(m => m.trim()).filter(Boolean);
        if (!messages.length) { _host.appendBubble('error', 'Type at least one message to try.'); _setTab('try'); return; }
        runCommand('try', { messages }, { echo: `/try ${messages.join(' | ')}` });
        return;
    }
    const inputs = {};
    for (const r of _tryInputs) if (r.k.trim()) inputs[r.k.trim()] = r.v;
    if (!Object.keys(inputs).length) { _host.appendBubble('error', 'Give at least one input (a name and a value) to try.'); _setTab('try'); return; }
    runCommand('try', { inputs }, { echo: `/try ${Object.keys(inputs).join(', ')}` });
}

/** Typing in a try row or a version selector updates the model (the DOM is never read back). */
export function onInput(e) {
    const ds = e?.target?.dataset;
    if (!ds) return;
    const i = _num(ds.i);
    if (ds.sess === 'name') { _sessName = String(e.target.value ?? ''); return; }
    if (ds.try === 'msg') _tryMessages[i] = String(e.target.value ?? '');
    else if (ds.try === 'k' && _tryInputs[i]) _tryInputs[i].k = String(e.target.value ?? '');
    else if (ds.try === 'v' && _tryInputs[i]) _tryInputs[i].v = String(e.target.value ?? '');
}

export function onChange(e) {
    const ds = e?.target?.dataset;
    if (ds?.try === 'count') { const n = _num(e.target.value); if (Number.isInteger(n) && n >= 1 && n <= AUTO_MAX) { _autoCount = n; _renderTryComposer(); } return; }
    if (ds?.diffSel === 'a' || ds?.diffSel === 'b') _diffSel[ds.diffSel] = _num(e.target.value);
}

/** Enter in a try row runs the try. */
export function onTryKey(e) {
    if (e?.key !== 'Enter' || e.shiftKey || e.target?.dataset?.try === undefined) return false;
    e.preventDefault?.();
    _tryRun();
    return true;
}

/** Arrow keys, Home and End move between the tabs (the tablist pattern: one tab stop, arrows inside). */
export function onTabKeydown(e) {
    const tab = e?.target?.closest?.('[role="tab"]');
    if (!tab) return;
    const cur = TABS.indexOf(tab.dataset?.tab);
    if (cur < 0) return;
    let next = cur;
    if (e.key === 'ArrowRight') next = (cur + 1) % TABS.length;
    else if (e.key === 'ArrowLeft') next = (cur + TABS.length - 1) % TABS.length;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = TABS.length - 1;
    else return;
    e.preventDefault?.();
    _setTab(TABS[next], true);
}

if (typeof document !== 'undefined' && document.addEventListener) {
    document.addEventListener('keydown', e => { onTabKeydown(e); onTryKey(e); });
    document.addEventListener('input', onInput);
    document.addEventListener('change', onChange);
}

// --- Open saved and Resume ---------------------------------------------------------------------------------

function _toggleOpen(force) {
    const panel = $('builder-open-panel');
    if (!panel) return;
    const open = force ?? panel.getAttribute('hidden') !== null;
    _show('builder-open-panel', open);
    $('builder-open-btn')?.setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) loadStartLists();
}

function _openRow(r) {
    const kind = _pick(r.kind, KINDS, 'fsm');
    const ro = r.editable === false;
    return `<li class="dopen-row"><div class="dopen-main"><span class="dopen-name">${esc(_text(r.name, 80))}</span><span class="dchip dchip-kind dchip-kind-${kind}">${esc(kind === 'fsm' ? 'FSM' : kind)}</span>${r.valid === false ? '<span class="dbadge dbadge-bad">invalid</span>' : ''}${ro ? `<span class="dbadge dbadge-type" title="${esc(_text(r.editable_reason, 200))}">read-only</span>` : ''}</div>
        <button class="btn btn-sm" type="button" data-action="design" data-design="open-saved" data-name="${esc(r.name)}" data-kind="${kind}">Open</button></li>`;
}

/** `2026-12-01T11:06:30Z` as `2026-12-01 11:06 UTC`; any other text is shown as it is (cut). */
function _when(v) {
    const m = /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}):\d{2}Z$/.exec(String(v ?? ''));
    return m ? `${m[1]} ${m[2]} UTC` : _text(v, 40);
}

/** Fill the Open saved and Resume lists (a stale answer paints nothing; a server without either route shows neither). */
export async function loadStartLists() {
    const gen = ++_listGen;
    let lib = { configured: false, fsms: [], executables: [] }, sessions = null;
    try { lib = await listLibrary(); } catch { /* the lists stay empty */ }
    try {
        const r = await fetchJson('/api/builder/sessions');
        sessions = _list(r?.sessions).filter(s => s && typeof s.name === 'string');
    } catch { sessions = null; }
    if (gen !== _listGen) return;
    // an executable row names the DOCUMENT kind: a `workflow` is one, every other (`pattern`) is an agent preset
    const rows = [...lib.fsms.map(r => ({ ...r, kind: 'fsm' })), ...lib.executables.map(r => ({ ...r, kind: r.kind === 'workflow' ? 'workflow' : 'agent' }))];
    _show('builder-open-btn', lib.configured || sessions !== null);
    const saved = rows.length
        ? `<h4 class="dsection">Saved in the library</h4><ul class="dopen-list">${rows.map(_openRow).join('')}</ul>`
        : `<p class="ws-hint">${lib.configured ? 'The library is empty.' : 'No library is attached: start the monitor with --library DIR.'}</p>`;
    const resume = sessions && sessions.length
        ? `<h4 class="dsection">Resume a design session</h4><ul class="dopen-list">${sessions.map(s => `<li class="dopen-row"><div class="dopen-main"><span class="dopen-name">${esc(_text(s.name, 80))}</span><span class="dchip dchip-kind dchip-kind-${_pick(s.kind, KINDS, 'fsm')}">${esc(_pick(s.kind, KINDS, 'fsm'))}</span><span class="dopen-meta">${esc(_num(s.versions))} versions</span>${s.saved_at ? `<span class="dopen-meta">${esc(_when(s.saved_at))}</span>` : ''}</div><button class="btn btn-sm" type="button" data-action="design" data-design="resume" data-name="${esc(s.name)}">Resume</button></li>`).join('')}</ul>` : '';
    _paint('builder-open-body', resume + saved);   // a kept session is recent work: it comes first, above a long library list
}
