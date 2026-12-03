// FSM-LLM Monitor: Knowledge page (OKF bundles and Agent Skills folders), the shared controller.
// One record per tab ('okf', 'skills'): the open group (a bundle or a skill folder) and the open document. The two
// formats are adapters (pages/knowledge_views.js); this module owns the requests, the panes and the editor:
//   list pane    #knowledge-<tab>-list     the bundles or the skills (Create below it: #knowledge-<tab>-new)
//   browse area  #knowledge-<tab>-browse   below the list: the concepts of a bundle, the files of a skill
//   detail pane  #knowledge-<tab>-detail   a bundle overview, or a document (its view beside its stored text)
//   editor       #knowledge-<tab>-editor   the stored text, exactly as read; editable when the document is
//   check pane   #knowledge-<tab>-check    the issues and the diff of the last validate; #knowledge-<tab>-status the save
// Every pane has its own request token: a reply that is not the latest for its pane is dropped, success and
// failure alike. Opening a group moves the browse and the detail tokens, opening a document the detail token,
// a search the browse token only (an open document stays), a validate the check token (moved by every paint, edit
// and save).
// No Overwrite control anywhere (D-004): a save carries the digest the document opened with, a 409 keeps the text.

import { fetchJson, postJson } from '../services/api.js';
import { $, esc, openDialog, closeDialog } from '../utils/dom.js';
import { ADAPTERS, issuesHtml, diffHtml } from './knowledge_views.js';

const TABS = ['okf', 'skills'];
const _record = () => ({ list: 0, browse: 0, detail: 0, check: 0, timer: null, saving: false, creating: false, deleting: false, group: null, overview: null, doc: null });
const _state = { okf: _record(), skills: _record() };

const VALIDATE_DELAY_MS = 400;
const MIXED_REASON = 'mixed line endings cannot round-trip through a browser text box';
const CONFLICT = 'The file changed on disk since you opened it. Your text is still here. Reload to see the stored file (your edit is discarded), or copy your text first.';

const _id = (tab, part) => `knowledge-${tab}-${part}`;
const _failure = (what, e) => `<span class="error-message">${esc(`${what}: ${e?.message || e}`)}</span>`;
const _tabOf = name => (name === 'skills' ? 'skills' : 'okf');
const _note = text => `<div class="text-small-dim">${esc(text)}</div>`;

// DECISION plan-2026-12-03T061049-f6945fe6/D-023: a browser <textarea> turns every CR LF and lone CR of `.value` into
// LF, so the page keeps the stored text and its line-end style and puts the CR LF back on validate and save. Do NOT
// send `textarea.value` as is (a CR LF file would be saved as LF), do NOT compare the raw value with the stored text
// for the dirty mark (a CR LF file would open dirty), and do NOT let a mixed-ending file be edited here: a text box
// cannot hold it, so any save would change lines the user never touched.
const _lf = text => String(text ?? '').replace(/\r\n?/g, '\n');
const _eol = text => (!text.includes('\r') ? 'lf' : /\r(?!\n)|(?<!\r)\n/.test(text) ? 'mixed' : 'crlf');
const _outgoing = (doc, value) => (doc.eol === 'crlf' ? _lf(value).replace(/\n/g, '\r\n') : _lf(value));

/** The tab on screen: Skills when its tab content is the active one, else OKF. */
export function activeTab() {
    return $('knowledge-tab-skills')?.classList.contains('active') ? 'skills' : 'okf';
}

/** The document open in `tab` (`{ref, label, text, digest, editable, reason, viewHtml, eol}`), or null. */
export function openDocument(tab) {
    return _state[_tabOf(tab)].doc;
}

/** True when the editable document of `tab` (of either tab when none is given) holds text it was not opened with. */
export function isDirty(tab = null) {
    if (tab == null) return TABS.some(t => isDirty(t));
    const doc = _state[_tabOf(tab)].doc, editor = $(_id(tab, 'editor'));
    return !!(doc?.editable && editor) && _lf(editor.value) !== _lf(doc.text);
}

/** Fill the list pane of `tab` (the active one by default): rows, the not-configured line, or one failure line. */
export async function loadKnowledge(tab = activeTab()) {
    const a = ADAPTERS[tab], s = _state[tab], box = $(_id(tab, 'list'));
    if (!a || !box) return;
    const mine = ++s.list;
    let html;
    try {
        html = a.listHtml(await a.list());
    } catch (e) {
        html = _failure('The list failed to load', e);
    }
    if (mine === s.list) box.innerHTML = html;
}

/** The line-end style of a document read from the server; a mixed one is view only here (D-023). */
function _prepare(doc) {
    doc.eol = _eol(doc.text);
    if (doc.editable && doc.eol === 'mixed') Object.assign(doc, { editable: false, reason: MIXED_REASON });
    return doc;
}

function _paintDetail(tab, html, doc) {
    const s = _state[tab], pane = $(_id(tab, 'detail'));
    s.doc = doc ? _prepare(doc) : null;
    s.check++;   // a validate of the document painted before must not paint into this one
    clearTimeout(s.timer);
    if (!pane) return;
    pane.innerHTML = doc ? _docHtml(tab, doc) : html;
    // The text box gets the stored text as a value, never through markup, so it is the reply byte for byte.
    if (doc) { const editor = $(_id(tab, 'editor')); if (editor) editor.value = doc.text; }
}

/** The head of a document (name, mode, Save, Delete, the name input of a new one), redrawn alone after a create. */
function _headHtml(tab, doc) {
    const a = ADAPTERS[tab];
    const back = tab === 'okf' && _state.okf.overview != null
        ? '<button class="btn btn-sm" data-action="knowledge" data-k="overview">Bundle overview</button>' : '';
    const mode = doc.editable ? '' : `<span class="dbadge">view only</span>${doc.reason ? `<span class="text-small-dim">${esc(doc.reason)}</span>` : ''}`;
    const act = k => `data-action="knowledge" data-k="${k}" data-tab="${tab}"`;
    const tools = doc.editable
        ? `<span id="${_id(tab, 'dirty')}" class="dbadge knowledge-dirty" hidden>edited</span>`
            + `<button id="${_id(tab, 'save')}" class="btn btn-sm btn-primary" ${act('save')} title="Save (Ctrl+S)">Save</button>`
            + (doc.isNew || !a.deletable(doc) ? '' : `<button id="${_id(tab, 'delete')}" class="btn btn-sm btn-danger" ${act('delete')}>Delete</button>`)
        : '';
    const ref = doc.isNew
        ? `<input type="text" id="${_id(tab, 'ref')}" class="knowledge-ref" placeholder="${esc(a.newDoc.refLabel)}" aria-label="${esc(a.newDoc.refLabel)}" spellcheck="false" autocomplete="off">` : '';
    return `<div class="knowledge-doc-head"><span class="knowledge-doc-name">${esc(doc.label)}</span>${mode}${tools}${back}</div>${ref}`;
}

function _docHtml(tab, doc) {
    return `<div id="${_id(tab, 'head')}">${_headHtml(tab, doc)}</div>`
        + `<div id="${_id(tab, 'status')}" class="knowledge-status" role="status"></div>`
        + `<div class="knowledge-doc-body"><section id="${_id(tab, 'view')}" class="knowledge-view">${doc.viewHtml}</section>`
        + `<section class="knowledge-raw"><label class="knowledge-label" for="${_id(tab, 'editor')}">Stored text</label>`
        + `<textarea id="${_id(tab, 'editor')}" class="knowledge-editor"${doc.editable ? '' : ' readonly'} spellcheck="false" autocomplete="off"></textarea>`
        + `<div id="${_id(tab, 'check')}" class="knowledge-check" aria-live="polite"></div></section></div>`;
}

const _newButton = tab => `<button class="btn btn-sm" data-action="knowledge" data-k="new-doc" data-tab="${tab}">${esc(ADAPTERS[tab].newDoc.label)}</button>`;

/**
 * Open the group `name` of `tab` (a bundle overview, a skill folder). With no `filter` it is a first open: the
 * browse area and the detail pane are painted. With a `filter` (OKF type and search) only the browse area is.
 */
export async function openGroup(tab, name, filter = null) {
    const a = ADAPTERS[tab], s = _state[tab];
    if (!a || typeof name !== 'string' || !name) return;
    const first = filter == null;
    const browse = ++s.browse;
    const detail = first ? ++s.detail : s.detail;
    if (first) { s.group = name; s.overview = null; }
    try {
        const reply = await fetchJson(a.groupUrl(name, filter));
        const view = a.groupView(reply, name);
        if (browse === s.browse) {
            const box = $(_id(tab, 'browse'));
            if (box) box.innerHTML = _newButton(tab) + view.browse;
            a.afterGroup?.(reply, first);
        }
        if (first && detail === s.detail) {
            s.overview = view.detail;
            _paintDetail(tab, view.detail, view.doc);
        }
    } catch (e) {
        if (browse === s.browse) { const box = $(_id(tab, 'browse')); if (box) box.innerHTML = first ? '' : _failure('The search failed', e); }
        if (first && detail === s.detail) _paintDetail(tab, _failure(`${name} failed to open`, e), null);
    }
}

/** Open one document of `tab` (`ref`: {bundle, id} for OKF, {folder, path} for Skills) into the detail pane. */
export async function openDoc(tab, ref) {
    const a = ADAPTERS[tab], s = _state[tab];
    if (!a || !ref) return;
    const mine = ++s.detail;
    try {
        const reply = await fetchJson(a.docUrl(ref));
        if (mine === s.detail) _paintDetail(tab, '', a.toDoc(reply, ref));
    } catch (e) {
        if (mine === s.detail) _paintDetail(tab, _failure('The document failed to open', e), null);
    }
}

/** Show the overview of the open bundle again (kept from its open; no request). */
function _showOverview() {
    const s = _state.okf;
    if (s.overview == null) return;
    s.detail++;   // a document still loading must not paint over the overview
    _paintDetail('okf', s.overview, null);
}

/** A new document of the open group: the template in the editor, a ref input in the header, saved as a create. */
function _newDoc(tab) {
    const a = ADAPTERS[tab], s = _state[tab];
    if (!s.group) return;
    s.detail++;
    const ref = { [a.groupKey]: s.group, [a.refKey]: '' };
    _paintDetail(tab, '', {
        ref, label: `${s.group} / ${a.newDoc.label.toLowerCase()}`, text: a.newDoc.template, digest: null, editable: true, reason: null, isNew: true,
        viewHtml: _note(`${a.newDoc.label}: name it above, write it in the text box and save. Nothing is written until you save.`),
    });
}

/** Search the open bundle by the type filter and the search text (the browse area only). */
export function search() {
    const s = _state.okf;
    if (!s.group) return Promise.resolve();
    return openGroup('okf', s.group, { type: $('knowledge-okf-type')?.value || '', q: ($('knowledge-okf-q')?.value || '').trim() });
}

const _refreshBrowse = tab => (tab === 'okf' ? search() : openGroup('skills', _state.skills.group, {}));

/** The ref a write of the open document uses: its own, or for a new one the name typed in its ref input (null if empty). */
function _ref(tab, doc) {
    if (!doc.isNew) return doc.ref;
    const key = ADAPTERS[tab].refKey, value = ($(_id(tab, 'ref'))?.value || '').trim();
    return value ? { ...doc.ref, [key]: value } : null;
}

const _status = (tab, html) => { const box = $(_id(tab, 'status')); if (box) box.innerHTML = html; };
const _line = (text, bad = true) => `<span class="${bad ? 'error-message' : 'text-small-dim'}">${esc(text)}</span>`;

// --- The editor: the dirty mark, the debounced validate, save, reload, delete ---

/** The `input` delegation of app.js: an edit of the text box or of a new document's name marks it and validates later. */
export function onInput(el) {
    const m = /^knowledge-(okf|skills)-(editor|ref)$/.exec(el?.id || '');
    if (!m) return;
    const tab = m[1], s = _state[tab], mark = $(_id(tab, 'dirty'));
    if (mark) mark.hidden = !isDirty(tab);
    _later(tab);
}

/** Validate after a pause; the check token moves now, so a reply for older text never paints (review B3). */
function _later(tab) {
    const s = _state[tab];
    s.check++;
    clearTimeout(s.timer);
    s.timer = setTimeout(() => validate(tab), VALIDATE_DELAY_MS);
}

/** Send the text of the open document to the validate route; only the latest reply for that document paints. */
export async function validate(tab) {
    const a = ADAPTERS[tab], s = _state[tab], doc = s.doc, editor = $(_id(tab, 'editor'));
    if (!a || !doc?.editable || !editor || s.saving) return;   // a save in flight checks again when it ends
    const ref = _ref(tab, doc), mine = ++s.check, box = () => (mine === s.check ? $(_id(tab, 'check')) : null);
    if (!ref) { const b = box(); if (b) b.innerHTML = ''; return; }
    try {
        const v = await postJson(a.validateUrl(ref), a.validateBody(ref, _outgoing(doc, editor.value)));
        const b = box();
        if (!b) return;
        const taken = doc.isNew && v.exists ? _note('A document with this name exists already; saving would be refused.') : '';
        const moved = !doc.isNew && v.exists && doc.digest && v.stored_digest !== doc.digest
            ? _note('The stored file changed on disk since you opened it; saving would be refused.') : '';
        b.innerHTML = taken + moved + _note(v.valid ? 'No errors: this text can be saved.' : 'This text has errors: saving would be refused.')
            + issuesHtml(v.issues, v.issues_truncated) + diffHtml(v);
    } catch (e) {
        const b = box(); if (b) b.innerHTML = _failure('The check failed', e);
    }
}

/**
 * Save the open document of `tab` with the digest it opened with (null creates); one save at a time per tab, and
 * nothing is sent for a document with no edits. The box stays editable during the save: what was sent is kept,
 * so text typed meanwhile stays an edit against the new digest.
 */
export async function save(tab = activeTab()) {
    const a = ADAPTERS[tab], s = _state[tab], doc = s.doc, editor = $(_id(tab, 'editor'));
    if (!a || !doc?.editable || !editor || s.saving || _confirm) return;
    if (!doc.isNew && !isDirty(tab)) { _status(tab, _line('No changes to save.', false)); return; }
    const ref = _ref(tab, doc);
    if (!ref) { _status(tab, _line(`Name the document first (${a.newDoc.refLabel.toLowerCase()}).`)); return; }
    const mine = s.detail, button = $(_id(tab, 'save')), sent = _lf(editor.value);
    s.saving = true;
    s.check++;   // a validate in flight or due would compare against the digest this save replaces
    clearTimeout(s.timer);
    if (button) button.disabled = true;
    _status(tab, _line('Saving...', false));
    try {
        const reply = await postJson(a.saveUrl(ref), a.saveBody(ref, _outgoing(doc, sent), doc.digest));
        if (mine !== s.detail) return;
        const next = a.toDoc(reply, ref);
        if (typeof reply?.saved_digest === 'string') next.digest = reply.saved_digest;
        _adopt(tab, doc, next);
        _status(tab, _line(_lf(editor.value) === sent ? 'Saved.' : 'Saved. Edits made during the save are not saved yet.', false));
        if (doc.isNew) _refreshBrowse(tab);
    } catch (e) {
        if (mine !== s.detail) return;
        const issues = Array.isArray(e.body?.issues) ? e.body.issues : null;
        if (e.status === 409 && !doc.isNew) _status(tab, `${_line(CONFLICT)} <button class="btn btn-sm" data-action="knowledge" data-k="reload" data-tab="${tab}">Reload</button>`);
        else if (e.status === 413) _status(tab, _line('Not saved: the text is too large to send (the request is over 1 MiB).'));
        else _status(tab, _line(`Not saved: ${e.message || e}`));
        if (e.status === 400 && issues) { s.check++; const b = $(_id(tab, 'check')); if (b) b.innerHTML = issuesHtml(issues); }
    } finally {
        s.saving = false;
        if (mine === s.detail) {
            const b = $(_id(tab, 'save'));
            if (b) b.disabled = false;
            if (_lf(editor.value) !== sent) _later(tab);   // typed during the save: check that text now
        }
    }
}

// The text box is left alone after a 200: rebuilding it lost the focus, the caret, the selection and the scroll,
// and the next digit typed changed the page (review B2). Only the record, the view, the mark and, for a created
// document, the head change. A reply that is not editable any more is drawn whole.
function _adopt(tab, doc, next) {
    if (!_prepare(next).editable) { _paintDetail(tab, '', next); return; }
    const s = _state[tab], set = (part, html) => { const box = $(_id(tab, part)); if (box) box.innerHTML = html; };
    s.doc = next;
    if (doc.isNew) set('head', _headHtml(tab, next));
    set('view', next.viewHtml);
    set('check', '');
    const mark = $(_id(tab, 'dirty'));
    if (mark) mark.hidden = !isDirty(tab);
}

/** Delete the open document after a confirm, with its digest; it closes and the group opens again. One at a time. */
async function _delete(tab) {
    const a = ADAPTERS[tab], s = _state[tab], doc = s.doc;
    if (!doc?.digest || doc.isNew || !a.deletable(doc) || s.deleting) return;
    s.deleting = true;
    const button = $(_id(tab, 'delete'));
    if (button) button.disabled = true;
    try {
        if (!(await _ask(`Delete ${doc.label}? The file is removed from disk.`, 'Delete')) || s.doc !== doc) return;
        const mine = ++s.detail;
        try {
            await fetchJson(a.deleteUrl(doc.ref, doc.digest), { method: 'DELETE' });
            if (s.doc === doc) _paintDetail(tab, _note(`${doc.label} was deleted.`), null);   // never left open to edit
            if (mine === s.detail) await openGroup(tab, s.group);
        } catch (e) {
            if (mine !== s.detail) return;
            _status(tab, e.status === 409
                ? `${_line(CONFLICT)} <button class="btn btn-sm" data-action="knowledge" data-k="reload" data-tab="${tab}">Reload</button>`
                : _line(`Not deleted: ${e.message || e}`));
        }
    } finally {
        s.deleting = false;
        if (button) button.disabled = false;
    }
}

/** Create a bundle or a skill folder from the name in `#knowledge-<tab>-new`, then list and open it. */
export async function createGroup(tab) {
    const a = ADAPTERS[tab], s = _state[tab], input = $(_id(tab, 'new')), name = (input?.value || '').trim(), status = $(_id(tab, 'create-status'));
    const say = text => { if (status) status.innerHTML = text ? _line(text) : ''; };
    if (!a || s?.creating) return;   // one create at a time: a repeat would report the made folder as existing
    if (!name) { say('Type a name first.'); return; }
    const button = $(_id(tab, 'create'));
    s.creating = true;
    if (button) button.disabled = true;
    try {
        await postJson(a.createUrl, a.createBody(name));
        say('');
        if (input) input.value = '';
        await loadKnowledge(tab);
        await afterLeave(() => openGroup(tab, name), null, [tab]);
    } catch (e) {
        say(`Not created: ${e.message || e}`);
    } finally {
        s.creating = false;
        if (button) button.disabled = false;
    }
}

// --- The confirm modal (#knowledge-confirm) and the leave guard ---

let _confirm = null;   // the resolve of the open confirm, or null

/** Ask in the confirm modal; resolves true for the OK button, false for Cancel, Escape or the backdrop. */
function _ask(message, okText) {
    answerConfirm(false);
    const box = $('knowledge-confirm'), msg = $('knowledge-confirm-msg'), ok = $('knowledge-confirm-ok');
    if (msg) msg.textContent = message;
    if (ok) ok.textContent = okText;
    return new Promise(resolve => { _confirm = resolve; openDialog(box, 'flex', $('knowledge-confirm-cancel')); });
}

/** Close the confirm modal with an answer (app.js: Escape and the backdrop answer false). */
export function answerConfirm(yes) {
    const resolve = _confirm;
    if (!resolve) return;
    _confirm = null;
    closeDialog($('knowledge-confirm'));
    resolve(yes === true);
}

export const confirmOpen = () => _confirm !== null;

/**
 * The leave guard: run `go` now when no document of `tabs` is dirty, else ask first. A yes discards the edits
 * (the stored text back in the box) and runs `go`; a no runs `stay` (app.js restores the hash) and leaves all as is.
 */
export function afterLeave(go, stay = null, tabs = TABS) {
    const dirty = tabs.filter(t => isDirty(t));
    if (!dirty.length) return go();
    return _ask('You have unsaved edits. Leave and discard them?', 'Discard edits').then(yes => {
        if (!yes) return stay?.();
        dirty.forEach(t => _paintDetail(t, '', _state[t].doc));
        return go();
    });
}

/** The `data-action="knowledge"` buttons, routed by `data-k`; the promise of the request it starts, if any. */
export function onAction(el) {
    const ds = el?.dataset || {}, tab = _tabOf(ds.tab), done = Promise.resolve();
    const guarded = (t, go) => Promise.resolve(afterLeave(go, null, [t]));
    switch (ds.k) {
        case 'refresh': return loadKnowledge(tab);
        case 'open-bundle': return guarded('okf', () => openGroup('okf', ds.name));
        case 'open-skill': return guarded('skills', () => openGroup('skills', ds.name));
        case 'open-concept': return ds.bundle && ds.id ? guarded('okf', () => openDoc('okf', { bundle: ds.bundle, id: ds.id })) : done;
        case 'open-file': return ds.folder && ds.path ? guarded('skills', () => openDoc('skills', { folder: ds.folder, path: ds.path })) : done;
        case 'overview': return guarded('okf', _showOverview);
        case 'search': return search();
        case 'new-doc': return guarded(tab, () => _newDoc(tab));
        case 'save': return save(tab);
        case 'reload': { const doc = _state[tab].doc; return doc && !doc.isNew ? openDoc(tab, doc.ref) : done; }
        case 'delete': return _delete(tab);
        case 'create-group': return createGroup(tab);
        case 'confirm-ok': answerConfirm(true); return done;
        case 'confirm-cancel': answerConfirm(false); return done;
        default: return done;
    }
}
