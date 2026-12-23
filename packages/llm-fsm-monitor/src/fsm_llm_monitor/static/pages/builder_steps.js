// FSM-LLM Monitor - Builder, Steps mode (plan 6790f902): a form of step cards that the server compiles into one
// library FSM of `call` states. No model is needed to build or save. Every control is a `data-action="steps"` with a
// `data-steps` name (app.js routes it to onAction), every value reaches the page through esc() or `.value`, and the
// replies of Save, Open and the catalog carry a token, so an old reply paints nothing.

import { fetchJson, postJson, listLibrary } from '../services/api.js';
import { $, esc, fillSelect, findingsHtml, showStatus } from '../utils/dom.js';
import * as run from './builder_steps_run.js';

// The server's PIPELINE_MAX_CARDS: it refuses more, this only says so before the request.
const MAX_CARDS = 20;
const FLAGGED_NOTE = 'needs approval: not available in the monitor';
const CHAT_HINT = 'To read or change it, open it in Chat (Open saved...).';
// The agent groups of the catalog route, in the order the select shows them; an agent the monitor no longer offers goes last.
const GROUPS = ['With tools', 'Decompose and reason', 'Reasoning', 'Other'];
const MISSING_GROUP = 'Not offered by this monitor';

let _cards = [];        // [{id, agent, task, tools: [name]}], what the form showed when it was last read
let _catalog = null;    // the catalog route's answer: {agents, tools, tools_available}
let _dirty = false;     // the form changed since the last Save or Open
let _pending = null;    // 'save' or 'open' while its request is in flight
let _gate = 0;          // bumped by every Save and Open: a reply of an older one paints nothing
let _catGate = 0;       // the same for the catalog load
let _listGate = 0;      // and for the library list of Open

export const isDirty = () => _dirty;
const _name = () => ($('steps-name')?.value || '').trim();
run.setHost({ name: _name, dirty: () => _dirty, busy: () => _pending !== null });
const _agent = id => (_catalog?.agents || []).find(a => a.id === id);

/** The tool rows of card `c`: the operator's tools in catalog order, then any name the card holds that the monitor no longer offers. */
function _toolRows(c) {
    const offered = (_catalog?.tools || []).map(t => ({ name: t.name, desc: t.description || '', flagged: t.flagged === true, known: true }));
    const gone = (c.tools || []).filter(n => !offered.some(t => t.name === n)).map(name => ({ name, desc: '', flagged: false, known: false }));
    return [...offered, ...gone];
}

/** Read the form back into `_cards`. A card that is not painted keeps what it held; a flagged tool is never read as chosen. */
function _sync() {
    _cards = _cards.map((c, i) => {
        const idEl = $(`steps-id-${i}`);
        if (!idEl) return c;
        const agent = $(`steps-agent-${i}`)?.value || c.agent;
        const tools = _agent(agent)?.takes_tools === true
            ? _toolRows(c).filter((r, j) => !r.flagged && $(`steps-tool-${i}-${j}`)?.checked === true).map(r => r.name)
            : [];
        return { id: idEl.value.trim(), agent, task: $(`steps-task-${i}`)?.value ?? c.task, tools };
    });
}

/** The body of POST /api/pipeline: exactly the cards on the page, in order. */
function _collect() {
    _sync();
    return {
        name: ($('steps-name')?.value || '').trim(),
        description: ($('steps-description')?.value || '').trim(),
        cards: _cards.map(c => ({ id: c.id, agent: c.agent, task: c.task, tools: c.tools })),
    };
}

function _toolsHtml(c, i) {
    if (!_catalog?.tools_available) return '<div class="form-hint">No operator tools: start the monitor with --tools DIR to give a step tools.</div>';
    const rows = _toolRows(c);
    if (!rows.length) return '<div class="form-hint">The --tools folder offers no tool.</div>';
    return rows.map((r, j) => `<label class="steps-tool"><input type="checkbox" id="steps-tool-${i}-${j}"${r.flagged ? ' disabled' : ''}> `
        + `<span class="steps-tool-name">${esc(r.name)}</span>`
        + (r.desc ? ` <span class="form-hint">${esc(r.desc)}</span>` : '')
        + (r.flagged ? ` <span class="form-hint steps-flagged">${esc(FLAGGED_NOTE)}</span>` : '')
        + (r.known ? '' : ' <span class="form-hint steps-flagged">not offered by this monitor</span>')
        + '</label>').join('');
}

function _cardHtml(c, i, n) {
    const agent = _agent(c.agent);
    const label = `Step ${i + 1}`;
    return `<div class="steps-card">
        <div class="steps-card-head">
            <span class="badge badge-ended">${i + 1}</span>
            <input type="text" id="steps-id-${i}" class="steps-id" maxlength="64" autocomplete="off" spellcheck="false" placeholder="step id" aria-label="${label} id">
            <select id="steps-agent-${i}" class="steps-agent" aria-label="${label} agent"></select>
            <span class="steps-move">
                <button class="btn btn-sm" type="button" data-action="steps" data-steps="up" data-i="${i}"${i === 0 ? ' disabled' : ''} aria-label="Move ${label} up">Up</button>
                <button class="btn btn-sm" type="button" data-action="steps" data-steps="down" data-i="${i}"${i === n - 1 ? ' disabled' : ''} aria-label="Move ${label} down">Down</button>
                <button class="btn btn-sm" type="button" data-action="steps" data-steps="remove" data-i="${i}" aria-label="Remove ${label}">Remove</button>
            </span>
        </div>
        <div class="form-hint">${esc(agent?.description || '')}</div>
        <textarea id="steps-task-${i}" class="form-textarea" rows="3" maxlength="2000" placeholder="What this step should do. It also gets the request and the answer of every earlier step." aria-label="${label} task"></textarea>
        <div class="steps-tools"${agent?.takes_tools ? '' : ' hidden'} role="group" aria-label="${label} tools">${agent?.takes_tools ? _toolsHtml(c, i) : ''}</div>
    </div>`;
}

/** The select groups: the catalog's agents by group, then the card's own agent when the monitor no longer offers it. */
function _agentGroups(c) {
    const agents = _catalog?.agents || [];
    const groups = GROUPS.map(label => ({ label, rows: agents.filter(a => a.group === label).map(a => ({ id: a.id, name: a.label || a.id })) }));
    const other = agents.filter(a => !GROUPS.includes(a.group)).map(a => ({ id: a.id, name: a.label || a.id }));
    if (other.length) groups.push({ label: 'Other', rows: other });
    if (c.agent && !_agent(c.agent)) groups.push({ label: MISSING_GROUP, rows: [{ id: c.agent, name: c.agent }] });
    return groups;
}

function _render() {
    const box = $('steps-cards');
    if (!box) return;
    if (!_catalog) { box.innerHTML = ''; return; }
    box.innerHTML = _cards.length
        ? _cards.map((c, i) => _cardHtml(c, i, _cards.length)).join('')
        : '<div class="empty-state">No steps yet. Add one.</div>';
    _cards.forEach((c, i) => {
        $(`steps-id-${i}`).value = c.id;
        $(`steps-task-${i}`).value = c.task;
        const select = $(`steps-agent-${i}`);
        fillSelect(select, _agentGroups(c), 'No agents offered', c.agent);
        if (c.agent) select.value = c.agent;   // the card's own agent, whatever the select held before
        _toolRows(c).forEach((r, j) => { const tick = $(`steps-tool-${i}-${j}`); if (tick) tick.checked = !r.flagged && c.tools.includes(r.name); });
    });
    _syncAgents();
}

/** A card whose select fell back to the first option (a new card) takes that agent. */
function _syncAgents() {
    _cards = _cards.map((c, i) => ({ ...c, agent: $(`steps-agent-${i}`)?.value || c.agent }));
}

function _newCard() {
    let n = _cards.length + 1;
    while (_cards.some(c => c.id === `step${n}`)) n++;
    return { id: `step${n}`, agent: (_catalog?.agents || [])[0]?.id || '', task: '', tools: [] };
}

function _busyUi() {
    const save = $('steps-save-btn');
    if (save) save.disabled = _pending !== null;
    run.refresh();
}

function _warnings(list) {
    const box = $('steps-warnings');
    if (box) box.innerHTML = findingsHtml('Warnings', Array.isArray(list) ? list : []);
}

/** Entering Steps mode: load the catalog (a 404 is a monitor with no library) and start the form with one card. */
export async function onShow() {
    const token = ++_catGate;
    const note = $('steps-unavailable');
    try {
        const catalog = await fetchJson('/api/pipeline/catalog');
        if (token !== _catGate) return;
        _sync();
        _catalog = catalog;
        if (!_cards.length) _cards = [_newCard()];
        if (note) { note.hidden = true; note.textContent = ''; }
        _render();
        run.resume();
    } catch (e) {
        if (token !== _catGate) return;
        _catalog = null;
        _render();
        if (note) {
            note.hidden = false;
            note.textContent = e.status === 404 ? 'Steps needs a library: start the monitor with --library DIR.' : `Could not read the agent list: ${e.message}`;
        }
    }
}

async function _save() {
    if (_pending !== null || !_catalog) return;
    const body = _collect();
    if (!body.name) { showStatus('steps-status', 'Give the pipeline a name.', 'error'); return; }
    if (!body.cards.length) { showStatus('steps-status', 'Add at least one step.', 'error'); return; }
    const token = ++_gate;
    _pending = 'save';
    _busyUi();
    showStatus('steps-status', 'Saving...', 'info');
    try {
        const reply = await postJson('/api/pipeline', body);
        if (token !== _gate) return;
        _dirty = false;
        if (typeof reply?.name === 'string') $('steps-name').value = reply.name;
        showStatus('steps-status', `Saved ${reply?.name ?? body.name}`, 'success');
        _warnings(reply?.warnings);
        run.attachStored(_name());
    } catch (e) {
        if (token !== _gate) return;
        showStatus('steps-status', e.message, 'error');   // the 400 or 409 text names the step and the name
    } finally {
        if (token === _gate) { _pending = null; _busyUi(); }
    }
}

async function _open(name) {
    if (!name) return;
    const token = ++_gate;
    _pending = 'open';
    _busyUi();
    showStatus('steps-status', `Opening ${name}...`, 'info');
    try {
        const reply = await fetchJson(`/api/pipeline/${encodeURIComponent(name)}`);
        if (token !== _gate) return;
        _cards = (Array.isArray(reply?.cards) ? reply.cards : []).map(c => ({
            id: String(c?.id ?? ''), agent: String(c?.agent ?? ''), task: String(c?.task ?? ''),
            tools: Array.isArray(c?.tools) ? c.tools.filter(t => typeof t === 'string') : [],
        }));
        $('steps-name').value = reply?.name ?? name;
        $('steps-description').value = reply?.description ?? '';
        _dirty = false;
        _warnings([]);
        _toggleOpen(false);
        _render();
        showStatus('steps-status', `Opened ${reply?.name ?? name}`, 'success');
        run.attachStored(_name());
    } catch (e) {
        if (token !== _gate) return;
        // a 400 is an FSM the Steps compiler did not write: the text says why, the hint says where to read it
        showStatus('steps-status', e.status === 400 ? `${e.message} ${CHAT_HINT}` : e.message, 'error');
    } finally {
        if (token === _gate) { _pending = null; _busyUi(); }
    }
}

/** Show or hide the list of saved FSMs, read from GET /api/library. */
async function _toggleOpen(show) {
    const panel = $('steps-open');
    if (!panel) return;
    const want = show ?? panel.hidden === true;
    panel.hidden = !want;
    if (!want) { _listGate++; return; }
    const token = ++_listGate;
    panel.innerHTML = '<div class="form-hint">Loading...</div>';
    try {
        const lib = await listLibrary();
        if (token !== _listGate) return;
        if (!lib.configured) panel.innerHTML = '<div class="form-hint">Saving to a library is off: start the monitor with --library DIR.</div>';
        else if (!lib.fsms.length) panel.innerHTML = '<div class="form-hint">No saved FSMs yet.</div>';
        else panel.innerHTML = lib.fsms.map(r => `<button class="btn btn-sm" type="button" data-action="steps" data-steps="open" data-name="${esc(r.name)}">${esc(r.name)}</button>`).join(' ');
    } catch (e) {
        if (token !== _listGate) return;
        panel.innerHTML = `<div class="form-hint">${esc(e.message)}</div>`;
    }
}

function _edit(change) {
    _sync();
    change();
    _dirty = true;
    _render();
    run.refresh();
}

function _move(i, by) {
    const j = i + by;
    if (!Number.isInteger(i) || i < 0 || j < 0 || i >= _cards.length || j >= _cards.length) return;
    _edit(() => { [_cards[i], _cards[j]] = [_cards[j], _cards[i]]; });
}

/** One click on a Steps control (`data-steps` names it). */
export function onAction(el) {
    const ds = el?.dataset || {};
    if (el?.disabled === true) return;
    const i = Number(ds.i);
    switch (ds.steps) {
        case 'add':
            if (_cards.length >= MAX_CARDS) { showStatus('steps-status', `A pipeline holds at most ${MAX_CARDS} steps.`, 'error'); break; }
            if (_catalog) _edit(() => { _cards.push(_newCard()); });
            break;
        case 'up': _move(i, -1); break;
        case 'down': _move(i, 1); break;
        case 'remove': if (Number.isInteger(i) && i >= 0 && i < _cards.length) _edit(() => { _cards.splice(i, 1); }); break;
        case 'save': _save(); break;
        case 'open-toggle': _toggleOpen(); break;
        case 'open': _open(ds.name); break;
        case 'run': run.start(); break;
        case 'cancel': run.cancel(); break;
        default: break;
    }
}

/** Typing in the form: it differs from what was saved. */
export function onInput(el) {
    if (String(el?.id).startsWith('steps-run-')) return;   // the Run panel's own fields are not the pipeline
    _dirty = true;
    run.refresh();
}

export const onPageShow = run.onPageShow;

/** A card's agent changed: repaint it, since the tool choice appears only for an agent that takes tools. */
export function onChange(el) {
    _edit(() => {});
    $(el.id)?.focus?.();
}
