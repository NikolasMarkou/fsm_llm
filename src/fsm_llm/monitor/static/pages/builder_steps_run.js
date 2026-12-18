// FSM-LLM Monitor - Builder, Steps mode, Run panel (plan 6790f902): start a saved pipeline in the background, poll its
// status with a token (an older run's reply paints nothing), Cancel, and reattach after a reload or a page change (the
// last run id per pipeline lives in sessionStorage). The form's name and unsaved state come from builder_steps.js
// through setHost, since a run reads the SAVED pipeline.

import { fetchJson, postJson } from '../services/api.js';
import { $, asArray, asObject, esc, intVal, numVal, setHtmlIfChanged, showStatus, statusBadge } from '../utils/dom.js';
import { state } from '../services/state.js';

const POLL_MS = 2000;                       // the run status is read this often while the run runs
const RUN_KEY = 'fsmMonitorPipelineRun:';   // + the pipeline name: its last run id, kept in this tab

let _host = { name: () => '', dirty: () => false, busy: () => false };
let _run = null;        // {id, name}: the run on show
let _runStatus = null;  // its last status reply
let _runGate = 0;       // bumped by every attach: a status reply of an older run paints nothing
let _runTimer = null;   // the next poll (a timeout chain: one request at a time)
let _starting = false;  // a Run request is in flight
let _cancelSent = false;

/** `host`: {name(): the pipeline name in the form, dirty(): the form differs from the saved pipeline, busy(): a Save or Open is in flight}. */
export function setHost(host) {
    _host = host;
}

const _name = () => _host.name();
const _stored = name => { try { return sessionStorage.getItem(RUN_KEY + name); } catch { return null; } };
const _store = (name, id) => { try { if (id) sessionStorage.setItem(RUN_KEY + name, id); else sessionStorage.removeItem(RUN_KEY + name); } catch { /* storage off: no reattach */ } };
const _running = () => _runStatus?.status === 'running';

/** Run waits for a saved form (the run reads the SAVED pipeline) and for the run before it; Cancel asks once. */
export function refresh() {
    const run = $('steps-run-btn'), cancel = $('steps-cancel-btn'), hint = $('steps-run-hint');
    if (run) run.disabled = _starting || _running() || _host.dirty() || _host.busy() || !_name();
    if (cancel) cancel.disabled = !_run || !_running() || _cancelSent;
    if (hint) hint.textContent = _host.dirty() ? 'Save first: a run uses the saved pipeline, not the form.' : (_name() ? '' : 'Save or open a pipeline to run it.');
}

function _paintRun() {
    const box = $('steps-run-view');
    if (!box) return;
    const r = asObject(_runStatus);
    if (!_run || !_runStatus) { setHtmlIfChanged(box, _run ? '<div class="form-hint">Reading the run...</div>' : ''); refresh(); return; }
    const open = new Set([...(box.querySelectorAll?.('details[open]') || [])].map(d => d.dataset?.step));   // an answer being read stays open
    const rows = asArray(r.steps).map((raw, i) => {
        const s = asObject(raw);
        const answer = s.answer ? `<details data-step="${i}"${open.has(String(i)) ? ' open' : ''}><summary>answer</summary><pre class="steps-answer">${esc(s.answer)}</pre></details>` : '';
        return `<tr><td>${i + 1}</td><td>${esc(s.id)}</td><td>${statusBadge(s.status)}</td><td>${esc(s.reason)}</td><td>${answer}</td></tr>`;
    }).join('');
    setHtmlIfChanged(box, `<div class="steps-run-head">${esc(_run.name)} ${statusBadge(r.status)}${r.budget ? ` <span class="form-hint">${esc(`${r.budget} budget spent`)}</span>` : ''}</div>`
        + `<table class="steps-run-table"><thead><tr><th>#</th><th>Step</th><th>Status</th><th>Reason</th><th>Answer</th></tr></thead><tbody>${rows}</tbody></table>`
        + (r.error ? `<div class="form-hint steps-flagged">${esc(r.error)}</div>` : '')
        + (r.answer ? `<div class="panel-title">Answer</div><pre class="steps-answer">${esc(r.answer)}</pre>` : ''));
    refresh();
}

/** Put the run `id` of pipeline `name` on show and read it now; a falsy id clears the view. */
function attach(name, id) {
    const gate = ++_runGate;
    clearTimeout(_runTimer);
    _runTimer = null;
    _run = id ? { id, name } : null;
    _runStatus = null;
    _cancelSent = false;
    showStatus('steps-run-status', '', 'info');
    _paintRun();
    if (id) _poll(gate);
}

async function _poll(gate) {
    if (gate !== _runGate || !_run) return;
    const { id, name } = _run;
    try {
        const reply = await fetchJson(`/api/pipeline/run/${encodeURIComponent(id)}`);
        if (gate !== _runGate) return;
        _runStatus = reply;
        _paintRun();
        if (!_running()) { showStatus('steps-run-status', '', 'info'); return; }   // over: no more polling
    } catch (e) {
        if (gate !== _runGate) return;
        if (e.status === 404) {   // the monitor forgot it (a restart, an eviction): nothing to reattach to
            _store(name, null);
            _run = null;
            _runStatus = null;
            _paintRun();
            showStatus('steps-run-status', 'That run is gone: the monitor no longer holds it.', 'error');
            return;
        }
        showStatus('steps-run-status', `Could not read the run: ${e.message}`, 'error');
    }
    clearTimeout(_runTimer);
    _runTimer = setTimeout(() => {
        _runTimer = null;
        // Off the Builder page or in Chat mode the poll stops; coming back calls _resume
        if (gate === _runGate && state.currentPage === 'builder' && $('builder-steps')?.hidden === false) _poll(gate);
    }, POLL_MS);
}

/** Back on the Builder page or in Steps mode: poll the run on show again, or the last run of the pipeline named in the form. */
export function resume() {
    const id = _run?.id ?? _stored(_name());
    if (id && _runTimer === null) attach(_run?.name ?? _name(), id);   // a live timer keeps polling by itself
    refresh();
}

export async function start() {
    const name = _name(), request = ($('steps-run-request')?.value || '').trim();
    if (_starting || _host.dirty() || _host.busy() || !name) return;
    if (!request) { showStatus('steps-run-status', 'Type the request the pipeline should work on.', 'error'); return; }
    const body = { name, request };
    const model = ($('steps-run-model')?.value || '').trim();
    if (model) body.model = model;   // blank: the server's LLM_MODEL
    const seconds = numVal('steps-run-seconds', null), tokens = intVal('steps-run-tokens', null);
    if (seconds !== null) body.seconds = seconds;
    if (tokens !== null) body.max_tokens = tokens;
    const gate = ++_runGate;
    _starting = true;
    refresh();
    showStatus('steps-run-status', 'Starting...', 'info');
    try {
        const reply = await postJson('/api/pipeline/run', body);
        if (typeof reply?.instance_id === 'string') _store(name, reply.instance_id);   // kept even when another Open took the view meanwhile
        if (gate === _runGate && typeof reply?.instance_id === 'string') attach(name, reply.instance_id);
    } catch (e) {
        if (gate === _runGate) showStatus('steps-run-status', e.message, 'error');   // 400 names the target or the model; 429 the limit
    } finally {
        _starting = false;
        refresh();
    }
}

export async function cancel() {
    if (!_run || !_running() || _cancelSent) return;
    const { id } = _run, gate = _runGate;
    _cancelSent = true;   // one POST per run; a failed one may be tried again
    refresh();
    try {
        const reply = await fetchJson(`/api/pipeline/run/${encodeURIComponent(id)}/cancel`, { method: 'POST' });
        if (gate !== _runGate) return;
        showStatus('steps-run-status', reply?.cancelled ? 'Cancel asked: the run stops before its next step; a model or tool call in flight is not interrupted.' : 'Nothing to cancel: the run is over.', 'info');
    } catch (e) {
        if (gate !== _runGate) return;
        _cancelSent = false;
        refresh();
        showStatus('steps-run-status', e.message, 'error');
    }
}

/** The Run panel for the pipeline `name` just saved or opened: show its last run, when this tab has one. */
export const attachStored = name => attach(name, _stored(name));

/** The Builder page was shown again: pick the poll of a run on show back up (when Steps mode is the one on screen). */
export function onPageShow() {
    if ($('builder-steps')?.hidden === false) resume();
}
