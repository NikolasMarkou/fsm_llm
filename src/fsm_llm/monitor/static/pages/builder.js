// FSM-LLM Monitor — Builder Page (Meta-Agent)

import { fetchJson, postJson, loadAgentTypes, toolsRequired, listLibrary, saveToLibrary } from '../services/api.js';
import { $, esc, findingsHtml, intVal, jsonViewHtml, numVal, showError, showStatus, showToast, copyToClipboard, launchedNotStartedText, isObject, asObject, asArray } from '../utils/dom.js';
import { highlightJsonIn, renderJson } from '../utils/json_highlight.js';
import { renderMarkdown } from '../utils/markdown.js';
import { renderGraph } from '../utils/graph.js';
import { state } from '../services/state.js';
import { addTypingIndicator, removeTypingIndicator, showConversationInDrawer } from './conversations.js';
import * as design from './builder_design.js';

// Forward references
let _showPage, _refreshInstances;
export function setDeps(deps) {
    _showPage = deps.showPage;
    _refreshInstances = deps.refreshInstances;
}

// --- State ---
let _sessionId = null;
let _complete = false;
let _messages = [];
let _artifact = null;
let _artifactType = null;
let _sending = false;
let _following = true;
// Bumped on every start/reset: replies carrying an older token belong to a
// session the user abandoned and are dropped.
let _sessionToken = 0;
let _gateToken = 0;
// The `runnable` flag of the result (a valid FSM only): a workflow or agent artifact is a spec.
let _runnable = false;
// Bumped by every result and every reset: a library lookup or a save of an older artifact paints nothing.
let _saveGate = 0;
let _saving = false;

// `runnable` is the server's word for "passed the checks": a draft without it is invalid, so it cannot be saved or run as it is.
const SPEC_NOTE = 'This draft is not valid yet, so it cannot be saved or run as it is. Describe a change below to fix it.';
const SAVE_OFF_NOTE = 'Saving to a library is off: start the monitor with --library DIR to keep FSMs between runs.';
// A valid workflow or agent is a document the framework runs, from the library (not from this panel).
const DOC_NOTE = 'Save it to the library, then launch it from the Launch dialog (Library).';
const SAVEABLE = ['fsm', 'workflow', 'agent'];

// The send in flight: its abort controller and elapsed-time timer.
let _abort = null;
let _elapsedTimer = null;

// An abandoned session is dropped even with a send in flight (force): the worker
// thread cannot be stopped, so the model call runs on until the provider answers.
function _deleteServerSession(sessionId) {
    if (!sessionId) return;
    fetchJson(`/api/builder/${encodeURIComponent(sessionId)}?force=true`, { method: 'DELETE' }).catch(() => {});
}

/** The send ended: stop the elapsed timer and hide Cancel. */
function _stopSendUi() {
    design.onRequestEnd();
    _abort = null;
    clearInterval(_elapsedTimer);
    _elapsedTimer = null;
    const cancel = $('builder-cancel-btn');
    if (cancel) cancel.style.display = 'none';
}

/** Stop waiting for the send in flight: abort its request too. */
function _endSend() {
    _abort?.abort();
    _stopSendUi();
}

// DECISION plan-2026-11-30T235344-030aea07/D-049
// Cancel stops WAITING; it deletes the server session only for a build that has no version yet.
// In a design session (a draft exists) the session, its versions and its undo are the user's work:
// Cancel aborts the request, frees the page slot and keeps the session, and says that the server cannot
// stop the model call. Do NOT force-delete it "because a request was cancelled" (review W-1): one
// cancelled /ask would drop every version not kept with /save-session.
const KEPT_CANCEL_NOTE = 'Cancelled. The page stopped waiting, but the server cannot stop the model call: it runs on until the provider answers, '
    + 'and a command sent meanwhile is refused as busy. Your session and its versions are kept; the call may still add a version, and /show reads the current one.';

/** Cancel the request in flight: a build with no version yet abandons the session (the server keeps the model call running until it ends); a design session is kept. */
export function cancelBuilderSend() {
    if (!_sending) return;
    const keep = _complete && design.isActive();
    _endSend();
    _sessionToken++;
    _sending = false;
    if (keep) {
        removeTypingIndicator();
        _resetInputControls();
        _appendBubble('error', KEPT_CANCEL_NOTE);
        showStatus('builder-status', 'Cancelled', 'info');
        return;
    }
    _deleteServerSession(_sessionId);
    _sessionId = null;
    design.onSessionEnded();
    removeTypingIndicator();
    _appendBubble('error', 'Cancelled. The model call runs on until the provider answers; start a new session.');
    $('builder-input-area').style.display = 'none';
    showStatus('builder-status', 'Cancelled', 'info');
}

const BUILD_PLACEHOLDER = 'Describe what you want to build... (Enter to send)';
const REFINE_PLACEHOLDER = 'Describe a change to this build to refine it... (Enter to send)';

function _resetInputControls() {
    const input = $('builder-message-input');
    if (input) {
        input.disabled = false;
        input.placeholder = design.placeholder(_complete ? REFINE_PLACEHOLDER : BUILD_PLACEHOLDER);
    }
    const sendBtn = input?.nextElementSibling;
    if (sendBtn) sendBtn.disabled = false;
}

function _isNearBottom(el) {
    return el.scrollHeight - el.scrollTop - el.clientHeight < 60;
}

function _autoScroll(chat) {
    if (_following) chat.scrollTo({ top: chat.scrollHeight, behavior: 'smooth' });
    _updateJump();
}

function _updateJump() {
    const btn = $('builder-jump-btn');
    const chat = $('builder-chat');
    if (btn && chat) btn.classList.toggle('visible', !_isNearBottom(chat));
}

export function builderJumpToLatest() {
    const chat = $('builder-chat');
    if (chat) {
        chat.scrollTo({ top: chat.scrollHeight, behavior: 'smooth' });
        _following = true;
        _updateJump();
    }
}

export function onBuilderScroll() {
    const chat = $('builder-chat');
    if (chat) {
        _following = _isNearBottom(chat);
        _updateJump();
    }
}

// --- Session Management ---

/**
 * Is the session this page holds one to free on the server when the page leaves it? An unfinished build,
 * and a design session (the page started it and owns it; what the user wants kept is in `/save-session`
 * and the library, never in the page's old session). A finished plain build stays until its TTL (D-025 of plan 276ef57a),
 * unless a refine of it is in flight: that request keeps the session busy on the server, so it is freed too.
 * Call it BEFORE `_sending` is cleared (`_endSend()` leaves `_sending` as it is).
 */
function _discardable() {
    return !!_sessionId && (!_complete || design.isActive() || _sending);   // D-052
}

/** Start a session. `extra` may name a saved artifact to open (`library_name`, `kind`) or a design session to resume (`resume_name`). */
export function startBuilderSession(extra = {}) {
    const model = $('builder-model').value.trim();
    const temp = numVal('builder-temp', 0.7);
    const maxTokens = intVal('builder-max-tokens', 4096);

    // Abandon the previous session: free it on the server and ignore any of
    // its replies still in flight.
    _endSend();
    if (_discardable()) _deleteServerSession(_sessionId);
    const token = ++_sessionToken;

    _sessionId = null;
    _complete = false;
    _messages = [];
    _artifact = null;
    _artifactType = null;
    _runnable = false;
    _sending = false;
    design.reset();

    removeTypingIndicator();
    _resetInputControls();
    $('builder-chat').innerHTML = '';
    $('builder-result-panel').style.display = 'none';
    $('builder-input-area').style.display = 'none';
    _clearResultExtras();
    showStatus('builder-status', 'Starting session...', 'info');

    const body = { model: model || undefined, temperature: temp, max_tokens: maxTokens };
    for (const k of ['library_name', 'kind', 'resume_name']) if (typeof extra?.[k] === 'string' && extra[k]) body[k] = extra[k];
    postJson('/api/builder/start', body)
        .then(data => {
            if (token !== _sessionToken) {
                // A newer start or a reset superseded this one.
                _deleteServerSession(data?.session_id);
                return;
            }
            _sessionId = data.session_id;
            const designed = design.applyReply(data);
            if (body.library_name && !designed) showToast('This server cannot open a saved artifact for editing here.', 'error');
            $('builder-input-area').style.display = 'flex';
            _appendBubble('assistant', data.reply ?? data.response);
            design.showSuggestions();
            _renderInternalState(data.internal_state);
            showStatus('builder-status', 'Session active', 'success');
            if (data.is_complete) _onComplete(data);
            _resetInputControls();
            $('builder-message-input').focus();
        })
        .catch(e => {
            if (token !== _sessionToken) return;
            showError('builder-status', `Failed to start: ${e.message}`);
        });
}

/** The pre-flight every model request shares: the one slot, Cancel, the typing dots, the elapsed status. Null when busy or no session. */
function _beginRequest(verb) {
    if (_sending || !_sessionId) return null;
    const input = $('builder-message-input');
    const sendBtn = input?.nextElementSibling;
    const token = _sessionToken;
    _sending = true;
    if (input) input.disabled = true;
    if (sendBtn) sendBtn.disabled = true;
    addTypingIndicator($('builder-chat'));
    const began = Date.now();
    _abort = new AbortController();
    const paintElapsed = () => showStatus('builder-status', `${verb}... ${Math.round((Date.now() - began) / 1000)} s`, 'info');
    paintElapsed();
    _elapsedTimer = setInterval(paintElapsed, 1000);
    const cancel = $('builder-cancel-btn');
    if (cancel) cancel.style.display = '';
    design.onRequestStart(token);
    return { token, signal: _abort.signal };
}

/** The request ended with an answer or an error: free the slot and the input. */
function _finishRequest() {
    _stopSendUi();
    _sending = false;
    removeTypingIndicator();
    _resetInputControls();
}

export function sendBuilderMessage() {
    if (_sending || !_sessionId) return;

    const input = $('builder-message-input');
    const msg = input.value.trim();
    if (!msg) return;
    if (design.interceptInput(msg)) { input.value = ''; return; }

    input.value = '';
    _appendBubble('user', msg);
    const req = _beginRequest(_complete ? 'Refining artifact' : 'Building artifact');

    postJson('/api/builder/send', { session_id: _sessionId, message: msg }, { signal: req.signal })
        .then(data => {
            if (req.token !== _sessionToken) return;
            _finishRequest();
            design.applyReply(data);
            _appendBubble('assistant', data.reply ?? data.response);
            design.showSuggestions();
            _renderInternalState(data.internal_state);
            showStatus('builder-status', 'Session active', 'success');

            if (data.is_complete) {
                _onComplete(data);
            } else {
                input.focus();
            }
        })
        .catch(e => {
            if (req.token !== _sessionToken) return;
            _finishRequest();
            _appendBubble('error', e.message || 'Request failed');
            input.focus();
        });
}

function _onComplete(data) {
    _complete = true;
    // The input stays: a message to a completed build is a refine (D-064 of plan 276ef57a).
    $('builder-input-area').style.display = 'flex';
    _resetInputControls();
    $('builder-result-panel').style.display = 'block';

    if (data.error && (!data.artifact_json || data.artifact_json === '{}')) {
        renderJson($('builder-result-json'), '{}');
        $('builder-result-summary').innerHTML = '';
        _hideGraph();
        _setEditing(false);
        $('builder-edit-btn').style.display = 'none';
        const errLaunchBtn = $('builder-launch-btn');
        if (errLaunchBtn) errLaunchBtn.style.display = 'none';
        const errNote = $('builder-launch-note');
        if (errNote) errNote.style.display = 'none';
        _clearResultExtras();
        $('builder-result-status').innerHTML =
            `<span class="badge badge-failed">ERROR</span> ${esc(data.error || 'Result extraction failed')}`;
        showStatus('builder-status', 'Build completed with errors', 'error');
        return;
    }

    const artifact = asObject(data.artifact);
    const artifactType = data.artifact_type || 'unknown';
    _artifact = data.artifact_json || JSON.stringify(artifact, null, 2);
    _artifactType = artifactType;
    // `runnable` is the server's word (a valid FSM only); an older server sends none.
    _runnable = typeof data.runnable === 'boolean' ? data.runnable : (artifactType === 'fsm' && !!data.is_valid);

    let statusHtml = '';
    if (data.is_valid) {
        statusHtml = `<span class="badge badge-completed">VALID</span> ${esc(artifactType)} artifact ready`;
    } else {
        statusHtml = '<span class="badge badge-failed">INVALID</span> ';
        if (data.validation_errors?.length) statusHtml += esc(data.validation_errors.join('; '));
    }
    $('builder-result-status').innerHTML = statusHtml;
    _renderResultNotes(data);
    $('builder-result-summary').innerHTML = _buildResultSummary(artifact, artifactType);

    _setEditing(false);
    $('builder-edit-btn').style.display = '';
    _syncLaunch(artifact, artifactType);
    _syncSpecNote(artifact, artifactType);
    _syncSave(artifact, artifactType, !!data.is_valid);

    // Hide agent launch form from any previous result
    const agentForm = $('builder-agent-launch-form');
    if (agentForm) agentForm.style.display = 'none';

    if (artifactType === 'fsm' && Object.keys(asObject(artifact.states)).length > 0) {
        $('builder-result-graph').style.display = 'block';
        _renderBuilderGraph(artifact);
    } else {
        _hideGraph();
    }

    renderJson($('builder-result-json'), _artifact || '{}');
    showStatus('builder-status', design.completeStatus('Build complete! Save it, launch it, or describe a change below to refine it.'), 'success');
    design.afterPaint();
}

/** The Launch button for the artifact: a workflow never launches from here, a runnable workflow or agent document launches from the library, an agent type the manager cannot run is disabled with a note. */
function _syncLaunch(artifact, artifactType) {
    const launchBtn = $('builder-launch-btn');
    const launchNote = $('builder-launch-note');
    const isWorkflow = artifactType === 'workflow';
    const doc = _runnable && (isWorkflow || artifactType === 'agent');
    if (launchBtn) {
        const known = SAVEABLE.includes(artifactType);
        const spec = !_runnable && (isWorkflow || artifactType === 'agent');
        launchBtn.textContent = known ? `Launch ${artifactType.toUpperCase()}` : 'Launch';
        launchBtn.style.display = known ? '' : 'none';
        // The server rejects definition_json launches, so do not offer one.
        launchBtn.disabled = isWorkflow || doc;
        if (spec) launchBtn.setAttribute('aria-describedby', 'builder-spec-note');
        else launchBtn.removeAttribute('aria-describedby');
        launchBtn.title = spec ? SPEC_NOTE : doc ? DOC_NOTE : '';
    }
    if (launchNote) {
        launchNote.textContent = doc ? DOC_NOTE : '';
        launchNote.style.display = doc ? 'block' : 'none';
    }
    if (artifactType === 'agent' && !doc) _gateAgentLaunch(_agentId(artifact), _sessionToken);
}

/** The text of the spec note: what the Launch button does (or does not) for a workflow or agent artifact. */
function _specNoteText(artifact, artifactType) {
    if (artifactType === 'workflow') return `${SPEC_NOTE} Download it to keep it.`;
    return `${SPEC_NOTE} Launch starts the built-in ${_agentId(artifact)} agent with stub tools, not this spec.`;
}

/** Show the spec-only note under the result of a workflow or agent artifact the server calls not runnable. */
function _syncSpecNote(artifact, artifactType) {
    const note = $('builder-spec-note');
    if (!note) return;
    const spec = !_runnable && (artifactType === 'workflow' || artifactType === 'agent');
    note.textContent = spec ? _specNoteText(artifact, artifactType) : '';
    note.style.display = spec ? 'block' : 'none';
}

/** Validation warnings and the repair rounds the build used, under the VALID or INVALID line (nothing when neither is present). */
function _renderResultNotes(data) {
    const box = $('builder-result-notes');
    if (!box) return;
    const rounds = Number(data.repair_rounds_used);
    const repaired = Number.isFinite(rounds) && rounds > 0
        ? `<div>${esc(`Repaired by the model in ${rounds} extra round${rounds === 1 ? '' : 's'}.`)}</div>` : '';
    box.innerHTML = repaired + findingsHtml('Warnings', data.validation_warnings);
}

/** Hide the save panel and drop any library lookup or save still in flight for an older artifact. */
function _hideSave() {
    _saveGate++;
    const panel = $('builder-save-panel');
    if (panel) panel.style.display = 'none';
}

/** Hide everything a previous result left under the result line: notes, spec note, save panel. */
function _clearResultExtras() {
    const box = $('builder-result-notes');
    if (box) box.innerHTML = '';
    const spec = $('builder-spec-note');
    if (spec) spec.style.display = 'none';
    _hideSave();
}

/** Offer Save to library for a valid FSM, or a runnable workflow or agent: ask the server whether a library is attached, then show the form or the one-line how-to. */
function _syncSave(artifact, artifactType, valid) {
    _hideSave();
    // A workflow or agent is saved only when the server calls it runnable (a spec has no library to run it from).
    // A design session also offers the panel for an FSM with check errors: its Save is refused with the reason and a "Save anyway".
    const anyway = design.canSaveInvalid(artifactType);
    if (!SAVEABLE.includes(artifactType) || (!valid && !anyway) || (artifactType !== 'fsm' && !_runnable) || !$('builder-save-panel')) return;
    const gate = _saveGate;
    const pre = design.savePrefill(artifact);  // a library artifact opened for editing is offered its own name
    $('builder-save-name').value = pre.name;
    $('builder-save-overwrite').checked = false;
    _syncSaveMode();
    showStatus('builder-save-status', '');
    const paint = configured => { if (gate === _saveGate) _paintSavePanel(configured); };
    listLibrary().then(lib => paint(lib.configured)).catch(() => paint(true));  // unknown: the save itself answers
}

/** A design session saves through the session (the `save` command): no Overwrite box, and a line that says why. */
function _syncSaveMode() {
    const viaSession = design.canSave();
    const wrap = $('builder-save-overwrite-wrap');
    if (wrap) { if (viaSession) wrap.setAttribute('hidden', ''); else wrap.removeAttribute('hidden'); }
    const hint = $('builder-save-hint');
    if (hint) { if (viaSession) hint.removeAttribute('hidden'); else hint.setAttribute('hidden', ''); }
}

/** The save panel with the form (a library is attached) or with the note that says how to attach one. */
function _paintSavePanel(configured) {
    $('builder-save-panel').style.display = 'block';
    $('builder-save-form').style.display = configured ? '' : 'none';
    const note = $('builder-save-note');
    note.textContent = configured ? '' : SAVE_OFF_NOTE;
    note.style.display = configured ? 'none' : 'block';
}

/** Save the built FSM (the applied JSON) to the library under the name field; an existing name needs the Overwrite box. */
export async function saveBuilderToLibrary() {
    if (_saving || !SAVEABLE.includes(_artifactType) || !_artifact) return;
    if ($('builder-result-edit').style.display === 'block') {
        showError('builder-save-status', 'Apply the JSON edit first (the editor is open)');
        return;
    }
    const name = $('builder-save-name').value.trim();
    if (!name) { showError('builder-save-status', `Enter a name for the ${_artifactType}`); return; }
    let parsed;
    try { parsed = JSON.parse(_artifact); } catch { showError('builder-save-status', 'Invalid JSON'); return; }
    const token = _sessionToken;
    const btn = $('builder-save-btn');
    if (design.canSave()) {
        // DECISION plan-2026-11-30T235344-030aea07/D-051
        // In a design session Save goes through the session's `save` command, which owns the rules of D-020
        // and D-040 (a draft with errors, a name the session does not own, an entry somebody changed): the
        // page offers NO Overwrite box and sends no overwrite, so a name typed over a loaded one can never
        // replace a stranger's entry (review W-3). Do NOT bring the box back for a loaded name, and do NOT
        // post a design session's draft to POST /api/library, which knows nothing of the session.
        _saving = true;
        if (btn) btn.disabled = true;
        try { await design.saveDraft(name, false); } finally { _saving = false; if (btn) btn.disabled = false; }
        return;
    }
    _saving = true;
    if (btn) btn.disabled = true;
    showStatus('builder-save-status', 'Saving...', 'info');
    try {
        const saved = await saveToLibrary(name, parsed, $('builder-save-overwrite').checked === true, _artifactType);
        if (token !== _sessionToken) return;
        const how = _artifactType === 'fsm' ? '' : '. Launch it from the Launch dialog (Library).';
        $('builder-save-status').innerHTML = `<span class="status-msg status-success">${esc(`Saved as ${saved.name} (${saved.path})${how}`)}</span>`
            + findingsHtml('Warnings', saved.warnings);
    } catch (e) {
        if (token !== _sessionToken) return;
        if (e.status === 404) { _paintSavePanel(false); showStatus('builder-save-status', ''); return; }  // no library attached
        const hint = e.status === 409 ? ' Tick Overwrite to replace it.' : '';
        showError('builder-save-status', `Save failed: ${e.message}${hint}`);
    } finally {
        _saving = false;
        if (btn) btn.disabled = false;
    }
}

/** Disable Launch with a note when /api/capabilities does not list the agent type id (the list is the server's launchable rows). */
function _gateAgentLaunch(agentId, token) {
    const gate = ++_gateToken;  // a newer call (an Apply of Edit JSON) drops the reply of an older one
    fetchJson('/api/capabilities').then(caps => {
        if (token !== _sessionToken || gate !== _gateToken || !Array.isArray(caps?.agent_types) || caps.agent_types.includes(agentId)) return;
        const btn = $('builder-launch-btn');
        const note = $('builder-launch-note');
        if (btn) { btn.disabled = true; btn.setAttribute('aria-describedby', 'builder-launch-note'); btn.title = 'The monitor cannot launch this agent type'; }
        if (note) {
            note.textContent = `${agentId} cannot be launched from the monitor (it needs objects a form cannot supply). `
                + 'The definition is a spec: copy or download it.';
            note.style.display = 'block';
        }
    }).catch(() => {});  // unknown: leave Launch enabled, the server answers 400 for a type it cannot run
}

/** The agent type id of a built agent artifact: the Builder's type is an executable id, sent as it is (default `react`). */
function _agentId(artifact) {
    return typeof artifact.agent_type === 'string' && artifact.agent_type ? artifact.agent_type : 'react';
}

/** The readable tools of an agent artifact: the objects of `tools` (a hand edit may leave a non-list or a null element). */
function _toolsOf(artifact) {
    return asArray(artifact?.tools).filter(isObject);
}

function _buildResultSummary(artifact, artifactType) {
    artifact = asObject(artifact);  // a malformed part is left out of the summary, never a TypeError (an invalid build, a hand edit)
    let html = '<div class="builder-summary-grid">';
    html += `<div class="builder-summary-item"><span class="key">Name</span><span class="val">${esc(artifact.name || 'Unnamed')}</span></div>`;
    if (artifact.description) {
        html += `<div class="builder-summary-item"><span class="key">Description</span><span class="val">${esc(artifact.description)}</span></div>`;
    }
    html += `<div class="builder-summary-item"><span class="key">Type</span><span class="val">${esc(artifactType.toUpperCase())}</span></div>`;

    const body = isObject(artifact.body) ? artifact.body : artifact;  // an executable document keeps its steps under `body`
    if (artifactType === 'fsm' && isObject(artifact.states)) {
        const stateIds = Object.keys(artifact.states);
        html += `<div class="builder-summary-item"><span class="key">States</span><span class="val">${stateIds.length}</span></div>`;
        if (artifact.initial_state) html += `<div class="builder-summary-item"><span class="key">Initial</span><span class="val">${esc(artifact.initial_state)}</span></div>`;
        const objectStates = stateIds.filter(sid => isObject(artifact.states[sid]));
        const terminalStates = objectStates.filter(sid => !asArray(artifact.states[sid].transitions).length);
        if (terminalStates.length) html += `<div class="builder-summary-item"><span class="key">Terminal</span><span class="val">${esc(terminalStates.join(', '))}</span></div>`;
        let transCount = 0;
        for (const sid of objectStates) transCount += asArray(artifact.states[sid].transitions).length;
        html += `<div class="builder-summary-item"><span class="key">Transitions</span><span class="val">${transCount}</span></div>`;
        if (artifact.persona) html += `<div class="builder-summary-item"><span class="key">Persona</span><span class="val">${esc(artifact.persona)}</span></div>`;
        const roleNames = isObject(artifact.roles) ? Object.keys(artifact.roles) : [];  // a Roles row only when the document has roles
        if (roleNames.length) html += `<div class="builder-summary-item"><span class="key">Roles</span><span class="val">${roleNames.length}: ${esc(roleNames.slice(0, 8).join(', '))}</span></div>`;
    } else if (artifactType === 'workflow' && body.steps) {
        if (isObject(body.steps)) html += `<div class="builder-summary-item"><span class="key">Steps</span><span class="val">${Object.keys(body.steps).length}</span></div>`;
        if (body.initial_step_id) html += `<div class="builder-summary-item"><span class="key">Initial Step</span><span class="val">${esc(body.initial_step_id)}</span></div>`;
    } else if (artifactType === 'agent') {
        if (isObject(artifact.body) && artifact.body.extends) html += `<div class="builder-summary-item"><span class="key">Base</span><span class="val">${esc(artifact.body.extends)}</span></div>`;
        if (artifact.agent_type) html += `<div class="builder-summary-item"><span class="key">Agent Type</span><span class="val">${esc(artifact.agent_type)}</span></div>`;
        if (Array.isArray(artifact.tools)) {
            const tools = _toolsOf(artifact);
            html += `<div class="builder-summary-item"><span class="key">Tools</span><span class="val">${tools.length}</span></div>`;
            html += `<div class="builder-summary-item"><span class="key">Tool List</span><span class="val">${esc(tools.map(t => t.name || '?').join(', '))}</span></div>`;
        }
    }
    html += '</div>';
    return html;
}

// DECISION plan-2026-12-01T144430-bae35b90/D-013
// The diagram shows the LAST draft that asked for it. Each graph request takes the next number and a reply paints
// only when its number is still the latest (`_hideGraph` takes one too): a slow /api/fsm/visualize reply of an older
// draft (a large FSM, a busy server) landed after an undo and painted the old draft over the new one. The session
// token alone cannot tell two requests of one session apart. Do NOT paint on the token only, and do NOT drop the
// number from `_hideGraph` (a late reply would fill the hidden svg the next shown graph starts from).
let _graphSeq = 0;

/** Hide the diagram (no FSM states to draw) and drop any graph reply still on its way. */
function _hideGraph() {
    _graphSeq++;
    $('builder-result-graph').style.display = 'none';
}

function _renderBuilderGraph(fsmDef) {
    const token = _sessionToken;
    const seq = ++_graphSeq;
    const svg = $('builder-result-svg');
    const errEl = $('builder-result-graph-error');
    if (errEl) { errEl.textContent = ''; errEl.style.display = 'none'; }
    if (svg) svg.style.display = '';
    postJson('/api/fsm/visualize', fsmDef)
        .then(vizData => {
            if (token !== _sessionToken || seq !== _graphSeq) return;
            renderGraph('builder-result-svg', vizData, { colorVar: 'var(--primary-dim)', rx: 4, nodeClass: 'fsm' });
        })
        .catch(e => {
            if (token !== _sessionToken || seq !== _graphSeq) return;
            console.error('Builder graph render failed:', e);
            // Keep #builder-result-svg in the DOM for the next result; show the
            // error in its sibling instead of replacing the container.
            if (svg) { svg.innerHTML = ''; svg.style.display = 'none'; }
            if (errEl) {
                errEl.textContent = `Graph render failed: ${e.message || String(e)}`;
                errEl.style.display = '';
            }
        });
}

/** One chat bubble. `plain` shows the text as it is (escaped, monospace, every line and its first character kept): the answer of a command, such as a diff whose removed lines start with `- `, is not Markdown. */
function _appendBubble(role, text, plain = false) {
    _messages.push({ role, content: text });
    const chat = $('builder-chat');
    _following = _isNearBottom(chat);

    let html = `<div class="chat-bubble ${role}">`;
    html += `<div class="chat-role-tag">${esc(role)}</div>`;
    if (role === 'user' || role === 'error') html += esc(text);
    else if (plain) html += `<pre class="chat-plain">${esc(text)}</pre>`;
    else html += `<div class="md-body">${renderMarkdown(text)}</div>`;
    html += '</div>';

    chat.insertAdjacentHTML('beforeend', html);
    if (role === 'user') _following = true;
    _autoScroll(chat);
}

// --- Internal State Panel ---

function _renderInternalState(state) {
    design.setInternalState(state);
    const container = $('builder-state-content');
    if (!container) {
        console.warn('builder-state-content element not found — hard-refresh the page');
        return;
    }

    if (!state || typeof state !== 'object') {
        container.innerHTML = '<div class="empty-state">Waiting for state data...</div>';
        return;
    }

    let html = '';

    // FSM State + Turn
    html += '<div class="builder-state-section">';
    html += '<h4>Session</h4>';
    html += '<div class="builder-state-kv">';
    html += `<span class="key">Phase</span><span class="val"><span class="builder-state-badge">${esc(state.phase || state.current_state || 'n/a')}</span></span>`;
    html += `<span class="key">Turn</span><span class="val">${esc(state.turn_count ?? 0)}</span>`;
    if (state.artifact_type) {
        html += `<span class="key">Type</span><span class="val">${esc(state.artifact_type)}</span>`;
    }
    html += '</div></div>';

    // Progress
    if (state.builder_progress) {
        const rawPct = Number(state.builder_progress.percentage ?? 0);
        const pct = Number.isFinite(rawPct) ? Math.max(0, Math.min(100, rawPct)) : 0;
        html += '<div class="builder-state-section">';
        html += '<h4>Progress</h4>';
        html += `<div class="builder-state-progress"><div class="builder-state-progress-bar" style="width:${pct}%"></div></div>`;
        html += '<div class="builder-state-kv">';
        html += `<span class="key">Complete</span><span class="val">${pct.toFixed(0)}%</span>`;
        const missing = Array.isArray(state.builder_progress.missing) ? state.builder_progress.missing : [];
        if (missing.length > 0) {
            html += `<span class="key">Missing</span><span class="val">${esc(missing.join(', '))}</span>`;
        }
        html += '</div></div>';
    }

    // Builder Summary
    if (state.builder_summary) {
        html += '<div class="builder-state-section">';
        html += '<h4>Builder Summary</h4>';
        html += `<pre>${esc(state.builder_summary)}</pre>`;
        html += '</div>';
    }

    // Artifact Preview
    if (state.artifact_preview && Object.keys(state.artifact_preview).length > 0) {
        html += '<div class="builder-state-section builder-state-artifact">';
        html += '<h4>Artifact Preview</h4>';
        html += jsonViewHtml(JSON.stringify(state.artifact_preview, null, 2), 'pre');
        html += '</div>';
    }

    // Raw state fallback — always show something
    if (!state.builder_progress && !state.builder_summary) {
        html += '<div class="builder-state-section builder-state-context">';
        html += '<h4>Raw</h4>';
        html += jsonViewHtml(JSON.stringify(state, null, 2), 'pre');
        html += '</div>';
    }

    container.innerHTML = html;
    highlightJsonIn(container);
}

/** Show the JSON as read-only text (`false`) or as an editable textarea (`true`). */
function _setEditing(editing) {
    $('builder-result-json').style.display = editing ? 'none' : '';
    $('builder-result-edit').style.display = editing ? 'block' : 'none';
    $('builder-edit-btn').textContent = editing ? 'Apply JSON' : 'Edit JSON';
}

/**
 * Edit JSON, then Apply: the text is only parsed here, never executed. A parse
 * error is shown and the editor stays open. The applied artifact is what Launch
 * sends, and Launch (the server loader) is the validator.
 */
export function editBuilderResult() {
    const area = $('builder-result-edit');
    if (area.style.display !== 'block') {
        area.value = _artifact || '{}';
        _setEditing(true);
        const details = $('builder-result-json').closest?.('details');
        if (details) details.open = true;
        return;
    }
    let edited;
    try { edited = JSON.parse(area.value); } catch (e) { showError('builder-status', `Invalid JSON: ${e.message}`); return; }
    if (!edited || typeof edited !== 'object' || Array.isArray(edited)) {
        showError('builder-status', 'The artifact must be a JSON object');
        return;
    }
    // A design session tells the server: the hand edit becomes a version, so the next change starts from it.
    if (design.canAdopt()) { design.adoptEdit(edited); return; }
    _artifact = JSON.stringify(edited, null, 2);
    renderJson($('builder-result-json'), _artifact);
    _setEditing(false);
    $('builder-result-summary').innerHTML = _buildResultSummary(edited, _artifactType);
    _syncLaunch(edited, _artifactType);
    _syncSpecNote(edited, _artifactType);
    // Validity is unknown after a hand edit (Launch and the save route are the validators): offer Save again, so a
    // first build that was invalid and fixed by hand is not stuck without the panel. A workflow or agent keeps its `_runnable` rule.
    _syncSave(edited, _artifactType, true);
    const agentForm = $('builder-agent-launch-form');
    if (agentForm) agentForm.style.display = 'none';
    const hasStates = _artifactType === 'fsm' && Object.keys(asObject(edited.states)).length > 0;
    if (hasStates) {
        $('builder-result-graph').style.display = 'block';
        _renderBuilderGraph(edited);
    } else {
        _hideGraph();
    }
    showStatus('builder-status', 'Edited JSON applied; Launch checks it', 'success');
}

export function copyBuilderResult() {
    const json = $('builder-result-json').textContent;
    copyToClipboard(json).then(() => showStatus('builder-status', 'Copied to clipboard!', 'success'));
}

export function downloadBuilderResult() {
    const json = $('builder-result-json').textContent;
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'artifact.json';
    a.click();
    URL.revokeObjectURL(url);
    showToast('Artifact downloaded', 'success');
}

// --- Launch ---

export function launchBuilderResult() {
    if ($('builder-result-edit').style.display === 'block') {
        showError('builder-status', 'Apply the JSON edit first (the editor is open)');
        return;
    }
    if (_artifactType === 'fsm') return _launchBuilderFSM();
    if (_artifactType === 'workflow') return _launchBuilderWorkflow();
    if (_artifactType === 'agent') return _launchBuilderAgent();
    showError('builder-status', `Unknown artifact type: ${_artifactType}`);
}

// One launch at a time, FSM or agent: the flag is the guard, the disabled button its sign
// (an Apply of Edit JSON re-syncs the button, so the button alone is not a guard).
let _launching = false;

/** The 500 ms window after a launch, then Control. `release` runs at its end in every case; the move (and `then`)
 *  only while the session and the page are those the launch came from: a Reset, a new start or another page cancels it. */
function _afterLaunch(release, then) {
    const token = _sessionToken, page = state.currentPage;
    setTimeout(() => {
        release();
        if (token !== _sessionToken || state.currentPage !== page) return;
        _showPage?.('control');
        then?.();
    }, 500);
}

async function _launchBuilderFSM() {
    if (_launching) return;
    let parsed;
    try { parsed = JSON.parse(_artifact); } catch { showError('builder-status', 'Invalid JSON'); return; }

    const launchBtn = $('builder-launch-btn');
    const model = $('builder-model').value.trim() || undefined;
    const temp = numVal('builder-temp', 0.5);
    const release = () => { _launching = false; if (launchBtn) launchBtn.disabled = false; };
    _launching = true;
    if (launchBtn) launchBtn.disabled = true;

    let data;
    try {
        data = await postJson('/api/fsm/launch', { fsm_json: parsed, model, temperature: temp, label: String(parsed.name || 'Built FSM').slice(0, 200) });
    } catch (e) {
        showError('builder-status', `Launch failed: ${e.message}`);
        release();
        return;
    }
    // The instance exists from here on: a failing start is never "Launch failed" (a retry would make a second FSM).
    showStatus('builder-status', 'Launched! Switching to Control Center...', 'success');
    _refreshInstances?.();
    let startData = null;
    try {
        startData = await postJson(`/api/fsm/${encodeURIComponent(data.instance_id)}/start`, {});
    } catch (e) {
        showError('builder-status', launchedNotStartedText(data, e));
        showToast(launchedNotStartedText(data, e), 'error');  // the view moves to Control in 500 ms
    }
    _afterLaunch(release, () => {
        // Open the new conversation, as the Launch modal does.
        if (startData?.conversation_id) showConversationInDrawer(data.instance_id, startData.conversation_id);
    });
}

function _launchBuilderWorkflow() {
    // A built workflow is a spec the framework does not run yet (the server refuses
    // definition_json), so say so instead of sending a request that always fails.
    showError('builder-status', _runnable ? DOC_NOTE : `${SPEC_NOTE} Download it to keep it.`);
}

function _launchBuilderAgent() {
    if (_launching) return;
    if (_runnable) { showError('builder-status', DOC_NOTE); return; }
    const form = $('builder-agent-launch-form');
    const launchBtn = $('builder-launch-btn');

    // First click: show the form and populate tool stubs
    if (form.style.display === 'none') {
        form.style.display = 'block';
        launchBtn.textContent = 'Confirm Launch';
        loadAgentTypes();  // the rows tell which types need a tool
        _populateAgentToolStubs();
        _prefillAgentForm();
        $('builder-agent-task')?.focus();
        return;
    }

    // Second click: validate and submit
    const task = $('builder-agent-task').value.trim();
    if (!task) {
        showError('builder-status', 'Enter a task for the agent');
        return;
    }

    let parsed;
    try { parsed = JSON.parse(_artifact); } catch { showError('builder-status', 'Invalid JSON'); return; }

    const agentType = _agentId(parsed);
    const tools = _collectAgentToolStubs(parsed);

    if (toolsRequired(agentType) && tools.length === 0) {
        showError('builder-status', 'This agent type requires at least one tool: use Edit JSON to add one to "tools" (a name and a description), then Apply and Launch again');
        return;
    }

    const body = {
        agent_type: agentType,
        task,
        tools,
        // Never parsed.config.model: that is a template value of every built agent.
        model: $('builder-agent-model').value.trim() || undefined,
        max_iterations: intVal('builder-agent-iters', 10),
        timeout_seconds: numVal('builder-agent-timeout', 120),
        label: String($('builder-agent-label').value.trim() || parsed.name || 'Built Agent').slice(0, 200),
    };

    _launching = true;
    launchBtn.disabled = true;
    launchBtn.textContent = 'Launching...';
    const release = () => { _launching = false; launchBtn.disabled = false; };

    postJson('/api/agent/launch', body)
        .then(() => {
            form.style.display = 'none';
            launchBtn.textContent = 'Launch AGENT';
            showStatus('builder-status', 'Launched! Switching to Control Center...', 'success');
            _refreshInstances?.();
            _afterLaunch(release);
        })
        .catch(e => {
            // Keep the form (task, stub responses) open so the user can retry.
            launchBtn.textContent = 'Confirm Launch';
            showError('builder-status', `Launch failed: ${e.message}`);
            release();
        });
}

/** A positive finite number from the artifact config, else the fallback (the server bounds the value). */
function _positive(v, fallback) {
    const n = Number(v);
    return Number.isFinite(n) && n > 0 ? n : fallback;
}

/** Pre-fill the launch fields: name and limits from the artifact, the model from the Builder field. */
function _prefillAgentForm() {
    let parsed;
    try { parsed = JSON.parse(_artifact); } catch { return; }
    $('builder-agent-label').value = parsed.name || 'Built Agent';
    $('builder-agent-model').value = $('builder-model').value.trim();
    $('builder-agent-iters').value = _positive(parsed.config?.max_iterations, 10);
    $('builder-agent-timeout').value = _positive(parsed.config?.timeout_seconds, 120);
}

function _populateAgentToolStubs() {
    let parsed;
    try { parsed = JSON.parse(_artifact); } catch { return; }

    const toolsSection = $('builder-agent-tools-section');
    const toolsList = $('builder-agent-tools-list');
    const tools = _toolsOf(parsed);

    if (tools.length === 0) {
        toolsSection.style.display = 'none';
        return;
    }

    toolsSection.style.display = 'block';
    toolsList.innerHTML = '';

    for (const tool of tools) {
        const row = document.createElement('div');
        row.className = 'stub-tool-row';
        row.innerHTML =
            `<span class="stub-tool-name">${esc(tool.name)}</span>` +
            `<input type="text" class="stub-resp" placeholder="Stub response" value="Tool executed successfully" title="${esc(tool.description || '')}">`;
        toolsList.appendChild(row);
    }
}

function _collectAgentToolStubs(parsed) {
    const tools = _toolsOf(parsed);
    const rows = document.querySelectorAll('#builder-agent-tools-list .stub-tool-row');
    return tools.map((tool, i) => ({
        name: tool.name,
        description: tool.description || '',
        stub_response: rows[i]?.querySelector('.stub-resp')?.value?.trim() || 'Tool executed successfully',
    }));
}

export function resetBuilder() {
    _endSend();
    if (_discardable()) _deleteServerSession(_sessionId);
    _sessionToken++;
    _sessionId = null;
    _complete = false;
    _messages = [];
    _artifact = null;
    _artifactType = null;
    _runnable = false;
    _sending = false;
    design.reset();

    removeTypingIndicator();
    _resetInputControls();
    $('builder-chat').innerHTML = '';
    $('builder-result-panel').style.display = 'none';
    $('builder-input-area').style.display = 'none';
    _clearResultExtras();
    const agentForm = $('builder-agent-launch-form');
    if (agentForm) agentForm.style.display = 'none';
    _setEditing(false);
    const stateContent = $('builder-state-content');
    if (stateContent) stateContent.innerHTML = '<div class="empty-state">Start a session to see internal state</div>';
    showStatus('builder-status', '');
}

// --- The design workspace (builder_design.js) talks to this page through one object ---

design.setHost({
    sessionId: () => _sessionId,
    sessionToken: () => _sessionToken,
    isBusy: () => _sending,
    begin: _beginRequest,
    finish: _finishRequest,
    appendBubble: _appendBubble,
    getArtifact: () => ({ text: _artifact, type: _artifactType }),
    startSession: startBuilderSession,
    closeEditor: () => _setEditing(false),
    /** Say why the server refused a hand edit (the editor stays open beside it). */
    showReason: text => showError('builder-status', text),
    /** Lay the FSM graph out again (the Diagram pane was hidden when the result painted). */
    redrawGraph() {
        let doc = null;
        try { doc = JSON.parse(_artifact); } catch { return; }
        if (_artifactType === 'fsm' && Object.keys(asObject(doc?.states)).length) _renderBuilderGraph(doc);
    },
    /** Paint the answer of a design command: panes, bubble, suggestions, a changed artifact. */
    afterReply(data) {
        design.applyReply(data);
        _appendBubble('assistant', data.reply ?? data.response ?? '', data.reply_kind === 'command');
        design.showSuggestions();
        if (data.internal_state) _renderInternalState(data.internal_state);
        if (typeof data.artifact_json === 'string' && data.artifact_json !== _artifact) _onComplete(data);
        else design.afterPaint();
        showStatus('builder-status', 'Session active', 'success');
    },
});

/** The Builder page was shown: fill the Open saved and Resume lists. */
export function onShowBuilder() {
    design.loadStartLists();
}
