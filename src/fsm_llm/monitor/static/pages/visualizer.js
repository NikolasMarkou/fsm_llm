// FSM-LLM Monitor — Visualizer Page

import { state, DEFAULT_AGENT_TYPE } from '../services/state.js';
import { fetchJson, loadAgentTypes } from '../services/api.js';
import { $, esc, fillSelect, showToast, asArray } from '../utils/dom.js';
import { attachJsonOverlay } from '../utils/json_highlight.js';
import { renderGraph } from '../utils/graph.js';

let _vizStatusTimer = null;
let _filledFrom = null;  // the state.agentTypes rows the select was filled from
const _vizSeq = {};      // per type: the latest request, so a late reply cannot paint over a newer view or a clear
// The hint of an empty view (the same words as templates/index.html).
const EMPTY_HINT = { agent: 'Select an agent type to visualize', workflow: 'Select a workflow to visualize' };
// The three tabs share one layout (source pane, divider, graph, details): the element ids of each.
const VIEW = {
    fsm: { svg: 'viz-svg', info: 'viz-info', trans: 'viz-trans-body', details: 'viz-details', hint: 'viz-empty-hint', json: null },
    agent: { svg: 'viz-agent-svg', info: 'viz-agent-info', trans: 'viz-agent-trans-body', details: 'viz-agent-details', hint: 'viz-agent-empty-hint', json: 'viz-agent-json' },
    workflow: { svg: 'viz-wf-svg', info: 'viz-wf-info', trans: 'viz-wf-trans-body', details: 'viz-wf-details', hint: 'viz-wf-empty-hint', json: 'viz-wf-json' },
};

/**
 * Render a graph. Returns true on success, false on failure (a toast is
 * shown), and null when there was nothing to render.
 */
export async function visualizeGraph(type, typeValue) {
    const endpoints = {
        fsm: { post: '/api/fsm/visualize', presetGet: '/api/fsm/visualize/preset/' },
        agent: { get: '/api/agent/visualize?agent_type=' },
        workflow: { get: '/api/workflow/visualize?workflow_id=' },
    };
    const view = VIEW[type];
    const styles = {
        fsm: { colorVar: 'var(--primary-dim)', rx: 4, nodeClass: 'fsm' },
        agent: { colorVar: 'var(--yellow)', arrowColor: 'var(--yellow)', rx: 16, nodeClass: 'agent' },
        workflow: { colorVar: 'var(--cyan)', arrowColor: 'var(--cyan)', rx: 12, nodeClass: 'wf' },
    };

    const seq = _vizSeq[type] = (_vizSeq[type] || 0) + 1;
    try {
        let data;
        if (type === 'fsm') {
            if (typeValue && typeof typeValue === 'string' && typeValue.includes('/')) {
                data = await fetchJson(`${endpoints.fsm.presetGet}${encodeURIComponent(typeValue)}`);
            } else if (typeValue && typeof typeValue === 'object') {
                data = await fetchJson(endpoints.fsm.post, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(typeValue),
                });
            } else {
                return null;
            }
        } else {
            if (!typeValue) {  // the empty option: back to the empty view, not the previous graph
                renderGraph(view.svg, { nodes: [], edges: [] });
                _showEmptyView(type);
                return null;
            }
            data = await fetchJson(`${endpoints[type].get}${encodeURIComponent(typeValue)}`);
        }
        if (seq !== _vizSeq[type]) return null;

        renderGraph(view.svg, data, styles[type]);

        // Source pane (agents and workflows: the graph the server drew, read only; the FSM pane is the user's own text)
        if (view.json) _setReadOnlySource(view.json, JSON.stringify(data, null, 2));

        // Info panel
        const info = data.info || data.fsm || {};
        const infoEl = $(view.info);
        if (infoEl) {
            const fields = { Name: info.name, Description: info.description, States: info.state_count || info.step_count, Version: info.version, Initial: info.initial_state };
            let html = '';
            for (const k in fields) {
                if (fields[k] !== undefined && fields[k] !== '') {
                    html += `<span class="viz-info-item"><span class="key">${k}</span><span class="val">${esc(fields[k])}</span></span>`;
                }
            }
            infoEl.innerHTML = html;
        }

        if (type === 'fsm') _paintRoles(data.fsm?.roles);

        // Transitions table
        const tbody = $(view.trans);
        if (tbody && data.edges) {
            let rows = '';
            for (const e of data.edges) {
                rows += `<tr><td>${esc(e.from)}</td><td>${esc(e.to)}</td>`;
                if (type === 'fsm') rows += `<td>${esc(e.priority || '')}</td>`;
                rows += `<td title="${esc(e.label)}">${esc(e.label)}</td></tr>`;
            }
            tbody.innerHTML = rows;
        }

        const hint = $(view.hint);
        if (hint) hint.style.display = 'none';
        const details = $(view.details);
        if (details) details.style.display = '';
        return true;
    } catch (e) {
        if (seq !== _vizSeq[type]) return null;  // a newer request owns the view
        console.error(`visualizeGraph ${type}:`, e);
        showToast(`Visualization failed: ${e.message || e}`, 'error');
        return false;
    }
}

/** The Roles tab of the FSM view: a row per `fsm.roles` entry (names and flags, the persona clipped by the server); the tab shows only when there are roles. */
function _paintRoles(roles) {
    const rows = asArray(roles), tab = $('viz-roles-tab'), body = $('viz-roles-body');
    if (!tab || !body) return;
    const list = v => esc(asArray(v).join(', '));
    body.innerHTML = rows.map(r => `<tr><td>${esc(r.name)}</td><td>${esc(r.connection)}</td><td>${list(r.tools)}</td><td>${esc(r.approval)}</td><td>${list(r.scope)}</td><td>${esc(r.max_seconds)}</td><td>${esc(r.persona)}</td></tr>`).join('');
    tab.style.display = rows.length ? '' : 'none';
    const info = tab.parentElement?.querySelector('[data-detail="info"]');
    if (!rows.length && tab.classList.contains('active') && info) switchVizDetail('info', info);
}

/** The empty view of an agent or workflow tab: no graph, no details, the hint again (the source pane and both tables are cleared). */
function _showEmptyView(type) {
    const view = VIEW[type];
    const infoEl = $(view.info);
    if (infoEl) infoEl.innerHTML = '';
    const rows = $(view.trans);
    if (rows) rows.innerHTML = '';
    if (view.json) _setReadOnlySource(view.json, '');
    const hint = $(view.hint);
    if (hint) { hint.textContent = EMPTY_HINT[type]; hint.style.display = ''; }
    const details = $(view.details);
    if (details) details.style.display = 'none';
}

/** Put text in a read-only source pane and let its colour overlay follow (the overlay listens to `input`). */
function _setReadOnlySource(id, text) {
    const area = $(id);
    if (!area) return;
    area.value = text;
    if (typeof area.dispatchEvent === 'function' && typeof Event === 'function') area.dispatchEvent(new Event('input'));
}

/** Fill the agent select from the drawable rows of GET /api/agent/types (default `react`) and draw the selected one. */
export async function showAgentGraph() {
    const sel = $('viz-agent-type');
    if (!sel) return null;
    if (!state.agentTypes || _filledFrom !== state.agentTypes) {
        const rows = (await loadAgentTypes()).filter(r => r.drawable);
        _filledFrom = state.agentTypes;  // null after a failed load: the next call asks again
        fillSelect(sel, [{ rows }], 'No agent types available', DEFAULT_AGENT_TYPE);
    }
    return sel.value ? visualizeGraph('agent', sel.value) : null;
}

export async function visualizeFSM() {
    const jsonText = $('viz-fsm-json')?.value.trim();
    if (!jsonText) return;
    let fsmDef;
    try {
        fsmDef = JSON.parse(jsonText);
    } catch {
        _showVizStatus('Invalid JSON', 'error');
        return;
    }
    const ok = await visualizeGraph('fsm', fsmDef);
    if (ok === true) _showVizStatus('OK', 'success');
    else if (ok === false) _showVizStatus('Visualization failed', 'error');
    else _showVizStatus('Expected an FSM JSON object', 'error');
}

function _showVizStatus(text, type) {
    const el = $('viz-fsm-status');
    if (!el) return;
    if (_vizStatusTimer) { clearTimeout(_vizStatusTimer); _vizStatusTimer = null; }
    el.textContent = text;
    el.className = `viz-status-overlay visible ${type}`;
    if (type === 'success') {
        _vizStatusTimer = setTimeout(() => el.classList.remove('visible'), 2000);
    }
}

export function switchVizDetail(tab, btn) {
    const details = btn.closest('.viz-details');
    if (!details) return;
    details.querySelectorAll('.viz-details-content').forEach(p => {
        p.style.display = p.dataset.detailPanel === tab ? '' : 'none';
    });
    details.querySelectorAll('.viz-dtab').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
}

// --- Presets ---

async function loadFSMPresets() {
    if (state.presets) {
        _populatePresetDropdown(state.presets);
        return;
    }
    try {
        state.presets = await fetchJson('/api/presets');
        _populatePresetDropdown(state.presets);
    } catch (e) {
        console.error('loadFSMPresets:', e);
        showToast('Failed to load presets', 'error');
    }
}

function _populatePresetDropdown(presets) {
    const select = $('viz-preset-select');
    if (!select || select.options.length > 1) return;
    const items = presets.fsm || [];
    if (items.length === 0) return;

    const groups = {};
    for (const item of items) {
        const cat = item.category || 'other';
        (groups[cat] ??= []).push(item);
    }

    for (const cat of Object.keys(groups).sort()) {
        const optgroup = document.createElement('optgroup');
        optgroup.label = cat.charAt(0).toUpperCase() + cat.slice(1);
        for (const item of groups[cat]) {
            const opt = document.createElement('option');
            opt.value = item.id;
            opt.textContent = item.name;
            if (item.description) opt.title = item.description;
            optgroup.appendChild(opt);
        }
        select.appendChild(optgroup);
    }
}

export async function useFSMPreset(presetId) {
    if (!presetId) return;
    try {
        const data = await fetchJson(`/api/preset/fsm/${encodeURIComponent(presetId)}`);
        $('viz-fsm-json').value = JSON.stringify(data, null, 2);
        $('viz-fsm-json').dispatchEvent(new Event('input'));
        visualizeFSM();
    } catch (e) {
        console.error('useFSMPreset:', e);
        showToast('Failed to load preset', 'error');
    }
}

// --- Split-Pane Resize ---

/** Colour the source editors (the FSM textarea stays the editable text; the other two are read only). */
export function initVizEditor() {
    for (const id of ['viz-fsm-json', 'viz-agent-json', 'viz-wf-json']) attachJsonOverlay($(id));
}

/** Make every split pane resizable: the divider sets the width of the source pane before it. */
export function initVizDivider() {
    document.querySelectorAll('.viz-divider').forEach(_initOneDivider);
    loadFSMPresets();
}

function _initOneDivider(divider) {
    const editorPane = divider.previousElementSibling;
    const container = divider.parentElement;

    divider.addEventListener('mousedown', (e) => {
        e.preventDefault();
        divider.classList.add('active');
        document.body.style.cursor = 'col-resize';
        document.body.style.userSelect = 'none';

        const onMouseMove = (ev) => {
            const rect = container.getBoundingClientRect();
            const x = ev.clientX - rect.left;
            const w = Math.max(250, Math.min(rect.width * 0.6, x));
            editorPane.style.width = `${w}px`;
        };

        const onMouseUp = () => {
            divider.classList.remove('active');
            document.body.style.cursor = '';
            document.body.style.userSelect = '';
            document.removeEventListener('mousemove', onMouseMove);
            document.removeEventListener('mouseup', onMouseUp);
        };

        document.addEventListener('mousemove', onMouseMove);
        document.addEventListener('mouseup', onMouseUp);
    });
}
