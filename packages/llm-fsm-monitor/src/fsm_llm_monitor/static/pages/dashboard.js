// FSM-LLM Monitor — Dashboard Page

import { state, scheduleRefresh } from '../services/state.js';
import { fetchJson } from '../services/api.js';
import { $, esc, statusBadge, hashInstances, showToast, levelClass, pager, setHtmlIfChanged } from '../utils/dom.js';
import { formatTime, relativeTime, formatNumber } from '../utils/format.js';

// --- Instance Grid State ---
const _instPager = pager(12, 'inst-page', () => _getFilteredInstances().length, () => { _lastInstancesHash = ''; renderInstanceGrid(); });
let _instSearch = '';
let _lastInstancesHash = '';

// --- Activity Table State ---
let _actShowEnded = false;
const _actPager = pager(20, 'activity-page', () => _getFilteredActivity().length, () => _renderActivityTable());
let _actSearch = '';
let _actData = [];

// Exposed for WS + external use
export let navigateToInstance;

export function setNavigateToInstance(fn) {
    navigateToInstance = fn;
}

// --- Metrics ---

export function updateMetrics(m) {
    const set = (id, v) => { const el = $(id); if (el) el.textContent = formatNumber(v); };
    set('m-active-convs', m.active_conversations);
    set('m-active-agents', m.active_agents || 0);
    set('m-events', m.total_events);
    set('m-transitions', m.total_transitions);
    set('m-errors', m.total_errors);

    // LLM usage tiles appear once an interface reports a meter (an object without one reports none).
    const usageRow = $('m-usage-row');
    if (usageRow) usageRow.style.display = m.usage ? '' : 'none';
    if (m.usage) {
        set('m-llm-calls', m.usage.calls);
        set('m-llm-tokens', m.usage.total_tokens);
        set('m-llm-errors', m.usage.errors);
    }

    const errorsCard = $('m-errors-card');
    if (errorsCard) errorsCard.classList.toggle('has-errors', m.total_errors > 0);
}

// --- Events ---

export function updateEvents(events) {
    const log = $('event-log');
    if (!log) return;
    const emptyHint = $('event-empty');
    if (emptyHint) emptyHint.remove();

    let html = '';
    for (const e of events) {
        const ts = formatTime(e.timestamp);
        const level = levelClass(e.level || 'INFO');
        const evType = String(e.event_type || '');
        const cat = evType.includes('transition') ? ' transition' : evType.includes('conversation') ? ' conversation' : '';
        const cid = e.conversation_id ? `<span class="conv-id">${esc(String(e.conversation_id).substring(0, 8))}</span>` : '';
        html += `<div class="entry ${level}${cat}"><span class="ts">${esc(ts)}</span>${cid}<span class="type">${esc(e.event_type)}</span><span class="msg">${esc(e.message)}</span></div>`;
    }
    log.insertAdjacentHTML('afterbegin', html);
    while (log.children.length > 50) log.removeChild(log.lastChild);
}

// --- Instance Grid ---

function _getFilteredInstances() {
    if (!_instSearch) return state.instances;
    const q = _instSearch.toLowerCase();
    return state.instances.filter(inst =>
        (inst.label || inst.instance_id).toLowerCase().includes(q) ||
        inst.instance_type.toLowerCase().includes(q)
    );
}

export function renderInstanceGrid() {
    const grid = $('instances-grid');
    const empty = $('instances-empty');
    const paginationEl = $('instances-pagination');
    const titleEl = $('instances-title-count');
    if (!grid) return;

    const hash = hashInstances(state.instances);
    if (hash === _lastInstancesHash && !_instSearch) return;
    _lastInstancesHash = hash;

    const filtered = _getFilteredInstances();
    if (titleEl) titleEl.textContent = filtered.length;

    if (filtered.length === 0) {
        setHtmlIfChanged(grid, '');
        if (empty) empty.style.display = 'block';
        if (paginationEl) paginationEl.style.display = 'none';
        return;
    }
    if (empty) empty.style.display = 'none';

    let html = '';
    for (const inst of _instPager.slice(filtered)) {
        const typeClass = `type-${_INSTANCE_TYPES.includes(inst.instance_type) ? inst.instance_type : 'fsm'}`;
        html += `<div class="instance-card ${typeClass}" role="button" tabindex="0" aria-label="Open ${esc(inst.label || inst.instance_id)} in Control Center" data-action="navigate-instance" data-instance-id="${esc(inst.instance_id)}" data-instance-type="${esc(inst.instance_type)}">`;
        html += `<div class="inst-label">${esc(inst.label || inst.instance_id)}</div>`;
        html += `<div class="flex-between">`;
        html += `<div class="inst-type">${esc(inst.instance_type)}</div>`;
        html += `<div class="inst-status">${statusBadge(inst.status)}</div>`;
        html += `</div>`;
        let extra = '';
        if (inst.instance_type === 'fsm' && inst.conversation_count !== undefined) {
            extra = `${inst.conversation_count} conversation${inst.conversation_count !== 1 ? 's' : ''}`;
        } else if (inst.instance_type === 'agent' && inst.agent_type) {
            extra = inst.agent_type;
        }
        if (extra || inst.created_at) {
            html += `<div class="text-small-dim">`;
            html += `<span>${esc(extra)}</span>`;
            if (inst.created_at) html += `<span>${esc(relativeTime(inst.created_at))}</span>`;
            html += `</div>`;
        }
        html += `</div>`;
    }
    if (setHtmlIfChanged(grid, html)) _instPager.paint(paginationEl, filtered.length);
}

export function instPagePrev() { _instPager.prev(); }

export function instPageNext() { _instPager.next(); }

export function onInstSearchInput() {
    _instSearch = $('inst-search')?.value || '';
    _instPager.reset();
    _lastInstancesHash = '';
    scheduleRefresh('inst-search', renderInstanceGrid, 250);
}

const _LOADING = '<div class="loading-spinner">Loading instances...</div>';
let _instanceRequest = 0;
// The spinner is for the first load only (`data-loaded` on the list, so a fresh page starts without it):
// on a poll of an empty monitor it was written and cleared every 10 seconds, a flash.

export async function refreshInstances() {
    const mine = ++_instanceRequest;
    const grid = $('instances-grid');
    if (grid && !grid.dataset.loaded && state.instances.length === 0 && !grid.innerHTML) grid.innerHTML = _LOADING;
    try {
        const items = await fetchJson('/api/instances');
        if (mine !== _instanceRequest) return;
        state.instances = items;
        if (grid) grid.dataset.loaded = '1';
        renderInstanceGrid();
    } catch (e) {
        if (mine !== _instanceRequest) return;
        console.error('refreshInstances:', e);
        showToast('Failed to refresh instances', 'error');
    } finally {
        // The latest request ends the spinner on every outcome (the hash early return of
        // the render leaves it behind on an empty monitor); a superseded one leaves it to the latest.
        if (mine === _instanceRequest && grid && grid.innerHTML === _LOADING) grid.innerHTML = '';
    }
}

// --- Activity Table ---

const _TYPE_LABELS = { fsm_conversation: 'FSM', agent_task: 'Agent' };
const _INSTANCE_TYPES = ['fsm', 'agent'];

export function toggleActivityEnded() {
    _actShowEnded = !_actShowEnded;
    const btn = $('activity-toggle-ended');
    if (btn) btn.textContent = _actShowEnded ? 'Hide ended' : 'Show ended';
    _actPager.reset();
    refreshActivityTable();
}

export function onActivitySearchInput() {
    _actSearch = $('activity-search')?.value || '';
    _actPager.reset();
    scheduleRefresh('activity-search', _renderActivityTable, 250);
}

export function activityPagePrev() { _actPager.prev(); }

export function activityPageNext() { _actPager.next(); }

function _getFilteredActivity() {
    let items = _actData;
    if (!_actShowEnded) items = items.filter(a => !a.is_terminal);
    if (_actSearch) {
        const q = _actSearch.toLowerCase();
        items = items.filter(a =>
            (a.label || a.item_id || '').toLowerCase().includes(q) ||
            (a.current_step || '').toLowerCase().includes(q) ||
            (a.detail || '').toLowerCase().includes(q) ||
            (a.item_type || '').toLowerCase().includes(q)
        );
    }
    return items;
}

function _renderActivityTable() {
    const body = $('activity-table-body');
    const empty = $('activity-empty');
    const countEl = $('activity-title-count');
    const pagEl = $('activity-pagination');
    if (!body) return;

    const filtered = _getFilteredActivity();
    if (countEl) countEl.textContent = filtered.length;

    if (filtered.length === 0) {
        setHtmlIfChanged(body, '');
        if (empty) empty.style.display = 'block';
        if (pagEl) pagEl.style.display = 'none';
        return;
    }
    if (empty) empty.style.display = 'none';

    let rows = '';
    for (const a of _actPager.slice(filtered)) {
        const typeKey = a.item_type === 'agent_task' ? 'agent' : 'fsm';
        const typeDot = `<span class="type-dot type-${typeKey}"></span>`;
        const typeLabel = _TYPE_LABELS[a.item_type] || a.item_type || '';
        const badge = a.is_terminal ? 'badge-ended' : 'badge-active';
        const statusLabel = a.is_terminal ? (a.status === 'failed' ? 'FAILED' : 'ENDED') : String(a.status || 'unknown').toUpperCase();
        const itemId = String(a.item_id || '');

        let action = '';
        if (a.instance_id || a.item_type === 'fsm_conversation') {
            action = ` role="button" tabindex="0" aria-label="Open ${esc(a.label || itemId)}" data-action="activity-row-click" data-item-type="${esc(a.item_type)}" data-instance-id="${esc(a.instance_id)}" data-item-id="${esc(itemId)}"`;
        }

        rows += `<tr class="clickable-row"${action}>`;
        rows += `<td>${typeDot}${esc(typeLabel)}</td>`;
        rows += `<td class="cell-truncate" title="${esc(itemId)}">${esc(a.label || itemId.substring(0, 12))}</td>`;
        rows += `<td>${esc(a.current_step || '')}</td>`;
        rows += `<td class="cell-truncate text-dim">${esc(a.detail || '')}</td>`;
        rows += `<td><span class="badge ${badge}${a.status === 'failed' ? ' badge-failed' : ''}">${esc(statusLabel)}</span></td>`;
        rows += `</tr>`;
    }
    if (setHtmlIfChanged(body, rows)) _actPager.paint(pagEl, filtered.length);
}

export async function refreshActivityTable() {
    const body = $('activity-table-body');
    if (body && !body.dataset.loaded && _actData.length === 0 && !body.innerHTML) {
        body.innerHTML = '<tr><td colspan="5"><div class="loading-spinner">Loading activity...</div></td></tr>';
    }
    try {
        _actData = await fetchJson('/api/activity');
        if (body) body.dataset.loaded = '1';
        _renderActivityTable();
    } catch (e) {
        console.error('refreshActivityTable:', e);
        if (body && _actData.length === 0 && body.querySelector('.loading-spinner')) body.innerHTML = '';
        showToast(`Failed to refresh activity: ${e.message}`, 'error');
    }
}
