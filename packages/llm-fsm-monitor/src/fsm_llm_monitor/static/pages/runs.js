// FSM-LLM Monitor: the runs of the event log (read only: names, ids, codes and counts)

import { fetchJson } from '../services/api.js';
import { $, esc } from '../utils/dom.js';

const names = list => list.map(n => esc(n)).join(', ');

const notice = n => `${esc(n.notice)} (${esc(n.source)}): ${esc(n.sent)} sent, ${esc(n.delivered)} delivered`;

function _team(run) {
    const parts = run.members.length ? [`members: ${names(run.members)}`] : [];
    for (const [buffer, keys] of Object.entries(run.memory)) parts.push(`${esc(buffer)}: ${names(keys)}`);
    return parts.join('<br>');
}

function _links(run) {
    const parts = run.parent ? [`spawned by ${esc(run.parent)}`] : [];
    if (run.children.length) parts.push(`spawned ${names(run.children)}`);
    return parts.join('<br>');
}

const _row = run => `<tr><td>${esc(run.handle)}</td><td>${esc(run.executable ?? '')}</td>`
    + `<td>${esc(run.status ?? '')}${run.reason ? ` (${esc(run.reason)})` : ''}${run.damaged ? ' (damaged log)' : ''}</td>`
    + `<td>${esc(run.waiting ?? '')}</td><td>${esc(run.state ?? '')}</td><td>${_links(run)}</td>`
    + `<td>${run.notices.map(notice).join('<br>')}</td><td>${_team(run)}</td></tr>`;

// Bumped by every load: a reply that is not the latest is dropped, never painted.
let _token = 0;

export async function loadRuns() {
    const panel = $('runs-panel');
    const view = $('runs-view');
    if (!panel || !view) return;
    const token = ++_token;
    try {
        const data = await fetchJson('/api/runs');
        const rows = data.runs.map(_row);
        if (token !== _token) return;
        panel.style.display = '';
        view.innerHTML = rows.length
            ? `<table class="viz-trans-table"><thead><tr><th>run</th><th>executable</th><th>status</th><th>waits for</th><th>state</th><th>links</th><th>notices</th><th>team</th></tr></thead><tbody>${rows.join('')}</tbody></table>${data.truncated ? '<div class="text-small-dim">The first logs only</div>' : ''}`
            : '<span class="text-dim">No runs in this event log</span>';
    } catch (e) {
        if (token !== _token) return;
        // 404: the monitor was started without an event log, so there is no panel
        panel.style.display = e.status === 404 ? 'none' : '';
        view.innerHTML = e.status === 404 ? '' : `<span class="error-message">${esc(e.message)}</span>`;
    }
}
