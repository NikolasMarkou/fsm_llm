import { el, serve, sleep, out } from './stub.mjs';
import { state } from '../static/services/state.js';
import * as control from '../static/pages/control.js';
import * as dashboard from '../static/pages/dashboard.js';
import * as conversations from '../static/pages/conversations.js';
import * as settings from '../static/pages/settings.js';

// The markup the pages share a helper for: the three pagers, the chat bubbles and LLM panels, the agent
// conversation cards and dividers, and the values Reset puts in the Settings form.
console.error = () => {};
globalThis.setInterval = () => 1;
const r = {};
const inst = (id, type = 'fsm') => ({ instance_id: id, instance_type: type, label: id, status: 'running' });
const pager = id => ({ html: el(id).innerHTML, shown: el(id).style.display });
const rows = (id, mark) => (el(id).innerHTML.match(new RegExp(mark, 'g')) || []).length;

// --- pagers: a move past either end does nothing, a move repaints the page and its buttons
state.instances = Array.from({ length: 30 }, (_, i) => inst(`I${i}`));
dashboard.renderInstanceGrid();
r.grid = { first: rows('instances-grid', 'instance-card') };
dashboard.instPagePrev();
dashboard.instPageNext(); dashboard.instPageNext(); dashboard.instPageNext();
r.grid.last = rows('instances-grid', 'instance-card');
r.grid.pager = pager('instances-pagination');

control.renderUnifiedTable();
r.table = { first: rows('ctrl-unified-body', '<tr ') };
control.ctrlPageNext(); control.ctrlPageNext();
r.table.last = rows('ctrl-unified-body', '<tr ');
r.table.pager = pager('ctrl-pagination');

serve(async () => Array.from({ length: 25 }, (_, i) => ({ item_type: 'agent_task', item_id: `a${i}`, instance_id: `a${i}`, status: 'running' })));
await dashboard.refreshActivityTable();
r.activity = { first: rows('activity-table-body', '<tr ') };
dashboard.activityPageNext(); dashboard.activityPageNext();
r.activity.last = rows('activity-table-body', '<tr ');
r.activity.pager = pager('activity-pagination');

// --- a conversation: its panels and the bubbles of a send
const conversation = {
    conversation_id: 'c1', instance_id: 'F1', current_state: 'a', state_description: 'A', is_terminal: false,
    message_history: [{ role: 'system', content: '**hi**' }, { role: 'user', content: '<b>' }],
    last_extraction: { k: 'v' }, last_response: { m: 'ok' }, transition_classification: { t: 1 },
};
serve(async url => (url.endsWith('/converse') ? { response: '*yo*', current_state: 'b' } : conversation));
state.currentPage = 'control';
state.instances = [inst('F1')];
conversations.showConversationInDrawer('F1', 'c1');
await sleep(20);
const detail = el('conv-detail').innerHTML;
r.panels = [...detail.matchAll(/panel-title-spaced">([^<(]+)/g)].map(m => m[1].trim());
r.panel = detail.match(/<div class="llm-data-panel extraction">/g)?.length ?? 0;
r.history = detail.slice(detail.indexOf('id="conv-chat-log">') + 'id="conv-chat-log">'.length);
el('conv-message-input').value = '<hi>';
await conversations.sendChatMessage();
r.sent = el('conv-chat-log').html.filter(h => !h.includes('typing'));

// --- an agent's conversation in the drawer
serve(async url => {
    if (url.endsWith('/status')) {
        return {
            status: 'running', agent_type: 'react', task: 't', conversation_log: [
                { type: 'start' }, { type: 'transition', source: 'a', target: 'think' },
                { type: 'error', error: '<boom>' }, { type: 'end', data: { done: 'y' } },
            ],
        };
    }
    return [];
});
state.instances = [inst('A1', 'agent')];
state.selectedConvId = null;
state.selectedDetailId = 'A1';
state.selectedDetailType = 'agent';
await control.refreshDetailPanel('A1', 'agent');
const agent = el('ctrl-drawer-content').innerHTML;
r.agent = agent.slice(agent.indexOf('<div class="chat-container"'));

// --- Reset puts the defaults back
for (const id of ['set-refresh', 'set-max-events', 'set-max-logs', 'set-level']) el(id).value = 'x';
el('set-internal-keys').checked = true;
el('set-auto-scroll').checked = false;
settings.resetSettings();
r.reset = ['set-refresh', 'set-max-events', 'set-max-logs', 'set-level'].map(id => el(id).value)
    .concat(el('set-internal-keys').checked, el('set-auto-scroll').checked);
out(r);
process.exit(0);
