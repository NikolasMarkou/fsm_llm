// Roles on the monitor page (plan 32019baf step 27): every role surface draws only when the server sent a role,
// and every role text is escaped. The roleless SVG keeps its pinned sha1 (the same graph as stale_state.mjs `graph_unmoved`).
import { createHash } from 'node:crypto';
import { El, el, serve, sleep, out } from './stub.mjs';
import { state } from '../static/services/state.js';
import { renderGraph } from '../static/utils/graph.js';
import * as conv from '../static/pages/conversations.js';
import * as control from '../static/pages/control.js';
import * as visualizer from '../static/pages/visualizer.js';
import * as settings from '../static/pages/settings.js';
import * as dashboard from '../static/pages/dashboard.js';
import * as eventlog from '../static/pages/eventlog.js';

const HOSTILE = '<img onerror=x>';
const raw = html => html.includes('<img') || html.includes('<script');

// graph: the roleless graph keeps its bytes; a role node adds one pill and nothing else moves
const graph = nodes => ({
    nodes,
    edges: [{ from: 's', to: 'x', label: 'go' }, { from: 's', to: 'y' }, { from: 'x', to: 'x', label: 'loop' }, { from: 'x', to: 'z' }, { from: 'z', to: 'x' }, { from: 'y', to: 'z' }],
});
const plain = () => [{ id: 's', is_initial: true, label: 'S<b>' }, { id: 'x', description: 'a long description of the state' }, { id: 'y' }, { id: 'z', is_terminal: true }];
// one svg id: the marker id carries it, so the pinned hash and every comparison use `g-one`
const draw = g => { const svg = el('g-one'); svg.parentElement = { clientWidth: 800, clientHeight: 400 }; renderGraph('g-one', g); return [svg.innerHTML, svg.attrs.viewBox]; };
const [plainHtml, plainBox] = draw(graph(plain()));
const withRole = plain(); withRole[1].role = HOSTILE; withRole[2].role = 'writer';
const [roleHtml] = draw(graph(withRole));
const pills = html => [...html.matchAll(/<rect class="role-pill"/g)].length;
const rects = html => [...html.matchAll(/<rect class="node-rect[^>]*>/g)].map(m => m[0]);
const emptyRole = plain(); emptyRole[1].role = '';
const [emptyHtml] = draw(graph(emptyRole));
const graphOut = {
    sha1: createHash('sha1').update(plainHtml).digest('hex'),
    viewBox: plainBox,
    plain_pills: pills(plainHtml),
    empty_role_same: emptyHtml === plainHtml,
    pills: pills(roleHtml),
    boxes_same: JSON.stringify(rects(roleHtml)) === JSON.stringify(rects(plainHtml)),
    pill_text: roleHtml.includes('<text class="role-pill-text" x="') && roleHtml.includes('>writer<title>writer</title></text>'),
    hostile_escaped: roleHtml.includes('&lt;img onerror=\u2026') && !raw(roleHtml),
    hostile_title: roleHtml.includes('<title>&lt;img onerror=x&gt;</title>'),
};

// conversation detail and Control conv-card: a Role row/badge only with a role
conv.setDeps({});
state.instances = [{ instance_id: 'I', instance_type: 'fsm', label: 'L' }];
state.currentPage = 'control';
const base = { conversation_id: 'A', instance_id: 'I', current_state: 'live', is_terminal: false, message_history: [], context_data: {} };
async function detail(extra) {
    serve(() => ({ ...base, ...extra }));
    conv.showConversationInDrawer('I', 'A'); await sleep(20);
    return el('conv-detail').innerHTML;
}
const convPlain = await detail({});
const convRole = await detail({ role: HOSTILE });
async function cards(rows) {
    serve(url => url.endsWith('/conversations') ? rows : url.includes('/events') ? [] : { instance_id: 'I', status: 'running', label: 'L' });
    state.selectedDetailId = 'I'; state.selectedDetailType = 'fsm'; state.selectedConvId = null;
    await control.refreshDetailPanel('I', 'fsm'); await sleep(20);
    return el('ctrl-drawer-content').innerHTML;
}
const row = extra => ({ conversation_id: 'abcdefghijklmnop', current_state: 'live', is_terminal: false, message_history: [], ...extra });
const cardPlain = await cards([row({})]);
const cardRole = await cards([row({ role: HOSTILE })]);

// visualizer: the Roles tab and table follow the drawn FSM's roles
const roleTab = el('viz-roles-tab'), info = new El('info-tab');
let backToInfo = 0;   // switchVizDetail asks the button for its panel: the one signal the stub gives
info.closest = () => { backToInfo++; return null; };
roleTab.parentElement = { querySelector: () => info };
roleTab.style.display = 'none';
const body = el('viz-roles-body');
const vizBody = fsm => ({ nodes: [{ id: 's', is_initial: true }], edges: [], fsm });
const roleRow = { name: HOSTILE, persona: `${HOSTILE} be kind`, connection: 'fast', tools: ['a', '<script>t'], approval: 'none', scope: ['k'], max_seconds: 30 };
async function viz(fsm) { serve(() => vizBody(fsm)); await visualizer.visualizeGraph('fsm', { initial_state: 's' }); return { tab: roleTab.style.display, html: body.innerHTML }; }
const vizNone = await viz({ name: 'n' });
const vizRoles = await viz({ name: 'n', roles: [roleRow] });
const switchedBefore = backToInfo;
roleTab.classList.add('active');
const vizBack = await viz({ name: 'n' });

// settings: a card only with a catalog
async function card(caps) {
    serve(url => url === '/api/capabilities' ? caps : url === '/api/config' ? { refresh_interval: 1, max_events: 10, max_log_lines: 10, log_level: 'INFO' } : { monitor_version: '1' });
    await settings.loadSettings();
    return { display: el('set-roles').style.display, names: el('set-roles-names').textContent };
}
const cardNone = await card({ fsm: true });
const cardCatalog = await card({ fsm: true, roles: ['fast', `${HOSTILE}`] });
const cardManyNames = await card({ roles: Array.from({ length: 10 }, (_, i) => `c${i}`) });

// dashboard usage line and event log head: only with by_role
const m = { active_conversations: 0, total_events: 0, total_transitions: 0, total_errors: 0 };
const line = () => ({ display: el('m-role-usage').style.display, html: el('m-role-usage').innerHTML });
dashboard.updateMetrics({ ...m, usage: { calls: 1, total_tokens: 2, errors: 0 } });
const usagePlain = line();
dashboard.updateMetrics({ ...m, usage: { calls: 3, total_tokens: 9, errors: 0, by_role: { [HOSTILE]: { calls: 2, total_tokens: 5 }, '-': { calls: 1, total_tokens: 4 } } } });
const usageRole = line();
dashboard.updateMetrics({ ...m, usage: null });
const usageGone = line();
const logPage = usage => ({ conversation_id: 'abc', next_seq: null, usage, events: [{ seq: 1, ts: 't', type: 'turn/start', frame: 0, role: 'writer' }] });
async function head(usage) { serve(() => logPage(usage)); await eventlog.openEventLog('abc'); return el('eventlog-view').innerHTML; }
const logPlain = await head({ calls: 1, total_tokens: 2, errors: 0 });
const logRole = await head({ calls: 1, total_tokens: 2, errors: 0, by_role: { [HOSTILE]: { calls: 1, total_tokens: 2 } } });

out({
    graph: graphOut,
    conversation: { plain: convPlain.includes('Role:'), role: convRole.includes('<span class="key">Role:</span><span class="val"><span class="role-badge">&lt;img onerror=x&gt;</span>'), raw: raw(convRole) },
    card: { plain: cardPlain.includes('role-badge'), role: cardRole.includes('<span class="role-badge">&lt;img onerror=x&gt;</span>'), raw: raw(cardRole), state_kept: cardRole.includes('conv-state') },
    visualizer: {
        none: { tab: vizNone.tab, html: vizNone.html }, roles: { tab: vizRoles.tab, html: vizRoles.html, raw: raw(vizRoles.html) },
        back_to_info: { tab: vizBack.tab, html: vizBack.html, switched: [switchedBefore, backToInfo] },
    },
    settings: { none: cardNone, catalog: cardCatalog, many: cardManyNames, names_inner_html: el('set-roles-names').innerHTML },
    dashboard: { plain: usagePlain, role: usageRole, raw: raw(usageRole.html), gone: usageGone },
    eventlog: { plain: logPlain.includes('By role'), role: logRole.includes('By role: &lt;img onerror=x&gt; 1 calls, 2 tokens'), raw: raw(logRole) },
});
