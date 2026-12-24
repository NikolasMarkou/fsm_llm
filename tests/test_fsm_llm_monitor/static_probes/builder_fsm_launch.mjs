import { el, serve, sleep, out, draftReply } from './stub.mjs';
import { state } from '../static/services/state.js';
import * as builder from '../static/pages/builder.js';
// Launching a built FSM opens its conversation in the drawer, as the Launch modal does; a Reset or another page inside
// the 500 ms window cancels the move, and the button is free again in every case.
const fsm = { name: 'F', initial_state: 'a', states: { a: { id: 'a', description: 'd', purpose: 'p' } } };
let startBody = { conversation_id: 'conv-77' };
serve(url => {
    if (url === '/api/fsm/launch') return { instance_id: 'inst-1' };
    if (url === '/api/fsm/inst-1/start') return startBody;
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    return { session_id: 's', ...draftReply(fsm) };
});
const pages = [];
builder.setDeps({ showPage: p => pages.push(p), refreshInstances() {} });
async function run(start, during = () => {}) {
    startBody = start;
    state.selectedConvId = null; state.selectedConvInstanceId = null; state.currentPage = 'builder'; pages.length = 0;
    builder.startBuilderSession(); await sleep(30);
    builder.launchBuilderResult(); await sleep(30);
    during(); await sleep(620);
    return { disabled: el('builder-launch-btn').disabled, conv: state.selectedConvId, instance: state.selectedConvInstanceId, pages: [...pages] };
}
const withConversation = await run({ conversation_id: 'conv-77' });
const withoutConversation = await run({});
const reset = await run({ conversation_id: 'conv-77' }, () => builder.resetBuilder());
const navigated = await run({ conversation_id: 'conv-77' }, () => { state.currentPage = 'dashboard'; });
out({ withConversation, withoutConversation, reset, navigated });
