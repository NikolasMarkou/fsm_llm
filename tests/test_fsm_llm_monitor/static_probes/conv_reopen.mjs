import { el, serve, sleep, out } from './stub.mjs';
import { state } from '../static/services/state.js';
import * as conv from '../static/pages/conversations.js';

// Plan bae35b90 step 11 (e): with a send to C1 in flight, opening C2 and reopening C1 shows C1 (and selects it);
// the same view while the DOM already shows C1 is still left alone, so the optimistic bubble is not wiped.
globalThis.setInterval = () => 1;
globalThis.clearInterval = () => {};
globalThis.setTimeout = () => 1;
console.error = () => {};
const flush = async () => { for (let i = 0; i < 12; i++) await new Promise(r => setImmediate(r)); };
const history = { C1: [], C2: [] };
let reply;
const snapshot = id => ({ conversation_id: id, instance_id: 'I', current_state: `live-${id}`, is_terminal: false, message_history: history[id], context_data: {} });
serve((url, opts) => {
    if (opts?.method === 'POST') return new Promise(res => { reply = () => { history.C1 = [{ role: 'user', content: 'hello' }, { role: 'assistant', content: 'REPLY-C1' }]; res({ response: 'REPLY-C1', current_state: 'live-C1', is_terminal: false }); }; });
    return snapshot(url.split('/').pop());
});
conv.setDeps({});
state.instances = [{ instance_id: 'I', instance_type: 'fsm', label: 'L' }];
state.currentPage = 'control';
state.selectedDetailId = 'I'; state.selectedDetailType = 'fsm';
const shows = () => (el('conv-detail').innerHTML.match(/mono-id">([^<]*)</) || [])[1] ?? null;
const r = {};

conv.showConversationInDrawer('I', 'C1'); await flush();
r.opened = shows();
el('conv-message-input').value = 'hello';
const sent = conv.sendChatMessage(); await flush();

// the DOM already shows C1: a refresh during the send leaves it alone (and keeps C1 selected)
el('conv-detail').innerHTML = 'IN-FLIGHT-LOG';
await conv.showConversationDetail('C1'); await flush();
r.same_view_untouched = { detail: el('conv-detail').innerHTML, selected: state.selectedConvId };

// away to C2 and back to C1 while the send is out
conv.showConversationInDrawer('I', 'C2'); await flush();
r.on_c2 = { selected: state.selectedConvId, shows: shows() };
conv.showConversationInDrawer('I', 'C1'); await flush();
r.back_on_c1 = { selected: state.selectedConvId, shows: shows(), input_disabled: el('conv-message-input').disabled };

// a direct refresh for C1 (the WebSocket path) while C2 is on screen
conv.showConversationInDrawer('I', 'C2'); await flush();
state.selectedConvId = 'C2';
await conv.showConversationDetail('C1'); await flush();
r.direct_refresh = { selected: state.selectedConvId, shows: shows() };

reply(); await sent; await flush();
r.after_reply = { selected: state.selectedConvId, shows: shows(), reply_shown: el('conv-detail').innerHTML.includes('REPLY-C1'), input_disabled: el('conv-message-input').disabled };
out(r);
process.exit(0);
