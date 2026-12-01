import { el, serve, out } from './stub.mjs';
import { state } from '../static/services/state.js';
import * as control from '../static/pages/control.js';

// Plan bae35b90 step 11 (a, b): the Control table. (a) the filter chip counts read the UNFILTERED list, so an
// instance of another type changes them while the filtered hash stands still; (b) the rows of the last
// WebSocket update are painted when the page is shown, not only after the REST fetch is back.
globalThis.setTimeout = () => 1;
globalThis.clearTimeout = () => {};
console.error = () => {};
const flush = async () => { for (let i = 0; i < 12; i++) await new Promise(r => setImmediate(r)); };

const mkChip = f => { const cl = new Set(); return { textContent: '', getAttribute: k => (k === 'data-filter' ? f : null), classList: { add: c => cl.add(c), remove: c => cl.delete(c), contains: c => cl.has(c) } }; };
const chips = ['all', 'fsm', 'workflow', 'agent'].map(mkChip);
document.querySelectorAll = sel => (sel === '#ctrl-filter-chips .filter-chip' ? chips : []);
const chipText = f => chips.find(c => c.getAttribute('data-filter') === f).textContent;
const inst = (id, type) => ({ instance_id: id, instance_type: type, label: id, status: 'running' });
const body = () => el('ctrl-unified-body').innerHTML;
const r = {};

// (a) a type filter is active; an agent is launched (the list, not the filtered rows, changes)
state.instances = [inst('F1', 'fsm'), inst('W1', 'workflow')];
control.filterControlInstances('fsm', chips[1]);
r.a_before = { all: chipText('all'), fsm: chipText('fsm'), agent: chipText('agent') };
state.instances = [inst('F1', 'fsm'), inst('W1', 'workflow'), inst('A1', 'agent')];
control.renderUnifiedTable();
r.a_after_launch = { all: chipText('all'), fsm: chipText('fsm'), agent: chipText('agent'), rows_unchanged: body().includes('F1') && !body().includes('A1') };
state.instances = [inst('F1', 'fsm')];
control.renderUnifiedTable();
r.a_after_destroy = { all: chipText('all'), workflow: chipText('workflow'), agent: chipText('agent') };

// (b) the page is shown with rows already in state.instances (WS) and the REST fetch still out
control.filterControlInstances('all', chips[0]);   // clears the hash and the table
el('ctrl-unified-body').innerHTML = '';
state.instances = [inst('WSROW', 'fsm')];
state.selectedDetailId = null;
let release;
const held = new Promise(res => { release = res; });
let fetches = 0;
serve(async url => { if (url === '/api/instances') { fetches++; await held; return [inst('RESTROW', 'fsm')]; } return []; });
const shown = control.refreshControlCenter();
await flush();
r.b_before_fetch = { fetches, ws_row_painted: body().includes('WSROW'), rest_row_painted: body().includes('RESTROW') };
release(); await shown;
r.b_after_fetch = { ws_row: body().includes('WSROW'), rest_row: body().includes('RESTROW') };
out(r);
process.exit(0);
