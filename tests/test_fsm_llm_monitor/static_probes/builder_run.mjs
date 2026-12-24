// Plan 6790f902 step 7: the Run panel of the Steps editor (pages/builder_steps_run.js) on the DOM stand-in.
import { el, serve, sleep, out } from './stub.mjs';
import * as steps from '../static/pages/builder_steps.js';
import * as builder from '../static/pages/builder.js';
import { state } from '../static/services/state.js';
import * as runModule from '../static/pages/builder_steps_run.js';

// The poll period (2 s) runs at 20 ms here; every shorter timer is real.
const realTimeout = globalThis.setTimeout;
globalThis.setTimeout = (f, ms, ...a) => realTimeout(f, ms >= 1000 ? 20 : ms, ...a);
const store = new Map();
globalThis.sessionStorage = { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)), removeItem: k => store.delete(k) };
state.currentPage = 'builder';

const catalog = { agents: [{ id: 'react', label: 'react', group: 'With tools', takes_tools: false, description: '' }], tools: [], tools_available: false };
const log = { runs: [], gets: [], cancels: 0, saves: 0 };
let polls = 0, cancelled = false;
const row = (id, status, reason, answer) => ({ id, status, reason, answer });
const bad = '<img src=x onerror=alert(1)>';
serve(async (url, opts) => {
    if (url === '/api/pipeline/catalog') return catalog;
    if (url === '/api/pipeline' && opts?.method === 'POST') { log.saves++; return { name: 'pipe', presets: [], warnings: [] }; }
    if (url === '/api/pipeline/run' && opts?.method === 'POST') { log.runs.push(JSON.parse(opts.body)); return { instance_id: 'inst-1', name: 'pipe', status: 'running' }; }
    if (url === '/api/pipeline/run/inst-1/cancel') { log.cancels++; cancelled = true; return { instance_id: 'inst-1', cancelled: true }; }
    if (url.startsWith('/api/pipeline/run/')) {
        const id = url.slice('/api/pipeline/run/'.length);
        log.gets.push(id);
        if (id === 'gone') return { fail: 'Instance gone not found', status: 404 };
        if (id === 'old') { await sleep(80); return { instance_id: 'old', name: 'pipe', status: 'running', steps: [row('OLD', 'running', null, null)], answer: null, error: null, budget: null }; }
        if (id === 'inst-2') return { instance_id: 'inst-2', name: 'pipe', status: 'completed', steps: [row('second', 'ok', null, 'done')], answer: 'done', error: null, budget: null };
        polls++;
        if (cancelled) return { instance_id: id, name: 'pipe', status: 'cancelled', steps: [row('a', 'ok', null, 'first answer'), row('b', 'aborted', 'cancelled', null)], answer: null, error: null, budget: null };
        return { instance_id: id, name: 'pipe', status: 'running', steps: [row(bad, 'ok', bad, `<b>${bad}</b>`), row('b', 'running', null, null), row('c', 'pending', null, null)], answer: null, error: null, budget: null };
    }
    throw new Error(`unexpected ${url}`);
});
const act = name => steps.onAction({ dataset: { steps: name } });
const view = () => el('steps-run-view').innerHTML;
const status = () => el('steps-run-status').innerHTML;
const result = {};
el('builder-steps').hidden = true; el('page-builder'); el('steps-open').hidden = true;

builder.setBuilderMode('steps');
await sleep(20);
const KEY = 'fsmMonitorPipelineRun:pipe';

// Run waits for a saved form: typing in the pipeline marks it unsaved, typing in the Run panel does not.
el('steps-name').value = 'pipe';
steps.onInput({ id: 'steps-name' });
result.unsaved = { run_disabled: el('steps-run-btn').disabled, hint: el('steps-run-hint').textContent, cancel_disabled: el('steps-cancel-btn').disabled };
act('run'); await sleep(10);
result.unsaved_posts = log.runs.length;
act('save'); await sleep(20);
steps.onInput({ id: 'steps-run-request' });
result.saved = { run_disabled: el('steps-run-btn').disabled, hint: el('steps-run-hint').textContent, dirty: steps.isDirty() };

// No request: nothing is posted. A blank model is not sent; a blank number is not sent.
act('run'); await sleep(10);
result.no_request = { posts: log.runs.length, status: status() };
el('steps-run-request').value = ' go on '; el('steps-run-model').value = '  '; el('steps-run-seconds').value = '30'; el('steps-run-tokens').value = '';
act('run'); act('run');                                         // a second click while the first is in flight
await sleep(5);
result.started = { posts: log.runs.length, body: log.runs[0], stored: store.get(KEY), run_disabled: el('steps-run-btn').disabled };
await sleep(25);

// A running run: the rows are escaped, the answer sits in a details, Cancel is live.
result.running = { view: view(), cancel_disabled: el('steps-cancel-btn').disabled, run_disabled: el('steps-run-btn').disabled };
const pollsSoFar = polls;  // how many fit in the wait is the machine's speed: never record the number
await sleep(50);
result.polling = pollsSoFar > 0 && polls > pollsSoFar;           // it keeps polling while running

// Cancel posts once and the button disables; the next poll shows the end and polling stops.
act('cancel'); act('cancel');
result.cancel_btn = el('steps-cancel-btn').disabled;
await sleep(80);
result.cancel = { posts: log.cancels, view: view(), cancel_disabled: el('steps-cancel-btn').disabled, run_disabled: el('steps-run-btn').disabled, status: status() };
const after = log.gets.length;
await sleep(120);
result.stopped = { extra_gets: log.gets.length - after, stored: store.get(KEY) };

// A reply for an older run is dropped: the slow `old` run was on show, then `inst-2` took the view.
store.set(KEY, 'old');
cancelled = false;
runModule.attachStored('pipe');                                  // old: reply in 80 ms
await sleep(10);
store.set(KEY, 'inst-2');
runModule.attachStored('pipe');
await sleep(150);
result.stale = { view: view(), has_old: view().includes('OLD') };

// A 404 clears the stored id and says so.
store.set(KEY, 'gone');
runModule.attachStored('pipe');
await sleep(30);
result.gone = { stored: store.get(KEY) ?? null, status: status(), view: view() };

// Leaving the Builder page stops the poll; coming back resumes it.
store.set(KEY, 'inst-1');
cancelled = false;
runModule.attachStored('pipe');
await sleep(60);
state.currentPage = 'dashboard';
await sleep(60);
const parked = log.gets.length;
await sleep(100);
const quiet = log.gets.length - parked;
state.currentPage = 'builder';
const back = Date.now();
builder.onShowBuilder();
await sleep(100);
// One poll loop runs again, never two: at most one poll per period of the time that really passed.
const again = log.gets.length - parked;
result.leave = { quiet, resumed: again > 0 && again <= (Date.now() - back) / 19 + 2 };

// No sessionStorage (a private window): a run still starts and polls, nothing is kept.
cancelled = true;
await sleep(60);                                                 // the run on show ends (cancelled)
globalThis.sessionStorage = { getItem() { throw new Error('off'); }, setItem() { throw new Error('off'); }, removeItem() { throw new Error('off'); } };
log.runs.length = 0;
act('run'); await sleep(60);
result.no_storage = { posts: log.runs.length, view: view().includes('CANCELLED') };
out(result);
