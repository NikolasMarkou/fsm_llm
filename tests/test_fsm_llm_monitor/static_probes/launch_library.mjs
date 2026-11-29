// Plan 276ef57a step 8: the Library list of the FSM launch tab (list, empty states, Launch, Validate).
import { el, serve, sleep, out } from './stub.mjs';
import { state } from '../static/services/state.js';
import * as launch from '../static/pages/launch.js';

state.capabilities = { fsm: true, workflows: true, agents: true };
launch.setDeps({ showPage() {}, refreshInstances() {} });
const HOSTILE = '<img src=x onerror=alert(1)>';
let library, launchAnswer, validateAnswer, libDelay = 0;
const posts = [];
serve(async (url, opts) => {
    if (url === '/api/library') { const answer = library; await sleep(libDelay); return answer; }  // read at request time
    if (opts?.method === 'POST') {
        posts.push({ url, body: JSON.parse(opts.body) });
        if (url === '/api/fsm/launch') return launchAnswer;
        if (url === '/api/fsm/validate') return validateAnswer;
        return { conversation_id: 'c1' };
    }
    return {};
});
const box = el('launch-library-list'), result = el('launch-library-result');
const out_ = {};

// Rows: name, state count, a valid mark and the two buttons; a hostile name and description are escaped.
library = { fsms: [
    { name: 'greeter', states: 3, valid: true, mtime: 1, description: 'Says hello' },
    { name: HOSTILE, states: 0, valid: false, mtime: 2, description: HOSTILE },
] };
await launch.loadLibrary();
out_.rows = box.innerHTML;

// Not configured (404) and empty are lines of text, never an error.
library = { fail: 'library not configured', status: 404 };
await launch.loadLibrary();
out_.not_configured = box.innerHTML;
library = { fsms: [] };
await launch.loadLibrary();
out_.empty = box.innerHTML;
library = { fail: 'library operation timed out', status: 504 };
await launch.loadLibrary();
out_.failed = box.innerHTML;

// A slow older load never replaces the list of a newer one.
library = { fsms: [{ name: 'old', states: 1, valid: true, mtime: 1, description: '' }] }; libDelay = 60;
const slow = launch.loadLibrary();
await sleep(10);
library = { fsms: [{ name: 'new', states: 1, valid: true, mtime: 1, description: '' }] }; libDelay = 0;
await launch.loadLibrary(); await slow;
out_.newest_wins = box.innerHTML.includes('>new<') && !box.innerHTML.includes('>old<');

// Launch by name: the body carries library_name, the tab's model, temperature and label.
el('launch-fsm-model').value = 'm1'; el('launch-fsm-temp').value = '0.7'; el('launch-fsm-label').value = '';
launchAnswer = { instance_id: 'i1', label: 'greeter' };
const btn = { disabled: false, textContent: 'Launch', dataset: { name: 'greeter' } };
const launched = launch.doLaunchLibraryFSM(btn);
const during = btn.disabled;
await launched;
out_.launch = { posts: posts.map(p => [p.url, p.body]), during, afterReturn: btn.disabled, status: el('launch-fsm-status').innerHTML };
await sleep(560);
out_.launch.end = [btn.disabled, btn.textContent];

// A refused launch frees the button and says why.
posts.length = 0;
launchAnswer = { fail: 'Unknown FSM: <b>x</b>', status: 404 };
const btn2 = { disabled: false, textContent: 'Launch', dataset: { name: 'greeter' } };
await launch.doLaunchLibraryFSM(btn2);
out_.refused = { posts: posts.length, disabled: btn2.disabled, label: btn2.textContent, status: el('launch-fsm-status').innerHTML };
await launch.doLaunchLibraryFSM({ disabled: false, textContent: 'Launch', dataset: {} });   // no name: nothing is sent
out_.no_name = posts.length;

// Validate: the verdict lists errors and warnings, escaped; one request by name.
posts.length = 0;
validateAnswer = { is_valid: false, errors: ['State <u>a</u> has no terminal'], warnings: ['w1', 'w2'], info: [] };
const vbtn = { disabled: false, dataset: { name: 'greeter' } };
const validating = launch.validateLibraryFSM(vbtn);
const vduring = vbtn.disabled;
await validating;
out_.validate_bad = { posts: posts.map(p => [p.url, p.body]), during: vduring, after: vbtn.disabled, html: result.innerHTML };
validateAnswer = { is_valid: true, errors: [], warnings: [], info: [] };
await launch.validateLibraryFSM(vbtn);
out_.validate_ok = result.innerHTML;
validateAnswer = { fail: 'no FSM named greeter', status: 404 };
await launch.validateLibraryFSM(vbtn);
out_.validate_failed = result.innerHTML;
validateAnswer = { is_valid: false, errors: Array.from({ length: 25 }, (_, i) => `e${i}`), warnings: [] };
await launch.validateLibraryFSM(vbtn);
out_.validate_many = result.innerHTML;
out(out_);
