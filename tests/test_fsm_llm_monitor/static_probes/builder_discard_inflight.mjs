import { el, serve, sleep, out } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
// Plan bae35b90 step 12 (c): a refine of a finished plain build is a request in flight on its session, so Reset or a
// new start frees that session on the server; with nothing in flight a finished plain build stays (D-052 of plan 030aea07).
const deletes = [];
let n = 0, hang = true, signal = null;
const fsm = { name: 'B', initial_state: 'a', states: { a: { id: 'a', description: 'd', purpose: 'p' } } };
serve((url, opts) => {
    if (opts?.method === 'DELETE') { deletes.push(url); return { deleted: true }; }
    if (url === '/api/builder/send') {
        signal = opts.signal;
        return new Promise((_, reject) => signal.addEventListener('abort', () => reject(new Error('aborted'))));
    }
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    if (url === '/api/library') return { fsms: [] };
    return { session_id: `s${++n}`, response: 'done', internal_state: {}, is_complete: true, artifact: fsm, artifact_json: JSON.stringify(fsm), artifact_type: 'fsm', is_valid: true, runnable: true };
});
builder.setDeps({ showPage() {}, refreshInstances() {} });
async function finished() { builder.resetBuilder(); deletes.length = 0; builder.startBuilderSession(); await sleep(40); }
async function refine() { el('builder-message-input').value = 'make it better'; builder.sendBuilderMessage(); await sleep(20); }
const r = {};

await finished();
await refine();
builder.resetBuilder(); await sleep(20);
r.resetDuringRefine = { deletes: [...deletes], aborted: signal.aborted };

await finished();
await refine();
builder.startBuilderSession(); await sleep(40);
r.startDuringRefine = { deletes: [...deletes], aborted: signal.aborted };

await finished();
builder.resetBuilder(); await sleep(20);
r.resetIdle = { deletes: [...deletes] };

await finished();
builder.startBuilderSession(); await sleep(40);
r.startIdle = { deletes: [...deletes] };

out(r);
setTimeout(() => process.exit(0), 100);
