import { el, serve, sleep, out } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
// Plan bae35b90 step 12 (b): Edit JSON then Apply re-offers the Save panel (D-002 Q4). A first build that was invalid
// hides it; a hand fix leaves validity unknown, so the panel is offered and the save route validates.
const fsm = { name: 'My Bot', initial_state: 'a', states: { a: { id: 'a', description: 'd', purpose: 'p' } } };
const fixed = { ...fsm, name: 'Fixed Bot' };
const workflow = { name: 'W', initial_step_id: 's1', steps: { s1: { step_type: 'auto' } } };
let cur, curType, extra = {};
serve(async url => {
    if (url === '/api/library') return { fsms: [] };
    if (url === '/api/capabilities') return { agent_types: ['react'] };
    if (url === '/api/agent/types') return { agent_types: [] };
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    return { session_id: 's', response: 'done', internal_state: {}, is_complete: true, artifact: cur, artifact_json: JSON.stringify(cur), artifact_type: curType, is_valid: true, ...extra };
});
builder.setDeps({ showPage() {}, refreshInstances() {} });
const panel = el('builder-save-panel'), form = el('builder-save-form');
async function build(type, art, over = {}) {
    cur = art; curType = type; extra = over;
    builder.resetBuilder();
    builder.startBuilderSession(); await sleep(40);
}
async function apply(doc) {
    builder.editBuilderResult();
    el('builder-result-edit').value = JSON.stringify(doc);
    builder.editBuilderResult(); await sleep(40);
}
const view = () => ({ panel: panel.style.display, form: form.style.display, name: el('builder-save-name').value });
const r = {};

await build('fsm', fsm, { is_valid: false, runnable: false, validation_errors: ['bad'] });
r.invalidFirst = view();
await apply(fixed);
r.invalidThenApplied = view();

await build('fsm', fsm, { runnable: true });
r.validFirst = view();
el('builder-save-status').innerHTML = 'Saved as my-bot';
await apply(fixed);
r.validThenApplied = { ...view(), status: el('builder-save-status').innerHTML };

await build('workflow', workflow, { is_valid: false, runnable: false, validation_errors: ['bad'] });
r.specFirst = view();
await apply({ ...workflow, name: 'W2' });
r.specThenApplied = view();

await build('workflow', workflow, { runnable: true });
await apply({ ...workflow, name: 'W3' });
r.runnableWorkflowApplied = view();
out(r);
setTimeout(() => process.exit(0), 100);
