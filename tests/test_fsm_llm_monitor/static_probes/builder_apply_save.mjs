import { el, serve, sleep, out, draftReply } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
// Edit JSON then Apply keeps the Save panel right: an FSM always has one (a draft with errors is refused with the reason and
// a Save anyway), a workflow only while it is valid; the server judges the edit.
const fsm = { name: 'My Bot', initial_state: 'a', states: { a: { id: 'a', description: 'd', purpose: 'p' } } };
const fixed = { ...fsm, name: 'Fixed Bot' };
const workflow = { name: 'W', initial_step_id: 's1', steps: { s1: { step_type: 'auto' } } };
let cur, curType, valid = true;
serve(async (url, opts) => {
    if (url === '/api/builder/command') return draftReply(JSON.parse(opts.body).args.document, curType, valid, 2);
    if (url === '/api/library') return { fsms: [] };
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    return { session_id: 's', ...draftReply(cur, curType, valid) };
});
builder.setDeps({ showPage() {}, refreshInstances() {} });
const panel = el('builder-save-panel'), form = el('builder-save-form');
async function build(type, art, ok) {
    cur = art; curType = type; valid = ok;
    builder.resetBuilder();
    builder.startBuilderSession(); await sleep(40);
}
async function apply(doc, ok) {
    valid = ok;
    builder.editBuilderResult();
    el('builder-result-edit').value = JSON.stringify(doc);
    builder.editBuilderResult(); await sleep(40);
}
const view = () => ({ panel: panel.style.display, form: form.style.display, name: el('builder-save-name').value });
const r = {};

await build('fsm', fsm, false);
r.invalidFirst = view();
await apply(fixed, true);
r.invalidThenApplied = view();

await build('fsm', fsm, true);
r.validFirst = view();
el('builder-save-status').innerHTML = 'Saved as my-bot';
await apply(fixed, true);
r.validThenApplied = { ...view(), status: el('builder-save-status').innerHTML };

await build('workflow', workflow, false);
r.specFirst = view();
await apply({ ...workflow, name: 'W2' }, false);
r.specThenApplied = view();

await build('workflow', workflow, true);
await apply({ ...workflow, name: 'W3' }, true);
r.runnableWorkflowApplied = view();
out(r);
setTimeout(() => process.exit(0), 100);
