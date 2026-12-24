import { el, serve, sleep, out, draftReply } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
// A malformed document (the server adopts any object as a draft that is not valid) never throws in the result summary or
// the summary cards; the readable parts are still painted.
let cur, curType;
serve((url, opts) => {
    if (url === '/api/builder/command') return draftReply(JSON.parse(opts.body).args.document, curType, false, 2);
    if (url.startsWith('/api/fsm/visualize')) return { fail: 'failed to parse FSM definition' };
    return { session_id: 's', ...draftReply(cur, curType, false) };
});
builder.setDeps({ showPage() {}, refreshInstances() {} });
const summary = () => el('builder-result-summary').innerHTML;
const attempt = fn => { try { fn(); return null; } catch (e) { return String(e.message); } };
async function build(type, art) {
    cur = art; curType = type;
    builder.resetBuilder();
    builder.startBuilderSession(); await sleep(30);
}
async function apply(doc) {
    builder.editBuilderResult();                     // open the editor
    el('builder-result-edit').value = JSON.stringify(doc);
    const threw = attempt(() => builder.editBuilderResult());
    await sleep(30);
    return threw;
}
const r = {};

// A build whose result holds a null state and a state with a non-list `transitions`.
await build('fsm', { name: 'Bad', initial_state: 's1', states: { s1: null, s2: { transitions: 5 } } });
r.fsmBuild = { status: el('builder-status').innerHTML, summary: summary() };

// A hand edit of a valid build into the same shape.
await build('fsm', { name: 'Ok', initial_state: 'a', states: { a: { id: 'a' } } });
r.fsmApply = { threw: await apply({ name: 'Hand', initial_state: 's1', states: { s1: null } }), summary: summary(), status: el('builder-status').innerHTML };

// An agent document whose options are no object.
await build('agent', { name: 'A', body: { extends: 'react' } });
r.agentApply = { threw: await apply({ name: 'A2', body: { extends: 'react', options: [] } }), summary: summary(), cards: el('builder-design-cards').innerHTML };
out(r);
setTimeout(() => process.exit(0), 100);
