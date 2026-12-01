import { el, serve, sleep, out } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
// Plan bae35b90 step 12 (a): a malformed artifact (an invalid build, a hand edit) never throws in the result summary
// or in the agent tool stubs; the readable parts are still painted.
let cur, curType, launchBody = null;
serve((url, opts) => {
    if (url === '/api/agent/types') return { agent_types: [{ id: 'react', name: 'react', launchable: true, needs_tools: false, takes_tools: true, tool_names: [], drawable: true }] };
    if (url === '/api/capabilities') return { agent_types: ['react'] };
    if (url === '/api/agent/launch') { launchBody = JSON.parse(opts.body); return {}; }
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    return { session_id: 's', response: 'done', internal_state: {}, is_complete: true, artifact: cur, artifact_json: JSON.stringify(cur), artifact_type: curType, is_valid: false, validation_errors: ['bad'] };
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
    return attempt(() => builder.editBuilderResult());
}
const r = {};

// A build whose result holds a null state and a state with a non-list `transitions`.
await build('fsm', { name: 'Bad', initial_state: 's1', states: { s1: null, s2: { transitions: 5 } } });
r.fsmBuild = { status: el('builder-status').innerHTML, summary: summary() };

// A hand edit of a valid build into the same shape.
await build('fsm', { name: 'Ok', initial_state: 'a', states: { a: { id: 'a' } } });
r.fsmApply = { threw: await apply({ name: 'Hand', initial_state: 's1', states: { s1: null } }), summary: summary(), status: el('builder-status').innerHTML };

// Workflow: `steps` that is a string, an array or null is no step table.
await build('workflow', { name: 'W', initial_step_id: 's1', steps: { s1: { step_type: 'auto' } } });
r.wfString = { threw: await apply({ name: 'W2', initial_step_id: 's1', steps: 'x' }), summary: summary() };
r.wfArray = { threw: await apply({ name: 'W3', steps: [1, 2] }), summary: summary() };
r.wfNull = { threw: await apply({ name: 'W4', steps: null }), summary: summary() };
r.wfOk = { threw: await apply({ name: 'W5', initial_step_id: 's1', steps: { s1: {}, s2: {} } }), summary: summary() };

// Agent: `tools` that is a plain object, or a list with a null element.
await build('agent', { name: 'A', agent_type: 'react', tools: [{ name: 't', description: 'd' }], config: {} });
r.agentObject = { threw: await apply({ name: 'A2', agent_type: 'react', tools: {} }), summary: summary() };
r.agentLaunchObject = { threw: attempt(() => builder.launchBuilderResult()), form: el('builder-agent-launch-form').style.display };
r.agentNull = { threw: await apply({ name: 'A3', agent_type: 'react', tools: [null, { name: 't1', description: 'd1' }, 7] }), summary: summary() };
launchBody = null;
el('builder-agent-launch-form').style.display = 'none';
r.agentNullFirst = { threw: attempt(() => builder.launchBuilderResult()), form: el('builder-agent-launch-form').style.display };
el('builder-agent-task').value = 'task';
r.agentNullSecond = { threw: attempt(() => builder.launchBuilderResult()) };
await sleep(40);
r.agentNullSecond.tools = launchBody?.tools ?? null;
await sleep(520);
out(r);
setTimeout(() => process.exit(0), 100);
