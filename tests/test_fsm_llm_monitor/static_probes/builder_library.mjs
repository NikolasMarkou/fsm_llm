// Plan 276ef57a step 8: Save to library in the Builder, the spec-only labels and the completed-build state.
import { el, serve, sleep, out } from './stub.mjs';
import * as builder from '../static/pages/builder.js';

const fsm = { name: 'My Bot', initial_state: 'a', states: { a: { id: 'a', description: 'd', purpose: 'p' } } };
const workflow = { name: 'W', initial_step_id: 's1', steps: { s1: { step_type: 'auto' } } };
const agent = { name: 'A', agent_type: 'react', tools: [{ name: 't', description: 'd' }], config: {} };

let cur, curType, extra, library, saveAnswer, libDelay = 0;
const calls = [];
serve(async url => {
    calls.push(url);
    if (url === '/api/library') { await sleep(libDelay); return library; }
    if (url === '/api/library#save') return saveAnswer;
    if (url === '/api/capabilities') return { agent_types: ['react'] };
    if (url === '/api/agent/types') return { agent_types: [] };
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    return {
        session_id: 's', response: 'done', internal_state: {}, is_complete: true, artifact: cur,
        artifact_json: JSON.stringify(cur), artifact_type: curType, is_valid: true, ...extra,
    };
});
// POST /api/library is told apart from GET by its method: wrap the stub fetch.
const inner = globalThis.fetch;
const posts = [];
globalThis.fetch = (url, opts) => {
    if (url === '/api/library' && opts?.method === 'POST') { posts.push(JSON.parse(opts.body)); return inner('/api/library#save', opts); }
    return inner(url, opts);
};
builder.setDeps({ showPage() {}, refreshInstances() {} });

const panel = el('builder-save-panel'), form = el('builder-save-form'), note = el('builder-save-note');
const status = el('builder-save-status'), saveBtn = el('builder-save-btn');
async function build(type, art, over = {}, lib = { fsms: [] }) {
    cur = art; curType = type; extra = over; library = lib; calls.length = 0; posts.length = 0;
    builder.resetBuilder();
    builder.startBuilderSession(); await sleep(40);
}
const view = () => ({
    panel: panel.style.display, form: form.style.display, note: note.textContent, noteShown: note.style.display,
    name: el('builder-save-name').value, overwrite: el('builder-save-overwrite').checked,
    libraryCalls: calls.filter(u => u === '/api/library').length,
});
const result = {};

// A valid FSM with a library: the form shows, the name is prefilled, the warnings and repair rounds show escaped.
await build('fsm', fsm, { runnable: true, validation_warnings: ['w1 <b>x</b>'], repair_rounds_used: 2 });
result.valid = { ...view(), notes: el('builder-result-notes').innerHTML, spec: el('builder-spec-note').style.display,
    launchDisabled: el('builder-launch-btn').disabled, inputArea: el('builder-input-area').style.display,
    status: el('builder-status').innerHTML };

// Save: the body names the artifact, the name and the overwrite flag (false until ticked).
saveAnswer = { name: 'my-bot', path: 'fsms/my-bot.json', warnings: ['State <i>a</i> is silent'] };
builder.saveBuilderToLibrary(); builder.saveBuilderToLibrary();            // a second click while the first is in flight
const during = saveBtn.disabled;
await sleep(30);
result.save = { posts: posts.length, body: posts[0], during, after: saveBtn.disabled, status: status.innerHTML };
el('builder-save-overwrite').checked = true;
el('builder-save-name').value = '  renamed  ';
posts.length = 0;
builder.saveBuilderToLibrary(); await sleep(30);
result.overwrite = { name: posts[0]?.name, overwrite: posts[0]?.overwrite };

// An existing name: the server text and the hint to tick Overwrite.
saveAnswer = { fail: 'an FSM named my-bot exists', status: 409 };
builder.saveBuilderToLibrary(); await sleep(30);
result.exists = { status: status.innerHTML };
saveAnswer = { fail: 'the FSM does not load: <script>', status: 400 };
builder.saveBuilderToLibrary(); await sleep(30);
result.refused = { status: status.innerHTML };

// An empty name and an open editor post nothing.
posts.length = 0;
el('builder-save-name').value = '   ';
builder.saveBuilderToLibrary(); await sleep(10);
const emptyName = { posts: posts.length, status: status.innerHTML };
el('builder-save-name').value = 'x';
builder.editBuilderResult();                                               // opens the editor
builder.saveBuilderToLibrary(); await sleep(10);
result.guards = { emptyName, editorOpen: { posts: posts.length, status: status.innerHTML } };
builder.editBuilderResult();                                               // closes it again (valid JSON)

// No library attached: GET answers 404, the form is hidden and the note says how to turn it on; no POST is made.
await build('fsm', fsm, { runnable: true }, { fail: 'library not configured', status: 404 });
result.no_library = { ...view(), posts: posts.length };

// The library lookup fails some other way: the form stays (the save answers for itself).
await build('fsm', fsm, { runnable: true }, { fail: 'library operation timed out', status: 504 });
result.lookup_failed = view();

// The save answers 404 (the library vanished): the panel turns into the note.
await build('fsm', fsm, { runnable: true });
saveAnswer = { fail: 'library not configured', status: 404 };
builder.saveBuilderToLibrary(); await sleep(30);
result.save_404 = { ...view(), status: status.innerHTML };

// An invalid FSM offers no save and asks nothing.
await build('fsm', fsm, { runnable: false, is_valid: false, validation_errors: ['bad'] });
result.invalid = view();

// A workflow and an agent are specs: Launch says so, no Python text anywhere, no save.
await build('workflow', workflow, { runnable: false });
builder.launchBuilderResult();
result.workflow = { ...view(), spec: el('builder-spec-note').textContent, specShown: el('builder-spec-note').style.display,
    launchDisabled: el('builder-launch-btn').disabled, title: el('builder-launch-btn').title,
    describedby: el('builder-launch-btn').attrs['aria-describedby'] ?? null,
    launchNote: el('builder-launch-note').textContent, status: el('builder-status').innerHTML };
await build('agent', agent, { runnable: false });
result.agent = { ...view(), spec: el('builder-spec-note').textContent, specShown: el('builder-spec-note').style.display,
    launchDisabled: el('builder-launch-btn').disabled, title: el('builder-launch-btn').title, launchNote: el('builder-launch-note').textContent };
// The same agent from a server that sends no `runnable` flag: still a spec.
await build('agent', agent, {});
result.agent_no_flag = { specShown: el('builder-spec-note').style.display };

// A finished build takes a change (D-064 of plan 276ef57a): the input stays with a refine prompt, a send posts to the
// same route, says it is refining while it runs, and the result is painted again.
await build('fsm', fsm, { runnable: true });
calls.length = 0;
const placeholder = el('builder-message-input').placeholder;
el('builder-message-input').value = 'more';
builder.sendBuilderMessage();
const refining = el('builder-status').innerHTML, whileSending = el('builder-message-input').disabled;
await sleep(10);
result.completed_send = { sends: calls.filter(u => u === '/api/builder/send').length, input: el('builder-input-area').style.display,
    placeholder, refining, whileSending, after: { disabled: el('builder-message-input').disabled, value: el('builder-message-input').value, panel: panel.style.display } };
// The refine reply repaints the result: the save name and the saved document are the refined ones.
cur = { ...fsm, name: 'Refined Bot' };
el('builder-message-input').value = 'rename it';
builder.sendBuilderMessage(); await sleep(30);
saveAnswer = { name: 'refined-bot', path: 'fsms/refined-bot.json', warnings: [] };
posts.length = 0;
builder.saveBuilderToLibrary(); await sleep(30);
result.refined_save = { name: el('builder-save-name').value, saved: posts[0]?.name, document: posts[0]?.fsm_json?.name };
builder.resetBuilder();
result.after_reset = el('builder-message-input').placeholder;

// A reset hides the panel and the notes of the old result, and a library lookup still in flight paints nothing.
await build('fsm', fsm, { runnable: true, validation_warnings: ['w'] });
builder.resetBuilder();
result.reset = { panel: panel.style.display, notes: el('builder-result-notes').innerHTML, spec: el('builder-spec-note').style.display };
cur = fsm; curType = 'fsm'; extra = { runnable: true }; library = { fsms: [] }; libDelay = 60;
builder.startBuilderSession(); await sleep(25);                           // complete, the lookup is pending
builder.resetBuilder(); await sleep(80);
result.late_lookup = { panel: panel.style.display };
// Step 16.4: a RUNNABLE workflow or agent is an executable document. It shows its steps or base from `body`, carries no
// spec label, saves with its kind and document, and says Launch is the library's (a click posts no launch).
libDelay = 0;                                                              // the last block left a slow lookup
const wfDoc = { schema: 'fsm-llm/executable', schema_version: '2.0', id: 'flow', name: 'Flow <i>1</i>',
    body: { initial_step_id: 'think', steps: { think: { type: 'ExecutableStep' }, done: { type: 'AutoStep' } } } };
const agentDoc = { schema: 'fsm-llm/executable', schema_version: '2.0', id: 'helper', name: 'Helper', body: { extends: 'plan_execute' } };
const docView = () => ({ ...view(), spec: el('builder-spec-note').style.display, launchDisabled: el('builder-launch-btn').disabled,
    title: el('builder-launch-btn').title, launchNote: el('builder-launch-note').textContent,
    noteShown: el('builder-launch-note').style.display, summary: el('builder-result-summary').innerHTML });
await build('workflow', wfDoc, { runnable: true });
result.doc_workflow = docView();
saveAnswer = { name: 'flow', path: 'executables/flow.json', warnings: ['w <b>'] };
builder.saveBuilderToLibrary(); await sleep(30);
result.doc_workflow_save = { posts: posts.length, body: posts[0], status: status.innerHTML };
builder.launchBuilderResult();
result.doc_workflow_click = el('builder-status').innerHTML;
await build('agent', agentDoc, { runnable: true });
result.doc_agent = docView();
const launchesBefore = calls.filter(u => u === '/api/agent/launch' || u === '/api/workflow/launch').length;
builder.launchBuilderResult(); await sleep(10);
result.doc_agent_click = { status: el('builder-status').innerHTML, form: el('builder-agent-launch-form').style.display,
    launches: calls.filter(u => u === '/api/agent/launch' || u === '/api/workflow/launch').length - launchesBefore };
saveAnswer = { fail: 'a agent named helper exists', status: 409 };
builder.saveBuilderToLibrary(); await sleep(30);
result.doc_agent_exists = { body: posts.at(-1), status: status.innerHTML };
// An invalid document offers no save even when the server calls it runnable (it never does), and a spec never saves.
await build('workflow', wfDoc, { runnable: true, is_valid: false, validation_errors: ['bad'] });
result.doc_invalid = view();
await build('agent', agentDoc, { runnable: false });
result.doc_spec = { ...view(), spec: el('builder-spec-note').style.display };
out(result);
