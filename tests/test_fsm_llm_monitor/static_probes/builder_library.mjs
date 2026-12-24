// Save to library in the Builder (always the `save` command of the session), the note of a draft that is not valid, Launch per
// kind and the refine of a finished build. Every reply has the shape of `design_wire.design_body`.
import { el, serve, sleep, out, draftReply } from './stub.mjs';
import * as builder from '../static/pages/builder.js';

const fsm = { name: 'My Bot', initial_state: 'a', states: { a: { id: 'a', description: 'd', conversation: { purpose: 'p' } } } };
const wfDoc = { schema: 'fsm-llm/executable', schema_version: '2.0', id: 'flow', name: 'Flow <i>1</i>',
    body: { fsm: { initial_state: 'think', states: { think: { id: 'think' }, done: { id: 'done' } } } } };
const agentDoc = { schema: 'fsm-llm/executable', schema_version: '2.0', id: 'helper', name: 'Helper', body: { extends: 'plan_execute' } };

let cur, curType, valid, extra, library, saveAnswer, libDelay = 0;
const calls = [], commands = [];
serve(async (url, opts) => {
    calls.push(`${opts?.method ?? 'GET'} ${url}`);
    if (url === '/api/library') { await sleep(libDelay); return library; }
    if (url === '/api/builder/command') { commands.push(JSON.parse(opts.body)); return { ...draftReply(cur, curType, valid), ...saveAnswer }; }
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    return { session_id: 's', ...draftReply(cur, curType, valid, 1, extra) };
});
builder.setDeps({ showPage() {}, refreshInstances() {} });

const panel = el('builder-save-panel'), form = el('builder-save-form'), note = el('builder-save-note');
const status = el('builder-save-status'), saveBtn = el('builder-save-btn'), input = el('builder-message-input');
async function build(type, art, ok = true, over = {}, lib = { fsms: [] }) {
    cur = art; curType = type; valid = ok; extra = over; library = lib;
    builder.resetBuilder(); calls.length = 0; commands.length = 0;
    builder.startBuilderSession(); await sleep(40);
}
async function save() { commands.length = 0; await builder.saveBuilderToLibrary(); await sleep(10); return { sent: commands.map(c => [c.command, c.args]), status: status.innerHTML }; }
const view = () => ({
    panel: panel.style.display, form: form.style.display, note: note.textContent, noteShown: note.style.display, name: el('builder-save-name').value,
    libraryCalls: calls.filter(u => u === 'GET /api/library').length,
    spec: el('builder-spec-note').textContent, specShown: el('builder-spec-note').style.display,
    launch: { shown: el('builder-launch-btn').style.display, disabled: el('builder-launch-btn').disabled, title: el('builder-launch-btn').title, label: el('builder-launch-btn').textContent },
    launchNote: el('builder-launch-note').textContent, launchNoteShown: el('builder-launch-note').style.display,
});
const result = {};

// A valid FSM with a library: the form shows, the name is prefilled, the warnings show escaped.
await build('fsm', fsm, true, { validation_warnings: ['w1 <b>x</b>'] });
result.valid = { ...view(), notes: el('builder-result-notes').innerHTML, inputArea: el('builder-input-area').style.display, status: el('builder-status').innerHTML };

// Save sends one command, whatever is clicked while it runs; the server's words are shown as text.
saveAnswer = { reply_kind: 'command', reply: "Saved the fsm as 'my-bot' (fsms/my-bot.json).\nThe library noted 1 warning:\n- State <i>a</i> is silent" };
builder.saveBuilderToLibrary(); builder.saveBuilderToLibrary();
const during = saveBtn.disabled;
await sleep(30);
result.save = { sent: commands.map(c => [c.command, c.args]), during, after: saveBtn.disabled, status: status.innerHTML };
el('builder-save-name').value = '  renamed  ';
result.renamed = (await save()).sent;
saveAnswer = { reply_kind: 'refused', reason: 'exists', reply: "'my-bot' already exists in the library <script>" };
result.exists = await save();

// An empty name and an open editor send nothing.
el('builder-save-name').value = '   ';
const emptyName = await save();
el('builder-save-name').value = 'x';
builder.editBuilderResult();                                               // opens the editor
result.guards = { emptyName, editorOpen: await save() };

// No library attached: the form is hidden and the note says how to turn it on; another failure keeps the form.
await build('fsm', fsm, true, {}, { fail: 'library not configured', status: 404 });
result.no_library = view();
await build('fsm', fsm, true, {}, { fail: 'library operation timed out', status: 504 });
result.lookup_failed = view();

// A draft that is not valid: an FSM keeps the panel (Save anyway is the server's to refuse), the other kinds have none.
await build('fsm', fsm, false);
result.invalid = view();
await build('workflow', wfDoc, false);
result.workflow_invalid = view();
await build('agent', agentDoc, false);
result.agent_invalid = view();

// A valid workflow has no Launch and names the CLI; an agent's Launch is off and points at the library.
await build('workflow', wfDoc);
result.workflow = { ...view(), summary: el('builder-result-summary').innerHTML };
saveAnswer = { reply_kind: 'command', reply: "Saved the workflow as 'flow' (executables/flow.json)." };
result.workflow_save = await save();
await build('agent', agentDoc);
result.agent = { ...view(), summary: el('builder-result-summary').innerHTML };
builder.launchBuilderResult(); await sleep(10);
result.agent_click = calls.filter(u => u.includes('launch')).length;

// A finished build takes a change: the input stays, a send says it refines, and the save box then holds the new draft.
await build('fsm', fsm);
input.value = 'rename it';
cur = { ...fsm, name: 'Refined Bot' };
builder.sendBuilderMessage();
const refining = el('builder-status').innerHTML, whileSending = input.disabled;
await sleep(30);
result.refine = { sends: calls.filter(u => u === 'POST /api/builder/send').length, refining, whileSending, inputArea: el('builder-input-area').style.display, placeholder: input.placeholder,
    after: { disabled: input.disabled, value: input.value, panel: panel.style.display, name: el('builder-save-name').value } };

// A reset hides the panel and the notes, and a library lookup still in flight paints nothing.
await build('fsm', fsm, true, { validation_warnings: ['w'] });
builder.resetBuilder();
result.reset = { panel: panel.style.display, notes: el('builder-result-notes').innerHTML, spec: el('builder-spec-note').style.display, placeholder: input.placeholder };
libDelay = 60;
builder.startBuilderSession(); await sleep(25);                           // complete, the lookup is pending
builder.resetBuilder(); await sleep(80);
result.late_lookup = { panel: panel.style.display };
out(result);
setTimeout(() => process.exit(0), 100);
