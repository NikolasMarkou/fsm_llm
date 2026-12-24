import { el, serve, sleep, out } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
// 13.6: Edit JSON then Apply, then Launch sends the edited artifact; a parse error is shown and nothing is sent.
const fsm = { name: 'Built', initial_state: 'a', states: { a: { id: 'a', description: 'd', purpose: 'p' } } };
const posts = [];
serve((url, opts) => {
    if (url === '/api/fsm/launch') { posts.push(JSON.parse(opts.body)); return { instance_id: 'i1' }; }
    if (url === '/api/fsm/i1/start') return {};
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    return { session_id: 's', response: 'hi', internal_state: {}, is_complete: true, artifact: fsm, artifact_json: JSON.stringify(fsm), artifact_type: 'fsm', is_valid: true };
});
builder.setDeps({ showPage() {}, refreshInstances() {} });
builder.startBuilderSession(); await sleep(30);
const area = el('builder-edit-btn') && el('builder-result-edit'), btn = el('builder-edit-btn'), pre = el('builder-result-json'), status = () => el('builder-status').innerHTML;
const before = pre.textContent;
builder.editBuilderResult();
const opened = { label: btn.textContent, editor: area.style.display, pre: pre.style.display, text: JSON.parse(area.value).name };
area.value = '{ not json';
builder.editBuilderResult();
const bad = { status: status(), stillEditing: area.style.display, preUnchanged: pre.textContent === before };
builder.launchBuilderResult(); await sleep(20);                       // the editor is open: no launch
const openLaunch = { posts: posts.length, status: status() };
area.value = '[1, 2]';
builder.editBuilderResult();
const array = { status: status(), stillEditing: area.style.display };
el('builder-launch-btn').textContent = 'stale';
area.value = JSON.stringify({ ...fsm, name: 'Edited' });
builder.editBuilderResult();
const applied = { label: btn.textContent, editor: area.style.display, pre: JSON.parse(pre.textContent).name, launchLabel: el('builder-launch-btn').textContent, summary: el('builder-result-summary').innerHTML.includes('Edited') };
builder.launchBuilderResult(); await sleep(30);
const legacy = { opened, bad, openLaunch, array, applied, launched: posts.map(p => p.fsm_json.name), label: posts[0]?.label };

// --- Plan 030aea07 step 16: in a design session Apply tells the server (command adopt), so the hand edit is a version
// and the next change starts from it; a refused adopt keeps the editor open and the page unchanged.
const commands = [];
let mode = 'ok';
const designOf = n => ({ active: true, kind: 'fsm', loaded_name: null, editable: true, editable_reason: '', model_label: 'm', banner: '', versions: Array.from({ length: n }, (_, i) => ({ number: i + 1, source: i ? 'adopt' : 'build', change: '', is_valid: true, warning_count: 0, current: i === n - 1 })), can_undo: n > 1, can_redo: false, suggestions: [], check: null, diff: null, run: null, progress: null });
const serverCopy = { ...fsm, name: 'Edited by hand', normalized_by_server: true };
const sent = [];
serve(async (url, opts) => {
    if (url === '/api/builder/command') {
        commands.push(JSON.parse(opts.body));
        if (mode === 'fail') return { fail: 'the document is not an object' };
        return { reply: 'Version 2 is your edit.', is_complete: true, artifact: serverCopy, artifact_json: JSON.stringify(serverCopy, null, 2), artifact_type: 'fsm', is_valid: true, runnable: true, design: designOf(2) };
    }
    if (url === '/api/fsm/launch') { sent.push(JSON.parse(opts.body)); return { instance_id: 'i2' }; }
    if (url === '/api/fsm/i2/start') return {};
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    return { session_id: 'sd', response: 'hi', internal_state: {}, is_complete: true, artifact: fsm, artifact_json: JSON.stringify(fsm), artifact_type: 'fsm', is_valid: true, design: designOf(1) };
});
builder.resetBuilder();
builder.startBuilderSession(); await sleep(30);
const designOn = el('page-builder').classList.contains('builder-design-on');
builder.editBuilderResult();                                 // open the editor
area.value = '{ nope';
builder.editBuilderResult();                                 // a parse error is shown by the page: no request
const parseError = { commands: commands.length, editor: area.style.display };
mode = 'fail';
area.value = JSON.stringify({ ...fsm, name: 'Edited by hand' });
builder.editBuilderResult(); await sleep(30);                // the server refuses: the editor stays, the page keeps the old text
const refused = { commands: commands.length, editor: area.style.display, text: JSON.parse(pre.textContent).name, bubble: el('builder-chat').html.some(h => h.includes('the document is not an object')), slotFree: el('builder-input-area').style.display };
mode = 'ok';
builder.editBuilderResult(); await sleep(30);                // the same Apply again: the server takes it
const adopted = { commands: commands.map(c => ({ sid: c.session_id, command: c.command, args: c.args })), editor: area.style.display, label: btn.textContent, shown: JSON.parse(pre.textContent), designVersions: el('design-versions').innerHTML.includes('data-number="2"'), bubble: el('builder-chat').html.some(h => h.includes('Version 2 is your edit.')) };
await sleep(600);                                           // the earlier Launch holds its guard for 500 ms
builder.launchBuilderResult(); await sleep(40);               // Launch sends the server copy
adopted.launched = sent.map(p => p.fsm_json);
out({ ...legacy, adopt: { designOn, parseError, refused, adopted } });
setTimeout(() => process.exit(0), 100);
