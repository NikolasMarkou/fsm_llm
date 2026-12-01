// Plan 030aea07 step 24, part B: the review of the page (findings W-1 to W-5, N-1, N-3, N-6) on the stub DOM.
// Every answer follows the REAL wire of the server: a refused command is a 200 with `reply_kind: "refused"` and the
// same design object (never an HTTP error), a command reply carries the result fields of the current version.
import { el, serve, sleep, out } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
import * as design from '../static/pages/builder_design.js';

const FSM = { name: 'Bot', initial_state: 'a', states: { a: { id: 'a', description: 'd', purpose: 'p', transitions: [{ target_state: 'b' }] }, b: { id: 'b', description: 'end', purpose: 'p' } } };
const versionsOf = (n, current = n) => Array.from({ length: n }, (_, i) => ({ number: i + 1, source: i ? 'refine' : 'build', change: '', is_valid: true, warning_count: 0, current: i + 1 === current }));
const sug = [{ number: 1, severity: 'warning', code: 'silent-state', where: 'b', title: 'Say something', detail: '', change: 'c' }];
const mk = (over = {}) => ({
    active: true, kind: 'fsm', loaded_name: null, session_name: null, editable: true, editable_reason: '', model_label: 'm', banner: '',
    versions: versionsOf(2), can_undo: true, can_redo: false, suggestions: sug, check: null, diff: null, run: null, progress: null, ...over,
});
const fields = (over = {}) => ({ is_complete: true, artifact: FSM, artifact_json: JSON.stringify(FSM, null, 2), artifact_type: 'fsm', is_valid: true, runnable: true, ...over });

const log = { commands: [], sends: [], deletes: [], libraryPosts: [], progress: 0 };
let startReply, commandHandler, sendReply, progressReply = null, n = 0;
let hang = false;   // a command that never answers until its request is aborted
serve(async (url, opts) => {
    if (opts?.method === 'DELETE') { log.deletes.push(url); return { deleted: true }; }
    if (url === '/api/builder/start') return { ...startReply, session_id: `s${++n}` };
    if (url === '/api/builder/send') {
        log.sends.push(JSON.parse(opts.body));
        if (hang) return new Promise((_, reject) => opts.signal.addEventListener('abort', () => reject(new Error('aborted'))));
        return sendReply;
    }
    if (url === '/api/builder/command') {
        const body = JSON.parse(opts.body);
        log.commands.push(body);
        if (hang) return new Promise((_, reject) => opts.signal.addEventListener('abort', () => reject(new Error('aborted'))));
        return commandHandler(body);
    }
    if (url.startsWith('/api/builder/progress/')) { log.progress++; return { session_id: 's', progress: progressReply }; }
    if (url === '/api/library' && opts?.method === 'POST') { log.libraryPosts.push(JSON.parse(opts.body)); return { name: 'x', path: 'fsms/x.json', warnings: [] }; }
    if (url === '/api/library') return { configured: true, fsms: [], executables: [] };
    if (url === '/api/builder/sessions') return { sessions: [] };
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    return {};
});
builder.setDeps({ showPage() {}, refreshInstances() {} });
const bubbles = () => el('builder-chat').html.join('');
const html = id => el(id).innerHTML;
const shown = id => el(id).attrs.hidden === undefined;
const reset = () => { log.commands.length = 0; log.sends.length = 0; log.deletes.length = 0; log.libraryPosts.length = 0; el('builder-chat').html.length = 0; };
async function open(designObj, extra = {}) {
    builder.resetBuilder(); reset();
    startReply = { response: 'opened', internal_state: {}, ...fields(), design: designObj, ...extra };
    builder.startBuilderSession(); await sleep(40);
}
async function say(text, ms = 30) { el('builder-message-input').value = text; builder.sendBuilderMessage(); await sleep(ms); }
const result = {};

// --- W-1: Cancel in a design session keeps the session
await open(mk());
const sidA = `s${n}`;
hang = true;
await say('/ask what is it', 20);
const slotBusy = el('builder-cancel-btn').style.display === '';
builder.cancelBuilderSend(); await sleep(20);
hang = false;
commandHandler = body => ({ reply: `did ${body.command}`, reply_kind: 'command', ...fields(), design: mk() });
const afterCancel = { deletes: [...log.deletes], inputArea: el('builder-input-area').style.display, cancelBtn: el('builder-cancel-btn').style.display, inputDisabled: el('builder-message-input').disabled, kept: bubbles().includes('versions are kept') && bubbles().includes('cannot stop the model call'), noAbortBubble: !bubbles().includes('aborted') };
log.commands.length = 0;
await say('/show', 30);
result.cancelKept = { slotBusy, ...afterCancel, nextCommandSid: log.commands.map(c => c.session_id), expectedSid: sidA, repliedAfter: bubbles().includes('did show') };
// a build with no version yet is still abandoned (the legacy branch): the collect phase of a design session
await open(mk({ active: false, versions: [], suggestions: [] }), { is_complete: false, artifact_json: '{}', artifact: {}, artifact_type: undefined });
hang = true; sendReply = null;
const sid0 = n;
await say('build it', 20);
builder.cancelBuilderSend(); await sleep(20);
hang = false;
result.cancelBeforeFirstVersion = { deletes: [...log.deletes], sid: `s${sid0}` };

// --- W-2: a refused hand edit keeps the editor open with the text and shows the reason
await open(mk({ versions: versionsOf(1), suggestions: [] }));
const editor = el('builder-result-edit'), editBtn = el('builder-edit-btn');
commandHandler = body => ({ reply: 'The edited document is a workflow and the draft is a fsm: an edit cannot change the kind.', reply_kind: 'refused', ...fields(), design: mk({ versions: versionsOf(1), suggestions: [] }) });
builder.editBuilderResult();                                  // open
editor.value = JSON.stringify({ kind: 'workflow', mine: 'my edit' });
builder.editBuilderResult(); await sleep(40);
result.refusedAdopt = { command: log.commands.at(-1)?.command, editor: editor.style.display, text: editor.value, label: editBtn.textContent, status: html('builder-status'), bubble: bubbles().includes('cannot change the kind') };
commandHandler = body => ({ reply: 'Version 2 is your edit.', reply_kind: 'edit', ...fields(), design: mk() });
builder.editBuilderResult(); await sleep(40);
result.refusedAdopt.thenAccepted = { editor: editor.style.display, label: editBtn.textContent };

// --- W-3: Save of a loaded artifact goes through the session; no overwrite is ever sent
await open(mk({ loaded_name: 'my-saved' }));
const name = el('builder-save-name');
result.saveLoaded = { name: name.value, panel: el('builder-save-panel').style.display, overwriteTicked: el('builder-save-overwrite').checked, boxHidden: el('builder-save-overwrite-wrap').attrs.hidden === '', hint: shown('builder-save-hint') };
commandHandler = body => ({ reply: "'damaged2_fixed' already exists in the library and this session did not load or create it, so it is not replaced. Pick another name: /save OTHER-NAME.", reply_kind: 'refused', reason: 'exists', ...fields(), design: mk({ loaded_name: 'my-saved' }) });
name.value = 'damaged2_fixed';
await builder.saveBuilderToLibrary(); await sleep(30);
result.saveChangedName = { commands: log.commands.map(c => ({ command: c.command, args: c.args })), libraryPosts: log.libraryPosts.length, status: html('builder-save-status'), echo: bubbles().includes('/save damaged2_fixed') };
commandHandler = body => ({ reply: "Saved the fsm as 'my-saved' (fsms/my-saved.json).", reply_kind: 'command', ...fields(), design: mk({ loaded_name: 'my-saved' }) });
name.value = 'my-saved'; log.commands.length = 0;
await builder.saveBuilderToLibrary(); await sleep(30);
result.saveOwnName = { commands: log.commands.map(c => ({ command: c.command, args: c.args })), status: html('builder-save-status'), plain: bubbles().includes('chat-plain') };

// --- W-3: an FSM with check errors: the panel is there, the refusal says why, "Save anyway" sends allow_invalid
const badDesign = mk({ versions: versionsOf(2).map(v => ({ ...v, is_valid: v.current ? false : true })) });
await open(badDesign, { is_valid: false, runnable: false });
result.invalidPanel = { panel: el('builder-save-panel').style.display };
commandHandler = body => body.args.allow_invalid
    ? { reply: "Saved the fsm as 'Bot' (fsms/Bot.json).\nThe draft still has 1 error (/check lists them).", reply_kind: 'command', ...fields({ is_valid: false, runnable: false }), design: badDesign }
    : { reply: 'The draft has 1 error and is not saved: fix it first (try /fix all) or save it anyway with /save!.', reply_kind: 'refused', reason: 'invalid', ...fields({ is_valid: false, runnable: false }), design: badDesign };
await builder.saveBuilderToLibrary(); await sleep(30);
const refusedHtml = html('builder-save-status');
result.saveAnyway = {
    first: log.commands.map(c => c.args),
    panelHasButton: refusedHtml.includes('data-design="save-anyway"'), panelNote: refusedHtml.includes('does not even load'), panelReason: refusedHtml.includes('not saved'),
    chatHasGroup: bubbles().includes('chat-anyway') && bubbles().includes('data-design="save-anyway"'),
};
design.onAction({ dataset: { design: 'save-anyway', name: 'Bot', version: '2' } }); await sleep(30);
result.saveAnyway.second = (log.commands.at(-1)?.args ?? null);
result.saveAnyway.done = html('builder-save-status');
// a Save anyway drawn for another version sends nothing
log.commands.length = 0;
design.onAction({ dataset: { design: 'save-anyway', name: 'Bot', version: '1' } }); await sleep(20);
result.saveAnyway.staleSent = log.commands.length;
// typed /save and /save! are the same command
log.commands.length = 0;
await say('/save', 30); await say('/save! Other', 30);
result.typedSave = log.commands.map(c => ({ command: c.command, args: c.args }));

// --- W-4: cards of an older version are disabled and a stale Fix never sends
await open(mk({ versions: versionsOf(1) }));
const mkBtn = () => ({ disabled: false, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; } });
const oldBtn = mkBtn();
const oldGroup = { cls: new Set(), classList: { add(c) { oldGroup.cls.add(c); } }, querySelectorAll: sel => (sel === 'button' ? [oldBtn] : []) };
el('builder-chat').querySelectorAll = sel => (sel === '.chat-suggest' ? [oldGroup] : []);
sendReply = { response: 'changed', internal_state: {}, ...fields(), design: mk({ versions: versionsOf(2), suggestions: [{ ...sug[0], where: 'a', code: 'hollow-state' }] }) };
await say('change it', 40);
result.staleCards = { marked: oldGroup.cls.has('is-old'), disabled: oldBtn.disabled, aria: oldBtn.attrs['aria-disabled'], newCardVersioned: bubbles().includes('data-version="2"') };
log.commands.length = 0;
design.onAction({ disabled: true, dataset: { design: 'fix', number: '1', version: '1' } }); await sleep(10);
design.onAction({ getAttribute: k => (k === 'aria-disabled' ? 'true' : null), dataset: { design: 'fix', number: '1', version: '2' } }); await sleep(10);
design.onAction({ dataset: { design: 'fix', number: '1', version: '1' } }); await sleep(10);
design.onAction({ dataset: { design: 'fix-all', version: '1' } }); await sleep(10);
const staleSent = log.commands.length;
design.onAction({ dataset: { design: 'fix', number: '1', version: '2' } }); await sleep(30);
result.staleCards.staleSent = staleSent;
result.staleCards.currentSent = log.commands.map(c => ({ command: c.command, args: c.args }));
el('builder-chat').querySelectorAll = () => [];

// --- W-5: the answer of a command is shown as it is: a removed line keeps its minus sign
await open(mk({ versions: versionsOf(3) }));
const DIFF = 'Version 2 to 3:\n+ state ask_phone\n- edge ask_size -> ask_address\n~ edge ask -> ask priority: 20 -> 30\n  | box   | art |';
commandHandler = body => ({ reply: DIFF, reply_kind: 'command', ...fields(), design: mk({ versions: versionsOf(3) }) });
reset();
await say('/diff 2 3', 40);
const last = el('builder-chat').html.at(-1);
result.diffBubble = { pre: last.includes('<pre class="chat-plain">'), minus: last.includes('\n- edge ask_size -&gt; ask_address'), noList: !last.includes('<li>'), box: last.includes('  | box   | art |') };
commandHandler = body => ({ reply: '- one\n- two', reply_kind: 'refused', ...fields(), design: mk({ versions: versionsOf(3) }) });
await say('/show', 40);
result.refusedBubble = { markdown: el('builder-chat').html.at(-1).includes('md-body') };

// --- N-1: before the first build a typed /command is answered on the page, never sent as a requirement
await open(mk({ active: false, versions: [], suggestions: [] }), { is_complete: false, artifact_json: '{}', artifact: {}, artifact_type: undefined });
sendReply = { response: 'what size?', internal_state: {}, is_complete: false, design: mk({ active: false, versions: [], suggestions: [] }) };
await say('/help', 30); await say('/show', 30); await say('/bogus', 30); await say('/save', 30);
const typedBefore = { sends: log.sends.length, commands: log.commands.length, help: bubbles().includes('/undo, /redo'), noDraft: bubbles().includes('There is no draft yet'), unknown: bubbles().includes('Unknown command /bogus') };
await say('a pizza bot', 30);
result.beforeBuild = { ...typedBefore, plainTextSent: log.sends.map(s => s.message) };
// a server with no design object at all: the text goes to the model, as before
builder.resetBuilder(); reset();
startReply = { response: 'hi', internal_state: {}, is_complete: false };
builder.startBuilderSession(); await sleep(30);
sendReply = { response: 'ok', internal_state: {}, is_complete: false };
await say('/help', 30);
result.beforeBuildLegacy = { sends: log.sends.map(s => s.message) };

// --- N-3: the live words are written when they change; the seconds tick outside the live region
await open(mk());
let liveWrites = 0, liveHtml = '';
Object.defineProperty(el('builder-progress-live'), 'innerHTML', { get: () => liveHtml, set: v => { liveWrites++; liveHtml = v; }, configurable: true });
let timeWrites = 0, timeText = '';
Object.defineProperty(el('builder-progress-time'), 'textContent', { get: () => timeText, set: v => { timeWrites++; timeText = v; }, configurable: true });
progressReply = { stage: 'ask', detail: '' };
let finish;
commandHandler = () => new Promise(r => { finish = () => r({ reply: 'answer', reply_kind: 'command', ...fields(), design: mk() }); });
await say('/ask why', 10);
await sleep(3300);
const duringWrites = { live: liveWrites, time: timeWrites, words: liveHtml.includes('Thinking about your question') };
finish(); await sleep(30);
result.progressLive = duringWrites;

// --- N-6: the page frees the design session it abandons
await open(mk());
const first = `s${n}`;
builder.startBuilderSession(); await sleep(30);
const afterStart = [...log.deletes];
builder.resetBuilder();
const afterReset = [...log.deletes];
// a finished plain build (no design object) is NOT deleted: it stays until its TTL (D-025 of plan 276ef57a)
reset(); builder.resetBuilder();
startReply = { response: 'built', internal_state: {}, ...fields() };
builder.startBuilderSession(); await sleep(30);
builder.startBuilderSession(); await sleep(30);
const plainDeletes = [...log.deletes];
// an unfinished build is deleted as before
reset(); builder.resetBuilder();
startReply = { response: 'hi', internal_state: {}, is_complete: false };
builder.startBuilderSession(); await sleep(30);
builder.startBuilderSession(); await sleep(30);
result.discard = { first, afterStart, afterReset, plainDeletes, unfinishedDeletes: [...log.deletes] };

out(result);
setTimeout(() => process.exit(0), 100);
