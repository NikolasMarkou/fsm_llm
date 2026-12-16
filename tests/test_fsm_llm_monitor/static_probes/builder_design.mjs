// Plan 030aea07 step 15: the Builder design workspace (builder_design.js) on the stub DOM.
// One session per scenario; every answer is a canned reply that follows findings/design-contract.md.
import { el, serve, sleep, out } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
import * as design from '../static/pages/builder_design.js';

const FSM = { name: 'Bot', initial_state: 'a', states: { a: { id: 'a', description: 'd', purpose: 'p', transitions: [{ target_state: 'b' }] }, b: { id: 'b', description: 'end', purpose: 'p' } } };
const HOSTILE = '<img src=x onerror=alert(1)>';
const sugg = [
    { number: 1, severity: 'error', code: 'hollow-state', where: 'a', title: `Fix a ${HOSTILE}`, detail: 'detail', change: 'c' },
    { number: 2, severity: 'warning', code: 'silent-state', where: 'b', title: 'Say something', detail: '', change: 'c' },
];
const findings = {
    kind: 'fsm', is_valid: false, needs_repair: true, info: ['one note'],
    errors: [{ severity: 'error', code: 'hollow-state', where: 'a', message: `a is hollow ${HOSTILE}`, fix: 'name a key', repairable: true }],
    warnings: [{ severity: 'warning', code: 'silent-state', where: 'b', message: 'b is silent', fix: '', repairable: true }, { severity: 'warning', code: 'other', where: 'z', message: 'no suggestion', fix: '', repairable: false }],
};
const versions = [
    { number: 1, source: 'build', change: 'first', is_valid: true, warning_count: 0, current: false },
    { number: 2, source: 'refine', change: `second ${HOSTILE}`, is_valid: true, warning_count: 1, current: false },
    { number: 3, source: 'fix', change: 'third', is_valid: false, warning_count: 1, current: true },
];
const mk = (over = {}) => ({
    active: true, kind: 'fsm', loaded_name: null, editable: true, editable_reason: '', model_label: 'm/x', banner: 'a measured limit', versions, can_undo: true, can_redo: false,
    suggestions: sugg, check: findings, diff: null, run: null, progress: null, ...over,
});
const fields = (over = {}) => ({ is_complete: true, artifact: FSM, artifact_json: JSON.stringify(FSM, null, 2), artifact_type: 'fsm', is_valid: true, runnable: true, ...over });

let startReply, sendReply, commandReply, progressReply, commandGate = null, progressGate = null, progressFail = null;
const log = { commands: [], starts: [], progress: 0 };
serve(async (url, opts) => {
    if (url === '/api/builder/start') { log.starts.push(JSON.parse(opts.body)); return typeof startReply === 'function' ? startReply() : startReply; }
    if (url === '/api/builder/send') return sendReply;
    if (url === '/api/builder/command') {
        const body = JSON.parse(opts.body);
        log.commands.push(body);
        if (commandGate) await commandGate;
        return typeof commandReply === 'function' ? commandReply(body) : commandReply;
    }
    if (url.startsWith('/api/builder/progress/')) { log.progress++; if (progressGate) await progressGate; if (progressFail) return progressFail; return { progress: progressReply }; }
    if (url === '/api/library') return { fsms: [{ name: 'saved <b>one</b>', states: 2, valid: true }, { name: 'ro', states: 3, valid: true, editable: false, editable_reason: 'hand logic' }], executables: [{ name: 'wf1', kind: 'workflow', valid: true }, { name: 'ag1', kind: 'pattern', valid: true }] };
    if (url === '/api/builder/sessions') return { sessions: [{ name: 'draft-a', kind: 'fsm', versions: 3, saved_at: '2026-12-01T11:06:30Z' }] };
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    if (url.startsWith('/api/builder/') && opts?.method === 'DELETE') return {};
    return {};
});
builder.setDeps({ showPage() {}, refreshInstances() {} });

const page = el('page-builder'), ws = el('builder-workspace');
const shown = id => el(id).attrs.hidden === undefined;
const bubbles = () => el('builder-chat').html.join('');
const html = id => el(id).innerHTML;
async function begin(design0 = mk({ versions: [], suggestions: [], check: null, can_undo: false }), reply = null) {
    log.commands.length = 0; log.starts.length = 0;
    builder.resetBuilder();
    el('builder-chat').html.length = 0;
    startReply = { session_id: 's1', response: 'hi', internal_state: { builder_progress: { percentage: 40, missing: ['a thing <i>x</i>'] } }, is_complete: false, design: design0 };
    sendReply = reply || { session_id: 's1', response: 'built', internal_state: {}, ...fields(), design: mk() };
    builder.startBuilderSession(); await sleep(30);
}
async function say(text, ms = 30) { el('builder-message-input').value = text; builder.sendBuilderMessage(); await sleep(ms); }
const result = {};

// --- 1. a start reply with a design turns the workspace on; the collect phase shows the empty Draft state
await begin();
result.collect = {
    on: page.classList.contains('builder-design-on'), workspace: shown('builder-workspace'), header: shown('builder-design-header'), chips: shown('builder-chips'),
    statePanelHidden: el('builder-state-panel').attrs.hidden === '', empty: html('design-draft-empty'), emptyShown: shown('design-draft-empty'),
    chipsDisabled: (html('builder-chips').match(/disabled/g) || []).length,
    placeholder: el('builder-message-input').placeholder,
    selected: ['draft', 'diagram', 'diff', 'checks', 'try', 'versions'].map(t => el(`dtab-${t}`).attrs['aria-selected']),
    banner: html('design-banner'), bannerShown: shown('design-banner'), chipsRow: html('design-header-chips'),
};

// --- 2. a build reply: versions, checks, suggestion cards in the chat, the legacy result moved into the Draft pane
await say('build it', 60);
result.built = {
    emptyShown: shown('design-draft-empty'), draftSlot: (el('builder-draft-slot').children || []).map(c => c.id), diagramSlot: (el('builder-diagram-slot').children || []).map(c => c.id),
    statusSlot: (el('builder-status-slot').children || []).map(c => c.id),
    cards: html('builder-design-cards').includes('dcard-title'), resultPanel: el('builder-result-panel').style.display,
    chat: bubbles(), versions: html('design-versions'), checksBadge: el('dtab-checks-count').textContent, headerChips: html('design-header-chips'),
    placeholder: el('builder-message-input').placeholder,
};

// --- 3. tabs: aria-selected, one pane shown, arrow keys, Home and End
const tabState = () => ({ selected: ['draft', 'diagram', 'diff', 'checks', 'try', 'versions'].filter(t => el(`dtab-${t}`).attrs['aria-selected'] === 'true'), tabindex0: ['draft', 'diagram', 'diff', 'checks', 'try', 'versions'].filter(t => el(`dtab-${t}`).attrs.tabindex === '0'), panes: ['draft', 'diagram', 'diff', 'checks', 'try', 'versions'].filter(t => shown(`dpane-${t}`)) });
result.tabs = { initial: tabState() };
design.onAction({ dataset: { design: 'tab', tab: 'checks' } });
result.tabs.checks = tabState();
const key = (k, tab) => { let prevented = false; design.onTabKeydown({ key: k, target: { closest: () => ({ dataset: { tab } }) }, preventDefault() { prevented = true; } }); return prevented; };
result.tabs.right = { prevented: key('ArrowRight', 'checks'), ...tabState() };
result.tabs.left = { ...(key('ArrowLeft', 'draft'), tabState()) };
key('Home', 'try'); result.tabs.home = tabState();
key('End', 'draft'); result.tabs.end = tabState();
result.tabs.other = key('a', 'draft');
design.onAction({ dataset: { design: 'tab', tab: 'nope' } }); result.tabs.unknown = tabState();
design.onAction({ dataset: { design: 'tab', tab: 'checks' } });

// --- 4. Checks: cards, a Fix button per suggestion, Fix all; the finding with no suggestion has no button
result.checks = { html: html('design-checks') };

// --- 5. Versions: current marker, Undo enabled by can_undo, Redo disabled by can_redo
result.versionsHtml = html('design-versions');

// --- 6. commands send the right body (session id, name, args)
commandReply = body => ({ reply: `did ${body.command}`, design: mk(), ...fields() });
const sent = () => log.commands.map(c => ({ command: c.command, args: c.args, sid: c.session_id }));
async function act(el0) { design.onAction(el0); await sleep(25); }
await act({ dataset: { design: 'fix', number: '2' } });
await act({ dataset: { design: 'fix-all' } });
await act({ dataset: { design: 'fix-run' } });
await act({ dataset: { design: 'goto', number: '1' } });
await act({ dataset: { design: 'cmd', cmd: 'undo' } });
await act({ dataset: { design: 'cmd', cmd: 'show' } });
await act({ dataset: { design: 'cmd', cmd: 'check' } });
await act({ dataset: { design: 'cmd', cmd: 'diff' } });
await act({ dataset: { design: 'cmd', cmd: 'save_session' } });
result.commands = sent();
result.userEcho = bubbles().includes('/fix 2') && bubbles().includes('/fix all');
// the Try chip opens the tab: no request
log.commands.length = 0;
await act({ dataset: { design: 'cmd', cmd: 'try' } });
const tryTab = tabState().selected;
result.chipsNoRequest = { requests: log.commands.length, tab: tryTab };

// --- 6b. the Diff tab compares the previous with the current version when it is opened (once per version); a diff the user asked for is not repeated
log.commands.length = 0;
await act({ dataset: { design: 'tab', tab: 'diff' } });   // version 3 is current and a diff for it was asked in section 6: nothing is sent
const noRepeat = log.commands.length;
commandReply = body => ({ reply: `did ${body.command}`, design: mk({ versions: versions.map(v => ({ ...v, current: v.number === 2 })) }), ...fields() });
await act({ dataset: { design: 'cmd', cmd: 'show' } });   // version 2 is current now, with no diff in the design
log.commands.length = 0;
await act({ dataset: { design: 'tab', tab: 'diff' } });
const opened = sent();
await act({ dataset: { design: 'tab', tab: 'checks' } });
await act({ dataset: { design: 'tab', tab: 'diff' } });
result.autoDiff = { noRepeat, opened, total: log.commands.length };
commandReply = body => ({ reply: `did ${body.command}`, design: mk(), ...fields() });
await act({ dataset: { design: 'cmd', cmd: 'show' } });
design.onAction({ dataset: { design: 'tab', tab: 'checks' } });

// --- 7. typed slash commands
log.commands.length = 0;
const typed = [];
for (const text of ['/fix 1 3', '/fix all', '/diff 1 3', '/diff', '/try a | b', '/undo', '/redo', '/save-session', '/save-session my draft', '/goto 2', '/show', '/check', '/save', '/save my-name', '/save! my-name', '/SAVE!']) {
    await say(text, 25); typed.push(log.commands.at(-1));
}
result.typed = typed.map(c => ({ command: c.command, args: c.args }));
log.commands.length = 0;
const bubblesBefore = el('builder-chat').html.length;
for (const text of ['/bogus', '/fix', '/fix x', '/diff 1', '/goto', '/help']) await say(text, 10);
result.typedBad = { requests: log.commands.length, bubbles: el('builder-chat').html.length - bubblesBefore, text: bubbles().includes('Unknown command /bogus'), help: bubbles().includes('/undo, /redo'), saveHelp: bubbles().includes('/save [NAME]') && bubbles().includes('/save! [NAME]') && bubbles().includes('/save-session [NAME]') };

// --- 8. diff tab: selectors, structured rows (escaped), text fallback
commandReply = body => ({ reply: 'diff', ...fields(), design: mk({ diff: { from: body.args.a ?? 2, to: body.args.b ?? 3, kind: 'fsm', text: 'plain text', changes: [{ area: 'state', op: 'added', key: `new ${HOSTILE}`, fields: [{ name: 'purpose', summary: `says ${HOSTILE}` }] }, { area: 'edge', op: 'removed', key: 'a -> b', fields: [] }, { area: 'state', op: 'changed', key: 'b', fields: [{ name: 'x', summary: 'y' }] }] } }) });
design.onChange({ target: { dataset: { diffSel: 'a' }, value: '1' } });
design.onChange({ target: { dataset: { diffSel: 'b' }, value: '3' } });
log.commands.length = 0;
await act({ dataset: { design: 'diff-run' } });
result.diff = { sent: sent(), controls: html('design-diff-controls'), body: html('design-diff-body'), tab: tabState().selected };
commandReply = () => ({ reply: 'diff', ...fields(), design: mk({ diff: { from: 2, to: 2, kind: 'fsm', text: 'No change.', changes: [] } }) });
await act({ dataset: { design: 'diff-run' } });
result.diffEmpty = html('design-diff-body');

// --- 9. try tab (an FSM): typed rows, empty run refused, the report (escaped), Fix what failed only when it did not pass
const run = { kind: 'fsm', status: 'failed', seconds: 2.5, reason: 'bad_state', error: `boom ${HOSTILE}`, model: 'm', greeting: `hello ${HOSTILE}`, turns: [{ message: `u ${HOSTILE}`, reply: 'r', state: 'a', keys: ['k1'] }], states: ['a', 'b'], final_state: 'b', terminal: true, data: { x: `v ${HOSTILE}` }, outputs: {}, answer: '' };
log.commands.length = 0;
await act({ dataset: { design: 'try-run' } });
result.tryEmpty = { requests: log.commands.length, bubble: bubbles().includes('Type at least one message') };
design.onInput({ target: { dataset: { try: 'msg', i: '0' }, value: 'hello there' } });
design.onAction({ dataset: { design: 'try-add' } });
design.onInput({ target: { dataset: { try: 'msg', i: '1' }, value: 'second' } });
result.tryRows = html('design-try-composer');
commandReply = () => ({ reply: 'ran', ...fields(), design: mk({ run }) });
await act({ dataset: { design: 'try-run' } });
result.tryRun = { sent: sent().at(-1), report: html('design-try-report'), tab: tabState().selected };
design.onAction({ dataset: { design: 'try-remove', i: '1' } });
result.tryRemoved = (html('design-try-composer').match(/data-try="msg"/g) || []).length;
commandReply = () => ({ reply: 'ran', ...fields(), design: mk({ run: { ...run, status: 'ok', reason: '', error: '' } }) });
await act({ dataset: { design: 'try-run' } });
result.tryOk = { fixButton: html('design-try-report').includes('fix-run'), status: html('design-try-report').includes('dstatus-ok') };
// a workflow takes inputs, not messages
commandReply = () => ({ reply: 'ran', ...fields({ artifact_type: 'workflow' }), design: mk({ kind: 'workflow', run: { kind: 'workflow', status: 'timeout', seconds: 9, outputs: { q: '' }, answer: `ans ${HOSTILE}` } }) });
await act({ dataset: { design: 'try-run' } });
result.wfComposer = html('design-try-composer');
design.onInput({ target: { dataset: { try: 'k', i: '0' }, value: 'task' } });
design.onInput({ target: { dataset: { try: 'v', i: '0' }, value: 'do it' } });
await act({ dataset: { design: 'try-run' } });
result.wfRun = { sent: sent().at(-1), report: html('design-try-report') };

// --- 10. a stale reply is dropped: Reset while a command is in flight
await begin(); await say('build it', 60);
let release;
commandGate = new Promise(r => { release = r; });
commandReply = () => ({ reply: 'LATE REPLY', ...fields(), design: mk() });
design.onAction({ dataset: { design: 'cmd', cmd: 'check' } });
await sleep(20);
const chipOff = cmd => new RegExp(`data-cmd="${cmd}"[^>]*disabled`).test(html('builder-chips'));
const busy = { show: chipOff('show'), second: (() => { const n = log.commands.length; design.onAction({ dataset: { design: 'cmd', cmd: 'show' } }); return log.commands.length === n; })() };
builder.resetBuilder();
release(); commandGate = null; await sleep(40);
result.stale = { busy, onAfterReset: page.classList.contains('builder-design-on'), late: bubbles().includes('LATE REPLY'), workspace: shown('builder-workspace') };

// --- 11. progress: the stage is polled while a request runs, painted, and the poll stops with the request
await begin(); await say('build it', 60);
let finish;
sendReply = new Promise(r => { finish = r; });
progressReply = { stage: 'repair', detail: 'round 1 of 2' };
log.progress = 0;
await say('change it', 10);
await sleep(1450);
result.progress = { polls: log.progress, line: html('builder-progress-live'), time: el('builder-progress-time').textContent, container: html('builder-progress'), shown: shown('builder-progress'), chipsOff: chipOff('show') };
let releasePoll; progressGate = new Promise(r => { releasePoll = r; });
await sleep(1300);                                           // a poll is now pending
progressReply = { stage: 'judge', detail: 'late poll' };
finish({ session_id: 's1', response: 'done', internal_state: {}, ...fields(), design: mk() });
await sleep(40);
const after = log.progress;
result.progress.ended = { shown: shown('builder-progress'), showOn: !chipOff('show') };
releasePoll(); progressGate = null;
await sleep(1500);
result.progress.stopped = { pollsAfterEnd: log.progress - after, latePaint: html('builder-progress-live').includes('late poll') };

// --- 11b. every stage word the server sends is painted with its fixed text, and a 404 of one session stops no later one
await begin(); await say('build it', 60);
let finish2;
sendReply = new Promise(r => { finish2 = r; });
const words = {};
await say('change it', 10);
for (const [stage, detail] of [['edit', ''], ['run', ''], ['build', ''], ['repair', 'round 2 of 2'], ['<img src=x onerror=alert(1)>', 'x']]) {
    progressReply = { stage, detail };
    await sleep(1300);
    words[stage] = html('builder-progress-live');
}
finish2({ session_id: 's1', response: 'done', internal_state: {}, ...fields(), design: mk() });
await sleep(40);
result.stages = words;
progressFail = { fail: 'Builder session not found', status: 404 };
let finish3;
sendReply = new Promise(r => { finish3 = r; });
await say('again', 10);
await sleep(1450);
const pollsDuring404 = log.progress;
await sleep(1450);
result.pollOff = { stoppedAfterFirst404: log.progress === pollsDuring404 };
finish3({ session_id: 's1', response: 'done', internal_state: {}, ...fields(), design: mk() });
await sleep(40);
progressFail = null;
await begin(); await say('build it', 60);
let finish4;
sendReply = new Promise(r => { finish4 = r; });
progressReply = { stage: 'judge', detail: '' };
log.progress = 0;
await say('change it', 10);
await sleep(1450);
result.pollOff.afterResetPolls = log.progress;
finish4({ session_id: 's1', response: 'done', internal_state: {}, ...fields(), design: mk() });
await sleep(40);

// --- 12. a read-only artifact: notice with the reason, no refine, no write command, read commands allowed
await begin(mk({ editable: false, editable_reason: `hand logic ${HOSTILE}`, loaded_name: 'ro', versions: [versions[0]], can_undo: false, suggestions: [], check: null }), null);
startReply = { session_id: 's1', response: 'opened', internal_state: {}, ...fields(), design: mk({ editable: false, editable_reason: `hand logic ${HOSTILE}`, loaded_name: 'ro', versions: [{ ...versions[0], current: true }], can_undo: false, suggestions: [], check: null }) };
builder.startBuilderSession(); await sleep(30);
commandReply = () => ({ reply: 'ok', ...fields(), design: mk({ editable: false, versions: [{ ...versions[0], current: true }], can_undo: false, suggestions: [], check: null }) });
log.commands.length = 0;
await say('please add a state', 20);
const freeText = { requests: log.commands.length, bubble: bubbles().includes('read-only here') };
await say('/fix all', 20);
const writes = log.commands.length;
// undo, redo, goto call no model and the server takes them on any draft (step 14, D-013 of plan bae35b90)
await say('/undo', 20); await say('/goto 1', 20);
const history = log.commands.map(c => c.command);
log.commands.length = 0;
await say('/show', 25); await say('/check', 25); await say('/diff', 25); await say('/try x', 25);
result.readonly = {
    freeText, writes, history, reads: log.commands.map(c => c.command), notice: html('design-readonly'), noticeShown: shown('design-readonly'), placeholder: el('builder-message-input').placeholder,
    hint: el('builder-hint').textContent, editBtn: el('builder-edit-btn').style.display, chipsRow: html('builder-chips'), adopt: design.canAdopt(), chipHeader: html('design-header-chips'),
    status: el('builder-status-slot') && el('builder-status').innerHTML,
};

// --- 13. a reply with no design leaves today's layout; the result panel goes back
await begin();
result.beforeDegrade = page.classList.contains('builder-design-on');
sendReply = { session_id: 's1', response: 'plain', internal_state: {}, ...fields() };
await say('build it', 40);
result.degrade = { on: page.classList.contains('builder-design-on'), workspace: ws.attrs.hidden, statePanelHidden: el('builder-state-panel').attrs.hidden, chips: el('builder-chips').attrs.hidden, header: el('builder-design-header').attrs.hidden, resultShown: el('builder-result-panel').style.display, active: design.isActive() };
// a server with no design at all: start without it
startReply = { session_id: 's1', response: 'hi', internal_state: {}, is_complete: false };
builder.resetBuilder(); builder.startBuilderSession(); await sleep(30);
result.noDesignAtStart = { on: page.classList.contains('builder-design-on'), workspace: ws.attrs.hidden, active: design.isActive(), placeholder: el('builder-message-input').placeholder };
// ... and a free message goes to /send exactly as before
let sendBody = null;
const innerFetch = globalThis.fetch;
globalThis.fetch = (u, o) => { if (u === '/api/builder/send') sendBody = JSON.parse(o.body); return innerFetch(u, o); };
sendReply = { session_id: 's1', response: 'ok', internal_state: {}, is_complete: false };
await say('hello', 30);
result.noDesignSend = sendBody;
globalThis.fetch = innerFetch;

// --- 14. the banner can be dismissed; the same text stays dismissed, a new text shows
await begin(); await say('build it', 60);
design.onAction({ dataset: { design: 'dismiss-banner' } });
result.banner = { shown: shown('design-banner'), html: html('design-banner') };
sendReply = { session_id: 's1', response: 'again', internal_state: {}, ...fields(), design: mk() };
await say('x', 40);
result.banner.sameStays = shown('design-banner');
sendReply = { session_id: 's1', response: 'again', internal_state: {}, ...fields(), design: mk({ banner: 'a different limit' }) };
await say('y', 40);
result.banner.newShows = shown('design-banner') && html('design-banner').includes('a different limit');

// --- 15. Open saved and Resume: lists (escaped), start bodies
await design.loadStartLists();
result.open = { btn: shown('builder-open-btn'), body: html('builder-open-body') };
builder.resetBuilder();
design.onAction({ dataset: { design: 'open-saved', name: 'wf1', kind: 'workflow' } }); await sleep(30);
design.onAction({ dataset: { design: 'resume', name: 'draft-a' } }); await sleep(30);
design.onAction({ dataset: { design: 'open-saved', name: 'saved <b>one</b>', kind: 'fsm' } }); await sleep(30);
design.onAction({ dataset: { design: 'open-saved', name: 'ag1', kind: 'agent' } }); await sleep(30);
result.starts = log.starts.map(b => ({ ...b }));
// opening a saved artifact on a server that answers with no design says so

// --- 16. save prefill: a loaded artifact saves back over its own name with Overwrite on
startReply = { session_id: 's1', response: 'opened', internal_state: {}, ...fields(), design: mk({ loaded_name: 'my-saved' }) };
builder.resetBuilder(); builder.startBuilderSession(); await sleep(40);
result.savePrefill = { name: el('builder-save-name').value, overwrite: el('builder-save-overwrite').checked, boxHidden: el('builder-save-overwrite-wrap').attrs.hidden === '' };
startReply = { session_id: 's1', response: 'new', internal_state: {}, ...fields(), design: mk() };
builder.resetBuilder(); builder.startBuilderSession(); await sleep(40);
result.savePrefillNew = { name: el('builder-save-name').value, overwrite: el('builder-save-overwrite').checked, boxHidden: el('builder-save-overwrite-wrap').attrs.hidden === '' };

// --- 17. hostile summary text in cards stays text
const hostileArt = { name: HOSTILE, initial_state: 'a', states: { a: { id: 'a', purpose: HOSTILE, transitions: [{ target_state: HOSTILE }] } } };
result.cards = design.summaryCardsHtml(hostileArt, 'fsm');
result.cardsAgent = design.summaryCardsHtml({ body: { extends: 'react', options: { prompt: HOSTILE } } }, 'agent');
result.cardsEmpty = design.summaryCardsHtml({}, 'fsm');
result.report = design.runReportHtml({ status: 'error', error: HOSTILE, kind: 'workflow', outputs: { k: HOSTILE }, answer: HOSTILE }, true);
result.parse = {
    fix: design.parseCommand('/fix 2 4').args, fixAll: design.parseCommand('/FIX ALL').args, diff: design.parseCommand('/diff 2 5').args,
    tryNone: design.parseCommand('/try').args, goto: design.parseCommand('/goto 3').args, err: design.parseCommand('/diff a b').error, none: design.parseCommand('hello').error,
};
// --- 18. every text field of a design is hostile at once: no pane, chip, card or chat bubble holds raw markup
const H = HOSTILE;
const hostile = {
    active: true, kind: 'fsm', loaded_name: H, editable: false, editable_reason: H, model_label: H, banner: H,
    versions: [{ number: 1, source: H, change: H, is_valid: false, warning_count: 2, current: true }],
    can_undo: false, can_redo: false,
    suggestions: [{ number: 1, severity: H, code: H, where: H, title: H, detail: H, change: H }],
    check: { kind: 'fsm', is_valid: false, needs_repair: true, info: [H], errors: [{ severity: H, code: H, where: H, message: H, fix: H, repairable: true }], warnings: [] },
    diff: { from: 1, to: 1, kind: 'fsm', text: H, changes: [{ area: H, op: H, key: H, fields: [{ name: H, summary: H }] }] },
    run: { kind: H, status: H, seconds: 1, reason: H, error: H, model: H, greeting: H, turns: [{ message: H, reply: H, state: H, keys: [H] }], states: [H], final_state: H, terminal: false, data: { [H]: H }, outputs: { [H]: H }, answer: H },
    progress: null,
};
await begin();
sendReply = { session_id: 's1', response: H, internal_state: { builder_progress: { percentage: 'x', missing: [H] } }, ...fields({ artifact: hostileArt, artifact_json: JSON.stringify(hostileArt) }), design: hostile };
await say(H, 60);
const ids = ['design-header-chips', 'design-readonly', 'design-banner', 'design-checks', 'design-diff-controls', 'design-diff-body', 'design-try-composer', 'design-try-report', 'design-versions', 'builder-chips', 'builder-design-cards', 'design-draft-empty', 'design-diagram-empty'];
result.hostileAll = { bad: ids.filter(id => /<img/i.test(html(id))), chat: /<img/i.test(bubbles()), escapedSomewhere: ids.some(id => html(id).includes('&lt;img')) && bubbles().includes('&lt;img'), shown: shown('builder-workspace') };
// --- 22. durable sessions (step 22): the name field, Save session with a name, the Kept as chip, the typed forms, Resume
await begin(); await say('build it', 60);
log.commands.length = 0;
const versionsBar = html('design-versions');
result.sessField = { input: versionsBar.includes('data-sess="name"'), label: versionsBar.includes('Save session'), empty: versionsBar.includes('value=""'), noKept: !versionsBar.includes('Kept as') };
commandReply = body => ({ reply: 'kept', ...fields(), design: mk({ session_name: body.args.name || null }) });
design.onInput({ target: { dataset: { sess: 'name' }, value: 'my <b>draft</b>' } });
await act({ dataset: { design: 'cmd', cmd: 'save_session' } });
result.sessSaved = { sent: sent(), echo: bubbles().includes('/save-session my &lt;b&gt;draft&lt;/b&gt;') || bubbles().includes('/save-session my'), chips: html('design-header-chips'), bar: html('design-versions') };
result.sessSavedChipRaw = /<b>draft/.test(html('design-header-chips') + html('design-versions'));
// the field shows the loaded name when nothing was typed, and the kept name once there is one
await begin(mk({ loaded_name: 'loaded-one' }));
sendReply = { session_id: 's1', response: 'built', internal_state: {}, ...fields(), design: mk({ loaded_name: 'loaded-one' }) };
await say('x', 40);
result.sessLoadedDefault = html('design-versions').includes('value="loaded-one"');
log.commands.length = 0;
commandReply = body => ({ reply: 'kept', ...fields(), design: mk({ loaded_name: 'loaded-one', session_name: body.args.name || null }) });
await act({ dataset: { design: 'cmd', cmd: 'save_session' } });
result.sessLoadedSent = sent();
result.sessKept = { bar: html('design-versions').includes('Keep as') && html('design-versions').includes('Kept as'), chip: html('design-header-chips').includes('Kept as loaded-one') };
// an empty field sends no name at all (the server then uses the loaded or kept name)
design.onInput({ target: { dataset: { sess: 'name' }, value: '   ' } });
log.commands.length = 0;
await act({ dataset: { design: 'cmd', cmd: 'save_session' } });
result.sessBlank = sent();
// typed forms: /save-session and /save-session NAME, the hyphen parses, /save and /save! are the save command
result.sessParse = { plain: design.parseCommand('/save-session'), named: design.parseCommand('/SAVE-SESSION  my draft '), long: design.parseCommand(`/save-session ${'x'.repeat(500)}`).args.name.length, save: design.parseCommand('/save'), saveNamed: design.parseCommand('/save My Pizza'), saveAnyway: design.parseCommand('/save! My Pizza'), saveAnywayBare: design.parseCommand('/SAVE!'), help: design.parseCommand('/help').help === true };
// a typed /save-session NAME: the server's new kept name replaces the stale typed text in the field
design.onInput({ target: { dataset: { sess: 'name' }, value: 'stale typed' } });
commandReply = body => ({ reply: 'kept', ...fields(), design: mk({ loaded_name: 'loaded-one', session_name: body.args.name || null }) });
await say('/save-session from-chat', 30);
result.sessFieldFollows = { field: html('design-versions').includes('value="from-chat"'), stale: html('design-versions').includes('stale typed') };
// a refused keep (a 200 whose kind is refused) shows as text, never raw markup
commandReply = () => ({ reply: `refused ${HOSTILE}`, reply_kind: 'refused', ...fields(), design: mk() });
await act({ dataset: { design: 'cmd', cmd: 'save_session' } });
result.sessRefused = { shown: bubbles().includes('refused &lt;img'), raw: /<img/i.test(bubbles()) };
// Resume: a start with resume_name opens the session and its design shows the Kept as chip; a server refusal is an error line
builder.resetBuilder();
startReply = { session_id: 's9', response: 'Resumed the design session.', internal_state: {}, ...fields(), design: mk({ session_name: 'draft-a', loaded_name: null }) };
log.starts.length = 0;
design.onAction({ dataset: { design: 'resume', name: 'draft-a' } }); await sleep(40);
result.sessResumed = { start: log.starts.map(b => ({ ...b })), chip: html('design-header-chips').includes('Kept as draft-a'), field: html('design-versions').includes('value="draft-a"') };
builder.resetBuilder();
startReply = { fail: `that design session cannot be read: it holds no versions ${HOSTILE}`, status: 400 };
design.onAction({ dataset: { design: 'resume', name: 'bad' } }); await sleep(40);
result.sessRefusedStart = { status: el('builder-status').innerHTML, active: design.isActive() };
// the Resume list lists a hostile name as text and a stale list paints nothing after a reset
await design.loadStartLists();
result.sessList = html('builder-open-body');
out(result);
setTimeout(() => process.exit(0), 100);
