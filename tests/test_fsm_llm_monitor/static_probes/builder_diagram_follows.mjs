// Plan bae35b90 step 14 (owner report: in build mode the diagram does not change when the draft changes).
// Two causes, found by driving the real page in a browser (findings/builder-diagram-repro.md):
//   A. a hand edit the builder cannot read back (editable: false) locked the page: Edit JSON hidden, Undo, Redo and
//      the version buttons off, typed /undo refused, although the server takes undo, redo, goto and adopt on any draft;
//   B. a slow /api/fsm/visualize reply of an older draft painted over the diagram of a newer one.
// The graph is read from the svg the real renderGraph writes; the server answers like the real one (a refused or
// model-free command is a 200 with the design object of the current version).
import { el, serve, sleep, out } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
import * as design from '../static/pages/builder_design.js';

const doc = (...ids) => ({
    name: 'Bot', initial_state: ids[0],
    states: Object.fromEntries(ids.map((id, i) => [id, { id, description: id, purpose: 'p', ...(i < ids.length - 1 ? { transitions: [{ target_state: ids[i + 1], description: 'go', priority: 1 }] } : {}) }])),
});
const AB = doc('a', 'b'), ABC = doc('a', 'b', 'c');
const versionsOf = (n, current = n) => Array.from({ length: n }, (_, i) => ({ number: i + 1, source: i ? 'adopt' : 'build', change: '', is_valid: true, warning_count: 0, current: i + 1 === current }));
const mk = (over = {}) => ({
    active: true, kind: 'fsm', loaded_name: null, session_name: null, editable: true, editable_reason: '', model_label: 'm', banner: '',
    versions: versionsOf(1), can_undo: false, can_redo: false, suggestions: [], check: null, diff: null, run: null, progress: null, ...over,
});
const fields = a => ({ is_complete: true, artifact: a, artifact_json: JSON.stringify(a, null, 2), artifact_type: 'fsm', is_valid: true, runnable: true });

const log = { commands: [], visualize: 0 };
let startReply, commandHandler;
let holdC = null;   // a promise the visualize reply of a draft that holds state c waits for
serve(async (url, opts) => {
    if (url === '/api/builder/start') return { ...startReply, session_id: 's1' };
    if (url === '/api/builder/command') { const body = JSON.parse(opts.body); log.commands.push(body); return commandHandler(body); }
    if (url.startsWith('/api/builder/progress/')) return { session_id: 's1', progress: null };
    if (url === '/api/library') return { configured: true, fsms: [], executables: [] };
    if (url === '/api/builder/sessions') return { sessions: [] };
    if (url.startsWith('/api/builder/')) return { deleted: true };
    if (url === '/api/fsm/visualize') {
        log.visualize++;
        const body = JSON.parse(opts.body);
        const ids = Object.keys(body.states);
        if (holdC && ids.includes('c')) await holdC;
        return {
            nodes: ids.map(id => ({ id, label: id, description: id, purpose: 'p', is_initial: id === body.initial_state, is_terminal: false })),
            edges: ids.slice(1).map((id, i) => ({ from: ids[i], to: id, label: 'go', priority: 1 })),
        };
    }
    return {};
});
builder.setDeps({ showPage() {}, refreshInstances() {} });
const html = id => el(id).innerHTML;
const bubbles = () => el('builder-chat').html.join('');
const chipOff = cmd => html('builder-chips').includes(`data-cmd="${cmd}" data-fk="chip-${cmd}" disabled`);
const drawn = () => ['a', 'b', 'c'].filter(id => html('builder-result-svg').includes(`>${id}<`));
async function open(designObj, artifact) {
    builder.resetBuilder(); log.commands.length = 0; log.visualize = 0; el('builder-chat').html.length = 0;
    startReply = { response: 'opened', internal_state: {}, ...fields(artifact), design: designObj };
    builder.startBuilderSession(); await sleep(40);
}
async function say(text, ms = 40) { el('builder-message-input').value = text; builder.sendBuilderMessage(); await sleep(ms); }
async function applyHandEdit(edited) {
    builder.editBuilderResult();                                   // open the editor
    el('builder-result-edit').value = JSON.stringify(edited);
    builder.editBuilderResult(); await sleep(60);                  // Apply: adopt, then the reply paints
}
const result = {};

// --- A: the hand edit is not one the builder can read back (editable: false): the way out stays open ---------
await open(mk(), AB);
const NOT_READABLE = 'states.a.transitions.0.priority is 1 in the document and would be 10 after an edit';
commandHandler = body => {
    if (body.command === 'adopt') return { reply: 'Version 2 is the draft now (your hand edit).', reply_kind: 'edit', ...fields(ABC), design: mk({ editable: false, editable_reason: NOT_READABLE, versions: versionsOf(2), can_undo: true }) };
    if (body.command === 'undo') return { reply: 'Back to version 1.', reply_kind: 'command', ...fields(AB), design: mk({ versions: versionsOf(2, 1), can_redo: true }) };
    if (body.command === 'redo') return { reply: 'Forward to version 2.', reply_kind: 'command', ...fields(ABC), design: mk({ editable: false, editable_reason: NOT_READABLE, versions: versionsOf(2), can_undo: true }) };
    return { reply: `did ${body.command}`, reply_kind: 'command', ...fields(ABC), design: mk({ editable: false, editable_reason: NOT_READABLE, versions: versionsOf(2), can_undo: true }) };
};
await applyHandEdit(ABC);
result.handEdit = {
    command: log.commands.at(-1)?.command,
    drawn: drawn(),
    readOnly: design.isReadOnly(),
    editButton: el('builder-edit-btn').style.display,
    canAdopt: design.canAdopt(),
    undoChipOff: chipOff('undo'),
    redoChipOff: chipOff('redo'),
    ideasChipOff: chipOff('suggest_more'),
    versionButtons: (html('design-versions').match(/data-design="goto"[^>]*>/g) ?? []).map(b => b.includes(' disabled')),
    versionsUndoOff: /data-cmd="undo" data-fk="v-undo" disabled/.test(html('design-versions')),
};
log.commands.length = 0;
await say('/undo', 60);
result.undo = { commands: log.commands.map(c => c.command), drawn: drawn(), readOnly: design.isReadOnly() };
log.commands.length = 0;
await say('/redo', 60);
result.redo = { commands: log.commands.map(c => c.command), drawn: drawn() };
// the model-written changes stay refused on the page: no request, a reason
log.commands.length = 0;
await say('/fix all', 30); await say('/suggest more', 30); await say('please add a state', 30);
result.modelRefused = { requests: log.commands.length, refusedBubble: bubbles().includes('read-only') };
// a second hand edit on the draft that cannot be read back is taken
log.commands.length = 0;
await applyHandEdit(AB);
result.secondEdit = { command: log.commands.at(-1)?.command, editor: el('builder-result-edit').style.display };

// --- B: a slow graph reply of an older draft never paints over the newer one ------------------------------------
await open(mk(), AB);
let release;
holdC = new Promise(r => { release = r; });
commandHandler = body => (body.command === 'adopt'
    ? { reply: 'v2', reply_kind: 'edit', ...fields(ABC), design: mk({ versions: versionsOf(2), can_undo: true }) }
    : { reply: 'Back to version 1.', reply_kind: 'command', ...fields(AB), design: mk({ versions: versionsOf(2, 1), can_redo: true }) });
await applyHandEdit(ABC);                                          // the graph of v2 is requested and held
const visualizeAfterAdopt = log.visualize;
await say('/undo', 60);                                            // v1 paints at once
const afterUndo = drawn();
release(); holdC = null; await sleep(60);                          // the held reply of v2 lands late
result.staleGraph = { visualizeAfterAdopt, afterUndo, afterLateReply: drawn() };
// the same race when the draft is changed to something with no diagram: a late reply must not bring it back
holdC = new Promise(r => { release = r; });
commandHandler = () => ({ reply: 'Forward to version 2.', reply_kind: 'command', ...fields(ABC), design: mk({ versions: versionsOf(2), can_undo: true }) });
await say('/redo', 60);                                            // v2 requested and held
commandHandler = () => ({ reply: 'hand edit with no states', reply_kind: 'edit', ...fields({ name: 'Bot', initial_state: 'a' }), design: mk({ versions: versionsOf(3), can_undo: true }) });
await applyHandEdit({ name: 'Bot', initial_state: 'a' });
release(); holdC = null; await sleep(60);
result.lateAfterHide = { graph: el('builder-result-graph').style.display, drawn: drawn() };

out(result);
setTimeout(() => process.exit(0), 100);
