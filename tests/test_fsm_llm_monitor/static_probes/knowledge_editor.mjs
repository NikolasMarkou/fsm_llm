// Plan f6945fe6 step 8: the Knowledge page, editor half (validate, save, conflict, create, delete, the leave
// guard), and D-023: the text boxes here normalise CR LF and a lone CR to LF on every `.value` write, as a
// browser <textarea> does, so the rows show what a browser would send.
import { El, els, el, sleep, out } from './stub.mjs';
import * as knowledge from '../static/pages/knowledge.js';

class BrowserTextarea extends El {
    get value() { return this._v ?? ''; }
    set value(v) { this._v = String(v).replace(/\r\n?/g, '\n'); }
}
for (const tab of ['okf', 'skills']) els.set(`knowledge-${tab}-editor`, new BrowserTextarea(`knowledge-${tab}-editor`));
const editor = el('knowledge-okf-editor');

const HOSTILE = '<img src=x onerror=alert(1)>';
const raw = html => /<img|<script|<b>/i.test(html);
const sent = [];         // {url, method, body}
const routes = {};       // 'METHOD url' -> [status, body] or a function of the parsed body
const delays = {};       // 'METHOD url' -> ms
globalThis.fetch = async (url, opts = {}) => {
    const method = opts.method || 'GET', body = opts.body ? JSON.parse(opts.body) : null, key = `${method} ${url}`;
    sent.push({ url, method, body });
    const route = routes[key];
    const [status, reply] = typeof route === 'function' ? route(body) : route ?? [404, { detail: `no route ${key}` }];
    await sleep(typeof delays[key] === 'function' ? delays[key](body) : delays[key] ?? 0);
    return { ok: status < 400, status, statusText: 'x', json: async () => reply };
};
const posts = url => sent.filter(r => r.method !== 'GET' && r.url === url);
const concept = (id, text, digest, extra = {}) => ({ bundle: 'demo', id, text, digest, editable: true, reason: null, view: { title: id }, issues: [], outgoing: [], backlinks: [], ...extra });
const result = {};
const SAVE = 'POST /api/okf/demo/concept', VALIDATE = 'POST /api/okf/demo/validate';

// --- D-023: a CR LF file opens clean in a normalising box and saves as CR LF exactly ---
const CRLF = '---\r\ntype: Concept\r\ntitle: Alpha\r\n---\r\nBody\r\n';
routes['GET /api/okf/demo/concept?id=a'] = [200, concept('a', CRLF, 'd-crlf')];
await knowledge.openDoc('okf', { bundle: 'demo', id: 'a' });
const crlfOpen = { box_is_lf: editor.value === CRLF.replace(/\r\n/g, '\n'), dirty: knowledge.isDirty('okf'), eol: knowledge.openDocument('okf').eol };
// open then check: the text sent is the stored bytes exactly (a save with no edits sends nothing, review B5)
routes[VALIDATE] = () => [200, { valid: true, issues: [], exists: true, stored_digest: 'd-crlf', changed: false, diff: [], diff_omitted: false }];
await knowledge.validate('okf');
const unchanged = posts('/api/okf/demo/validate').at(-1).body.text === CRLF;
routes[SAVE] = b => [200, { ...concept(b.id, b.text, 'd-new'), saved_digest: 'd-saved' }];
editor.value = `${editor.value}New line\n`;
await knowledge.save('okf');
let body = posts('/api/okf/demo/concept').at(-1).body;
result.crlf = { ...crlfOpen, unchanged_save: unchanged && body.text === `${CRLF}New line\r\n`, digest: body.expected_digest, keys: Object.keys(body).sort() };
result.after_save = { digest: knowledge.openDocument('okf').digest, dirty: knowledge.isDirty('okf'), status: el('knowledge-okf-status').innerHTML.includes('Saved.'), button: el('knowledge-okf-save').disabled, readonly: editor.readOnly === true };
editor.value = `${editor.value}More\n`;
await knowledge.save('okf');
body = posts('/api/okf/demo/concept').at(-1).body;
result.crlf_edit = { text: body.text === `${CRLF}New line\r\nMore\r\n`, digest: body.expected_digest };

// --- An LF file saves as LF; a mixed file opens view only with the reason ---
const LF = '---\ntype: Concept\ntitle: B\n---\nx\n';
routes['GET /api/okf/demo/concept?id=b'] = [200, concept('b', LF, 'd-lf')];
await knowledge.openDoc('okf', { bundle: 'demo', id: 'b' });
editor.value = `${LF}y\n`;
await knowledge.save('okf');
result.lf = posts('/api/okf/demo/concept').at(-1).body.text === `${LF}y\n`;
const MIXED = '---\r\ntype: Concept\ntitle: M\r\n---\rx\n';
routes['GET /api/okf/demo/concept?id=m'] = [200, concept('m', MIXED, 'd-mixed')];
await knowledge.openDoc('okf', { bundle: 'demo', id: 'm' });
const mixedHtml = el('knowledge-okf-detail').innerHTML, mixed = knowledge.openDocument('okf');
const before = sent.length;
await knowledge.save('okf');
result.mixed = {
    editable: mixed.editable, reason: mixed.reason, view_only: mixedHtml.includes('view only'),
    readonly: mixedHtml.includes(' readonly'), no_save: !mixedHtml.includes('data-k="save"'), sent: sent.length - before,
};

// --- The debounced validate: one request after a pause, the CR LF put back, the reply painted ---
routes['GET /api/okf/demo/concept?id=a'] = [200, concept('a', CRLF, 'd-crlf')];
await knowledge.openDoc('okf', { bundle: 'demo', id: 'a' });
routes[VALIDATE] = b => [200, {
    bundle: 'demo', id: b.id, valid: false, issues: [{ severity: 'error', code: HOSTILE, message: HOSTILE, id: b.id }], issues_truncated: false,
    exists: true, stored_digest: 'd-crlf', changed: true,
    diff: [{ kind: 'hunk', text: '@@ -1 +1 @@' }, { kind: 'del', text: 'old' }, { kind: 'add', text: HOSTILE }, { kind: 'ctx', text: 'same' },
        { kind: 'constructor', text: 'proto' }, { kind: '<b>x</b>', text: 'odd' }, { kind: 'more', text: 'and 3 more lines' }],
    diff_omitted: false,
}];
const v0 = posts('/api/okf/demo/validate').length;
editor.value = `${editor.value}a`;
knowledge.onInput(editor);
editor.value = `${editor.value}b`;
knowledge.onInput(editor);
const marked = el('knowledge-okf-dirty').hidden === false;
await sleep(40);
const early = posts('/api/okf/demo/validate').length - v0;
await sleep(500);
const checks = posts('/api/okf/demo/validate').slice(v0), check = el('knowledge-okf-check').innerHTML;
result.validate = {
    marked, early, count: checks.length, body: checks[0]?.body, crlf: checks[0]?.body.text === `${CRLF}ab`,
    escaped: check.includes('&lt;img src=x') && !raw(check),
    rows: [...check.matchAll(/class="ddiff-row knowledge-diff-row([^"]*)"/g)].map(m => m[1].trim()),
    issue: check.includes('dfinding dfinding-error'),
};

// --- A slow older validate reply never paints over a newer one ---
routes[VALIDATE] = b => [200, { valid: true, issues: [], exists: true, stored_digest: 'd-crlf', changed: true, diff: [{ kind: 'add', text: b.text.endsWith('OLD') ? 'FROM-OLD' : 'FROM-NEW' }], diff_omitted: false }];
delays[VALIDATE] = b => (b.text.endsWith('OLD') ? 80 : 0);
editor.value = `${CRLF}OLD`;
const slow = knowledge.validate('okf');
await sleep(10);
editor.value = `${CRLF}NEW`;
await knowledge.validate('okf');
await slow;
result.validate_newest_wins = el('knowledge-okf-check').innerHTML.includes('FROM-NEW') && !el('knowledge-okf-check').innerHTML.includes('FROM-OLD');
delays[VALIDATE] = 0;

// --- One save at a time: a second save, or a click, while one is in flight sends nothing ---
routes[SAVE] = b => [200, { ...concept(b.id, b.text, 'd-2'), saved_digest: 'd-2' }];
delays[SAVE] = 60;
editor.value = `${CRLF}one`;
const n0 = posts('/api/okf/demo/concept').length;
const first = knowledge.save('okf');
const inFlight = { disabled: el('knowledge-okf-save').disabled, readonly: editor.readOnly === true };
await knowledge.save('okf');
await knowledge.onAction({ dataset: { k: 'save', tab: 'okf' } });
await first;
result.one_save = { ...inFlight, posts: posts('/api/okf/demo/concept').length - n0, after: el('knowledge-okf-save').disabled };
delays[SAVE] = 0;

// --- 409: the fixed line, Reload, the text kept; Reload reads the stored file again ---
routes['GET /api/okf/demo/concept?id=a'] = [200, concept('a', CRLF, 'd-crlf')];
await knowledge.openDoc('okf', { bundle: 'demo', id: 'a' });
routes[SAVE] = () => [409, { detail: 'the file changed since it was read' }];
editor.value = 'MY EDIT\n';
await knowledge.save('okf');
const conflict = el('knowledge-okf-status').innerHTML;
result.conflict = {
    line: conflict.includes('The file changed on disk since you opened it. Your text is still here. Reload to see the stored file (your edit is discarded), or copy your text first.'),
    reload: conflict.includes('data-k="reload"'), kept: editor.value === 'MY EDIT\n', digest: knowledge.openDocument('okf').digest,
    dirty: knowledge.isDirty('okf'), overwrite: /overwrite/i.test(conflict + el('knowledge-okf-detail').innerHTML),
};
await knowledge.onAction({ dataset: { k: 'reload', tab: 'okf' } });
result.reload = editor.value === CRLF.replace(/\r\n/g, '\n') && !knowledge.isDirty('okf');

// --- 400 {detail, issues}: the issues shown, escaped; 413: one line ---
routes[SAVE] = () => [400, { detail: 'the text does not load as an OKF concept', issues: [{ severity: 'error', code: 'type-missing', message: HOSTILE, id: 'a' }] }];
editor.value = 'broken\n';
await knowledge.save('okf');
const refused = el('knowledge-okf-check').innerHTML;
result.invalid = { status: el('knowledge-okf-status').innerHTML.includes('Not saved: the text does not load'), issue: refused.includes('type-missing') && refused.includes('&lt;img') && !raw(refused) };
routes[SAVE] = () => [413, { detail: 'request body too large' }];
await knowledge.save('okf');
const big = el('knowledge-okf-status').innerHTML;
result.too_large = { lines: big.split('error-message').length - 1, text: big.includes('too large to send') };

// --- The leave guard: an edited document asks; Cancel keeps it, OK discards and opens the other ---
routes['GET /api/okf/demo/concept?id=b'] = [200, concept('b', LF, 'd-lf')];
editor.value = 'unsaved\n';
const gets = () => sent.filter(r => r.method === 'GET').length;
let g0 = gets();
const cancelled = knowledge.onAction({ dataset: { k: 'open-concept', bundle: 'demo', id: 'b' } });
const asking = { open: knowledge.confirmOpen(), msg: el('knowledge-confirm-msg').textContent, shown: el('knowledge-confirm').style.display };
knowledge.onAction({ dataset: { k: 'confirm-cancel' } });
await cancelled;
result.guard_cancel = { ...asking, closed: !knowledge.confirmOpen(), gets: gets() - g0, ref: knowledge.openDocument('okf').ref.id, kept: editor.value === 'unsaved\n' };
g0 = gets();
const confirmed = knowledge.onAction({ dataset: { k: 'open-concept', bundle: 'demo', id: 'b' } });
knowledge.onAction({ dataset: { k: 'confirm-ok' } });
await confirmed;
result.guard_ok = { gets: gets() - g0, ref: knowledge.openDocument('okf').ref.id, text: editor.value === LF };
// a page change (app.js navigate) asks too, and a no runs the stay callback
editor.value = 'again\n';
let went = false, stayed = false;
const pageLeave = knowledge.afterLeave(() => { went = true; }, () => { stayed = true; });
knowledge.answerConfirm(false);
await pageLeave;
result.page_guard = { went, stayed, dirty: knowledge.isDirty() };
const clean = knowledge.afterLeave(() => 'went');
knowledge.answerConfirm(true);
result.page_guard.discard = { result: await clean, dirty: knowledge.isDirty() };

// --- Delete: a confirm, then the digest of the open document; the group opens again ---
routes['DELETE /api/okf/demo/concept?id=b&digest=d%2Flf'] = [200, { bundle: 'demo', id: 'b', deleted: true }];
routes['GET /api/okf/demo/concept?id=b'] = [200, concept('b', LF, 'd/lf')];
routes['GET /api/okf/demo'] = [200, { name: 'demo', concepts: [], types: [], issues: [], count: 0 }];
await knowledge.openDoc('okf', { bundle: 'demo', id: 'b' });
knowledge.openGroup('okf', 'demo');   // the group record (the delete reopens it)
await sleep(5);
await knowledge.openDoc('okf', { bundle: 'demo', id: 'b' });
const del = knowledge.onAction({ dataset: { k: 'delete', tab: 'okf' } });
const delAsk = el('knowledge-confirm-msg').textContent;
knowledge.answerConfirm(true);
await del;
result.delete = { asked: delAsk.includes('Delete demo / b.md'), url: sent.filter(r => r.method === 'DELETE').map(r => r.url), reopened: knowledge.openDocument('okf') === null };

// --- New concept: the template, the typed id, expected_digest null; the browse area offers it ---
result.new_button = el('knowledge-okf-browse').innerHTML.includes('data-k="new-doc" data-tab="okf"');
await knowledge.onAction({ dataset: { k: 'new-doc', tab: 'okf' } });
const draft = el('knowledge-okf-detail').innerHTML;
const unnamed = sent.length;
await knowledge.save('okf');
result.unnamed = { sent: sent.length - unnamed, line: el('knowledge-okf-status').innerHTML.includes('Name the document first') };
el('knowledge-okf-ref').value = ' concepts/new ';
routes[SAVE] = b => [200, { ...concept(b.id, b.text, 'd-n'), saved_digest: 'd-n' }];
await knowledge.save('okf');
body = posts('/api/okf/demo/concept').at(-1).body;
result.create_concept = { input: draft.includes('id="knowledge-okf-ref"'), no_delete: !draft.includes('data-k="delete"'), body, after: knowledge.openDocument('okf').isNew === undefined && knowledge.openDocument('okf').digest };

// --- Create bundle and create skill: the name from the input, nothing when it is empty ---
routes['POST /api/okf'] = [200, { name: 'fresh' }];
routes['GET /api/okf'] = [200, { bundles: [{ name: 'fresh' }], skipped: 0 }];
routes['GET /api/okf/fresh'] = [200, { name: 'fresh', concepts: [], types: [], issues: [], count: 0 }];
el('knowledge-okf-new').value = '';
const nb = sent.length;
await knowledge.onAction({ dataset: { k: 'create-group', tab: 'okf' } });
const emptyName = sent.length - nb;
el('knowledge-okf-new').value = ' fresh ';
await knowledge.onAction({ dataset: { k: 'create-group', tab: 'okf' } });
routes['POST /api/skills'] = [409, { detail: 'a skill with this name exists' }];
el('knowledge-skills-new').value = 'pdf-tools';
await knowledge.onAction({ dataset: { k: 'create-group', tab: 'skills' } });
result.create_group = {
    empty: emptyName, bundle: posts('/api/okf').map(r => r.body), skill: posts('/api/skills').map(r => r.body),
    opened: sent.some(r => r.url === '/api/okf/fresh'), skill_refused: el('knowledge-skills-create-status').innerHTML.includes('Not created: a skill with this name exists'),
};

// --- Skills: SKILL.md has no Delete; a new file posts {path, text, expected_digest: null}; a resource delete sends its digest ---
const skillEditor = el('knowledge-skills-editor');
routes['GET /api/skills/pdf-tools'] = [200, { folder: 'pdf-tools', name: 'pdf-tools', text: '---\nname: pdf-tools\n---\n', digest: 'k1', editable: true, reason: null, frontmatter: [], files: ['ref.md'], issues: [] }];
await knowledge.onAction({ dataset: { k: 'open-skill', name: 'pdf-tools' } });
const skillHtml = el('knowledge-skills-detail').innerHTML;
await knowledge.onAction({ dataset: { k: 'new-doc', tab: 'skills' } });
el('knowledge-skills-ref').value = 'notes/usage.md';
skillEditor.value = 'Use it.\r\n';
routes['POST /api/skills/pdf-tools/file'] = b => [200, { folder: 'pdf-tools', path: b.path, text: b.text, digest: 'f9', editable: true, reason: null, saved_digest: 'f9' }];
await knowledge.save('skills');
const fileBody = posts('/api/skills/pdf-tools/file').at(-1).body;
routes['DELETE /api/skills/pdf-tools/file?path=notes%2Fusage.md&digest=f9'] = [200, { deleted: true }];
const skillDel = knowledge.onAction({ dataset: { k: 'delete', tab: 'skills' } });
knowledge.answerConfirm(true);
await skillDel;
result.skills = {
    skill_md_save: skillHtml.includes('data-k="save"'), skill_md_delete: skillHtml.includes('data-k="delete"'),
    file_body: fileBody, delete_url: sent.filter(r => r.method === 'DELETE').at(-1).url,
};

// --- Review round B (step 10) ---
const fresh = async (id, text, digest) => {
    routes[`GET /api/okf/demo/concept?id=${id}`] = [200, concept(id, text, digest)];
    await knowledge.openDoc('okf', { bundle: 'demo', id });
    el('knowledge-okf-check').innerHTML = '';
};
const detail = el('knowledge-okf-detail');

// B2: a 200 keeps the text box (no repaint of the pane, so a browser keeps its focus, caret, selection and scroll);
// the box stays editable during the save, text typed meanwhile is kept and stays dirty against the new digest
await fresh('a', CRLF, 'd-crlf');
let paneHtml = detail.innerHTML, paints = 0;
Object.defineProperty(detail, 'innerHTML', { get: () => paneHtml, set: v => { paints++; paneHtml = v; }, configurable: true });
routes[SAVE] = b => [200, { ...concept(b.id, b.text, 'd-s1'), saved_digest: 'd-s1' }];
delays[SAVE] = 40;
editor.value = `${editor.value}one\n`;
const inPlace = knowledge.save('okf');
const savingBox = { readonly: editor.readOnly === true };
editor.value = `${editor.value}two\n`;
knowledge.onInput(editor);
await inPlace;
result.save_in_place = {
    ...savingBox, paints, kept: editor.value === `${CRLF.replace(/\r\n/g, '\n')}one\ntwo\n`, dirty: knowledge.isDirty('okf'),
    mark: el('knowledge-okf-dirty').hidden === false, digest: knowledge.openDocument('okf').digest,
    status: el('knowledge-okf-status').innerHTML.includes('Saved.'),
};
delays[SAVE] = 0;
routes[SAVE] = b => [200, { ...concept(b.id, b.text, 'd-s2'), saved_digest: 'd-s2' }];
await knowledge.save('okf');
body = posts('/api/okf/demo/concept').at(-1).body;
Object.assign(result.save_in_place, { next_digest: body.expected_digest, next_text: body.text === `${CRLF}one\r\ntwo\r\n`, clean: !knowledge.isDirty('okf') });
Object.defineProperty(detail, 'innerHTML', { value: paneHtml, writable: true, configurable: true });

// B3: typing moves the check token, so a validate sent for the older text never paints over the newer text
await fresh('a', 'x\n', 'd1');
routes[VALIDATE] = b => [200, { valid: !b.text.includes('BAD'), issues: [], exists: true, stored_digest: 'd1', changed: true, diff: [], diff_omitted: false }];
delays[VALIDATE] = 40;
editor.value = 'x\nGOOD';
const older = knowledge.validate('okf');
await sleep(5);
editor.value = 'x\nGOOD BAD';
knowledge.onInput(editor);
await older;
result.typing_drops_old_check = el('knowledge-okf-check').innerHTML === '';
delays[VALIDATE] = 0;

// B5: a save clears the validate timer and drops a validate in flight; a save with no edits sends nothing
await fresh('a', 'x\n', 'd1');
routes[SAVE] = b => [200, { ...concept('a', b.text, 'd2'), saved_digest: 'd2' }];
delays[SAVE] = 450;
const vBefore = posts('/api/okf/demo/validate').length;
editor.value = 'x\ny\n';
knowledge.onInput(editor);
await knowledge.save('okf');
await sleep(30);
const timerChecks = posts('/api/okf/demo/validate').length - vBefore;
delays[SAVE] = 0;
const sBefore = posts('/api/okf/demo/concept').length;
await knowledge.save('okf');
await knowledge.onAction({ dataset: { k: 'save', tab: 'okf' } });
result.save_rules = {
    validates_during_save: timerChecks, no_edit_posts: posts('/api/okf/demo/concept').length - sBefore,
    no_edit_line: el('knowledge-okf-status').innerHTML.includes('No changes to save.'),
};

// B4: a second Create while one runs sends nothing, so the line never says a bundle that was made exists
let creates = 0;
routes['POST /api/okf'] = () => (++creates === 1 ? [200, { name: 'twice' }] : [409, { detail: 'a bundle with this name exists' }]);
delays['POST /api/okf'] = 30;
routes['GET /api/okf'] = [200, { bundles: [{ name: 'twice' }], skipped: 0 }];
routes['GET /api/okf/twice'] = [200, { name: 'twice', concepts: [], types: [], issues: [], count: 0 }];
el('knowledge-okf-new').value = 'twice';
const c1 = knowledge.createGroup('okf'), c2 = knowledge.createGroup('okf');
const createBusy = el('knowledge-okf-create').disabled;
await Promise.all([c1, c2]);
result.double_create = { posts: creates, busy: createBusy, after: el('knowledge-okf-create').disabled, refused: el('knowledge-okf-create-status').innerHTML.includes('Not created') };
delays['POST /api/okf'] = 0;

// B4: a second Delete while one runs asks nothing and sends nothing; the deleted document closes
routes['GET /api/okf/demo'] = [200, { name: 'demo', concepts: [], types: [], issues: [], count: 0 }];
await knowledge.openGroup('okf', 'demo');
await fresh('e', 'y\n', 'de');
let deletes = 0;
routes['DELETE /api/okf/demo/concept?id=e&digest=de'] = () => (++deletes === 1 ? [200, { deleted: true }] : [404, { detail: 'concept not found' }]);
delays['DELETE /api/okf/demo/concept?id=e&digest=de'] = 40;
el('knowledge-okf-status').innerHTML = '';
const d1 = knowledge.onAction({ dataset: { k: 'delete', tab: 'okf' } });
knowledge.answerConfirm(true);
await sleep(5);
const deleteBusy = el('knowledge-okf-delete').disabled;
const d2 = knowledge.onAction({ dataset: { k: 'delete', tab: 'okf' } });
const secondAsk = knowledge.confirmOpen();
knowledge.answerConfirm(true);
await Promise.all([d1, d2]);
result.double_delete = {
    second_ask: secondAsk, deletes, busy: deleteBusy, refused: el('knowledge-okf-status').innerHTML.includes('Not deleted'),
    open: knowledge.openDocument('okf')?.ref?.id ?? null,
};

out(result);
