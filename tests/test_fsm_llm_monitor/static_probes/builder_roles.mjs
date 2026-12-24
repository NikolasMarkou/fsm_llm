// Roles on the Builder page (plan 32019baf step 32): the result summary, the design summary cards and the diff draw a
// role only when the document has one, and every role text is escaped. A roleless document keeps its bytes.
import { createHash } from 'node:crypto';
import { el, serve, sleep, out } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
import * as design from '../static/pages/builder_design.js';

const HOSTILE = '<img onerror=x>';
const raw = html => html.includes('<img') || html.includes('<script');
const sha = html => createHash('sha1').update(html).digest('hex');
const count = (html, needle) => html.split(needle).length - 1;

const states = () => ({
    a: { id: 'a', conversation: { purpose: 'collect' }, transitions: [{ target_state: 'b' }] },
    b: { id: 'b', conversation: { purpose: 'review' }, transitions: [{ target_state: 'c' }] },
    c: { id: 'c', conversation: { purpose: 'done' } },
});
const plainDoc = () => ({ name: 'Bot', initial_state: 'a', persona: 'kind', states: states() });
const roleDoc = () => {
    const doc = plainDoc();
    doc.states.b.role = 'critic';
    doc.roles = {
        critic: { persona: `be ${HOSTILE} strict`, instructions: 'check the draft', model: 'strong', context_scope: { read_keys: ['draft', 'rules'] } },
        [HOSTILE]: { persona: 'p' },
    };
    return doc;
};
const hostileState = roleDoc(); hostileState.states.b.role = HOSTILE;

// the design summary cards
const cardsPlain = design.summaryCardsHtml(plainDoc(), 'fsm');
const cardsEmptyRoles = design.summaryCardsHtml({ ...plainDoc(), roles: {} }, 'fsm');
const cardsRole = design.summaryCardsHtml(roleDoc(), 'fsm');
const cardsHostile = design.summaryCardsHtml(hostileState, 'fsm');
const cardsMalformed = design.summaryCardsHtml({ ...plainDoc(), roles: [1, 2] }, 'fsm');
const cardsAgent = design.summaryCardsHtml({ body: { extends: 'react' }, roles: { r: {} } }, 'agent');
const cardsRolesOnly = design.summaryCardsHtml({ roles: { r: {} } }, 'fsm');
const manyRoles = Object.fromEntries(Array.from({ length: 45 }, (_, i) => [`r${i}`, {}]));
const cardsMany = design.summaryCardsHtml({ ...plainDoc(), roles: manyRoles }, 'fsm');

// the page: a build, a design reply with a role diff, a failed launch
let current = plainDoc();
let diff = null;
let launchFail = null;
const mk = () => ({ active: true, kind: 'fsm', loaded_name: null, editable: true, editable_reason: '', model_label: 'm/x', versions: [{ number: 1, source: 'build', change: 'first', is_valid: true, warning_count: 0, current: true }, { number: 2, source: 'refine', change: 'second', is_valid: true, warning_count: 0, current: false }], suggestions: [], check: null, diff, run: null, can_undo: false, can_redo: false });
serve(url => {
    if (url === '/api/fsm/launch') return launchFail !== null ? { fail: launchFail } : { instance_id: 'i1' };
    if (url.startsWith('/api/fsm/visualize')) return { nodes: [], edges: [] };
    if (url.startsWith('/api/builder/start')) return { session_id: 's1', reply: 'built', internal_state: {}, is_complete: true, artifact: current, artifact_json: JSON.stringify(current, null, 2), artifact_type: 'fsm', is_valid: true, runnable: true, design: mk() };
    return {};
});
builder.setDeps({ showPage() {}, refreshInstances() {} });
async function build(doc, d = null) {
    current = doc; diff = d;
    builder.resetBuilder(); builder.startBuilderSession(); await sleep(40);
    return { summary: el('builder-result-summary').innerHTML, cards: el('builder-design-cards').innerHTML, diff: el('design-diff-body').innerHTML };
}
const plainPage = await build(plainDoc());
const rolePage = await build(roleDoc(), { from: 1, to: 2, kind: 'fsm', text: 'plain', changes: [{ area: 'role', op: 'added', key: HOSTILE, fields: [{ name: 'persona', summary: `says ${HOSTILE}` }] }] });
const hostilePage = await build(hostileState);
const manyPage = await build({ ...plainDoc(), roles: Object.fromEntries(Array.from({ length: 12 }, (_, i) => [`r${i}`, {}])) });

launchFail = `this FSM has role '${HOSTILE}' that names connection 'strong'; start the monitor with --roles FILE`;
await build(roleDoc());
builder.launchBuilderResult(); await sleep(40);
const launch = el('builder-status').innerHTML;

out({
    cards: {
        plain_sha1: sha(cardsPlain), same_with_empty_roles: cardsEmptyRoles === cardsPlain, malformed_same: cardsMalformed === cardsPlain,
        plain_roles: cardsPlain.includes('Roles') || cardsPlain.includes('role-badge'),
        role: { section: cardsRole.includes('aria-label="Roles"') && cardsRole.includes('<span class="dsection-n">2</span>'), badges: count(cardsRole, 'role-badge'), badge: cardsRole.includes('<span class="role-badge">critic</span>'),
            model: cardsRole.includes('dbadge-type">strong</span>'), persona: cardsRole.includes('be &lt;img onerror=x&gt; strict'), meta: cardsRole.includes('instructions: check the draft; reads draft, rules'), raw: raw(cardsRole), name_escaped: cardsRole.includes('&lt;img onerror=x&gt;</h4>') },
        hostile: { badge: cardsHostile.includes('<span class="role-badge">&lt;img onerror=x&gt;</span>'), raw: raw(cardsHostile) },
        agent: cardsAgent.includes('Roles'), roles_only: cardsRolesOnly, many: { shown: count(cardsMany, 'dcard-head') - 3, n: cardsMany.includes('<span class="dsection-n">45</span>'), more: cardsMany.includes('and 5 more') },
    },
    page: {
        plain: { summary_roles: plainPage.summary.includes('Roles'), cards_roles: plainPage.cards.includes('Roles') || plainPage.cards.includes('role-badge'), summary_sha1: sha(plainPage.summary), cards_sha1: sha(plainPage.cards) },
        role: { summary: rolePage.summary.includes('<span class="key">Roles</span><span class="val">2: critic, &lt;img onerror=x&gt;</span>'), raw: raw(rolePage.summary) || raw(rolePage.cards) || raw(rolePage.diff),
            cards: rolePage.cards.includes('aria-label="Roles"'), diff_area: rolePage.diff.includes('<span class="dwhere">role</span>'), diff_row: rolePage.diff.includes('ddiff-added') && rolePage.diff.includes('says &lt;img onerror=x&gt;') },
        hostile_state: { raw: raw(hostilePage.summary) || raw(hostilePage.cards) },
        many: manyPage.summary.includes('12: r0, r1, r2, r3, r4, r5, r6, r7</span>'),
    },
    launch: { html: launch, raw: raw(launch) },
});
setTimeout(() => process.exit(0), 100);
