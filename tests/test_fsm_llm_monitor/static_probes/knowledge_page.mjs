// Plan f6945fe6 step 7: the Knowledge page, viewer half (lists, bundle overview, concept and skill views,
// not-configured lines, request tokens, URL encoding, hostile text escaped).
import { el, serve, sleep, out } from './stub.mjs';
import * as knowledge from '../static/pages/knowledge.js';

const HOSTILE = '<img src=x onerror=alert(1)>';
const asked = [];
const answers = {};   // url -> answer (an object, or a function of nothing for a late value), read at request time
const delays = {};
serve(async url => {
    asked.push(url);
    const answer = answers[url];
    await sleep(delays[url] ?? 0);
    return typeof answer === 'function' ? answer() : answer;
});
const has = (html, s) => html.includes(s);
const raw = html => /<img|<script|<b>/i.test(html);   // a tag built from fixture text
const result = {};

// --- Not configured, other 404, empty and failed lists ---
answers['/api/okf'] = { fail: 'okf not configured', status: 404 };
answers['/api/skills'] = { fail: 'skills not configured', status: 404 };
await knowledge.loadKnowledge('okf');
await knowledge.loadKnowledge('skills');
const okfOff = el('knowledge-okf-list').innerHTML, skillsOff = el('knowledge-skills-list').innerHTML;
result.not_configured = {
    okf: has(okfOff, 'No OKF folder configured. Start the monitor with --okf DIR.') && !has(okfOff, 'error-message'),
    skills: has(skillsOff, 'No skills folder configured. Start the monitor with --skills DIR.') && !has(skillsOff, 'error-message'),
};
answers['/api/okf'] = { fail: 'Not Found', status: 404 };
await knowledge.loadKnowledge('okf');
result.other_404 = has(el('knowledge-okf-list').innerHTML, 'error-message') && !has(el('knowledge-okf-list').innerHTML, 'No OKF folder');
answers['/api/okf'] = { bundles: [], skipped: 0 };
answers['/api/skills'] = { skills: [], truncated: false, hidden: 0, incomplete: null, skipped: null, issues: [] };
await knowledge.loadKnowledge('okf');
await knowledge.loadKnowledge('skills');
result.empty = [has(el('knowledge-okf-list').innerHTML, 'No bundles yet.'), has(el('knowledge-skills-list').innerHTML, 'No skills yet.')];
answers['/api/okf'] = { fail: 'list the OKF bundles timed out after 120 s.', status: 504 };
await knowledge.loadKnowledge('okf');
const failedList = el('knowledge-okf-list').innerHTML;
result.list_504 = { lines: failedList.split('error-message').length - 1, text: has(failedList, 'timed out after 120 s') };

// --- Hostile names in the lists ---
answers['/api/okf'] = { bundles: [{ name: 'demo' }, { name: HOSTILE }], skipped: 2 };
answers['/api/skills'] = {
    skills: [
        { folder: 'pdf-tools', name: 'pdf-tools', description: 'Reads PDF files', errors: 0, warnings: 1, editable: true, reason: null },
        { folder: HOSTILE, name: HOSTILE, description: HOSTILE, errors: 1, warnings: 0, editable: false, reason: HOSTILE },
    ],
    truncated: false, hidden: 0, incomplete: null, skipped: null,
    issues: [{ severity: '<b>bad</b>', code: HOSTILE, message: HOSTILE, path: HOSTILE }],
};
await knowledge.loadKnowledge('okf');
await knowledge.loadKnowledge('skills');
const okfRows = el('knowledge-okf-list').innerHTML, skillRows = el('knowledge-skills-list').innerHTML;
result.lists = {
    okf: [has(okfRows, 'data-k="open-bundle" data-name="demo"'), has(okfRows, '&lt;img src=x onerror=alert(1)&gt;'), raw(okfRows), has(okfRows, '2 folders are not listed')],
    skills: [has(skillRows, 'data-k="open-skill" data-name="pdf-tools"'), has(skillRows, '&lt;img src=x'), raw(skillRows), has(skillRows, 'view only'), has(skillRows, '0 errors, 1 warnings')],
    issue_classes: [...skillRows.matchAll(/dfinding dfinding-([^ "]+)/g)].map(m => m[1]),
};

// --- A slow older list never replaces a newer one ---
answers['/api/okf'] = { bundles: [{ name: 'old' }], skipped: 0 }; delays['/api/okf'] = 60;
const slowList = knowledge.loadKnowledge('okf');
await sleep(10);
answers['/api/okf'] = { bundles: [{ name: 'new' }], skipped: 0 }; delays['/api/okf'] = 0;
await knowledge.loadKnowledge('okf'); await slowList;
result.list_newest_wins = has(el('knowledge-okf-list').innerHTML, '>new<') && !has(el('knowledge-okf-list').innerHTML, '>old<');

// --- Bundle overview: index rendered, issues, concept rows, the type filter ---
const overview = {
    name: 'demo', okf_version: '0.2', index_text: `# Demo\n\n${HOSTILE} and <script>x</script>`, incomplete: null, count: 3,
    types: ['note', HOSTILE], reserved: ['index', 'log'],
    concepts: [
        { id: 'concepts/alpha', type: 'note', title: 'Alpha', flags: [], trust: 'unverified' },
        { id: `concepts/${HOSTILE}`, type: HOSTILE, title: HOSTILE, flags: ['stale', HOSTILE], trust: 'unverified' },
    ],
    truncated: true,
    issues: [{ severity: 'warning', code: 'broken-link', message: `${HOSTILE} links nowhere`, path: null, id: `concepts/${HOSTILE}` }],
    issues_truncated: false,
};
answers['/api/okf/demo'] = overview;
await knowledge.onAction({ dataset: { k: 'open-bundle', name: 'demo' } });
const ov = el('knowledge-okf-detail').innerHTML, rows = el('knowledge-okf-browse').innerHTML;
result.overview = {
    index: has(ov, 'md-body') && has(ov, '&lt;img src=x') && !raw(ov),
    issue: has(ov, 'dfinding dfinding-warning') && has(ov, 'broken-link'),
    reserved: has(ov, 'data-id="index"') && has(ov, 'data-id="log"') && has(ov, 'index.md'),
    rows: [has(rows, 'data-k="open-concept" data-bundle="demo" data-id="concepts/alpha"'), has(rows, '&lt;img'), raw(rows), has(rows, 'More concepts match')],
    filter_shown: el('knowledge-okf-filter').hidden === false,
    types: el('knowledge-okf-type').children.map(o => [o.value, o.textContent]),
};

// --- Search sends type and q encoded; the open detail stays ---
answers['/api/okf/demo?type=note&q=a%26b%20c'] = { ...overview, concepts: [overview.concepts[0]], truncated: false };
el('knowledge-okf-type').value = 'note'; el('knowledge-okf-q').value = ' a&b c ';
const detailBefore = el('knowledge-okf-detail').innerHTML;
asked.length = 0;
await knowledge.search();
result.search = { url: asked[0], detail_kept: el('knowledge-okf-detail').innerHTML === detailBefore, rows: el('knowledge-okf-browse').innerHTML.split('library-row').length - 1 };

// --- Concept view: fields, trust claimed by the bundle, body, links, the faithful text ---
const text = '---\r\ntitle: Alpha\r\n---\r\nBody é\r\n';
answers['/api/okf/demo/concept?id=concepts%2Falpha'] = {
    bundle: 'demo', id: 'concepts/alpha', text, digest: 'd1', editable: true, reason: null,
    view: {
        title: HOSTILE, type: 'note', description: HOSTILE, status: null, resource: null, stale_after: null, trust: 'human-reviewed',
        flags: ['draft'], tags: [HOSTILE, 'x'], sources: [HOSTILE], verified: [], generated: null,
        extra: [{ key: HOSTILE, value: HOSTILE }], body: `Hello ${HOSTILE}\n\n| a | b |\n|---|---|\n| ${HOSTILE} | 2 |`,
    },
    issues: [], issues_truncated: false,
    outgoing: [{ id: `concepts/${HOSTILE}`, title: HOSTILE }], backlinks: [{ id: 'guides/reviewed', title: 'Reviewed' }],
};
asked.length = 0;
await knowledge.onAction({ dataset: { k: 'open-concept', bundle: 'demo', id: 'concepts/alpha' } });
const cv = el('knowledge-okf-detail').innerHTML;
result.concept = {
    url: asked[0],
    escaped: has(cv, '&lt;img src=x') && !raw(cv),
    trust: has(cv, 'human-reviewed <span class="text-dim">(claimed by bundle)</span>'),
    table: has(cv, 'md-table'),
    links: [has(cv, 'data-k="open-concept" data-bundle="demo" data-id="concepts/&lt;img'), has(cv, 'data-id="guides/reviewed"'), has(cv, 'Links to'), has(cv, 'Linked from')],
    back: has(cv, 'data-k="overview"'),
    editor: [el('knowledge-okf-editor').value === text, !has(cv, ' readonly')],   // step 8: an editable concept opens editable
    doc: knowledge.openDocument('okf')?.digest,
};
knowledge.onAction({ dataset: { k: 'overview' } });
result.back_to_overview = has(el('knowledge-okf-detail').innerHTML, 'broken-link') && knowledge.openDocument('okf') === null;

// --- index.md opens view only, with no Save ---
answers['/api/okf/demo/concept?id=index'] = {
    bundle: 'demo', id: 'index', text: '# Index\n', digest: 'd2', editable: false, reason: 'reserved',
    view: { title: 'index', body: '' }, issues: [], issues_truncated: false, outgoing: [], backlinks: [],
};
await knowledge.onAction({ dataset: { k: 'open-concept', bundle: 'demo', id: 'index' } });
const idx = el('knowledge-okf-detail').innerHTML;
result.index = { view_only: has(idx, 'view only') && has(idx, 'kept by the OKF format'), no_save: !/save/i.test(idx), readonly: has(idx, 'readonly'), editable: knowledge.openDocument('okf').editable };

// --- URL encoding: a bundle name and an id with / and spaces ---
answers['/api/okf/my%20b%2Fx/concept?id=a%2Fb%20c%26d'] = { text: '', digest: 'z', editable: true, reason: null, view: {}, issues: [], outgoing: [], backlinks: [] };
asked.length = 0;
await knowledge.openDoc('okf', { bundle: 'my b/x', id: 'a/b c&d' });
result.encoded = asked[0];

// --- A slow older open never replaces a newer one; the same for an overview ---
answers['/api/okf/demo/concept?id=slow'] = { text: 'SLOW', digest: 's', editable: true, reason: null, view: { title: 'slow' }, issues: [], outgoing: [], backlinks: [] };
delays['/api/okf/demo/concept?id=slow'] = 60;
const slowOpen = knowledge.openDoc('okf', { bundle: 'demo', id: 'slow' });
await sleep(10);
await knowledge.openDoc('okf', { bundle: 'demo', id: 'concepts/alpha' });
await slowOpen;
result.open_newest_wins = el('knowledge-okf-editor').value === text && knowledge.openDocument('okf').ref.id === 'concepts/alpha';
answers['/api/okf/old'] = { ...overview, name: 'old', concepts: [{ id: 'from-old', title: 'From old', type: 'n', flags: [] }] };
delays['/api/okf/old'] = 60;
const slowGroup = knowledge.openGroup('okf', 'old');
await sleep(10);
await knowledge.openGroup('okf', 'demo');
await slowGroup;
result.overview_newest_wins = !has(el('knowledge-okf-browse').innerHTML, 'from-old') && has(el('knowledge-okf-detail').innerHTML, '>demo<');

// --- A 504 on open is one failure line ---
answers['/api/okf/demo/concept?id=late'] = { fail: 'read an OKF concept timed out after 120 s.', status: 504 };
await knowledge.openDoc('okf', { bundle: 'demo', id: 'late' });
const late = el('knowledge-okf-detail').innerHTML;
result.open_504 = { lines: late.split('error-message').length - 1, text: has(late, 'timed out'), doc: knowledge.openDocument('okf') };

// --- Skill view: frontmatter rows, allowed-tools reported, body, the file tree, a resource file ---
const skillText = '---\nname: pdf-tools\ndescription: x\nallowed-tools: Bash\n---\n# Body\n';
answers['/api/skills/pdf-tools'] = {
    folder: 'pdf-tools', name: 'pdf-tools', description: HOSTILE, text: skillText, digest: 'k1', editable: true, reason: null,
    frontmatter: [{ key: 'name', value: 'pdf-tools' }, { key: 'allowed-tools', value: 'Bash' }, { key: HOSTILE, value: HOSTILE }],
    body: `# Body\n${HOSTILE}`, files: ['reference.md', 'scripts/extract.py', `scripts/${HOSTILE}`], files_truncated: false,
    issues: [{ severity: 'info', code: 'control-chars', message: HOSTILE, path: 'pdf-tools/SKILL.md' }], issues_truncated: false,
};
await knowledge.onAction({ dataset: { k: 'open-skill', name: 'pdf-tools' } });
const sv = el('knowledge-skills-detail').innerHTML, tree = el('knowledge-skills-browse').innerHTML;
result.skill = {
    allowed: has(sv, 'Bash <span class="text-dim">(reported, never enforced)</span>'),
    escaped: has(sv, '&lt;img') && !raw(sv) && !raw(tree),
    issue: has(sv, 'dfinding dfinding-info'),
    tree: [has(tree, 'data-k="open-file" data-folder="pdf-tools" data-path="SKILL.md"'), has(tree, 'data-path="scripts/extract.py"'), has(tree, 'data-path="scripts/&lt;img')],
    editor: el('knowledge-skills-editor').value === skillText,
    doc: knowledge.openDocument('skills')?.ref,
};
answers['/api/skills/pdf-tools/file?path=scripts%2Fextract%20x.py'] = { folder: 'pdf-tools', path: 'scripts/extract x.py', text: 'print(1)\r\n', digest: 'f1', editable: true, reason: null };
asked.length = 0;
await knowledge.onAction({ dataset: { k: 'open-file', folder: 'pdf-tools', path: 'scripts/extract x.py' } });
result.file = { url: asked[0], editor: el('knowledge-skills-editor').value === 'print(1)\r\n', tree_kept: el('knowledge-skills-browse').innerHTML === tree };
answers['/api/skills/pdf-tools/file?path=bin.dat'] = { folder: 'pdf-tools', path: 'bin.dat', text: '�', digest: 'f2', editable: false, reason: 'binary (holds a NUL byte)' };
await knowledge.openDoc('skills', { folder: 'pdf-tools', path: 'bin.dat' });
result.binary = has(el('knowledge-skills-detail').innerHTML, 'view only') && has(el('knowledge-skills-detail').innerHTML, 'binary (holds a NUL byte)');
asked.length = 0;
await knowledge.onAction({ dataset: { k: 'open-file', folder: 'pdf-tools' } });   // no path: nothing is asked
await knowledge.onAction({ dataset: { k: 'open-concept', id: 'x' } });            // no bundle: nothing is asked
result.no_ref = asked.length;

// --- The active tab decides what the page refresh loads ---
asked.length = 0;
el('knowledge-tab-skills').classList.add('active');
await knowledge.loadKnowledge();
result.active_tab = asked.slice();

out(result);
