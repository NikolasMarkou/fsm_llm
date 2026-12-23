// FSM-LLM Monitor: Knowledge page format adapters, one for OKF bundles and one for Agent Skills folders.
// An adapter knows the URLs, the list rows and the views of its format; pages/knowledge.js owns the requests,
// the tokens, the panes and the document on screen. Every text of a bundle or a skill is hostile: it reaches
// markup only through esc() or renderMarkdown, and a class name only through a whitelist.
//
// Adapter shape (two call sites, OKF and SKILLS):
//   notConfigured            the one line shown when the monitor runs without the flag
//   list()                   the list request (services/api.js), `{configured, ...}`
//   listHtml(data)           the rows of the list pane
//   groupUrl(name, filter)   a bundle overview or a skill folder (`filter` only for OKF: {type, q})
//   groupView(reply, name)   `{browse, detail, doc}`: the left pane below the list, and the right pane as an
//                            overview (`detail`, html) or as a document (`doc`)
//   afterGroup(reply, first) optional: controls the template holds (the OKF type filter)
//   docUrl(ref)              one document; `ref` is {bundle, id} or {folder, path}
//   toDoc(reply, ref)        `{ref, label, text, digest, editable, reason, viewHtml}`
// The editor half (step 8; the requests, the guard and the line ends are the controller's):
//   groupKey, refKey         the ref fields: 'bundle' and 'id', or 'folder' and 'path'
//   validateUrl(ref), validateBody(ref, text)          POST, writes nothing
//   saveUrl(ref), saveBody(ref, text, digest)          POST; `digest` is the one the document opened with, null creates
//   deleteUrl(ref, digest)                             DELETE with the digest of the open document
//   deletable(doc)           whether the open document offers Delete
//   createUrl, createBody(name)                        a new bundle or skill folder
//   newDoc                   `{label, refLabel, template}` of New concept or New file in the open group

import { listOkfBundles, listSkills } from '../services/api.js';
import { $, esc, asArray, asObject, isObject, fillSelect } from '../utils/dom.js';
import { renderMarkdown } from '../utils/markdown.js';

const SEVERITIES = ['error', 'warning', 'info'];
const pick = (v, allowed, fallback) => (allowed.includes(v) ? v : fallback);
const q = encodeURIComponent;
const num = v => (Number.isFinite(Number(v)) ? Number(v) : 0);
const note = text => `<div class="text-small-dim">${esc(text)}</div>`;
const empty = text => `<div class="empty-state">${esc(text)}</div>`;
const texts = v => asArray(v).filter(x => typeof x === 'string' && x !== '');
const label = text => `<div class="knowledge-label">${esc(text)}</div>`;

/** The issues of a check or a load as `.dfinding` cards: the severity through a whitelist, every text escaped. */
export function issuesHtml(issues, truncated) {
    const cards = asArray(issues).filter(isObject).map(i => {
        const sev = pick(i.severity, SEVERITIES, 'error');
        const where = i.id || i.path;
        return `<article class="dfinding dfinding-${sev}"><div class="dfinding-body"><div class="dfinding-top">`
            + `<span class="dcode">${sev}</span>${i.code ? `<span class="dcode">${esc(i.code)}</span>` : ''}`
            + `${where ? `<span class="dwhere">${esc(where)}</span>` : ''}</div>`
            + `<p class="dfinding-msg">${esc(i.message)}</p></div></article>`;
    }).join('');
    if (!cards) return '';
    return `${label('Issues')}<div class="dfindings">${cards}</div>${truncated ? note('More issues were found than are shown here.') : ''}`;
}

// Diff row kinds of the validate route (D-018) to the Builder's .ddiff-* classes; ctx, more and any other kind are
// a plain row. Looked up as own keys only, so a kind such as 'constructor' cannot reach Object.prototype.
const DIFF_KINDS = { add: ['ddiff-added', '+'], del: ['ddiff-removed', '-'], hunk: ['ddiff-changed', '@'] };

/** The diff of a validate reply as `.ddiff-row` lines, every text escaped and every class from DIFF_KINDS. */
export function diffHtml(reply) {
    const d = asObject(reply);
    if (d.diff_omitted) return note('Diff omitted: the file is too long to compare here.');
    if (d.changed === false) return note('No change from the stored file.');
    const rows = asArray(d.diff).filter(isObject).map(r => {
        const [cls, sign] = Object.hasOwn(DIFF_KINDS, r.kind) ? DIFF_KINDS[r.kind] : ['', ''];
        return `<div class="ddiff-row knowledge-diff-row${cls ? ` ${cls}` : ''}"><span class="ddiff-sign" aria-hidden="true">${sign}</span>`
            + `<code class="knowledge-diff-text">${esc(r.text)}</code></div>`;
    }).join('');
    return rows ? `${label('Change from the stored file')}<div class="knowledge-diff">${rows}</div>` : '';
}

/** The write URLs and bodies of one format: `root` its route prefix, the ref fields, `file` the save and delete route. */
function writes(root, groupKey, refKey, file) {
    const base = ref => `${root}/${q(ref[groupKey])}`;
    return {
        groupKey,
        refKey,
        validateUrl: ref => `${base(ref)}/validate`,
        validateBody: (ref, text) => ({ [refKey]: ref[refKey], text }),
        saveUrl: ref => `${base(ref)}/${file}`,
        saveBody: (ref, text, digest) => ({ [refKey]: ref[refKey], text, expected_digest: digest ?? null }),
        deleteUrl: (ref, digest) => `${base(ref)}/${file}?${refKey}=${q(ref[refKey])}&digest=${q(digest)}`,
        createUrl: root,
    };
}

/** Key and value rows (`[{key, value}]` or `[label, value]` pairs); an empty value is left out. */
function kvHtml(pairs) {
    const rows = pairs.filter(([, v]) => v !== '' && v != null)
        .map(([k, v]) => `<span class="key">${esc(k)}</span><span class="val">${v}</span>`).join('');
    return rows ? `<div class="kv knowledge-fields">${rows}</div>` : '';
}

const chips = (items, cls = 'dbadge') => texts(items).map(t => `<span class="${cls}">${esc(t)}</span>`).join(' ');

/** A document record for the controller: the stored text as sent, never trimmed or re-encoded. */
function docRecord(d, ref, labelText, viewHtml) {
    return {
        ref,
        label: labelText,
        text: typeof d.text === 'string' ? d.text : '',
        digest: typeof d.digest === 'string' ? d.digest : null,
        editable: d.editable === true,
        reason: typeof d.reason === 'string' ? d.reason : null,
        viewHtml,
    };
}

// --- OKF bundles ---

const RESERVED_REASON = 'index.md and log.md are kept by the OKF format and open view only';

function conceptButton(bundle, id, text) {
    return `<button class="btn btn-sm" data-action="knowledge" data-k="open-concept" data-bundle="${esc(bundle)}" data-id="${esc(id)}" title="${esc(id)}">${esc(text)}</button>`;
}

function linksHtml(title, bundle, rows) {
    const buttons = asArray(rows).filter(r => isObject(r) && typeof r.id === 'string')
        .map(r => conceptButton(bundle, r.id, r.title || r.id)).join('');
    return buttons ? `${label(title)}<div class="knowledge-links">${buttons}</div>` : '';
}

function conceptRow(bundle, c) {
    const flags = chips(c.flags);
    return `<div class="library-row" data-name="${esc(c.id)}"><span class="library-name" title="${esc(c.id)}">${esc(c.title || c.id)}</span>`
        + `<span class="library-meta">${esc(c.type || '')}</span>${flags}`
        + `${conceptButton(bundle, c.id, 'Open')}</div>`;
}

function overviewHtml(d, name) {
    const reserved = texts(d.reserved).filter(s => s === 'index' || s === 'log')
        .map(s => conceptButton(name, s, `${s}.md`)).join('');
    return `<h3 class="knowledge-title">${esc(name)}</h3>`
        + note(`OKF ${d.okf_version || 'version not declared'}, ${num(d.count)} concepts`)
        + (d.incomplete ? note(d.incomplete) : '')
        + (reserved ? `<div class="knowledge-links">${reserved}</div>` : '')
        + issuesHtml(d.issues, d.issues_truncated)
        + (d.index_text ? `${label('index.md')}<div class="md-body knowledge-body">${renderMarkdown(d.index_text)}</div>` : note('This bundle has no index.md.'));
}

function conceptView(d, ref) {
    const v = asObject(d.view);
    const extra = asArray(v.extra).filter(isObject).map(r => [r.key, esc(r.value)]);
    const list = items => texts(items).map(t => `<div>${esc(t)}</div>`).join('');
    return `<h3 class="knowledge-title">${esc(v.title || ref.id)}</h3>`
        + kvHtml([
            ['Id', `<code>${esc(ref.id)}</code>`],
            ['Type', esc(v.type)],
            ['Trust', v.trust ? `${esc(v.trust)} <span class="text-dim">(claimed by bundle)</span>` : ''],
            ['Flags', chips(v.flags)],
            ['Description', esc(v.description)],
            ['Status', esc(v.status)],
            ['Resource', esc(v.resource)],
            ['Stale after', esc(v.stale_after)],
            ['Generated', esc(v.generated)],
            ['Tags', chips(v.tags)],
            ['Sources', list(v.sources)],
            ['Verified', list(v.verified)],
            ...extra,
        ])
        + (v.body ? `<div class="md-body knowledge-body">${renderMarkdown(v.body)}</div>` : '')
        + linksHtml('Links to', ref.bundle, d.outgoing)
        + linksHtml('Linked from', ref.bundle, d.backlinks)
        + issuesHtml(d.issues, d.issues_truncated);
}

export const OKF = {
    notConfigured: 'No OKF folder configured. Start the monitor with --okf DIR.',
    list: listOkfBundles,
    listHtml(data) {
        if (!data.configured) return empty(this.notConfigured);
        if (!data.bundles.length) return empty('No bundles yet.');
        const rows = data.bundles.map(b => `<div class="library-row" data-name="${esc(b.name)}"><span class="library-name">${esc(b.name)}</span>`
            + `<button class="btn btn-sm" data-action="knowledge" data-k="open-bundle" data-name="${esc(b.name)}">Open</button></div>`).join('');
        return rows + (data.skipped ? note(`${num(data.skipped)} folders are not listed (a link, a dot name or a name the safe-name rule refuses).`) : '');
    },
    groupUrl(name, filter) {
        const params = [['type', filter?.type], ['q', filter?.q]].filter(([, v]) => v).map(([k, v]) => `${k}=${q(v)}`);
        return `/api/okf/${q(name)}${params.length ? `?${params.join('&')}` : ''}`;
    },
    groupView(reply, name) {
        const d = asObject(reply);
        const concepts = asArray(d.concepts).filter(c => isObject(c) && typeof c.id === 'string');
        const browse = concepts.length
            ? concepts.map(c => conceptRow(name, c)).join('') + (d.truncated ? note('More concepts match than are shown: narrow the search.') : '')
            : empty('No concepts match.');
        return { browse, detail: overviewHtml(d, name), doc: null };
    },
    afterGroup(reply, first) {
        const filter = $('knowledge-okf-filter');
        if (filter) filter.hidden = false;
        const search = $('knowledge-okf-q');
        if (first && search) search.value = '';
        const sel = $('knowledge-okf-type');
        if (!sel) return;
        if (first) sel.value = '';
        const types = texts(asObject(reply).types).map(t => ({ id: t, name: t }));
        fillSelect(sel, [{ label: '', rows: [{ id: '', name: 'All types' }, ...types] }], 'All types');
    },
    docUrl: ref => `/api/okf/${q(ref.bundle)}/concept?id=${q(ref.id)}`,
    toDoc(reply, ref) {
        const d = asObject(reply);
        const reserved = d.reason === 'reserved';
        const doc = docRecord(d, ref, `${ref.bundle} / ${ref.id}.md`, reserved
            ? `<h3 class="knowledge-title">${esc(ref.id)}.md</h3>${note(RESERVED_REASON)}${d.text ? `<div class="md-body knowledge-body">${renderMarkdown(d.text)}</div>` : ''}`
            : conceptView(d, ref));
        if (reserved) Object.assign(doc, { editable: false, reason: RESERVED_REASON });
        return doc;
    },
    ...writes('/api/okf', 'bundle', 'id', 'concept'),
    deletable: doc => doc.editable,
    createBody: name => ({ name }),
    newDoc: { label: 'New concept', refLabel: 'Concept id, for example concepts/my-topic', template: '---\ntype: Concept\ntitle: New concept\n---\n# New concept\n' },
};

// --- Agent Skills folders ---

const SKILL_MD = 'SKILL.md';

function fileButton(folder, path) {
    return `<button class="btn btn-sm knowledge-file" data-action="knowledge" data-k="open-file" data-folder="${esc(folder)}" data-path="${esc(path)}">${esc(path)}</button>`;
}

function skillRow(s) {
    const counts = `${num(s.errors)} errors, ${num(s.warnings)} warnings`;
    const named = s.name && s.name !== s.folder ? ` (${s.name})` : '';
    return `<div class="library-row" data-name="${esc(s.folder)}"><span class="library-name">${esc(s.folder + named)}</span>`
        + `<span class="library-meta knowledge-desc">${esc(s.description || '')}</span><span class="library-meta">${esc(counts)}</span>`
        + `${s.editable === false ? '<span class="dbadge" title="This skill opens view only">view only</span>' : ''}`
        + `<button class="btn btn-sm" data-action="knowledge" data-k="open-skill" data-name="${esc(s.folder)}">Open</button></div>`;
}

function skillView(d, folder) {
    const rows = asArray(d.frontmatter).filter(isObject).map(r => [
        r.key,
        r.key === 'allowed-tools' ? `${esc(r.value)} <span class="text-dim">(reported, never enforced)</span>` : esc(r.value),
    ]);
    return `<h3 class="knowledge-title">${esc(d.name || folder)}</h3>`
        + (d.description ? `<p class="knowledge-desc-text">${esc(d.description)}</p>` : '')
        + (rows.length ? `${label('Frontmatter')}${kvHtml(rows)}` : '')
        + (d.body ? `<div class="md-body knowledge-body">${renderMarkdown(d.body)}</div>` : '')
        + issuesHtml(d.issues, d.issues_truncated);
}

export const SKILLS = {
    notConfigured: 'No skills folder configured. Start the monitor with --skills DIR.',
    list: listSkills,
    listHtml(data) {
        if (!data.configured) return empty(this.notConfigured);
        const notes = [data.incomplete, data.skipped].filter(Boolean).map(note).join('')
            + (data.hidden ? note(`${num(data.hidden)} folders with control characters in their names are not listed.`) : '')
            + (data.truncated ? note('More skills exist than are listed here.') : '');
        const rows = data.skills.length ? data.skills.map(skillRow).join('') : empty('No skills yet.');
        return rows + notes + issuesHtml(data.issues);
    },
    groupUrl: name => `/api/skills/${q(name)}`,
    groupView(reply, name) {
        const d = asObject(reply);
        const files = [SKILL_MD, ...texts(d.files)].map(p => fileButton(name, p)).join('');
        const browse = `${label(`Files of ${name}`)}<div class="knowledge-links">${files}</div>`
            + (d.files_truncated ? note('More files exist than are listed here.') : '');
        return { browse, detail: null, doc: this.toDoc(d, { folder: name, path: SKILL_MD }) };
    },
    docUrl: ref => (ref.path === SKILL_MD
        ? `/api/skills/${q(ref.folder)}`
        : `/api/skills/${q(ref.folder)}/file?path=${q(ref.path)}`),
    toDoc(reply, ref) {
        const d = asObject(reply);
        const view = ref.path === SKILL_MD
            ? skillView(d, ref.folder)
            : `<h3 class="knowledge-title">${esc(ref.path)}</h3>${note(`A file of the skill ${ref.folder}, shown as stored in the text box.`)}`
                + (/\.md$/i.test(ref.path) && d.text ? `<div class="md-body knowledge-body">${renderMarkdown(d.text)}</div>` : '');
        return docRecord(d, ref, `${ref.folder} / ${ref.path}`, view);
    },
    ...writes('/api/skills', 'folder', 'path', 'file'),
    deletable: doc => doc.editable && doc.ref.path !== SKILL_MD,   // SKILL.md goes with its folder, never alone
    createBody: name => ({ folder: name }),
    newDoc: { label: 'New file', refLabel: 'File path in the skill, for example notes/usage.md', template: '' },
};

export const ADAPTERS = { okf: OKF, skills: SKILLS };
