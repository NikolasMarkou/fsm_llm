// FSM-LLM Monitor: Knowledge page (OKF bundles and Agent Skills folders), the shared controller.
// One record per tab ('okf', 'skills'): the open group (a bundle or a skill folder) and the open document. The two
// formats are adapters (pages/knowledge_views.js); this module owns the requests and the panes:
//   list pane    #knowledge-<tab>-list     the bundles or the skills
//   browse area  #knowledge-<tab>-browse   below the list: the concepts of a bundle, the files of a skill
//   detail pane  #knowledge-<tab>-detail   a bundle overview, or a document (its view beside its stored text)
//   editor       #knowledge-<tab>-editor   the stored text, exactly as read (readonly in this step)
// Every pane has its own request token: a reply that is not the latest for its pane is dropped, success and
// failure alike. Opening a group moves the browse and the detail tokens, opening a document the detail token,
// a search the browse token only (an open document stays).

import { fetchJson } from '../services/api.js';
import { $, esc } from '../utils/dom.js';
import { ADAPTERS } from './knowledge_views.js';

const _state = {
    okf: { list: 0, browse: 0, detail: 0, group: null, overview: null, doc: null },
    skills: { list: 0, browse: 0, detail: 0, group: null, overview: null, doc: null },
};

const _id = (tab, part) => `knowledge-${tab}-${part}`;
const _failure = (what, e) => `<span class="error-message">${esc(`${what}: ${e?.message || e}`)}</span>`;
const _tabOf = name => (name === 'skills' ? 'skills' : 'okf');

/** The tab on screen: Skills when its tab content is the active one, else OKF. */
export function activeTab() {
    return $('knowledge-tab-skills')?.classList.contains('active') ? 'skills' : 'okf';
}

/** The document open in `tab` (`{ref, label, text, digest, editable, reason, viewHtml}`), or null. */
export function openDocument(tab) {
    return _state[_tabOf(tab)].doc;
}

/** Fill the list pane of `tab` (the active one by default): rows, the not-configured line, or one failure line. */
export async function loadKnowledge(tab = activeTab()) {
    const a = ADAPTERS[tab], s = _state[tab], box = $(_id(tab, 'list'));
    if (!a || !box) return;
    const mine = ++s.list;
    let html;
    try {
        html = a.listHtml(await a.list());
    } catch (e) {
        html = _failure('The list failed to load', e);
    }
    if (mine === s.list) box.innerHTML = html;
}

function _paintDetail(tab, html, doc) {
    const s = _state[tab], pane = $(_id(tab, 'detail'));
    s.doc = doc || null;
    if (!pane) return;
    pane.innerHTML = doc ? _docHtml(tab, doc) : html;
    // The text box gets the stored text as a value, never through markup, so it is the reply byte for byte.
    if (doc) { const editor = $(_id(tab, 'editor')); if (editor) editor.value = doc.text; }
}

function _docHtml(tab, doc) {
    const back = tab === 'okf' && _state.okf.overview != null
        ? '<button class="btn btn-sm" data-action="knowledge" data-k="overview">Bundle overview</button>' : '';
    const mode = doc.editable ? '' : `<span class="dbadge">view only</span>${doc.reason ? `<span class="text-small-dim">${esc(doc.reason)}</span>` : ''}`;
    return `<div class="knowledge-doc-head"><span class="knowledge-doc-name">${esc(doc.label)}</span>${mode}${back}</div>`
        + `<div class="knowledge-doc-body"><section class="knowledge-view">${doc.viewHtml}</section>`
        + `<section class="knowledge-raw"><label class="knowledge-label" for="${_id(tab, 'editor')}">Stored text</label>`
        + `<textarea id="${_id(tab, 'editor')}" class="knowledge-editor" readonly spellcheck="false" autocomplete="off"></textarea></section></div>`;
}

/**
 * Open the group `name` of `tab` (a bundle overview, a skill folder). With no `filter` it is a first open: the
 * browse area and the detail pane are painted. With a `filter` (OKF type and search) only the browse area is.
 */
export async function openGroup(tab, name, filter = null) {
    const a = ADAPTERS[tab], s = _state[tab];
    if (!a || typeof name !== 'string' || !name) return;
    const first = filter == null;
    const browse = ++s.browse;
    const detail = first ? ++s.detail : s.detail;
    if (first) { s.group = name; s.overview = null; }
    try {
        const reply = await fetchJson(a.groupUrl(name, filter));
        const view = a.groupView(reply, name);
        if (browse === s.browse) {
            const box = $(_id(tab, 'browse'));
            if (box) box.innerHTML = view.browse;
            a.afterGroup?.(reply, first);
        }
        if (first && detail === s.detail) {
            s.overview = view.detail;
            _paintDetail(tab, view.detail, view.doc);
        }
    } catch (e) {
        if (browse === s.browse) { const box = $(_id(tab, 'browse')); if (box) box.innerHTML = first ? '' : _failure('The search failed', e); }
        if (first && detail === s.detail) _paintDetail(tab, _failure(`${name} failed to open`, e), null);
    }
}

/** Open one document of `tab` (`ref`: {bundle, id} for OKF, {folder, path} for Skills) into the detail pane. */
export async function openDoc(tab, ref) {
    const a = ADAPTERS[tab], s = _state[tab];
    if (!a || !ref) return;
    const mine = ++s.detail;
    try {
        const reply = await fetchJson(a.docUrl(ref));
        if (mine === s.detail) _paintDetail(tab, '', a.toDoc(reply, ref));
    } catch (e) {
        if (mine === s.detail) _paintDetail(tab, _failure('The document failed to open', e), null);
    }
}

/** Show the overview of the open bundle again (kept from its open; no request). */
function _showOverview() {
    const s = _state.okf;
    if (s.overview == null) return;
    s.detail++;   // a document still loading must not paint over the overview
    _paintDetail('okf', s.overview, null);
}

/** Search the open bundle by the type filter and the search text (the browse area only). */
export function search() {
    const s = _state.okf;
    if (!s.group) return Promise.resolve();
    return openGroup('okf', s.group, { type: $('knowledge-okf-type')?.value || '', q: ($('knowledge-okf-q')?.value || '').trim() });
}

/** The `data-action="knowledge"` buttons, routed by `data-k`; the promise of the request it starts, if any. */
export function onAction(el) {
    const ds = el?.dataset || {};
    switch (ds.k) {
        case 'refresh': return loadKnowledge(_tabOf(ds.tab));
        case 'open-bundle': return openGroup('okf', ds.name);
        case 'open-skill': return openGroup('skills', ds.name);
        case 'open-concept': return ds.bundle && ds.id ? openDoc('okf', { bundle: ds.bundle, id: ds.id }) : Promise.resolve();
        case 'open-file': return ds.folder && ds.path ? openDoc('skills', { folder: ds.folder, path: ds.path }) : Promise.resolve();
        case 'overview': _showOverview(); return Promise.resolve();
        case 'search': return search();
        default: return Promise.resolve();
    }
}
