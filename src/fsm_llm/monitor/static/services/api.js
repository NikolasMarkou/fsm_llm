// FSM-LLM Monitor — HTTP Client
// Thin fetch wrapper with JSON error handling and the optional API key header.

import { getApiKey, requestApiKey } from './auth.js';
import { state } from './state.js';
import { launchedNotStartedText, showError, showStatus, showToast } from '../utils/dom.js';

function _withKey(opts) {
    const o = { ...(opts || {}) };
    const headers = new Headers(o.headers || {});
    const key = getApiKey();
    if (key) headers.set('X-API-Key', key);
    else headers.delete('X-API-Key');
    o.headers = headers;
    return o;
}

/**
 * Turn a FastAPI error `detail` into readable text. 422 bodies carry a list
 * of {loc, msg, type, ...}; other errors carry a string.
 */
function formatErrorDetail(detail, fallback) {
    if (detail == null || detail === '') return fallback || 'Request failed';
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) {
        const parts = detail.map(d => {
            if (d && typeof d === 'object') {
                const loc = Array.isArray(d.loc)
                    ? d.loc.filter(p => p !== 'body' && p !== 'query' && p !== 'path').join('.')
                    : '';
                const msg = d.msg || d.message || JSON.stringify(d);
                return loc ? `${loc}: ${msg}` : msg;
            }
            return String(d);
        }).filter(Boolean);
        return parts.length ? parts.join('; ') : (fallback || 'Request failed');
    }
    if (typeof detail === 'object') {
        return detail.msg || detail.message || JSON.stringify(detail);
    }
    return String(detail);
}

/** GET (or `opts.method`) `url` as JSON. A non-OK reply throws `Error(detail)` with `.status` and `.body`. */
export async function fetchJson(url, opts, _retried = false) {
    const resp = await fetch(url, _withKey(opts));
    if (!resp.ok) {
        let body;
        try { body = await resp.json(); } catch { body = null; }
        const detail = formatErrorDetail(body?.detail, resp.statusText || `HTTP ${resp.status}`);
        if (resp.status === 401 && !_retried) {
            // Prompt once (shared by concurrent requests) and retry this call
            // a single time with the saved key.
            const saved = await requestApiKey({
                message: `The server rejected the request (${detail}). Enter the monitor API key to continue.`,
            });
            if (saved) return fetchJson(url, opts, true);
        }
        const err = new Error(detail);
        err.status = resp.status;
        err.body = body;   // the parsed error body (null when it was not JSON), e.g. the issues of a refused Knowledge save
        throw err;
    }
    return resp.json();
}

export function postJson(url, data, opts) {
    return fetchJson(url, {
        ...opts,
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data),
    });
}

/** `use` the answer of GET /api/presets, fetched once and kept on `state.presets` (at once when it is already there). */
export async function loadPresets(use) {
    use(state.presets || (state.presets = await fetchJson('/api/presets')));
}

/**
 * Launch an FSM with `body`, then start one conversation on it with `startBody`; what happened is shown in `statusId`
 * (`okText(data)` for the launch). Null when the launch was refused, else `{data, startData}` (`startData` null: the start failed).
 */
export async function launchAndStart(body, startBody, statusId, okText, onLaunched) {
    let data;
    try { data = await postJson('/api/fsm/launch', body); }
    catch (e) { showError(statusId, `Launch failed: ${e.message}`); return null; }
    // The instance exists from here on: a failure below is never "Launch failed" (a retry would make a second one).
    showStatus(statusId, okText(data), 'success');
    onLaunched?.();
    try {
        return { data, startData: await postJson(`/api/fsm/${encodeURIComponent(data.instance_id)}/start`, startBody) };
    } catch (e) {
        showError(statusId, launchedNotStartedText(data, e));
        showToast(launchedNotStartedText(data, e), 'error');  // the view moves to Control in 500 ms
        return { data, startData: null };
    }
}

/**
 * The rows of GET /api/agent/types (`id`, `name`, `launchable`, `needs_tools`,
 * `takes_tools`, `tool_names`, `drawable`), fetched once and kept on `state.agentTypes`;
 * callers that ask while the fetch is in flight share it. A failed fetch shows one toast,
 * caches nothing (the next call retries) and gives [].
 */
export function loadAgentTypes() {
    if (state.agentTypes) return Promise.resolve(state.agentTypes);
    _agentTypesLoad ??= _fetchAgentTypes().finally(() => { _agentTypesLoad = null; });
    return _agentTypesLoad;
}

let _agentTypesLoad = null;

async function _fetchAgentTypes() {
    try {
        const data = await fetchJson('/api/agent/types');
        state.agentTypes = (Array.isArray(data?.agent_types) ? data.agent_types : [])
            .filter(r => r && typeof r.id === 'string');
        return state.agentTypes;
    } catch (e) {
        showToast(`Agent types failed to load: ${e.message || e}`, 'error');
        return [];
    }
}

/** The loaded row of an agent type id, or undefined (not loaded, or not a listed id). */
export function agentRow(id) {
    return (state.agentTypes || []).find(r => r.id === id);
}

/** True when launching `id` needs a stub tool typed by the user (a needs_tools row with no tool names of its own). */
export function toolsRequired(id) {
    const row = agentRow(id);
    return !!row?.needs_tools && !row.tool_names?.length;
}

/**
 * The library of `fsm-llm-monitor --library DIR` (GET /api/library): `{configured, fsms, executables}`, `fsms` being
 * the rows `{name, states, valid, mtime, description}` and `executables` the saved workflows and agents, rows
 * `{name, kind, valid, mtime, description}` (empty from a server that sends none). A 404 is no error: the monitor
 * was started with no library, so the answer is `{configured: false, fsms: [], executables: []}`. Any other failure
 * throws (`.status` set).
 */
export async function listLibrary() {
    try {
        const data = await fetchJson('/api/library');
        return { configured: true, fsms: _rowsWith(data?.fsms, 'name'), executables: _rowsWith(data?.executables, 'name') };
    } catch (e) {
        if (e.status === 404) return { configured: false, fsms: [], executables: [] };
        throw e;
    }
}

/**
 * Save a document under `name` (POST /api/library): `{name, path, warnings}`. An FSM (`kind` `fsm`, the default) goes in
 * `fsm_json`; a workflow or an agent goes in `document` with its `kind`. An existing name is a 409 unless `overwrite`
 * is true; the flag is always sent, so a save never replaces a file by omission.
 */
export function saveToLibrary(name, definition, overwrite, kind = 'fsm') {
    const body = kind === 'fsm' ? { name, fsm_json: definition } : { name, kind, document: definition };
    return postJson('/api/library', { ...body, overwrite: overwrite === true });
}

/** The verdict of POST /api/fsm/validate for `{fsm_json}` or `{library_name}` (exactly one): `{is_valid, errors, warnings, info}`. */
export function validateFsm(source) {
    return postJson('/api/fsm/validate', source);
}

/**
 * One Knowledge list (`/api/okf` or `/api/skills`) as `{configured: true, ...shape(reply)}`. Only a 404 whose detail is
 * exactly `<what> not configured` means the monitor was started without the flag: `{configured: false, ...shape({})}`.
 * Any other failure, another 404 included, throws (`.status` set).
 */
async function _knowledgeList(url, what, shape) {
    try {
        return { configured: true, ...shape(await fetchJson(url)) };
    } catch (e) {
        if (e.status === 404 && e.message === `${what} not configured`) return { configured: false, ...shape({}) };
        throw e;
    }
}

const _rowsWith = (rows, key) => (Array.isArray(rows) ? rows : []).filter(r => r && typeof r[key] === 'string');

/** The bundles of `fsm-llm-monitor --okf DIR` (GET /api/okf): `{configured, bundles: [{name}], skipped}`. */
export function listOkfBundles() {
    return _knowledgeList('/api/okf', 'okf', d => ({ bundles: _rowsWith(d?.bundles, 'name'), skipped: Number(d?.skipped) || 0 }));
}

/**
 * The skills of `fsm-llm-monitor --skills DIR` (GET /api/skills): `{configured, skills: [{folder, name, description,
 * errors, warnings, editable, reason}], truncated, hidden, incomplete, skipped, issues}`.
 */
export function listSkills() {
    return _knowledgeList('/api/skills', 'skills', d => ({
        skills: _rowsWith(d?.skills, 'folder'),
        truncated: d?.truncated === true,
        hidden: Number(d?.hidden) || 0,
        incomplete: typeof d?.incomplete === 'string' ? d.incomplete : null,
        skipped: typeof d?.skipped === 'string' ? d.skipped : null,
        issues: Array.isArray(d?.issues) ? d.issues : [],
    }));
}
