// FSM-LLM Monitor — Launch Modal

import { state, DEFAULT_AGENT_TYPE } from '../services/state.js';
import { fetchJson, postJson, loadAgentTypes, agentRow, toolsRequired, listLibrary, validateFsm } from '../services/api.js';
import { $, esc, numVal, intVal, fillSelect, findingsHtml, showError, showStatus, showToast, launchedNotStartedText, openDialog, closeDialog } from '../utils/dom.js';

// Forward references (set by app.js)
let _showPage, _refreshInstances, _showConversationInDrawer;

export function setDeps(deps) {
    _showPage = deps.showPage;
    _refreshInstances = deps.refreshInstances;
    _showConversationInDrawer = deps.showConversationInDrawer;
}

export function showLaunchModal() {
    openDialog($('launch-modal'), 'flex', $('launch-fsm-label'));
    loadLaunchPresets();
    loadWorkflowPresets();
    checkCapabilities();
    loadLaunchAgents();
    populateToolTemplates();
    _clearLaunchStatuses();
    loadLibrary();
}

// Bumped by every close: a launch captures it at its click and its 500 ms window acts only on the same
// open modal. A plain counter, so a close and a reopen cancel it too.
let _modalEpoch = 0;

export function closeLaunchModal() {
    _modalEpoch++;
    closeDialog($('launch-modal'));
}

function _clearLaunchStatuses() {
    for (const id of ['launch-fsm-status', 'launch-wf-status', 'launch-agent-status', 'launch-library-result']) {
        const el = $(id);
        if (el) el.innerHTML = '';
    }
}

async function checkCapabilities() {
    try {
        state.capabilities = await fetchJson('/api/capabilities');
        const wfUnavail = $('launch-wf-unavailable');
        const agentUnavail = $('launch-agent-unavailable');
        if (wfUnavail) wfUnavail.style.display = state.capabilities.workflows ? 'none' : 'block';
        if (agentUnavail) agentUnavail.style.display = state.capabilities.agents ? 'none' : 'block';
    } catch (e) {
        // Keep the last known flags (permissive by default): the server answers a launch it cannot run with a 400.
        console.error('checkCapabilities:', e);
        showToast(`Could not check the installed extensions: ${e.message}. Launching is still tried.`, 'error');
    }
}

export function toggleLaunchFSMSource() {
    const source = $('launch-fsm-source').value;
    $('launch-fsm-preset-section').style.display = source === 'preset' ? 'block' : 'none';
    $('launch-fsm-json-section').style.display = source === 'json' ? 'block' : 'none';
}

async function loadLaunchPresets() {
    if (state.presets) { renderLaunchPresets(state.presets); return; }
    try {
        state.presets = await fetchJson('/api/presets');
        renderLaunchPresets(state.presets);
    } catch (e) {
        console.error('loadLaunchPresets:', e);
    }
}

async function loadWorkflowPresets() {
    const sel = $('launch-wf-preset');
    if (!sel) return;
    try {
        if (!state.workflowPresets) {
            const data = await fetchJson('/api/workflow/presets');
            state.workflowPresets = data.workflows || [];
        }
        sel.innerHTML = '';
        if (!state.workflowPresets.length) {
            sel.innerHTML = '<option value="">No workflow presets available</option>';
            return;
        }
        for (const p of state.workflowPresets) {
            const opt = document.createElement('option');
            opt.value = p.id;
            opt.textContent = p.name || p.id;
            opt.title = p.description || '';
            sel.appendChild(opt);
        }
    } catch (e) {
        console.error('loadWorkflowPresets:', e);
    }
}

function renderLaunchPresets(presets) {
    const items = presets.fsm || [];
    const container = $('launch-preset-list');
    if (!container) return;

    const categories = ['all'];
    for (const item of items) {
        const cat = item.category || 'other';
        if (!categories.includes(cat)) categories.push(cat);
    }

    let filterHtml = '<div class="preset-filters">';
    for (const c of categories) {
        filterHtml += `<button class="btn preset-filter-btn${c === 'all' ? ' btn-primary' : ''}" data-cat="${esc(c)}" data-action="filter-presets">${esc(c)}</button>`;
    }
    filterHtml += '</div>';
    container.innerHTML = filterHtml;

    const listDiv = document.createElement('div');
    listDiv.id = 'preset-items';
    listDiv.className = 'preset-items';
    container.appendChild(listDiv);

    for (const p of items) {
        const card = document.createElement('div');
        card.className = 'preset-card';
        card.setAttribute('data-category', p.category || 'other');
        card.setAttribute('data-action', 'select-preset');
        card.setAttribute('role', 'button');
        card.setAttribute('tabindex', '0');
        card.setAttribute('aria-pressed', 'false');
        card.setAttribute('data-preset-id', p.id);
        card.setAttribute('data-preset-name', p.name);
        card.innerHTML = `<div class="preset-name">${esc(p.name)}</div><div class="preset-category">${esc(p.category || '')}</div><div class="preset-desc">${esc(p.description || '')}</div>`;
        listDiv.appendChild(card);
    }
}

export function filterPresets(cat) {
    let visibleCount = 0;
    document.querySelectorAll('#preset-items .preset-card').forEach(card => {
        const show = cat === 'all' || card.getAttribute('data-category') === cat;
        card.style.display = show ? '' : 'none';
        if (show) visibleCount++;
    });
    document.querySelectorAll('.preset-filter-btn').forEach(btn => {
        btn.className = btn.getAttribute('data-cat') === cat ? 'btn preset-filter-btn btn-primary' : 'btn preset-filter-btn';
    });
    let emptyMsg = $('preset-items')?.querySelector('.preset-empty-msg');
    if (visibleCount === 0) {
        if (!emptyMsg) {
            emptyMsg = document.createElement('div');
            emptyMsg.className = 'empty-state preset-empty-msg';
            emptyMsg.textContent = 'No presets in this category';
            $('preset-items')?.appendChild(emptyMsg);
        }
        emptyMsg.style.display = '';
    } else if (emptyMsg) {
        emptyMsg.style.display = 'none';
    }
}

export function selectPreset(card) {
    const id = card.getAttribute('data-preset-id');
    const name = card.getAttribute('data-preset-name');
    $('launch-fsm-preset-id').value = id;
    $('launch-preset-list')?.querySelectorAll('.preset-card').forEach(c => {
        c.classList.remove('selected');
        c.setAttribute('aria-pressed', 'false');
    });
    card.classList.add('selected');
    card.setAttribute('aria-pressed', 'true');
    // The label is the preset's name while it is empty or still the name this function filled in last; a label the user typed stays.
    const labelEl = $('launch-fsm-label');
    if (!labelEl.value || labelEl.value === labelEl.dataset.auto) {
        const filled = name.replace(/\s*\(.*\)/, '');
        labelEl.value = filled;
        labelEl.dataset.auto = filled;
    }
}

/** A function that re-enables a launch button with its idle *label*. */
function _resetter(btn, label) {
    const mine = btn ? (btn._launch = (btn._launch || 0) + 1) : 0;  // a newer launch owns the button: an older one never frees it
    return () => { if (btn && btn._launch === mine) { btn.disabled = false; btn.textContent = label; } };
}

/** The 500 ms window after a launch (the button stays disabled in it): close the modal and show Control only if
 *  the modal the click came from is still open, then run `after`; the button comes back in every case. */
function _afterLaunch(epoch, resetBtn, after) {
    setTimeout(() => {
        if (epoch === _modalEpoch) { closeLaunchModal(); _showPage?.('control'); after?.(); }
        resetBtn();
    }, 500);
}

export async function doLaunchFSM(btn) {
    const _resetBtn = _resetter(btn, 'Launch FSM');
    const epoch = _modalEpoch;
    if (btn) { btn.disabled = true; btn.textContent = 'Launching...'; }

    const source = $('launch-fsm-source').value;
    const modelVal = $('launch-fsm-model').value.trim();
    const body = { temperature: numVal('launch-fsm-temp', 0.5), label: $('launch-fsm-label').value };
    if (modelVal) body.model = modelVal;

    if (source === 'preset') {
        body.preset_id = $('launch-fsm-preset-id').value;
        if (!body.preset_id) { showError('launch-fsm-status', 'Select a preset'); _resetBtn(); return; }
    } else {
        try { body.fsm_json = JSON.parse($('launch-fsm-json').value); }
        catch { showError('launch-fsm-status', 'Invalid JSON'); _resetBtn(); return; }
    }

    await _launchFsmBody(body, epoch, _resetBtn);
}

/** POST /api/fsm/launch with `body` (a preset, pasted JSON or a library name), start one conversation, then the 500 ms window. */
async function _launchFsmBody(body, epoch, _resetBtn) {
    let data;
    try {
        data = await postJson('/api/fsm/launch', body);
    } catch (e) {
        showError('launch-fsm-status', `Launch failed: ${e.message}`);
        _resetBtn();
        return;
    }
    // The instance exists from here on: a failure below is never "Launch failed" (a retry would make a second one).
    showStatus('launch-fsm-status', `Launched: ${data.label || data.instance_id}`, 'success');
    _refreshInstances?.();
    let startData = null;
    try {
        startData = await postJson(`/api/fsm/${encodeURIComponent(data.instance_id)}/start`, { initial_context: {} });
    } catch (e) {
        showError('launch-fsm-status', launchedNotStartedText(data, e));
        showToast(launchedNotStartedText(data, e), 'error');  // the modal closes in 500 ms
    }
    // The button stays disabled until the window ends (no second POST inside it).
    _afterLaunch(epoch, _resetBtn, () => {
        if (startData?.conversation_id) _showConversationInDrawer?.(data.instance_id, startData.conversation_id);
    });
}

// --- Library (`fsm-llm-monitor --library DIR`) ---

let _libraryLoad = 0;
let _validateSeq = 0;

function _libraryRowHtml(r) {
    const name = esc(r.name);
    const states = Number.isFinite(Number(r.states)) ? Number(r.states) : 0;
    const badge = r.valid ? '<span class="badge badge-completed">valid</span>' : '<span class="badge badge-failed">invalid</span>';
    const launchOff = r.valid ? '' : ' disabled title="The loader refuses this FSM: Validate shows why"';
    return `<div class="library-row" title="${esc(r.description || '')}">`
        + `<span class="library-name">${name}</span>`
        + `<span class="library-meta">${states} states</span>${badge}`
        + `<button class="btn btn-sm btn-primary" data-action="launch-library-fsm" data-name="${name}"${launchOff}>Launch</button>`
        + `<button class="btn btn-sm" data-action="validate-library-fsm" data-name="${name}">Validate</button>`
        + '</div>';
}

/** A saved workflow or agent: its kind instead of a state count; Launch and Validate carry the kind (`data-kind`). */
function _executableRowHtml(r) {
    const name = esc(r.name), kind = esc(r.kind);
    const badge = r.valid ? '<span class="badge badge-completed">valid</span>' : '<span class="badge badge-failed">invalid</span>';
    const launchOff = r.valid ? '' : ' disabled title="The registry refuses this document: Validate shows why"';
    return `<div class="library-row" title="${esc(r.description || '')}">`
        + `<span class="library-name">${name}</span>`
        + `<span class="library-meta">${kind}</span>${badge}`
        + `<button class="btn btn-sm btn-primary" data-action="launch-library-executable" data-name="${name}" data-kind="${kind}"${launchOff}>Launch</button>`
        + `<button class="btn btn-sm" data-action="validate-library-fsm" data-name="${name}" data-kind="${kind}">Validate</button>`
        + '</div>';
}

/** The input every saved workflow or agent launches with: an agent's task, or a workflow's inputs as a JSON object. */
const _EXECUTABLE_INPUT = '<input type="text" id="launch-library-input" class="library-input" spellcheck="false" autocomplete="off"'
    + ' placeholder="Agent task, or a workflow\'s inputs as a JSON object" aria-label="Input of a saved workflow or agent">';

/** The Library list: rows with a Launch and a Validate button, or one line when no library is configured or it is empty. */
function _libraryHtml(lib) {
    if (!lib.configured) {
        return '<div class="empty-state">No library configured. Start the monitor with <code>--library DIR</code> to save and reuse FSMs.</div>';
    }
    const executables = lib.executables || [];
    if (!lib.fsms.length && !executables.length) return '<div class="empty-state">Library is empty. Build an FSM in the Builder and save it to the library.</div>';
    const docs = executables.length
        ? `<div class="library-subtitle">Workflows and agents</div>${_EXECUTABLE_INPUT}${executables.map(_executableRowHtml).join('')}` : '';
    return lib.fsms.map(_libraryRowHtml).join('') + docs;
}

/** Fill the Library list from GET /api/library; a 404 (no `--library`) is an empty-state line, never an error. */
export async function loadLibrary() {
    const box = $('launch-library-list');
    if (!box) return;
    const mine = ++_libraryLoad;
    let html;
    try {
        html = _libraryHtml(await listLibrary());
    } catch (e) {
        console.error('loadLibrary:', e);
        html = `<div class="empty-state">${esc(`The library failed to load: ${e.message}`)}</div>`;
    }
    if (mine === _libraryLoad) box.innerHTML = html;  // a newer load owns the list
}

/** Launch the library FSM named on the button (`data-name`) with the model, temperature and label fields of the tab. */
export async function doLaunchLibraryFSM(btn) {
    const name = btn?.dataset?.name;
    if (!name) return;
    const _resetBtn = _resetter(btn, 'Launch');
    const epoch = _modalEpoch;
    btn.disabled = true;
    btn.textContent = 'Launching...';
    const body = { library_name: name, temperature: numVal('launch-fsm-temp', 0.5), label: $('launch-fsm-label').value || name };
    const modelVal = $('launch-fsm-model').value.trim();
    if (modelVal) body.model = modelVal;
    await _launchFsmBody(body, epoch, _resetBtn);
}

/** Launch the saved workflow or agent named on the button (`data-name`, `data-kind`): a workflow by `library_name`, an agent by id with the task of the input. */
export async function doLaunchLibraryExecutable(btn) {
    const name = btn?.dataset?.name, kind = btn?.dataset?.kind;
    if (!name || !['workflow', 'agent'].includes(kind)) return;
    const input = ($('launch-library-input')?.value || '').trim();
    let body, url;
    if (kind === 'agent') {
        if (!input) { showError('launch-library-result', 'Enter a task for the agent'); return; }
        url = '/api/agent/launch';
        body = { agent_type: name, task: input, tools: [], label: name };
    } else {
        let context = {};
        if (input) {
            try { context = JSON.parse(input); } catch { context = null; }
            if (!context || typeof context !== 'object' || Array.isArray(context)) {
                showError('launch-library-result', "A workflow's inputs are a JSON object");
                return;
            }
        }
        url = '/api/workflow/launch';
        body = { library_name: name, initial_context: context, label: name };
    }
    const modelVal = $('launch-fsm-model').value.trim();
    if (modelVal) body.model = modelVal;
    const _resetBtn = _resetter(btn, 'Launch');
    const epoch = _modalEpoch;
    btn.disabled = true;
    btn.textContent = 'Launching...';
    try {
        const data = await postJson(url, body);
        showStatus('launch-library-result', `Launched: ${data.label || data.instance_id}`, 'success');
        _refreshInstances?.();
        _afterLaunch(epoch, _resetBtn);
        return;
    } catch (e) {
        showError('launch-library-result', `Launch failed: ${e.message}`);
    }
    _resetBtn();
}

/** Validate the library document named on the button (POST /api/fsm/validate; a workflow or agent sends its `kind`) and list its errors and warnings. */
export async function validateLibraryFSM(btn) {
    const name = btn?.dataset?.name;
    if (!name) return;
    const mine = ++_validateSeq;
    btn.disabled = true;
    showStatus('launch-library-result', `Validating ${name}...`, 'info');
    try {
        const verdict = await validateFsm(btn.dataset.kind ? { library_name: name, kind: btn.dataset.kind } : { library_name: name });
        if (mine !== _validateSeq) return;  // a newer Validate owns the result
        const head = verdict.is_valid
            ? '<span class="badge badge-completed">VALID</span>' : '<span class="badge badge-failed">INVALID</span>';
        $('launch-library-result').innerHTML = `${head} ${esc(name)}`
            + findingsHtml('Errors', verdict.errors) + findingsHtml('Warnings', verdict.warnings);
    } catch (e) {
        if (mine === _validateSeq) showError('launch-library-result', `Validate failed: ${e.message}`);
    } finally {
        btn.disabled = false;
    }
}

export async function doLaunchWorkflow(btn) {
    const _resetBtn = _resetter(btn, 'Launch Workflow');
    const epoch = _modalEpoch;
    if (btn) { btn.disabled = true; btn.textContent = 'Launching...'; }

    if (!state.capabilities.workflows) {
        showError('launch-wf-status', 'Workflow extension not installed');
        _resetBtn(); return;
    }

    const presetId = $('launch-wf-preset')?.value;
    if (!presetId) {
        showError('launch-wf-status', 'Select a workflow preset'); _resetBtn(); return;
    }
    const body = { preset_id: presetId, label: $('launch-wf-label').value };
    const ctxText = $('launch-wf-context').value.trim();
    if (ctxText) {
        try { body.initial_context = JSON.parse(ctxText); }
        catch { showError('launch-wf-status', 'Invalid JSON context'); _resetBtn(); return; }
    }

    try {
        const data = await postJson('/api/workflow/launch', body);
        showStatus('launch-wf-status', `Launched: ${data.label || data.instance_id}`, 'success');
        _refreshInstances?.();
        _afterLaunch(epoch, _resetBtn);
        return;
    } catch (e) {
        showError('launch-wf-status', `Launch failed: ${e.message}`);
    }
    _resetBtn();
}

// --- Tool Templates ---

const TOOL_TEMPLATES = [
    { name: 'search', description: 'Search the web for information on a topic', stub_response: 'Found 3 results:\n1. Wikipedia article on the topic\n2. Research paper with key findings\n3. News article with recent developments' },
    { name: 'calculate', description: 'Perform a mathematical calculation', stub_response: '42' },
    { name: 'get_weather', description: 'Get the current weather for a location', stub_response: 'Current weather: 22°C, partly cloudy, humidity 65%, wind 12 km/h NW' },
    { name: 'read_file', description: 'Read the contents of a file at the given path', stub_response: 'File contents:\n# Example Document\nThis is the content of the requested file.' },
    { name: 'write_file', description: 'Write content to a file at the given path', stub_response: 'File written successfully' },
    { name: 'run_code', description: 'Execute a code snippet and return the output', stub_response: 'Output: Hello, World!\nExecution time: 0.001s' },
    { name: 'query_database', description: 'Execute a SQL query against the database', stub_response: 'Results: 5 rows returned\n| id | name | value |\n| 1 | alpha | 100 |\n| 2 | beta | 200 |' },
    { name: 'send_email', description: 'Send an email to the specified recipient', stub_response: 'Email sent successfully to recipient' },
    { name: 'fetch_url', description: 'Fetch the content of a web page at the given URL', stub_response: 'Page title: Example Page\nContent: This is the main content of the fetched web page with relevant information.' },
    { name: 'translate', description: 'Translate text from one language to another', stub_response: 'Translation: [Translated text in the target language]' },
    { name: 'summarize', description: 'Summarize a long text into key points', stub_response: 'Summary:\n- Key point 1: Main finding\n- Key point 2: Supporting evidence\n- Key point 3: Conclusion' },
    { name: 'analyze_sentiment', description: 'Analyze the sentiment of the given text', stub_response: 'Sentiment: Positive (confidence: 0.87)\nKey phrases: good experience, highly recommend, excellent service' },
    { name: 'list_files', description: 'List files in a directory', stub_response: 'Files:\n- document.pdf\n- data.csv\n- report.txt\n- image.png' },
    { name: 'create_chart', description: 'Create a chart or visualization from data', stub_response: 'Chart created: bar chart with 5 data points showing quarterly revenue growth' },
    { name: 'schedule_task', description: 'Schedule a task for future execution', stub_response: 'Task scheduled for 2025-01-15 at 09:00 UTC' },
];

function populateToolTemplates() {
    const select = $('launch-tool-template');
    if (!select) return;
    const options = [['', '-- Add a tool from templates --'], ...TOOL_TEMPLATES.map(t => [t.name, `${t.name} — ${t.description}`])];
    select.replaceChildren(...options.map(([value, text]) => {
        const opt = document.createElement('option');
        opt.value = value;
        opt.textContent = text;
        return opt;
    }));
}

export function addToolFromTemplate() {
    const select = $('launch-tool-template');
    if (!select || !select.value) return;
    const tmpl = TOOL_TEMPLATES.find(t => t.name === select.value);
    if (!tmpl) return;

    // Check for duplicate
    const existing = getStubTools();
    if (existing.some(t => t.name === tmpl.name)) {
        showError('launch-agent-status', `Tool "${tmpl.name}" already added`);
        return;
    }

    _addToolRow(tmpl.name, tmpl.description, tmpl.stub_response);
    select.value = '';
}

function _addToolRow(name, description, stubResponse) {
    const container = $('launch-agent-tools');
    const row = document.createElement('div');
    row.className = 'stub-tool-row';
    row.innerHTML =
        `<input type="text" placeholder="Name" class="stub-name" value="${esc(name || '')}">` +
        `<input type="text" placeholder="Description" class="stub-desc" value="${esc(description || '')}">` +
        `<input type="text" placeholder="Stub response" class="stub-resp" value="${esc(stubResponse || 'Tool executed successfully')}">` +
        '<button data-action="remove-stub-tool">&times;</button>';
    container.appendChild(row);
}

// --- Stub Tools ---

export function addStubTool() {
    _addToolRow('', '', 'Tool executed successfully');
}

function getStubTools() {
    const tools = [];
    document.querySelectorAll('#launch-agent-tools .stub-tool-row').forEach(row => {
        const name = row.querySelector('.stub-name').value.trim();
        const desc = row.querySelector('.stub-desc').value.trim();
        const resp = row.querySelector('.stub-resp').value.trim();
        if (name && desc) tools.push({ name, description: desc, stub_response: resp || 'Tool executed successfully' });
    });
    return tools;
}

/** Fill the agent select from the launchable rows of GET /api/agent/types, then show the tools it takes. */
async function loadLaunchAgents() {
    const sel = $('launch-agent-type');
    if (!sel) return;
    const rows = (await loadAgentTypes()).filter(r => r.launchable);
    fillSelect(sel, [
        { label: 'Needs tools', rows: rows.filter(r => r.needs_tools) },
        { label: 'No tools needed', rows: rows.filter(r => !r.needs_tools) },
    ], 'No agent types available', DEFAULT_AGENT_TYPE);
    onAgentTypeChange();
}

export function onAgentTypeChange() {
    const takesTools = agentRow($('launch-agent-type')?.value)?.takes_tools;
    const toolWrapper = $('launch-agent-tools-wrapper');
    if (toolWrapper) toolWrapper.style.display = takesTools ? '' : 'none';
}

export async function doLaunchAgent(btn) {
    const _resetBtn = _resetter(btn, 'Launch Agent');
    const epoch = _modalEpoch;
    if (btn) { btn.disabled = true; btn.textContent = 'Launching...'; }

    if (!state.capabilities.agents) {
        showError('launch-agent-status', 'Agent extension not installed');
        _resetBtn(); return;
    }

    const agentType = $('launch-agent-type').value;
    if (!agentType) {
        showError('launch-agent-status', 'No agent type available');
        _resetBtn(); return;
    }
    const tools = agentRow(agentType)?.takes_tools ? getStubTools() : [];
    if (toolsRequired(agentType) && tools.length === 0) {
        showError('launch-agent-status', `Add at least one tool for ${agentType}`);
        _resetBtn(); return;
    }

    const task = $('launch-agent-task').value.trim();
    if (!task) { showError('launch-agent-status', 'Enter a task'); _resetBtn(); return; }

    const agentModel = $('launch-agent-model').value.trim();
    const body = {
        agent_type: agentType, task, max_iterations: intVal('launch-agent-iters', 10),
        tools, label: $('launch-agent-label').value,
    };
    if (agentModel) body.model = agentModel;

    try {
        const data = await postJson('/api/agent/launch', body);
        showStatus('launch-agent-status', `Launched: ${data.label || data.instance_id}`, 'success');
        _refreshInstances?.();
        _afterLaunch(epoch, _resetBtn);
        return;
    } catch (e) {
        showError('launch-agent-status', `Launch failed: ${e.message}`);
    }
    _resetBtn();
}
