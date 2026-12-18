// Plan 6790f902 step 6: the Steps editor (pages/builder_steps.js) on the DOM stand-in.
import { el, serve, sleep, out } from './stub.mjs';
import * as steps from '../static/pages/builder_steps.js';
import * as builder from '../static/pages/builder.js';

const catalog = {
    agents: [
        { id: 'react', label: 'Agent with tools (react)', group: 'With tools', takes_tools: true, description: '' },
        { id: 'orchestrator', label: 'Decompose and reason', group: 'Decompose and reason', takes_tools: true, description: '' },
        { id: 'reasoning.cot', label: 'reasoning.cot', group: 'Reasoning', takes_tools: false, description: 'chain <b>of</b> thought' },
        { id: 'adapt', label: 'adapt', group: 'Other', takes_tools: false, description: '' },
    ],
    tools: [
        { name: 'lookup', description: 'find a note', flagged: false },
        { name: 'send_mail', description: 'sends', flagged: true },
        { name: 'memo', description: '', flagged: false },
    ],
    tools_available: true,
};
const posts = [], gets = [];
let saveDelay = 0, saveAnswer = { name: 'pipe', presets: [], warnings: ['w <i>1</i>'] };
const opened = { slow: { name: 'slow', description: 'd', cards: [{ id: 's1', agent: 'adapt', task: 'slow task', tools: [] }] },
    fast: { name: 'fast', description: 'e', cards: [{ id: 'f1', agent: 'react', task: 'fast <task>', tools: ['lookup', 'gone'] }] } };
const delays = { slow: 80, fast: 0 };
let catalogAnswer = catalog;
serve(async (url, opts) => {
    if (url === '/api/pipeline/catalog') return catalogAnswer;
    if (url === '/api/pipeline' && opts?.method === 'POST') {
        posts.push(JSON.parse(opts.body));
        await sleep(saveDelay);
        return saveAnswer;
    }
    if (url === '/api/library') return { fsms: [{ name: 'slow' }, { name: 'a"><script>x</script>' }, { name: 'chatty' }], executables: [] };
    if (url.startsWith('/api/pipeline/')) {
        const name = decodeURIComponent(url.slice('/api/pipeline/'.length));
        gets.push(name);
        await sleep(delays[name] ?? 0);
        if (name === 'chatty') return { fail: 'chatty is not a Steps pipeline: <script>alert(1)</script>', status: 400 };
        return opened[name];
    }
    throw new Error(`unexpected ${url}`);
});
const act = (name, extra = {}) => steps.onAction({ dataset: { steps: name, ...extra } });
const cards = () => el('steps-cards').innerHTML;
const status = () => el('steps-status').innerHTML;
const fill = (i, id, agent, task) => { el(`steps-id-${i}`).value = id; el(`steps-agent-${i}`).value = agent; el(`steps-task-${i}`).value = task; };
const result = {};

// Entering Steps mode loads the catalog once and starts the form with one card.
el('page-builder'); el('builder-steps').hidden = true; el('steps-open').hidden = true;
builder.setBuilderMode('steps');
await sleep(20);
result.mode = { steps_shown: el('builder-steps').hidden, class: el('page-builder').classList.contains('builder-mode-steps'),
    pressed: el('builder-mode-steps').attrs['aria-pressed'], chat_pressed: el('builder-mode-chat').attrs['aria-pressed'],
    one_card: cards().includes('id="steps-id-0"') && !cards().includes('id="steps-id-1"'),
    select_default: el('steps-agent-0').value, groups: (el('steps-agent-0').children || []).map(g => g.label) };

// Add, tick tools, reorder and remove: the payload follows the page.
el('steps-name').value = ' pipe '; el('steps-description').value = 'three steps';
fill(0, 'a', 'react', 'task a');
el('steps-tool-0-0').checked = true; el('steps-tool-0-2').checked = true;
act('add'); fill(1, 'b', 'orchestrator', 'task b'); el('steps-tool-1-2').checked = true;
act('add'); fill(2, 'c', 'adapt', 'task c <script>');
el('steps-tool-2-0').checked = true;                              // a tool box under an agent that takes none: not sent
act('up', { i: '2' });                                            // a, c, b
act('down', { i: '0' });                                          // c, a, b
act('remove', { i: '1' });                                        // c, b
act('add');                                                       // c, b, step3
result.edited = { ids: [0, 1, 2].map(i => el(`steps-id-${i}`).value), tasks: [0, 1, 2].map(i => el(`steps-task-${i}`).value),
    third_card_gone: !cards().includes('steps-id-3') };
act('remove', { i: '2' });
act('up', { i: '0' });                                            // the first card cannot move up: no change
act('add');                                                       // c, b, step3 again
fill(2, 'z', 'react', 'z task');
el('steps-tool-2-0').checked = true;
el('steps-tool-2-1').checked = true;                              // the flagged tool, forced on: never sent
const toolsHtml = cards();
result.flagged = { disabled: /id="steps-tool-2-1" disabled/.test(toolsHtml), note: toolsHtml.includes('needs approval: not available in the monitor'),
    others_enabled: !/id="steps-tool-2-0" disabled/.test(toolsHtml), desc_escaped: toolsHtml.includes('find a note') };
act('save'); act('save');                                         // a second click while the first is in flight
await sleep(20);
result.saved = { posts: posts.length, body: posts[0], status: status(), warnings: el('steps-warnings').innerHTML, btn_after: el('steps-save-btn').disabled };

// The server's refusal sits next to the form, escaped; the form keeps what was typed.
saveAnswer = { fail: 'step b: the tool memo is not offered <b>x</b>', status: 400 };
posts.length = 0; act('save'); await sleep(20);
result.refused = { status: status(), posts: posts.length, kept: el('steps-id-0').value };
saveAnswer = { fail: 'an FSM named pipe exists and cannot be replaced from Steps', status: 409 };
act('save'); await sleep(20);
result.conflict = status();

// An empty name or no step posts nothing.
posts.length = 0; el('steps-name').value = '  '; act('save'); await sleep(10);
result.no_name = { status: status(), posts: posts.length };
el('steps-name').value = 'pipe';

// A stale Save reply (a newer Open began) paints nothing; the newer Open paints.
saveAnswer = { name: 'pipe', presets: [], warnings: [] };
saveDelay = 60; posts.length = 0;
act('save'); await sleep(5);
act('open', { name: 'fast' });
await sleep(120);
result.stale_save = { status: status(), id0: el('steps-id-0').value, name: el('steps-name').value, saved_text: status().includes('Saved'),
    btn: el('steps-save-btn').disabled };
saveDelay = 0;

// Open: the cards come back, a name the monitor does not offer is kept visible, task text lands as .value.
result.open = { task: el('steps-task-0').value, cards: (cards().match(/id="steps-id-\d+"/g) || []).length,
    gone_row: cards().includes('not offered by this monitor'), lookup: el('steps-tool-0-0').checked, memo: el('steps-tool-0-2').checked,
    gone: el('steps-tool-0-3').checked, task_not_in_html: !cards().includes('fast &lt;task&gt;') && !cards().includes('fast <task>') };

// A stale Open (two Opens, the slow one first) paints nothing; the last click wins.
act('open', { name: 'slow' }); await sleep(5);
act('open', { name: 'fast' }); await sleep(150);
result.stale_open = { id0: el('steps-id-0').value, name: el('steps-name').value, status: status() };

// Open refused: the text and the hint to use Chat, escaped.
act('open', { name: 'chatty' }); await sleep(20);
result.open_refused = { status: status(), id0: el('steps-id-0').value };

// The saved list: rows escaped, a click on one opens it.
act('open-toggle'); await sleep(20);
result.list = { html: el('steps-open').innerHTML, shown: el('steps-open').hidden };
act('open-toggle');
result.list_hidden = el('steps-open').hidden;

// The 21st step is refused before a request.
for (let i = 0; i < 25; i++) act('add');
result.cap = { cards: (cards().match(/id="steps-id-\d+"/g) || []).length, status: status() };

// An unknown agent (a monitor that dropped it) stays in the select under its own group, so Save names it.
catalogAnswer = { ...catalog, agents: catalog.agents.slice(1), tools_available: false };
builder.setBuilderMode('chat');
result.chat = { hidden: el('builder-steps').hidden, class: el('page-builder').classList.contains('builder-mode-steps'), pressed: el('builder-mode-chat').attrs['aria-pressed'] };
builder.setBuilderMode('steps'); await sleep(20);
result.dropped = { groups: (el('steps-agent-0').children || []).map(g => g.label), dirty: steps.isDirty() };
out(result);
