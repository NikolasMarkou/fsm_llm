// Audit B19: `/try` of a workflow or agent draft sends KEY=VALUE inputs (as the CLI does), and a
// built agent document that extends a pattern launches as that pattern.
import { el, serve, sleep, out } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
let kind = 'fsm', artifact = {}, startDesign = true;
const commands = [], launches = [];
const design = () => ({
    active: true, kind, loaded_name: null, editable: true, editable_reason: '', model_label: 'm', banner: '',
    versions: [{ number: 1, source: 'build', change: 'first', is_valid: true, warning_count: 0, current: true }],
    can_undo: false, can_redo: false, suggestions: [], check: null, diff: null, run: null, progress: null,
});
serve(async (url, opts) => {
    if (url === '/api/builder/start') return {
        session_id: 's1', response: 'hi', internal_state: {}, is_complete: true,
        artifact, artifact_json: JSON.stringify(artifact), artifact_type: kind, is_valid: false, runnable: false,
        ...(startDesign ? { design: design() } : {}),
    };
    if (url === '/api/builder/command') { commands.push(JSON.parse(opts.body)); return { reply: 'ran', design: design() }; }
    if (url === '/api/agent/launch') { launches.push(JSON.parse(opts.body)); return { fail: 'kept open' }; }
    if (url === '/api/agent/types') return { agent_types: [] };
    if (url === '/api/capabilities') return { agent_types: ['react', 'debate', 'reflexion'] };
    return {};
});
builder.setDeps({ showPage() {}, refreshInstances() {} });
const chat = el('builder-chat');
async function typed(text) {
    commands.length = 0; chat.html.length = 0;
    el('builder-message-input').value = text;
    builder.sendBuilderMessage(); await sleep(30);
    return { sent: commands.map(c => ({ command: c.command, args: c.args })), chat: chat.html.join('') };
}
const tries = {};
for (const k of ['workflow', 'agent', 'fsm']) {
    kind = k;
    builder.resetBuilder(); builder.startBuilderSession(); await sleep(40);
    tries[k] = {
        one: await typed('/try request=hello'),
        many: await typed('/try task = write it | rule=a=b |'),
        bare: await typed('/try'),
        noKey: await typed('/try hello'),
        emptyKey: await typed('/try request=hi | =x'),
        proto: await typed('/try __proto__=x'),
    };
}
startDesign = false; kind = 'agent';
async function launched(doc) {
    artifact = doc;
    launches.length = 0;
    builder.resetBuilder(); builder.startBuilderSession(); await sleep(40);
    const note = el('builder-spec-note').textContent;
    el('builder-agent-launch-form').style.display = 'none';
    builder.launchBuilderResult(); await sleep(20);
    el('builder-agent-task').value = 'a task';
    builder.launchBuilderResult(); await sleep(30);
    return { note, posted: launches.map(b => b.agent_type) };
}
const agents = {
    extends: await launched({ name: 'A', body: { extends: 'debate' } }),
    explicit: await launched({ name: 'A', agent_type: 'reflexion', body: { extends: 'debate' } }),
    neither: await launched({ name: 'A' }),
    notText: await launched({ name: 'A', body: { extends: 7 } }),
    empty: await launched({ name: 'A', body: { extends: '' } }),
    nullBody: await launched({ name: 'A', body: null }),
};
out({ tries, agents });
