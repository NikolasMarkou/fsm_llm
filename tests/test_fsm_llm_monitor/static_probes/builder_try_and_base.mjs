// `/try` of a workflow or agent draft sends KEY=VALUE inputs (as the CLI does).
import { el, serve, sleep, out } from './stub.mjs';
import * as builder from '../static/pages/builder.js';
let kind = 'fsm';
const artifact = {}, commands = [];
const design = () => ({
    active: true, kind, loaded_name: null, editable: true, editable_reason: '', model_label: 'm', banner: '',
    versions: [{ number: 1, source: 'build', change: 'first', is_valid: true, warning_count: 0, current: true }],
    can_undo: false, can_redo: false, suggestions: [], check: null, diff: null, run: null, progress: null,
});
serve(async (url, opts) => {
    if (url === '/api/builder/start') return {
        session_id: 's1', reply: 'hi', internal_state: {}, is_complete: true,
        artifact, artifact_json: JSON.stringify(artifact), artifact_type: kind, is_valid: false, runnable: false,
        design: design(),
    };
    if (url === '/api/builder/command') { commands.push(JSON.parse(opts.body)); return { reply: 'ran', design: design() }; }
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
out({ tries });
