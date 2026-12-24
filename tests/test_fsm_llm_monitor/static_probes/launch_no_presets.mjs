import { el, serve, sleep, out } from './stub.mjs';
import { state } from '../static/services/state.js';
import * as launch from '../static/pages/launch.js';

// An installed dashboard has no example presets: the dialog opens at the JSON box, not at an empty list.
let fsm = [];
serve(async url => (url === '/api/presets' ? { fsm } : url === '/api/agent/types' ? { agent_types: [] } : { fsm: true, agents: true }));
launch.setDeps({ showPage() {}, refreshInstances() {} });
const source = el('launch-fsm-source');
const open = async () => {
    source.value = 'preset'; launch.toggleLaunchFSMSource(); state.presets = null;
    launch.showLaunchModal(); await sleep(30);
    return { source: source.value, json: el('launch-fsm-json-section').style.display, preset: el('launch-fsm-preset-section').style.display };
};
const none = await open();
fsm = [{ id: 'basic/a', name: 'A', category: 'basic' }];
out({ none, some: await open() });
process.exit(0);
