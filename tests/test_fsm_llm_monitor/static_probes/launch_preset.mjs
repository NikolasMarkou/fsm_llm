import { el, out } from './stub.mjs';
import * as launch from '../static/pages/launch.js';

// Plan bae35b90 step 11 (d): the label the preset filled is replaced by the next preset, a label the user typed stays.
const card = (id, name) => { const a = { 'data-preset-id': id, 'data-preset-name': name }; return { classList: { add() {}, remove() {} }, getAttribute: k => a[k] ?? null, setAttribute() {} }; };
const A = card('a', 'Preset A (the first)'), B = card('b', 'Preset B');
const label = () => el('launch-fsm-label').value;
const r = {};
el('launch-fsm-label').value = '';
launch.selectPreset(A); r.first = label();
launch.selectPreset(B); r.second_replaces_the_filled_one = label();
el('launch-fsm-label').value = 'mine';
launch.selectPreset(A); r.typed_is_kept = label();
el('launch-fsm-label').value = '';
launch.selectPreset(B); r.cleared_gets_the_name = label();
launch.selectPreset(A); r.then_replaced_again = label();
out(r);
