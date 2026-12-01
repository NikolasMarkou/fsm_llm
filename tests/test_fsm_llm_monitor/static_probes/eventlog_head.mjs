import { el, serve, out } from './stub.mjs';
import * as eventlog from '../static/pages/eventlog.js';

// Plan bae35b90 step 11 (g): the head says "the first events only" on page 1 only; a later page says how many are loaded.
const usage = { calls: 2, total_tokens: 30, errors: 0 };
const page = (from, n, next) => ({ conversation_id: 'abc', next_seq: next, usage, events: Array.from({ length: n }, (_, i) => ({ seq: from + i, ts: 't', type: 'turn/start', frame: 0 })) });
const answers = [page(1, 3, 3), page(4, 3, 6), page(7, 2, null)];
serve(() => answers.shift());
const head = () => (el('eventlog-view').innerHTML.match(/<div class="text-small-dim">([^<]*)<\/div>/) || [])[1] ?? null;
await eventlog.openEventLog('abc');
const one = head();
await eventlog.loadMoreEventLog();
const two = head();
await eventlog.loadMoreEventLog();
const three = head();
out({ one, two, three });
