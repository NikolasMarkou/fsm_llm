import { el, out } from './stub.mjs';
import { renderGraph } from '../static/utils/graph.js';

// Plan bae35b90 step 11 (f): a graph answer with no `edges` (or no `nodes`) draws what it has and never throws.
const r = {};
const attempt = (name, data) => {
    const svg = el(`svg-${name}`);
    try { renderGraph(`svg-${name}`, data); r[name] = { threw: null, rects: (svg.innerHTML.match(/<rect /g) || []).length }; }
    catch (e) { r[name] = { threw: String(e.message), rects: 0 }; }
};
attempt('no_edges', { nodes: [{ id: 'a', is_initial: true }, { id: 'b' }] });
attempt('null_edges', { nodes: [{ id: 'a' }], edges: null });
attempt('no_nodes', { edges: [{ from: 'a', to: 'b' }] });
attempt('no_data', undefined);
attempt('both', { nodes: [{ id: 'a' }, { id: 'b' }], edges: [{ from: 'a', to: 'b', label: 'x' }] });
out(r);
