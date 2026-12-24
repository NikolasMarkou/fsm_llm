import { createHash } from 'node:crypto';
import { renderMarkdown as r } from '../static/utils/markdown.js';
// Plan f6945fe6 step 6: GFM tables and `>` blockquotes, after the escape. markdown.mjs, markdown_blocks.mjs and
// markdown_fences.mjs stay byte for byte; the new rows live here.
const balanced = html => (html.match(/<p>/g) || []).length === (html.match(/<\/p>/g) || []).length;
const HOSTILE = '<script>alert(1)</script> <img src=x onerror=alert(1)>';
const rows = {
    table_basic: '| a | b |\n| --- | --- |\n| 1 | 2 |',
    table_align: '| l | c | r | n |\n|:--|:-:|--:|---|\n| 1 | 2 | 3 | 4 |',
    table_no_outer_pipes: 'a | b\n--|--\n1 | 2',
    table_code_pipe: '| k | v |\n|---|---|\n| `a|b` | x |',
    table_escaped_pipe: '| a \\| b | c |\n|---|---|',
    table_short_row: '| a | b | c |\n|---|---|---|\n| 1 |',
    table_long_row: '| a | b |\n|---|---|\n| 1 | 2 | 3 |',
    table_head_only: '| a |\n|---|',
    table_inline: '| **b** | _i_ |\n|---|---|\n| *e* | __s__ |',
    table_between_text: 'before\n| a |\n|---|\n| 1 |\nafter',
    table_blank_after: '| a |\n|---|\n| 1 |\n\nafter',
    table_after_list: '- x\n| a |\n|---|',
    no_delimiter: 'a | b\nc | d',
    delimiter_no_pipe: 'a | b\n---',
    count_mismatch: '| a | b |\n|---|',
    fence_pipe: '```\n| a |\n|---|\n```',
    quote_simple: '> a\n> b',
    quote_list: '> intro\n> - x\n> - y',
    quote_nested: '> a\n> > b',
    quote_table: '> | a |\n> |---|\n> | 1 |',
    quote_then_text: '> q\nafter',
    quote_blank_then_text: '> q\n\nafter',
    text_then_quote: 'para\n> q',
    quote_empty_line: '>\n> a',
    quote_indented: '   > a',
    quote_code: '> use `x > y`',
    not_quote: 'a > b',
    hostile_table: `| ${HOSTILE} |\n|---|\n| ${HOSTILE} |`,
    hostile_quote: `> ${HOSTILE}\n> - ${HOSTILE}`,
    hostile_align: '| a |\n|:-:|\n| <b class="x" onclick=y> |',
};
const html = Object.fromEntries(Object.entries(rows).map(([k, v]) => [k, r(v)]));
const deep = r('>'.repeat(5000) + ' deep');
const opens = (h, t) => (h.match(new RegExp(`<${t}[ >]`, 'g')) || []).length;
const shuts = (h, t) => (h.match(new RegExp(`</${t}>`, 'g')) || []).length;
// Text with no table and no quote renders as before this step: representative inputs plus two seeded fuzz runs
// (an LCG, no clock) over alphabets that hold no `>` at a line start and no delimiter row, hashed whole.
const plain = [
    'a > b', 'x | y', '5 > 3 and 2 < 4 | ok', 'a | b\nc | d', 'a | b\n---', 'Title\n---', '| a |',
    '# H\n**b** _i_ `c|d`\n- l\n1. o\n\n```\nq | r\n```\nend', 'x > y\n\n- a > b\n1. c | d',
];
let seed = 4242;
const rnd = n => Math.floor(((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x80000000) * n);
const fuzz = alpha => Array.from({ length: 2000 }, () => {
    let s = '';
    for (let n = 1 + rnd(10); n > 0; n--) s += alpha[rnd(alpha.length)];
    return s;
});
const runA = fuzz(['*', '-', ' ', 'a', '\n', '_', '1. ', '`', '#', '**', '---', '***', '<b>', '&', '```', ':', 'x > y']);
const runB = fuzz(['|', ' ', 'a', '\n', '`', '*', '_', '\\|', ':', 'x > y', '|:', '#', '1. ']);
const sha = list => createHash('sha1').update(JSON.stringify(list.map(t => r(t)))).digest('hex');
// Review B1: one split per row and at most 64 columns, so a wide or a long table renders in linear time (each
// row used to be split once per column: a 16000-column header took 99 s). Timed in this process, no clock mock.
const timed = text => {
    const t0 = performance.now(), h = r(text);
    return { fast: performance.now() - t0 < 3000, th: opens(h, 'th'), td: opens(h, 'td'), tr: opens(h, 'tr') };
};
const grid = (cols, rowCount) => ['| a '.repeat(cols) + '|', '|---'.repeat(cols) + '|', ...Array(rowCount).fill('| b '.repeat(cols) + '|')].join('\n');
const capped = r(grid(70, 1));
const big = {
    wide: timed(grid(16000, 0)),    // one 64 KB header line of 16000 columns and its delimiter row
    long: timed(grid(64, 3000)),    // 3000 rows of 64 columns, about 760 KB (a model reply has no size cap)
    capped: { th: opens(capped, 'th'), td: opens(capped, 'td'), last: capped.includes('<th>a</th></tr>') },
};
const all = Object.values(html).concat([deep]);
console.log(JSON.stringify({
    html,
    balanced: Object.fromEntries(Object.entries(html).map(([k, v]) => [k, balanced(v)])),
    paired: all.every(h => ['table', 'thead', 'tbody', 'tr', 'th', 'td', 'blockquote', 'ul', 'li'].every(t => opens(h, t) === shuts(h, t))),
    no_raw_tag: all.every(h => !/<(script|img|b )/.test(h)),
    deep: { quotes: opens(deep, 'blockquote'), text: deep.includes('&gt; deep') || deep.includes('&gt;deep') },
    quote_inner_same: ['intro\n- x\n- y', 'a\n\n1. b', '# h\n**x** `c`', '| a |\n|---|\n| 1 |'].every(t =>
        r(t.split('\n').map(l => `> ${l}`).join('\n')) === `<blockquote class="md-quote">${r(t)}</blockquote>`),
    plain: Object.fromEntries(plain.map(t => [t, r(t)])),
    fuzz: { a: sha(runA), b: sha(runB) },
    big,
}));
