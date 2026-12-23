// FSM-LLM Monitor — Lightweight Markdown Renderer
// Converts a safe subset of Markdown to HTML. XSS-safe (escapes first).

import { esc } from './dom.js';

// A quote nested deeper than this stays text (the recursion is bounded on hostile input).
const MAX_QUOTE_DEPTH = 8;
// Table alignment from the delimiter row to a fixed class set; no text of the input reaches a class attribute.
const ALIGN_CLASS = { left: ' class="md-al-left"', center: ' class="md-al-center"', right: ' class="md-al-right"' };
// A table draws at most this many columns; the cells past it are dropped like the cells past the header.
const MAX_TABLE_COLUMNS = 64;

export function renderMarkdown(text) {
    if (!text) return '';

    // Escape first (XSS). Raw NULs are dropped so a placeholder below can only be ours.
    // Line ends are normalised after the escape (it does not touch them): CRLF text renders as LF text.
    let s = esc(text).replace(/\u0000/g, '').replace(/\r\n?/g, '\n');

    // Code, tables and quotes are stashed behind NUL placeholders (already escaped) so the bold, italic,
    // list and line-break passes never touch them; restored before the clean-up. A stashed table holds
    // the placeholders of its inline code, so the restore is recursive (an item only names older items).
    const stash = [];
    const hold = html => `\u0000${stash.push(html) - 1}\u0000`;
    const restore = t => t.replace(/\u0000(\d+)\u0000/g, (_m, i) => restore(stash[Number(i)]));
    return blocks(s, hold, restore, 0);
}

/** Bold then italic, the inline passes shared by the text and the table cells. */
function inline(s) {
    if (!/[*_]/.test(s)) return s;   // every pass below needs a star or an underscore (a table cell rarely holds one)
    // Bold
    s = s.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/__(.+?)__/g, '<strong>$1</strong>');

    // Italic (a star opens before a non-space and closes after one: `* item` and `2 * 3 * 4` are not emphasis)
    s = s.replace(/\*(?=\S)([^*\n]*[^*\s])\*/g, '<em>$1</em>');
    return s.replace(/(^|[^a-zA-Z0-9])_([^_\n]+)_(?![a-zA-Z0-9])/g, '$1<em>$2</em>');
}

/** The cells of one table row: split on a pipe with no backslash before it, one outer pipe each side dropped. */
function cells(line) {
    let t = line.trim();
    if (t.startsWith('|')) t = t.slice(1);
    if (t.endsWith('|') && !t.endsWith('\\|')) t = t.slice(0, -1);
    return t.split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, '|'));
}

/** The alignments of a delimiter row (`---`, `:--`, `--:`, `:-:` cells, a pipe somewhere), else null. */
function delimiter(line) {
    if (line === undefined || !line.includes('|')) return null;
    const row = cells(line);
    if (!row.every(c => /^:?-+:?$/.test(c))) return null;
    return row.map(c => (c.endsWith(':') ? (c.startsWith(':') ? 'center' : 'right') : c.startsWith(':') ? 'left' : ''));
}

/** GFM tables: a header row with a pipe, a delimiter row of as many cells, then the rows that hold a pipe. */
function tables(s, hold) {
    const lines = s.split('\n');
    const out = [];
    for (let i = 0; i < lines.length; i++) {
        const head = lines[i].includes('|') ? cells(lines[i]) : null;
        const align = head && delimiter(lines[i + 1]);
        if (!align || align.length !== head.length) {
            out.push(lines[i]);
            continue;
        }
        // A short row is padded with empty cells, the cells past the header (or past MAX_TABLE_COLUMNS) are dropped.
        // Each row is split once: a split per column made a wide row quadratic (a 16000-column header took 99 s).
        const cols = align.slice(0, MAX_TABLE_COLUMNS);
        const row = (tag, line) => {
            const c = cells(line);
            return `<tr>${cols.map((a, k) => `<${tag}${ALIGN_CLASS[a] || ''}>${inline(c[k] ?? '')}</${tag}>`).join('')}</tr>`;
        };
        let body = '';
        let j = i + 2;
        for (; j < lines.length && lines[j].includes('|') && lines[j].trim(); j++) body += row('td', lines[j]);
        out.push(hold(`<table class="md-table"><thead>${row('th', lines[i])}</thead>`
            + `${body ? `<tbody>${body}</tbody>` : ''}</table>`));
        i = j - 1;
    }
    return out.join('\n');
}

/** Every pass after the escape; a quote renders its own lines through here, one level deeper. */
function blocks(s, hold, restore, depth) {
    // Fenced code blocks. The info string (c++, ts-node, trailing spaces, anything but a backtick) is dropped, never emitted.
    s = s.replace(/```[^\n`]*\n([\s\S]*?)```/g, (_m, code) =>
        hold(`<pre class="md-code-block"><code>${code.trim()}</code></pre>`));

    // Inline code (a span never swallows a placeholder: a fenced block inside backticks stays one)
    s = s.replace(/`([^`\n\u0000]+)`/g, (_m, code) => hold(`<code class="md-code-inline">${code}</code>`));

    // Blockquotes: consecutive lines that open with the escaped `>` (up to three spaces before it) are one quote.
    if (depth < MAX_QUOTE_DEPTH) {
        s = s.replace(/^ {0,3}&gt;.*(?:\n {0,3}&gt;.*)*/gm, m => hold(`<blockquote class="md-quote">${
            blocks(m.replace(/^ {0,3}&gt; ?/gm, ''), hold, restore, depth + 1)}</blockquote>`));
    }

    // Tables (after the code, so a pipe inside inline code stays in its cell)
    s = tables(s, hold);

    // Headers (only at line start)
    s = s.replace(/^### (.+)$/gm, '<strong class="md-h3">$1</strong>');
    s = s.replace(/^## (.+)$/gm, '<strong class="md-h2">$1</strong>');
    s = s.replace(/^# (.+)$/gm, '<strong class="md-h1">$1</strong>');

    s = inline(s);

    // Horizontal rule (before the list passes: they eat the newline after an item run)
    s = s.replace(/^(?:---|\*\*\*)$/gm, '<hr class="md-hr">');

    // Unordered lists
    s = s.replace(/^[\-\*] (.+)$/gm, '<li>$1</li>');
    s = s.replace(/((?:<li>.*<\/li>\n?)+)/g, m => `<ul>${m.replace(/\n/g, '')}</ul>`);

    // Ordered lists (a distinct item marker keeps them out of the <ul> pass above)
    s = s.replace(/^\d+\. (.+)$/gm, '<oli>$1</oli>');
    s = s.replace(/((?:<oli>.*<\/oli>\n?)+)/g, m => `<ol>${m.replace(/\n/g, '').replace(/<(\/?)oli>/g, '<$1li>')}</ol>`);

    // Line breaks
    s = s.replace(/\n\n+/g, '</p><p>');
    s = s.replace(/\n/g, '<br>');

    // Wrap in paragraph
    s = `<p>${s}</p>`;

    // Restore the stashed code, tables and quotes
    s = restore(s);

    // Clean up. A table or quote after a line of text closes that paragraph first.
    s = s.replace(/<br>\s*(<table|<blockquote)/g, '</p><p>$1');
    s = s.replace(/<p>\s*<\/p>/g, '');
    s = s.replace(/<p>((?:<pre|<ul|<ol|<hr|<table|<blockquote))/g, '$1');
    s = s.replace(/((?:<\/pre>|<\/ul>|<\/ol>|<hr[^>]*>|<\/table>|<\/blockquote>))<\/p>/g, '$1');
    s = s.replace(/<br>\s*(<pre|<ul|<ol|<\/p>)/g, '$1');
    s = s.replace(/(<\/pre>|<\/ul>|<\/ol>|<hr[^>]*>|<\/table>|<\/blockquote>)\s*<br>/g, '$1');
    // Text right after a block opens its own paragraph, so the closing </p> has a partner
    s = s.replace(/(<\/pre>|<\/ul>|<\/ol>|<hr[^>]*>|<\/table>|<\/blockquote>)(?!<\/?p>|<pre|<ul|<ol|<hr|<table|<blockquote|<\/blockquote>|$)/g, '$1<p>');

    return s;
}
