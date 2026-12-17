# utils

Path: `src/fsm_llm/monitor/static/utils`
Purpose: Browser helpers for the FSM-LLM Monitor frontend: escaping and DOM helpers, dialogs, formatting, Markdown-to-HTML, JSON colouring and copying, SVG graph rendering.

## Scope

ES modules of the monitor dashboard (`fsm-llm-monitor`, a FastAPI app in `src/fsm_llm/monitor/server/`). No build step, no framework, served as-is under `/static/`. No network calls here; server access lives in `static/services/api.js`.

Consumers: `static/app.js`, `static/services/` (`api.js`, `auth.js`, `ws.js`) and the modules in `static/pages/`. `json_copy.js` is imported only by `app.js`.

Module state: `dom.js` keeps `_returnFocus` (Map), `_open` (stack of dialogs opened with `openDialog`) and `_lastHtml` (WeakMap for `setHtmlIfChanged`); `json_copy.js` keeps its button and hover target in the closure of `initJsonCopy`; `graph.js` mutates the node objects passed in.

## Architecture

```mermaid
flowchart TD
    JH[json_highlight.js] -->|JSON_VIEW_CLASS| DOM[dom.js]
    DOM -->|esc| MD[markdown.js]
    DOM -->|esc| G[graph.js]
    DOM -->|copyToClipboard, showToast| JC[json_copy.js]
    JH -->|JSON_VIEW_CLASS| JC
    F[format.js]
    DOM & MD & G & JH & F --> P[pages/*.js, services/*.js, app.js]
    JC --> A[app.js]
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `dom.js` | Escaping, markup helpers, toasts, dialogs, paging, form reads, clipboard | Imports `JSON_VIEW_CLASS`; `esc()` is the base of the XSS model |
| `format.js` | Time and number formatting | No imports |
| `markdown.js` | Safe Markdown subset renderer | Imports `esc`; escapes first |
| `json_highlight.js` | JSON tokenizer, `textContent`-only renderer, textarea overlay | No imports |
| `json_copy.js` | One floating "Copy" button for every JSON view | Imports `copyToClipboard`, `showToast`, `JSON_VIEW_CLASS`; no test names it |
| `graph.js` | BFS layered layout and SVG string render | Imports `esc`; node box `W=180`, `H=60` |

## Public interface

### `dom.js`

- `esc(s): string` - escapes `& < > " '`; `null`/`undefined` -> `''`.
- `jsonViewHtml(text, tag = 'span'): string` - `<tag class="json-view">` with escaped text. `tag` is not escaped.
- `roleUsageHtml(byRole): string` - `span.role-usage` reading `By role: <role> N calls, M tokens; ...`, escaped; `''` when no object-valued entry.
- `isObject(v): boolean`, `asObject(v): object` (else `{}`), `asArray(v): array` (else `[]`) - shape guards for server and hand-edited JSON.
- `$(id): HTMLElement | null`.
- `showError(elementId, msg)` - escaped `span.error-message`; no-op for a missing element.
- `showStatus(elementId, msg, color)` - `span.status-msg.status-<color>`; empty `msg` clears. `color` is not escaped.
- `findingsHtml(title, items, max = 20): string` - `Title (N)` plus an escaped `<ul>`, then `and K more`; `''` for an empty or non-array list.
- `launchedNotStartedText(data, e): string` - `Launched: <label or instance_id>, but starting the first conversation failed: <e.message>`. Raw text; used by `services/api.js`.
- `showToast(msg, type)` - replaces any `.toast`; success style only when `type === 'success'`, else error; visible 4000 ms, removed 300 ms later; `textContent`; mirrors the text into `#toast-live` after 50 ms.
- `levelClass(level): string` - lowercased level if in `trace, debug, info, success, warning, error, critical`, else `'info'`.
- `statusBadge(status): string` - `span.badge.badge-<token>` with escaped upper-case text; the token keeps only `[a-z0-9_-]` (private `safeClass`), empty -> `unknown`.
- `openDialog(el, display = 'flex', focusTarget = null)` - sets `display`; only when `el` was hidden it pushes `el` on the open stack, records the focused element and focuses `focusTarget` or the first visible, enabled focusable descendant.
- `closeDialog(el)` - pops `el` from the stack first (even if already hidden), then hides it and restores the recorded focus if still in the document.
- `renderResultBanner(success): string` - fixed text `Agent completed successfully` or `Agent failed`.
- `renderLLMData(obj): string` - `div.llm-kv` rows with escaped keys; null values skipped; objects as pretty JSON in `pre.json-view`; non-object -> `No data`, no rows -> `Empty`.
- `highlightText(text, query): string` - matches the regex-escaped query on the raw text, escapes every part, wraps matches in `span.search-highlight`.
- `renderPagination(el, page, totalPages, action)` - hides `el` when `totalPages <= 1`, else Prev/Next buttons with `data-action` `<action>-prev` / `<action>-next`. `action` is not escaped.
- `pager(perPage, action, total, repaint)` - returns `{reset(), slice(items), paint(el, count), prev(), next()}`. `slice` clamps the page; `prev`/`next` call `repaint()` only when the page moved; `total()` gives the current item count for `next`.
- `chatBubble(role, body, cls = role): string` - escapes `role` in the tag; `body` and `cls` are inserted as given.
- `showDrawerDetailView()` - toggles `ctrl-drawer-back`, `ctrl-drawer-content`, `conv-detail-wrapper`, `ctrl-drawer-events-wrapper` to the instance detail view.
- `setHtmlIfChanged(node, html): boolean` - writes `innerHTML` only if `html` differs from the last value it wrote for that node, or the node's emptiness no longer matches it. Returns true when it wrote. Another writer that replaces non-empty markup with other non-empty markup is not detected.
- `hashInstances(items): number` - 32-bit hash over `instance_id:status:conversation_count`, seeded with `items.length`.
- `nearBottom(el, px): boolean`; `scrollToBottom(el)` - smooth, no-op for null.
- `numVal(id, fallback)`, `intVal(id, fallback)` - `parseFloat` / `parseInt(..., 10)` of the input value; non-finite or missing -> `fallback`.
- `fillSelect(sel, groups, emptyText, preferred)` - `groups` is `[{label, rows: [{id, name?}]}]`; falsy `label` means no `optgroup`. Keeps the current value if offered, else `preferred`, else the browser's first option; no rows -> one disabled option reading `emptyText`.
- `copyToClipboard(text): Promise<true>` - `navigator.clipboard.writeText`, else hidden textarea plus `document.execCommand('copy')`.

### `format.js`

- `formatTime(ts)` - falsy -> `''`; `toLocaleTimeString('en-US', { hour12: false })`; invalid date -> `String(ts).substring(11, 19)`.
- `relativeTime(dateStr)` - falsy -> `''`; `just now` (under 5 s), then `Ns ago`, `Nm ago`, `Nh ago`, `Nd ago`.
- `formatNumber(n)` - null/NaN -> `'0'`; `>=1e9` B, `>=1e6` M, `>=1e4` K (one decimal, trailing `.0` stripped), `>=1000` `en-US` commas, else `String(n)`.

### `markdown.js`

`renderMarkdown(text): string`, falsy -> `''`. Pass order:

1. `esc`, drop NULs, normalise `\r\n` and lone `\r` to `\n`.
2. Fenced code (info string dropped) to `pre.md-code-block`, then inline code to `code.md-code-inline`; both stashed behind NUL placeholders.
3. Quotes: consecutive lines opening with `&gt;` (up to three spaces before) become `blockquote.md-quote`, rendered recursively up to `MAX_QUOTE_DEPTH` = 8; stashed.
4. GFM tables: header with a pipe plus a delimiter row of equal cell count; `\|` is a literal pipe; short rows padded; columns past the header or `MAX_TABLE_COLUMNS` = 64 dropped; alignment classes only `md-al-left`, `md-al-center`, `md-al-right`; stashed as `table.md-table`.
5. `###`, `##`, `#` to `strong.md-h3|md-h2|md-h1`.
6. Bold (`**`, `__`), then italic (`*` needs non-space inside both ends; `_` needs non-alphanumeric neighbours outside).
7. `---` or `***` lines to `hr.md-hr` (must run before the list passes, which eat the following newline).
8. `-`/`*` items to `<ul>`; `1.` items to `<ol>` through a temporary `<oli>` marker.
9. Blank lines to `</p><p>`, newlines to `<br>`, wrap in `<p>`, restore the stash recursively, clean up `<p>`/`<br>` around block elements.

No links or images.

### `json_highlight.js`

- `JSON_VIEW_CLASS = 'json-view'`, `JSON_HIGHLIGHT_MAX_CHARS = 200000`.
- `tokenizeJson(text, lenient = false): {type, text}[] | null` - types `key`, `string`, `number`, `bool`, `null`, `punct`. Linear scan, no recursion. Token texts joined equal `text`. `null` for a non-string, a text over the cap, or (unless `lenient`) text `JSON.parse` refuses. A string is a `key` when the next non-whitespace character is `:`.
- `renderJson(el, text, lenient = false): boolean` - fills `el` with `span.json-<type>` nodes and returns true, else sets `textContent` and returns false.
- `highlightJsonIn(root)` - runs `renderJson` on every `.json-view` under `root`; null-safe. Call after `root.innerHTML = html`.
- `attachJsonOverlay(textarea): HTMLPreElement | null` - wraps the textarea in `div.json-editor` with `pre.json-overlay` (lenient colouring, refilled on `input`, scroll-synced). Null for no textarea, no parent, or one already attached (`data-json-overlay`). A value set from code fires no `input`: dispatch one. Used by `pages/visualizer.js` `initVizEditor` for `viz-fsm-json` and `viz-agent-json`.

### `json_copy.js`

- `JSON_COPY_SELECTOR = '.json-view, .json-editor, .builder-result-json'`.
- `jsonTextOf(el): string` - a textarea's value, a `.json-editor`'s textarea value, else `el.textContent`.
- `initJsonCopy()` - idempotent (checks `#json-copy-btn`). Appends one hidden `button.json-copy-btn` to `body`, shows it at the top right of a hovered view with non-blank text, hides it 250 ms after mouseout and on any scroll, and on click copies and toasts `JSON copied to clipboard`. Called once from `app.js`.

### `graph.js`

- `renderGraph(svgId, data, opts = {})` - no-op if the SVG element is missing; empty or missing `nodes` clears the SVG and writes no attributes. Otherwise replaces `innerHTML` and sets `width`, `height`, `viewBox`, `style.minWidth`/`minHeight`.

## Data shapes

`data` is `{ nodes, edges }`.

| Node field | Use |
| --- | --- |
| `id` | Edge key; label fallback |
| `label` | Main text |
| `is_initial` | BFS start (first match wins, else `nodes[0]`); class `initial` |
| `is_terminal` | Class `terminal` when not initial |
| `step_type` | Subtitle |
| `description` | Subtitle when no `step_type`, first 24 chars |
| `role` | Pill on the bottom edge (`rect.role-pill`, `text.role-pill-text`), clipped to 14 chars with the full name in `<title>`; absent adds no markup |
| `x`, `y` | Written by the layout (box centre) |

Edge: `{ from, to, label? }`. Edges with an unknown end are skipped; `from === to` is a self-loop.

| `opts` key | Default | Use |
| --- | --- | --- |
| `colorVar` | `var(--primary-dim)` | Fallback for `arrowColor` |
| `arrowColor` | `colorVar` | Arrow marker fill |
| `rx` | `4` | Node corner radius |
| `nodeClass` | `'fsm'` | Class `node-<nodeClass>` on each rect |

## Invariants and constraints

- XSS: interpolated values go through `esc()` or a whitelist. Not escaped, so trusted constants or pre-escaped text only: `showStatus` `color`, `renderPagination`/`pager` `action`, `chatBubble` `body` and `cls`, `jsonViewHtml` `tag`, `renderGraph` `svgId` and `opts`.
- `renderMarkdown` depends on escaping first. Do not add a pass that emits raw input, puts input text into an attribute, or runs on stashed code.
- `json_highlight.js` never writes `innerHTML`, for tokens or for the fallback; `el.textContent` must equal the input.
- `fillSelect` builds options with `createElement` and `textContent` only (pinned by `tests/test_fsm_llm_monitor/test_agent_selects.py`).
- Focus trap (anchor `plan-2026-11-27T201735-9283c1fd/D-007` beside `_trap`): Tab and Shift+Tab stay inside the top open dialog only; the `keydown` listener exists only while the stack is not empty; `closeDialog` pops even a hidden dialog; "outside" is decided by `contains`, not by membership in the focusable list; `preventDefault` only when the code moves focus; no `inert`-only trap. Read the anchor before editing.
- Use `openDialog`/`closeDialog` as a pair. A dialog hidden by writing `style.display` keeps trapping Tab.
- Graph layout: layers by BFS, unreachable nodes in layer `max+1`, rows of at most `MAX_COLS = 5` columns in serpentine order, a row starts below the previous row's tallest layer. A pair of nodes with more than one edge gets quadratic curves offset +12 / -12 px. Marker id is `arrow-<svgId>`.
- A node with no `role` must add no byte to the SVG.

## Dependencies

- Internal imports are exactly those in the diagram. External: none; browser APIs only.
- Styles for emitted classes live in `static/style.css` (including `json-copy-btn`, `json-editor`, `json-overlay`, `role-pill`, `role-pill-text`, `role-usage`).
- `showToast` uses `#toast-live` from `src/fsm_llm/monitor/templates/index.html` and skips the mirror when it is missing.
- `showDrawerDetailView` depends on the four element ids listed above from the same template.

## Failure modes

- `copyToClipboard` returns `true` without checking the result of the `execCommand` fallback.
- `relativeTime` on an unparseable date returns `NaNd ago`.
- `formatTime` on an unparseable non-ISO string returns a substring that may be meaningless.
- `hashInstances` throws on `null` or `undefined` items.

## Working here

- Style: 4-space indent, ES module named exports, JSDoc comments, no dependencies.
- New panel that shows JSON: write it with `jsonViewHtml` and call `highlightJsonIn` after `innerHTML`; it then gets the Copy button with no further code. Add a row to `tests/test_fsm_llm_monitor/static_probes/json_surfaces.mjs`.
- New Markdown feature: add the pass in `blocks()` after the escape and before paragraph wrapping; a block element also needs the stash and the clean-up regexes.
- Changing the node box: update `W`/`H` in `graph.js` and check the CSS.
- New file here ships automatically (`pyproject.toml` package data `static/**/*`). `tests/test_fsm_llm_monitor/test_app.py` lists `dom.js`, `format.js`, `markdown.js`, `json_highlight.js`, `graph.js` for existence and serving checks (not `json_copy.js`); update it on a rename or removal.
- Tests: `.venv/bin/python -m pytest tests/test_fsm_llm_monitor/test_static_js.py` from the repo root runs the node probes in `tests/test_fsm_llm_monitor/static_probes/` (for example `markdown*.mjs`, `json_highlight.mjs`, `graph_defaults.mjs`, `dialog_focus.mjs`, `roles_page.mjs`); they need node 18 or newer. Check real Tab order and hover behavior by hand in a browser.
