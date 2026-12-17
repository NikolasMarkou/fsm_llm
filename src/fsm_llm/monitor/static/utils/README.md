# utils

Small browser helpers for the FSM-LLM Monitor web dashboard, in `src/fsm_llm/monitor/static/utils`. They cover safe HTML building, dialogs, time and number formatting, a small Markdown renderer, JSON colouring and copying, and an SVG graph drawer.

## What it is for

The FSM-LLM Monitor (command `fsm-llm-monitor`) is a web dashboard for watching and driving FSM (finite state machine) conversations and agents. Its frontend is plain JavaScript modules with no build step, served as they are under `/static/`. The pages build HTML as strings and assign it to `innerHTML`, so values from the server or from a model must be escaped first (turned into harmless text). These helpers do that, and they keep badges, toasts, JSON views and graphs looking the same on every page. None of them talk to the server.

## How it works

```text
   text, numbers, JSON or graph data from a page
                        │
      ┌─────────────────┼─────────────────┐
      ▼                 ▼                 ▼
┌────────────┐    ┌────────────┐    ┌────────────┐
│ dom.js     │    │ markdown.js│    │ graph.js   │
│ esc() and  │    │ uses esc() │    │ uses esc() │
│ UI helpers │    │ from dom.js│    │ from dom.js│
└────────────┘    └────────────┘    └────────────┘
      │                 │                 │
      └─────────────────┼─────────────────┘
                        ▼
              HTML or SVG in the page
                        │
                        ▼
             ┌─────────────────────┐
             │ json_highlight.js   │  colours JSON text already on
             │ json_copy.js        │  the page, adds a Copy button
             └─────────────────────┘
```

- `dom.js` is the base: `esc()` escapes text for HTML, and the other helpers there build common markup or touch the page.
- `markdown.js` escapes its input first and only then converts a subset of Markdown to HTML, so raw HTML in a chat message shows as text.
- `json_highlight.js` splits JSON into tokens (keys, strings, numbers and so on) and builds one `span` per token with `textContent`, so the text on the page stays exactly the input.
- `json_copy.js` shows one floating "Copy" button when the mouse is over any JSON view.
- `graph.js` places nodes in layers with breadth-first search (visiting nodes level by level from the initial one) and draws boxes and arrows into an `<svg>`.
- `format.js` stands alone and turns timestamps and numbers into short strings.

## Files

- `dom.js` - escaping, element lookup (`$`), toasts, status and error lines, badges, dialog open/close with focus trap, pagination, select filling, form value parsing, clipboard copy, search highlighting.
- `format.js` - `formatTime`, `relativeTime`, `formatNumber`.
- `markdown.js` - `renderMarkdown(text)`.
- `json_highlight.js` - `tokenizeJson`, `renderJson`, `highlightJsonIn`, `attachJsonOverlay` (colours a textarea while you type).
- `json_copy.js` - `initJsonCopy()`, called once by `static/app.js`.
- `graph.js` - `renderGraph(svgId, data, opts)`.

## How to use it

From a module in `static/pages/`, in the browser:

```js
import { esc, jsonViewHtml, showToast, statusBadge } from '../utils/dom.js';
import { highlightJsonIn } from '../utils/json_highlight.js';
import { formatNumber } from '../utils/format.js';
import { renderMarkdown } from '../utils/markdown.js';
import { renderGraph } from '../utils/graph.js';

const box = document.getElementById('some-panel');
box.innerHTML = `${statusBadge('running')} ${esc('<b>shown as text</b>')}`
    + jsonViewHtml(JSON.stringify({ step: 1 }, null, 2), 'pre');
highlightJsonIn(box);                  // colour the JSON after innerHTML

formatNumber(12345);                   // "12.3K"
renderMarkdown('**bold** and `code`'); // <p><strong>bold</strong> and <code ...>code</code></p>
showToast('Saved', 'success');

renderGraph('viz-svg', {
    nodes: [{ id: 'start', is_initial: true }, { id: 'end', is_terminal: true }],
    edges: [{ from: 'start', to: 'end', label: 'done' }],
});
```

## Things to know

- Not every argument is escaped. The `color` of `showStatus`, the `action` of `renderPagination` and `pager`, the `cls` and `body` of `chatBubble`, the `tag` of `jsonViewHtml`, and the `svgId` and `opts` of `renderGraph` go into markup as given. Pass constants or text you escaped yourself.
- `renderMarkdown` supports fenced and inline code, `#` to `###` headings (drawn as bold text), bold, italic, bullet and numbered lists, horizontal rules, GitHub style tables (at most 64 columns) and `>` quotes (nested up to 8 levels). Links and images are not supported.
- JSON text longer than 200000 characters, or text that does not parse, is shown without colours (the textarea overlay colours invalid text too).
- `renderGraph` writes `x` and `y` onto the node objects you pass in. Graphs with more than 5 layers wrap into rows. Nodes not reachable from the initial node go in one extra layer at the end.
- Close a dialog with `closeDialog`. Hiding one by setting `style.display` directly leaves it on the focus-trap stack, so Tab keeps being trapped.
- `copyToClipboard` falls back to `document.execCommand('copy')` and resolves to `true` without checking that the fallback copied anything.
- Tests live in `tests/test_fsm_llm_monitor/`: `test_static_js.py` runs node probes (small `.mjs` scripts in `static_probes/`), and `test_app.py` checks that files here are served. `json_copy.js` has no probe and is not in the `test_app.py` list.
