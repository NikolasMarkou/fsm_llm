// FSM-LLM Monitor: the one "copy JSON" hover button. Every JSON view of the monitor is found by a selector
// (`jsonViewHtml` output, the colour-overlay editors, the builder result box), so a new JSON view gets the
// button by using those helpers; nothing is added per page.

import { copyToClipboard, showToast } from './dom.js';
import { JSON_VIEW_CLASS } from './json_highlight.js';

/** What counts as a JSON view: coloured JSON text, an overlay editor (its textarea), the builder result box. */
export const JSON_COPY_SELECTOR = `.${JSON_VIEW_CLASS}, .json-editor, .builder-result-json`;

/** The JSON text of a view: a textarea's value, an overlay editor's textarea value, else the element text. */
export function jsonTextOf(el) {
    if (el.matches('textarea')) return el.value;
    const area = el.matches('.json-editor') ? el.querySelector('textarea') : null;
    return (area ? area.value : el.textContent) || '';
}

/** Install the hover button once (one floating button, delegated mouse events, safe to call twice). */
export function initJsonCopy() {
    if (document.getElementById('json-copy-btn')) return;
    const btn = document.createElement('button');
    btn.id = 'json-copy-btn';
    btn.type = 'button';
    btn.className = 'btn btn-sm json-copy-btn';
    btn.textContent = 'Copy';
    btn.title = 'Copy this JSON to the clipboard';
    btn.hidden = true;
    document.body.appendChild(btn);

    let target = null;
    let hideTimer = 0;
    const hide = () => { btn.hidden = true; target = null; };
    const show = (el) => {
        clearTimeout(hideTimer);
        if (el === target && !btn.hidden) return;
        const text = jsonTextOf(el);
        if (!text.trim()) { hide(); return; }
        target = el;
        const r = el.getBoundingClientRect();
        btn.hidden = false;
        btn.textContent = 'Copy';
        // top right corner of the view, kept inside the window
        const left = Math.max(4, Math.min(window.innerWidth - btn.offsetWidth - 4, r.right - btn.offsetWidth - 8));
        const top = Math.max(4, Math.min(window.innerHeight - btn.offsetHeight - 4, r.top + 6));
        btn.style.left = `${left}px`;
        btn.style.top = `${top}px`;
    };
    const later = () => { clearTimeout(hideTimer); hideTimer = setTimeout(hide, 250); };

    document.addEventListener('mouseover', (e) => {
        if (e.target === btn) { clearTimeout(hideTimer); return; }
        const el = e.target.closest?.(JSON_COPY_SELECTOR);
        if (el) show(el);
    });
    document.addEventListener('mouseout', (e) => {
        if (e.target === btn || e.target.closest?.(JSON_COPY_SELECTOR)) later();
    });
    document.addEventListener('scroll', hide, true);
    btn.addEventListener('click', async () => {
        if (!target) return;
        await copyToClipboard(jsonTextOf(target));
        btn.textContent = 'Copied';
        showToast('JSON copied to clipboard', 'success');
        clearTimeout(hideTimer);
        hideTimer = setTimeout(hide, 900);
    });
}
