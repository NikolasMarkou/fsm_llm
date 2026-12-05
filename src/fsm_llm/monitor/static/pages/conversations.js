// FSM-LLM Monitor — Conversation Detail & Chat

import { state } from '../services/state.js';
import { fetchJson, postJson } from '../services/api.js';
import { $, esc, jsonViewHtml, renderLLMData, copyToClipboard, showToast, openDialog, showDrawerDetailView } from '../utils/dom.js';
import { renderMarkdown } from '../utils/markdown.js';
import { highlightJsonIn } from '../utils/json_highlight.js';

// Forward references (set by app.js)
let _showPage, _refreshActivityTable, _refreshDetailPanel, _openDrawer, _refreshInstances;
let _detailRequestId = 0;
// Conversation id with a chat send in flight. While set, a re-render of that
// conversation (WS-triggered refresh) is deferred so the optimistic user
// bubble and the reply are not wiped by a detached chat log.
let _sendingConvId = null;
let _rerenderAfterSend = false;
// The conversation whose detail HTML is in `#conv-detail` now (null before the first paint and after a failed load).
// A re-render during a send is skipped only when the DOM already shows that conversation: another one on screen
// has no in-flight chat log to protect and must give way to the conversation the user opened.
let _renderedConvId = null;

export function setDeps(deps) {
    _showPage = deps.showPage;
    _refreshActivityTable = deps.refreshActivityTable;
    _refreshDetailPanel = deps.refreshDetailPanel;
    _openDrawer = deps.openDrawer;
    _refreshInstances = deps.refreshInstances;
}

export function showConversationInDrawer(instanceId, convId) {
    if (state.currentPage !== 'control') _showPage?.('control');

    // Make the owning FSM the drawer's selected instance (for example right
    // after a launch, which opens the conversation without openDrawer) so
    // Back shows that instance instead of an empty panel.
    if (state.selectedDetailId !== instanceId || state.selectedDetailType !== 'fsm') {
        _openDrawer?.(instanceId, 'fsm', { fetchDetail: false });  // the conversation view hides that panel; Back refreshes it
    }
    state.selectedConvInstanceId = instanceId;
    state.selectedConvReadOnly = !instanceId;
    state.selectedConvId = convId;

    const drawer = $('ctrl-drawer');
    const backdrop = $('ctrl-drawer-backdrop');
    if (backdrop) backdrop.style.display = 'block';
    openDialog(drawer, 'block');

    const backBtn = $('ctrl-drawer-back');
    const drawerContent = $('ctrl-drawer-content');
    const convWrapper = $('conv-detail-wrapper');
    const eventsWrapper = $('ctrl-drawer-events-wrapper');
    if (backBtn) backBtn.style.display = instanceId ? 'inline-block' : 'none';  // an attached conversation has no panel to go back to
    if (drawerContent) drawerContent.style.display = 'none';
    if (convWrapper) convWrapper.style.display = 'block';
    if (eventsWrapper) eventsWrapper.style.display = 'none';

    const titleEl = $('ctrl-drawer-title');
    const inst = state.instances.find(i => i.instance_id === instanceId);
    const instLabel = inst ? (inst.label || instanceId.substring(0, 12)) : instanceId.substring(0, 12);
    if (titleEl) titleEl.textContent = instanceId ? `${instLabel} \u2192 Conversation` : 'Conversation';

    showConversationDetail(convId);
}

export function drawerBack() {
    showDrawerDetailView();

    state.selectedConvId = null;
    state.selectedConvReadOnly = false;

    if (state.selectedDetailId && state.selectedDetailType) {
        _refreshDetailPanel?.(state.selectedDetailId, state.selectedDetailType);
    }
}

export async function showConversationDetail(convId) {
    if (_sendingConvId === convId && _renderedConvId === convId) {
        state.selectedConvId = convId;
        _rerenderAfterSend = true;
        return;
    }
    const thisRequest = ++_detailRequestId;
    state.selectedConvId = convId;
    const detail = $('conv-detail');
    const chatInput = $('conv-chat-input');
    if (!detail) return;

    try {
        const data = await fetchJson(`/api/conversations/${encodeURIComponent(convId)}`);
        if (thisRequest !== _detailRequestId || state.selectedConvId !== convId) return;
        // A send may have started while this request was in flight; a view that still shows another conversation is painted,
        // and the reply is shown by the re-render that follows the send.
        if (_sendingConvId === convId) {
            _rerenderAfterSend = true;
            if (_renderedConvId === convId) return;
        }

        // The owner is the explicit id of the entry, else the snapshot's; with neither the view is read-only
        // (D-010): never a guessed FSM, a message or End could reach another one.
        if (data.instance_id) state.selectedConvInstanceId = data.instance_id;
        state.selectedConvReadOnly = !state.selectedConvInstanceId;

        let html = '<div class="kv">';
        html += `<span class="key">ID:</span><span class="val mono-id">${esc(data.conversation_id)}</span>`;
        html += `<span class="key">State:</span><span class="val text-primary-bold">${esc(data.current_state)}</span>`;
        if (data.role) html += `<span class="key">Role:</span><span class="val"><span class="role-badge">${esc(data.role)}</span></span>`;
        html += `<span class="key">Description:</span><span class="val">${esc(data.state_description)}</span>`;
        html += `<span class="key">Terminal:</span><span class="val">${data.is_terminal ? '<span class="text-error">Yes</span>' : '<span class="text-success">No</span>'}</span>`;
        html += `<span class="key">Stack Depth:</span><span class="val">${esc(data.stack_depth || 1)}</span>`;
        html += '</div>';

        const ownerId = data.instance_id || state.selectedConvInstanceId;
        if (!data.is_terminal && !state.selectedConvReadOnly) {
            html += `<div class="btn-row"><button class="btn btn-sm btn-warning" data-action="end-conversation" data-instance-id="${esc(ownerId)}" data-conv-id="${esc(data.conversation_id || convId)}">End conversation</button></div>`;
        }

        if (data.context_data && Object.keys(data.context_data).length > 0) {
            html += '<div class="panel-title panel-title-spaced panel-title-flex"><span>Context Data</span><button class="btn btn-sm" data-action="copy-context">Copy JSON</button></div>';
            html += '<div class="kv" id="conv-context-kv">';
            for (const k in data.context_data) {
                const v = data.context_data[k];
                html += `<span class="key">${esc(k)}:</span><span class="val">${typeof v === 'object' ? jsonViewHtml(JSON.stringify(v)) : esc(String(v))}</span>`;
            }
            html += '</div>';
            state._lastContextData = data.context_data;
        } else {
            state._lastContextData = null;
        }

        if (data.last_extraction) {
            html += '<div class="panel-title panel-title-spaced">Last Extraction (Pass 1)</div>';
            html += `<div class="llm-data-panel extraction">${renderLLMData(data.last_extraction)}</div>`;
        }
        if (data.last_transition) {
            html += '<div class="panel-title panel-title-spaced">Last Transition Decision</div>';
            html += `<div class="llm-data-panel transition">${renderLLMData(data.last_transition)}</div>`;
        }
        if (data.last_response) {
            html += '<div class="panel-title panel-title-spaced">Last Response Generation (Pass 2)</div>';
            html += `<div class="llm-data-panel response">${renderLLMData(data.last_response)}</div>`;
        }
        if (data.cut_off) {
            const cut = [data.cut_off.reply ? 'reply' : '', ...(data.cut_off.fields || [])].filter(Boolean);
            html += `<div class="ended-indicator text-error">Cut off at max_tokens: ${esc(cut.join(', '))}</div>`;
        }
        for (const [key, title] of [['classification_results', 'Classification Results'], ['transition_classification', 'Transition Classifier (tie)']]) {
            if (data[key] && Object.keys(data[key]).length > 0) {
                html += `<div class="panel-title panel-title-spaced">${title}</div>`;
                html += `<div class="llm-data-panel transition">${renderLLMData(data[key])}</div>`;
            }
        }

        // Always render the chat log so a send has somewhere to append to,
        // even before the first message.
        const history = Array.isArray(data.message_history) ? data.message_history : [];
        html += `<div class="panel-title panel-title-spaced">Message History (${history.length})</div>`;
        html += '<div class="chat-container" id="conv-chat-log">';
        for (const msg of history) {
            const role = msg.role || 'system';
            const content = msg.content || '';
            const bubbleClass = role === 'user' ? 'user' : 'assistant';
            html += `<div class="chat-bubble ${bubbleClass}">`;
            html += `<div class="chat-role-tag">${esc(role)}</div>`;
            html += role === 'user' ? esc(content) : `<div class="md-body">${renderMarkdown(content)}</div>`;
            html += '</div>';
        }
        html += '</div>';

        if (data.is_terminal) html += '<div class="ended-indicator">Conversation ended</div>';

        detail.innerHTML = html;
        _renderedConvId = convId;
        highlightJsonIn(detail);

        const chatLogEl = $('conv-chat-log');
        if (chatLogEl) chatLogEl.scrollTop = chatLogEl.scrollHeight;

        if (chatInput) {
            chatInput.style.display = (!data.is_terminal && !state.selectedConvReadOnly) ? 'block' : 'none';
        }
        // Only the conversation being answered has a disabled input.
        const msgInput = $('conv-message-input');
        if (msgInput) msgInput.disabled = _sendingConvId === convId;

        const titleEl = $('ctrl-drawer-title');
        if (titleEl) {
            const inst = state.instances.find(i => i.instance_id === state.selectedConvInstanceId);
            const instLabel = inst ? (inst.label || String(state.selectedConvInstanceId || '').substring(0, 12)) : '';
            titleEl.textContent = `${instLabel ? `${instLabel} \u2192 ` : ''}${data.current_state}`;
        }
    } catch (e) {
        // A newer request, or another conversation, owns the view: a late failure paints nothing.
        if (thisRequest !== _detailRequestId || state.selectedConvId !== convId) return;
        _renderedConvId = null;
        detail.innerHTML = `<span class="error-message">Failed to load conversation: ${esc(e?.message || 'request failed')}</span>`;
        if (chatInput) chatInput.style.display = 'none';
        console.error('showConversationDetail:', e);
    }
}

export function copyContextData() {
    const data = state._lastContextData;
    if (!data) return;
    copyToClipboard(JSON.stringify(data, null, 2)).then(() => {
        const btn = $('conv-context-kv')?.previousElementSibling?.querySelector('.btn');
        if (btn) {
            const orig = btn.textContent;
            btn.textContent = 'Copied!';
            btn.classList.add('btn-primary');
            setTimeout(() => { btn.textContent = orig; btn.classList.remove('btn-primary'); }, 1500);
        }
    });
}

function _smoothScrollToBottom(el) {
    el?.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
}

function _addTypingIndicator(chatLog) {
    if (!chatLog) return;
    chatLog.insertAdjacentHTML('beforeend',
        `<div class="chat-bubble assistant typing-indicator" id="typing-indicator"><div class="chat-role-tag">assistant</div><span class="typing-dots"><span></span><span></span><span></span></span></div>`
    );
    _smoothScrollToBottom(chatLog);
}

function _removeTypingIndicator() {
    $('typing-indicator')?.remove();
}

// Re-export for builder.js to reuse
export { _addTypingIndicator as addTypingIndicator, _removeTypingIndicator as removeTypingIndicator };

export async function sendChatMessage() {
    if (!state.selectedConvId || !state.selectedConvInstanceId || state.selectedConvReadOnly) return;
    if (_sendingConvId) { showToast('Another message is still being answered', 'error'); return; }
    const input = $('conv-message-input');
    const message = input.value.trim();
    if (!message) return;
    const convId = state.selectedConvId;
    const instanceId = state.selectedConvInstanceId;
    input.value = '';
    input.disabled = true;
    _sendingConvId = convId;
    _rerenderAfterSend = false;
    // Drop any render that was already in flight for the old history.
    _detailRequestId++;

    const chatLog = $('conv-chat-log');
    if (chatLog) {
        chatLog.insertAdjacentHTML('beforeend',
            `<div class="chat-bubble user"><div class="chat-role-tag">user</div>${esc(message)}</div>`
        );
        _smoothScrollToBottom(chatLog);
    }

    _addTypingIndicator(chatLog);

    try {
        const data = await postJson(`/api/fsm/${encodeURIComponent(instanceId)}/converse`, {
            conversation_id: convId, message
        });
        _removeTypingIndicator();

        // The drawer may show another conversation by now: its badge and chat
        // input are not this reply's to change.
        const here = state.selectedConvId === convId;
        const responseText = data.response || '';
        if (here && chatLog && responseText) {
            chatLog.insertAdjacentHTML('beforeend',
                `<div class="chat-bubble assistant"><div class="chat-role-tag">assistant</div><div class="md-body">${renderMarkdown(responseText)}</div></div>`
            );
            _smoothScrollToBottom(chatLog);
        }
        if (here && (data.current_state || data.is_terminal)) {
            const stateEl = $('conv-detail')?.querySelector('.text-primary-bold');
            if (stateEl && data.current_state) stateEl.textContent = data.current_state;
            if (data.is_terminal) {
                const chatInputEl = $('conv-chat-input');
                if (chatInputEl) chatInputEl.style.display = 'none';
            }
        }
        if (state.currentPage === 'dashboard') _refreshActivityTable?.();
    } catch (e) {
        _removeTypingIndicator();
        // A toast always; the bubble and the typed text only where the user still is (the input is shared).
        showToast(`Message not sent: ${e.message || 'Request failed'}`, 'error');
        if (state.selectedConvId === convId) {
            if (chatLog) {
                chatLog.insertAdjacentHTML('beforeend',
                    `<div class="chat-bubble error"><div class="chat-role-tag">error</div>${esc(e.message || 'Request failed')}</div>`
                );
                _smoothScrollToBottom(chatLog);
            }
            if (!input.value) input.value = message;
        }
        console.error('sendChatMessage:', e);
    }
    _sendingConvId = null;
    input.disabled = false;
    // The input is shared: take focus only for the conversation still shown, and only while it is visible.
    if (state.selectedConvId === convId && $('conv-chat-input')?.style.display !== 'none') input.focus();
    // Catch up on any refresh deferred during the send.
    if (_rerenderAfterSend && state.selectedConvId === convId) {
        _rerenderAfterSend = false;
        showConversationDetail(convId);
    }
    _rerenderAfterSend = false;
}

/** POST /api/fsm/{id}/end for a conversation of a managed FSM, then refresh. */
export async function endConversation(instanceId, convId) {
    if (!instanceId || !convId || state.selectedConvReadOnly) return;
    if (!confirm('End this conversation?')) return;
    try {
        await postJson(`/api/fsm/${encodeURIComponent(instanceId)}/end`, { conversation_id: convId });
        showToast('Conversation ended', 'success');
    } catch (e) {
        console.error('endConversation:', e);
        showToast(`Failed to end conversation: ${e.message}`, 'error');
        return;
    }
    if (state.selectedConvId === convId) showConversationDetail(convId);
    if (state.selectedDetailId === instanceId && state.selectedDetailType === 'fsm') {
        _refreshDetailPanel?.(instanceId, 'fsm');
    }
    _refreshInstances?.();
    if (state.currentPage === 'dashboard') _refreshActivityTable?.();
}
