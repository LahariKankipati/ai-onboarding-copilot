/**
 * copilot.js — Drop-in AI onboarding copilot widget.
 *
 * Usage (add to any webpage):
 *   <script src="copilot.js" data-api="http://localhost:8001"></script>
 *
 * What it does automatically:
 *   - Injects a floating chat button (bottom-right)
 *   - Tracks page navigation and sends events to /event
 *   - Polls /trigger every 15s for proactive tips
 *   - Streams answers token-by-token from /chat
 *   - Shows source citations as clickable chips
 *   - Sends thumbs up/down feedback to /feedback
 */

(function () {
  'use strict';

  // ── Config ─────────────────────────────────────────────────────────────────

  const API = (document.currentScript && document.currentScript.dataset.api)
    || 'http://localhost:8001';
  const POLL_INTERVAL = 15000;   // poll for tips every 15s
  const TIME_INTERVAL = 15000;   // send time-on-page every 15s
  const SESSION_KEY   = 'copilot_session_id';

  // ── Session ────────────────────────────────────────────────────────────────

  function getSessionId() {
    let id = sessionStorage.getItem(SESSION_KEY);
    if (!id) {
      id = 'session-' + Math.random().toString(36).slice(2, 10)
              + '-' + Date.now().toString(36);
      sessionStorage.setItem(SESSION_KEY, id);
    }
    return id;
  }

  const SESSION_ID = getSessionId();

  // ── Styles ─────────────────────────────────────────────────────────────────

  const STYLES = `
    #copilot-btn {
      position: fixed; bottom: 24px; right: 24px; z-index: 9998;
      width: 52px; height: 52px; border-radius: 50%;
      background: #1a1a1a; border: none; cursor: pointer;
      box-shadow: 0 4px 16px rgba(0,0,0,0.18);
      display: flex; align-items: center; justify-content: center;
      transition: transform 0.2s, box-shadow 0.2s;
    }
    #copilot-btn:hover { transform: scale(1.07); box-shadow: 0 6px 20px rgba(0,0,0,0.22); }
    #copilot-btn svg { width: 22px; height: 22px; }

    #copilot-panel {
      position: fixed; bottom: 88px; right: 24px; z-index: 9999;
      width: 380px; height: 560px;
      background: #fff; border-radius: 16px;
      box-shadow: 0 8px 40px rgba(0,0,0,0.14);
      display: flex; flex-direction: column;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      font-size: 14px; overflow: hidden;
      transform: scale(0.92) translateY(12px); opacity: 0;
      transition: transform 0.2s cubic-bezier(.4,0,.2,1), opacity 0.2s;
      pointer-events: none;
    }
    #copilot-panel.open {
      transform: scale(1) translateY(0); opacity: 1; pointer-events: all;
    }

    #copilot-header {
      padding: 14px 16px 12px;
      background: #1a1a1a; color: #fff;
      display: flex; align-items: center; gap: 10px;
      border-radius: 16px 16px 0 0; flex-shrink: 0;
    }
    #copilot-header-dot {
      width: 8px; height: 8px; border-radius: 50%; background: #4ade80;
    }
    #copilot-header-title { font-weight: 600; font-size: 14px; flex: 1; }
    #copilot-header-sub { font-size: 11px; opacity: 0.6; }
    #copilot-close {
      background: none; border: none; color: #fff; cursor: pointer;
      opacity: 0.6; font-size: 18px; line-height: 1; padding: 0 2px;
    }
    #copilot-close:hover { opacity: 1; }

    #copilot-messages {
      flex: 1; overflow-y: auto; padding: 14px 14px 4px;
      display: flex; flex-direction: column; gap: 10px;
      scroll-behavior: smooth;
    }
    #copilot-messages::-webkit-scrollbar { width: 4px; }
    #copilot-messages::-webkit-scrollbar-thumb {
      background: #e0e0e0; border-radius: 2px;
    }

    .msg { max-width: 88%; animation: fadeIn 0.18s ease; }
    .msg-user {
      align-self: flex-end;
      background: #1a1a1a; color: #fff;
      border-radius: 14px 14px 3px 14px;
      padding: 9px 13px; font-size: 13px; line-height: 1.5;
    }
    .msg-bot {
      align-self: flex-start;
      background: #f5f5f5; color: #1a1a1a;
      border-radius: 3px 14px 14px 14px;
      padding: 10px 13px; font-size: 13px; line-height: 1.6;
    }
    .msg-bot pre {
      background: #1a1a1a; color: #e8e6e0;
      padding: 10px 12px; border-radius: 8px;
      font-size: 12px; overflow-x: auto;
      margin: 8px 0 4px; line-height: 1.5;
      font-family: 'Fira Code', 'Courier New', monospace;
    }
    .msg-bot code {
      background: #e8e8e8; padding: 1px 5px; border-radius: 4px;
      font-family: 'Fira Code', 'Courier New', monospace; font-size: 12px;
    }
    .msg-bot pre code { background: none; padding: 0; }

    .citations {
      display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px;
    }
    .citation-chip {
      font-size: 11px; background: #eff6ff; color: #1d4ed8;
      border: 1px solid #bfdbfe; border-radius: 20px;
      padding: 2px 9px; text-decoration: none; cursor: pointer;
      transition: background 0.15s;
    }
    .citation-chip:hover { background: #dbeafe; }

    .feedback-row {
      display: flex; gap: 6px; margin-top: 7px; align-items: center;
    }
    .feedback-btn {
      background: none; border: 1px solid #e5e5e5;
      border-radius: 6px; padding: 3px 8px;
      cursor: pointer; font-size: 13px; transition: all 0.15s;
      color: #888;
    }
    .feedback-btn:hover { border-color: #ccc; color: #444; }
    .feedback-btn.active-up { border-color: #4ade80; color: #16a34a; background: #f0fdf4; }
    .feedback-btn.active-down { border-color: #f87171; color: #dc2626; background: #fef2f2; }

    .typing-indicator {
      align-self: flex-start;
      background: #f5f5f5; border-radius: 3px 14px 14px 14px;
      padding: 12px 16px; display: flex; gap: 5px; align-items: center;
    }
    .typing-dot {
      width: 7px; height: 7px; border-radius: 50%; background: #aaa;
      animation: bounce 1.2s infinite;
    }
    .typing-dot:nth-child(2) { animation-delay: 0.2s; }
    .typing-dot:nth-child(3) { animation-delay: 0.4s; }

    #copilot-input-area {
      padding: 10px 12px 12px; border-top: 1px solid #f0f0f0;
      display: flex; gap: 8px; flex-shrink: 0;
    }
    #copilot-input {
      flex: 1; border: 1px solid #e5e5e5; border-radius: 10px;
      padding: 9px 12px; font-size: 13px; outline: none; resize: none;
      font-family: inherit; line-height: 1.4; max-height: 100px;
      transition: border-color 0.15s;
    }
    #copilot-input:focus { border-color: #1a1a1a; }
    #copilot-input::placeholder { color: #bbb; }
    #copilot-send {
      width: 36px; height: 36px; border-radius: 10px;
      background: #1a1a1a; border: none; cursor: pointer;
      display: flex; align-items: center; justify-content: center;
      align-self: flex-end; flex-shrink: 0;
      transition: background 0.15s, transform 0.1s;
    }
    #copilot-send:hover { background: #333; }
    #copilot-send:active { transform: scale(0.95); }
    #copilot-send:disabled { background: #ccc; cursor: not-allowed; }

    #copilot-tip-bar {
      position: fixed; bottom: 88px; right: 24px; z-index: 9997;
      width: 340px; background: #1a1a1a; color: #fff;
      border-radius: 12px; padding: 13px 15px;
      box-shadow: 0 4px 20px rgba(0,0,0,0.16);
      transform: translateY(12px); opacity: 0;
      transition: transform 0.25s cubic-bezier(.4,0,.2,1), opacity 0.25s;
      pointer-events: none; font-family: -apple-system, sans-serif;
    }
    #copilot-tip-bar.visible {
      transform: translateY(0); opacity: 1; pointer-events: all;
    }
    #copilot-tip-msg { font-size: 13px; line-height: 1.5; margin-bottom: 10px; }
    #copilot-tip-actions { display: flex; gap: 8px; }
    .tip-accept {
      flex: 1; background: #fff; color: #1a1a1a;
      border: none; border-radius: 8px; padding: 7px 12px;
      font-size: 12px; font-weight: 600; cursor: pointer;
      transition: background 0.15s;
    }
    .tip-accept:hover { background: #f0f0f0; }
    .tip-dismiss {
      background: none; border: 1px solid rgba(255,255,255,0.25);
      color: rgba(255,255,255,0.7); border-radius: 8px;
      padding: 7px 12px; font-size: 12px; cursor: pointer;
      transition: all 0.15s;
    }
    .tip-dismiss:hover { border-color: rgba(255,255,255,0.5); color: #fff; }

    @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
    @keyframes bounce {
      0%, 60%, 100% { transform: translateY(0); }
      30% { transform: translateY(-5px); }
    }
    @media (max-width: 440px) {
      #copilot-panel { width: calc(100vw - 24px); right: 12px; bottom: 80px; }
      #copilot-tip-bar { width: calc(100vw - 32px); right: 16px; }
    }
  `;

  // ── DOM creation ───────────────────────────────────────────────────────────

  function createWidget() {
    // Inject styles
    const style = document.createElement('style');
    style.textContent = STYLES;
    document.head.appendChild(style);

    // Floating button
    const btn = document.createElement('button');
    btn.id = 'copilot-btn';
    btn.setAttribute('aria-label', 'Open AI assistant');
    btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round">
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
    </svg>`;
    document.body.appendChild(btn);

    // Chat panel
    const panel = document.createElement('div');
    panel.id = 'copilot-panel';
    panel.setAttribute('role', 'dialog');
    panel.setAttribute('aria-label', 'AI onboarding assistant');
    panel.innerHTML = `
      <div id="copilot-header">
        <div id="copilot-header-dot"></div>
        <div>
          <div id="copilot-header-title">Supabase Assistant</div>
          <div id="copilot-header-sub">Ask me anything about Supabase</div>
        </div>
        <button id="copilot-close" aria-label="Close">×</button>
      </div>
      <div id="copilot-messages" role="log" aria-live="polite"></div>
      <div id="copilot-input-area">
        <textarea
          id="copilot-input"
          placeholder="Ask about Supabase..."
          rows="1"
          aria-label="Your question"
        ></textarea>
        <button id="copilot-send" aria-label="Send">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none"
               stroke="#fff" stroke-width="2.5" stroke-linecap="round">
            <line x1="22" y1="2" x2="11" y2="13"/>
            <polygon points="22 2 15 22 11 13 2 9 22 2"/>
          </svg>
        </button>
      </div>
    `;
    document.body.appendChild(panel);

    // Tip bar
    const tipBar = document.createElement('div');
    tipBar.id = 'copilot-tip-bar';
    tipBar.setAttribute('role', 'status');
    tipBar.innerHTML = `
      <div id="copilot-tip-msg"></div>
      <div id="copilot-tip-actions">
        <button class="tip-accept" id="copilot-tip-accept">Show me how</button>
        <button class="tip-dismiss" id="copilot-tip-dismiss">Dismiss</button>
      </div>
    `;
    document.body.appendChild(tipBar);

    return { btn, panel, tipBar };
  }

  // ── Widget state ───────────────────────────────────────────────────────────

  let isOpen = false;
  let isStreaming = false;
  let currentTip = null;
  let lastQuestion = '';

  // ── DOM helpers ────────────────────────────────────────────────────────────

  function getEl(id) { return document.getElementById(id); }

  function scrollToBottom() {
    const msgs = getEl('copilot-messages');
    if (msgs) msgs.scrollTop = msgs.scrollHeight;
  }

  function addMessage(role, content, citations, msgId) {
    const msgs = getEl('copilot-messages');
    if (!msgs) return null;

    const div = document.createElement('div');
    div.className = `msg msg-${role}`;
    if (msgId) div.id = msgId;

    if (role === 'user') {
      div.textContent = content;
    } else {
      div.innerHTML = formatMarkdown(content);

      // Citations
      if (citations && citations.length > 0) {
        const cRow = document.createElement('div');
        cRow.className = 'citations';
        const seen = new Set();
        citations.forEach(c => {
          if (!seen.has(c.url)) {
            seen.add(c.url);
            const chip = document.createElement('a');
            chip.className = 'citation-chip';
            chip.href = c.url;
            chip.target = '_blank';
            chip.rel = 'noopener';
            chip.textContent = c.title || 'Source';
            cRow.appendChild(chip);
          }
        });
        div.appendChild(cRow);
      }

      // Feedback buttons
      const fbRow = document.createElement('div');
      fbRow.className = 'feedback-row';
      fbRow.innerHTML = `
        <button class="feedback-btn" data-rating="1">👍</button>
        <button class="feedback-btn" data-rating="-1">👎</button>
      `;
      fbRow.querySelectorAll('.feedback-btn').forEach(fbBtn => {
        fbBtn.addEventListener('click', () => {
          const rating = parseInt(fbBtn.dataset.rating);
          sendFeedback(lastQuestion, content, rating);
          fbRow.querySelectorAll('.feedback-btn').forEach(b => b.classList.remove('active-up','active-down'));
          fbBtn.classList.add(rating === 1 ? 'active-up' : 'active-down');
        });
      });
      div.appendChild(fbRow);
    }

    msgs.appendChild(div);
    scrollToBottom();
    return div;
  }

  function showTyping() {
    const msgs = getEl('copilot-messages');
    if (!msgs) return;
    const div = document.createElement('div');
    div.className = 'typing-indicator';
    div.id = 'copilot-typing';
    div.innerHTML = `<div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>`;
    msgs.appendChild(div);
    scrollToBottom();
  }

  function hideTyping() {
    const t = getEl('copilot-typing');
    if (t) t.remove();
  }

  function setInputEnabled(enabled) {
    const input = getEl('copilot-input');
    const send = getEl('copilot-send');
    if (input) input.disabled = !enabled;
    if (send) send.disabled = !enabled;
  }

  // ── Markdown formatter ─────────────────────────────────────────────────────

  function formatMarkdown(text) {
    return text
      // Code blocks (``` ... ```)
      .replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) =>
        `<pre><code class="lang-${lang || 'text'}">${escHtml(code.trim())}</code></pre>`)
      // Inline code
      .replace(/`([^`]+)`/g, (_, c) => `<code>${escHtml(c)}</code>`)
      // Bold
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      // Numbered lists
      .replace(/^\d+\.\s(.+)$/gm, '<li>$1</li>')
      .replace(/(<li>.*<\/li>)/s, '<ol>$1</ol>')
      // Bullet lists
      .replace(/^[-•]\s(.+)$/gm, '<li>$1</li>')
      // Line breaks
      .replace(/\n\n/g, '</p><p>')
      .replace(/\n/g, '<br>');
  }

  function escHtml(str) {
    return str.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }

  // ── API calls ──────────────────────────────────────────────────────────────

  async function sendMessage(message) {
    if (!message.trim() || isStreaming) return;

    lastQuestion = message;
    isStreaming = true;
    setInputEnabled(false);

    // Show user message
    addMessage('user', message);
    showTyping();

    try {
      const resp = await fetch(`${API}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message,
          session_id: SESSION_ID,
          stream: true,
        }),
      });

      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

      hideTyping();

      // Create bot message div for streaming into
      const botId = 'msg-bot-' + Date.now();
      const botDiv = document.createElement('div');
      botDiv.className = 'msg msg-bot';
      botDiv.id = botId;
      getEl('copilot-messages').appendChild(botDiv);
      scrollToBottom();

      // Stream tokens
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let fullText = '';
      let citations = [];

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value, { stream: true });
        const lines = chunk.split('\n');

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const data = line.slice(6);

          if (data === '[DONE]') break;

          if (data.startsWith('[CITATIONS]')) {
            try {
              citations = JSON.parse(data.slice(11));
            } catch (_) {}
            continue;
          }

          fullText += data;
          botDiv.innerHTML = formatMarkdown(fullText) + '<span class="cursor">▋</span>';
          scrollToBottom();
        }
      }

      // Final render with citations + feedback
      botDiv.remove();
      addMessage('bot', fullText, citations, botId);

    } catch (err) {
      hideTyping();
      addMessage('bot', 'Sorry, something went wrong. Please try again.');
      console.error('[Copilot]', err);
    } finally {
      isStreaming = false;
      setInputEnabled(true);
      getEl('copilot-input').focus();
    }
  }

  async function sendEvent(eventType, value) {
    try {
      await fetch(`${API}/event`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: SESSION_ID,
          event_type: eventType,
          value: String(value),
        }),
      });
    } catch (_) {}   // fail silently — don't block UX
  }

  async function checkTrigger() {
    if (isOpen) return;  // don't show tip if chat is already open
    try {
      const resp = await fetch(`${API}/trigger/${SESSION_ID}`);
      const data = await resp.json();
      if (data.tip) showTip(data.tip);
    } catch (_) {}
  }

  async function sendFeedback(question, answer, rating) {
    try {
      await fetch(`${API}/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: SESSION_ID,
          message: question,
          answer,
          rating,
        }),
      });
    } catch (_) {}
  }

  async function dismissTip(tipId) {
    try {
      await fetch(`${API}/trigger/dismiss`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: SESSION_ID, tip_id: tipId }),
      });
    } catch (_) {}
  }

  // ── Tip bar ────────────────────────────────────────────────────────────────

  function showTip(tip) {
    if (currentTip) return;   // one tip at a time
    currentTip = tip;

    const bar = getEl('copilot-tip-bar');
    const msg = getEl('copilot-tip-msg');
    const acceptBtn = getEl('copilot-tip-accept');

    msg.textContent = tip.message;
    acceptBtn.textContent = tip.action_label;
    bar.classList.add('visible');

    // Auto-dismiss after 12s
    setTimeout(() => hideTip(false), 12000);
  }

  function hideTip(accepted) {
    const bar = getEl('copilot-tip-bar');
    bar.classList.remove('visible');
    if (currentTip && !accepted) dismissTip(currentTip.id);
    setTimeout(() => { currentTip = null; }, 300);
  }

  // ── Toggle panel ───────────────────────────────────────────────────────────

  function openPanel() {
    isOpen = true;
    getEl('copilot-panel').classList.add('open');
    hideTip(false);

    const msgs = getEl('copilot-messages');
    if (msgs && msgs.children.length === 0) {
      // Welcome message
      addMessage('bot',
        'Hi! I\'m your Supabase assistant. Ask me anything — setting up auth, creating tables, uploading files, or anything else you need help with.',
        []
      );
    }
    setTimeout(() => getEl('copilot-input').focus(), 200);
  }

  function closePanel() {
    isOpen = false;
    getEl('copilot-panel').classList.remove('open');
  }

  // ── Event listeners ────────────────────────────────────────────────────────

  function attachListeners() {
    const btn   = getEl('copilot-btn');
    const close = getEl('copilot-close');
    const input = getEl('copilot-input');
    const send  = getEl('copilot-send');
    const tipAccept  = getEl('copilot-tip-accept');
    const tipDismiss = getEl('copilot-tip-dismiss');

    btn.addEventListener('click', () => isOpen ? closePanel() : openPanel());
    close.addEventListener('click', closePanel);

    // Send on Enter (Shift+Enter = new line)
    input.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        const msg = input.value.trim();
        if (msg) { input.value = ''; sendMessage(msg); }
      }
    });

    // Auto-resize textarea
    input.addEventListener('input', () => {
      input.style.height = 'auto';
      input.style.height = Math.min(input.scrollHeight, 100) + 'px';
    });

    send.addEventListener('click', () => {
      const msg = input.value.trim();
      if (msg) { input.value = ''; sendMessage(msg); }
    });

    // Tip actions
    tipAccept.addEventListener('click', () => {
      if (currentTip) {
        const query = currentTip.action_query;
        hideTip(true);
        openPanel();
        setTimeout(() => sendMessage(query), 300);
      }
    });
    tipDismiss.addEventListener('click', () => hideTip(false));

    // Close panel on outside click
    document.addEventListener('click', e => {
      const panel = getEl('copilot-panel');
      const button = getEl('copilot-btn');
      if (isOpen && panel && !panel.contains(e.target) && !button.contains(e.target)) {
        closePanel();
      }
    });
  }

  // ── Behavior tracking ──────────────────────────────────────────────────────

  function startTracking() {
    // Track initial page view
    sendEvent('page_view', window.location.href);

    // Track time on page (every 15s)
    setInterval(() => {
      sendEvent('time_on_page', '15');
    }, TIME_INTERVAL);

    // Track navigation (SPA-friendly)
    let lastUrl = window.location.href;
    const observer = new MutationObserver(() => {
      if (window.location.href !== lastUrl) {
        lastUrl = window.location.href;
        sendEvent('page_view', lastUrl);
      }
    });
    observer.observe(document.body, { childList: true, subtree: true });

    // Track link clicks as feature interactions
    document.addEventListener('click', e => {
      const link = e.target.closest('a[href]');
      if (link && link.href.includes('supabase.com')) {
        const path = new URL(link.href).pathname;
        const parts = path.split('/').filter(Boolean);
        if (parts.length > 2) sendEvent('feature_click', parts[2]);
      }
    });

    // Poll for proactive tips
    setInterval(checkTrigger, POLL_INTERVAL);
    // First check after 8s (let user settle first)
    setTimeout(checkTrigger, 8000);
  }

  // ── Init ───────────────────────────────────────────────────────────────────

  function init() {
    createWidget();
    attachListeners();
    startTracking();
    console.log('[Copilot] Widget initialized. Session:', SESSION_ID);
  }

  // Wait for DOM
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

})();
