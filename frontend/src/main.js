/**
 * main.js — Frontend application for the Multi-Agent Research Assistant.
 *
 * Architecture:
 *   - api.js:      HTTP + SSE communication with the FastAPI backend
 *   - pipeline.js: Agent pipeline sidebar card state management
 *   - chat.js:     Chat message rendering and scroll management
 *   - main.js:     Orchestrates everything, handles user input + events
 *
 * All modules are co-located here for simplicity (single-page app).
 */
import './style.css';

// ── Configuration ────────────────────────────────────────────────────────────
const API_BASE = 'http://localhost:8000';

// ── State ────────────────────────────────────────────────────────────────────
const state = {
  sessionId: null,
  turnCount: 0,
  isProcessing: false,      // True while agents are running
  isInterrupted: false,     // True when waiting for clarification
  pendingQuestion: null,     // Clarification question text
  ws: null,
  streamingMessageEl: null,
  streamingText: '',
};

const CONTEXT_WINDOW_SIZE = 8;

// ── DOM References ───────────────────────────────────────────────────────────
const dom = {
  sidebar: document.getElementById('sidebar'),
  btnToggleSidebar: document.getElementById('btn-toggle-sidebar'),
  btnNewSession: document.getElementById('btn-new-session'),
  sessionIdDisplay: document.getElementById('session-id-display'),
  turnCount: document.getElementById('turn-count'),
  connectionStatus: document.getElementById('connection-status'),
  chatContainer: document.getElementById('chat-container'),
  messages: document.getElementById('messages'),
  welcomeScreen: document.getElementById('welcome-screen'),
  chatForm: document.getElementById('chat-form'),
  chatInput: document.getElementById('chat-input'),
  btnSend: document.getElementById('btn-send'),
  charCurrent: document.getElementById('char-current'),
  contextIndicator: document.getElementById('context-indicator'),
};

// Agent card elements keyed by agent name
const agentCards = {
  clarity:   { card: document.getElementById('card-clarity'),   detail: document.getElementById('detail-clarity'),   status: document.querySelector('#card-clarity .card-status'), time: document.getElementById('time-clarity'), tokens: document.getElementById('tokens-clarity') },
  research:  { card: document.getElementById('card-research'),  detail: document.getElementById('detail-research'),  status: document.querySelector('#card-research .card-status'), time: document.getElementById('time-research'), tokens: document.getElementById('tokens-research') },
  validator: { card: document.getElementById('card-validator'), detail: document.getElementById('detail-validator'), status: document.querySelector('#card-validator .card-status'), time: document.getElementById('time-validator'), tokens: document.getElementById('tokens-validator') },
  synthesis: { card: document.getElementById('card-synthesis'), detail: document.getElementById('detail-synthesis'), status: document.querySelector('#card-synthesis .card-status'), time: document.getElementById('time-synthesis'), tokens: document.getElementById('tokens-synthesis') },
};

// Pipeline connectors (the lines between cards)
const connectors = document.querySelectorAll('.pipeline-connector');


// ══════════════════════════════════════════════════════════════════════════════
// API Layer
// ══════════════════════════════════════════════════════════════════════════════

/**
 * Create a new session on the backend. Returns the session_id.
 */
async function apiCreateSession() {
  const resp = await fetch(`${API_BASE}/api/session`, { method: 'POST' });
  if (!resp.ok) throw new Error(`Session creation failed: ${resp.status}`);
  const data = await resp.json();
  return data.session_id;
}

/**
 * Check backend health. Returns true if reachable.
 */
async function apiHealthCheck() {
  try {
    const resp = await fetch(`${API_BASE}/api/health`);
    return resp.ok;
  } catch {
    return false;
  }
}

/**
 * Send a message and consume the SSE stream.
 * Calls the provided handler for each parsed SSE event.
 *
 * @param {string} sessionId
 * @param {string} message
 * @param {function} onEvent - Called with (eventType, data) for each SSE event
 */
async function apiSendMessage(sessionId, message, onEvent) {
  const resp = await fetch(`${API_BASE}/api/message`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, message }),
  });

  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: 'Unknown error' }));
    throw new Error(err.detail || `Request failed: ${resp.status}`);
  }

  await consumeSSE(resp, onEvent);
}

/**
 * Resume after a clarification interrupt.
 */
async function apiResume(sessionId, clarification, onEvent) {
  const resp = await fetch(`${API_BASE}/api/resume`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, clarification }),
  });

  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: 'Unknown error' }));
    throw new Error(err.detail || `Resume failed: ${resp.status}`);
  }

  await consumeSSE(resp, onEvent);
}

/**
 * Parse an SSE stream from a fetch Response.
 * Splits on double-newline boundaries and extracts event type + JSON data.
 */
async function consumeSSE(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    // SSE events are separated by double newlines
    const parts = buffer.split('\n\n');
    // Keep the last incomplete chunk in the buffer
    buffer = parts.pop() || '';

    for (const part of parts) {
      if (!part.trim()) continue;

      let eventType = 'message';
      let dataStr = '';

      for (const line of part.split('\n')) {
        if (line.startsWith('event: ')) {
          eventType = line.slice(7).trim();
        } else if (line.startsWith('data: ')) {
          dataStr = line.slice(6);
        }
      }

      if (dataStr) {
        try {
          const data = JSON.parse(dataStr);
          onEvent(eventType, data);
        } catch {
          console.warn('Failed to parse SSE data:', dataStr);
        }
      }
    }
  }
}


// ══════════════════════════════════════════════════════════════════════════════
// Pipeline Card Management
// ══════════════════════════════════════════════════════════════════════════════

/**
 * Reset all agent cards to idle state.
 */
function resetPipeline() {
  for (const [, ag] of Object.entries(agentCards)) {
    ag.card.className = 'pipeline-card';
    ag.status.textContent = 'Idle';
    ag.detail.textContent = '';
    if (ag.time) ag.time.textContent = '0.0s';
    if (ag.tokens) ag.tokens.textContent = '0 tok';
  }
  connectors.forEach(c => c.classList.remove('active'));
}

/**
 * Set an agent card to "running" state with a status message.
 */
function setAgentRunning(agentName) {
  const ag = agentCards[agentName];
  if (!ag) return;

  ag.card.className = 'pipeline-card running';
  ag.status.textContent = 'Running...';
  if (ag.time) ag.time.textContent = '0.0s';
  if (ag.tokens) ag.tokens.textContent = '0 tok';

  // Activate connector leading to this card
  activateConnectorsUpTo(agentName);
}

/**
 * Set an agent card to "done" state with result details.
 */
function setAgentDone(agentName, result) {
  const ag = agentCards[agentName];
  if (!ag) return;

  ag.card.className = 'pipeline-card done';
  ag.status.textContent = 'Done';

  // Show result details in the tooltip (visible on hover)
  const detailText = formatAgentDetail(agentName, result);
  if (detailText) {
    ag.detail.textContent = detailText;
  }
}

function updateAgentMeta(agentName, tokenCount, elapsedMs) {
  const ag = agentCards[agentName];
  if (!ag) return;
  if (ag.tokens) ag.tokens.textContent = `${tokenCount} tok`;
  if (ag.time) ag.time.textContent = `${(elapsedMs / 1000).toFixed(1)}s`;
}

function updateContextIndicator() {
  if (!dom.contextIndicator) return;
  const messageCount = dom.messages.querySelectorAll('.message').length;
  const percent = Math.min(1, messageCount / CONTEXT_WINDOW_SIZE) * 100;
  const contextDot = dom.contextIndicator.querySelector('.context-dot');
  if (contextDot) {
    contextDot.style.setProperty('--context-fill', `${percent.toFixed(0)}%`);
  }
  const tooltip = dom.contextIndicator.querySelector('.context-tooltip');
  if (tooltip) {
    tooltip.textContent = `Context: ${messageCount}/${CONTEXT_WINDOW_SIZE} messages`;
  }
}

/**
 * Activate pipeline connectors up to the given agent.
 */
function activateConnectorsUpTo(agentName) {
  const order = ['clarity', 'research', 'validator', 'synthesis'];
  const idx = order.indexOf(agentName);
  connectors.forEach((c, i) => {
    if (i < idx) c.classList.add('active');
  });
}

/**
 * Format agent result details for the sidebar card.
 */
function formatAgentDetail(agentName, result) {
  if (!result) return '';

  switch (agentName) {
    case 'clarity':
      if (result.clarity_status === 'needs_clarification') {
        return `⚠ Needs clarification`;
      }
      return result.clarified_query
        ? `✓ "${result.clarified_query}"`
        : '✓ Query is clear';

    case 'research':
      return `Confidence: ${result.confidence_score}/10 · Sources: ${result.sources_count} · Attempt: ${result.research_attempts}`;

    case 'validator':
      if (result.validation_result === 'sufficient') {
        return '✓ Data sufficient';
      }
      const gaps = result.identified_gaps || [];
      return `✗ Insufficient · Gaps: ${gaps.length}`;

    case 'synthesis':
      return `✓ Response: ${result.response_length} chars`;

    default:
      return '';
  }
}


// ══════════════════════════════════════════════════════════════════════════════
// Chat Rendering
// ══════════════════════════════════════════════════════════════════════════════

/**
 * Remove the welcome screen (first message sent).
 */
function hideWelcome() {
  if (dom.welcomeScreen) {
    dom.welcomeScreen.remove();
  }
}

/**
 * Append a user message bubble to the chat.
 */
function addUserMessage(text) {
  hideWelcome();
  const el = document.createElement('div');
  el.className = 'message human';
  el.innerHTML = `
    <div class="message-avatar">U</div>
    <div class="message-body">
      <div class="message-role">You</div>
      <div class="message-content">${escapeHtml(text)}</div>
    </div>
  `;
  dom.messages.appendChild(el);
  scrollToBottom();
  updateContextIndicator();
}

/**
 * Append an AI response bubble. Renders basic markdown-like formatting.
 */
function addAIMessage(text) {
  const el = document.createElement('div');
  el.className = 'message ai';
  el.innerHTML = `
    <div class="message-avatar">◆</div>
    <div class="message-body">
      <div class="message-role">Assistant</div>
      <div class="message-content">${renderMarkdown(text)}</div>
    </div>
  `;
  dom.messages.appendChild(el);
  scrollToBottom();
  updateContextIndicator();
}

function startStreamingMessage() {
  if (state.streamingMessageEl) return;
  const el = document.createElement('div');
  el.className = 'message ai';
  el.innerHTML = `
    <div class="message-avatar">◆</div>
    <div class="message-body">
      <div class="message-role">Assistant</div>
      <div class="message-content"></div>
    </div>
  `;
  dom.messages.appendChild(el);
  state.streamingMessageEl = el;
  state.streamingText = '';
  scrollToBottom();
}

function appendStreamingToken(token) {
  startStreamingMessage();
  state.streamingText += token;
  const content = state.streamingMessageEl.querySelector('.message-content');
  if (content) {
    content.textContent = state.streamingText;
  }
  scrollToBottom();
}

function finalizeStreamingMessage(text) {
  if (!state.streamingMessageEl) {
    addAIMessage(text);
    return;
  }
  const content = state.streamingMessageEl.querySelector('.message-content');
  if (content) {
    content.innerHTML = renderMarkdown(text);
  }
  state.streamingMessageEl = null;
  state.streamingText = '';
  updateContextIndicator();
}

/**
 * Show the "agents are thinking" indicator.
 * Returns a reference so it can be removed later.
 */
function showThinking(text = 'Agents processing...') {
  const el = document.createElement('div');
  el.className = 'thinking-indicator';
  el.id = 'thinking-indicator';
  el.innerHTML = `
    <div class="thinking-dots"><span></span><span></span><span></span></div>
    <span class="thinking-text">${escapeHtml(text)}</span>
  `;
  dom.messages.appendChild(el);
  scrollToBottom();
  return el;
}

/**
 * Update the thinking indicator text (e.g., "Research Agent running...").
 */
function updateThinking(text) {
  const el = document.getElementById('thinking-indicator');
  if (el) {
    el.querySelector('.thinking-text').textContent = text;
  }
}

/**
 * Remove the thinking indicator.
 */
function removeThinking() {
  const el = document.getElementById('thinking-indicator');
  if (el) el.remove();
}

/**
 * Show a clarification banner asking the user a question.
 */
function showClarificationBanner(question) {
  const el = document.createElement('div');
  el.className = 'clarification-banner';
  el.id = 'clarification-banner';
  el.innerHTML = `
    <div class="banner-label">Clarification Needed</div>
    <div class="banner-text">${escapeHtml(question)}</div>
  `;
  dom.messages.appendChild(el);
  scrollToBottom();
}

/**
 * Remove the clarification banner.
 */
function removeClarificationBanner() {
  const el = document.getElementById('clarification-banner');
  if (el) el.remove();
}

/**
 * Show an error message in the chat.
 */
function addErrorMessage(text) {
  removeThinking();
  if (state.streamingMessageEl) {
    state.streamingMessageEl.remove();
    state.streamingMessageEl = null;
    state.streamingText = '';
  }
  const el = document.createElement('div');
  el.className = 'message ai';
  el.innerHTML = `
    <div class="message-avatar" style="background: var(--status-error);">!</div>
    <div class="message-body">
      <div class="message-role" style="color: var(--status-error);">Error</div>
      <div class="message-content" style="color: var(--text-secondary);">${escapeHtml(text)}</div>
    </div>
  `;
  dom.messages.appendChild(el);
  scrollToBottom();
}

function scrollToBottom() {
  requestAnimationFrame(() => {
    dom.chatContainer.scrollTop = dom.chatContainer.scrollHeight;
  });
}

// ── Markdown-lite renderer ───────────────────────────────────────────────────
// Handles ##, ###, -, **, and URLs. Not a full parser — just enough for the
// Synthesis Agent's structured output format.

function renderMarkdown(text) {
  if (!text) return '';

  return text
    .split('\n')
    .map(line => {
      // Headers
      if (line.startsWith('### ')) return `<h3>${escapeHtml(line.slice(4))}</h3>`;
      if (line.startsWith('## '))  return `<h2>${escapeHtml(line.slice(3))}</h2>`;

      // List items
      if (line.startsWith('- ')) return `<li>${inlineFormat(line.slice(2))}</li>`;

      // Empty line → paragraph break
      if (!line.trim()) return '<br>';

      // Regular paragraph
      return `<p>${inlineFormat(line)}</p>`;
    })
    .join('\n');
}

function inlineFormat(text) {
  let out = escapeHtml(text);
  // Bold: **text**
  out = out.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  // URLs: turn raw URLs into clickable links
  out = out.replace(/(https?:\/\/[^\s<]+)/g, '<a href="$1" target="_blank" rel="noopener">$1</a>');
  return out;
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}


// ══════════════════════════════════════════════════════════════════════════════
// Session Management
// ══════════════════════════════════════════════════════════════════════════════

async function createNewSession() {
  try {
    state.sessionId = await apiCreateSession();
    state.turnCount = 0;
    state.isProcessing = false;
    state.isInterrupted = false;
    state.pendingQuestion = null;
    state.streamingMessageEl = null;
    state.streamingText = '';

    dom.sessionIdDisplay.textContent = state.sessionId.slice(0, 8) + '...';
    dom.turnCount.textContent = '0';

    // Clear chat and show welcome
    dom.messages.innerHTML = `
      <div class="welcome-screen" id="welcome-screen">
        <div class="welcome-icon">◆</div>
        <h2>Multi-Agent Research Assistant</h2>
        <p>Ask about any company — financials, leadership, recent news, competitors.</p>
        <p class="welcome-sub">Powered by 4 specialized AI agents collaborating in real-time.</p>
        <div class="example-queries">
          <button class="example-btn" data-query="Tell me about Tesla's Q4 2024 earnings">Tesla Q4 2024 earnings</button>
          <button class="example-btn" data-query="What is NVIDIA's current market position in AI chips?">NVIDIA AI chip market</button>
          <button class="example-btn" data-query="Recent news about Apple Inc">Apple Inc recent news</button>
        </div>
      </div>
    `;

    // Re-bind example buttons
    bindExampleButtons();

    resetPipeline();
    setConnectionStatus(true);
    updateInputState();
    updateContextIndicator();

    connectWebSocket(state.sessionId);
    
    // Wait a bit for WebSocket to connect
    await new Promise(resolve => setTimeout(resolve, 200));

    console.log('Session created:', state.sessionId);
  } catch (err) {
    console.error('Failed to create session:', err);
    setConnectionStatus(false);
    addErrorMessage('Could not connect to the backend. Is the server running on port 8000?');
  }
}


// ══════════════════════════════════════════════════════════════════════════════
// WebSocket token streaming
// ══════════════════════════════════════════════════════════════════════════════

function connectWebSocket(sessionId) {
  if (state.ws) {
    state.ws.close();
    state.ws = null;
  }

  const wsUrl = `ws://localhost:8000/ws/${sessionId}`;
  const ws = new WebSocket(wsUrl);
  state.ws = ws;

  ws.onopen = () => {
    console.log('WebSocket connected for session:', sessionId);
  };

  ws.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      handleWSEvent(data);
    } catch (err) {
      console.warn('WS parse failed:', err);
    }
  };

  ws.onerror = (err) => {
    console.warn('WebSocket error:', err);
  };

  ws.onclose = () => {
    console.log('WebSocket closed');
    if (state.ws === ws) state.ws = null;
  };
}

function handleWSEvent(data) {
  switch (data.type) {
    case 'agent_start':
      setAgentRunning(data.agent);
      updateAgentMeta(data.agent, 0, 0);
      break;
    case 'token':
      updateAgentMeta(data.agent, data.token_count || 0, data.elapsed_ms || 0);
      if (data.agent === 'synthesis' && data.token) {
        appendStreamingToken(data.token);
      }
      break;
    case 'agent_end':
      updateAgentMeta(data.agent, data.token_count || 0, data.elapsed_ms || 0);
      break;
    default:
      break;
  }
}


// ══════════════════════════════════════════════════════════════════════════════
// SSE Event Handler — processes events from the streaming API
// ══════════════════════════════════════════════════════════════════════════════

/**
 * Central handler for all SSE events from the backend.
 * Maps event types to UI updates.
 */
function handleSSEEvent(eventType, data) {
  switch (eventType) {
    case 'agent_start':
      setAgentRunning(data.agent);
      updateThinking(`${formatAgentName(data.agent)} running...`);
      break;

    case 'agent_end':
      setAgentDone(data.agent, data.result);
      break;

    case 'interrupt':
      // Clarity agent needs user clarification
      removeThinking();
      state.isInterrupted = true;
      state.pendingQuestion = data.question;
      showClarificationBanner(data.question);
      dom.chatInput.placeholder = 'Type your clarification...';
      updateInputState();
      break;

    case 'final':
      removeThinking();
      if (data.response) {
        finalizeStreamingMessage(data.response);
      }
      break;

    case 'error':
      removeThinking();
      addErrorMessage(data.message || 'An unexpected error occurred.');
      break;

    case 'done':
      // Stream complete
      if (!state.isInterrupted) {
        state.isProcessing = false;
        dom.chatInput.placeholder = 'Ask about a company...';
        updateInputState();
      }
      break;

    default:
      console.warn('Unknown SSE event:', eventType, data);
  }
}


// ══════════════════════════════════════════════════════════════════════════════
// User Input Handling
// ══════════════════════════════════════════════════════════════════════════════

async function handleSubmit(text) {
  if (!text.trim() || !state.sessionId) return;

  // If we're in interrupt mode, this input is a clarification answer
  if (state.isInterrupted) {
    await handleClarification(text);
    return;
  }

  // Normal message flow
  state.isProcessing = true;
  state.turnCount++;
  dom.turnCount.textContent = String(state.turnCount);
  updateInputState();

  addUserMessage(text);
  resetPipeline();
  showThinking('Starting agent pipeline...');

  try {
    await apiSendMessage(state.sessionId, text, handleSSEEvent);
  } catch (err) {
    removeThinking();
    addErrorMessage(err.message);
    state.isProcessing = false;
    updateInputState();
  }
}

async function handleClarification(text) {
  state.isInterrupted = false;
  state.isProcessing = true;
  state.pendingQuestion = null;
  updateInputState();

  removeClarificationBanner();
  addUserMessage(text);
  showThinking('Resuming after clarification...');

  try {
    await apiResume(state.sessionId, text, handleSSEEvent);
  } catch (err) {
    removeThinking();
    addErrorMessage(err.message);
    state.isProcessing = false;
    updateInputState();
  }
}


// ══════════════════════════════════════════════════════════════════════════════
// UI Helpers
// ══════════════════════════════════════════════════════════════════════════════

function formatAgentName(name) {
  const names = {
    clarity: 'Clarity Agent',
    research: 'Research Agent',
    validator: 'Validator Agent',
    synthesis: 'Synthesis Agent',
  };
  return names[name] || name;
}

function setConnectionStatus(connected) {
  const el = dom.connectionStatus;
  el.className = connected ? 'connection-status connected' : 'connection-status';
  el.querySelector('.status-text').textContent = connected ? 'Connected' : 'Disconnected';
}

/**
 * Enable/disable the send button and input based on current state.
 */
function updateInputState() {
  const hasText = dom.chatInput.value.trim().length > 0;
  const canSend = hasText && state.sessionId && !state.isProcessing;
  // During interrupt, allow input for clarification
  const canSendClarification = hasText && state.isInterrupted;

  dom.btnSend.disabled = !(canSend || canSendClarification);
  dom.chatInput.disabled = state.isProcessing && !state.isInterrupted;
}

/**
 * Auto-resize textarea to fit content (up to max-height in CSS).
 */
function autoResizeInput() {
  dom.chatInput.style.height = 'auto';
  dom.chatInput.style.height = Math.min(dom.chatInput.scrollHeight, 120) + 'px';
}

function bindExampleButtons() {
  document.querySelectorAll('.example-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const query = btn.dataset.query;
      if (query) {
        dom.chatInput.value = query;
        dom.charCurrent.textContent = String(query.length);
        updateInputState();
        autoResizeInput();
        // Auto-submit
        handleSubmit(query);
        dom.chatInput.value = '';
        dom.charCurrent.textContent = '0';
        autoResizeInput();
      }
    });
  });
}


// ══════════════════════════════════════════════════════════════════════════════
// Event Listeners
// ══════════════════════════════════════════════════════════════════════════════

// Form submit
dom.chatForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const text = dom.chatInput.value.trim();
  if (!text) return;

  handleSubmit(text);
  dom.chatInput.value = '';
  dom.charCurrent.textContent = '0';
  autoResizeInput();
  updateInputState();
});

// Input changes
dom.chatInput.addEventListener('input', () => {
  dom.charCurrent.textContent = String(dom.chatInput.value.length);
  autoResizeInput();
  updateInputState();
});

// Enter to send (Shift+Enter for newline)
dom.chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    dom.chatForm.dispatchEvent(new Event('submit'));
  }
});

// Sidebar toggle
dom.btnToggleSidebar.addEventListener('click', () => {
  dom.sidebar.classList.toggle('collapsed');
});

// New session
dom.btnNewSession.addEventListener('click', createNewSession);

// Example query buttons (initial binding)
bindExampleButtons();


// ══════════════════════════════════════════════════════════════════════════════
// Initialization
// ══════════════════════════════════════════════════════════════════════════════

async function init() {
  // Check backend connectivity, then create session
  const healthy = await apiHealthCheck();
  if (healthy) {
    await createNewSession();
  } else {
    setConnectionStatus(false);
    // Retry every 3 seconds
    const retryInterval = setInterval(async () => {
      const ok = await apiHealthCheck();
      if (ok) {
        clearInterval(retryInterval);
        await createNewSession();
      }
    }, 3000);
  }
}

init();
