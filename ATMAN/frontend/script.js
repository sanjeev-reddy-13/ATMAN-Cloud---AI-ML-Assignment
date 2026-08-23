// Atman Document Q&A — ChatGPT-Style Frontend
// Conversation-based UI with source attribution and PDF page numbers

const API_BASE = "";

const SAMPLE_QUESTIONS = [
  "What storage and user limits are included in the Standard plan?",
  "What is the Enterprise SLA response time for Sev-1 issues?",
  "How much PTO do full-time employees accrue?",
  "How do I authenticate against the API?",
  "What should happen after a suspected data breach?",
];

const els = {
  statusPill: document.getElementById("statusPill"),
  statusLabel: document.getElementById("statusLabel"),
  shelfList: document.getElementById("shelfList"),
  shelfTotals: document.getElementById("shelfTotals"),
  messagesContainer: document.getElementById("messagesContainer"),
  askForm: document.getElementById("askForm"),
  questionInput: document.getElementById("questionInput"),
  topkInput: document.getElementById("topkInput"),
  topkValue: document.getElementById("topkValue"),
  askButton: document.getElementById("askButton"),
  askButtonLabel: document.getElementById("askButtonLabel"),
  suggestionsGrid: document.getElementById("suggestionsGrid"),
  newChatBtn: document.getElementById("newChatBtn"),
};

let isAsking = false;

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

/* ============================================================
   Initialization & API
   ============================================================ */

async function loadHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    const data = await res.json();
    if (data.status === "ok") {
      els.statusPill.className = "status-indicator status-ok";
      els.statusLabel.textContent = `Index live · ${data.chunks_indexed} chunks`;
    } else {
      els.statusPill.className = "status-indicator status-error";
      els.statusLabel.textContent = "Index missing — run build_index.py";
    }
  } catch (err) {
    els.statusPill.className = "status-indicator status-error";
    els.statusLabel.textContent = "API unreachable";
  }
}

async function loadDocuments() {
  try {
    const res = await fetch(`${API_BASE}/api/documents`);
    if (!res.ok) throw new Error("failed");
    const data = await res.json();
    renderDocuments(data.documents, data.total_chunks);
  } catch (err) {
    els.shelfList.innerHTML = `<div class="doc-item skeleton">Error loading documents</div>`;
  }
}

function renderDocuments(documents, totalChunks) {
  if (!documents.length) {
    els.shelfList.innerHTML = `<div class="doc-item">No documents indexed yet</div>`;
    els.shelfTotals.textContent = "0 documents";
    return;
  }

  els.shelfList.innerHTML = documents
    .map((doc) => {
      const label = doc.document.replace(/\.pdf$/i, "");
      return `
        <div class="doc-item">
          <div class="doc-name">📄 ${escapeHtml(label)}</div>
          <div class="doc-meta">${doc.pages} pages · ${doc.chunks} chunks</div>
        </div>`;
    })
    .join("");

  els.shelfTotals.textContent = `${documents.length} documents · ${totalChunks} total chunks`;
}

function renderSuggestions() {
  els.suggestionsGrid.innerHTML = SAMPLE_QUESTIONS
    .map((q) => `
      <button type="button" class="suggestion-card" data-question="${escapeHtml(q)}">
        <p class="suggestion-title">${escapeHtml(q)}</p>
      </button>
    `)
    .join("");

  els.suggestionsGrid.querySelectorAll(".suggestion-card").forEach((card) => {
    card.addEventListener("click", () => {
      els.questionInput.value = card.dataset.question;
      els.askForm.requestSubmit();
    });
  });
}

/* ============================================================
   Message Rendering
   ============================================================ */

function showEmptyState() {
  els.messagesContainer.innerHTML = `
    <div class="empty-state">
      <div class="empty-icon">🔍</div>
      <h2>Ask me anything</h2>
      <p>I'll search through your documents and provide grounded answers with sources.</p>
      <div class="suggestions-grid" id="suggestionsGrid"></div>
    </div>
  `;
  els.suggestionsGrid = document.getElementById("suggestionsGrid");
  renderSuggestions();
}

function addUserMessage(question) {
  const messageDiv = document.createElement("div");
  messageDiv.className = "message user";
  messageDiv.innerHTML = `<div class="message-content">
    <p class="message-text">${escapeHtml(question)}</p>
  </div>`;
  els.messagesContainer.appendChild(messageDiv);
  scrollToBottom();
}

function addLoadingMessage() {
  const messageDiv = document.createElement("div");
  messageDiv.className = "message assistant loading";
  messageDiv.id = "loading-message";
  messageDiv.innerHTML = `<div class="message-content">
    <div class="typing-indicator">
      <div class="typing-dot"></div>
      <div class="typing-dot"></div>
      <div class="typing-dot"></div>
    </div>
  </div>`;
  els.messagesContainer.appendChild(messageDiv);
  scrollToBottom();
}

function removeLoadingMessage() {
  const loader = document.getElementById("loading-message");
  if (loader) loader.remove();
}

function addAssistantMessage(result) {
  removeLoadingMessage();

  const messageDiv = document.createElement("div");
  messageDiv.className = "message assistant";

  const badge = result.is_answerable
    ? (result.answer_mode === "extractive-fallback" ? "Extractive" : "Grounded")
    : "Unanswerable";

  const badgeClass = result.is_answerable ? "grounded" : "unanswerable";

  let sourcesHtml = "";
  if (result.sources && result.sources.length > 0) {
    const sourcesSet = new Map();
    result.sources.forEach((src) => {
      const key = `${src.document}|${src.page}`;
      if (!sourcesSet.has(key)) {
        sourcesSet.set(key, src);
      }
    });

    const uniqueSources = Array.from(sourcesSet.values());
    sourcesHtml = `
      <div class="message-sources">
        <div class="sources-label">📄 Sources</div>
        <div class="sources-list">
          ${uniqueSources
            .map(
              (src) => `
            <span class="source-badge">
              <span class="source-icon">📎</span>
              <span class="source-text">${escapeHtml(src.document)}</span>
              <span class="source-location">p. ${src.page}</span>
            </span>
          `
            )
            .join("")}
        </div>
      </div>
    `;
  }

  messageDiv.innerHTML = `<div class="message-content">
    <span class="answer-badge ${badgeClass}">${badge}</span>
    <p class="message-text">${escapeHtml(result.answer)}</p>
    ${sourcesHtml}
  </div>`;

  els.messagesContainer.appendChild(messageDiv);
  scrollToBottom();
}

function addErrorMessage(message) {
  removeLoadingMessage();

  const messageDiv = document.createElement("div");
  messageDiv.className = "message assistant";
  messageDiv.innerHTML = `<div class="message-content">
    <span class="answer-badge unanswerable">Error</span>
    <p class="message-text">${escapeHtml(message)}</p>
  </div>`;

  els.messagesContainer.appendChild(messageDiv);
  scrollToBottom();
}

function scrollToBottom() {
  setTimeout(() => {
    els.messagesContainer.scrollTop = els.messagesContainer.scrollHeight;
  }, 0);
}

/* ============================================================
   Question Handling
   ============================================================ */

async function askQuestion(question) {
  if (isAsking || !question.trim()) return;
  isAsking = true;

  // Hide empty state if it's there
  const emptyState = els.messagesContainer.querySelector(".empty-state");
  if (emptyState) emptyState.remove();

  addUserMessage(question);
  addLoadingMessage();

  const topK = Number(els.topkInput.value);

  try {
    const res = await fetch(`${API_BASE}/api/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: topK }),
    });

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `Request failed (${res.status})`);
    }

    const result = await res.json();
    addAssistantMessage(result);
    els.questionInput.value = "";
  } catch (err) {
    addErrorMessage(err.message || "Couldn't reach the server. Ensure the API is running.");
  } finally {
    isAsking = false;
    setLoading(false);
  }
}

function setLoading(loading) {
  els.askButton.disabled = loading;
  els.askButtonLabel.textContent = loading ? "Sending…" : "Send";
}

/* ============================================================
   Event Listeners
   ============================================================ */

els.topkInput.addEventListener("input", () => {
  els.topkValue.textContent = els.topkInput.value;
});

els.askForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const question = els.questionInput.value.trim();
  if (question) {
    askQuestion(question);
  }
});

els.questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    els.askForm.requestSubmit();
  }
});

// Auto-resize textarea
els.questionInput.addEventListener("input", () => {
  els.questionInput.style.height = "auto";
  els.questionInput.style.height = Math.min(els.questionInput.scrollHeight, 200) + "px";
});

els.newChatBtn.addEventListener("click", () => {
  showEmptyState();
});

/* ============================================================
   Initialization
   ============================================================ */

showEmptyState();
loadHealth();
loadDocuments();
