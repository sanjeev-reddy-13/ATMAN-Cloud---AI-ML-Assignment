# RAG Document Q&A System — Archive

End-to-end Retrieval-Augmented Generation project for the Atman Cloud Consultancy AI/ML take-home
assignment. It reads the 7 provided PDFs, chunks and embeds them, stores the vectors in FAISS,
retrieves the best-matching chunks for a question, and asks an LLM to write a grounded answer
with source citations — then serves that pipeline through a custom web frontend ("Archive") as
well as a FastAPI JSON API and a CLI.

<img width="1909" height="862" alt="image" src="https://github.com/user-attachments/assets/846a7bb0-3d86-45c8-a9b4-698863ad7ff9" />

## Architecture Overview

### High-Level System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          ATMAN RAG SYSTEM OVERVIEW                              │
└─────────────────────────────────────────────────────────────────────────────────┘

                               USER INTERFACES
                                     │
          ┌──────────────────────────┼──────────────────────────┐
          │                          │                          │
    ┌─────▼──────┐         ┌─────────▼────────┐                 
    │  Web UI    │         │   CLI (ask.py)   │                 
    │ (frontend) │         │                  │                 
    └─────┬──────┘         └─────────┬────────┘                 
          │                          │                         
          └──────────────────────────┼─────────────────────────┘
                                     │
                          ┌──────────▼───────────┐
                          │  FastAPI Backend     │
                          │  (api.py)            │
                          │  Endpoints: /api/ask │
                          │  /api/documents,     │
                          │  /api/health         │
                          └──────────┬───────────┘
                                     │
                    ┌────────────────┴────────────────┐
                    │                                 │
          ┌─────────▼──────────┐           ┌─────────▼──────────┐
          │  RAG Orchestration │           │  Evaluation Engine │
          │  (src/rag.py)      │           │  (eval_rag.py)     │
          └─────────┬──────────┘           └────────────────────┘
                    │
        ┌───────────┼───────────┐
        │           │           │
   ┌────▼──┐  ┌─────▼──┐  ┌────▼──────┐
   │Retrieve│  │ Answer │  │ Grounding │
   │ Chunks │  │Generate │  │ Gate      │
   └────┬──┘  └─────┬──┘  └────┬──────┘
        │          │           │
        └──────────┼───────────┘
                   │
              ┌────▼────────────────────────────┐
              │  Response with Sources & Citations
              │  (PDF name + page numbers)
              └───────────────────────────────────┘

                          VECTOR STORE LAYER
                                 │
        ┌────────────────────────┴────────────────────────┐
        │                                                 │
   ┌────▼──────────┐                          ┌──────────▼────┐
   │ FAISS Index   │                          │ Metadata JSON │
   │ (vectors)     │                          │ (page, doc)   │
   └────┬──────────┘                          └───────────────┘
        │
        └─ (loaded from data/vector_store/)

                           BUILD PIPELINE (Pre-compute)
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        │                            │                            │
   ┌────▼──────────┐        ┌────────▼────────┐        ┌─────────▼────┐
   │ Extract Text  │        │  Chunk & Embed  │        │ Store Vectors│
   │ (pdf_loader)  │───────▶│ (chunking +     │───────▶│ (vector_store)
   │               │        │  embeddings)    │        │               │
   │ Input: PDFs   │        │                 │        │ Output: FAISS │
   └───────────────┘        └─────────────────┘        │ + Metadata    │
        ▲                                               └───────────────┘
        │
    data/source_pdfs/
```

### Query Processing Flow (Runtime)

```
User Question
      │
      ▼
┌─────────────────────────────────────────┐
│ 1. RETRIEVAL (src/retriever.py)         │
│    • Encode question with embeddings    │
│    • Semantic search: FAISS cosine      │
│    • Keyword search: TF-IDF scores      │
│    • Hybrid blend + rerank by overlap   │
└─────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────┐
│ 2. GROUNDING GATE (src/rag.py)          │
│    Check: top_score > MIN_RELEVANCE?    │
│    NO  → "Not found in docs"            │
│    YES → Continue to answer generation  │
└─────────────────────────────────────────┘
      │
      ▼ (if passed gate)
┌─────────────────────────────────────────┐
│ 3. ANSWER GENERATION (src/answering.py) │
│                                         │
│    Option A (NVIDIA key set):           │
│    → LLM generates grounded answer      │
│    → Cite [1], [2], etc.               │
│                                         │
│    Option B (fallback):                 │
│    → Extract key sentences              │
│    → Return with citations              │
└─────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────┐
│ 4. RESPONSE ASSEMBLY                    │
│    • Answer text                        │
│    • Is_answerable: true/false          │
│    • Answer_mode: "nvidia" / "extract"  │
│    • Sources: [{doc, page, text, ...}] │
└─────────────────────────────────────────┘
      │
      ▼
   User Interface
```

## Pipeline

```text
PDFs (data/source_pdfs/)
  -> extract text page by page, cleaned                        (src/pdf_loader.py)
  -> split into overlapping sentence-aware chunks               (src/chunking.py)
  -> embed each chunk (SentenceTransformers, hashing fallback)  (src/embeddings.py)
  -> store vectors + metadata in a local FAISS index            (src/vector_store.py)
  -> hybrid semantic + keyword retrieval, reranked              (src/retriever.py)
  -> LLM (NVIDIA API) writes an answer grounded only in context,
     with an extractive fallback if no LLM key is configured    (src/answering.py)
  -> orchestration + "not answerable" gating                    (src/rag.py)
  -> exposed via FastAPI (api.py) and a static frontend (frontend/),
     plus a CLI (ask.py)
```

## Project Structure & Components

### 📁 Directory Organization

```
ATMAN/
├── api.py                      # FastAPI backend server
├── ask.py                      # CLI interface
├── build_index.py              # Vector store builder (run once)
├── generate_sample_log.py      # Sample Q&A generator
├── eval_rag.py                 # Evaluation harness
├── requirements.txt            # Python dependencies
├── .env.example                # Config template
├── .gitignore                  # Git ignore rules
├── README.md                   # This file
│
├── src/                        # Core pipeline modules
│   ├── __init__.py
│   ├── config.py               # Config loader & constants
│   ├── pdf_loader.py           # PDF text extraction
│   ├── chunking.py             # Text chunking (sentence-aware)
│   ├── embeddings.py           # Embedding encoder (with fallback)
│   ├── vector_store.py         # FAISS index management
│   ├── retriever.py            # Hybrid search & ranking
│   ├── answering.py            # LLM answer generation
│   └── rag.py                  # Pipeline orchestration
│
├── frontend/                   # Web UI (ChatGPT-style)
│   ├── index.html              # Main page structure
│   ├── styles.css              # Styling
│   └── script.js               # Frontend logic & API calls
│
├── data/
│   ├── source_pdfs/            # 7 input PDFs
│   │   ├── API_Reference.pdf
│   │   ├── Employee_Handbook.pdf
│   │   ├── Onboarding_Guide.pdf
│   │   ├── Pricing_and_SLA.pdf
│   │   ├── Security_Policy.pdf
│   │   ├── FAQ.pdf
│   │   └── Terms_of_Service.pdf
│   │
│   └── vector_store/           # Generated (do not edit)
│       ├── index.faiss         # FAISS index (binary)
│       ├── metadata.json       # Chunk metadata (doc, page, text)
│       └── store_config.json   # Build configuration
│
├── tests/                      # Test suite
│   ├── test_chunking.py        # Chunking logic tests
│   ├── test_nvidia_prompt.py   # Prompt construction tests
│   ├── test_rag_contract.py    # RAG output contract tests
│   └── test_retrieval_quality.py # Retrieval evaluation
│
└── sample_qa_log.md            # Generated Q&A sample (deliverable)
```

### 🔧 Core Modules Reference

| Module | Purpose | Key Functions | Input | Output |
|--------|---------|---------------|-------|--------|
| **pdf_loader.py** | Extract text from PDFs | `load_pdf_text()` | PDF file path | List of (text, page_num, doc_name) tuples |
| **chunking.py** | Split text into chunks | `chunk_text()` | Raw text string | List of chunks with metadata |
| **embeddings.py** | Generate vector embeddings | `Embedder.encode()` | Text strings | 384-dimensional vectors (or fallback) |
| **vector_store.py** | Manage FAISS index | `build_index()`, `load_store()` | Chunks + embeddings | FAISS IndexFlatIP + metadata.json |
| **retriever.py** | Search & rank chunks | `Retriever.search()` | Question + top_k | List of Source objects (doc, page, score, text) |
| **answering.py** | Generate final answer | `generate_answer()` | Question + chunks | Answer text + answer_mode ("nvidia"/"extractive") |
| **rag.py** | Orchestrate pipeline | `answer_question()` | Question + top_k | RagResult (answer, sources, is_answerable, mode) |
| **api.py** | REST API server | `/api/ask`, `/api/documents`, `/api/health` | HTTP requests | JSON responses |


### 🎯 Advanced Features & Implementation

#### 1. **Hybrid Search** ✨ (src/retriever.py)
Combines multiple ranking signals for superior retrieval:
- **Semantic Component** (FAISS): Cosine similarity in embedding space for semantic understanding
- **Keyword Component** (TF-IDF): Exact term matching for precise entity retrieval
- **Reranking with Overlap Bonus**: Boosts chunks where query terms appear

```python
# Configuration in .env
HYBRID_SEMANTIC_WEIGHT=0.7      # Semantic search importance
HYBRID_KEYWORD_WEIGHT=0.3       # Keyword search importance
RERANK_OVERLAP_WEIGHT=0.2       # Term overlap bonus

# Final Score Calculation
final_score = (
    semantic_score * HYBRID_SEMANTIC_WEIGHT +
    keyword_score * HYBRID_KEYWORD_WEIGHT +
    overlap_score * RERANK_OVERLAP_WEIGHT
)
```

**Why This Matters:**
- Semantic search alone misses exact strings (API endpoint names, plan names, policy terms)
- Keyword search alone ignores meaning and context
- Hybrid approach captures both understanding and precision

#### 2. **Grounding Gate** 🚫 (src/rag.py)
Prevents hallucination by checking retrieval confidence before generation:
```python
if top_retrieval_score < MIN_RELEVANCE_SCORE:
    return "This information is not found in the documents"
    # Skips LLM entirely—no opportunity for fabrication
else:
    return generate_answer(question, chunks)
```

**Prevents:**
- Confident-sounding but false answers
- Hallucinated citations
- Out-of-scope answers dressed up as facts

#### 3. **Graceful Degradation** ⚡ (src/answering.py)
Works completely offline with automatic fallback:
- **Option A** (NVIDIA_API_KEY set): LLM generates fluent, natural answers
- **Option B** (fallback): Extracts key sentences from chunks verbatim

Both modes:
- Return valid citations
- Refuse out-of-scope questions
- Show answer confidence level

#### 4. **Source Attribution** 📎 (Complete Pipeline)
Every source carries full provenance:
- **Document name** (PDF filename, e.g., "Pricing_and_SLA.pdf")
- **Page number** (exact location, e.g., "p. 3")
- **Chunk ID** (internal reference)
- **Relevance score** (0.0-1.0 confidence)
- **Exact text** (for verification)

Propagates through:
- `src/retriever.py` → Search results
- `src/rag.py` → Pipeline output
- `api.py` → JSON API response
- `frontend/` → User display with PDF name + page

#### 5. **Conversation History** 💬 (frontend/script.js)
Client-side session management:
- Messages stored in DOM (`#messagesContainer`)
- "New Chat" button clears conversation
- Per-session only (no server persistence)
- Suitable for single-session Q&A workflow

#### 6. **Evaluation Metrics** 📊 (eval_rag.py)
Automated quality assessment on labeled test set:

```python
EVAL_CASES = [
    # Answerable questions (should find correct document)
    {"question": "How much PTO...", "document": "Employee_Handbook.pdf", "answerable": True},
    {"question": "What is the Enterprise SLA...", "document": "Pricing_and_SLA.pdf", "answerable": True},
    
    # Unanswerable questions (should reject)
    {"question": "What is the capital of Brazil?", "document": None, "answerable": False},
    {"question": "Who won the 2026 FIFA World Cup?", "document": None, "answerable": False},
]
```

Tests:
- ✓ Top retrieved chunk from expected document
- ✓ Correct answerability classification
- ✓ No false confidence on out-of-scope questions

#### 7. **Multiple Interfaces** 🔌 (Production Ready)
**Web UI** (`frontend/`):
- ChatGPT-style conversation
- Real-time status indicator
- Document shelf sidebar
- Adjustable retrieval depth
- Source badges with PDF names & page numbers

**API** (`api.py`):
- RESTful JSON endpoints
- Auto-generated Swagger docs
- Production-ready FastAPI

**CLI** (`ask.py`):
- Command-line interface
- Programmatic access

#### 8. **Offline Fallback Chain** 🔗
**Embeddings:**
- Primary: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, 66M params)
- Fallback: `scikit-learn HashingVectorizer` (local, no network needed)

**LLM:**
- Primary: NVIDIA API (Deepseek-v4-flash)
- Fallback: Extractive mode (pull sentences from chunks)

**Result:** Complete functionality even without internet or API keys

## What's in this repo

| Path | Purpose |
|---|---|
| `api.py` | **FastAPI backend.** `/api/ask`, `/api/documents`, `/api/health`. Serves `frontend/` at `/`. |
| `frontend/` | **Custom web UI** ("Archive") — plain HTML/CSS/JS, no build step, talks to the API. |
| `ask.py` | Command-line question answering. |
| `build_index.py` | Reads PDFs, chunks, embeds, and writes the FAISS index + metadata. |
| `generate_sample_log.py` | Produces `sample_qa_log.md` (10+ Q&A incl. 2 unanswerable). |
| `eval_rag.py` | Small retrieval-quality / answerability evaluation harness. |
| `src/` | Pipeline modules: `pdf_loader`, `chunking`, `embeddings`, `vector_store`, `retriever`, `answering`, `rag`, `config`. |
| `data/source_pdfs/` | The 7 provided assignment PDFs. |
| `data/vector_store/` | Saved FAISS index + chunk metadata (generated, not hand-edited). |
| `tests/` | Unit tests for chunking, prompt construction, retrieval quality, and the RAG contract. |
| `sample_qa_log.md` | Generated sample Q&A log (deliverable). |

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # Windows: copy .env.example .env
```

Open `.env` and set your NVIDIA key (optional — see "Running without an API key" below):

```text
NVIDIA_API_KEY=your_key_here
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=deepseek-ai/deepseek-v4-flash-0731
NVIDIA_MAX_TOKENS=16384
MIN_RELEVANCE_SCORE=0.30
```

Build the vector store (run once, or whenever `data/source_pdfs/` changes):

```bash
python build_index.py
```

## Run the app (recommended: FastAPI + Archive frontend)

```bash
uvicorn api:app --reload --port 8000
```

Open **http://127.0.0.1:8000** — that's the full "Archive" UI: ask a question, adjust how many
chunks are retrieved, click a sample prompt, expand any evidence card to see the exact chunk text,
click an inline `[1]` citation to jump to its evidence card, and browse session history.

The same backend is a plain JSON API if you want to call it from anything else:

```bash
curl -s -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the Enterprise SLA response time for Sev-1 issues?", "top_k": 4}'

curl -s http://127.0.0.1:8000/api/documents
curl -s http://127.0.0.1:8000/api/health
```

Interactive API docs (auto-generated by FastAPI) are at **http://127.0.0.1:8000/docs**.

## Alternative ways to run it

Command line:

```bash
python ask.py "How much PTO do full-time employees accrue?"
```

Generate the sample Q&A log:

```bash
python generate_sample_log.py
```

Run the retrieval/answerability evaluation:

```bash
python eval_rag.py
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

## Running without an API key

If `NVIDIA_API_KEY` is empty, `src/answering.py` automatically falls back to an **extractive**
answer mode: it selects the sentences from the retrieved chunks that best overlap the question's
key terms and returns those verbatim with citations, instead of calling an LLM. The API/UI still
work end-to-end, still cite sources, and still refuse to answer out-of-scope questions — the only
difference is answer wording is extracted rather than generated. This is called out in the UI as
`Grounded · extractive` vs `Grounded · LLM`.

## Design decisions

**Chunking** — sentence-aware chunks of ~900 characters with 150 characters of overlap
(`CHUNK_SIZE` / `CHUNK_OVERLAP` in `.env`). Splitting on sentence boundaries (not fixed character
windows) keeps chunks readable; the overlap prevents facts from being lost right at a chunk
boundary, which matters for tables and numbered steps.

**Embeddings** — `sentence-transformers/all-MiniLM-L6-v2` (384-dim) by default. If the model
can't be loaded (no network / not cached), the app falls back to a local scikit-learn
`HashingVectorizer` so the whole pipeline still runs offline. The active backend is recorded in
`data/vector_store/store_config.json` and shown live in the UI's status pill.

**Vector store** — FAISS (`IndexFlatIP`, cosine-equivalent via normalized vectors). Simple, fast,
and entirely local — appropriate for a document set of this size; no external vector DB service
needed.

**Retrieval** — hybrid search: FAISS semantic similarity (`HYBRID_SEMANTIC_WEIGHT`) blended with
TF-IDF keyword similarity (`HYBRID_KEYWORD_WEIGHT`), then reranked with a query-term-overlap bonus
(`RERANK_OVERLAP_WEIGHT`). The keyword component matters for exact strings like API endpoint
names, plan names, and policy terms that pure semantic search can under-rank.

**Generation** — the LLM (NVIDIA's OpenAI-compatible API, `deepseek-ai/deepseek-v4-flash-0731` by
default, configurable) receives only the user's question and the retrieved chunks, with an
instruction to answer solely from that context and cite `[1]`, `[2]`, etc. No outside knowledge is
injected into the prompt.

**Grounding / unanswerable questions** — before generation even runs, `src/rag.py` checks the top
retrieval score against `MIN_RELEVANCE_SCORE`. Below that threshold, the system returns a fixed
"not found in the documents" response and skips generation entirely, so a low-confidence retrieval
can never be dressed up into a confident hallucination.

**Source attribution** — every returned source carries `document`, `page`, `chunk_id`, `score`,
and the chunk `text`, all the way from the FAISS index through the API response to the "Evidence
ledger" cards in the UI, so any claim can be checked against the exact page it came from.

**Frontend** — a small, dependency-free HTML/CSS/JS app (no framework/build step) served by
FastAPI as static files, calling the JSON API with `fetch`. Purpose-built UI with citation chips,
an evidence ledger with per-source relevance bars, a live index-health pill, and a document shelf.

**Conversation history** — kept client-side (in the browser tab) for the
current session; no server-side persistence, since the assignment scope is single-session Q&A.

**Evaluation** — `eval_rag.py` checks, on a small labeled set, whether the top retrieved chunk
comes from the expected document and whether answerable/unanswerable questions are classified
correctly.

## Requirements checklist (Section 3 of the assignment)

| # | Requirement | Where it's met |
|---|---|---|
| 1 | Extract text from all provided PDFs, handling tables/multi-column reasonably | `src/pdf_loader.py` (page-by-page extraction + cleanup); tested against all 7 PDFs including `Pricing_and_SLA.pdf`'s tables and `Onboarding_Guide.pdf`'s cross-references |
| 2 | Sensible chunking strategy, explained | `src/chunking.py`; rationale above and in `.env.example` (`CHUNK_SIZE=900`, `CHUNK_OVERLAP=150`) |
| 3 | Generate embeddings per chunk | `src/embeddings.py` (`sentence-transformers/all-MiniLM-L6-v2`, with offline fallback) |
| 4 | Store embeddings in a vector DB | `src/vector_store.py` (FAISS `IndexFlatIP`) |
| 5 | Semantic search for relevant chunks | `src/retriever.py` (`Retriever.search`, hybrid + reranked) |
| 6 | LLM generates a grounded final answer | `src/answering.py` (`generate_answer`, NVIDIA API + extractive fallback) |
| 7 | Return source document, page, and chunk for every answer | `src/retriever.Source`, propagated through `src/rag.py` → API `sources[]` → UI evidence ledger |
| 8 | API or web UI a reviewer can use | `api.py` + `frontend/` (FastAPI + custom web UI) with clean JSON API |
| 9 | Gracefully handle unanswerable questions, no fabrication | `Retriever.is_answerable` + `MIN_RELEVANCE_SCORE` gate in `src/rag.py`, before generation is even attempted |
| 10 | README with architecture, setup, design decisions | This file |

## Deliverables (Section 6)

- **Source code** — this repository.
- **README.md** — this file (architecture, setup/run in under 10 minutes, design decisions, trade-offs).
- **Demo** — runnable with one command: `uvicorn api:app --reload --port 8000`, then open http://127.0.0.1:8000 in the browser.
- **Sample Q&A log** — `sample_qa_log.md`, 12 questions including 2 intentionally out-of-scope ones (regenerate with `python generate_sample_log.py`).

## Trade-offs & limitations

- PDF table extraction relies on `pypdf`'s default text extraction rather than a dedicated
  table-structure model; tables generally come through as readable text but row/column structure
  isn't explicitly preserved.
- The extractive fallback (no NVIDIA key) produces correct, cited sentences, but noticeably less
  fluent prose than the LLM path — it's a deliberate "still functional, still grounded" degrade,
  not a second first-class answer mode.
- FAISS `IndexFlatIP` does an exact, brute-force search. That's fine at this document count; a
  much larger corpus would want an approximate index (HNSW/IVF) and probably a managed vector DB.
- No re-ranking model (e.g. a cross-encoder) is used — the current rerank is a lightweight
  weighted blend of semantic score, keyword score, and term overlap. A cross-encoder reranker
  would likely improve precision on ambiguous questions.
- Conversation history is per-session and client-side only; there's no persistence across restarts
  and no multi-turn follow-up resolution (each question is answered independently).
- With more time: add a cross-encoder reranker, persist history/eval results, add streaming token
  output in the UI, and add table-aware PDF parsing (e.g. `pdfplumber` or `camelot`) for the
  SLA/pricing tables specifically.

## A note on AI assistance

Portions of this project (including the FastAPI backend and the frontend UI) were built with the
help of an AI coding assistant (Claude), as explicitly permitted by the assignment's ground rules.

## API key note

Never commit real keys. `.env` is git-ignored; only `.env.example` (with empty values) is
committed. Keep `NVIDIA_API_KEY` in your local `.env` only.

---

## How to Run This Project Locally

### **Step 1: Clone & Setup**
```powershell
# Clone the repository
git clone https://github.com/sanjeev-reddy-13/ATMAN-Cloud---AI-ML-Assignment.git
cd ATMAN-Cloud---AI-ML-Assignment

# Create virtual environment
python -m venv .venv

# Activate venv (Windows)
.venv\Scripts\Activate.ps1

# Or activate venv (macOS/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### **Step 2: Configure Environment**
```powershell
# Copy config template
copy .env.example .env

# Edit .env and add your NVIDIA API key (optional)
# If no key is set, the system will fall back to extractive mode
```

### **Step 3: Build Vector Store**
```powershell
# Build index from PDFs (run once)
python build_index.py

# Output: Creates data/vector_store/index.faiss + metadata.json
```

### **Step 4: Start the API & Web UI**
```powershell
# Start FastAPI server
uvicorn api:app --reload --port 8000

# Open browser: http://127.0.0.1:8000
```

### **Step 5: Test the System**

**In Web Browser:**
1. Open http://127.0.0.1:8000
2. Click any blue question card or type your own
3. See answers with source citations (PDF name + page number)

**From Command Line:**
```powershell
python ask.py "What is the Enterprise SLA response time for Sev-1 issues?"
```

**Via API:**
```powershell
curl -X POST http://127.0.0.1:8000/api/ask `
  -H "Content-Type: application/json" `
  -d '{\"question\": \"What is the Enterprise SLA response time for Sev-1 issues?\", \"top_k\": 4}'
```

### **Complete Workflow (Fresh Start to Working System)**

```powershell
# 1. Setup
git clone https://github.com/sanjeev-reddy-13/ATMAN-Cloud---AI-ML-Assignment.git
cd ATMAN-Cloud---AI-ML-Assignment
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env

# 2. Build index
python build_index.py

# 3. Run API
uvicorn api:app --reload --port 8000

# 4. Open browser and test
# Navigate to: http://127.0.0.1:8000
```

### **Available Commands**

| Command | Purpose |
|---------|---------|
| `python build_index.py` | Build vector store from PDFs |
| `uvicorn api:app --reload --port 8000` | Start FastAPI + Web UI |
| `python ask.py "question"` | CLI interface |
| `python eval_rag.py` | Run quality evaluation |
| `python generate_sample_log.py` | Generate sample Q&A log |
| `python -m unittest discover -s tests -v` | Run test suite |
| `curl -s http://127.0.0.1:8000/api/health` | Check API status |

### **Project Features**

✅ **Hybrid Search** - Semantic + keyword + reranking  
✅ **Grounding Gate** - Prevents hallucination  
✅ **Source Attribution** - PDF name + page numbers  
✅ **Offline Fallback** - Works without NVIDIA key  
✅ **Multiple Interfaces** - Web UI, API, CLI  
✅ **Conversation History** - Client-side session management  
✅ **Evaluation Metrics** - Quality testing on labeled set  

### **Without NVIDIA API Key**

The system automatically falls back to **extractive mode**:
- Extracts key sentences from documents
- Returns with citations
- Still refuses out-of-scope questions
- Shown as "Extractive" badge in UI

### **Troubleshooting**

**Issue:** `ModuleNotFoundError: No module named 'faiss'`  
**Fix:** `pip install faiss-cpu`

**Issue:** Vector store not found  
**Fix:** Run `python build_index.py` to build index

**Issue:** API connection refused  
**Fix:** Make sure server is running: `uvicorn api:app --reload --port 8000`

**Issue:** NVIDIA key error  
**Fix:** Leave `NVIDIA_API_KEY` empty in `.env` to use extractive fallback

### **Project Structure Reference**

```
project/
├── api.py                  # FastAPI backend
├── ask.py                  # CLI interface
├── build_index.py          # Vector store builder
├── eval_rag.py             # Evaluation harness
├── frontend/               # Web UI (ChatGPT-style)
├── src/                    # Pipeline modules
│   ├── retriever.py        # Hybrid search
│   ├── answering.py        # Answer generation
│   ├── rag.py              # Orchestration
│   └── ...
├── data/
│   ├── source_pdfs/        # Input documents
│   └── vector_store/       # Generated FAISS index
├── tests/                  # Test suite
└── README.md               # This file
```

**Ready to go!** Start with Step 1 and you'll have a working RAG system in 5 minutes.
