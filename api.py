"""
FastAPI backend for the Atman RAG Document Q&A system.

Exposes the existing src/ pipeline (PDF -> chunks -> FAISS -> retrieval ->
LLM answer) over HTTP so the frontend/ single-page app (or any other
client) can ask questions and receive grounded, source-cited answers.

Run with:
    uvicorn api:app --reload --port 8000

Then open http://127.0.0.1:8000 in a browser.
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import SOURCE_PDF_DIR, TOP_K
from src.rag import answer_question
from src.retriever import Retriever

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

app = FastAPI(
    title="Atman RAG Document Q&A API",
    description="Ask natural-language questions over Atman's internal PDF library "
    "and get grounded, source-cited answers.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_retriever: Retriever | None = None
_retriever_lock = Lock()
_retriever_error: str | None = None


def get_retriever() -> Retriever:
    """Lazily build the Retriever once per process (loads FAISS + embedder)."""
    global _retriever, _retriever_error

    if _retriever is not None:
        return _retriever

    with _retriever_lock:
        if _retriever is not None:
            return _retriever
        try:
            _retriever = Retriever()
            _retriever_error = None
        except FileNotFoundError as exc:
            _retriever_error = str(exc)
            raise HTTPException(
                status_code=503,
                detail=f"{exc} Run `python build_index.py` first, then restart the API.",
            ) from exc

    return _retriever


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="Natural-language question")
    top_k: int = Field(default=TOP_K, ge=1, le=10, description="How many chunks to retrieve")


class SourceOut(BaseModel):
    document: str
    page: int
    chunk_id: str
    score: float
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    answer_mode: str
    is_answerable: bool
    sources: list[SourceOut]


class DocumentSummary(BaseModel):
    document: str
    pages: int
    chunks: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentSummary]
    total_chunks: int


class HealthResponse(BaseModel):
    status: str
    chunks_indexed: int | None = None
    embedding_backend: str | None = None
    embedding_model: str | None = None
    detail: str | None = None


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report whether the vector store is loaded and ready to answer questions."""
    try:
        retriever = get_retriever()
    except HTTPException as exc:
        return HealthResponse(status="index_missing", detail=str(exc.detail))

    return HealthResponse(
        status="ok",
        chunks_indexed=len(retriever.metadata),
        embedding_backend=retriever.store_config.get("backend"),
        embedding_model=retriever.store_config.get("model_name"),
    )


@app.get("/api/documents", response_model=DocumentsResponse)
def documents() -> DocumentsResponse:
    """List every source document currently indexed, with page/chunk counts."""
    retriever = get_retriever()

    stats: dict[str, dict] = {}
    for item in retriever.metadata:
        doc = item["document"]
        bucket = stats.setdefault(doc, {"pages": set(), "chunks": 0})
        bucket["pages"].add(item["page"])
        bucket["chunks"] += 1

    summaries = [
        DocumentSummary(document=doc, pages=len(info["pages"]), chunks=info["chunks"])
        for doc, info in sorted(stats.items())
    ]
    return DocumentsResponse(documents=summaries, total_chunks=len(retriever.metadata))


@app.post("/api/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Answer a question using retrieval-augmented generation over the indexed PDFs."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    retriever = get_retriever()
    result = answer_question(question, retriever, top_k=payload.top_k)

    return AskResponse(
        question=result["question"],
        answer=result["answer"],
        answer_mode=result["answer_mode"],
        is_answerable=result["answer_mode"] != "not_answerable",
        sources=[SourceOut(**source) for source in result["sources"]],
    )


@app.get("/api/source-pdf-dir")
def source_pdf_dir() -> dict:
    """Expose the on-disk location of the source PDFs (for debugging/setup checks)."""
    return {"source_pdf_dir": str(SOURCE_PDF_DIR)}


# Serve the static frontend (index.html, styles, script) at "/".
# Declared last so it never shadows the /api/* routes above.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
