from __future__ import annotations

import hashlib
import os
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from src.config import ALLOW_MODEL_DOWNLOAD, EMBEDDING_BACKEND, SENTENCE_TRANSFORMER_MODEL


@dataclass
class EmbeddingInfo:
    backend: str
    model_name: str
    dimension: int


class Embedder:
    def __init__(self, backend: str = EMBEDDING_BACKEND):
        warnings.filterwarnings(
            "ignore",
            message="urllib3 .* or chardet .* doesn't match a supported version",
        )
        self.backend = backend
        self.model = None
        self.vectorizer = None
        self.info: EmbeddingInfo | None = None

        if backend in {"auto", "sentence-transformers"}:
            try:
                os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
                from sentence_transformers import SentenceTransformer

                local_only = not ALLOW_MODEL_DOWNLOAD
                self.model = SentenceTransformer(
                    SENTENCE_TRANSFORMER_MODEL,
                    local_files_only=local_only,
                )
                dimension = int(self.model.get_sentence_embedding_dimension())
                self.info = EmbeddingInfo(
                    backend="sentence-transformers",
                    model_name=SENTENCE_TRANSFORMER_MODEL,
                    dimension=dimension,
                )
                return
            except Exception as exc:
                if backend == "sentence-transformers":
                    raise RuntimeError(
                        "SentenceTransformer model could not be loaded. "
                        "Use EMBEDDING_BACKEND=hashing for an offline demo, "
                        "or run again with network access so the model can download."
                    ) from exc

        self.vectorizer = HashingVectorizer(
            n_features=768,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
            stop_words="english",
        )
        self.info = EmbeddingInfo(
            backend="hashing",
            model_name="sklearn HashingVectorizer word 1-2 grams",
            dimension=768,
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.info.dimension), dtype="float32")

        if self.model is not None:
            vectors = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype="float32")

        matrix = self.vectorizer.transform(texts)
        return matrix.astype("float32").toarray()


def content_hash(texts: list[str]) -> str:
    joined = "\n".join(texts).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()[:16]
