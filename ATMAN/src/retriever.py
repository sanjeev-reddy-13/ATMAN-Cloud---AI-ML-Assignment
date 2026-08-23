from dataclasses import dataclass
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    HYBRID_KEYWORD_WEIGHT,
    HYBRID_SEMANTIC_WEIGHT,
    MIN_RELEVANCE_SCORE,
    RERANK_OVERLAP_WEIGHT,
    TOP_K,
)
from src.embeddings import Embedder
from src.vector_store import load_store


@dataclass
class Source:
    document: str
    page: int
    chunk_id: str
    score: float
    text: str


class Retriever:
    def __init__(self):
        self.index, self.metadata, self.store_config = load_store()
        self.embedder = Embedder(backend=self.store_config["backend"])
        self.texts = [item["text"] for item in self.metadata]
        self.keyword_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
        )
        self.keyword_matrix = self.keyword_vectorizer.fit_transform(self.texts)

    def search(self, question: str, top_k: int = TOP_K) -> list[Source]:
        candidate_count = min(max(top_k * 4, 12), len(self.metadata))
        semantic_scores = self.semantic_scores(question, candidate_count)
        keyword_scores = self.keyword_scores(question)
        query_terms = self.important_terms(question)

        combined = {}
        for idx, score in semantic_scores.items():
            combined[idx] = combined.get(idx, 0.0) + HYBRID_SEMANTIC_WEIGHT * score

        keyword_candidate_indices = np.argsort(keyword_scores)[-candidate_count:]
        for idx in keyword_candidate_indices:
            combined[int(idx)] = (
                combined.get(int(idx), 0.0)
                + HYBRID_KEYWORD_WEIGHT * float(keyword_scores[int(idx)])
            )

        reranked = []
        for idx, score in combined.items():
            item = self.metadata[idx]
            overlap = self.term_overlap(query_terms, item["text"])
            reranked.append((score + RERANK_OVERLAP_WEIGHT * overlap, idx))

        reranked.sort(reverse=True)
        return [self.to_source(score, idx) for score, idx in reranked[:top_k]]

    def semantic_scores(self, question: str, top_k: int) -> dict[int, float]:
        query_vector = self.embedder.encode([question])
        scores, indices = self.index.search(query_vector, top_k)

        result = {}
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            result[int(idx)] = max(0.0, float(score))
        return result

    def keyword_scores(self, question: str) -> np.ndarray:
        query_matrix = self.keyword_vectorizer.transform([question])
        scores = (self.keyword_matrix @ query_matrix.T).toarray().ravel()
        return scores

    @staticmethod
    def important_terms(text: str) -> set[str]:
        return {
            term.lower()
            for term in re.findall(r"[A-Za-z0-9_/-]+", text)
            if len(term) > 2
        }

    @staticmethod
    def term_overlap(query_terms: set[str], text: str) -> float:
        if not query_terms:
            return 0.0
        text_terms = Retriever.important_terms(text)
        return len(query_terms & text_terms) / len(query_terms)

    def to_source(self, score: float, idx: int) -> Source:
        item = self.metadata[idx]
        return Source(
            document=item["document"],
            page=item["page"],
            chunk_id=item["id"],
            score=float(score),
            text=item["text"],
        )

    @staticmethod
    def is_answerable(sources: list[Source]) -> bool:
        if not sources:
            return False
        return sources[0].score >= MIN_RELEVANCE_SCORE
