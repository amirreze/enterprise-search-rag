"""BM25, Gemini-vector, and reciprocal-rank-fusion retrievers."""

import re
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from src.chunker import Chunk
from src.gemini_service import GeminiService


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("BM25Retriever requires at least one chunk")
        self.chunks = list(chunks)
        self.index = BM25Okapi([_tokenize(chunk.text) for chunk in self.chunks])

    def retrieve(self, query: str, top_k: int = 3) -> list[Chunk]:
        if top_k <= 0:
            return []
        scores = self.index.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        return [self.chunks[index] for index in ranked[:top_k]]


class VectorRetriever:
    def __init__(self, chunks: Sequence[Chunk], gemini: GeminiService) -> None:
        if not chunks:
            raise ValueError("VectorRetriever requires at least one chunk")
        self.chunks = list(chunks)
        self.gemini = gemini
        self._query_cache: dict[str, np.ndarray] = {}
        vectors = gemini.embed([chunk.text for chunk in self.chunks], "RETRIEVAL_DOCUMENT")
        if len(vectors) != len(self.chunks):
            raise ValueError("Gemini returned a different number of embeddings than input chunks")
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self._matrix = matrix / np.maximum(norms, 1e-12)

    def retrieve(self, query: str, top_k: int = 3) -> list[Chunk]:
        if top_k <= 0:
            return []
        if query not in self._query_cache:
            vector = self.gemini.embed([query], "RETRIEVAL_QUERY")[0]
            vector_array = np.asarray(vector, dtype=np.float32)
            norm = np.linalg.norm(vector_array)
            self._query_cache[query] = vector_array / max(float(norm), 1e-12)
        scores = self._matrix @ self._query_cache[query]
        ranked = np.argsort(-scores, kind="stable")[:top_k]
        return [self.chunks[int(index)] for index in ranked]


class HybridRetriever:
    def __init__(
        self,
        bm25: BM25Retriever,
        vector: VectorRetriever,
        fusion_constant: int = 60,
    ) -> None:
        self.bm25 = bm25
        self.vector = vector
        self.fusion_constant = fusion_constant

    def retrieve(self, query: str, top_k: int = 3) -> list[Chunk]:
        if top_k <= 0:
            return []
        candidate_count = max(top_k, 10)
        rankings = (
            self.bm25.retrieve(query, candidate_count),
            self.vector.retrieve(query, candidate_count),
        )
        scores: defaultdict[tuple[str, str], float] = defaultdict(float)
        chunks_by_id: dict[tuple[str, str], Chunk] = {}
        for ranking in rankings:
            for rank, chunk in enumerate(ranking, start=1):
                key = (chunk.doc_id, chunk.chunk_id)
                chunks_by_id[key] = chunk
                scores[key] += 1 / (self.fusion_constant + rank)
        ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
        return [chunks_by_id[key] for key in ordered[:top_k]]