"""Stage 4 - search: four retrieval modes over one index.

==============  ============================================================
mode            what it does
==============  ============================================================
bm25            lexical ranking (exact words matter, great for names/keywords)
vector          cosine similarity of embeddings (meaning matters, paraphrases)
hybrid          Reciprocal Rank Fusion of the bm25 and vector rankings
hybrid_rerank   hybrid top-30, re-scored by a cross-encoder, then top-k
==============  ============================================================

Reciprocal Rank Fusion (RRF, Cormack et al. 2009): every ranking gives a document
``1 / (K + rank)`` points (rank starts at 1) and the points are summed across
rankings.  ``K = 60`` is the value from the original paper; it damps the advantage
of being first so that a document ranked well by *both* lists beats one ranked #1
by only one.  RRF needs ranks, not scores, so we never have to calibrate BM25
scores (unbounded) against cosine similarities (-1..1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from docsrag import models
from docsrag.chunk import Chunk
from docsrag.index import Index, tokenize

MODES = ("bm25", "vector", "hybrid", "hybrid_rerank")
RRF_K = 60
CANDIDATES = 50  # how deep each base ranking goes before fusion
RERANK_POOL = 30  # hybrid candidates handed to the cross-encoder


@dataclass(frozen=True)
class Result:
    rank: int
    score: float
    mode: str
    chunk: Chunk

    @property
    def citation(self) -> str:
        return self.chunk.citation

    def to_dict(self, with_text: bool = True) -> dict:
        d = {
            "rank": self.rank,
            "score": round(self.score, 5),
            "chunk_id": self.chunk.id,
            "source": self.chunk.source,
            "heading_path": list(self.chunk.heading_path),
            "citation": self.citation,
            "citation_dated": self.chunk.citation_dated,
            "as_of": self.chunk.as_of,
        }
        if with_text:
            d["text"] = self.chunk.text
        return d


def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Fuse several best-first lists of item ids. Returns [(id, score)] best-first.

    Ties are broken by the item id so results are deterministic.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for pos, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + pos)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Searcher:
    def __init__(self, index: Index):
        self.index = index
        self.embed_model = index.manifest["model"]

    # --- base rankings: return [(chunk_position, score)] best-first ---------
    def _bm25(self, query: str, n: int) -> list[tuple[int, float]]:
        scores = self.index.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:n]
        return [(int(i), float(scores[i])) for i in order]

    def _vector(self, query: str, n: int) -> list[tuple[int, float]]:
        q = models.embed_query(query, self.embed_model)
        sims = self.index.embeddings @ q  # both sides are unit length -> cosine
        order = np.argsort(-sims, kind="stable")[:n]
        return [(int(i), float(sims[i])) for i in order]

    def _hybrid(self, query: str, n: int) -> list[tuple[int, float]]:
        lists = [[i for i, _ in self._bm25(query, CANDIDATES)], [i for i, _ in self._vector(query, CANDIDATES)]]
        return rrf_fuse(lists)[:n]

    def _hybrid_rerank(self, query: str, n: int) -> list[tuple[int, float]]:
        pool = self._hybrid(query, RERANK_POOL)
        texts = [self.index.chunks[i].index_text for i, _ in pool]
        scores = models.rerank_scores(query, texts)
        ranked = sorted(zip((i for i, _ in pool), scores), key=lambda t: -t[1])
        return ranked[:n]

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank") -> list[Result]:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
        fn = {"bm25": self._bm25, "vector": self._vector, "hybrid": self._hybrid, "hybrid_rerank": self._hybrid_rerank}[mode]
        hits = fn(query, k)
        return [Result(r, s, mode, self.index.chunks[i]) for r, (i, s) in enumerate(hits, start=1)]
