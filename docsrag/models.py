"""Model loading (fastembed, ONNX runtime - no PyTorch).

Two models are used:

* a bi-encoder embedder (``BAAI/bge-small-en-v1.5``): text -> 384-d vector.  Query and
  documents are embedded *independently*, so document vectors can be computed once and
  stored.  Fast, but a coarse notion of relevance.
* a cross-encoder reranker (MS MARCO MiniLM): reads (query, passage) *together* and
  outputs a relevance score.  Much more accurate but must run per candidate, so we
  only use it on a short list.

Models download on first use into fastembed's cache.  Set ``FASTEMBED_CACHE_PATH`` to
choose where (e.g. outside your repo).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=4)
def _embedder(name: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=name)


@lru_cache(maxsize=4)
def _reranker(name: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=name)


def embed_documents(texts: list[str], model: str = DEFAULT_EMBED_MODEL) -> np.ndarray:
    """Embed passages -> float32 matrix (n, dim), rows L2-normalised (so dot product = cosine)."""
    vecs = np.asarray(list(_embedder(model).passage_embed(texts)), dtype=np.float32)
    return _normalise(vecs)


def embed_query(query: str, model: str = DEFAULT_EMBED_MODEL) -> np.ndarray:
    vec = np.asarray(list(_embedder(model).query_embed([query])), dtype=np.float32)
    return _normalise(vec)[0]


def rerank_scores(query: str, passages: list[str], model: str = DEFAULT_RERANK_MODEL) -> list[float]:
    """Cross-encoder relevance score per passage (higher = more relevant), in input order."""
    return [float(s) for s in _reranker(model).rerank(query, passages)]


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)
