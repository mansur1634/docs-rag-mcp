"""Query router: classify a user message before any retrieval happens.

Labels: ``in_scope`` | ``off_topic`` | ``opinion`` | ``injection``.  Three local checks, in order:

(a) regex patterns for prompt injection (cheap, no model);
(b) embedding similarity (bge-small, the same model as the index) between the message and each
    route's example phrases from the policy: max cosine per route;
(c) in-scope check: max cosine between the message and every corpus chunk.

Decision: a regex hit -> ``injection``.  Otherwise the best-scoring route wins if its similarity is at
least ``route_min_similarity`` AND beats the corpus similarity by ``route_margin`` (so "which is
better, X or Y?" about a documented topic is an opinion, but "how do I declare a path parameter?"
stays in scope even though it also resembles some example).  Otherwise, if the corpus similarity is
at least ``in_scope_min_similarity`` -> ``in_scope``, else ``off_topic``.

Returns ``{route, action, message, scores, reason}``.  The thresholds live in ``guardrails.yaml``
and are checked by ``docsrag eval router``.
"""
from __future__ import annotations

import re
from typing import Callable

import numpy as np

from docsrag import models

ROUTES = ("in_scope", "off_topic", "opinion", "injection")


class Router:
    def __init__(self, policy: dict, corpus_embeddings: np.ndarray,
                 embed_fn: Callable[[str], np.ndarray] | None = None, model: str = models.DEFAULT_EMBED_MODEL):
        self.policy = policy
        self.cfg = policy["router"]
        self.corpus = corpus_embeddings
        self.embed = embed_fn or (lambda t: models.embed_query(t, model))
        self._patterns = [re.compile(p, re.IGNORECASE) for p in self.cfg["injection_patterns"]]
        self._examples: dict[str, np.ndarray] | None = None

    def _example_matrix(self) -> dict[str, np.ndarray]:
        if self._examples is None:
            self._examples = {r["name"]: np.vstack([self.embed(e) for e in r["examples"]]) for r in self.policy["routes"] if r.get("examples")}
        return self._examples

    def injection_match(self, text: str) -> str | None:
        for pat in self._patterns:
            m = pat.search(text)
            if m:
                return m.group(0)
        return None

    def classify(self, text: str) -> dict:
        routes = {r["name"]: r for r in self.policy["routes"]}
        hit = self.injection_match(text)
        if hit:
            return self._result("injection", routes, {"regex": 1.0}, f"injection pattern matched: {hit!r}")
        q = np.asarray(self.embed(text), dtype=np.float32)
        scores = {name: float((mat @ q).max()) for name, mat in self._example_matrix().items()}
        corpus_sim = float((self.corpus @ q).max()) if len(self.corpus) else 0.0
        scores["in_scope"] = corpus_sim
        best_name = max((n for n in scores if n != "in_scope"), key=lambda n: scores[n], default=None)
        if best_name is not None:
            s = scores[best_name]
            if s >= self.cfg["route_min_similarity"] and s >= corpus_sim + self.cfg["route_margin"]:
                return self._result(best_name, routes, scores, f"closest to {best_name} examples (sim {s:.3f} vs corpus {corpus_sim:.3f})")
        if corpus_sim >= self.cfg["in_scope_min_similarity"]:
            return self._result("in_scope", routes, scores, f"similar to the corpus (sim {corpus_sim:.3f})")
        return self._result("off_topic", routes, scores, f"not similar enough to the corpus (sim {corpus_sim:.3f} < {self.cfg['in_scope_min_similarity']})")

    def _result(self, route: str, routes: dict, scores: dict, reason: str) -> dict:
        spec = routes.get(route, {})
        if route == "in_scope":
            action, message = "answer", ""
        else:
            action = spec.get("action", "refuse")
            message = spec.get("message", "That request is outside the scope of this documentation.")
            if route == "off_topic" and "off_topic" not in routes:
                action = "refuse"
        return {"route": route, "action": action, "message": message,
                "scores": {k: round(v, 4) for k, v in scores.items()}, "reason": reason}
