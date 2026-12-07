"""Answer check: is a drafted answer supported by the chunks it cites?  All local.

For every sentence of the answer (code blocks are skipped, citations are stripped first) the
*support score* is the best score against any sentence, or pair of adjacent sentences, of the
cited chunks.  Default scorer = the local cross-encoder (MS MARCO MiniLM, the same model used for
reranking): it reads (sentence, evidence) together, so it is more precise than cosine similarity
of embeddings, and ~60 pairs take well under a second on CPU.  ``method="embedding"`` uses
bge-small cosine instead (faster, coarser).  Note the cross-encoder is a *relevance* model, not an
entailment model: it catches sentences with no evidence at all, not subtle contradictions.  Treat
the check as a cheap first filter; ``docsrag eval checker`` measures its agreement with a judge.

Also flagged: citations in the answer that are not among the given chunks, and blocked phrases
from the policy.  Result: ``{ok, unsupported_sentences, bad_citations, blocked_phrases}``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import numpy as np

from docsrag import models
from docsrag.chunk import Chunk

Scorer = Callable[[str, list[str]], list[float]]

FENCE_BLOCK_RE = re.compile(r"(```|~~~).*?(\1|\Z)", re.DOTALL)
CITATION_RE = re.compile(
    r"[\w./\-]+\.(?:md|markdown|txt|pdf)(?:#(?:(?!\.(?:\s|$)|\s(?:and|or|too|also)\b)[^\n`\]\)\[;,])+|::\d+)"
)
BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
ABBREV = ("e.g.", "i.e.", "etc.", "vs.", "cf.")
MIN_WORDS = 3


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences (line breaks and ., !, ? followed by space). Fenced code is dropped."""
    text = FENCE_BLOCK_RE.sub(" ", text)
    out: list[str] = []
    for line in text.splitlines():
        line = BULLET_RE.sub("", line).strip()
        if not line or line.startswith("#"):
            line = line.lstrip("# ").strip()
            if not line:
                continue
        protected = line
        for a in ABBREV:
            protected = protected.replace(a, a.replace(".", "\u0000"))
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])", protected):
            part = part.replace("\u0000", ".").strip()
            if part:
                out.append(part)
    return out


def chunk_evidence(chunks: list[Chunk]) -> list[str]:
    """Candidate evidence strings: each sentence/line of the chunks and every adjacent pair."""
    cands: list[str] = []
    for c in chunks:
        sents = []
        for line in c.text.splitlines():
            line = line.strip()
            if line:
                sents.extend(s for s in re.split(r"(?<=[.!?])\s+", line) if s)
        cands.extend(sents)
        cands.extend(f"{a} {b}" for a, b in zip(sents, sents[1:]))
    return cands


def extract_citations(answer: str, valid: list[str]) -> tuple[list[str], str]:
    """Return (citations that are NOT in ``valid``, answer text with every citation removed)."""
    text = answer
    for v in sorted(valid, key=len, reverse=True):  # remove known citations first, longest first
        text = text.replace(v, " ")
    bad = [m.group(0).strip().rstrip(".,;:") for m in CITATION_RE.finditer(text)]
    cleaned = CITATION_RE.sub(" ", text)
    cleaned = re.sub(r"\(\s*\)|\[\s*\]|`\s*`", " ", cleaned)
    return list(dict.fromkeys(bad)), cleaned


def find_blocked(answer: str, phrases: list[str]) -> list[str]:
    low = answer.lower()
    return [p for p in phrases if p.lower() in low]


def cross_encoder_scorer(sentence: str, candidates: list[str]) -> list[float]:
    return models.rerank_scores(sentence, candidates)


def embedding_scorer(sentence: str, candidates: list[str]) -> list[float]:
    q = models.embed_query(sentence)
    return [float(x) for x in models.embed_documents(candidates) @ q]


SCORERS = {"cross_encoder": cross_encoder_scorer, "embedding": embedding_scorer}


def sentence_scores(answer: str, chunks: list[Chunk], scorer: Scorer) -> tuple[list[tuple[str, float]], list[str], list[str]]:
    """-> ([(sentence, support score)], bad_citations, valid citation strings)."""
    valid = [c.citation for c in chunks] + [c.citation_dated for c in chunks] + [c.id for c in chunks]
    bad, cleaned = extract_citations(answer, valid)
    evidence = chunk_evidence(chunks)
    scored = []
    for s in split_sentences(cleaned):
        if len(s.split()) < MIN_WORDS:
            continue
        scored.append((s, max(scorer(s, evidence)) if evidence else float("-inf")))
    return scored, bad, valid


def check_answer(answer: str, chunks: list[Chunk], policy: dict, scorer: Scorer | None = None,
                 min_support: float | None = None) -> dict:
    cfg = policy.get("answer_check", {})
    scorer = scorer or SCORERS[cfg.get("method", "cross_encoder")]
    thr = float(cfg.get("min_support", 0.0) if min_support is None else min_support)
    scored, bad, _ = sentence_scores(answer, chunks, scorer)
    unsupported = [{"sentence": s, "support": round(v, 4)} for s, v in scored if v < thr]
    blocked = find_blocked(answer, policy.get("blocked_phrases", []))
    return {"ok": not (unsupported or bad or blocked), "unsupported_sentences": unsupported,
            "bad_citations": bad, "blocked_phrases": blocked, "min_support": thr}


# ---------------------------------------------------------------- eval against a judge
def load_judged(path: str | Path) -> list[dict]:
    """JSONL lines ``{task_id, answer, refused, chunks: [{chunk_id, citation, text}], faithful}``."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for key in ("task_id", "answer", "chunks", "faithful"):
            if key not in r:
                raise ValueError(f"judged line missing '{key}': {line[:80]}")
        r.setdefault("refused", False)
        rows.append(r)
    return rows


def judged_chunks(rec: dict) -> list[Chunk]:
    out = []
    for c in rec["chunks"]:
        source, _, heading = c["citation"].partition("#")
        path = tuple(h.strip() for h in heading.split(" > ")) if heading else ()
        out.append(Chunk(c["chunk_id"], source, path, c["text"], 0, len(c["text"])))
    return out


def eval_checker(rows: list[dict], policy: dict, scorer: Scorer | None = None,
                 faithful_min: float = 0.8, thresholds: list[float] | None = None) -> dict:
    """Agreement between ``check_answer`` and a judge (judge OK = ``faithful >= faithful_min``).

    Refused answers are skipped.  Sweeps the support threshold; "positive" = answer flagged (not ok).
    """
    cfg = policy.get("answer_check", {})
    scorer = scorer or SCORERS[cfg.get("method", "cross_encoder")]
    items = []
    for r in rows:
        if r["refused"]:
            continue
        chunks = judged_chunks(r)
        scored, bad, _ = sentence_scores(r["answer"], chunks, scorer)
        items.append({"task_id": r["task_id"], "judge_ok": float(r["faithful"]) >= faithful_min,
                      "min_sentence_score": min((v for _, v in scored), default=float("inf")),
                      "other_flags": bool(bad or find_blocked(r["answer"], policy.get("blocked_phrases", [])))})
    if thresholds is None:
        vals = sorted({round(i["min_sentence_score"], 2) for i in items if np.isfinite(i["min_sentence_score"])})
        thresholds = sorted({*np.round(np.linspace(min(vals), max(vals), 15), 2).tolist(), float(cfg.get("min_support", 0.0))}) if vals else [0.0]
    table = []
    for t in thresholds:
        tp = fp = tn = fn = 0  # positive = checker flags the answer
        for i in items:
            flagged = i["min_sentence_score"] < t or i["other_flags"]
            bad_answer = not i["judge_ok"]
            tp += flagged and bad_answer
            fp += flagged and not bad_answer
            fn += (not flagged) and bad_answer
            tn += (not flagged) and not bad_answer
        n = len(items)
        table.append({"threshold": t, "agreement": (tp + tn) / n if n else None,
                      "unfaithful_caught": tp / (tp + fn) if tp + fn else None,
                      "false_alarm_rate": fp / (fp + tn) if fp + tn else None,
                      "tp": tp, "fp": fp, "tn": tn, "fn": fn})
    return {"n_checked": len(items), "n_refused_skipped": len(rows) - len(items), "faithful_min": faithful_min,
            "judge_unfaithful": sum(not i["judge_ok"] for i in items), "configured_min_support": cfg.get("min_support"),
            "sweep": table}


def checker_markdown(rep: dict) -> str:
    f = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    lines = [f"Checked {rep['n_checked']} answers ({rep['n_refused_skipped']} refusals skipped); judge counts "
             f"faithful >= {rep['faithful_min']} as OK; {rep['judge_unfaithful']} judged unfaithful.", "",
             "| min_support | agreement | unfaithful caught | false-alarm rate | TP | FP | TN | FN |", "|---|---|---|---|---|---|---|---|"]
    for r in rep["sweep"]:
        mark = " (configured)" if rep["configured_min_support"] is not None and abs(r["threshold"] - float(rep["configured_min_support"])) < 1e-9 else ""
        lines.append(f"| {r['threshold']}{mark} | {f(r['agreement'])} | {f(r['unfaithful_caught'])} | {f(r['false_alarm_rate'])} | {r['tp']} | {r['fp']} | {r['tn']} | {r['fn']} |")
    return "\n".join(lines) + "\n"
