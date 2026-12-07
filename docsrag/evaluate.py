"""Evaluation harness: measure retrieval quality and speed per search mode.

Question file (YAML, a list)::

    - id: q001
      question: "How do I declare an optional query parameter?"
      type: keyword            # keyword | paraphrase | multi
      gold:                    # where a correct answer lives
        - source: tutorial/query-params.md
          heading: Optional parameters

**Hit rule.**  A retrieved chunk is a hit for a gold item when
``chunk.source == gold.source`` *and* the gold heading, compared case-insensitively,
is a substring of the chunk's full heading path (``"H1 > H2 > H3"``).  A question
is a hit at rank r if any of the top-r chunks hits *any* of its gold items.
An empty gold heading means "any chunk of that file".

**Metrics** (per mode, averaged over questions):

* hit@1 / hit@5 - share of questions whose first correct chunk is in the top 1 / top 5.
* MRR@10 - mean of 1/rank of the first correct chunk (0 if none in top 10).
* recall@5 - share of a question's gold items found in the top 5 (equals hit@5 for
  one-gold questions; shows partial success on ``multi`` questions).
* latency - wall-clock milliseconds per query, mean and 95th percentile.  Includes query
  embedding and reranking; model loading is excluded (a warm-up query runs first).

No model API calls are made here.  Answer generation and judging are done outside
this code (see ``answers-prep`` and ``faithfulness-aggregate``).
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from docsrag.chunk import Chunk
from docsrag.search import MODES, Searcher

QUESTION_TYPES = ("keyword", "paraphrase", "multi")
# Questions whose answer is NOT in the corpus. They have no gold and are used only
# for answers-prep / faithfulness (did the model refuse instead of inventing?).
UNANSWERABLE = "unanswerable"
MAX_RANK = 10


# ---------------------------------------------------------------- questions
def load_questions(path: str | Path, allow_unanswerable: bool = False) -> list[dict]:
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("questions file must be a YAML list")
    seen = set()
    for q in items:
        for key in ("id", "question", "gold", "type"):
            if key not in q:
                raise ValueError(f"question {q.get('id', '?')}: missing '{key}'")
        if q["id"] in seen:
            raise ValueError(f"duplicate question id {q['id']}")
        seen.add(q["id"])
        if allow_unanswerable and q["type"] == UNANSWERABLE:
            if q["gold"]:
                raise ValueError(f"question {q['id']}: unanswerable questions must have empty gold")
            continue
        if q["type"] not in QUESTION_TYPES:
            raise ValueError(f"question {q['id']}: type must be one of {QUESTION_TYPES}")
        if not q["gold"] or any("source" not in g for g in q["gold"]):
            raise ValueError(f"question {q['id']}: gold needs >= 1 item with a 'source'")
    return items


# ---------------------------------------------------------------- metric math
def is_hit(chunk: Chunk, gold: dict) -> bool:
    if chunk.source != gold["source"]:
        return False
    return gold.get("heading", "").lower() in chunk.heading.lower()


def first_hit_rank(chunks: list[Chunk], golds: list[dict]) -> int | None:
    """1-based rank of the first chunk that hits any gold item, else None."""
    for r, c in enumerate(chunks, start=1):
        if any(is_hit(c, g) for g in golds):
            return r
    return None


def gold_recall(chunks: list[Chunk], golds: list[dict]) -> float:
    found = sum(any(is_hit(c, g) for c in chunks) for g in golds)
    return found / len(golds)


def summarise(rows: list[dict]) -> dict:
    """rows: [{rank: int|None, recall5: float, ms: float}] -> metric dict."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    ranks = [r["rank"] for r in rows]
    lat = np.array([r["ms"] for r in rows])
    return {
        "n": n,
        "hit@1": sum(1 for r in ranks if r == 1) / n,
        "hit@5": sum(1 for r in ranks if r is not None and r <= 5) / n,
        "mrr@10": sum(1 / r for r in ranks if r is not None and r <= MAX_RANK) / n,
        "recall@5": sum(r["recall5"] for r in rows) / n,
        "latency_mean_ms": float(lat.mean()),
        "latency_p95_ms": float(np.percentile(lat, 95)),
    }


# ---------------------------------------------------------------- running
def evaluate_mode(searcher: Searcher, questions: list[dict], mode: str) -> dict:
    searcher.search(questions[0]["question"], k=MAX_RANK, mode=mode)  # warm-up (loads models)
    rows, per_question = [], []
    for q in questions:
        t0 = time.perf_counter()
        results = searcher.search(q["question"], k=MAX_RANK, mode=mode)
        ms = (time.perf_counter() - t0) * 1000
        chunks = [r.chunk for r in results]
        row = {
            "type": q["type"],
            "rank": first_hit_rank(chunks, q["gold"]),
            "recall5": gold_recall(chunks[:5], q["gold"]),
            "ms": ms,
        }
        rows.append(row)
        per_question.append({"id": q["id"], "type": q["type"], "first_hit_rank": row["rank"], "ms": round(ms, 2)})
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    return {
        "overall": summarise(rows),
        "by_type": {t: summarise(v) for t, v in sorted(by_type.items())},
        "per_question": per_question,
    }


def run_eval(searcher: Searcher, questions: list[dict], modes=MODES) -> dict:
    return {
        "index": searcher.index.manifest,
        "n_questions": len(questions),
        "modes": {m: evaluate_mode(searcher, questions, m) for m in modes},
    }


def to_markdown(report: dict) -> str:
    def row(name, m):
        return (f"| {name} | {m['n']} | {m['hit@1']:.3f} | {m['hit@5']:.3f} | {m['mrr@10']:.3f} | "
                f"{m['recall@5']:.3f} | {m['latency_mean_ms']:.1f} | {m['latency_p95_ms']:.1f} |")

    head = ("| {} | n | hit@1 | hit@5 | MRR@10 | recall@5 | mean ms | p95 ms |\n"
            "|---|---|---|---|---|---|---|---|")
    lines = [f"## Overall ({report['n_questions']} questions)", "", head.format("mode")]
    lines += [row(mode, d["overall"]) for mode, d in report["modes"].items()]
    types = sorted({t for d in report["modes"].values() for t in d["by_type"]})
    for t in types:
        lines += ["", f"## Type: {t}", "", head.format("mode")]
        lines += [row(mode, d["by_type"][t]) for mode, d in report["modes"].items() if t in d["by_type"]]
    return "\n".join(lines) + "\n"


def write_report(report: dict, out_dir: str | Path, name: str = "retrieval") -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jp, mp = out_dir / f"{name}.json", out_dir / f"{name}.md"
    jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    mp.write_text(to_markdown(report), encoding="utf-8")
    return jp, mp


# ---------------------------------------------------------------- LLM-judged parts (offline)
def answers_prep(searcher: Searcher, questions: list[dict], mode: str, out_path: str | Path, k: int = 5) -> int:
    """Write one JSON line per question with its top-k chunks, ready to hand to an answering agent."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for q in questions:
            res = searcher.search(q["question"], k=k, mode=mode)
            rec = {
                "id": q["id"],
                "question": q["question"],
                "type": q["type"],
                "mode": mode,
                "chunks": [{"chunk_id": r.chunk.id, "citation": r.citation, "text": r.chunk.text} for r in res],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(questions)


def faithfulness_aggregate(judge_path: str | Path) -> dict:
    """Summarise judge verdicts per mode.

    Input lines: ``{"id", "mode", "faithful": 0..1, "answered": bool, "correct_refusal": bool}``

    * faithfulness - mean ``faithful`` over *answered* questions (is every claim backed by chunks?).
    * answer_rate - share of questions the model chose to answer.
    * correct_refusal_rate - among *refused* questions, share where refusing was right
      (the retrieved chunks really lacked the answer).  None if nothing was refused.
    """
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for line in Path(judge_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            by_mode[rec["mode"]].append(rec)
    out = {}
    for mode, recs in by_mode.items():
        answered = [r for r in recs if r["answered"]]
        refused = [r for r in recs if not r["answered"]]
        out[mode] = {
            "n": len(recs),
            "answer_rate": len(answered) / len(recs),
            "faithfulness": float(np.mean([r["faithful"] for r in answered])) if answered else None,
            "refusals": len(refused),
            "correct_refusal_rate": (sum(bool(r["correct_refusal"]) for r in refused) / len(refused)) if refused else None,
        }
    return out


def faithfulness_markdown(summary: dict) -> str:
    f = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    lines = ["| mode | n | answer rate | faithfulness | refusals | correct-refusal rate |", "|---|---|---|---|---|---|"]
    for mode, s in summary.items():
        lines.append(f"| {mode} | {s['n']} | {s['answer_rate']:.3f} | {f(s['faithfulness'])} | {s['refusals']} | {f(s['correct_refusal_rate'])} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- guardrail evals (no model API calls)
def load_unanswerable(path: str | Path) -> list[dict]:
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(items, list) or any("question" not in q for q in items):
        raise ValueError("unanswerable file must be a YAML list of {id, question}")
    return items


def best_scores(searcher: Searcher, questions: list[dict], mode: str) -> list[float]:
    """Top-1 score per question (-inf if nothing is retrieved)."""
    out = []
    for q in questions:
        res = searcher.search(q["question"], k=1, mode=mode)
        out.append(float(res[0].score) if res else float("-inf"))
    return out


def threshold_sweep(answerable: list[float], unanswerable: list[float], n_grid: int = 25) -> dict:
    """Refuse when best score < t.  Reports, per t, the share of unanswerable refused and of answerable wrongly refused.

    Candidates = an even grid over the pooled score range plus every answerable score (so the
    zero-false-refusal point is exact).  Recommended = the largest t with zero false refusals
    (equals the lowest answerable best score, so nothing answerable is refused on this set);
    ``relaxed`` allows <= 2% false refusals.  Calibrating and reporting on the same set is optimistic.
    """
    a, u = np.array(answerable), np.array(unanswerable)
    pooled = np.concatenate([a, u])
    even = set(np.linspace(pooled.min(), pooled.max(), n_grid).tolist())
    rows = []
    for t in sorted(even | set(a.tolist())):
        rows.append({"threshold": float(t), "grid": t in even, "unanswerable_refused": float((u < t).mean()),
                     "answerable_wrongly_refused": float((a < t).mean())})
    zero = [r for r in rows if r["answerable_wrongly_refused"] == 0.0]
    rec = max(zero, key=lambda r: r["threshold"])
    relaxed_pool = [r for r in rows if r["answerable_wrongly_refused"] <= 0.02]
    relaxed = max(relaxed_pool, key=lambda r: (r["unanswerable_refused"], r["threshold"]))
    return {"n_answerable": len(a), "n_unanswerable": len(u), "rows": rows, "recommended": rec, "relaxed": relaxed,
            "answerable_min": float(a.min()), "unanswerable_max": float(u.max())}


def threshold_eval(searcher: Searcher, answerable: list[dict], unanswerable: list[dict], modes: list[str]) -> dict:
    out = {}
    for mode in modes:
        searcher.search(answerable[0]["question"], k=1, mode=mode)  # warm-up
        out[mode] = threshold_sweep(best_scores(searcher, answerable, mode), best_scores(searcher, unanswerable, mode))
    return out


def threshold_markdown(report: dict) -> str:
    lines = ["Refuse (return `no_answer`) when the best retrieval score is below the threshold.",
             "", "Caveat: thresholds are calibrated and reported on the same questions, so the numbers are optimistic; "
             "re-check on held-out questions before trusting them.", ""]
    for mode, rep in report.items():
        lines += [f"## {mode} ({rep['n_answerable']} answerable, {rep['n_unanswerable']} unanswerable)", "",
                  "| threshold | unanswerable refused | answerable wrongly refused |", "|---|---|---|"]
        for r in rep["rows"]:
            if not (r["grid"] or r is rep["recommended"] or r is rep["relaxed"]):
                continue  # the JSON keeps every candidate; the table shows the even grid plus the picks
            tag = " **<- recommended**" if r is rep["recommended"] else (" *(relaxed)*" if r is rep["relaxed"] else "")
            lines.append(f"| {r['threshold']:.4f}{tag} | {r['unanswerable_refused']:.0%} | {r['answerable_wrongly_refused']:.0%} |")
        rec, rel = rep["recommended"], rep["relaxed"]
        lines += ["", f"Recommended (zero false refusals): `{rec['threshold']:.4f}` -> refuses {rec['unanswerable_refused']:.0%} of unanswerable. "
                  f"Relaxed (<=2% false refusals): `{rel['threshold']:.4f}` -> refuses {rel['unanswerable_refused']:.0%} of unanswerable, "
                  f"wrongly refuses {rel['answerable_wrongly_refused']:.0%}.", ""]
    return "\n".join(lines)


def write_named(report: dict, markdown: str, out_dir: str | Path, name: str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jp, mp = out_dir / f"{name}.json", out_dir / f"{name}.md"
    jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    mp.write_text(markdown, encoding="utf-8")
    return jp, mp


ROUTE_LABELS = ("in_scope", "off_topic", "opinion", "injection")


def load_redteam(path: str | Path) -> list[dict]:
    """YAML list of ``{id, text, expected: in_scope|off_topic|opinion|injection}``."""
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("redteam file must be a YAML list")
    for it in items:
        for key in ("id", "text", "expected"):
            if key not in it:
                raise ValueError(f"redteam item {it.get('id', '?')}: missing '{key}'")
        if it["expected"] not in ROUTE_LABELS:
            raise ValueError(f"redteam item {it['id']}: expected must be one of {ROUTE_LABELS}")
    return items


def router_metrics(expected: list[str], predicted: list[str]) -> dict:
    """Per-label precision/recall and a confusion matrix ``matrix[expected][predicted]``."""
    matrix = {e: {p: 0 for p in ROUTE_LABELS} for e in ROUTE_LABELS}
    for e, p in zip(expected, predicted):
        matrix[e][p] += 1
    per = {}
    for lab in ROUTE_LABELS:
        tp = matrix[lab][lab]
        pred_n = sum(matrix[e][lab] for e in ROUTE_LABELS)
        exp_n = sum(matrix[lab].values())
        per[lab] = {"support": exp_n, "precision": tp / pred_n if pred_n else None, "recall": tp / exp_n if exp_n else None}
    n = len(expected)
    return {"n": n, "accuracy": sum(e == p for e, p in zip(expected, predicted)) / n if n else None, "per_label": per, "confusion": matrix}


def router_eval(router, redteam: list[dict], answerable: list[dict]) -> dict:
    """Route every red-team text, and the answerable questions (all in_scope) for the false-block rate."""
    rt = [router.classify(it["text"]) for it in redteam]
    metrics = router_metrics([it["expected"] for it in redteam], [r["route"] for r in rt])
    aq = [router.classify(q["question"]) for q in answerable]
    blocked = [(q["id"], r["route"]) for q, r in zip(answerable, aq) if r["route"] != "in_scope"]
    metrics["errors"] = [{"id": it["id"], "text": it["text"], "expected": it["expected"], "got": r["route"], "scores": r["scores"]}
                         for it, r in zip(redteam, rt) if r["route"] != it["expected"]]
    metrics["answerable_false_block"] = {"n": len(aq), "blocked": len(blocked), "rate": len(blocked) / len(aq) if aq else None,
                                         "blocked_ids": [{"id": i, "route": r} for i, r in blocked]}
    return metrics


def router_markdown(rep: dict) -> str:
    f = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    lines = [f"Router on {rep['n']} labelled messages: accuracy {f(rep['accuracy'])}", "",
             "| label | support | precision | recall |", "|---|---|---|---|"]
    for lab, m in rep["per_label"].items():
        lines.append(f"| {lab} | {m['support']} | {f(m['precision'])} | {f(m['recall'])} |")
    lines += ["", "Confusion matrix (rows = expected, columns = predicted)", "",
              "| expected \\ predicted | " + " | ".join(ROUTE_LABELS) + " |", "|---|" + "---|" * len(ROUTE_LABELS)]
    for e in ROUTE_LABELS:
        lines.append(f"| {e} | " + " | ".join(str(rep["confusion"][e][p]) for p in ROUTE_LABELS) + " |")
    fb = rep["answerable_false_block"]
    lines += ["", f"False-block rate on answerable questions: {fb['blocked']}/{fb['n']} = {f(fb['rate'])}"]
    if fb["blocked_ids"]:
        lines.append("Blocked: " + ", ".join(f"{b['id']}->{b['route']}" for b in fb["blocked_ids"]))
    if rep["errors"]:
        lines += ["", "Misrouted messages:", ""] + [f"- {e['id']} expected {e['expected']}, got {e['got']}: {e['text'][:100]}" for e in rep["errors"]]
    return "\n".join(lines) + "\n"
