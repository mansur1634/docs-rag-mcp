"""Command line: ``python -m docsrag <command>``.

    index <docs_dir> [--out DIR]          build and save an index (full rebuild)
    sync <docs_dir> [--index DIR]         incremental update: only added/changed files are re-embedded
    search "<query>" --index DIR [--mode] try a query
    serve --index DIR                     start the MCP server (stdio)
    eval run|answers-prep|faithfulness-aggregate|threshold|router|checker ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from docsrag.search import MODES


def _index_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--index", default=os.environ.get("DOCSRAG_INDEX", ".docsrag"), help="index directory (default $DOCSRAG_INDEX or ./.docsrag)")


def _searcher(index_dir: str):
    from docsrag.index import load_index
    from docsrag.search import Searcher

    return Searcher(load_index(index_dir))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="docsrag", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="build an index over a docs folder")
    p.add_argument("docs_dir")
    p.add_argument("--out", help="index dir (default: <docs_dir>/../.docsrag)")
    p.add_argument("--target-words", type=int, default=180)
    p.add_argument("--overlap-words", type=int, default=30)
    p.add_argument("--min-words", type=int, default=40)

    p = sub.add_parser("sync", help="incrementally update an index (re-embed only added/changed files)")
    p.add_argument("docs_dir")
    p.add_argument("--index", help="index dir (default: <docs_dir>/../.docsrag)")

    p = sub.add_parser("search", help="search an index")
    p.add_argument("query")
    p.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    _index_arg(p)

    p = sub.add_parser("serve", help="run the MCP server over stdio")
    _index_arg(p)

    e = sub.add_parser("eval", help="evaluation tools").add_subparsers(dest="eval_cmd", required=True)
    p = e.add_parser("run", help="measure hit@k / MRR / latency for each mode")
    p.add_argument("--questions", required=True)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--out", default="results")
    _index_arg(p)

    p = e.add_parser("answers-prep", help="dump top-5 chunks per question to JSONL for answer generation")
    p.add_argument("--questions", required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--out", required=True, help="output .jsonl path")
    p.add_argument("-k", type=int, default=5)
    _index_arg(p)

    p = e.add_parser("threshold", help="sweep retrieval-score thresholds; write results/threshold.{md,json}")
    p.add_argument("--questions", required=True, help="answerable questions YAML")
    p.add_argument("--unanswerable", required=True, help="unanswerable questions YAML")
    p.add_argument("--mode", nargs="+", choices=MODES, default=["hybrid_rerank"])
    p.add_argument("--out", default="results")
    _index_arg(p)

    p = e.add_parser("router", help="precision/recall of the query router on a labelled set; write results/router.{md,json}")
    p.add_argument("--set", required=True, help="YAML list of {id, text, expected}")
    p.add_argument("--questions", default="evals/questions.yaml", help="answerable questions (all expected in_scope) for the false-block rate")
    p.add_argument("--policy", help="guardrails.yaml (default: $DOCSRAG_GUARDRAILS, ./guardrails.yaml, built-in defaults)")
    p.add_argument("--out", default="results")
    _index_arg(p)

    p = e.add_parser("checker", help="agreement of check_answer with judged answers; write results/checker.{md,json}")
    p.add_argument("--judged", required=True, help='JSONL of {task_id, answer, refused, chunks:[{chunk_id,citation,text}], faithful}')
    p.add_argument("--faithful-min", type=float, default=0.8, help="judge counts faithful >= this as OK")
    p.add_argument("--policy")
    p.add_argument("--out", default="results")

    p = e.add_parser("faithfulness-aggregate", help="summarise judge verdicts JSONL")
    p.add_argument("--judge", required=True, help="JSONL of {id, mode, faithful, answered, correct_refusal}")
    p.add_argument("--out", default="results")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.cmd == "index":
        from docsrag.chunk import ChunkParams
        from docsrag.index import build_index

        params = ChunkParams(args.target_words, args.overlap_words, args.min_words)
        out = build_index(args.docs_dir, args.out, params)
        m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        print(f"indexed {m['n_files']} files -> {m['n_chunks']} chunks in {m['build_seconds']}s -> {out}")

    elif args.cmd == "sync":
        from docsrag.index import sync_index

        r = sync_index(args.docs_dir, args.index)
        kind = "full build (no usable index)" if r["full_rebuild"] else "incremental"
        print(f"sync [{kind}]: {len(r['added'])} added, {len(r['changed'])} changed, {len(r['removed'])} removed, "
              f"{len(r['unchanged'])} unchanged; re-embedded {r['n_reembedded']} chunks, {r['n_chunks']} total, {r['seconds']}s")
        for label in ("added", "changed", "removed"):
            for p_ in r[label]:
                print(f"  {label}: {p_}")

    elif args.cmd == "search":
        s = _searcher(args.index)
        t0 = time.perf_counter()
        res = s.search(args.query, k=args.k, mode=args.mode)
        ms = (time.perf_counter() - t0) * 1000
        if args.json:
            print(json.dumps([r.to_dict() for r in res], indent=2))
        else:
            for r in res:
                snippet = " ".join(r.chunk.text.split())[:160]
                print(f"{r.rank}. [{r.score:.4f}] {r.chunk.citation_dated}\n   {snippet}...")
            print(f"({args.mode}, {ms:.0f} ms)")

    elif args.cmd == "serve":
        from docsrag.server import serve

        serve(args.index)

    elif args.cmd == "eval":
        from docsrag import evaluate as ev

        if args.eval_cmd == "run":
            report = ev.run_eval(_searcher(args.index), ev.load_questions(args.questions), args.modes)
            jp, mp = ev.write_report(report, args.out)
            print(mp.read_text(encoding="utf-8"))
            print(f"wrote {jp} and {mp}")
        elif args.eval_cmd == "answers-prep":
            n = ev.answers_prep(_searcher(args.index), ev.load_questions(args.questions, allow_unanswerable=True), args.mode, args.out, args.k)
            print(f"wrote {n} questions to {args.out}")
        elif args.eval_cmd == "threshold":
            rep = ev.threshold_eval(_searcher(args.index), ev.load_questions(args.questions), ev.load_unanswerable(args.unanswerable), args.mode)
            md = ev.threshold_markdown(rep)
            jp, mp = ev.write_named(rep, md, args.out, "threshold")
            print(md)
            print(f"wrote {jp} and {mp}")
        elif args.eval_cmd == "router":
            from docsrag.guardrails import load_policy
            from docsrag.index import load_index
            from docsrag.router import Router

            router = Router(load_policy(args.policy), load_index(args.index).embeddings)
            rep = ev.router_eval(router, ev.load_redteam(args.set), ev.load_questions(args.questions))
            md = ev.router_markdown(rep)
            jp, mp = ev.write_named(rep, md, args.out, "router")
            print(md)
            print(f"wrote {jp} and {mp}")
        elif args.eval_cmd == "checker":
            from docsrag import checker as ck
            from docsrag.guardrails import load_policy

            rep = ck.eval_checker(ck.load_judged(args.judged), load_policy(args.policy), faithful_min=args.faithful_min)
            md = ck.checker_markdown(rep)
            jp, mp = ev.write_named(rep, md, args.out, "checker")
            print(md)
            print(f"wrote {jp} and {mp}")
        elif args.eval_cmd == "faithfulness-aggregate":
            summary = ev.faithfulness_aggregate(args.judge)
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "faithfulness.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            md = ev.faithfulness_markdown(summary)
            (out / "faithfulness.md").write_text(md, encoding="utf-8")
            print(md)


if __name__ == "__main__":
    sys.exit(main())
