# Results files

Output of the evaluation run on 2026-12-06 (FastAPI docs tag 0.165.2, 87 files, 807 chunks). The summary and interpretation are in the
[main README](../../README.md#results).

- `retrieval.md`: retrieval metrics per search mode (bm25, vector, hybrid, hybrid_rerank), overall and per question type
  (keyword, multi, paraphrase). Columns: n, hit@1, hit@5, MRR@10, recall@5, mean and p95 latency in ms.
- `retrieval.json`: the same numbers in machine-readable form.
- `faithfulness.md`: one table per mode (bm25, hybrid_rerank) over 60 questions (50 answerable + 10 unanswerable): n, answer rate
  (counts the unanswerable questions too), faithfulness (mean score over answered questions), refusals, correct-refusal rate.
- `faithfulness.json`: the same numbers as JSON (`n`, `answer_rate`, `faithfulness`, `refusals`, `correct_refusal_rate` per mode).
- `answers_and_judgments.jsonl`: one line per question and mode (120 lines). Fields:
  - `question_id`: question id (`q..` answerable, `u..` unanswerable).
  - `mode`: retrieval mode used (`bm25` or `hybrid_rerank`).
  - `type`: `keyword`, `paraphrase`, `multi` or `unanswerable`.
  - `question`: question text.
  - `citations_retrieved`: the top-5 chunks given to the answerer, as `file#heading path`.
  - `answer`: the answer written from only those chunks (or a refusal).
  - `refused`: true if the answerer said it could not find the answer.
  - `judge`: verdict from a separate, mode-blind judge: `faithful` (1.0 fully supported, 0.5 one small unsupported detail, 0.0 material unsupported claim; refusals are scored 1.0 and not counted in the faithfulness average), `correct_refusal` (true/false for refusals, null otherwise), `chunks_contain_answer` (did the chunks hold the answer), `note` (short reason).

Guardrail results, run 2026-12-07 (summary in the [main README](../../README.md#guardrail-results-2026-12-07)):

- `threshold/threshold.{md,json}`: retrieval-threshold sweep per mode: share of unanswerable questions refused and of answerable
  questions wrongly refused at each threshold.
- `router/router.{md,json}`: query router on the 40 blind red-team messages in `evals/redteam.yaml` (per-label precision and
  recall, confusion matrix, misrouted messages) and the false-block rate on the 50 answerable questions.
- `checker/checker.{md,json}`: `check_answer` against the judge on `evals/checker_set.jsonl` (89 judged answers + 20 answers with
  one planted false fact), swept over `min_support`.
