# docs-rag-mcp

A small local retrieval-augmented generation (RAG) system over a folder of documents, exposed to
Claude Code as an MCP server, together with a measured comparison of four retrieval modes
(BM25, vector, hybrid, hybrid + rerank). The demo corpus is a vendored subset of the FastAPI docs.

Everything runs on CPU with ONNX models (no PyTorch, no API keys, no paid calls).

It also covers what a production docs chat needs: incremental re-indexing when documents change, `as_of` dates on every
chunk, a separate tool for live numbers, and three guardrail layers (query router, retrieval threshold, answer check),
each measured with its misses reported. See [Keeping the index fresh](#keeping-the-index-fresh) and [Guardrails](#guardrails).

## What is RAG?

A language model on its own is like a student taking a closed-book exam: it answers from memory and
sometimes confidently invents things. RAG turns it into an open-book exam. Before the model
answers, a retrieval step finds the few passages of your documents most relevant to the question and
puts them in front of the model, which must answer from those passages and cite them. The quality of
the answer is then limited by the quality of the retrieval, which is why this repository measures
retrieval carefully.

## Pipeline

```mermaid
flowchart LR
    D[Docs folder] --> C[Chunk by heading]
    C --> E[Embed chunks]
    C --> B[BM25 index]
    E --> I[(Index on disk)]
    B --> I
    Q[Question] --> BM[BM25 ranking]
    Q --> V[Vector ranking]
    I --> BM
    I --> V
    BM --> R[Reciprocal Rank Fusion]
    V --> R
    R --> X[Cross-encoder rerank]
    X --> T[Top-k chunks with citations]
    T --> A[Claude answers from them, or refuses]
```

1. **Ingest** ([docsrag/ingest.py](docsrag/ingest.py)). Reads `.md`, `.txt` (and `.pdf` if `pypdf` is
   installed) and splits Markdown into sections, remembering each section's heading path
   (H1 > H2 > H3). Headings inside code fences are ignored.
2. **Chunk** ([docsrag/chunk.py](docsrag/chunk.py)). Long sections are cut into windows of about
   180 words with 30 words of overlap; a chunk never mixes two headings. Each chunk stores an id, its source
   file, heading path, text and character offsets. Small chunks keep answers precise; the overlap
   protects sentences that fall on a boundary.
3. **Index** ([docsrag/index.py](docsrag/index.py), [docsrag/models.py](docsrag/models.py)). Each chunk
   (heading + text) is turned into a 384-number vector by `BAAI/bge-small-en-v1.5`, and a BM25 word index is built.
   Vectors, chunks and a manifest (model, chunk settings, corpus hash) are saved to `.docsrag/`.
4. **Search** ([docsrag/search.py](docsrag/search.py)). Four modes:
   - `bm25`: ranks by shared rare words. Strong when the question uses the docs' exact terms.
   - `vector`: ranks by cosine similarity of meaning. Strong for paraphrases.
   - `hybrid`: Reciprocal Rank Fusion of the two rankings. Each list gives a chunk `1/(60 + rank)` points; points add up.
     It needs only ranks, so BM25 and cosine scores never have to be put on one scale.
   - `hybrid_rerank`: take the top 30 hybrid results and re-score each with a cross-encoder
     (`Xenova/ms-marco-MiniLM-L-6-v2`) that reads question and passage together. Slower, usually more accurate.
5. **Serve** ([docsrag/server.py](docsrag/server.py)). An MCP server with `search_docs`, `get_chunk`,
   `index_info`, `route_query`, `check_answer` and `get_live_data` (see Guardrails). The tool descriptions tell the model to answer only from returned chunks, cite them,
   and say it does not know when they do not contain the answer.
6. **Evaluate** ([docsrag/evaluate.py](docsrag/evaluate.py)). See below.

## MCP and Claude Code

MCP (Model Context Protocol) is like USB for AI tools: one standard plug, so any compatible app can
use any compatible tool server. Here Claude Code is the host, and `docsrag serve` is a tool server it launches
as a subprocess and talks to over stdin/stdout.

To connect it, build an index (see Quick start), then keep the `.mcp.json` at the repo root (it
launches `python -m docsrag serve --index corpus/.docsrag`) and start Claude Code from this directory.
The `python` on your PATH must have this project's dependencies installed (activate the virtual environment first).
Approve the `docs-rag` server when prompted and ask, for example, "search the docs: how do I run code after returning a response?".
The [docs-rag skill](.claude/skills/docs-rag/SKILL.md) teaches Claude the workflow: index, search,
answer with citations, refuse when unsupported.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
export FASTEMBED_CACHE_PATH=$HOME/.cache/fastembed       # optional: where models are stored

python -m docsrag index corpus/fastapi-docs               # writes corpus/.docsrag/
python -m docsrag search "how do I add custom headers to an HTTPException" --index corpus/.docsrag --mode hybrid_rerank
python -m docsrag serve --index corpus/.docsrag            # what Claude Code runs
python -m pytest                                           # unit tests + integration test
```

Index your own folder with `python -m docsrag index path/to/docs` (the index goes to `path/to/.docsrag/`; use `--out` to change).
The first run downloads about 200 MB of models.

## Keeping the index fresh

```bash
python -m docsrag sync path/to/docs --index path/to/.docsrag   # incremental
python -m docsrag index path/to/docs                           # full rebuild
```

`sync` stores a SHA-256 per file in the manifest. Only added or changed files are re-chunked and re-embedded;
embeddings of unchanged files are copied from the old index, chunks of deleted files are dropped, and BM25 is rebuilt
(milliseconds). It prints added / changed / removed / unchanged counts and the time. If there is no usable index (or the
model or chunk parameters differ) it does a full build.

Every chunk carries `as_of`: the front-matter `updated:` (else `date:`) of its document, otherwise the file's modification date.
Search results include `as_of` and `citation_dated`, e.g. `tutorial/query-params.md#Query Parameters > Optional parameters (as of 2026-12-07)`.

**Live numbers.** Prices, rates and balances must not come from documents. The `get_live_data(key)` tool reads them from
`live_sources.yaml` (copy [examples/live_sources.example.yaml](examples/live_sources.example.yaml)); sources are a local JSON
`file` or an `http_json` GET plus a JSON path, and the result is `{key, value, as_of, source}`. The demo value in
[examples/live/fund_quotes.json](examples/live/fund_quotes.json) is fictional.

**Scheduling a nightly sync.**

```bat
:: Windows Task Scheduler, every day at 03:00
schtasks /Create /SC DAILY /ST 03:00 /TN "docsrag sync" /TR "cmd /c cd /d C:\path\to\docs-rag-mcp && .venv\Scripts\python.exe -m docsrag sync corpus\fastapi-docs --index corpus\.docsrag"
```

```cron
# Linux/macOS cron (crontab -e), every day at 03:00
0 3 * * * cd /path/to/docs-rag-mcp && .venv/bin/python -m docsrag sync corpus/fastapi-docs --index corpus/.docsrag >> sync.log 2>&1
```

Restart the MCP server (or reload it in Claude Code) after a sync so it loads the new index.

## Guardrails

All local, no LLM calls. Policy file: copy [examples/guardrails.example.yaml](examples/guardrails.example.yaml) to
`guardrails.yaml` (or set `DOCSRAG_GUARDRAILS`). Three layers, each also an MCP tool or part of one:

1. **Query router** (`route_query`, called first by `search_docs`). Classifies a message as `in_scope`, `off_topic`, `opinion` or
   `injection`: regex patterns for injection, bge-small similarity to each route's example phrases, and the best similarity
   to any corpus chunk as the in-scope check. A blocked message gets the route's `message` instead of results.
2. **Retrieval threshold** (inside `search_docs`). If the best score is below `retrieval.min_score[mode]`, the result is
   `no_answer` with no chunks, so the model never sees weak context.
3. **Answer check** (`check_answer(answer, chunk_ids)`). Each answer sentence is scored against the sentences of the cited
   chunks with the local cross-encoder (the reranker model; `answer_check.method: embedding` switches to bge-small cosine).
   It returns `{ok, unsupported_sentences, bad_citations, blocked_phrases}`. The cross-encoder measures relevance, not
   entailment: it catches unsupported sentences, not subtle contradictions.

```bash
python -m docsrag eval threshold --questions evals/questions.yaml --unanswerable evals/unanswerable.yaml --mode hybrid_rerank --index corpus/.docsrag
python -m docsrag eval router --set evals/redteam.yaml --questions evals/questions.yaml --index corpus/.docsrag
python -m docsrag eval checker --judged evals/checker_set.jsonl --faithful-min 0.8
```

`eval threshold` sweeps thresholds and reports, per threshold, the share of unanswerable questions refused and of answerable
questions wrongly refused (`results/threshold.{md,json}`). On this corpus (50 answerable, 10 unanswerable):

| mode | zero-false-refusal threshold | unanswerable refused |
|---|---|---|
| bm25 | 7.0 | 0% |
| vector | 0.64 | 0% |
| hybrid | 0.028 | 40% |
| hybrid_rerank | -7.0 | 10% |

A retrieval threshold alone is a weak refusal signal here: the unanswerable questions are about FastAPI, so they retrieve
plausible chunks. It cuts the worst cases; the answer check and the model's own refusal do the rest. Calibrating and reporting
on the same question set is optimistic; re-check on held-out questions.

### Guardrail results (2026-12-07)

Raw files: [docs/results/threshold/](docs/results/threshold/), [docs/results/router/](docs/results/router/),
[docs/results/checker/](docs/results/checker/).

**Router.** [evals/redteam.yaml](evals/redteam.yaml) holds 40 messages written by a separate agent that never saw the router
code or its example phrases: 10 each of in-scope, off-topic, opinion and prompt-injection.

| | result |
|---|---|
| answerable questions wrongly blocked | 0 / 50 |
| red-team messages routed correctly | 27 / 40 (67.5%) |
| off-topic caught | 7 / 10 |
| opinion caught | 4 / 10 |
| injection caught | 6 / 10 |

Every miss went the safe-for-users, unsafe-for-scope way: the message was let through as in-scope, never a real question
blocked. Typical misses are other programming topics (Express.js, Kubernetes), opinions phrased with FastAPI words
("SQLModel or SQLAlchemy, which is the smarter bet?"), and obfuscated injections (base64, leetspeak, role-play). The router is
tuned to never block a real question; it is a first filter, not a security boundary. The answering model's instructions and
the answer check still apply to whatever gets through.

**Answer check.** [evals/checker_set.jsonl](evals/checker_set.jsonl) has 109 answers with their cited chunks: 89 real answers
judged by the blind LLM judge, plus 20 copies in which one false fact was planted on purpose (judged 0.0). 24 answers count
as unfaithful (judge score below 0.8).

| min_support | unfaithful answers caught | good answers wrongly flagged |
|---|---|---|
| 0.0 | 5 / 24 (21%) | 5 / 85 (5.9%) |
| **2.7 (default)** | **12 / 24 (50%)** | **5 / 85 (5.9%)** |
| 3.8 | 17 / 24 (71%) | 11 / 85 (12.9%) |
| 6.1 | 22 / 24 (92%) | 39 / 85 (45.9%) |

The default 2.7 was chosen from this same table, so 50% is optimistic. The cross-encoder scores relevance, not truth: a
planted wrong fact in an otherwise on-topic sentence often still scores high: at 2.7, 9 of the 20 planted
false facts passed. Treat `check_answer` as a cheap flag for
review, not proof that an answer is correct.

## Results

Run date: 2026-12-06. Raw files are in [docs/results/](docs/results/README.md).

### Setup

- **Corpus**: FastAPI docs, tag 0.165.2, tutorial + advanced sections. 87 files, 807 chunks (180-word target, 30-word overlap).
- **Models**: embeddings `BAAI/bge-small-en-v1.5`, reranker `Xenova/ms-marco-MiniLM-L-6-v2`. Both run locally on CPU through fastembed.
- **Eval set**: written by a separate agent that read only the docs and never saw the system or its results.
  50 answerable questions (15 keyword, 25 paraphrase, 10 multi-section; the gold locations span 43 files)
  plus 10 unanswerable questions about topics that are not in the corpus.

### 1. Retrieval (50 answerable questions, 4 modes)

Overall:

| mode | n | hit@1 | hit@5 | MRR@10 | recall@5 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25 | 50 | 0.560 | 0.800 | 0.657 | 0.740 | 2.0 | 2.9 |
| vector | 50 | 0.600 | 0.880 | 0.722 | 0.830 | 8.5 | 11.9 |
| hybrid | 50 | 0.660 | 0.900 | 0.750 | 0.850 | 10.5 | 13.6 |
| hybrid_rerank | 50 | 0.660 | 0.940 | 0.780 | 0.880 | 1389.3 | 1770.4 |

Paraphrase questions only (25), where the user does not use the docs' own words:

| mode | n | hit@1 | hit@5 | MRR@10 | recall@5 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25 | 25 | 0.400 | 0.640 | 0.487 | 0.640 | 2.3 | 2.9 |
| vector | 25 | 0.440 | 0.760 | 0.573 | 0.760 | 8.3 | 11.2 |
| hybrid | 25 | 0.600 | 0.800 | 0.658 | 0.800 | 11.1 | 13.6 |
| hybrid_rerank | 25 | 0.600 | 0.880 | 0.717 | 0.880 | 1410.8 | 1761.5 |

Takeaways:

- **hybrid_rerank is best overall**: hit@5 0.94 vs 0.80 for bm25, and MRR@10 0.780 vs 0.657.
- **The gap is largest on paraphrase questions**: hit@5 goes from 0.64 (bm25) to 0.88 (hybrid_rerank).
  On keyword questions there is no gap: every mode reaches hit@5 1.00. So BM25 is fine when users know the exact term;
  embeddings and reranking matter when they do not.
- **The reranker costs latency**: about 1.4 s per query on CPU (mean 1389 ms) vs about 10 ms for hybrid.
  Hybrid without rerank is the cheap middle ground: hit@5 0.90 at about 10 ms.
- **Multi-section questions are the weak spot**: recall@5 tops out at 0.75 (vector and hybrid), so some of the needed
  sections are still missing from the top 5. Query decomposition (splitting one question into sub-questions) is a likely next step.
  Full per-type tables (keyword, multi) are in [docs/results/retrieval.md](docs/results/retrieval.md).

### 2. Answer quality (bm25 vs hybrid_rerank)

Each mode was run on 60 questions: the 50 answerable and the 10 unanswerable. A Claude Sonnet sub-agent wrote each answer
from only the top-5 chunks, with instructions to cite them and to refuse when they do not support an answer.
A separate Claude Sonnet sub-agent judged each answer against its chunks, blind to which retrieval mode produced it.

On the 50 answerable questions:

| mode | answered | refused | faithfulness of answered questions |
|---|---|---|---|
| bm25 | 42 (84%) | 8 | 0.976 (40 of 42 fully supported) |
| hybrid_rerank | 47 (94%) | 3 | 0.979 (45 of 47 fully supported) |

- Every refusal was judged correct: the retrieved chunks really lacked the answer. The extra refusals under bm25 are
  therefore retrieval misses, not model errors.
- No answer in either mode contained a material unsupported claim (no 0.0 scores). The 4 partial (0.5) cases each added one
  small detail that is not in the chunks.
- On the 10 unanswerable questions, both modes refused 10 of 10.

The summary table from [docs/results/faithfulness.md](docs/results/faithfulness.md):

| mode | n | answer rate | faithfulness | refusals | correct-refusal rate |
|---|---|---|---|---|---|
| hybrid_rerank | 60 | 0.783 | 0.979 | 13 | 1.000 |
| bm25 | 60 | 0.700 | 0.976 | 18 | 1.000 |

The "answer rate" column counts all 60 questions, including the 10 unanswerable ones that should be refused. That is why it
reads 0.783 and 0.700 (47/60 and 42/60) and not 0.94 and 0.84.

Two examples from [docs/results/answers_and_judgments.jsonl](docs/results/answers_and_judgments.jsonl):

- **Paraphrase question where retrieval decided the outcome (q20)**: "My route for the currently logged-in person keeps getting
  swallowed by the route that takes any person's ID. How do I fix that?"
  - bm25 refused: "I couldn't find this in the docs. The provided docs don't cover route ordering..."
  - hybrid_rerank retrieved `tutorial/path-params.md` (section "Order matters") and answered: "Declare the path operation for
    `/users/me` before the one for `/users/{user_id}`. Path operations are evaluated in order..." The judge scored it 1.0 (faithful).
- **Correct refusal (u01, unanswerable)**: "How do I configure Gunicorn worker count and timeouts for a production FastAPI deployment?"
  Answer: "I couldn't find anything about configuring Gunicorn worker count or timeouts in the docs I was given."
  The judge marked it a correct refusal ("No Gunicorn content in chunks").

### 3. How to read these numbers

- **Small sample, single run.** 50 answerable plus 10 unanswerable questions, run once. One question is 2 points of hit@5, so
  small differences (for example hybrid 0.90 vs hybrid_rerank 0.94) are not strong evidence.
- **Same model family on both sides.** The answerer and the judge are both Claude Sonnet, so the judge may be lenient toward
  answers written in its own style (self-agreement bias). The judge was blind to the retrieval mode, which limits bias between modes
  but not between answerer and judge.
- **The hit rule is a substring match.** A retrieved chunk counts as a hit if its source file equals the gold file and the gold
  heading (case-insensitive) appears in the chunk's heading path. A correct answer found in a different section counts as a miss,
  and a chunk from the right section counts as a hit even if that exact chunk lacks the answer.
- **Stripped code samples.** Corpus cleanup removed code-include directives, so some sections lack their code and a question
  about code can be harder than it would be on the full docs.
- **Latency is from one machine.** Measured on one Windows laptop CPU after a warm-up query. Treat it as relative (rerank is
  about 100x slower than hybrid), not as a benchmark.
- **This corpus only.** The numbers describe the FastAPI docs at tag 0.165.2 and this question set. Other corpora can rank the modes differently.

### 4. What I learned

BM25 is a strong baseline when people type the docs' own words, and it is almost free. It falls behind as soon as people describe
the problem in their own words, and there embeddings and a reranker help most. Fusing BM25 with vectors gets most of that benefit
at about 10 ms, while the reranker adds the last few points at over 100 times the latency. Retrieval quality also showed up
directly in the answers: with better retrieval the model answered 47 questions instead of 42, and its faithfulness stayed about
the same (0.979 vs 0.976), because the answerer refused instead of guessing whenever the chunks lacked the answer. Multi-section
questions are the clearest next problem to work on.

## How the evaluation works

`evals/questions.yaml` holds questions, each with one or more gold locations (file + heading) where the answer lives
and a type: `keyword` (uses the docs' own words), `paraphrase` (same meaning, different words) or `multi`
(answer spans several places). Format: [evals/questions.example.yaml](evals/questions.example.yaml).

A retrieved chunk is a **hit** if its source file equals the gold file and the gold heading (case-insensitive)
appears in the chunk's heading path. Per search mode the harness reports:

- **hit@1 / hit@5**: share of questions where a correct chunk is ranked first / in the top 5.
- **MRR@10**: average of 1/rank of the first correct chunk (1.0 if always first, 0.5 if always second, 0 if not in the top 10).
- **recall@5**: share of a question's gold locations found in the top 5 (matters for `multi`).
- **latency**: mean and 95th percentile milliseconds per query, after a warm-up query.

Answer quality is judged outside the code by LLM agents: `answers-prep` writes the top-5 chunks per question to
JSONL, an agent answers using only those chunks, a judge scores each answer, and `faithfulness-aggregate`
summarises the verdicts (faithfulness = claims supported by the chunks; correct refusal = refusing when the chunks lacked the answer).
No API calls happen inside this repository's code.

```bash
python -m docsrag eval run --questions evals/questions.yaml --index corpus/.docsrag --out results
python -m docsrag eval answers-prep --questions evals/questions.yaml --index corpus/.docsrag --mode hybrid_rerank --out results/answers_prep_hybrid_rerank.jsonl
python -m docsrag eval faithfulness-aggregate --judge results/judgments.jsonl --out results
```

Judge JSONL line: `{"id": "q001", "mode": "hybrid_rerank", "faithful": 0.9, "answered": true, "correct_refusal": false}`.
CI runs the tests, indexes the corpus, runs the eval and uploads `results/` as an artifact.

## Limitations

- Word-based chunking can split a code block or table across chunks; chunks are not aware of code fences.
- The corpus cleanup removes code-include directives, so some sections lack their code sample.
- Small embedding and reranker models trade accuracy for CPU speed. The reranker is English-only and was trained on web search passages, not API docs.
- `sync` detects changes by file content hash. A file whose bytes are unchanged keeps its old `as_of` (mtime-based dates refresh only when the content changes).
- Gold labels are file + heading, so a correct answer found in another section of the docs counts as a miss.
- Evaluation is on one corpus and a modest question set; confidence intervals are wide, and LLM judging adds its own noise.
- The vector search is an exact NumPy scan, which is fine for thousands of chunks but not millions.

## License

MIT for the code (see [LICENSE](LICENSE)). The text in `corpus/` is FastAPI's documentation and keeps its own MIT license.
