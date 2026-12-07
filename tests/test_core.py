import json

import numpy as np
import pytest

from docsrag.chunk import Chunk, ChunkParams, chunk_sections
from docsrag.evaluate import (faithfulness_aggregate, first_hit_rank, gold_recall, is_hit,
                              load_questions, summarise)
from docsrag.index import corpus_hash, make_bm25, tokenize
from docsrag.ingest import load_sections, parse_markdown
from docsrag.search import rrf_fuse


def mk(source="a.md", path=("A", "B"), cid="a.md::0"):
    return Chunk(cid, source, path, "text", 0, 4)


# ---- ingest
def test_heading_paths_and_code_fence(fixture_docs):
    secs = {s.heading_path: s for s in load_sections(fixture_docs) if s.source == "guide/install.md"}
    assert ("install",) in secs  # preamble before first heading
    assert ("Installation", "Windows") in secs
    assert ("Installation", "Windows", "Troubleshooting") in secs
    # "# this is a comment" inside a fence must stay body text, not become a heading
    assert "# this is a comment" in secs[("Installation", "Windows")].text


def test_heading_with_no_body_makes_no_section():
    secs = parse_markdown("x.md", "# Title\n\n## Sub\n\nbody\n")
    assert [s.heading_path for s in secs] == [("Title", "Sub")]


def test_txt_loaded(fixture_docs):
    assert any(s.source == "notes.txt" for s in load_sections(fixture_docs))


# ---- chunking
def test_offsets_reproduce_text(fixture_docs):
    chunks = chunk_sections(load_sections(fixture_docs), ChunkParams(50, 10, 15))
    for c in chunks:
        raw = (fixture_docs / c.source).read_text(encoding="utf-8")
        assert raw[c.start:c.end] == c.text


def test_long_section_split_with_overlap(fixture_docs):
    p = ChunkParams(target_words=100, overlap_words=20, min_words=30)
    chunks = [c for c in chunk_sections(load_sections(fixture_docs), p) if c.source == "guide/long.md"]
    assert len(chunks) > 1
    assert all(c.heading_path == ("Long", "Body") for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-20:] == second[:20]  # overlap
    assert len(chunks[-1].text.split()) >= 30  # no tiny tail
    assert len({c.id for c in chunks}) == len(chunks)


def test_params_validation():
    with pytest.raises(ValueError):
        ChunkParams(target_words=10, overlap_words=10)


# ---- bm25 / tokenizer
def test_bm25_prefers_matching_chunk():
    # BM25's IDF is 0 for a term present in half of a 2-doc corpus, so use 3 docs
    chunks = [mk(cid=str(i)) for i in range(3)]
    for c, t in zip(chunks, ["cats purr softly", "dogs bark loudly", "birds sing"]):
        object.__setattr__(c, "text", t)
    scores = make_bm25(chunks).get_scores(tokenize("cats"))
    assert scores[0] > scores[1]


def test_tokenize_keeps_underscores():
    assert tokenize("Use response_model=Item!") == ["use", "response_model", "item"]


# ---- RRF
def test_rrf_math():
    fused = dict(rrf_fuse([[1, 2, 3], [3, 2, 1]], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 63)
    assert fused[2] == pytest.approx(2 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_rewards_agreement():
    # item 9 is #2 in both lists and beats items that are #1 in only one list
    order = [i for i, _ in rrf_fuse([[1, 9], [2, 9]])]
    assert order[0] == 9


def test_rrf_deterministic_ties():
    assert [i for i, _ in rrf_fuse([[5], [3]])] == [3, 5]


# ---- hit / metric math
def test_hit_rule():
    c = mk("tutorial/x.md", ("Title", "Optional Parameters"))
    assert is_hit(c, {"source": "tutorial/x.md", "heading": "optional parameters"})
    assert not is_hit(c, {"source": "tutorial/y.md", "heading": "Optional"})
    assert not is_hit(c, {"source": "tutorial/x.md", "heading": "Required"})
    assert is_hit(c, {"source": "tutorial/x.md"})  # no heading = whole file


def test_ranks_and_recall():
    chunks = [mk("a.md", ("H1",)), mk("b.md", ("H2",)), mk("c.md", ("H3",))]
    golds = [{"source": "b.md", "heading": "H2"}, {"source": "z.md", "heading": "Q"}]
    assert first_hit_rank(chunks, golds) == 2
    assert first_hit_rank(chunks, [{"source": "q.md"}]) is None
    assert gold_recall(chunks, golds) == 0.5


def test_summarise_metrics():
    rows = [
        {"rank": 1, "recall5": 1.0, "ms": 10},
        {"rank": 4, "recall5": 1.0, "ms": 20},
        {"rank": None, "recall5": 0.0, "ms": 30},
        {"rank": 8, "recall5": 0.0, "ms": 40},
    ]
    s = summarise(rows)
    assert s["hit@1"] == 0.25
    assert s["hit@5"] == 0.5
    assert s["mrr@10"] == pytest.approx((1 + 1 / 4 + 0 + 1 / 8) / 4)
    assert s["latency_mean_ms"] == 25
    assert s["latency_p95_ms"] == pytest.approx(np.percentile([10, 20, 30, 40], 95))


# ---- citation / manifest hash
def test_citation_format():
    assert mk("tutorial/body.md", ("Request Body", "Create")).citation == "tutorial/body.md#Request Body > Create"


def test_corpus_hash_changes(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nhello")
    h1 = corpus_hash(tmp_path)
    assert corpus_hash(tmp_path) == h1
    (tmp_path / "a.md").write_text("# A\n\nhello!")
    assert corpus_hash(tmp_path) != h1
    (tmp_path / "a.md").write_text("# A\n\nhello")
    (tmp_path / "b.txt").write_text("x")
    assert corpus_hash(tmp_path) != h1


# ---- questions / faithfulness
def test_load_example_questions():
    qs = load_questions("evals/questions.example.yaml")
    assert len(qs) == 5 and {q["type"] for q in qs} == {"keyword", "paraphrase", "multi"}


def test_bad_question_type(tmp_path):
    f = tmp_path / "q.yaml"
    f.write_text("- {id: a, question: q, type: weird, gold: [{source: x.md}]}")
    with pytest.raises(ValueError):
        load_questions(f)


def test_faithfulness_aggregate(tmp_path):
    rows = [
        {"id": "1", "mode": "m", "faithful": 1.0, "answered": True, "correct_refusal": False},
        {"id": "2", "mode": "m", "faithful": 0.5, "answered": True, "correct_refusal": False},
        {"id": "3", "mode": "m", "faithful": 0.0, "answered": False, "correct_refusal": True},
        {"id": "4", "mode": "m", "faithful": 0.0, "answered": False, "correct_refusal": False},
    ]
    p = tmp_path / "j.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    s = faithfulness_aggregate(p)["m"]
    assert s["answer_rate"] == 0.5 and s["faithfulness"] == 0.75
    assert s["refusals"] == 2 and s["correct_refusal_rate"] == 0.5
