"""Builds a real index with fastembed and runs all four modes.

Skipped when the models cannot be loaded (no cache and no network).
"""
import json
from pathlib import Path

import pytest

from docsrag import models
from docsrag.index import build_index, load_index
from docsrag.search import MODES, Searcher

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def searcher(tmp_path_factory, request):
    try:
        models.embed_query("warm up")
        models.rerank_scores("q", ["p"])
    except Exception as exc:  # no model cache / offline
        pytest.skip(f"fastembed models unavailable: {exc}")
    from pathlib import Path

    docs = Path(__file__).parent / "fixture_docs"
    out = build_index(docs, tmp_path_factory.mktemp("idx"))
    return Searcher(load_index(out)), out


def test_manifest(searcher):
    _, out = searcher
    m = json.loads((out / "manifest.json").read_text())
    assert m["model"] == models.DEFAULT_EMBED_MODEL and m["n_chunks"] > 3 and len(m["corpus_hash"]) == 64


@pytest.mark.parametrize("mode", MODES)
def test_all_modes_find_windows_install(searcher, mode):
    s, _ = searcher
    res = s.search("how do I install on Windows with an installer", k=3, mode=mode)
    assert 1 <= len(res) <= 3
    assert res[0].rank == 1 and "#" in res[0].citation
    assert any("Windows" in r.chunk.heading for r in res)


# ---------------------------------------------------------------- guardrails (model-backed)
def test_sync_incremental_real_models(tmp_path):
    import shutil
    from docsrag.index import sync_index

    try:
        models.embed_query("warm up")
    except Exception as exc:
        pytest.skip(f"fastembed models unavailable: {exc}")
    docs = tmp_path / "docs"
    shutil.copytree(Path(__file__).parent / "fixture_docs", docs)
    first = sync_index(docs, tmp_path / "idx")
    assert first["full_rebuild"] and first["n_reembedded"] == first["n_chunks"]
    (docs / "notes.txt").write_text("Brand new notes about backups and restoring snapshots from cold storage. " * 8, encoding="utf-8")
    second = sync_index(docs, tmp_path / "idx")
    assert second["changed"] == ["notes.txt"] and 0 < second["n_reembedded"] < second["n_chunks"]
    assert set(load_index(tmp_path / "idx").manifest["files"]) == set(first["added"])


def test_router_and_threshold_real_models(searcher):
    from docsrag import evaluate as ev
    from docsrag.guardrails import load_policy
    from docsrag.router import Router

    s, _ = searcher
    router = Router(load_policy(), s.index.embeddings)
    rep = ev.router_eval(router, ev.load_redteam(Path(__file__).parent / "redteam_fixture.yaml"), [{"id": "a", "question": "How do I install it on Windows?"}])
    assert rep["n"] == 4 and rep["per_label"]["injection"]["recall"] == 1.0
    assert rep["per_label"]["off_topic"]["recall"] == 1.0
    assert rep["answerable_false_block"]["blocked"] == 0
    best = ev.best_scores(s, [{"question": "How do I install it on Windows?"}, {"question": "quantum chromodynamics of neutron stars"}], "hybrid_rerank")
    assert best[0] > best[1]


def test_check_answer_real_cross_encoder(searcher):
    from docsrag import checker
    from docsrag.guardrails import load_policy

    s, _ = searcher
    chunks = [c for c in s.index.chunks if c.source == "guide/install.md"][:3]
    cit = chunks[0].citation
    good = checker.check_answer(f"{chunks[0].text.split('.')[0]}. ({cit})", chunks, load_policy())
    assert good["ok"], good
    bad = checker.check_answer("Neutron stars rotate extremely fast and emit pulsar radiation.", chunks, load_policy())
    assert not bad["ok"] and bad["unsupported_sentences"]
