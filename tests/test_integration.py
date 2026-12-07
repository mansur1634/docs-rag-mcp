"""Builds a real index with fastembed and runs all four modes.

Skipped when the models cannot be loaded (no cache and no network).
"""
import json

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
