"""Stage 3 - index: build and persist the two search structures.

* BM25 (lexical): scores chunks by shared rare words with the query.  It is rebuilt
  from ``chunks.jsonl`` every time an index is loaded (takes milliseconds), so only
  the chunk texts need to be stored.
* Embedding matrix (semantic): one L2-normalised vector per chunk, stored as
  ``embeddings.npy`` (float32, shape ``(n_chunks, dim)``).

On disk (default ``<docs_dir>/../.docsrag/``)::

    chunks.jsonl     one JSON chunk per line (id, source, heading_path, text, offsets)
    embeddings.npy   row i is the vector of line i in chunks.jsonl
    manifest.json    model name, chunk parameters, corpus hash, per-file content hashes,
                     counts, timestamp

The *corpus hash* (SHA-256 over every file's relative path and bytes) lets you
tell whether an existing index still matches the docs folder.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from docsrag.chunk import Chunk, ChunkParams, chunk_sections
from docsrag.ingest import list_files, load_file_sections, load_sections
from docsrag.models import DEFAULT_EMBED_MODEL, embed_documents

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens (underscores kept so ``response_model`` stays one token)."""
    return TOKEN_RE.findall(text.lower())


def corpus_hash(docs_dir: str | Path) -> str:
    docs_dir = Path(docs_dir)
    h = hashlib.sha256()
    for p in list_files(docs_dir):
        h.update(p.relative_to(docs_dir).as_posix().encode())
        h.update(b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def default_index_dir(docs_dir: str | Path) -> Path:
    return Path(docs_dir).resolve().parent / ".docsrag"


@dataclass
class Index:
    chunks: list[Chunk]
    embeddings: np.ndarray
    manifest: dict
    bm25: BM25Okapi

    @property
    def by_id(self) -> dict[str, Chunk]:
        return {c.id: c for c in self.chunks}


def make_bm25(chunks: list[Chunk]) -> BM25Okapi:
    return BM25Okapi([tokenize(c.index_text) for c in chunks])


def file_hashes(docs_dir: Path) -> dict[str, str]:
    """``{relative path: sha256 of the file bytes}`` for every supported file."""
    return {p.relative_to(docs_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in list_files(docs_dir)}


def _write_index(index_dir: Path, chunks: list[Chunk], embeddings: np.ndarray, docs_dir: Path,
                 params: ChunkParams, model: str, hashes: dict[str, str], seconds: float) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    with (index_dir / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    np.save(index_dir / "embeddings.npy", embeddings)
    manifest = {
        "model": model,
        "chunk_params": params.to_dict(),
        "corpus_hash": corpus_hash(docs_dir),
        "files": hashes,
        "n_files": len({c.source for c in chunks}),
        "n_chunks": len(chunks),
        "dim": int(embeddings.shape[1]),
        "build_seconds": round(seconds, 2),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def build_index(
    docs_dir: str | Path,
    index_dir: str | Path | None = None,
    params: ChunkParams | None = None,
    model: str = DEFAULT_EMBED_MODEL,
) -> Path:
    """Full rebuild: chunk and embed every file."""
    docs_dir = Path(docs_dir)
    params = params or ChunkParams()
    index_dir = Path(index_dir) if index_dir else default_index_dir(docs_dir)
    t0 = time.perf_counter()
    sections = load_sections(docs_dir)
    chunks = chunk_sections(sections, params)
    if not chunks:
        raise ValueError(f"no indexable text found in {docs_dir}")
    embeddings = embed_documents([c.index_text for c in chunks], model)
    _write_index(index_dir, chunks, embeddings, docs_dir, params, model, file_hashes(docs_dir), time.perf_counter() - t0)
    return index_dir


def diff_files(old: dict[str, str], new: dict[str, str]) -> dict[str, list[str]]:
    """Compare two ``{path: hash}`` maps -> sorted lists of added / changed / removed / unchanged paths."""
    return {
        "added": sorted(p for p in new if p not in old),
        "changed": sorted(p for p in new if p in old and old[p] != new[p]),
        "removed": sorted(p for p in old if p not in new),
        "unchanged": sorted(p for p in new if p in old and old[p] == new[p]),
    }


def sync_index(
    docs_dir: str | Path,
    index_dir: str | Path | None = None,
    params: ChunkParams | None = None,
    model: str = DEFAULT_EMBED_MODEL,
    embed_fn=embed_documents,
) -> dict:
    """Incremental update: re-chunk and re-embed only added/changed files.

    Chunks and embedding rows of unchanged files are copied from the existing index
    (no model call); chunks of removed files are dropped; BM25 is rebuilt on load.
    Falls back to treating every file as new when there is no usable index (missing,
    different embedding model/chunk parameters, or an old manifest without file hashes).
    Returns ``{added, changed, removed, unchanged: [paths], n_chunks, n_reembedded, seconds, full_rebuild}``.
    """
    docs_dir = Path(docs_dir)
    index_dir = Path(index_dir) if index_dir else default_index_dir(docs_dir)
    t0 = time.perf_counter()
    new_hashes = file_hashes(docs_dir)

    old: Index | None = None
    try:
        old = load_index(index_dir)
    except FileNotFoundError:
        pass
    if old is not None:
        m = old.manifest
        if "files" not in m or m.get("model") != model or (params is not None and m.get("chunk_params") != params.to_dict()):
            old = None
    if old is not None and params is None:
        params = ChunkParams(**old.manifest["chunk_params"])
    params = params or ChunkParams()

    old_hashes = old.manifest["files"] if old else {}
    diff = diff_files(old_hashes, new_hashes)

    kept: dict[str, list[tuple[Chunk, np.ndarray]]] = {}
    if old is not None:
        keep_set = set(diff["unchanged"])
        for c, vec in zip(old.chunks, old.embeddings):
            if c.source in keep_set:
                kept.setdefault(c.source, []).append((c, vec))

    fresh_chunks: list[Chunk] = []
    for rel in diff["added"] + diff["changed"]:
        sections = load_file_sections(docs_dir, docs_dir / rel)
        fresh_chunks.extend(chunk_sections(sections, params))
    fresh_vecs = embed_fn([c.index_text for c in fresh_chunks], model) if fresh_chunks else None
    fresh: dict[str, list[tuple[Chunk, np.ndarray]]] = {}
    for i, c in enumerate(fresh_chunks):
        fresh.setdefault(c.source, []).append((c, fresh_vecs[i]))

    chunks: list[Chunk] = []
    rows: list[np.ndarray] = []
    for rel in sorted(new_hashes):  # deterministic order, same as a full build
        for c, vec in kept.get(rel, []) + fresh.get(rel, []):
            chunks.append(c)
            rows.append(vec)
    if not chunks:
        raise ValueError(f"no indexable text found in {docs_dir}")
    embeddings = np.vstack(rows).astype(np.float32)
    seconds = time.perf_counter() - t0
    _write_index(index_dir, chunks, embeddings, docs_dir, params, model, new_hashes, seconds)
    return {**diff, "n_chunks": len(chunks), "n_reembedded": len(fresh_chunks),
            "seconds": round(seconds, 2), "full_rebuild": old is None}


def load_index(index_dir: str | Path) -> Index:
    index_dir = Path(index_dir)
    if not (index_dir / "manifest.json").exists():
        raise FileNotFoundError(f"no index at {index_dir}; run `python -m docsrag index <docs_dir>` first")
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    with (index_dir / "chunks.jsonl").open(encoding="utf-8") as f:
        chunks = [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
    embeddings = np.load(index_dir / "embeddings.npy")
    if len(chunks) != embeddings.shape[0]:
        raise ValueError("index is corrupt: chunk count != embedding rows")
    return Index(chunks, embeddings, manifest, make_bm25(chunks))
