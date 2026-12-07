"""Stage 2 - chunk: cut sections into retrieval-sized pieces.

Design choices (and why):

* Heading-aware.  We never merge text from two different headings into one chunk.
  Each chunk therefore has exactly one heading path, which makes citations precise
  and keeps a chunk about one topic.
* Size is measured in *words*, not tokens.  It needs no tokenizer, is easy to
  reason about, and ~180 words is roughly 250-300 tokens, comfortably below the
  512-token input limit of the embedding model while still big enough to hold a
  full explanation plus a code sample.
* Overlap.  When a long section must be split, consecutive chunks share ~30 words
  so a sentence cut at a boundary still appears whole in one of the chunks.
* No tiny tails.  If the leftover after a window would be shorter than
  ``min_words`` it is absorbed into the last chunk instead of becoming a fragment.
* Offsets.  ``chunk.text == file_text[start:end]`` for Markdown/text files, so a
  chunk can always be located exactly in its source.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from docsrag.ingest import Section

WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class ChunkParams:
    target_words: int = 180
    overlap_words: int = 30
    min_words: int = 40

    def __post_init__(self) -> None:
        if self.overlap_words >= self.target_words:
            raise ValueError("overlap_words must be smaller than target_words")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    heading_path: tuple[str, ...]
    text: str
    start: int
    end: int
    as_of: str = ""  # ISO date the source document was last updated

    @property
    def heading(self) -> str:
        return " > ".join(self.heading_path)

    @property
    def citation(self) -> str:
        """Citation string ``path#H1 > H2 > H3``."""
        return f"{self.source}#{self.heading}"

    @property
    def citation_dated(self) -> str:
        """Citation with freshness: ``path#heading (as of 2026-11-01)``."""
        return f"{self.citation} (as of {self.as_of})" if self.as_of else self.citation

    @property
    def index_text(self) -> str:
        """Text shown to BM25, the embedder and the reranker: heading context + body."""
        return f"{self.heading}\n{self.text}"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "heading_path": list(self.heading_path),
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "as_of": self.as_of,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(d["id"], d["source"], tuple(d["heading_path"]), d["text"], d["start"], d["end"], d.get("as_of", ""))


def chunk_section(section: Section, params: ChunkParams) -> list[tuple[str, int, int]]:
    """Return (text, start, end) windows for one section."""
    words = list(WORD_RE.finditer(section.text))
    n = len(words)
    windows: list[tuple[int, int]] = []
    i = 0
    while True:
        j = min(i + params.target_words, n)
        if n - j < params.min_words:  # absorb a tiny tail
            j = n
        windows.append((i, j))
        if j >= n:
            break
        i = j - params.overlap_words
    out = []
    for i, j in windows:
        a, b = words[i].start(), words[j - 1].end()
        out.append((section.text[a:b], section.start + a, section.start + b))
    return out


def chunk_sections(sections: list[Section], params: ChunkParams | None = None) -> list[Chunk]:
    params = params or ChunkParams()
    counters: dict[str, int] = {}
    chunks: list[Chunk] = []
    for sec in sections:
        for text, start, end in chunk_section(sec, params):
            k = counters.get(sec.source, 0)
            counters[sec.source] = k + 1
            chunks.append(Chunk(f"{sec.source}::{k}", sec.source, sec.heading_path, text, start, end, sec.as_of))
    return chunks
