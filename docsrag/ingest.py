"""Stage 1 - ingest: read files and split them into heading-scoped sections.

Why sections?  A document is a tree (H1 > H2 > H3).  If we remember *which heading
a piece of text lives under*, we can (a) show a precise citation such as
``tutorial/body.md#Request Body > Declare it as a parameter`` and (b) give the
retrieval models extra context, because a heading like "Path Parameters" is a very
strong hint about what the paragraph below it is about.

Supported formats: Markdown (.md/.markdown), plain text (.txt) and, if ``pypdf``
is installed, PDF (.pdf; one section per page).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
SUPPORTED = {".md", ".markdown", ".txt", ".pdf"}


@dataclass(frozen=True)
class Section:
    """A run of body text under one heading path.

    ``start``/``end`` are character offsets of ``text`` inside the source file
    (for PDFs: inside the extracted text of that page).
    """

    source: str  # path relative to the docs folder, always with "/" separators
    heading_path: tuple[str, ...]
    text: str
    start: int
    end: int


def parse_markdown(source: str, content: str) -> list[Section]:
    """Split Markdown into sections, tracking the H1 > H2 > H3 stack.

    Lines starting with ``#`` inside fenced code blocks (``` or ~~~) are code
    comments, not headings, so we track fence state.  Headings with no body text
    (e.g. a chapter title directly followed by a sub-heading) produce no section.
    """
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, title)
    default = (Path(source).stem,)  # path for text that appears before any heading
    in_fence = False
    body_start = 0
    current_path: tuple[str, ...] = default

    def flush(end: int) -> None:
        raw = content[body_start:end]
        stripped = raw.strip()
        if not stripped:
            return
        lead = len(raw) - len(raw.lstrip())
        start = body_start + lead
        sections.append(Section(source, current_path, stripped, start, start + len(stripped)))

    pos = 0
    for line in content.splitlines(keepends=True):
        line_end = pos + len(line)
        if FENCE_RE.match(line):
            in_fence = not in_fence
        m = None if in_fence else HEADING_RE.match(line.rstrip("\r\n"))
        if m:
            flush(pos)
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_path = tuple(t for _, t in stack)
            body_start = line_end
        pos = line_end
    flush(len(content))
    return sections


def parse_text(source: str, content: str) -> list[Section]:
    stripped = content.strip()
    if not stripped:
        return []
    start = content.index(stripped[0])
    return [Section(source, (Path(source).stem,), stripped, start, start + len(stripped))]


def parse_pdf(source: str, path: Path) -> list[Section]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("PDF support needs `pip install pypdf`") from exc
    out = []
    for i, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            out.append(Section(source, (Path(source).stem, f"page {i}"), text, 0, len(text)))
    return out


def list_files(docs_dir: Path) -> list[Path]:
    """All supported files under ``docs_dir``, sorted for deterministic output."""
    return sorted(p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)


def load_sections(docs_dir: str | Path) -> list[Section]:
    docs_dir = Path(docs_dir)
    sections: list[Section] = []
    for path in list_files(docs_dir):
        source = path.relative_to(docs_dir).as_posix()
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            sections.extend(parse_pdf(source, path))
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        if suffix == ".txt":
            sections.extend(parse_text(source, content))
        else:
            sections.extend(parse_markdown(source, content))
    return sections
