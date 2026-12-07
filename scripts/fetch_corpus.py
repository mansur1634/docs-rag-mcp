"""Reproduce corpus/fastapi-docs/ from the pinned FastAPI release.

Usage:  python scripts/fetch_corpus.py [--out corpus/fastapi-docs] [--tag 0.165.2]

Downloads the GitHub tarball of the tag (one HTTP request), keeps the English
markdown under docs/en/docs/tutorial/ and docs/en/docs/advanced/, copies the
upstream LICENSE, and applies the small cleanups listed in corpus/README.md.
"""
from __future__ import annotations

import argparse
import io
import re
import tarfile

import requests  # uses certifi's CA bundle, more robust than urllib on Windows
from pathlib import Path

TAG = "0.165.2"
KEEP_PREFIXES = ("docs/en/docs/tutorial/", "docs/en/docs/advanced/")

# --- cleanups (documented in corpus/README.md) -------------------------------
# 1. `{* ../../docs_src/x.py hl[1] *}` include directives pull in code files that
#    are NOT part of the vendored text. As bare directives they are pure noise
#    for retrieval, so we drop those lines.
INCLUDE_RE = re.compile(r"^\s*\{\*.*?\*\}\s*$")
# 2. MkDocs-Material tab / admonition fences such as `/// tip`, `///`, `//// tab | Python 3.9+`
#    are markup only; the text inside is kept, the fence line is removed
#    (the admonition title, e.g. "tip", is kept as a "Tip:" prefix would be noise, so removed).
FENCE_RE = re.compile(r"^\s*/{3,}.*$")
# 3. Trailing attribute lists on headings, e.g. `## Title { #anchor }`.
ANCHOR_RE = re.compile(r"\s*\{\s*#[\w\-]+\s*\}\s*$")
# 4. Presentation-only HTML (terminal-animation wrappers, colour spans, <img> screenshots).
#    Text inside <span>/<div> is kept; the tags and <img> tags are removed.
HTML_TAG_RE = re.compile(r"</?(?:span|div)(?:\s[^>]*)?>|<img\s[^>]*>")


def clean(text: str) -> str:
    out, in_code = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code:
            if INCLUDE_RE.match(line) or FENCE_RE.match(line):
                continue
            if line.startswith("#"):
                line = ANCHOR_RE.sub("", line)
        line = HTML_TAG_RE.sub("", line)
        if line.strip() == "" and out and out[-1].strip() == "" :
            continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="corpus/fastapi-docs")
    ap.add_argument("--tag", default=TAG)
    args = ap.parse_args()
    out = Path(args.out)
    url = f"https://github.com/fastapi/fastapi/archive/refs/tags/{args.tag}.tar.gz"
    print("downloading", url)
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    data = resp.content
    n = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            rel = m.name.split("/", 1)[1]  # strip "fastapi-<tag>/"
            if rel == "LICENSE":
                (out).mkdir(parents=True, exist_ok=True)
                (out / "LICENSE").write_bytes(tf.extractfile(m).read())
            elif rel.startswith(KEEP_PREFIXES) and rel.endswith(".md"):
                dest = out / rel[len("docs/en/docs/"):]
                dest.parent.mkdir(parents=True, exist_ok=True)
                text = tf.extractfile(m).read().decode("utf-8")
                dest.write_text(clean(text), encoding="utf-8", newline="\n")
                n += 1
    print(f"wrote {n} files to {out}")


if __name__ == "__main__":
    main()
