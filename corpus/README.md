# Corpus: FastAPI documentation (subset)

| | |
|---|---|
| Source | https://github.com/fastapi/fastapi (English docs, `docs/en/docs/tutorial/` and `docs/en/docs/advanced/`) |
| Pinned tag | `0.165.2` (https://github.com/fastapi/fastapi/tree/0.165.2) |
| License | MIT, Copyright (c) 2018 Sebastian Ramirez. Copy in `fastapi-docs/LICENSE` |
| Size | 87 Markdown files (51 tutorial + 36 advanced), about 440 KB |

Reproduce it exactly with `python scripts/fetch_corpus.py` (downloads the tag's tarball
from GitHub, copies the files, applies the cleanups below).

## What the script strips

The upstream files are written for MkDocs and contain markup that would be noise inside a
retrieval chunk. The text itself is not altered.

1. Include directives such as `{* ../../docs_src/tutorial/body/tutorial001.py hl[2] *}`. They
   reference code files that are not vendored, so the line is removed. Consequence: some
   sections keep their explanation but not the code sample.
2. MkDocs-Material fences: `/// tip`, `/// note | Technical Details`, `//// tab | Python 3.9+`
   and the closing `///`. The fence line is removed; the text inside is kept.
3. Heading anchors such as `## Title { #anchor }` become `## Title`.
4. Presentation HTML (`<div class="termy">`, colour `<span>` tags, `<img>` screenshots). Tags are
   removed, text inside is kept.
5. Runs of blank lines are collapsed.
