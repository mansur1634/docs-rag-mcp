---
name: docs-rag
description: Answer questions strictly from an indexed docs folder using the docs-rag MCP server, with citations, and refuse when the docs do not cover it. Use when the user says "search the docs", "answer from our docs", or "index this folder".
---

# docs-rag

Grounded question answering over a local documentation folder. The `docs-rag` MCP server
(see `.mcp.json`) provides `search_docs`, `get_chunk` and `index_info`.

## Workflow

1. **Index (only if needed).** If the user names a new folder or `index_info` fails / reports a different corpus, run in a terminal:
   `python -m docsrag index <docs_dir>` (writes `<docs_dir>/../.docsrag/`). Then make sure `.mcp.json` points `--index` at that directory and ask the user to reload MCP servers.
2. **Scope check.** Call `index_info` once if you do not know what the index covers.
3. **Search.** Call `search_docs(query, k=5)`. Default mode `hybrid_rerank` is the most accurate. If the top chunks look off-topic, rephrase once (use the docs' own vocabulary) and search again; use `get_chunk` for the full text of a promising chunk.
4. **Answer from the chunks only.** Write a short answer. Put the citation (`path#Heading > Subheading`) after each claim. Quote code from the chunks exactly.
5. **Refuse when unsupported.** If no returned chunk contains the answer, say: "The indexed docs do not cover this." Do not fill the gap with outside knowledge. You may say what the nearest retrieved sections were about.

## Rules

- Never cite a source that was not returned by the tools.
- Do not merge a claim from outside the chunks into the answer, even if you believe it is true.
- Quote the version/tag from `index_info` if the answer might depend on the docs version.
