"""MCP server: exposes the index to Claude Code (or any MCP client) over stdio.

MCP (Model Context Protocol) is a standard way for an AI app to discover and call
tools.  This module registers three tools; the client lists them, the model decides
when to call them, and the results come back as structured data.

stdio rule: the protocol uses stdout, so this module must never ``print`` to stdout.
Models are loaded lazily on the first search so the server starts instantly.
"""
from __future__ import annotations

from pathlib import Path

from docsrag.index import Index, load_index
from docsrag.search import MODES, Searcher

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # pragma: no cover - mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

INSTRUCTIONS = (
    "Answer questions about the indexed documentation ONLY from chunks returned by search_docs. "
    "Cite every claim with the chunk's `citation` string. If the returned chunks do not contain the "
    "answer, say you do not know based on the docs instead of using outside knowledge."
)


def build_server(index_dir: str | Path) -> _Server:
    state: dict = {}

    def searcher() -> Searcher:
        if "s" not in state:
            state["index"] = load_index(index_dir)
            state["s"] = Searcher(state["index"])
        return state["s"]

    server = _Server("docs-rag", instructions=INSTRUCTIONS)

    @server.tool()
    def search_docs(query: str, k: int = 5, mode: str = "hybrid_rerank") -> dict:
        """Search the indexed documentation and return the most relevant text chunks.

        Use this BEFORE answering any question about the documented product/library.
        Answer ONLY from the returned chunks, and cite each claim with the chunk's
        `citation` (format `path#Heading > Subheading`). If none of the chunks contain
        the answer, tell the user you do not know based on the docs; do not guess or
        use outside knowledge. Try rephrasing the query once before giving up.

        Args:
            query: a natural-language question or keywords.
            k: number of chunks to return (1-20).
            mode: bm25 | vector | hybrid | hybrid_rerank (default, most accurate).
        """
        if mode not in MODES:
            return {"error": f"unknown mode {mode!r}; choose from {list(MODES)}"}
        k = max(1, min(int(k), 20))
        results = searcher().search(query, k=k, mode=mode)
        return {"query": query, "mode": mode, "results": [r.to_dict() for r in results]}

    @server.tool()
    def get_chunk(chunk_id: str) -> dict:
        """Fetch one chunk by its `chunk_id` (from search_docs) to read the full text and exact source location.

        Cite it the same way: `citation` field. Returns an error if the id is unknown.
        """
        searcher()
        chunk = state["index"].by_id.get(chunk_id)
        if chunk is None:
            return {"error": f"unknown chunk_id {chunk_id!r}"}
        return {**chunk.to_dict(), "citation": chunk.citation}

    @server.tool()
    def index_info() -> dict:
        """Describe the loaded index: embedding model, chunking parameters, corpus hash, chunk and file counts.

        Call this to learn what documentation is searchable before deciding whether a question is in scope.
        """
        idx: Index = load_index(index_dir) if "index" not in state else state["index"]
        return {**idx.manifest, "modes": list(MODES), "index_dir": str(index_dir)}

    return server


def serve(index_dir: str | Path) -> None:
    build_server(index_dir).run(transport="stdio")
