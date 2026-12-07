"""MCP server: exposes the index to Claude Code (or any MCP client) over stdio.

MCP (Model Context Protocol) is a standard way for an AI app to discover and call
tools.  This module registers six tools (search_docs, get_chunk, index_info, route_query, check_answer, get_live_data); the client lists them, the model decides
when to call them, and the results come back as structured data.

stdio rule: the protocol uses stdout, so this module must never ``print`` to stdout.
Models are loaded lazily on the first search so the server starts instantly.
"""
from __future__ import annotations

from pathlib import Path

from docsrag import checker as _checker
from docsrag import live as _live
from docsrag.guardrails import apply_threshold, load_policy
from docsrag.index import Index, load_index
from docsrag.router import Router
from docsrag.search import MODES, Searcher

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # pragma: no cover - mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

INSTRUCTIONS = (
    "Workflow: route_query(text) first; then search_docs; answer ONLY from the returned chunks and cite every claim "
    "with the chunk's `citation` string; then check_answer(answer, chunk_ids) and fix or refuse if it is not ok. "
    "If search_docs returns no_answer or blocked, or the chunks do not contain the answer, say you do not know based "
    "on the docs instead of using outside knowledge. Fast-changing numbers (prices, rates) come from get_live_data, "
    "never from documents."
)


def build_server(index_dir: str | Path) -> _Server:
    state: dict = {}

    def searcher() -> Searcher:
        if "s" not in state:
            state["index"] = load_index(index_dir)
            state["s"] = Searcher(state["index"])
        return state["s"]

    def policy() -> dict:
        if "policy" not in state:
            state["policy"] = load_policy()
        return state["policy"]

    def router() -> Router:
        if "router" not in state:
            searcher()
            state["router"] = Router(policy(), state["index"].embeddings)
        return state["router"]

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
        route = router().classify(query)
        if route["route"] != "in_scope" and route["action"] != "answer":
            return {"query": query, "blocked": True, "route": route["route"], "action": route["action"],
                    "message": route["message"], "results": []}
        results = searcher().search(query, k=k, mode=mode)
        no_answer = apply_threshold(results, mode, policy())
        if no_answer:
            return {"query": query, **no_answer}
        return {"query": query, "mode": mode, "results": [r.to_dict() for r in results]}

    @server.tool()
    def route_query(text: str) -> dict:
        """Classify a user message as in_scope, off_topic, opinion or injection BEFORE searching.

        Returns {route, action, message, scores, reason}. If route is not in_scope, reply with `message`
        (or hand off) instead of searching or answering from memory.
        """
        return router().classify(text)

    @server.tool()
    def check_answer(answer: str, chunk_ids: list[str]) -> dict:
        """Check a drafted answer against the chunks it cites, before sending it to the user.

        Flags sentences with no support in the given chunks, citations that are not among those chunks,
        and blocked phrases. Returns {ok, unsupported_sentences, bad_citations, blocked_phrases}.
        If not ok, fix the flagged parts using only the chunks, or refuse.
        """
        searcher()
        by_id = state["index"].by_id
        unknown = [c for c in chunk_ids if c not in by_id]
        res = _checker.check_answer(answer, [by_id[c] for c in chunk_ids if c in by_id], policy())
        if unknown:
            res["unknown_chunk_ids"] = unknown
            res["ok"] = False
        return res

    @server.tool()
    def get_live_data(key: str) -> dict:
        """Fetch a fast-changing number (price, rate, balance) from a configured live source.

        Use this for any value that changes day to day. NEVER answer such numbers from documents:
        the indexed text is a stale snapshot. Returns {key, value, as_of, source}; state the as_of time
        in your answer. Unknown keys return an error listing the available keys.
        """
        return _live.get_live_data(key)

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
