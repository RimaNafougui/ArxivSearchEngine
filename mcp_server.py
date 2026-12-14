"""ArXiv RAG: MCP server.

Exposes the project's hybrid retrieval (pgvector cosine similarity fused with
Postgres full-text search via reciprocal rank fusion) as tools that any MCP
client, such as Claude Code or Claude Desktop, can call.

Design choice: the server only retrieves. It never calls an LLM. The client
model reads the returned excerpts and writes the answer with citations, so
there is no OpenAI cost per query and no second model in the loop.

Transport: stdio. The client starts this file as a subprocess and talks
JSON-RPC over stdin/stdout, so nothing in this file may print to stdout.

Install: pip install -r requirements-mcp.txt (after requirements.txt)

Register with Claude Code (run from the repo root):
    claude mcp add arxiv-rag -- "$PWD/venv/bin/python" "$PWD/mcp_server.py"
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field
from supabase import create_client

# Load .env from the repo folder, whatever directory the client starts us in.
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

MAX_QUERY_CHARS = 2000   # same abuse guard as the Streamlit app
MAX_RESULTS = 20
EXCERPT_CHARS = 600

mcp = MCPServer(
    name="arxiv-rag",
    instructions=(
        "Search a database of recent ArXiv papers (cs.AI, cs.LG, cs.CL, cs.CV, "
        "q-fin). Use search_papers to find relevant excerpts, then get_paper to "
        "read more of one paper. Cite papers by title and URL in your answer."
    ),
)


# Heavy resources are created on first use, not at import time, so the
# server answers the client's initialize handshake immediately.
@lru_cache(maxsize=1)
def _supabase():
    return create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")   # same model as ingestion


def _abstract_url(pdf_url: str) -> str:
    url = pdf_url.replace("arxiv.org/pdf/", "arxiv.org/abs/")
    return url[:-4] if url.endswith(".pdf") else url


class PaperExcerpt(BaseModel):
    title: str
    url: str = Field(description="ArXiv abstract page")
    published: str
    category: str
    similarity: float = Field(
        description=(
            "Relevance score used for ranking. With hybrid search this is a "
            "reciprocal rank fusion score, so small values (about 0.01 to 0.03) "
            "are normal; compare results with each other, not with 1.0."
        )
    )
    excerpt: str


class PaperChunks(BaseModel):
    title: str
    url: str
    published: str
    category: str
    chunks: list[str] = Field(description="Stored text chunks of the paper")


def _to_excerpt(doc: dict) -> PaperExcerpt:
    meta = doc.get("metadata") or {}
    return PaperExcerpt(
        title=meta.get("title", ""),
        url=_abstract_url(meta.get("url", "")),
        published=str(meta.get("published", "")),
        category=meta.get("category", ""),
        similarity=round(float(doc.get("similarity") or 0.0), 4),
        excerpt=(doc.get("content") or "")[:EXCERPT_CHARS],
    )


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def search_papers(
    query: str,
    count: int = 5,
    categories: list[str] | None = None,
    threshold: float = 0.3,
) -> list[PaperExcerpt]:
    """Find ArXiv paper excerpts relevant to a research question.

    Uses hybrid retrieval (vector similarity plus full-text search, fused with
    reciprocal rank fusion) and keeps at most one excerpt per paper before
    filling with extra excerpts.

    Args:
        query: Natural-language research question or keywords.
        count: Number of excerpts to return (1 to 20).
        categories: Optional ArXiv categories to keep, e.g. ["cs.CL", "cs.LG"].
        threshold: Minimum similarity, 0 to 1. Lower it if nothing comes back.
    """
    query = query.strip()
    if not query:
        raise ToolError("query is empty")
    if len(query) > MAX_QUERY_CHARS:
        raise ToolError(f"query is longer than {MAX_QUERY_CHARS} characters")
    count = max(1, min(count, MAX_RESULTS))
    threshold = max(0.0, min(threshold, 1.0))

    vector = _embedder().encode(query).tolist()
    db = _supabase()
    try:
        resp = db.rpc("hybrid_search", {
            "query_text": query,
            "query_embedding": vector,
            "match_count": count * 8,
            "match_threshold": threshold,
            "rrf_k": 60,
        }).execute()
    except Exception:
        # Same fallback as the app: pure vector search.
        try:
            resp = db.rpc("match_documents", {
                "query_embedding": vector,
                "match_threshold": threshold,
                "match_count": count * 8,
            }).execute()
        except Exception as exc:
            raise ToolError(
                "The paper database is unreachable (the Supabase project may be "
                "paused or waking up). Try again in a minute."
            ) from exc

    # Drop near-identical chunks, then prefer one chunk per paper.
    seen: set[str] = set()
    best: dict[str, dict] = {}
    overflow: list[dict] = []
    for doc in resp.data or []:
        fingerprint = (doc.get("content") or "")[:150]
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        title = (doc.get("metadata") or {}).get("title", "")
        if title not in best:
            best[title] = doc
        else:
            overflow.append(doc)
    docs = list(best.values()) + overflow

    if categories:
        docs = [d for d in docs if (d.get("metadata") or {}).get("category") in categories]

    return [_to_excerpt(d) for d in docs[:count]]


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def get_paper(title: str, max_chunks: int = 10) -> PaperChunks:
    """Return the stored text of one paper, by its exact title from search_papers.

    Args:
        title: Exact paper title, as returned by search_papers.
        max_chunks: Maximum number of text chunks to return (1 to 30).
    """
    max_chunks = max(1, min(max_chunks, 30))
    try:
        resp = (
            _supabase().table("documents")
            .select("content, metadata")
            .eq("metadata->>title", title)
            .limit(max_chunks)
            .execute()
        )
    except Exception as exc:
        raise ToolError("The paper database is unreachable. Try again in a minute.") from exc
    rows = resp.data or []
    if not rows:
        raise ToolError(f"No paper found with title: {title!r}. Use the exact title from search_papers.")
    meta = rows[0].get("metadata") or {}
    return PaperChunks(
        title=meta.get("title", title),
        url=_abstract_url(meta.get("url", "")),
        published=str(meta.get("published", "")),
        category=meta.get("category", ""),
        chunks=[r.get("content") or "" for r in rows],
    )


if __name__ == "__main__":
    mcp.run()   # stdio transport by default
