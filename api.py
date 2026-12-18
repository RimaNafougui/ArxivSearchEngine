"""ArXiv RAG: Flask REST API.

Read-only HTTP access to the paper database, for clients that are not the
Streamlit app. Like mcp_server.py, it only retrieves: it never calls an LLM,
so a request costs no OpenAI tokens.

Run locally:
    flask --app api run --port 8000

Endpoints:
    GET /api/health              liveness probe
    GET /api/search?q=...        most relevant excerpts (hybrid search)
                                 optional: count=1..20, category=cs.AI (repeatable)
    GET /api/papers/<arxiv_id>   stored text of one paper, e.g. 2612.14586

Errors are JSON: {"error": "..."} with status 400, 404 or 503.
"""

import os
import re
from functools import lru_cache

from dotenv import load_dotenv
from flask import Flask, abort, current_app, request
from werkzeug.exceptions import HTTPException

MAX_QUERY_CHARS = 2000   # same guard as the Streamlit app and the MCP server
DEFAULT_RESULTS = 5
MAX_RESULTS = 20
EXCERPT_CHARS = 600
MAX_CHUNKS = 60          # the ETL stores at most 60 chunks per paper
MATCH_THRESHOLD = 0.3

PDF_URL = "https://arxiv.org/pdf/"
ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}(v\d+)?")


# Created on first use, so the app starts quickly and tests never need them.
@lru_cache(maxsize=1)
def _supabase():
    from supabase import create_client
    load_dotenv()
    return create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")   # same model as ingestion


def _embed(text: str) -> list[float]:
    return _embedder().encode(text).tolist()


def _paper(meta: dict) -> dict:
    arxiv_id = meta["url"].removeprefix(PDF_URL)
    return {
        "arxiv_id": arxiv_id,
        "title": meta["title"],
        "url": f"https://arxiv.org/abs/{arxiv_id}",
        "published": meta["published"],
        "category": meta.get("category"),   # missing on some older chunks
    }


def _matches(db, query: str, vector: list[float], count: int) -> list[dict]:
    """Hybrid search, falling back to pure vector search like the app does."""
    params = {
        "query_embedding": vector,
        "match_threshold": MATCH_THRESHOLD,
        "match_count": count * 8,   # over-fetch: duplicates and categories are dropped later
    }
    try:
        return db.rpc("hybrid_search", {**params, "query_text": query, "rrf_k": 60}).execute().data
    except Exception:
        current_app.logger.exception("hybrid_search failed, falling back to vector search")
        return db.rpc("match_documents", params).execute().data


def _one_per_paper_first(docs: list[dict]) -> list[dict]:
    """Drop duplicate chunks, then put each paper's best chunk before any extras."""
    seen_text, seen_urls = set(), set()
    best, extras = [], []
    for doc in docs:
        fingerprint = doc["content"][:150]
        if fingerprint in seen_text:
            continue
        seen_text.add(fingerprint)
        url = doc["metadata"]["url"]
        (extras if url in seen_urls else best).append(doc)
        seen_urls.add(url)
    return best + extras


def _search_args() -> tuple[str, int]:
    query = request.args.get("q", "").strip()
    if not query:
        abort(400, "q is required")
    if len(query) > MAX_QUERY_CHARS:
        abort(400, f"q must be at most {MAX_QUERY_CHARS} characters")
    try:
        count = int(request.args.get("count", DEFAULT_RESULTS))
    except ValueError:
        abort(400, "count must be an integer")
    if not 1 <= count <= MAX_RESULTS:
        abort(400, f"count must be between 1 and {MAX_RESULTS}")
    return query, count


def create_app(db=None, embed=_embed) -> Flask:
    """Build the app. Tests pass a fake db and embed function."""
    app = Flask(__name__)
    app.json.sort_keys = False

    @app.errorhandler(HTTPException)
    def json_error(exc):
        return {"error": exc.description}, exc.code

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/search")
    def search():
        query, count = _search_args()
        categories = request.args.getlist("category")
        vector = embed(query)
        try:
            docs = _matches(db or _supabase(), query, vector, count)
        except Exception:
            app.logger.exception("search failed")
            abort(503, "The paper database is unavailable. Try again in a minute.")

        if categories:
            docs = [d for d in docs if d["metadata"].get("category") in categories]
        return {
            "query": query,
            "results": [
                {
                    **_paper(d["metadata"]),
                    # RRF score: compare results with each other, not with 1.0
                    "score": round(d["similarity"], 4),
                    "excerpt": d["content"][:EXCERPT_CHARS],
                }
                for d in _one_per_paper_first(docs)[:count]
            ],
        }

    @app.get("/api/papers/<arxiv_id>")
    def paper(arxiv_id):
        # The strict format also keeps LIKE wildcards out of the pattern below.
        match = ARXIV_ID.fullmatch(arxiv_id)
        if not match:
            abort(400, "arxiv_id must look like 2612.14586 or 2612.14586v1")
        pattern = PDF_URL + arxiv_id + ("" if match[1] else "v%")
        try:
            rows = (
                (db or _supabase()).table("documents")
                .select("content, metadata")
                .like("metadata->>url", pattern)
                .order("id", desc=True)
                .limit(MAX_CHUNKS)
                .execute()
                .data
            )
        except Exception:
            app.logger.exception("paper lookup failed")
            abort(503, "The paper database is unavailable. Try again in a minute.")
        if not rows:
            abort(404, f"No stored paper with id {arxiv_id}")

        # Newest rows come first: keep one version, then restore reading order.
        latest = rows[0]["metadata"]
        chunks = [r["content"] for r in rows if r["metadata"]["url"] == latest["url"]]
        return {**_paper(latest), "chunks": chunks[::-1]}

    return app
