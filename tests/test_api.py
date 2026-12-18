"""Tests for the Flask API. They use fakes for the database and the embedding
model, so they need no network, API keys or model download."""

import pytest

from api import create_app


def chunk(title, content, category="cs.AI", arxiv_id="2612.00001v1", similarity=0.03):
    return {
        "content": content,
        "similarity": similarity,
        "metadata": {
            "title": title,
            "url": f"https://arxiv.org/pdf/{arxiv_id}",
            "category": category,
            "published": "2026-12-09T08:47:11Z",
        },
    }


class FakeQuery:
    """Mimics the supabase-py builder: filters chain, execute() returns .data."""

    def __init__(self, rows):
        self.data = rows

    def select(self, *_):
        return self

    def like(self, column, pattern):
        assert column == "metadata->>url"
        start, _, end = pattern.partition("%")
        self.data = [
            r for r in self.data
            if r["metadata"]["url"].startswith(start)
            and ("%" in pattern or r["metadata"]["url"] == start)
            and r["metadata"]["url"].endswith(end)
        ]
        return self

    def order(self, column, desc=False):
        assert column == "id"
        self.data = sorted(self.data, key=lambda r: r["id"], reverse=desc)
        return self

    def limit(self, n):
        self.data = self.data[:n]
        return self

    def execute(self):
        return self


class FakeDB:
    def __init__(self, hits=(), rows=(), broken=()):
        self.hits, self.rows, self.broken = list(hits), list(rows), set(broken)
        self.calls = []

    def rpc(self, name, params):
        self.calls.append((name, params))
        if name in self.broken:
            raise ConnectionError("secret-host refused the connection")
        return FakeQuery(self.hits)

    def table(self, name):
        if name in self.broken:
            raise ConnectionError("secret-host refused the connection")
        return FakeQuery([{"id": i, **r} for i, r in enumerate(self.rows)])


def client_for(db):
    return create_app(db=db, embed=lambda text: [0.1, 0.2]).test_client()


def test_health():
    resp = client_for(FakeDB()).get("/api/health")
    assert (resp.status_code, resp.get_json()) == (200, {"status": "ok"})


# ── search ────────────────────────────────────────────────────────────────────

def test_search_returns_a_citable_result():
    db = FakeDB(hits=[chunk("LoRA", "Low-rank adapters", arxiv_id="2612.00042v2")])
    body = client_for(db).get("/api/search?q=fine-tuning").get_json()
    assert body == {
        "query": "fine-tuning",
        "results": [{
            "arxiv_id": "2612.00042v2",
            "title": "LoRA",
            "url": "https://arxiv.org/abs/2612.00042v2",
            "published": "2026-12-09T08:47:11Z",
            "category": "cs.AI",
            "score": 0.03,
            "excerpt": "Low-rank adapters",
        }],
    }


def test_search_passes_the_trimmed_question_and_its_embedding_to_hybrid_search():
    db = FakeDB()
    client_for(db).get("/api/search?q=%20%20attention%20")
    name, params = db.calls[0]
    assert name == "hybrid_search"
    assert params["query_text"] == "attention"
    assert params["query_embedding"] == [0.1, 0.2]


def test_search_shows_each_paper_once_before_repeating_one():
    db = FakeDB(hits=[chunk("A", "a1"), chunk("A", "a2"),
                      chunk("B", "b1", arxiv_id="2612.00002v1")])
    results = client_for(db).get("/api/search?q=x").get_json()["results"]
    assert [r["excerpt"] for r in results] == ["a1", "b1", "a2"]


def test_search_drops_duplicate_chunks():
    db = FakeDB(hits=[chunk("A", "same"), chunk("A", "same")])
    assert len(client_for(db).get("/api/search?q=x").get_json()["results"]) == 1


def test_search_filters_by_category_before_limiting_the_count():
    db = FakeDB(hits=[chunk("A", "a"), chunk("B", "b"), chunk("C", "c", category="q-fin.RM")])
    body = client_for(db).get("/api/search?q=x&count=1&category=q-fin.RM").get_json()
    assert [r["title"] for r in body["results"]] == ["C"]


def test_search_accepts_several_categories():
    db = FakeDB(hits=[chunk("A", "a"), chunk("B", "b", category="cs.CL"),
                      chunk("C", "c", category="q-fin.RM")])
    body = client_for(db).get("/api/search?q=x&category=cs.AI&category=cs.CL").get_json()
    assert [r["title"] for r in body["results"]] == ["A", "B"]


def test_search_copes_with_older_chunks_that_have_no_category():
    old = chunk("A", "a")
    del old["metadata"]["category"]
    resp = client_for(FakeDB(hits=[old])).get("/api/search?q=x")
    assert resp.status_code == 200
    assert resp.get_json()["results"][0]["category"] is None

    resp = client_for(FakeDB(hits=[old])).get("/api/search?q=x&category=cs.AI")
    assert (resp.status_code, resp.get_json()["results"]) == (200, [])


def test_search_with_no_match_is_an_empty_list():
    resp = client_for(FakeDB()).get("/api/search?q=x")
    assert (resp.status_code, resp.get_json()["results"]) == (200, [])


@pytest.mark.parametrize("query_string", [
    "", "q=", "q=%20%20", "q=" + "a" * 2001,
    "q=x&count=0", "q=x&count=21", "q=x&count=five",
])
def test_search_rejects_bad_input_without_querying_the_database(query_string):
    db = FakeDB()
    resp = client_for(db).get(f"/api/search?{query_string}")
    assert resp.status_code == 400
    assert resp.get_json()["error"]
    assert db.calls == []


def test_search_falls_back_to_vector_search():
    db = FakeDB(hits=[chunk("A", "a")], broken={"hybrid_search"})
    resp = client_for(db).get("/api/search?q=x")
    assert resp.status_code == 200
    assert [r["title"] for r in resp.get_json()["results"]] == ["A"]


def test_search_returns_503_without_leaking_details_when_the_database_is_down():
    db = FakeDB(broken={"hybrid_search", "match_documents"})
    resp = client_for(db).get("/api/search?q=x")
    assert resp.status_code == 503
    assert "secret-host" not in resp.get_data(as_text=True)
    assert resp.get_json()["error"]


# ── one paper ─────────────────────────────────────────────────────────────────

def test_paper_returns_its_text_in_order():
    db = FakeDB(rows=[chunk("A", "first"), chunk("A", "second"),
                      chunk("Other", "no", arxiv_id="2612.00002v1")])
    resp = client_for(db).get("/api/papers/2612.00001")
    assert resp.status_code == 200
    assert resp.get_json() == {
        "arxiv_id": "2612.00001v1",
        "title": "A",
        "url": "https://arxiv.org/abs/2612.00001v1",
        "published": "2026-12-09T08:47:11Z",
        "category": "cs.AI",
        "chunks": ["first", "second"],
    }


def test_paper_without_a_version_returns_only_the_latest_stored_one():
    db = FakeDB(rows=[chunk("A", "old", arxiv_id="2612.00001v1"),
                      chunk("A", "new", arxiv_id="2612.00001v2")])
    body = client_for(db).get("/api/papers/2612.00001").get_json()
    assert (body["arxiv_id"], body["chunks"]) == ("2612.00001v2", ["new"])


def test_paper_with_a_version_returns_exactly_that_version():
    db = FakeDB(rows=[chunk("A", "old", arxiv_id="2612.00001v1"),
                      chunk("A", "new", arxiv_id="2612.00001v2")])
    body = client_for(db).get("/api/papers/2612.00001v1").get_json()
    assert body["chunks"] == ["old"]


def test_unknown_paper_is_a_json_404():
    resp = client_for(FakeDB()).get("/api/papers/2612.99999")
    assert resp.status_code == 404
    assert resp.get_json()["error"]


@pytest.mark.parametrize("bad_id", ["abc", "2612.%25", "2612.1", "2612.00001v"])
def test_malformed_paper_id_is_rejected(bad_id):
    assert client_for(FakeDB()).get(f"/api/papers/{bad_id}").status_code == 400


def test_paper_returns_503_when_the_database_is_down():
    resp = client_for(FakeDB(broken={"documents"})).get("/api/papers/2612.00001")
    assert resp.status_code == 503
    assert "secret-host" not in resp.get_data(as_text=True)


def test_unknown_routes_return_json_too():
    resp = client_for(FakeDB()).get("/nope")
    assert resp.status_code == 404
    assert resp.get_json()["error"]
