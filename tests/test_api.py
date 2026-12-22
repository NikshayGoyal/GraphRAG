import json

import httpx
import pytest
from fastapi.testclient import TestClient

import api
from src.demo_data import demo_index
from src.storage import load_index

AUTH = {"Authorization": "Bearer test-token"}
QUERY = {"question": "Who owns Boreal Components?", "generate": True}
DOCS = {"documents": [{"name": "a.txt", "text": "Alpha owns Beta."},
                      {"name": "b.txt", "text": "Beta operates Gamma."}]}


@pytest.fixture
def client(monkeypatch, tmp_path):
    for variable in ("ALL_PROXY", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.delenv(variable, raising=False)
        monkeypatch.delenv(variable.lower(), raising=False)
    monkeypatch.setenv("GRAPHRAG_API_TOKEN", "test-token")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(api, "index", demo_index())
    monkeypatch.setattr(api, "index_workspace", tmp_path)
    monkeypatch.setattr(httpx.Client, "post", lambda *a, **kw: pytest.fail("Unexpected provider call"))
    with TestClient(api.app) as app:
        yield app


def gemini(value):
    candidate = {"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(value)}]}}
    return httpx.Response(200, json={"candidates": [candidate]})


def test_public_and_protected_routes(client, monkeypatch):
    assert client.get("/").url.path == "/explore"
    assert client.get("/health").status_code == 200
    for method, route, body in [("GET", "/index/stats", None), ("POST", "/index", DOCS),
                                ("POST", "/search", QUERY)]:
        for headers in [{}, {"Authorization": "Bearer wrong"}]:
            assert client.request(method, route, headers=headers, json=body).status_code == 401
    assert client.get("/index/stats", headers=AUTH).status_code == 200
    monkeypatch.delenv("GRAPHRAG_API_TOKEN")
    assert client.get("/index/stats", headers=AUTH).status_code == 503


def test_offline_and_abstain(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    result = client.request("POST", "/search", json={"question": QUERY["question"]}, headers=AUTH)
    assert result.json()["status"] == "retrieved"
    assert result.json()["evidence"]
    assert client.request("POST", "/search", json=QUERY, headers=AUTH).status_code == 503
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    result = client.request("POST", "/search", json=dict(QUERY, question="zzzzzzz"), headers=AUTH)
    assert result.json()["answer"]["abstain"] is True


def test_generation_and_invalid_citation(client, monkeypatch):
    cid = api.index["chunks"][0]["id"]
    quote = "Aster Holdings owns Boreal Components."
    claim = {"text": "Aster Holdings", "quotes": [{"id":cid,"text":quote}]}
    calls = []
    def provider(*a, **kw):
        calls.append(1)
        return gemini({"abstain":False,"claims":[claim]} if len(calls)==1 else {"supported":["C1"],"answers_question":True})
    monkeypatch.setattr(httpx.Client,"post",provider)
    result = client.request("POST", "/search", json=QUERY, headers=AUTH)
    assert result.json()["answer"]["claims"][0]["citation_ids"] == [cid]
    assert len(calls)==2
    claim["quotes"][0]["id"]="unknown"
    calls.clear()
    result = client.request("POST","/search",json=QUERY,headers=AUTH)
    assert result.status_code==200 and result.json()["evidence"]
    assert result.json()["answer"]["abstain"] is True and len(calls)==1


@pytest.mark.parametrize("status", [401, 403])
def test_failed_rebuild_stops_and_preserves_snapshot(client, monkeypatch, tmp_path, status):
    monkeypatch.setattr(httpx.Client, "post", lambda *a, **kw: gemini({"entities": [], "relationships": []}))
    first = client.request("POST", "/index", headers=AUTH, json=DOCS)
    assert first.json()["status"] == "complete"
    calls = []

    def reject(*args, **kwargs):
        calls.append(1)
        return httpx.Response(status)

    monkeypatch.setattr(httpx.Client, "post", reject)
    changed = {"documents": [dict(doc, text=doc["text"] + " Updated.") for doc in DOCS["documents"]]}
    failure = client.request("POST", "/index", headers=AUTH, json=changed)
    assert failure.status_code == 502 and len(calls) == 1
    assert [f["code"] for f in failure.json()["failures"]] == ["authentication", "not_attempted"]
    assert load_index(tmp_path / "index.json")["index_id"] == api.index["index_id"] == first.json()["index_id"]
    response = client.request("POST", "/search", headers=AUTH, json=dict(QUERY, question="Alpha"))
    assert response.status_code == 502 and response.json()["error_code"] == "authentication"


def test_public_demo_is_isolated(client, monkeypatch):
    monkeypatch.setattr(api, "index", {})
    monkeypatch.delenv("GEMINI_API_KEY")
    data = client.get("/demo").json()
    assert len(data["results"]) == 2
    for result in data["results"]:
        assert result["generation"] == "retrieval_only"
        assert set(data["required_sources"]) == {row["source"] for row in result["evidence"]}
