"""Request and Gemini integration regression tests. No live provider calls."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import api
from src import document_api
from src.gemini_client import GeminiClient

QUESTION = "Explain how drought could affect Aster Holdings' business operations through its dependencies."
# Synthetic token with punctuation that the old validator would reject.
KEY = "test.key_token-1234567890"


@pytest.fixture
def workspace():
    with TestClient(api.app) as client:
        created = client.post("/documents/index",json={"sample":True})
        assert created.status_code == 200
        headers = {"X-Document-Session":created.json()["session"]}
        yield client, headers
        client.delete("/documents/session",headers=headers)


def search(workspace, **updates):
    client, headers = workspace
    return client.post("/documents/search",headers=headers,
        json={"question":QUESTION,"mode":"Adaptive graph","top_k":5,"gemini_key":KEY,**updates})


def fake_transport(monkeypatch, handler):
    monkeypatch.setattr(document_api, "GeminiClient",
        lambda key, **kw: GeminiClient(key, transport=httpx.MockTransport(handler), **kw))


def model_response(content):
    return httpx.Response(200,json={"candidates":[{"finishReason":"STOP",
        "content":{"parts":[{"text":json.dumps(content)}]}}],"modelVersion":"test-model"})


def test_adaptive_generation_request_with_opaque_key(workspace, monkeypatch):
    calls = []

    def provider(request):
        assert request.headers["x-goog-api-key"] == KEY
        prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
        data = json.loads(prompt.split("\n",1)[1])
        calls.append(data)
        if len(calls) == 1:
            return model_response({"queries":["Aster Holdings Boreal ownership","Cedar Plant Echo Reservoir","drought battery production"]})
        if len(calls) == 2:
            sources = data["sources"]
            assert len(sources) == 3
            refs = [{"id":s["id"],"text":s["text"]} for s in sources]
            return model_response({"abstain":False,"claims":[{
                "text":"A drought at Echo Reservoir could interrupt battery production at Cedar Plant, indirectly exposing Aster Holdings through its ownership of Boreal Components.",
                "quotes":refs}]})
        assert len(calls) == 3 and len(data["sources"]) == 3
        return model_response({"supported":["C1"],"answers_question":True})

    fake_transport(monkeypatch,provider)
    response = search(workspace)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["status"] == "answered" and len(calls) == 3
    assert len(result["answer"]["claims"][0]["citation_ids"]) == 3
    assert KEY not in response.text


@pytest.mark.parametrize("value",["too-short","test key with spaces","test\nkey-with-control",{"key":KEY}])
def test_invalid_key_is_actionable_and_never_echoed(workspace,monkeypatch,value):
    def never(*a,**kw):
        pytest.fail("Invalid key reached provider")
    fake_transport(monkeypatch,never)
    response = search(workspace,gemini_key=value)
    assert response.status_code == 422 and "Gemini API key" in response.json()["detail"]
    if isinstance(value,str):
        assert value not in response.text


@pytest.mark.parametrize("status,code",[(400,"bad_request"),(403,"authentication"),(404,"model_unavailable"),(429,"quota"),(503,"provider_unavailable")])
def test_provider_errors_preserve_retrieval(workspace,monkeypatch,status,code):
    def provider(_):
        return httpx.Response(status,text=KEY+" sensitive provider detail")
    fake_transport(monkeypatch,provider)
    response = search(workspace)
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["status"] == "error" and result["error_code"] == code
    assert result["evidence"] and result["answer"] is None
    assert KEY not in response.text and "sensitive provider detail" not in response.text


def test_internal_error_is_not_invalid_request(workspace,monkeypatch):
    def fail(*a,**kw):
        raise ValueError(KEY)
    monkeypatch.setattr(document_api,"document_search",fail)
    response = search(workspace,gemini_key="")
    assert response.status_code == 503 and "Search processing failed" in response.json()["detail"]
    assert KEY not in response.text
