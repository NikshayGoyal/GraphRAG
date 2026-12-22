from fastapi.testclient import TestClient

import api
from benchmarks.mining import RECORDED, replay, score
from src.chunking import parse_document
from src.demo_data import demo_questions
from pathlib import Path


def test_demo_content_negotiation_and_isolation(monkeypatch):
    monkeypatch.setattr(api, 'index', {})
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    with TestClient(api.app) as client:
        browser = {'Accept': 'text/html'}
        for sample in demo_questions():
            page = client.get('/demo', params={'case': sample['id']}, headers=browser)
            assert page.status_code == 200
            assert page.headers['vary'] == 'Accept'
            assert sample['question'] in page.text
            assert 'id="explorer-title">Sample reports' in page.text
            assert 'Graph + text' in page.text and 'TF-IDF' in page.text
        assert len(client.get("/demo?format=json", headers=browser).json()["results"]) == 2
        assert client.get('/explore').headers['content-type'].startswith('text/html')
        assert client.get('/demo?case=invalid').status_code == 404


def test_mining_edge_order_and_missing_bridge():
    documents = [parse_document(name, (Path('data/documents') / name).read_bytes()) for name in RECORDED]
    result = score(replay(documents))
    assert result['matched_edges'] == 3
    assert result['missing'] == [('SEASONAL DROUGHT', 'threatens', 'COPPER PRODUCTION')]
    assert 'water_supply.txt' in result['Graph + text']
    assert 'water_supply.txt' not in result['TF-IDF baseline']
