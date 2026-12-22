"""Deterministic provider fixtures; no API keys or internet are used."""
import json
import unittest
from datetime import date
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import web_research as web
from src.web_api import router

NOW = date(2026, 12, 16)
KEY = "fixture-key-not-real"
NEWS = "Aster Labs announced a product recall after a battery test found overheating in one batch."
SOURCE = {"title": "Aster Labs product recall", "url": "https://example.com/recall",
          "published_date": "2026-12-15", "raw_content": NEWS}


def fake_search(rows):
    return lambda *_: (rows, "ok")


class WebResearchTests(unittest.TestCase):
    def setUp(self):
        # Keep tests deterministic and offline even if the encoder is installed.
        self.encoder = patch("src.semantic.public_encoder", side_effect=OSError("offline"))
        self.encoder.start()
        self.addCleanup(self.encoder.stop)

    def test_provider_request_fixed_destination_and_dated_parameters(self):
        def handler(request):
            self.assertEqual(str(request.url), "https://api.tavily.com/search")
            self.assertEqual(request.headers["Authorization"], "Bearer " + KEY)
            body = json.loads(request.content)
            self.assertEqual(body["query"], "Aster Labs recall")
            self.assertEqual(body["topic"], "news")
            self.assertEqual(body["start_date"], "2026-12-10")
            self.assertFalse(body["include_answer"])
            return httpx.Response(200, json={"results": [SOURCE]})
        results, status = web.search_web("Aster Labs recall", KEY, 7, NOW, transport=httpx.MockTransport(handler))
        self.assertEqual(status, "ok")
        self.assertEqual(results, [SOURCE])

    def test_bad_provider_status_does_not_echo_key(self):
        results, status = web.search_web("test", KEY, None, NOW, transport=httpx.MockTransport(
            lambda r: httpx.Response(401, text=KEY)))
        self.assertEqual(results, [])
        self.assertNotIn(KEY, status)

    def test_recent_event_requires_current_publication(self):
        for publication in (None, "2025-11-15", "2026-12-17", "unknown"):
            p = web.research("Aster Labs recall news", KEY, window_days=7,
                             today=NOW, search=fake_search([{**SOURCE, "published_date": publication}]))
            self.assertFalse(p["evidence"])
            self.assertEqual(p["status"], "insufficient_evidence")
            self.assertTrue(p["leads"])

    def test_snippet_only_is_lead_not_answer(self):
        p = web.research("Aster Labs recall", KEY, today=NOW,
                         search=fake_search([{**SOURCE, "raw_content": None, "content": NEWS}]))
        self.assertFalse(p["evidence"])
        self.assertTrue(p["leads"])

    def test_event_not_biography_and_no_guessed_typo(self):
        p = web.research("nvidia ceo trait news what happened", KEY, KEY,
                         today=NOW, search=fake_search([{
                             "url": "https://example.com/bio", "title": "Nvidia CEO",
                             "raw_content": "Nvidia CEO Jensen Huang is an executive.",
                             "published_date": "2026-12-15"}]),
                         complete=lambda *_args, **_kwargs: {"query": "Nvidia CEO news", "ambiguous": False})
        self.assertEqual(p["queries"], ["nvidia ceo trait news what happened"])
        self.assertIn("trait", p["unmatched_terms"])
        self.assertEqual(p["status"], "insufficient_evidence")
        self.assertFalse(p["claims"])

    def test_verified_claims_have_provenance(self):
        responses = iter([{"query": "Aster Labs recall news safety", "ambiguous": False},
                          {"abstain": False, "claims": [{"text": "Aster Labs announced a product recall after a battery test.",
                            "citations": [{"id": "E1", "quote": NEWS}]}]},
                          {"supported": ["C1"], "answers_question": True}])
        p = web.research("Aster Labs recall news", KEY, KEY, today=NOW,
                         search=fake_search([SOURCE]), complete=lambda *_a, **_k: next(responses))
        self.assertEqual(p["status"], "answered")
        self.assertEqual(len(p["queries"]), 2)
        self.assertIn({"from": "C1", "to": "E1", "label": "cites"}, p["graph"]["edges"])
        self.assertNotIn(KEY, json.dumps(p))
        self.assertEqual(len(p["evidence"]), 1)  # dedup across queries

    def test_rejected_claims_never_displayed(self):
        for verification in ({"supported": []}, {"supported": ["unknown"]}, None):
            responses = iter([{"ambiguous": False},
                              {"abstain": False, "claims": [{"text": "The recall involved a battery test.",
                                 "citations": [{"id": "E1", "quote": NEWS}]}]},
                              verification])
            p = web.research("Aster Labs recall news", KEY, KEY, today=NOW, search=fake_search([SOURCE]),
                             complete=lambda *_a, **_k: next(responses))
            self.assertEqual(p["status"], "insufficient_evidence")
            self.assertFalse(p["claims"])

    def test_fabricated_citation_and_number_rejected(self):
        evidence = [{"id": "E1", "text": NEWS}]
        for claim in ({"text": "A recall involved 99 units.", "citations": [{"id": "E1", "quote": NEWS}]},
                      {"text": "A recall was announced.", "citations": [{"id": "E99", "quote": NEWS}]},
                      {"text": "A recall was announced.", "citations": [{"id": "E1", "quote": NEWS + " invented"}]}):
            self.assertEqual(web.valid_claims({"abstain": False, "claims": [claim]}, evidence), [])

    def test_provider_failure_is_not_an_answer(self):
        p = web.research("Aster Labs recall news", KEY, KEY, today=NOW,
                         search=lambda *_: ([], "search_provider_unavailable"),
                         complete=lambda *_a, **_k: {"ambiguous": True})
        self.assertEqual(p["status"], "insufficient_evidence")
        self.assertEqual(p["steps"][-1]["status"], "search_provider_unavailable")

    def test_no_model_key_no_generated_answer(self):
        p = web.research("Aster Labs recall", KEY, today=NOW, search=fake_search([SOURCE]),
                         complete=lambda *_a, **_k: self.fail("model called without user key"))
        self.assertEqual(p["status"], "retrieved")
        self.assertFalse(p["claims"])

    def test_cross_domain_evidence_and_graph(self):
        rows = [
            {"url": "https://example.com/leaf", "title": "Photosynthesis", "raw_content":
             "Photosynthesis transfers sunlight energy through chlorophyll and produces carbohydrate."},
            {"url": "https://example.org/leaf", "title": "Photosynthesis", "raw_content":
             "Photosynthesis uses chlorophyll in plants to produce carbohydrate through chemical reactions."},
        ]
        p = web.research("Explain photosynthesis", KEY, today=NOW, search=fake_search(rows))
        self.assertEqual(p["status"], "retrieved")
        self.assertTrue(any(x["label"].startswith("shared:") for x in p["graph"]["edges"]))
        self.assertEqual(len(p["evidence"]), 2)

    def test_untrusted_urls_rejected(self):
        for url in ("javascript:alert(1)", "http://example.com", "https://127.0.0.1",
                    "https://secret@example.com", "https://foo.local"):
            self.assertIsNone(web.public_url(url))

    def test_api_validation_never_echoes_supplied_keys(self):
        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)
        bad = client.post("/public/web", json={"question": "hello", "tavily_key": KEY, "gemini_key": {"secret": KEY}})
        self.assertEqual(bad.status_code, 422)
        self.assertNotIn(KEY, bad.text)
        self.assertEqual(bad.headers["cache-control"], "no-store")
        large = client.post("/public/web", json={"question": "x" * 5000, "tavily_key": KEY})
        self.assertEqual(large.status_code, 413)

    def test_api_success_no_store(self):
        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)
        with patch("src.web_api.research", return_value={"status": "retrieved"}) as mock:
            response = client.post("/public/web", json={"question": "test", "tavily_key": KEY})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        mock.assert_called_once_with("test", KEY, "", None)


if __name__ == "__main__":
    unittest.main()
