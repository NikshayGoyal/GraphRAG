"""Offline regression tests for semantic candidate preservation and source grounding."""
from datetime import date
from unittest import TestCase
from unittest.mock import patch

from src import web_selector as selector, web_research as web

TODAY = date(2026, 12, 16)


def row(title, path, text, published=None):
    return {"title": title, "url": "https://example.com/" + path,
            "raw_content": text, "published_date": published}


class SemanticSelectorTests(TestCase):
    def test_zero_overlap_bridge_is_retained_and_boosted(self):
        rows = [row("Aster", "aster", "Aster operates a facility named Cedar Plant through a subsidiary."),
                row("Cedar Plant", "cedar", "Echo Reservoir supplies water to the facility during dry seasons.")]
        pool, _ = selector.collect("Aster water supplier", rows, None, TODAY)
        self.assertEqual(len(pool), 2)
        selected = selector.select("Aster water supplier", rows, None, TODAY,
                                   score=lambda _, texts: [.6, .25])
        self.assertTrue(selected["neural"])
        self.assertEqual({p["title"] for p in selected["evidence"]}, {"Aster", "Cedar Plant"})
        self.assertTrue(any(e["label"].startswith("title mention:") for e in selected["edges"]))
        # A passage/title need not contain any query term to be considered.
        pool, _ = selector.collect("Aster", rows, None, TODAY)
        self.assertEqual(len(pool), 2)
        self.assertEqual(pool[1]["lexical"], 0)

    def test_diversity(self):
        candidates = [{"url": u} for u in ("a", "a", "b", "c")]
        self.assertEqual(selector.diversify([0, 1, 2, 3], candidates, 3), [0, 2, 3])

    def test_source_bound_and_raw_only(self):
        rows = [row("Title", str(i), "A fully retrieved passage with meaningful text.") for i in range(50)]
        pool, _ = selector.collect("unrelated", rows, None, TODAY)
        self.assertEqual(len(pool), selector.MAX_SOURCES)
        pool, leads = selector.collect("Aster", [row("Aster", "snippet", None)], None, TODAY)
        self.assertFalse(pool)
        self.assertTrue(leads)

    def test_semantic_gate_is_strict_for_news_and_ambiguity(self):
        question = "Aster cedar reservoir water supplier"
        evidence = [{"title": "Aster", "text": "Cedar reservoir supplies water.", "semantic": .9}]
        self.assertTrue(selector.eligibility(question, evidence, neural=True, experimental_relaxation=True)[0])
        self.assertFalse(selector.eligibility(question, evidence, neural=True)[0])
        self.assertFalse(selector.eligibility(question, evidence, neural=True, days=7)[0])
        self.assertFalse(selector.eligibility(question, evidence, neural=False)[0])
        self.assertFalse(selector.eligibility(question, evidence, neural=True, ambiguous=True)[0])
        self.assertFalse(selector.eligibility(question, [], neural=True)[0])
        evidence[0]["semantic"] = .1
        self.assertFalse(selector.eligibility(question, evidence, neural=True)[0])

    def test_strict_freshness_and_no_guessed_rewrite(self):
        pool, leads = selector.collect("Aster recall", [row("Aster", "past", "Aster recall report.", "2025-01-01")], 7, TODAY)
        self.assertFalse(pool)
        self.assertTrue(leads)
        self.assertIsNone(selector.valid_alternative("Aster Cedar recall 2026", "Aster Cedar", None))
        self.assertEqual(selector.valid_alternative("Aster Cedar recall 2026", "Aster Cedar 2026", None), "Aster Cedar 2026")
        self.assertIsNone(selector.valid_alternative("Aster Cedar recall 2026", "Aster Cedar 2026", 7))

    def test_bad_neural_output_falls_back(self):
        result = selector.select("Aster recall", [row("Aster", "a", "Aster recalled products.")],
                                 None, TODAY, score=lambda *_: [float("nan")])
        self.assertFalse(result["neural"])

    def test_answer_must_answer_original_question(self):
        source = row("Aster Cedar", "a", "Aster operates Cedar Plant, which opened in 2020.")
        responses = iter([{"ambiguous": False}, {"abstain": False, "claims": [
            {"text": "Aster operates Cedar Plant.", "citations": [
                {"id": "E1", "quote": "Aster operates Cedar Plant, which opened in 2020."}]}]},
                          {"supported": ["C1"], "answers_question": False}])
        with patch("src.semantic.public_encoder", side_effect=OSError("offline")):
            result = web.research("Aster Cedar opened", "fixture", "fixture",
                                  today=TODAY, search=lambda *_: ([source], "ok"),
                                  complete=lambda *_a, **_kw: next(responses))
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertFalse(result["claims"])
