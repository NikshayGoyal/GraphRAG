import json
import unittest
from datetime import date
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from benchmarks import answer_quality as aq
from benchmarks import musique as m
from src import web_research as web, web_selector as selector
from test_musique_benchmark import pair

NOW = date(2026, 12, 16)


class ClaimGuardTests(unittest.TestCase):
    def test_overlong_or_duplicate_citations_rejected(self):
        passage = "a" * 750
        evidence = [{"id": "E1", "text": passage}]
        good = {"id": "E1", "quote": passage}
        for refs in ([{**good, "quote": passage + " FAKE"}], [good, good]):
            result = {"abstain": False, "claims": [{"text": "A statement.", "citations": refs}]}
            self.assertEqual(web.valid_claims(result, evidence), [])
        result = {"abstain": False, "claims": [{"text": "z" * 601, "citations": [good]}]}
        self.assertEqual(web.valid_claims(result, evidence), [])

    def test_verification_requires_exact_claim_id_set(self):
        text = "Aster Labs announced a product recall after a battery test."
        row = {"url": "https://example.org/a", "title": "Aster Labs", "raw_content": text}
        for supported in (["C1", "invented"], ["C1", "C1"], [1], ["C2"]):
            with self.subTest(supported=supported):
                answers = iter([{"ambiguous": False}, {"abstain": False, "claims": [
                    {"text": text, "citations": [{"id": "E1", "quote": text}]}]},
                    {"supported": supported, "answers_question": True}])
                with patch("src.semantic.public_encoder", side_effect=OSError("offline")):
                    packet = web.research("Aster Labs product recall", "fixture", "fixture",
                                           search=lambda *_: ([row], "ok"),
                                           complete=lambda *_, **__: next(answers), today=NOW)
                self.assertFalse(packet["claims"])

    def test_relaxation_only_explicit_internal_opt_in(self):
        question = "Aster cedar reservoir water supplier"
        rows = [{"title": "Aster", "url": "https://example.org/a",
                 "raw_content": "Cedar reservoir supplies water to the facility."}]
        scorer = lambda *_: [.9]
        strict = selector.select(question, rows, None, NOW, score=scorer)
        exp = selector.select(question, rows, None, NOW, score=scorer, experimental_relaxation=True)
        self.assertFalse(strict["allow"])
        self.assertTrue(exp["allow"])
        with self.assertRaises(ValueError):
            web.validate_payload({"question": question, "tavily_key": "fixture-not-a-key",
                                  "experimental_relaxation": True})


class EvaluationTests(unittest.TestCase):
    def test_manifest_excludes_prior_pairs_and_is_deterministic(self):
        rows = [r for h in m.HOPS for i in range(8) for r in pair(h, i)]
        prior = {"pair_ids": ["2hop__fixture_0", "3hop__fixture_1"]}
        upgrade = {"development_ids": ["4hop__fixture_0"], "evaluation_ids": ["2hop__fixture_1"]}
        p = aq.build_manifest(rows, prior, upgrade, pilot=1, evaluation=2)
        self.assertEqual(p, aq.build_manifest(list(reversed(rows)), prior, upgrade, pilot=1, evaluation=2))
        pilot, evaluation = set(p["splits"]["pilot"]), set(p["splits"]["evaluation"])
        self.assertEqual((len(pilot), len(evaluation)), (3, 6))
        self.assertFalse(pilot & evaluation)
        self.assertFalse((pilot | evaluation) & (set(prior["pair_ids"]) | set(upgrade["development_ids"]) | set(upgrade["evaluation_ids"])))
        self.assertEqual(len(aq.selected_rows(rows, p, "evaluation")), 12)

    def test_scores_require_full_human_labels_and_include_abstentions(self):
        def case(name, answerable, answered):
            claims = [{"id": "C1", "text": "Claim.", "citations": [{"id": "E1", "quote": "Quote."}]}] if answered else []
            return {"case_id": name, "reference_answerable": answerable, "answered": answered,
                    "provider_failure": False, "latency_seconds": 1.0, "research": {"claims": claims}}
        rows = [case("a", True, True), case("b", True, False), case("u", False, True), case("v", False, False)]
        grades = {"a": "correct", "u": "incorrect"}
        claims = {"a:C1": "supported", "u:C1": "uncertain"}
        cites = {"a:C1:1": "supported", "u:C1:1": "unsupported"}
        result = aq.score_records(rows, grades, claims, cites)
        self.assertEqual(result["strict_correct_all_answerable"], .5)
        self.assertEqual(result["strict_correct_among_answered_answerable"], 1)
        self.assertEqual(result["unanswerable_false_answer_rate"], .5)
        self.assertEqual(result["claim_uncertain_rate"], .5)
        self.assertEqual(result["citation_support_rate"], .5)
        with self.assertRaises(ValueError):
            aq.score_records(rows, {"a": "correct"}, claims, cites)

    def test_blank_or_duplicate_review_is_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "review.csv"
            path.write_text("case_id,grade\na,\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                aq.read_labels(path, "case_id", "grade", {"a"}, aq.GRADE)
            path.write_text("case_id,grade\na,correct\na,correct\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                aq.read_labels(path, "case_id", "grade", {"a"}, aq.GRADE)

    def test_generation_adapter_does_not_send_gold_metadata(self):
        row = pair(2, 0)[0]
        captured = []
        class Fake:
            api_key = "fixture-not-a-key"
            events = []
            def complete(self, prompt, system):
                data = json.loads(prompt)
                captured.append(data)
                return {"ambiguous": False} if "evidence" not in data else {"abstain": True}
        with patch("src.semantic.public_encoder", side_effect=OSError("offline")):
            answer = aq.run_case(row, Fake())
        self.assertFalse(answer["answered"])
        self.assertTrue(captured)
        for request in captured:
            self.assertNotIn("reference_answerable", request)
            self.assertNotIn("answer_aliases", request)
            self.assertNotIn("is_supporting", json.dumps(request))

if __name__ == "__main__":
    unittest.main()
