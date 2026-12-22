import unittest
from unittest.mock import patch

from benchmarks import musique as m
from benchmarks import musique_generation as gen
from src import web_research as web


def pair(h, i):
    id_ = f"{h}hop__fixture_{i}"
    rows = []
    for a in (True, False):
        rows.append({"id": id_, "question": "Which institution operated the facility?",
                     "answerable": a, "answer": "Orbit Labs", "answer_aliases": [],
                     "paragraphs": [
                         {"idx": 0, "title": "Operations", "paragraph_text":
                          "The institution operated the facility near the river.", "is_supporting": a},
                         {"idx": 1, "title": "Orbit", "paragraph_text":
                          "Orbit Labs manages the institution.", "is_supporting": a},
                         {"idx": 2, "title": "Other", "paragraph_text":
                          "Unrelated material about a forest.", "is_supporting": False}]})
    return rows


class BenchmarkTests(unittest.TestCase):
    def test_stratified_pairs_are_reproducible_and_complete(self):
        rows = [r for h in (2, 3, 4) for i in range(3) for r in pair(h, i)]
        selected = m.sample_pairs(rows, per_hop=2)
        self.assertEqual(selected, m.sample_pairs(list(reversed(rows)), per_hop=2))
        self.assertEqual(len(selected), 12)
        for j in range(0, len(selected), 2):
            self.assertEqual(selected[j]["id"], selected[j+1]["id"])
            self.assertTrue(selected[j]["answerable"])
            self.assertFalse(selected[j+1]["answerable"])

    def test_invalid_pair_is_not_silently_used(self):
        with self.assertRaises(ValueError):
            m.sample_pairs(pair(2, 0)[:1], per_hop=1)

    def test_checksum_required(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "wrong.jsonl"
            p.write_text("{}\n")
            with self.assertRaises(ValueError):
                m.load_rows(p)

    def test_recall_counts_unique_paragraph_not_duplicate_chunks(self):
        p = {"url": "https://example.org/musique/0"}
        q = {"url": "https://example.org/musique/1"}
        result = m.metrics([p, p, p, q], {0, 1})
        self.assertEqual(result["recall@3"], .5)
        self.assertEqual(result["complete@3"], 0)
        self.assertEqual(result["complete@5"], 1)

    def test_ranking_ablations_dont_mutate_shared_candidates(self):
        rows = [
            {"url": "https://example.org/a", "text": "facility geological sampling station", "lexical": .5, "semantic": .6},
            {"url": "https://example.org/b", "text": "facility geological sampling record", "lexical": .4, "semantic": .3},
        ]
        no_graph, no_edges = web.rank_candidates("facility", rows, use_graph=False)
        ranked, edges = web.rank_candidates("facility", rows)
        self.assertFalse(no_edges)
        self.assertTrue(edges)
        self.assertTrue(all(p["graph_boost"] > 0 for p in ranked))
        self.assertTrue(all(p["graph_boost"] == 0 for p in no_graph))
        self.assertFalse(any("score" in p for p in rows))

    def test_production_rank_same_with_precomputed_scores(self):
        rows = m.full_pool(pair(2, 1)[0])
        scores = [0.3, 0.8, 0.1]
        enriched = [{**p, "semantic": s} for p, s in zip(rows, scores)]
        expected, edges = web.rank_candidates("sample", enriched)
        with patch("src.semantic.public_encoder", return_value=object()), patch("src.semantic.similarities", return_value=scores):
            actual, actual_edges, neural = web.rerank("sample", rows)
        self.assertTrue(neural)
        self.assertEqual(expected, actual)
        self.assertEqual(edges, actual_edges)

    def test_guard_is_not_answerability(self):
        a, u = pair(2, 0)
        # Same corpus text, different gold labels: lexical guard can't establish support.
        self.assertEqual(m.gate_result(a, None)["allow"], m.gate_result(u, None)["allow"])
        self.assertEqual(web.missing_query_terms("Who operated the facility?",
            [{"title": "Operations", "text": "The facility was operated by Orbit."}]), [])

    def test_generation_probe_interleaves_pairs_by_hops(self):
        rows = [r for h in (2,3,4) for i in range(2) for r in pair(h,i)]
        got = gen.interleave_pairs(rows, "supplied")
        self.assertEqual([m.hop_count(r) for r in got[:6]], [2,2,3,3,4,4])
        self.assertEqual([r["answerable"] for r in got[:6]], [True,False]*3)
        self.assertEqual([m.hop_count(r) for r in gen.interleave_pairs(rows, "web")[:3]], [2,3,4])

    def test_reference_mention_is_not_correctness(self):
        self.assertTrue(gen.reference_mentioned([{"text": "Orbit Labs did not operate it."}], ["Orbit Labs"]))
        self.assertFalse(gen.reference_mentioned([{"text": "Orbital Laboratory."}], ["Orbit Labs"]))

    def test_manual_score_refuses_missing_rows_and_invalid_counts(self):
        records = [{"case_id": "a", "answered": True, "claim_count": 2, "citation_count": 3}]
        with self.assertRaises(ValueError):
            gen.score_review(records, [])
        with self.assertRaises(ValueError):
            gen.score_review(records, [{"case_id": "a", "answer_grade": "correct",
                                         "unsupported_claims": "3", "supported_citations": "3"}])
        result = gen.score_review(records, [{"case_id": "a", "answer_grade": "partial",
                                             "unsupported_claims": "1", "supported_citations": "2"}])
        self.assertEqual(result["strict_answer_accuracy_among_answered"], 0)
        self.assertEqual(result["unsupported_claim_rate"], .5)
        self.assertAlmostEqual(result["citation_support_rate"], 2/3)

    def test_supplied_runner_calls_no_actual_web_search(self):
        row = pair(2, 1)[0]
        with patch("benchmarks.musique_generation.research") as mock:
            mock.return_value = {"claims": [], "status": "insufficient_evidence", "steps": [],
                                 "evidence": []}
            result = gen.run_case(row, "supplied", "", "test-key")
            f = mock.call_args.kwargs["search"]
            supplied, status = f("rewrite", "ignored", None, None)
            self.assertEqual(status, "ok")
            self.assertEqual(len(supplied), len(row["paragraphs"]))
            self.assertFalse(any("is_supporting" in p for p in supplied))
        self.assertFalse(result["answered"])
        self.assertEqual(result["gold_cited_recall"], 0)


if __name__ == "__main__":
    unittest.main()
