"""Local-only, human-reviewed answer quality evaluation on fresh paired contexts.

prepare and audit need no external API. generate explicitly opts in to bounded
Gemini calls using user-owned credentials. No live search, no gold in prompts.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from datetime import date
from statistics import mean
from time import perf_counter

from benchmarks import musique as m
from src import web_research as web, web_selector as selector
from src.gemini_client import GeminiClient

SEED = 2026121603
PILOT_PER_HOP = 2
EVAL_PER_HOP = 20
SCOPE = "MuSiQue-Full supplied contexts; not live web answer accuracy."
LABELS = {"supported", "unsupported", "uncertain"}
GRADE = {"correct", "partial", "incorrect"}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_manifest(rows, prior, upgrade, *, pilot=PILOT_PER_HOP, evaluation=EVAL_PER_HOP):
    excluded = set(prior["pair_ids"]) | set(upgrade["development_ids"]) | set(upgrade["evaluation_ids"])
    pool = [row for row in rows if row["id"] not in excluded]
    chosen = m.sample_pairs(pool, pilot + evaluation, seed=SEED)
    partitions = {"pilot": [], "evaluation": []}
    for h in m.HOPS:
        group = [row for row in chosen if m.hop_count(row) == h and row["answerable"]]
        partitions["pilot"].extend(row["id"] for row in group[:pilot])
        partitions["evaluation"].extend(row["id"] for row in group[pilot:])
    assert not set(partitions["pilot"]) & set(partitions["evaluation"])
    assert not (set(partitions["pilot"]) | set(partitions["evaluation"])) & excluded
    return {"dataset_sha256": m.DATA_HASH, "seed": SEED, "excluded_pair_count": len(excluded),
            "pilot_pairs_per_hop": pilot, "evaluation_pairs_per_hop": evaluation,
            "splits": partitions, "scope": SCOPE}


def selected_rows(rows, manifest, split):
    if manifest["dataset_sha256"] != m.DATA_HASH or manifest["seed"] != SEED:
        raise ValueError("Unrecognized evaluation manifest")
    ids = manifest["splits"][split]
    if len(ids) != len(set(ids)) or set(manifest["splits"]["pilot"]) & set(manifest["splits"]["evaluation"]):
        raise ValueError("Invalid split membership")
    # Preserve pairs and cycle through hop strata; never use answer labels in ranking.
    index = {(r["id"], r["answerable"]): r for r in rows}
    return [index[id_, is_answerable] for id_ in ids for is_answerable in (True, False)]


def case_id(row):
    return row["id"] + ("-A" if row["answerable"] else "-U")


def answer_record(row, result, seconds, events):
    # Gold data is attached after model execution, for reviewers only.
    evidence = {p["id"]: p for p in result["evidence"]}
    claims = result["claims"]
    if (result["status"] == "answered") != bool(claims):
        raise ValueError("Inconsistent answer status")
    for claim in claims:
        for c in claim["citations"]:
            if c["id"] not in evidence or c["quote"] not in evidence[c["id"]]["text"]:
                raise ValueError("Invalid citation in final response")
    cited = {m.paragraph_id(evidence[c["id"]]) for claim in claims for c in claim["citations"]}
    gold = m.gold_indices(row)
    retrieved = {m.paragraph_id(p) for p in evidence.values()}
    return {"case_id": case_id(row), "pair_id": row["id"], "hops": m.hop_count(row),
            "question": row["question"], "reference_answerable": row["answerable"],
            "reference_answer": row["answer"] if row["answerable"] else None,
            "reference_aliases": row["answer_aliases"] if row["answerable"] else [],
            "gold_paragraph_ids": sorted(gold) if row["answerable"] else [],
            "gold_retrieved": len(retrieved & gold) if row["answerable"] else None,
            "gold_cited": len(cited & gold) if row["answerable"] else None,
            "status": result["status"], "answered": bool(claims),
            "provider_failure": any(s["status"] != "ok" for s in result["steps"]),
            "latency_seconds": round(seconds, 4), "provider_events": events,
            "research": result}


def run_case(row, client, *, experimental_relaxation=False):
    def fixed_search(*_):
        return m.source_rows(row), "ok"
    start = perf_counter()
    # Explicitly use the same research path as the application, with an offline
    # corpus adapter. Gemini sees only question and retrieved evidence, no labels.
    result = web.research(row["question"], "local-corpus", client.api_key,
                          search=fixed_search, complete=client.complete,
                          experimental_relaxation=experimental_relaxation)
    return answer_record(row, result, perf_counter() - start, client.events)


def audit(rows):
    """No provider calls. Measure deployed strict eligibility and evidence coverage."""
    records = []
    for i, row in enumerate(rows, 1):
        p = web.research(row["question"], "local-corpus",
                         search=lambda *_: (m.source_rows(row), "ok"), today=date(2026, 12, 16))
        if p["candidate_count"] and not p["semantic_matching"]:
            raise RuntimeError("MiniLM not available; refusing to label fallback as neural")
        gold = m.gold_indices(row)
        got = {m.paragraph_id(e) for e in p["evidence"]}
        experimental, _, _ = selector.eligibility(row["question"], p["evidence"],
                            neural=p["semantic_matching"], days=p["window_days"],
                            ambiguous=p["ambiguous"], experimental_relaxation=True)
        records.append({"case_id": case_id(row), "pair_id": row["id"], "hops": m.hop_count(row),
                        "answerable": row["answerable"], "eligible": p["status"] == "retrieved",
                        "experimental_eligible": experimental,
                        "complete8": int(gold <= got) if row["answerable"] else None,
                        "retrieved": len(got)})
        if i % 20 == 0 or i == len(rows):
            print(f"Audited {i}/{len(rows)} contexts.", flush=True)
    a = [r for r in records if r["answerable"]]
    u = [r for r in records if not r["answerable"]]
    return {"scope": SCOPE, "answerable": len(a), "unanswerable": len(u),
            "complete8": mean(r["complete8"] for r in a),
            "answerable_eligibility": mean(r["eligible"] for r in a),
            "unanswerable_eligibility": mean(r["eligible"] for r in u),
            "experimental_answerable_eligibility": mean(r["experimental_eligible"] for r in a),
            "experimental_unanswerable_eligibility": mean(r["experimental_eligible"] for r in u),
            "warning": "Retrieval and pre-synthesis eligibility only; no generated answers measured.",
            "records": records}


def write_csv(path, rows, columns):
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def create_reviews(out, records):
    answers, claims, citations = [], [], []
    for case in records:
        if not case["answered"]:
            continue
        cid = case["case_id"]
        answers.append({"case_id": cid, "question": case["question"],
                        "reference_answerable": case["reference_answerable"],
                        "reference_answer": case["reference_answer"],
                        "answer": "\n".join(c["text"] for c in case["research"]["claims"]),
                        "grade": "", "notes": ""})
        evidence = {p["id"]: p for p in case["research"]["evidence"]}
        for claim in case["research"]["claims"]:
            key = cid + ":" + claim["id"]
            claims.append({"id": key, "case_id": cid, "claim": claim["text"],
                           "quoted_evidence": "\n".join(c["quote"] for c in claim["citations"]),
                           "support": "", "notes": ""})
            for i, cite in enumerate(claim["citations"], 1):
                citations.append({"id": key + f":{i}", "case_id": cid,
                                  "claim": claim["text"], "evidence_id": cite["id"],
                                  "quote": cite["quote"], "passage": evidence[cite["id"]]["text"],
                                  "support": "", "notes": ""})
    write_csv(out / "answer_review.csv", answers,
              ["case_id", "question", "reference_answerable", "reference_answer", "answer", "grade", "notes"])
    write_csv(out / "claim_review.csv", claims, ["id", "case_id", "claim", "quoted_evidence", "support", "notes"])
    write_csv(out / "citation_review.csv", citations,
              ["id", "case_id", "claim", "evidence_id", "quote", "passage", "support", "notes"])


def read_labels(path, key, label, expected, allowed):
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r[key] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError(f"Incomplete or duplicate judgments in {Path(path).name}")
    result = {r[key]: r[label].strip().lower() for r in rows}
    if not set(result.values()) <= allowed:
        raise ValueError(f"Unfilled or invalid judgments in {Path(path).name}")
    return result


def rate(n, d):
    return n / d if d else None


def score_records(records, grades, claim_labels, citation_labels):
    if len({r["case_id"] for r in records}) != len(records):
        raise ValueError("Duplicate cases")
    a = [r for r in records if r["reference_answerable"]]
    u = [r for r in records if not r["reference_answerable"]]
    aa = [r for r in a if r["answered"]]
    ua = [r for r in u if r["answered"]]
    expected_answers = {r["case_id"] for r in records if r["answered"]}
    expected_claims, expected_citations = set(), set()
    for r in records:
        for claim in r["research"]["claims"]:
            key = r["case_id"] + ":" + claim["id"]
            expected_claims.add(key)
            expected_citations.update(key + f":{i}" for i in range(1, len(claim["citations"]) + 1))
    for labels, expected, values in ((grades, expected_answers, GRADE),
                                     (claim_labels, expected_claims, LABELS),
                                     (citation_labels, expected_citations, LABELS)):
        if set(labels) != expected or not set(labels.values()) <= values:
            raise ValueError("All expected review labels must be complete and valid")
    correct = sum(grades[r["case_id"]] == "correct" for r in aa)
    all_claims = list(claim_labels.values())
    all_cites = list(citation_labels.values())
    return {"scope": SCOPE, "contexts": len(records), "answerable": len(a), "unanswerable": len(u),
            "answerable_answer_rate": rate(len(aa), len(a)),
            "unanswerable_false_answer_rate": rate(len(ua), len(u)),
            "strict_correct_all_answerable": rate(correct, len(a)),
            "strict_correct_among_answered_answerable": rate(correct, len(aa)),
            "reviewed_answers": len(expected_answers), "reviewed_claims": len(all_claims),
            "reviewed_citations": len(all_cites),
            "claim_unsupported_rate": rate(all_claims.count("unsupported"), len(all_claims)),
            "claim_uncertain_rate": rate(all_claims.count("uncertain"), len(all_claims)),
            "claim_support_rate": rate(all_claims.count("supported"), len(all_claims)),
            "citation_support_rate": rate(all_cites.count("supported"), len(all_cites)),
            "citation_uncertain_rate": rate(all_cites.count("uncertain"), len(all_cites)),
            "provider_failure_rate": rate(sum(r["provider_failure"] for r in records), len(records)),
            "latency_mean_seconds": mean(r["latency_seconds"] for r in records) if records else None,
            "note": "Human-reviewed supplied-context results only; unsupported and uncertain labels reported separately."}


def score_directory(out):
    records = [json.loads(line) for line in (out / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    provenance = read_json(out / "run.json")
    if not provenance.get("complete") or len(records) != provenance["expected_contexts"]:
        raise ValueError("Incomplete generation run; do not score a partial sample")
    ids = [r["case_id"] for r in records]
    if ids != provenance["case_ids"]:
        raise ValueError("Run case membership changed")
    answers = {r["case_id"] for r in records if r["answered"]}
    claim_keys, cite_keys = set(), set()
    for r in records:
        for c in r["research"]["claims"]:
            key = r["case_id"] + ":" + c["id"]
            claim_keys.add(key)
            cite_keys.update(key + f":{i}" for i in range(1, len(c["citations"]) + 1))
    return score_records(records, read_labels(out / "answer_review.csv", "case_id", "grade", answers, GRADE),
                         read_labels(out / "claim_review.csv", "id", "support", claim_keys, LABELS),
                         read_labels(out / "citation_review.csv", "id", "support", cite_keys, LABELS))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "audit", "generate", "score"])
    p.add_argument("--data", default="data/musique_full_v1.0_dev.jsonl")
    p.add_argument("--manifest", default="results/answer-quality-manifest.json")
    p.add_argument("--split", choices=["pilot", "evaluation"], default="pilot")
    p.add_argument("--out", default="results/answer-quality-run-pilot")
    p.add_argument("--gate", choices=["strict", "semantic-review"], default="strict",
                   help="Semantic-review is an experimental evaluator-only variant; not deployed.")
    p.add_argument("--model", default=None, help="Explicit Gemini model for a generation run")
    p.add_argument("--confirm-provider-calls", action="store_true")
    cfg = p.parse_args()
    out = Path(cfg.out)
    if cfg.action == "score":
        scores = score_directory(out)
        write_json(out / "reviewed-metrics.json", scores)
        print(json.dumps(scores, indent=2))
        return
    rows = m.load_rows(cfg.data)
    expected = build_manifest(rows, read_json("results/musique-full-dev-600.json"),
                              read_json("results/musique-upgrade.json"))
    if cfg.action == "prepare":
        path = Path(cfg.manifest)
        if path.exists() and read_json(path) != expected:
            raise ValueError("Existing manifest differs; not overwriting")
        write_json(path, expected)
        print(json.dumps({k: v for k, v in expected.items() if k != "splits"}, indent=2))
        return
    manifest = read_json(cfg.manifest)
    if manifest != expected:
        raise ValueError("Manifest does not match the frozen selection")
    chosen = selected_rows(rows, manifest, cfg.split)
    if cfg.action == "audit":
        report = audit(chosen)
        report["split"] = cfg.split
        report["manifest_sha256"] = digest(cfg.manifest)
        write_json(Path("results") / f"answer-quality-{cfg.split}-audit.json", report)
        print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))
        return
    if not cfg.confirm_provider_calls or not cfg.model:
        p.error("Generation requires --model and --confirm-provider-calls; may incur provider charges.")
    key = os.getenv("GEMINI_API_KEY", "")
    if not web.KEY.fullmatch(key):
        p.error("Set GEMINI_API_KEY in your local environment; never include it on the command line.")
    out.mkdir(parents=True, exist_ok=False)
    run = {"split": cfg.split, "manifest_sha256": digest(cfg.manifest), "model": cfg.model, "gate": cfg.gate,
           "max_provider_calls": 3 * len(chosen), "expected_contexts": len(chosen),
           "case_ids": [case_id(r) for r in chosen], "complete": False, "scope": SCOPE}
    write_json(out / "run.json", run)
    print(f"{len(chosen)} contexts; at most {run['max_provider_calls']} Gemini calls; no web search.", flush=True)
    records = []
    with (out / "cases.jsonl").open("x", encoding="utf-8") as f:
        for row in chosen:
            client = GeminiClient(key, model=cfg.model, max_attempts=1, timeout=10, max_output_tokens=2200)
            rec = run_case(row, client, experimental_relaxation=cfg.gate == "semantic-review")
            line = json.dumps(rec, ensure_ascii=False)
            if key in line:
                raise RuntimeError("Unexpected credential in output; refused to persist")
            f.write(line + "\n")
            f.flush()
            records.append(rec)
            print(rec["case_id"], rec["status"], flush=True)
    create_reviews(out, records)
    run["complete"] = True
    write_json(out / "run.json", run)
    print("Complete. Independently review all three CSVs before scoring.")


if __name__ == "__main__":
    main()
