"""Paired old-vs-new provided-context audit. Tune on development pairs, then freeze."""

import argparse
import csv
from datetime import date
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from benchmarks import musique as m
from src import semantic, web_research as web, web_selector as new

SEED = 2026121602
DEV_PER_HOP = 10
TEST_PER_HOP = 40
THRESHOLDS = (.30, .40, .50, .60)
COVERAGES = (.30, .50, .70)
TODAY = date(2026, 12, 16)


def split_pairs(rows, prior_ids, dev_per_hop=DEV_PER_HOP, test_per_hop=TEST_PER_HOP):
    remain = [r for r in rows if r["id"] not in prior_ids]
    chosen = m.sample_pairs(remain, dev_per_hop + test_per_hop, seed=SEED)
    dev, test = [], []
    for h in m.HOPS:
        rr = [r for r in chosen if m.hop_count(r) == h]
        dev.extend(rr[:2 * dev_per_hop])
        test.extend(rr[2 * dev_per_hop:])
    assert not ({r["id"] for r in dev} & {r["id"] for r in test})
    assert not ({r["id"] for r in chosen} & set(prior_ids))
    return dev, test


def score_map(question, groups):
    # Cache question/passage scores per context, shared across old/new ablations.
    # Same model, 96-token truncation; bounded batches, no network or inference fallback.
    texts = list(dict.fromkeys(p["text"] for candidates in groups for p in candidates))
    encoder = semantic.public_encoder()
    scores = []
    for i in range(0, len(texts), new.BATCH):
        scores.extend(semantic.similarities(encoder, question, texts[i:i+new.BATCH]))
    if len(texts) != len(scores) or not all(-1.01 <= float(s) <= 1.01 for s in scores):
        raise RuntimeError("Invalid MiniLM output")
    return dict(zip(texts, [round(float(s), 5) for s in scores]))


def row_metrics(row, old, new_c, old_ranked, alternatives):
    gold = m.gold_indices(row)
    result = {"id": row["id"], "answerable": row["answerable"], "hops": m.hop_count(row)}
    question = row["question"]
    old_allow = bool(old_ranked and not web.missing_query_terms(question, old_ranked))
    result["legacy"] = {"allow": old_allow}
    if row["answerable"]:
        result["legacy"].update(m.metrics(old_ranked, gold))
        result["legacy"]["candidate_complete"] = int(gold <= {m.paragraph_id(p) for p in old})
        result["legacy"]["allow_without_all_gold@8"] = int(old_allow and not result["legacy"]["complete@8"])
    for name, evidence in alternatives.items():
        missing = web.missing_query_terms(question, evidence)
        coverage = 1 - len(missing)/max(1, len(web.words(question)))
        peak = max((p["semantic"] for p in evidence), default=-1)
        metrics = {"coverage": coverage, "peak": peak, "nonempty": bool(evidence), "exact": not missing}
        if row["answerable"]:
            metrics.update(m.metrics(evidence, gold))
            metrics["candidate_complete"] = int(gold <= {m.paragraph_id(p) for p in new_c})
        result[name] = metrics
    return result


def run_context(row):
    question = row["question"]
    rows = m.source_rows(row)
    old, _ = web.collect(question, rows, None, TODAY)
    new_c, _ = new.collect(question, rows, None, TODAY)
    scores = score_map(question, [old, new_c])
    old = [{**p, "semantic": scores[p["text"]]} for p in old]
    old_ranked, _ = web.rank_candidates(question, old)
    enriched, neural = new.scored_candidates(question, new_c, score=lambda _, texts: [scores[t] for t in texts])
    if not neural:
        raise RuntimeError("No neural scores")
    alternatives = {kind: new.rank(question, enriched, neural=True, strategy=kind)[0]
                    for kind in ("dense", "dense_graph")}
    return row_metrics(row, old, new_c, old_ranked[:8], alternatives)


def run_rows(rows, label):
    results = []
    for i, row in enumerate(rows, 1):
        results.append(run_context(row))
        if i % 20 == 0 or i == len(rows):
            print(f"{label}: {i}/{len(rows)}", flush=True)
    return results


def allows(record, policy):
    values = record[policy["ranking"]]
    return bool(values["nonempty"] and (values["exact"] or
        (values["peak"] >= policy["threshold"] and values["coverage"] >= policy["coverage"])))


def gate_rates(records, fn):
    a = [r for r in records if r["answerable"]]
    u = [r for r in records if not r["answerable"]]
    tpr = mean(fn(r) for r in a)
    fpr = mean(fn(r) for r in u)
    return {"answerable_allow": round(tpr, 6), "unanswerable_allow": round(fpr, 6),
            "balanced_accuracy": round((tpr + 1 - fpr)/2, 6)}


def choose_policy(dev):
    a = [r for r in dev if r["answerable"]]
    rankings = {kind: {k: mean(r[kind][k] for r in a) for k in ("complete@8", "recall@8")}
                for kind in ("dense", "dense_graph")}
    kind = max(rankings, key=lambda r: (rankings[r]["complete@8"], rankings[r]["recall@8"], r=="dense"))
    trials = []
    for t in THRESHOLDS:
        for c in COVERAGES:
            policy = {"ranking": kind, "threshold": t, "coverage": c}
            rates = gate_rates(dev, lambda r: allows(r, policy))
            trials.append({"policy": policy, **rates})
    feasible = [x for x in trials if x["answerable_allow"] >= .40] or trials
    best = max(feasible, key=lambda x: (x["balanced_accuracy"], -x["unanswerable_allow"], x["policy"]["threshold"], x["policy"]["coverage"]))
    return best["policy"], {"ranking_trials": rankings, "gate_trials": trials, "selected": best,
                            "rule": "Choose Complete@8 then Recall@8 on dev; choose gate by balanced accuracy among policies allowing >=40% answerable dev contexts if feasible."}


def summarize(records, policy):
    answerable = [r for r in records if r["answerable"]]
    mkeys = ["recall@3", "complete@3", "recall@5", "complete@5", "recall@8", "complete@8", "candidate_complete"]
    stats = {kind: {k: round(mean(r[kind][k] for r in answerable), 6) for k in mkeys}
             for kind in ("legacy", "dense", "dense_graph")}
    old_gate = gate_rates(records, lambda r: r["legacy"]["allow"])
    new_gate = gate_rates(records, lambda r: allows(r, policy))
    new_gate["allow_without_all_gold@8"] = round(mean(allows(r, policy) and not r[policy["ranking"]]["complete@8"] for r in answerable),6)
    old_gate["allow_without_all_gold@8"] = round(mean(r["legacy"]["allow_without_all_gold@8"] for r in answerable),6)
    paired = [{"hops": r["hops"], "retrieval": {"old": r["legacy"], "new": r[policy["ranking"]]}} for r in answerable]
    return {"answerable": len(answerable), "unanswerable": len(records)-len(answerable),
            "retrieval": stats, "old_gate": old_gate, "new_gate": new_gate,
            "complete8_change": m.paired_interval(paired, "old", "new", key="complete@8"),
            "gate_scope": "Pre-synthesis eligibility only; not generated answer accuracy, final abstention, or hallucination."}


def write_ledger(path, dev, test, policy):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        fields = ["split","id","hops","answerable","old_complete8","new_complete8","old_recall8","new_recall8","old_candidate_complete","new_candidate_complete","old_allow","new_allow"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for split, records in [("development",dev),("evaluation",test)]:
            for r in records:
                a,b=r["legacy"],r[policy["ranking"]]
                w.writerow({"split":split,"id":r["id"],"hops":r["hops"],"answerable":r["answerable"],
                    "old_complete8":a.get("complete@8",""),"new_complete8":b.get("complete@8",""),
                    "old_recall8":a.get("recall@8",""),"new_recall8":b.get("recall@8",""),
                    "old_candidate_complete":a.get("candidate_complete",""),
                    "new_candidate_complete":b.get("candidate_complete",""),
                    "old_allow":a["allow"],"new_allow":allows(r,policy)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/musique_full_v1.0_dev.jsonl")
    p.add_argument("--prior", default="results/musique-full-dev-600.json")
    p.add_argument("--output", default="results/musique-upgrade.json")
    p.add_argument("--ledger", default="results/musique-upgrade-audit.csv")
    cfg = p.parse_args()
    prior = json.loads(Path(cfg.prior).read_text(encoding="utf-8"))
    dev_rows, test_rows = split_pairs(m.load_rows(cfg.data), set(prior["pair_ids"]))
    start = perf_counter()
    dev = run_rows(dev_rows, "Development")
    policy, development = choose_policy(dev)
    # Freeze selection before scoring the untouched cases.
    print("Frozen development policy:", json.dumps(policy), flush=True)
    evaluation = run_rows(test_rows, "Evaluation")
    report = {"dataset_sha256": m.DATA_HASH, "seed": SEED, "excluded_prior_pairs": len(prior["pair_ids"]),
              "dev_pairs_per_hop": DEV_PER_HOP, "evaluation_pairs_per_hop": TEST_PER_HOP,
              "development_ids": [r["id"] for r in dev_rows if r["answerable"]],
              "evaluation_ids": [r["id"] for r in test_rows if r["answerable"]],
              "policy": policy, "development_selection": development,
              "development": summarize(dev,policy), "evaluation": summarize(evaluation,policy),
              "protocol": "Provided contexts only. Same cached quantized MiniLM scores for overlapping old/new passages; no planner, web, LLM or generation calls. Old 300 pair IDs excluded. New dev/test split disjoint; policy selected only on dev.",
              "elapsed_seconds": round(perf_counter()-start, 2)}
    Path(cfg.output).parent.mkdir(parents=True,exist_ok=True)
    Path(cfg.output).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    write_ledger(cfg.ledger,dev,evaluation,policy)
    print(json.dumps(report["evaluation"],indent=2))


if __name__ == "__main__":
    main()
