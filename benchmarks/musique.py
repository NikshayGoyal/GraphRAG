"""Independent MuSiQue-Full dev experiment: fixed candidate reranking and lexical gate audit.

No live providers, LLMs, or reference answers are used by the ranking functions.
Run from the repository root. Dataset must match the pinned SHA-256.
"""
import argparse
from collections import defaultdict
import csv
from datetime import date
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import re
from statistics import mean
from time import perf_counter

from src import semantic, web_research as web

DATA_URL = ("https://huggingface.co/datasets/voidful/MuSiQue/resolve/main/"
            "musique_full_v1.0_dev.jsonl")
DATA_HASH = "8cab31d56a3a1c4ef491b205a8dab3f1ac9c66e472098c6cf1de4e20294f7a4a"
SEED = 20261216
K_VALUES = (3, 5, 8)
HOPS = (2, 3, 4)


def hop_count(row):
    return int(row["id"][0])


def load_rows(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_HASH:
        raise ValueError("Unexpected dataset bytes; use the pinned full dev JSONL.")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 4834:
        raise ValueError("Unexpected development split size.")
    return rows


def sample_pairs(rows, per_hop=100, *, seed=SEED):
    """Keep both variants of each question together; equal hop strata."""
    groups = defaultdict(dict)
    for r in rows:
        group = groups[r["id"]]
        if r["answerable"] in group:
            raise ValueError("Duplicate variant ID")
        group[r["answerable"]] = r
    strata = defaultdict(list)
    for id_, variants in groups.items():
        if set(variants) != {False, True} or variants[False]["question"] != variants[True]["question"]:
            raise ValueError("Expected matched answerable/unanswerable variants")
        strata[hop_count(variants[True])].append(id_)
    rng = random.Random(seed)
    selected = []
    for h in HOPS:
        if not 1 <= per_hop <= len(strata[h]):
            raise ValueError(f"pairs-per-hop outside 1..{len(strata[h])}")
        selected.extend(rng.sample(sorted(strata[h]), per_hop))
    return [groups[i][answerable] for i in selected for answerable in (True, False)]


def source_rows(row):
    """Unique reserved example.org links are local paragraph IDs, not real URLs."""
    return [{"url": f"https://example.org/musique/{p['idx']}",
             "title": p["title"], "raw_content": p["paragraph_text"]}
            for p in row["paragraphs"]]


def paragraph_id(p):
    return int(p["url"].rsplit("/", 1)[1])


def gold_indices(row):
    return {p["idx"] for p in row["paragraphs"] if p["is_supporting"]}


def full_pool(row):
    anchors = web.words(row["question"])
    candidates = []
    for p in source_rows(row):
        # Normalize the exact paragraph; use the web collector's lexical formula.
        text = web.clean(p["raw_content"], 24000)
        title = web.clean(p["title"], 180)
        score = (len(anchors & web.words(text)) + .25 * len(anchors & web.words(title))) / max(1, len(anchors))
        candidates.append({"url": p["url"], "title": title, "text": text,
                           "lexical": score, "published_date": None})
    return candidates


def rank_pool(question, candidates, encoder=None):
    """Ablate only scoring: every full-pool comparator sees the same paragraphs."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    t = perf_counter()
    matrix = TfidfVectorizer(ngram_range=(1, 1)).fit_transform(
        [question] + [p["title"] + " " + p["text"] for p in candidates])
    tfidf = cosine_similarity(matrix[0], matrix[1:]).ravel()
    results = {"tfidf": ([candidates[i] for i in sorted(range(len(candidates)), key=lambda i: -tfidf[i])],
                        (perf_counter() - t) * 1000)}
    t = perf_counter()
    lexical, _ = web.rank_candidates(question, candidates, use_graph=False)
    lexical_ms = (perf_counter() - t) * 1000
    results["lexical"] = (lexical, lexical_ms)
    t = perf_counter()
    graph, _ = web.rank_candidates(question, candidates)
    results["lexical_graph"] = (graph, (perf_counter() - t) * 1000)
    if encoder is not None:
        t = perf_counter()
        scores = semantic.similarities(encoder, question, [p["text"] for p in candidates])
        semantic_ms = (perf_counter() - t) * 1000
        if len(scores) != len(candidates) or not all(-1.01 <= float(s) <= 1.01 for s in scores):
            raise ValueError("Invalid semantic scores")
        t = perf_counter()
        enriched = [{**p, "semantic": round(float(s), 5)} for p, s in zip(candidates, scores)]
        dense = sorted(enriched, key=lambda p: p["semantic"], reverse=True)
        results["minilm"] = (dense, semantic_ms + (perf_counter() - t) * 1000)
        t = perf_counter()
        hybrid, _ = web.rank_candidates(question, enriched, use_graph=False)
        results["lexical_minilm"] = (hybrid, semantic_ms + (perf_counter() - t) * 1000)
        t = perf_counter()
        graph, _ = web.rank_candidates(question, enriched)
        results["lexical_minilm_graph"] = (graph, semantic_ms + (perf_counter() - t) * 1000)
    return results


def metrics(ranked, gold):
    if not gold:
        raise ValueError("Retrieval coverage is scored only for answerable contexts")
    out = {}
    for k in K_VALUES:
        hit = gold & {paragraph_id(p) for p in ranked[:k]}
        out[f"recall@{k}"] = len(hit) / len(gold)
        out[f"complete@{k}"] = int(hit == gold)
    return out


def gate_result(row, encoder):
    """Run deployed candidate collection + reranker against supplied, not live, passages."""
    question = row["question"]
    t = perf_counter()
    candidates, _ = web.collect(question, source_rows(row), None, date(2026, 12, 16))
    candidate_ids = {paragraph_id(p) for p in candidates}
    if encoder is None:
        ranked, _ = web.rank_candidates(question, candidates)
        evidence = ranked[:8]
    else:
        # Production uses the same cached public_encoder and lexical/graph scoring.
        evidence, _, neural = web.rerank(question, candidates)
        if candidates and not neural:
            raise RuntimeError("Production semantic inference failed; do not silently label fallback as MiniLM")
    missing = web.missing_query_terms(question, evidence)
    allow = bool(evidence and not missing)
    gold = gold_indices(row)
    out = {"allow": allow, "candidate_count": len(candidates),
           "unmatched_terms": len(missing), "latency_ms": (perf_counter() - t) * 1000}
    if row["answerable"]:
        out.update(metrics(evidence, gold))
        out["candidate_complete"] = int(gold <= candidate_ids)
        out["allow_without_all_gold@8"] = int(allow and not out["complete@8"])
    return out


def aggregate(rows):
    keys = list(rows[0])
    return {k: round(mean(r[k] for r in rows), 6) for k in keys}


def paired_interval(records, a, b, key="complete@5", n=2000):
    """Stratified paired bootstrap for the graph-only increment (percentage points)."""
    strata = defaultdict(list)
    for row in records:
        strata[row["hops"]].append(row["retrieval"][b][key] - row["retrieval"][a][key])
    diffs = [v for group in strata.values() for v in group]
    rng = random.Random(SEED + 1)
    means = sorted(mean(v for group in strata.values() for v in rng.choices(group, k=len(group)))
                   for _ in range(n))
    return {"difference_pp": round(100 * mean(diffs), 3),
            "paired_bootstrap_95_pp": [round(100 * means[int(.025 * n)], 3),
                                      round(100 * means[min(n - 1, int(.975 * n))], 3)],
            "resamples": n, "baseline": a, "variant": b, "metric": key}


def summarize(records, neural):
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    variants = list(answerable[0]["retrieval"])
    comparison = {name: aggregate([r["retrieval"][name] for r in answerable]) for name in variants}
    by_hop = {str(h): {name: aggregate([r["retrieval"][name] for r in answerable if r["hops"] == h])
                        for name in variants} for h in HOPS}
    gate_a = aggregate([r["gate"] for r in answerable])
    gate_u = aggregate([r["gate"] for r in unanswerable])
    return {"answerable_count": len(answerable), "unanswerable_count": len(unanswerable),
            "full_pool_retrieval": comparison, "full_pool_by_hop": by_hop,
            "graph_increment": paired_interval(answerable,
                "lexical_minilm" if neural else "lexical",
                "lexical_minilm_graph" if neural else "lexical_graph"),
            "production_candidate_pipeline_answerable": gate_a,
            "production_candidate_pipeline_unanswerable": gate_u,
            "guard_balanced_accuracy": round((gate_a["allow"] + (1 - gate_u["allow"])) / 2, 6),
            "guard_scope": "pre-synthesis lexical eligibility only; not final abstention or hallucination accuracy"}


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def write_audit(path, records):
    """Compact per-context score ledger, without question text or source passages."""
    methods = list(next(r["retrieval"] for r in records if r["answerable"]))
    columns = ["id", "answerable", "hops", "gate_allow", "gate_candidate_count",
               "gate_candidate_complete", "gate_complete@8", "gate_allow_without_all_gold@8"]
    columns += [method + "_" + metric for method in methods
                for metric in ("recall@5", "complete@5", "complete@8")]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for r in records:
            row = {k: r[k] for k in ("id", "answerable", "hops")}
            gate = r["gate"]
            for k in ("allow", "candidate_count", "candidate_complete", "complete@8", "allow_without_all_gold@8"):
                row["gate_" + k] = gate.get(k, "")
            for method, values in r.get("retrieval", {}).items():
                for metric in ("recall@5", "complete@5", "complete@8"):
                    row[method + "_" + metric] = round(values[metric], 6)
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/musique_full_v1.0_dev.jsonl")
    parser.add_argument("--pairs-per-hop", type=int, default=100)
    parser.add_argument("--without-neural", action="store_true", help="Explicit lexical-only run; not comparable to neural results")
    parser.add_argument("--output", default="results/musique-eval.json")
    parser.add_argument("--details", default="results/musique-eval.jsonl")
    parser.add_argument("--audit", help="Optional compact per-case CSV without text")
    args = parser.parse_args()
    rows = sample_pairs(load_rows(args.data), args.pairs_per_hop)
    encoder = None if args.without_neural else semantic.public_encoder()
    # Warm model before measuring retrieval latency.
    if encoder is not None:
        semantic.similarities(encoder, "warmup", ["warmup passage"])
    records = []
    for index, row in enumerate(rows, 1):
        item = {"id": row["id"], "answerable": row["answerable"], "hops": hop_count(row)}
        if row["answerable"]:
            ranked = rank_pool(row["question"], full_pool(row), encoder)
            item["retrieval"] = {name: {**metrics(p, gold_indices(row)), "latency_ms": ms}
                                 for name, (p, ms) in ranked.items()}
        item["gate"] = gate_result(row, encoder)
        records.append(item)
        if index % 50 == 0:
            print(f"Evaluated {index}/{len(rows)} contexts", flush=True)
    report = {"dataset": "MuSiQue-Full v1.0 development", "dataset_sha256": DATA_HASH,
              "sample_seed": SEED, "pairs_per_hop": args.pairs_per_hop,
              "pair_ids": [r["id"] for r in rows if r["answerable"]],
              "neural": encoder is not None, "encoder": "all-MiniLM-L6-v2 quantized ONNX; max 96 tokens; 1 thread" if encoder else None,
              "python": platform.python_version(), "machine": platform.machine(),
              "library_versions": {p: package_version(p) for p in ["onnxruntime", "tokenizers", "numpy", "scikit-learn"]},
              "protocol": "Rank supplied paragraphs; no web search, no LLM answers, no training or weight tuning. Equal hop strata.",
              **summarize(records, encoder is not None)}
    for filename in (args.output, args.details):
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    Path(args.details).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    if args.audit:
        write_audit(args.audit, records)
    print(json.dumps({k: v for k, v in report.items() if k != "pair_ids"}, indent=2))


if __name__ == "__main__":
    main()
