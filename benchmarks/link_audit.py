"""Paired evaluation of the passage-link mechanism. No generation or network access needed."""
import argparse
from collections import Counter
import json
import platform
from pathlib import Path
from statistics import mean
import time

import numpy as np
from scipy.stats import binomtest

from benchmarks import document_iterative as previous, musique
from benchmarks.document_audit import source, read, write
from src import adaptive_retrieval as adaptive, iterative_retrieval as iterative
from src.document_api import build
from src.document_retrieval import passage_vectors, adaptive_fuse
from src.semantic import public_encoder, HASHES

ROOT = Path(__file__).resolve().parents[1] / "results"
PLAN = ROOT / "links-plan.json"
SEED = 20261221
METHODS = ["tfidf", "minilm", "adaptive", "no_links", "iterative"]
K, LIMIT = 5, 12000


def prior_ids():
    used = previous.excluded_ids()
    for file, key in [
        ("document-iterative-manifest", "development_ids"),
        ("document-iterative-manifest", "evaluation_ids"),
        ("document-iterative-generation-manifest", "pair_ids"),
        ("document-generation-diagnostic-suite", "source_pair_ids"),
    ]:
        used.update(read(ROOT / (file + ".json"))[key])
    return used


def canonical_question(row):
    return " ".join(row["question"].casefold().split())


def make_plan(rows):
    used = prior_ids()
    old = {canonical_question(r) for r in rows if r["id"] in used}
    counts = Counter(canonical_question(r) for r in rows if r["answerable"])
    pool = [r for r in rows if r["id"] not in used and canonical_question(r) not in old
            and counts[canonical_question(r)] == 1]
    selected = musique.sample_pairs(pool, per_hop=40, seed=SEED)
    return dict(dataset=musique.DATA_HASH, encoder=HASHES, seed=SEED, excluded_ids=len(used),
                ids=[r["id"] for r in selected if r["answerable"]], k=K, chars=LIMIT,
                methods=METHODS, adaptive=adaptive.SELECTED, iterative=iterative.SELECTED,
                policies=[list(adaptive.POLICIES[adaptive.SELECTED]), list(iterative.POLICIES[iterative.SELECTED])],
                primary="Complete@5, iterative minus no_links. Same features; remove all passage adjacency.",
                scope="Answerable MuSiQue-Full dev. No generation. Secondary comparisons descriptive.")


def transfer_plan(rows):
    """Secondary stress test. No exact prior support paragraph or component ID."""
    import random
    old = prior_ids() | set(read(PLAN)["ids"])
    texts, components = history(rows, old)
    previous_q = {canonical_question(r) for r in rows if r["id"] in old}
    pool = [r for r in rows if r["answerable"] and musique.hop_count(r)==2 and
            r["id"] not in old and canonical_question(r) not in previous_q]
    random.Random(SEED+1).shuffle(pool)
    ids = []
    for r in pool:
        sub = {q["id"] for q in r["question_decomposition"]}
        supports = {p["paragraph_text"].strip() for p in r["paragraphs"] if p["is_supporting"]}
        if sub & components or supports & texts or canonical_question(r) in previous_q:
            continue
        ids.append(r["id"])
        previous_q.add(canonical_question(r))
        texts.update(supports)
        components.update(sub)
        if len(ids) == 60:
            break
    if len(ids) != 60:
        raise ValueError("Insufficient eligible IDs")
    return dict(make_plan(rows), ids=ids, seed=SEED+1, excluded_ids=len(old),
                scope="Secondary two-hop support-disjoint stress test. Distractor reuse possible.")


def history(rows, old):
    components = {q["id"] for r in rows if r["id"] in old for q in r["question_decomposition"]}
    texts = {p["paragraph_text"].strip() for r in rows if r["id"] in old for p in r["paragraphs"]}
    return texts, components


def top(chunks, scores, positive):
    used, selected = 0, []
    for i in sorted(range(len(chunks)), key=lambda j: (-scores[j], chunks[j]["id"])):
        size = len(chunks[i]["text"])
        if (positive and scores[i] <= 0) or used + size > LIMIT:
            continue
        selected.append(chunks[i])
        used += size
        if len(selected) == K:
            break
    return selected


def select(question, index, features, method):
    if method in ("tfidf", "minilm"):
        key = "lex" if method == "tfidf" else "sem"
        return top(index["chunks"], features[key][0], method == "tfidf")
    if method == "no_links":
        features = dict(features, links=[{} for _ in index["chunks"]])
    result = adaptive_fuse(question, index, K, prepared=features, iterative=method != "adaptive")
    if result["reasoning"]["status"] == "supported":
        raise ValueError("Unexpected typed path would confound the link ablation")
    return result["evidence"]


def run(rows, plan, out):
    public_encoder()
    old = prior_ids()
    if plan["seed"] == SEED+1:
        old.update(read(PLAN)["ids"])
    prior_text, prior_components = history(rows, old)
    lookup = {r["id"]:r for r in rows if r["answerable"]}
    if len(lookup) * 2 != len(rows):
        raise ValueError("Duplicate or incomplete source")
    out.mkdir(parents=True, exist_ok=False)
    write(out / PLAN.name, plan)
    with (out / "pairs.jsonl").open("x", encoding="utf8") as f:
        for j, qid in enumerate(plan["ids"]):
            row = lookup[qid]
            doc, pages = source(row)
            idx = build([doc], None)
            start = time.perf_counter()
            data = adaptive.features(row["question"], idx, passage_vectors)
            feature_ms = (time.perf_counter() - start) * 1000
            if data["sem"] is None:
                raise RuntimeError("No neural features. Refuse silent fallback.")
            choices = {}
            for method in METHODS:
                ev = select(row["question"], idx, data, method)
                choices[method] = [[pages[c["page"]], len(c["text"])] for c in ev]
            # Evaluation only, after all methods have returned their evidence.
            record = dict(id=qid, gold=sorted(musique.gold_indices(row)), choices=choices,
                          feature_ms=round(feature_ms, 3),
                          shared_component=any(q["id"] in prior_components for q in row["question_decomposition"]),
                          shared_support=any(p["paragraph_text"].strip() in prior_text
                                             for p in row["paragraphs"] if p["is_supporting"]))
            print(json.dumps(record), file=f, flush=True)
            if (j+1) % 10 == 0:
                print(j+1, "cases", flush=True)
    write(out/"environment.json", {"platform":platform.platform(), "python":platform.python_version(),
                                   "numpy":np.__version__})


def contrast(records, control):
    diffs = {h: [] for h in musique.HOPS}
    for r in records:
        diffs[musique.hop_count(r)].append(r["iterative"] - r[control])
    rng = np.random.default_rng(SEED)
    draws = sum(rng.choice(d, size=(10000,len(d))).sum(axis=1) for d in diffs.values() if d)
    values = [x for group in diffs.values() for x in group]
    w, l = values.count(1), values.count(-1)
    return dict(wins=w, losses=l, ties=len(values)-w-l, delta_pp=100*mean(values),
                ci95_pp=list(np.percentile(draws*100/len(values), [2.5,97.5])),
                exact_p=binomtest(w, w+l).pvalue if w+l else 1.0)


def summarize(plan, rows):
    transfer = plan["seed"] == SEED+1
    expected = {2:60} if transfer else {2:40,3:40,4:40}
    used = prior_ids()
    if transfer:
        used.update(read(PLAN)["ids"])
        if any(r["shared_component"] or r["shared_support"] for r in rows):
            raise ValueError("Transfer overlap")
    if ([r["id"] for r in rows] != plan["ids"] or len(set(plan["ids"])) != sum(expected.values())
            or set(plan["ids"]) & used or Counter(map(musique.hop_count,rows)) != expected):
        raise ValueError("Cohort mismatch")
    records = []
    for row in rows:
        gold = set(row["gold"])
        if (len(gold) != musique.hop_count(row) or len(gold) != len(row["gold"])
                or any(type(i) is not int or not 0 <= i < 20 for i in gold)
                or set(row["choices"]) != set(METHODS)):
            raise ValueError("Malformed labels or methods")
        scores = {"id":row["id"]}
        for m, choices in row["choices"].items():
            if (len(choices)>K or sum(s for _,s in choices)>LIMIT or
                    any(type(i) is not int or not 0 <= i < 20 or type(s) is not int or s<1 for i,s in choices)):
                raise ValueError("Invalid passage or over budget")
            hits = gold.intersection(i for i,_ in choices)
            scores[m] = int(hits == gold)
            scores[m+"_recall"] = len(hits)/len(gold)
        records.append(scores)

    def group(rs):
        return {m:dict(complete=sum(r[m] for r in rs), n=len(rs), recall=mean(r[m+"_recall"] for r in rs))
                for m in METHODS}

    return dict(overall=group(records),
                by_hop={str(h):group([r for r in records if musique.hop_count(r)==h]) for h in expected},
                prior_overlap={key:sum(r[key] for r in rows) for key in ("shared_component","shared_support")},
                iterative_minus={m:contrast(records,m) for m in METHODS[:-1]})


def replay(folder, manifest=PLAN):
    plan = read(folder / PLAN.name)
    if (plan != read(manifest) or plan["chars"] != LIMIT or plan["k"] != K or
            plan["methods"] != METHODS or plan["dataset"] != musique.DATA_HASH or plan["encoder"] != HASHES
            or (plan["adaptive"],plan["iterative"]) != (adaptive.SELECTED, iterative.SELECTED)
            or plan["policies"] != [list(adaptive.POLICIES[adaptive.SELECTED]),list(iterative.POLICIES[iterative.SELECTED])]):
        raise ValueError("Plan changed")
    rows = [json.loads(line) for line in (folder/"pairs.jsonl").read_text().splitlines()]
    return summarize(plan, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["freeze","run","check"])
    p.add_argument("--data", default="data/musique_full_v1.0_dev.jsonl")
    p.add_argument("--out", type=Path, default=ROOT/"links")
    p.add_argument("--transfer", action="store_true")
    args = p.parse_args()
    manifest = ROOT/"transfer-plan.json" if args.transfer else PLAN
    if args.transfer and args.out == ROOT/"links":
        args.out = ROOT/"transfer"
    if args.action == "check":
        if replay(args.out,manifest) != read(args.out/"summary.json"):
            raise ValueError("Result mismatch")
        print("Verified paired retrieval summary")
    else:
        data = musique.load_rows(args.data)
        frozen = transfer_plan(data) if args.transfer else make_plan(data)
        if args.action == "freeze":
            if manifest.exists():
                raise FileExistsError(manifest)
            write(manifest,frozen)
        else:
            if frozen != read(manifest):
                raise ValueError("Frozen design mismatch")
            run(data,frozen,args.out)
            write(args.out/"summary.json",replay(args.out,manifest))
