"""Frozen CPU comparisons. Rank using only the question and original candidate pages."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from statistics import mean

import numpy as np

from benchmarks import link_audit as audit
from benchmarks.document_audit import read, source, write
from src import adaptive_retrieval as features, iterative_retrieval as it
from src.document_api import build
from src.document_graph import trace_plan
from src.document_retrieval import passage_vectors
from src.semantic import HASHES

ROOT = audit.ROOT / "validation"
SEED = 20261222
SIZES = {3: 10, 2: 120}
METHODS = ("bm25", "tfidf", "dense", "rrf", "feedback", "no_links", "permuted",
           "full_only", "lexical_graph", "iterative")
LIMIT = 12000
K = 5


def banned():
    return (audit.prior_ids() | set(read(audit.PLAN)["ids"])
            | set(read(audit.ROOT / "transfer-plan.json")["ids"])
            | set(read(audit.ROOT / "deep/plan.json")["ids"]))


def freeze(rows):
    old = banned()
    past = [r for r in rows if r["id"] in old]
    if {r["id"] for r in past} != old:
        raise ValueError("Unknown historical ID")
    def normalize(s):
        return " ".join(s.casefold().split())
    texts = {normalize(p["paragraph_text"]) for r in past for p in r["paragraphs"]}
    questions = {audit.canonical_question(r) for r in past}
    components = {q["id"] for r in past for q in r["question_decomposition"]}
    pool = [r for r in rows if r["answerable"] and r["id"] not in old]
    random.Random(SEED).shuffle(pool)
    ids = []
    for h, size in SIZES.items():
        count = 0
        for row in pool:
            if audit.musique.hop_count(row) != h:
                continue
            q = audit.canonical_question(row)
            supports = {normalize(p["paragraph_text"]) for p in row["paragraphs"] if p["is_supporting"]}
            parts = {v["id"] for v in row["question_decomposition"]}
            if q in questions or supports & texts or parts & components:
                continue
            ids.append(row["id"])
            questions.add(q)
            texts.update(supports)
            components.update(parts)
            count += 1
            if count == size:
                break
        if count != size:
            raise ValueError("Insufficient strictly eligible cases")
    return dict(ids=ids, seed=SEED, excluded=len(old), dataset=audit.musique.DATA_HASH,
                model=HASHES, methods=list(METHODS), k=K, chars=LIMIT,
                weights=list(it.POLICIES[it.SELECTED]),
                primary="Two-hop iterative minus no_links Complete@5. Three-hop descriptive only.")


def bm25(question, texts, k1=1.2, b=0.75):
    """Positive smoothed IDF, unique query terms and no stemming."""
    def tokenize(t):
        return [w for w in features.TOKEN.findall(t.casefold())
                if w not in features.ENGLISH_STOP_WORDS]
    docs = [Counter(tokenize(t)) for t in texts]
    lengths = [sum(d.values()) for d in docs]
    avg = mean(lengths) or 1
    scores = np.zeros(len(docs))
    for term in sorted(set(tokenize(question))):
        df = sum(term in d for d in docs)
        weight = math.log1p((len(docs)-df+0.5)/(df+0.5))
        for j, d in enumerate(docs):
            tf = d[term]
            scores[j] += weight * (k1+1)*tf / (tf+k1*(1-b+b*lengths[j]/avg))
    return scores


def order(scores, chunks):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], chunks[i]["id"]))


def fusion(sparse, dense, chunks):
    """RRF over BM25 matches and the full dense list. Zero BM25 gets no vote."""
    values = np.zeros(len(chunks))
    for scores, positive in [(sparse, True), (dense, False)]:
        for rank, i in enumerate(order(scores, chunks), 1):
            if not positive or scores[i] > 0:
                values[i] += 1 / (60 + rank)
    return values


def feedback(data):
    """Graph-free pseudo-relevance feedback. Mix original hybrid and current centroid."""
    chunks = data["chunks"]
    matrix = data["tfidf"][1]
    base = .35*features.unit(data["lex"][0]) + .65*features.unit(data["sem"][0])
    selected, used = [], 0
    for _ in range(K):
        scores = base
        if selected and matrix is not None:
            centroid = np.asarray(matrix[selected].mean(axis=0)).ravel()
            scores = .75*base + .25*features.unit(matrix @ centroid)
        pick = next((i for i in order(scores, chunks)
                     if i not in selected and used+len(chunks[i]["text"]) <= LIMIT), None)
        if pick is None:
            break
        selected.append(pick)
        used += len(chunks[pick]["text"])
    return [chunks[i] for i in selected]


def rank(question, idx, seed):
    if trace_plan(question, idx)["status"] == "supported":
        raise ValueError("Unexpected typed reservation")
    d = features.features(question, idx, passage_vectors)
    if d["sem"] is None:
        raise RuntimeError("MiniLM required")
    chunks, links = d["chunks"], d["links"]
    sparse = bm25(question, [c["text"] for c in chunks])
    dense = d["sem"][0]
    perm = list(range(len(chunks)))
    random.Random(seed).shuffle(perm)
    shuffled = [{} for _ in perm]
    for i, edges in enumerate(links):
        shuffled[perm[i]] = {perm[j]:attr for j,attr in edges.items()}
    def take(**changes):
        return it.rank(dict(d, **changes), question, top_k=K, max_chars=LIMIT)[0]
    choices = dict(
        bm25=audit.top(chunks, sparse, True),
        tfidf=audit.top(chunks, d["lex"][0], True),
        dense=audit.top(chunks, dense, False),
        rrf=audit.top(chunks, fusion(sparse,dense,chunks), False),
        feedback=feedback(d),
        no_links=take(links=[{} for _ in chunks]),
        permuted=take(links=shuffled),
        full_only=take(probes=d["probes"][:1], lex=d["lex"][:1], sem=d["sem"][:1]),
        lexical_graph=take(sem=None),
        iterative=take(),
    )
    return choices, links


def generate(dataset, dest):
    rows = audit.musique.load_rows(dataset)
    plan = read(ROOT/"plan.json")
    if freeze(rows) != plan:
        raise ValueError("Manifest mismatch")
    lookup = {r["id"]:r for r in rows if r["answerable"]}
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"cases.jsonl").open("x", encoding="utf8") as out:
        for j, key in enumerate(plan["ids"]):
            row = lookup[key]
            doc, pages = source(row)
            idx = build([doc], None)
            chunks = idx["chunks"]
            choices, links = rank(row["question"], idx, SEED+j)
            # Map chunks to their parent only after ranking. Keep IDs and sizes, no text.
            loc = {c["id"]:i for i,c in enumerate(chunks)}
            result = dict(id=key, gold=sorted(audit.musique.gold_indices(row)),
                          chunks=[[pages[c["page"]],len(c["text"])] for c in chunks],
                          links=[list(row_links) for row_links in links],
                          ranks={m:[loc[c["id"]] for c in picks] for m,picks in choices.items()})
            print(json.dumps(result, separators=(",",":")), file=out, flush=True)
            if (j+1) % 10 == 0:
                print(j+1, flush=True)


def validate(row):
    chunks, gold, ranks, edges = (row[k] for k in ("chunks","gold","ranks","links"))
    if (any(type(p) is not int or type(n) is not int or n <= 0 for p,n in chunks)
            or {p for p,_ in chunks} != set(range(20)) or len(edges) != len(chunks)
            or len(chunks) > 80 or len(gold) != audit.musique.hop_count(row)
            or any(type(i) is not int or i not in range(20) for i in gold)
            or len(set(gold)) != len(gold) or set(ranks) != set(METHODS)):
        raise ValueError("Bad passage inventory or gold labels")
    for i, picks in enumerate(edges + list(ranks.values())):
        if (len(picks) > (8 if i < len(edges) else K) or len(picks) != len(set(picks))
                or (i < len(edges) and i in picks) or any(type(p) is not int or not 0 <= p < len(chunks) for p in picks)):
            raise ValueError("Malformed neighbor list or selection")
    if any(sum(chunks[i][1] for i in picks)>LIMIT for picks in ranks.values()):
        raise ValueError("Exceeded character limit")


def summarize(rows):
    plan = read(ROOT/"plan.json")
    ids = [r["id"] for r in rows]
    if (ids != plan["ids"] or len(set(ids)) != len(ids) or set(ids)&banned()
            or Counter(map(audit.musique.hop_count,rows)) != SIZES or plan["seed"] != SEED
            or plan["dataset"] != audit.musique.DATA_HASH or plan["model"] != HASHES
            or plan["k"] != K or plan["chars"] != LIMIT or plan["methods"] != list(METHODS)
            or plan["weights"] != list(it.POLICIES[it.SELECTED]) or plan["excluded"] != len(banned())
            or audit.K != K or audit.LIMIT != LIMIT):
        raise ValueError("Cohort or configuration drift")
    for row in rows:
        validate(row)
    groups = {}
    for h in SIZES:
        subset = [r for r in rows if audit.musique.hop_count(r)==h]
        stats = []
        for row in subset:
            gold = set(row["gold"])
            pages = [p for p,_ in row["chunks"]]
            entry = {"id":row["id"]}
            for method, selection in row["ranks"].items():
                hits = [pages[i] for i in selection]
                n = len(set(hits) & gold)
                entry[method] = int(n == h)
                entry[method+"_hits"] = n
                entry[method+"_3"] = int(gold <= set(hits[:3]))
                entry[method+"_chars"] = sum(row["chunks"][i][1] for i in selection)
            entry["joined"] = any(pages[i] in gold and pages[j] in gold and pages[i]!=pages[j]
                                  for i, adj in enumerate(row["links"]) for j in adj)
            entry["arcs"] = sum(map(len,row["links"]))
            stats.append(entry)
        methods = {}
        for m in METHODS:
            methods[m] = dict(complete=sum(r[m] for r in stats),
                              complete3=sum(r[m+"_3"] for r in stats),
                              recall=mean(r[m+"_hits"]/h for r in stats),
                              mean_chars=mean(r[m+"_chars"] for r in stats))
        groups[str(h)] = dict(n=len(subset), methods=methods,
                              missing=[sum(h-r["iterative_hits"] == j for r in stats) for j in range(h+1)],
                              arcs=sum(r["arcs"] for r in stats),
                              joined=sum(r["joined"] for r in stats),
                              joined_complete=sum(r["joined"] and r["iterative"] for r in stats),
                              iterative_minus={m:audit.contrast(stats,m) for m in METHODS[:-1]})
    return groups


def replay(folder):
    return summarize([json.loads(line) for line in (folder/"cases.jsonl").read_text().splitlines()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check","run"))
    parser.add_argument("--data", default="data/musique_full_v1.0_dev.jsonl")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        if args.out is None or args.out.exists():
            parser.error("Provide an unused --out directory")
        generate(args.data, args.out)
        write(args.out/"summary.json", replay(args.out))
    else:
        folder = args.out or ROOT
        if replay(folder) != read(ROOT/"summary.json") or read(folder/"summary.json") != read(ROOT/"summary.json"):
            raise ValueError("Summary drift")
        if (folder/"cases.jsonl").read_text() != (ROOT/"cases.jsonl").read_text():
            raise ValueError("Ranking drift")
        print("Verified fixed-cohort selections and paired results")
