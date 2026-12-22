"""Rebuild the reported paragraph and sentence comparisons from pinned data."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import random
import re
from statistics import mean

import networkx as nx

from src.search import lexical_scores, retrieve


def split(seed):
    raw = Path("data/hotpot_dev.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea":
        raise ValueError("Unexpected HotpotQA file. Check the dataset source and ordering.")
    remaining = json.loads(raw)
    for current in range(42, seed + 1):
        sample = random.Random(current).sample(remaining, {42: 200, 46: 10, 47: 50}.get(current, 1000))
        used = {row["_id"] for row in sample}
        remaining = [row for row in remaining if row["_id"] not in used]
    return sample


def build_index(item):
    graph = nx.MultiDiGraph()

    chunks = [
        {"id": title, "text": title + " " + " ".join(sentences)}
        for title, sentences in item["context"]
    ]

    for chunk in chunks:
        title = chunk["id"]
        graph.add_node(
            title,
            description=chunk["text"],
            chunk_ids=[title]
        )

    for source in chunks:
        for target in chunks:
            source_id = source["id"]
            target_id = target["id"]

            if source_id == target_id:
                continue

            pattern = r"\b" + re.escape(target_id) + r"\b"

            if re.search(pattern, source["text"], re.IGNORECASE):
                graph.add_edge(
                    source_id,
                    target_id,
                    key="mentions",
                    weight=1.0,
                    chunk_ids=[source_id]
                )

    return {"chunks": chunks, "graph": graph}

def rank_sentences(item):
    sentences = [(title, i, sentence) for title, parts in item["context"]
                 for i, sentence in enumerate(parts)]
    scores = lexical_scores(item["question"], [title + " " + text for title, _, text in sentences])
    docs = retrieve(item["question"], build_index(item), "Graph + text",
                    top_k=10, max_chars=100000, hops=1, graph_weight=0.30)
    parents = {d["id"]: d["score"] for d in docs["evidence"]}
    maximum = max(parents.values(), default=0) or 1
    boosted = [score + 0.20 * parents.get(row[0], 0) / maximum
               for score, row in zip(scores, sentences)]
    for mode, values in (("TF-IDF", scores), ("Graph + text", boosted)):
        order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
        yield mode, [sentences[i] for i in order if values[i] > 0]


def paragraph_metrics(items, seed):
    # Preserve the original development defaults and held-out tuning.
    ks = (5,) if seed == 44 else (2, 3, 5)
    indexes = [build_index(item) for item in items]
    print(f"Questions={len(items)} edges={sum(i['graph'].number_of_edges() for i in indexes)}")
    for k in ks:
        options = {} if seed == 42 else dict(hops=1, graph_weight=0.05 if k <= 3 else 0.30)
        for mode in ("TF-IDF baseline", "Graph + text"):
            recalls, complete, durations = [], [], []
            for item, index in zip(items, indexes):
                required = {title for title, _ in item["supporting_facts"]}
                start = perf_counter()
                docs = retrieve(item["question"], index, mode, top_k=k, **options)
                durations.append((perf_counter() - start) * 1000)
                found = {d["id"] for d in docs["evidence"]}
                recalls.append(len(required & found) / len(required))
                complete.append(required <= found)
            yield mode, k, mean(recalls), mean(complete), mean(durations)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["development", "heldout", "paragraph", "sentence"])
    args = parser.parse_args()
    seed = {"development": 42, "heldout": 43, "paragraph": 44, "sentence": 45}[args.task]
    items = split(seed)
    if args.task != "sentence":
        for mode, k, recall, complete, latency in paragraph_metrics(items, seed):
            print(f"{mode} n={len(items)} seed={seed} k={k} Recall={recall:.2%} "
                  f"Complete={complete:.2%} Mean latency={latency:.2f} ms")
        return

    k = 10
    rows = []
    for item in items:
        required = set(map(tuple, item["supporting_facts"]))
        for mode, ranked in rank_sentences(item):
            found = {row[:2] for row in ranked[:k]}
            rows.append((mode, len(required & found) / len(required), required <= found))
    for mode in sorted({r[0] for r in rows}):
        group = [r for r in rows if r[0] == mode]
        print(f"{mode} n={len(group)} seed={seed} k={k} "
              f"Recall={mean(r[1] for r in group):.2%} Complete={mean(r[2] for r in group):.2%}")


if __name__ == "__main__":
    main()
