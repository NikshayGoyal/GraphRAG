"""Measure warm, local, no-encoder retrieval on frozen legacy question IDs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from benchmarks.document_audit import source, read
from benchmarks.musique import load_rows
from src.document_api import build
from src import adaptive_retrieval as a, iterative_retrieval as it


def no_encoder(index):
    raise FileNotFoundError("Lexical fallback benchmark")


def measure(path):
    ids = read("results/document-iterative-manifest.json")["evaluation_ids"]
    rows = {r["id"]:r for r in load_rows(path) if r["answerable"]}
    samples, selections = [], []
    for key in ids:
        doc, _ = source(rows[key])
        idx = build([doc], None)
        question = rows[key]["question"]
        def search():
            data = a.features(question,idx,no_encoder)
            evidence = it.rank(data,question)[0]
            return [(e["id"],e["score"]) for e in evidence]
        reference = search()
        selections.append(reference)
        for _ in range(5):
            start = perf_counter_ns()
            observed = search()
            samples.append((perf_counter_ns()-start)/1e6)
            if observed != reference:
                raise RuntimeError("Non-deterministic ranking")
    return dict(queries=len(ids), calls=len(samples), median_ms=median(samples),
                p95_ms=float(np.percentile(samples,95)),
                selection_hash=sha256(json.dumps(selections).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default="data/musique_full_v1.0_dev.jsonl")
    print(json.dumps(measure(parser.parse_args().data)))
