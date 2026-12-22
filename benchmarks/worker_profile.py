"""Local search worker including baseline and JSON, no HTTP, forced lexical mode."""
import hashlib
import json
import platform
import statistics
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from benchmarks.document_audit import source
from benchmarks.musique import load_rows
from src.document_api import build, work_search


def measured(call):
    start = perf_counter_ns()
    result = call()
    return result, (perf_counter_ns() - start) / 1e6


def run(path):
    rows = [r for r in load_rows(path) if r["answerable"]]
    # A timing fixture only. Reuse the same archived development questions.
    with open("results/document-iterative-manifest.json") as f:
        ids = json.load(f)["development_ids"]
    lookup = {r["id"]:r for r in rows}
    fixtures = [lookup[i] for i in ids[:10]]
    questions = [r["question"] for r in fixtures]
    sources = [p["text"] for row in fixtures for p in source(row)[0]["pages"]]
    result = {"platform": platform.platform(), "python": platform.python_version()}
    for n in [5, 20, 80]:
        pages = [{"page":i+1, "text":" ".join(t.split()[:170])} for i,t in enumerate(sources[:n])]
        doc = {"id":str(n), "source":"timing.pdf", "pages":pages}
        idx, build_ms = measured(lambda: build([doc], None))
        if len(idx["chunks"]) != n:
            raise ValueError("Unexpected chunk count")
        signature = hashlib.sha256()
        def search(q):
            return work_search(idx, {"question":q, "mode":"Iterative graph", "top_k":5})
        with patch("src.semantic.public_encoder", side_effect=FileNotFoundError):
            _, first = measured(lambda: search(questions[0]))
            times = []
            for q in questions * 6:
                response, ms = measured(lambda: search(q))
                times.append(ms)
                if response.status_code != 200:
                    raise ValueError(response.status_code)
                obj = json.loads(response.body)
                for section in ("result","baseline"):
                    for field in ("seconds","retrieval_seconds"):
                        obj[section].pop(field, None)
                signature.update(json.dumps(obj, sort_keys=True).encode())
        result[str(n)] = dict(build_ms=build_ms, first_ms=first, calls=len(times),
                              p50_ms=statistics.median(times), p95_ms=float(np.percentile(times,95)),
                              digest=signature.hexdigest())
    return result


if __name__ == "__main__":
    import sys
    print(json.dumps(run(sys.argv[1]), indent=2))
