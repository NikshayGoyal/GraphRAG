"""Optional live-provider evaluation of the real Public Graph research function.

Requires explicit confirmation; may incur provider charges. Offline retrieval results
do not measure generated answer accuracy or hallucinations.
"""
import argparse
import csv
from collections import defaultdict
import json
import os
from pathlib import Path
import re
from time import perf_counter

from benchmarks.musique import DATA_HASH, SEED, load_rows, sample_pairs, source_rows, gold_indices, paragraph_id, hop_count
from src.web_research import research, KEY


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def reference_mentioned(claims, aliases):
    """Surface-form proxy only. A mention may be negated or unrelated."""
    content = " " + normalize(" ".join(c["text"] for c in claims)) + " "
    return any(" " + normalize(a) + " " in content for a in aliases if normalize(a))


def run_case(row, mode, tavily, gemini):
    t = perf_counter()
    if mode == "supplied":
        # The provider receives only the question + selected public dataset evidence.
        # Ignore the rewrite in the fixed corpus so no gold labels enter retrieval.
        def fixed_search(*_):
            return source_rows(row), "ok"
        result = research(row["question"], "offline-corpus", gemini, search=fixed_search)
    else:
        result = research(row["question"], tavily, gemini)
    claims = result["claims"]
    answered = result["status"] == "answered"
    aliases = list(dict.fromkeys([row["answer"]] + row["answer_aliases"])) if row["answerable"] else []
    citations = [c for claim in claims for c in claim["citations"]]
    gold = gold_indices(row)
    evidence_by_id = {p["id"]: p for p in result["evidence"]}
    cited = {paragraph_id(evidence_by_id[c["id"]]) for c in citations} if mode == "supplied" else set()
    # Store no credentials or authorization headers. Files are local, ignored by git.
    record = {"case_id": row["id"] + ("-A" if row["answerable"] else "-U"),
              "mode": mode, "question": row["question"], "reference_answerable": row["answerable"],
              "reference_aliases": aliases, "status": result["status"], "answered": answered,
              "reference_mentioned": reference_mentioned(claims, aliases) if aliases else None,
              "claim_count": len(claims), "citation_count": len(citations),
              "provider_failure": any(s["status"] != "ok" for s in result["steps"]),
              "elapsed_seconds": round(perf_counter() - t, 4),
              "gold_cited_recall": len(cited & gold) / len(gold) if mode == "supplied" and row["answerable"] else None,
              "research": result}
    return record


def summarize(records):
    a = [r for r in records if r["reference_answerable"]]
    u = [r for r in records if not r["reference_answerable"]]
    answered = [r for r in a if r["answered"]]
    return {"cases": len(records), "answerable": len(a), "unanswerable_contexts": len(u),
            "provider_failure_cases": sum(r["provider_failure"] for r in records),
            "answerable_answer_rate": len(answered) / len(a) if a else None,
            "unanswerable_context_false_answer_rate": sum(r["answered"] for r in u) / len(u) if u else None,
            "reference_mention_rate_all_answerable": sum(bool(r["reference_mentioned"]) for r in a) / len(a) if a else None,
            "mean_latency_seconds": sum(r["elapsed_seconds"] for r in records) / len(records),
            "manual_claim_accuracy": None, "manual_unsupported_claim_rate": None,
            "warning": "Reference mentions are not correctness. Web mode has no corpus-unanswerable labels. Human annotation required."}


REVIEW_COLUMNS = ["case_id", "answer_grade", "unsupported_claims", "supported_citations", "review_notes"]


def write_review_template(path, records):
    with Path(path).open("x", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for r in records:
            if r["answered"]:
                writer.writerow({"case_id": r["case_id"]})


def score_review(records, reviews):
    """Aggregate only complete human judgments; never score absent rows as correct."""
    answered = {r["case_id"]: r for r in records if r["answered"]}
    if len({r["case_id"] for r in reviews}) != len(reviews):
        raise ValueError("Duplicate human review IDs")
    if set(r["case_id"] for r in reviews) != set(answered):
        raise ValueError("Review must cover every answered case exactly once")
    correct = partial = wrong = unsupported = supported_cites = claims = citations = 0
    for review in reviews:
        rec = answered[review["case_id"]]
        grade = review["answer_grade"].strip().lower()
        bad = int(review["unsupported_claims"])
        good_cites = int(review["supported_citations"])
        if grade not in ("correct", "partial", "incorrect"):
            raise ValueError("Invalid answer grade")
        if not 0 <= bad <= rec["claim_count"] or not 0 <= good_cites <= rec["citation_count"]:
            raise ValueError("Human judgment counts out of range")
        correct += grade == "correct"
        partial += grade == "partial"
        wrong += grade == "incorrect"
        unsupported += bad
        supported_cites += good_cites
        claims += rec["claim_count"]
        citations += rec["citation_count"]
    n = len(answered)
    return {"reviewed_answers": n, "correct": correct, "partial": partial, "incorrect": wrong,
            "strict_answer_accuracy_among_answered": correct / n if n else None,
            "unsupported_claim_rate": unsupported / claims if claims else None,
            "citation_support_rate": supported_cites / citations if citations else None,
            "reviewed_claims": claims, "reviewed_citations": citations}


def interleave_pairs(rows, mode):
    """For limited generation probes, cycle across hop strata while preserving pairs."""
    strata = defaultdict(list)
    for row in rows:
        if mode == "web" and not row["answerable"]:
            continue
        strata[hop_count(row)].append(row)
    size = 1 if mode == "web" else 2
    return [row for i in range(0, max(map(len, strata.values())), size)
            for h in sorted(strata) for row in strata[h][i:i + size]]


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--mode", choices=["supplied", "web"], default="supplied")
    args.add_argument("--data", default="data/musique_full_v1.0_dev.jsonl")
    args.add_argument("--pairs-per-hop", type=int, default=1)
    args.add_argument("--limit", type=int, default=2, help="Maximum contexts; explicit raise required for larger runs")
    args.add_argument("--confirm-provider-calls", action="store_true")
    args.add_argument("--output-dir", default="results/musique-live-run")
    args.add_argument("--score-review", action="store_true", help="Read stored JSONL + completed review CSV; no provider calls")
    cfg = args.parse_args()
    output = Path(cfg.output_dir)
    if cfg.score_review:
        rows = [json.loads(line) for line in (output / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
        with (output / "review.csv").open(encoding="utf-8", newline="") as f:
            metrics = score_review(rows, list(csv.DictReader(f)))
        print(json.dumps(metrics, indent=2))
        return
    if not cfg.confirm_provider_calls:
        args.error("Provider calls may cost money. Add --confirm-provider-calls to opt in.")
    if not 1 <= cfg.limit <= 100:
        args.error("--limit must be in 1..100")
    gemini = os.getenv("GEMINI_API_KEY", "")
    tavily = os.getenv("TAVILY_API_KEY", "")
    if not KEY.fullmatch(gemini) or (cfg.mode == "web" and not KEY.fullmatch(tavily)):
        args.error("Set required provider keys in your environment, not on the command line.")
    rows = sample_pairs(load_rows(cfg.data), cfg.pairs_per_hop)
    # Corpus-relative unanswerability is not an open-web property.
    rows = interleave_pairs(rows, cfg.mode)[:cfg.limit]
    # Never overwrite a prior evaluation.
    output.mkdir(parents=True, exist_ok=False)
    print(f"Running {len(rows)} contexts; at most {len(rows)*3} Gemini and "
          f"{len(rows)*2 if cfg.mode == 'web' else 0} web search calls.", flush=True)
    records = []
    with (output / "cases.jsonl").open("x", encoding="utf-8") as f:
        for row in rows:
            record = run_case(row, cfg.mode, tavily, gemini)
            # Defense in depth: don't write credential strings even if a provider returned them.
            line = json.dumps(record, ensure_ascii=False)
            if gemini in line or (tavily and tavily in line):
                raise RuntimeError("Unexpected credential in provider output; refused to persist")
            f.write(line + "\n")
            f.flush()
            records.append(record)
            print(record["case_id"], record["status"], record["elapsed_seconds"], flush=True)
    write_review_template(output / "review.csv", records)
    summary = {"mode": cfg.mode, "dataset_sha256": DATA_HASH, "seed": SEED,
               "pairs_per_hop": cfg.pairs_per_hop, **summarize(records)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
