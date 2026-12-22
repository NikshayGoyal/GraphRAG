"""Fresh paired generation evaluation. Historical prompt and outputs are separate."""
import argparse
from collections import Counter
import json
import os
import re
from statistics import mean
import string

from dotenv import load_dotenv

from benchmarks.hotpot import rank_sentences, split
from src.extraction import ProviderError
from src.gemini_client import GeminiClient


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(answer, gold):
    a, b = normalize(answer), normalize(gold)
    if a == b:
        return 1, 1
    if {a, b} & {"yes", "no", "noanswer"}:
        return 0, 0
    left, right = a.split(), b.split()
    common = sum((Counter(left) & Counter(right)).values())
    return 0, 2 * common / (len(left) + len(right))


def evaluate(client, item, sentences):
    sources = {str(i): [title, text] for i, (title, _, text) in enumerate(sentences)}
    gold = set(map(tuple, item["supporting_facts"]))
    row = {"evidence_recall": len(gold & {s[:2] for s in sentences}) / len(gold),
           "em": 0, "f1": 0, "citation_precision": 0, "citation_recall": 0}
    prompt = ('Use only the sources. Return JSON with answer (shortest exact span or yes/no), '
              'citation_ids (list of source ID strings supporting all hops), abstain (boolean). '
              'If unsupported return an empty answer and empty citations with abstain true.\n'
              + json.dumps({"question": item["question"], "sources": sources}))
    try:
        response = client.complete(prompt)
        answer, ids, abstain = (response[k] for k in ("answer", "citation_ids", "abstain"))
        if not isinstance(answer, str) or not isinstance(ids, list) or type(abstain) is not bool:
            raise ValueError("Invalid answer fields")
        if abstain and (answer or ids) or not abstain and (not answer.strip() or not ids):
            raise ValueError("Inconsistent answer")
        if any(i not in sources for i in ids):
            raise ValueError("Unknown citation")
        cited = {sentences[int(i)][:2] for i in ids}
        em, f1 = score(answer, item["answer"])
        row.update(status="ok", em=em, f1=f1, abstain=abstain,
                   citation_precision=len(gold & cited) / max(1, len(cited)),
                   citation_recall=len(gold & cited) / len(gold))
    except (ProviderError, KeyError, TypeError, ValueError) as exc:
        row.update(status="error", error=getattr(exc, "code", "invalid_response"))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, choices=[10, 20], required=True)
    parser.add_argument("--limit", type=int, choices=range(1, 51), default=50)
    args = parser.parse_args()
    load_dotenv(".env")
    client = GeminiClient(os.environ["GEMINI_API_KEY"])
    rows = []
    for i, item in enumerate(split(47)[:args.limit]):
        pairs = list(rank_sentences(item))
        if i % 2:
            pairs.reverse()
        for mode, ranked in pairs:
            row = evaluate(client, item, ranked[:args.k])
            row.update(mode=mode, question_id=item["_id"], k=args.k, model=client.model)
            print(json.dumps(row), flush=True)
            rows.append(row)
            if row.get("error") == "authentication":
                raise SystemExit("Check Gemini credentials.")
    for mode in sorted({r["mode"] for r in rows}):
        group = [r for r in rows if r["mode"] == mode]
        metrics = {key: mean(r[key] for r in group)
                   for key in ("em", "f1", "citation_precision", "citation_recall", "evidence_recall")}
        print(json.dumps(dict(mode=mode, successful=sum(r["status"] == "ok" for r in group), **metrics)))


if __name__ == "__main__":
    main()
