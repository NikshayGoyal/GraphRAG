"""Expand supplied candidates in a deterministic order. No extra labels or training."""
import argparse
import json

from benchmarks import validation as v

METHODS = ("bm25", "dense", "rrf", "feedback", "no_links", "lexical_graph", "iterative")
FILE = v.ROOT / "stress.json"


def base():
    rows = map(json.loads, (v.ROOT/"cases.jsonl").read_text().splitlines())
    return [r for r in rows if v.audit.musique.hop_count(r) == 2]


def run(dataset):
    rows = v.audit.musique.load_rows(dataset)
    if v.freeze(rows) != v.read(v.ROOT/"plan.json"):
        raise ValueError("Input drift")
    lookup = {r["id"]:r for r in rows if r["answerable"]}
    pairs = base()
    records = []
    for i,(left,right) in enumerate(zip(pairs[:60],pairs[60:])):
        row = lookup[left["id"]]
        paragraphs = row["paragraphs"] + lookup[right["id"]]["paragraphs"]
        doc,_ = v.source(dict(paragraphs=paragraphs))
        idx = v.build([doc],None)
        picks,_ = v.rank(row["question"],idx,v.SEED+i)
        if v.audit.musique.gold_indices(row) != set(left["gold"]):
            raise ValueError("Parent mismatch")
        seen = {" ".join(p["paragraph_text"].casefold().split()) for p in paragraphs[:20]}
        repeated = sum(" ".join(p["paragraph_text"].casefold().split()) in seen for p in paragraphs[20:])
        records.append(dict(id=left["id"], partner=right["id"], repeated=repeated,
                            ranks={m:[[p["page"]-1,len(p["text"])] for p in picks[m]] for m in METHODS}))
        if len(records)%10 == 0:
            print(len(records),flush=True)
    return records


def score(records):
    rows = base()
    if len(rows)!=120 or len(records)!=60:
        raise ValueError("Bad cohort")
    totals = {m:[0,0,0,0] for m in METHODS}
    for left,right,expanded in zip(rows[:60],rows[60:],records):
        if ((left["id"],right["id"]) != (expanded["id"],expanded["partner"])
                or set(expanded["ranks"]) != set(METHODS)):
            raise ValueError("Pair mismatch")
        for m,picks in expanded["ranks"].items():
            if (len(picks)>5 or sum(n for _,n in picks)>v.LIMIT or
                    any(type(p) is not int or not 0<=p<40 or type(n) is not int or n<=0 for p,n in picks)):
                raise ValueError("Selection mismatch")
            gold = set(left["gold"])
            before = gold <= {left["chunks"][i][0] for i in left["ranks"][m]}
            after = gold <= {idx for idx,_ in picks}
            for i,flag in enumerate([before,after,after and not before,before and not after]):
                totals[m][i] += int(flag)
    return dict(before_after_gains_losses=totals, repeated=sum(r["repeated"] for r in records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data")
    args = p.parse_args()
    records = v.read(FILE) if not args.data else run(args.data)
    if records != v.read(FILE):
        raise ValueError("Selection drift")
    print(score(records))
