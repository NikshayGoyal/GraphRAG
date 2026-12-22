"""Replay four-hop retrieval. Score distinct parent paragraph coverage."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from benchmarks.deep_paths import METHODS


def score(folder):
    plan = json.loads((folder/"plan.json").read_text())
    rows = [json.loads(x) for x in (folder/"ledger.jsonl").read_text().splitlines()]
    if (len(set(plan["ids"])) != 108 or len(rows) != 108 or plan["methods"] != list(METHODS)
            or plan["k"] != [5,8] or plan["chars"] != 12000
            or [r["id"] for r in rows] != plan["ids"]):
        raise ValueError("Invalid run")
    for row in rows:
        if (len(row["gold"]) != 4 or len(set(row["gold"])) != 4
                or not set(row["gold"]) <= set(range(20)) or set(row["choices"]) != set(METHODS)):
            raise ValueError("Invalid case")
        for seq in row["choices"].values():
            if (len(seq)>8 or sum(n for _,n in seq)>12000 or
                    any(i not in range(20) or n<=0 for i,n in seq)):
                raise ValueError("Invalid retrieval")
    out = {"cases":len(rows),"overlap":dict(Counter(str(r["overlap"]) for r in rows))}
    for k in (5,8):
        scores = {}
        for method in METHODS:
            seqs = [[i for i,_ in r["choices"][method][:k]] for r in rows]
            hits = [len(set(seq)&set(r["gold"])) for seq,r in zip(seqs,rows)]
            scores[method] = hits
            out[f"{method}_{k}"] = dict(complete=hits.count(4), recall=round(mean(hits)/4,5),
                missing=dict(Counter(str(4-h) for h in hits)),
                repeated_parents=sum(len(s)>len(set(s)) for s in seqs),
                mean_chars=round(mean(sum(n for _,n in r["choices"][method][:k]) for r in rows)))
        for m in METHODS[:-1]:
            pairs = list(zip(scores["full"],scores[m]))
            out[f"{m}_{k}"].update(full_wins=sum(x==4 and y<4 for x,y in pairs),
                                   full_losses=sum(x<4 and y==4 for x,y in pairs))
    return out


if __name__ == "__main__":
    import sys
    print(json.dumps(score(Path(sys.argv[1])),indent=2))
