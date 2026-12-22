"""Four-hop diagnostic on remaining IDs. Reuse of evidence is measured, not excluded."""
import json
import sys
from pathlib import Path
from benchmarks import link_audit as audit

METHODS = ("no_links", "heading_only", "discount", "full")


def run(dataset, dest):
    rows = audit.musique.load_rows(dataset)
    old = audit.prior_ids() | set(audit.read(audit.PLAN)["ids"]) | set(
        audit.read(audit.ROOT/"transfer-plan.json")["ids"])
    texts, components = audit.history(rows, old)
    cases = [r for r in rows if r["answerable"] and audit.musique.hop_count(r)==4
             and r["id"] not in old]
    ids = [r["id"] for r in cases]
    if len(set(ids)) != 108 or len(ids) != 108:
        raise ValueError("Unexpected dataset split")
    audit.public_encoder()
    dest.mkdir(exist_ok=False, parents=True)
    audit.write(dest/"plan.json", dict(ids=ids, methods=list(METHODS), k=[5,8],
                chars=12000, dataset=audit.musique.DATA_HASH, encoder=audit.HASHES))
    with (dest/"ledger.jsonl").open("x",encoding="utf8") as stream:
        for r in cases:
            doc, pages = audit.source(r)
            idx = audit.build([doc], None)
            data = audit.adaptive.features(r["question"], idx, audit.passage_vectors)
            if data["sem"] is None:
                raise RuntimeError("Missing model")
            links = data["links"]
            variants = {
                "no_links": [{} for _ in links],
                "heading_only": [{i:e for i,e in row.items() if e[2]=="heading mention"} for row in links],
                "discount": [{i:(w*0.5 if kind=="shared named mention" and len(name.split())==1 else w,
                                 name, kind) for i,(w,name,kind) in row.items()} for row in links],
                "full": links,
            }
            choices = {}
            for mode, graph in variants.items():
                # Greedy ranking only uses k as loop bound. First five are the k=5 run.
                ranked = audit.iterative.rank(dict(data,links=graph),r["question"],top_k=8)[0]
                choices[mode] = [[pages[c["page"]],len(c["text"])] for c in ranked]
            record = dict(id=r["id"], gold=sorted(audit.musique.gold_indices(r)), choices=choices,
                          overlap=sum(p["paragraph_text"].strip() in texts for p in r["paragraphs"] if p["is_supporting"]),
                          components=sum(q["id"] in components for q in r["question_decomposition"]))
            print(json.dumps(record),file=stream,flush=True)


if __name__ == "__main__":
    run(sys.argv[1],Path(sys.argv[2]))
