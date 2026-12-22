"""Freeze a fresh ID split; compare iterative retrieval with the adaptive baseline."""
import argparse,time,platform
from pathlib import Path
from statistics import mean,median
from benchmarks import musique as m
from benchmarks.document_audit import source,read,write,summarize
from benchmarks.document_adaptive import cases,record,write_csv,paired_difference
from src import adaptive_retrieval as a,iterative_retrieval as it,semantic
from src.document_api import build
from src.document_retrieval import adaptive_fuse,passage_vectors

OUT=Path(__file__).resolve().parents[1]/"results"
SEED=2026121703
PLAN="document-iterative-manifest.json"
POLICY="document-iterative-policy.json"

def excluded_ids():
    ids=set()
    for filename,keys in (
        ("musique-full-dev-600.json",("pair_ids",)),
        ("musique-upgrade.json",("development_ids","evaluation_ids")),
        ("document-audit-manifest.json",("pair_ids",)),
        ("document-adaptive-manifest.json",("development_ids","evaluation_ids")),
        ("document-generation-manifest.json",("pair_ids",))):
        r=read(OUT/filename)
        for k in keys:ids.update(r[k])
    for split in read(OUT/"answer-quality-manifest.json")["splits"].values():ids.update(split)
    return ids

def make_plan(rows):
    excluded=excluded_ids()
    chosen=m.sample_pairs([r for r in rows if r["id"] not in excluded],30,seed=SEED)
    dev=[];test=[]
    for h in m.HOPS:
        ids=[r["id"] for r in chosen if r["answerable"] and m.hop_count(r)==h]
        dev+=ids[:10];test+=ids[10:]
    assert len(dev)==30 and len(test)==60 and not set(dev)&set(test) and not (set(dev)|set(test))&excluded
    return {"dataset_sha256":m.DATA_HASH,"seed":SEED,"excluded_pair_count":len(excluded),
            "development_ids":dev,"evaluation_ids":test,"policies":{k:list(v) for k,v in it.POLICIES.items()},
            "top_k":5,"max_chars":12000,"version":it.VERSION,"scope":"Fresh question IDs within the same public dev split; source text overlap possible."}

def run(rows,ids,methods):
    semantic.public_encoder()
    records=[];features_ms=[]
    for i,row in enumerate(cases(rows,ids,False),1):
        doc,pages=source(row);idx=build([doc],None)
        start=time.perf_counter();data=a.features(row["question"],idx,passage_vectors)
        features_ms.append((time.perf_counter()-start)*1000)
        if not data["status"].startswith("MiniLM active"):raise RuntimeError("MiniLM unavailable")
        for name,policy,iterative in methods:
            start=time.perf_counter();result=adaptive_fuse(row["question"],idx,5,policy,data,iterative=iterative)
            elapsed=(time.perf_counter()-start)*1000
            start=time.perf_counter();repeat=adaptive_fuse(row["question"],idx,5,policy,data,iterative=iterative)
            again=(time.perf_counter()-start)*1000
            assert [p["id"] for p in result["evidence"]]==[p["id"] for p in repeat["evidence"]]
            records.append(record(row,pages,result,name,elapsed,again))
        if i%10==0:print(f"{i}/{len(ids)} contexts",flush=True)
    return records,features_ms

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","develop","evaluate"])
    p.add_argument("--data",default="data/musique_full_v1.0_dev.jsonl")
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    rows=m.load_rows(args.data);plan=make_plan(rows)
    if args.action=="prepare":
        if (out/PLAN).exists():raise FileExistsError("Manifest exists")
        write(out/PLAN,plan);return
    if read(out/PLAN)!=plan:raise ValueError("Manifest mismatch")
    if args.action=="develop":
        if (out/POLICY).exists():raise FileExistsError("Policy already frozen")
        records,_=run(rows,plan["development_ids"],[(k,k,True) for k in it.POLICIES])
        scores={k:{"complete":mean(r["complete5"] for r in records if r["mode"]==k),
                   "recall":mean(r["recall5"] for r in records if r["mode"]==k)} for k in it.POLICIES}
        winner=max(scores,key=lambda k:(scores[k]["complete"],scores[k]["recall"],k))
        write(out/POLICY,{"manifest":plan,"selected":winner,"development":scores,"rule":"Max development Complete@5, then Recall@5, then policy name."})
        write_csv(out/"document-iterative-dev.csv",records)
        print(scores,"Frozen winner:",winner,flush=True);return
    frozen=read(out/POLICY)
    if frozen["manifest"]!=plan or frozen["selected"]!=it.SELECTED:raise ValueError("Frozen policy differs from engine")
    if (out/"document-iterative.json").exists():raise FileExistsError("Evaluation already exists")
    modes=[("Adaptive graph",a.SELECTED,False),("Iterative graph",it.SELECTED,True)]
    records,features_ms=run(rows,plan["evaluation_ids"],modes)
    report={"manifest":plan,"selected":it.SELECTED,"adaptive_policy":a.SELECTED,
            "platform":platform.platform(),"python":platform.python_version(),
            "modes":{k:summarize([r for r in records if r["mode"]==k]) for k,_,_ in modes},
            "by_hop":{str(h):{k:summarize([r for r in records if r["mode"]==k and r["hops"]==h])for k,_,_ in modes}for h in m.HOPS},
            "complete5_vs_adaptive":paired_difference(records,"Iterative graph","Adaptive graph"),
            "median_shared_feature_ms":median(features_ms),
            "limitations":["60 answerable contexts only; no generation or abstention evaluation.",
                "Same public dev split, new question IDs, possible source text overlap.",
                "Same five-passage and 12,000-character budget; timing measures rank/pack on shared cached features, not end-to-end latency.",
                "Policy frozen before evaluation; no test-set tuning."]}
    write(out/"document-iterative.json",report);write_csv(out/"document-iterative.csv",records)
    print(report["modes"],report["complete5_vs_adaptive"],flush=True)

if __name__=="__main__":main()
