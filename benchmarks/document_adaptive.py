"""Select a local passage-graph policy on development cases, then freeze and test."""
import argparse,csv,json,time,platform
from pathlib import Path
from collections import Counter
from statistics import mean
import numpy as np
from benchmarks import musique as m
from benchmarks.document_audit import source,grade,summarize,read,write
from src import adaptive_retrieval as adaptive,semantic
from src.document_api import build
from src.document_retrieval import document_search,adaptive_fuse,passage_vectors

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
SEED=2026121701
DEV_PER_HOP=10
TEST_PER_HOP=20
POLICY_FILE="document-adaptive-policy.json"
PLAN_FILE="document-adaptive-manifest.json"

def make_plan(rows):
    prior=read(OUT/"musique-full-dev-600.json")
    upgrade=read(OUT/"musique-upgrade.json")
    qa=read(OUT/"answer-quality-manifest.json")
    doc=read(OUT/"document-audit-manifest.json")
    excluded=set(prior["pair_ids"])|set(upgrade["development_ids"])|set(upgrade["evaluation_ids"])|set(qa["splits"]["pilot"])|set(qa["splits"]["evaluation"])|set(doc["pair_ids"])
    candidates=m.sample_pairs([r for r in rows if r["id"] not in excluded],DEV_PER_HOP+TEST_PER_HOP,seed=SEED)
    dev=[]; test=[]
    for h in m.HOPS:
        ids=[r["id"] for r in candidates if r["answerable"] and m.hop_count(r)==h]
        dev.extend(ids[:DEV_PER_HOP]);test.extend(ids[DEV_PER_HOP:])
    assert not set(dev)&set(test) and not (set(dev)|set(test))&excluded
    return {"dataset_sha256":m.DATA_HASH,"seed":SEED,"excluded_pair_count":len(excluded),
            "development_ids":dev,"evaluation_ids":test,"policies":{k:list(v) for k,v in adaptive.POLICIES.items()},
            "top_k":5,"version":adaptive.VERSION,
            "scope":"Same MuSiQue dev split, different question IDs. Source text overlap is possible."}

def cases(rows,ids,paired=True):
    lookup={(r["id"],r["answerable"]):r for r in rows}
    return [lookup[(pid,a)] for pid in ids for a in ((True,False) if paired else (True,))]

def record(row,page_map,result,mode,first_ms,repeat_ms):
    return {"id":row["id"],"answerable":row["answerable"],"hops":m.hop_count(row),"mode":mode,
            "first_ms":first_ms,"repeat_ms":repeat_ms,**grade(row,page_map,result)}

def write_csv(path,records):
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader();w.writerows(records)

def develop(rows,plan,out):
    semantic.public_encoder()
    records=[]
    group=cases(rows,plan["development_ids"],False)
    for i,row in enumerate(group,1):
        doc,page_map=source(row); idx=build([doc],None)
        data=adaptive.features(row["question"],idx,passage_vectors)
        if not data["status"].startswith("MiniLM active"): raise RuntimeError("MiniLM unavailable")
        for policy in plan["policies"]:
            start=time.perf_counter();r=adaptive_fuse(row["question"],idx,5,policy,data)
            records.append(record(row,page_map,r,policy,(time.perf_counter()-start)*1000,0.0))
        if i%10==0: print(f"Development {i}/{len(group)}",flush=True)
    scores={name:{"complete":mean(r["complete5"] for r in records if r["mode"]==name),
                  "recall":mean(r["recall5"] for r in records if r["mode"]==name)} for name in plan["policies"]}
    winner=max(scores,key=lambda name:(scores[name]["complete"],scores[name]["recall"],name))
    selected={"selected":winner,"development":scores,"rule":"Max development Complete@5, then Recall@5, then policy name; answerable development cases only.",
              "manifest":plan}
    if (out/POLICY_FILE).exists(): raise FileExistsError("Refusing to overwrite frozen policy")
    write(out/POLICY_FILE,selected);write_csv(out/"document-adaptive-dev.csv",records)
    print(json.dumps(selected["development"],indent=2),flush=True);print("Frozen winner:",winner,flush=True)

def paired_difference(records,new,old):
    # Stratified paired bootstrap over answerable question IDs. Each method uses
    # the same questions and source budgets.
    values={(r["id"],r["mode"]):r["complete5"] for r in records if r["answerable"]}
    rng=np.random.default_rng(SEED)
    byhop=[np.array([values[(i,new)]-values[(i,old)] for i in sorted({r["id"] for r in records if r["answerable"] and r["hops"]==h})]) for h in m.HOPS]
    draws=sum(rng.choice(a,size=(5000,len(a)),replace=True).sum(axis=1) for a in byhop)/sum(len(a) for a in byhop)
    return {"difference_pp":100*float(np.concatenate(byhop).mean()),"paired_bootstrap_95_pp":list(map(float,np.percentile(draws,[2.5,97.5])*100))}

def evaluate(rows,plan,frozen,out):
    policy=frozen["selected"]
    if frozen["manifest"]!=plan or policy not in adaptive.POLICIES: raise ValueError("Invalid frozen policy")
    semantic.public_encoder()
    group=cases(rows,plan["evaluation_ids"])
    records=[]
    modes=("TF-IDF baseline","Graph + text","Semantic + graph","Adaptive graph")
    for i,row in enumerate(group,1):
        doc,page_map=source(row)
        # Independent fresh indexes for cold timings; shallow build copy
        # permitted because retrieval only mutates its cache keys.
        idx=build([doc],None)
        for mode in modes:
            fresh=dict(idx)
            def retrieve():
                if mode=="Adaptive graph": return adaptive_fuse(row["question"],fresh,5,policy)
                return document_search(row["question"],fresh,mode,top_k=5)
            start=time.perf_counter(); r=retrieve(); first=(time.perf_counter()-start)*1000
            start=time.perf_counter(); again=retrieve(); repeat=(time.perf_counter()-start)*1000
            if mode in ("Semantic + graph","Adaptive graph") and not r["semantic_status"].startswith("MiniLM active"): raise RuntimeError("MiniLM unavailable")
            assert [x["id"] for x in r["evidence"]]==[x["id"] for x in again["evidence"]]
            records.append(record(row,page_map,r,mode,first,repeat))
        if i%10==0: print(f"Evaluation {i}/{len(group)}",flush=True)
    report={"manifest":plan,"policy":policy,"platform":platform.platform(),"python":platform.python_version(),
            "modes":{mode:summarize([r for r in records if r["mode"]==mode]) for mode in modes},
            "by_hop":{str(h):{mode:summarize([r for r in records if r["mode"]==mode and r["hops"]==h]) for mode in modes} for h in m.HOPS},
            "complete5_vs_semantic":paired_difference(records,"Adaptive graph","Semantic + graph"),
            "complete5_vs_tfidf":paired_difference(records,"Adaptive graph","TF-IDF baseline"),
            "limitations":["Paired held-out question IDs from public development data, not a hidden test or source-disjoint split.",
                           "No generation provider used; local pattern answers only. No claim of hallucination rate.",
                           "First search includes passage encoding and mention graph, not graph construction, cold model initialization, HTTP or browser.",
                           "Policy selected on development before evaluation; test not used to adjust ranking weights."]}
    write(out/"document-adaptive.json",report);write_csv(out/"document-adaptive.csv",records)
    print(json.dumps(report["modes"],indent=2),flush=True)
    print("Complete@5 paired differences:",report["complete5_vs_semantic"],report["complete5_vs_tfidf"],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","develop","evaluate"])
    p.add_argument("--data",default="data/musique_full_v1.0_dev.jsonl")
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args(); rows=m.load_rows(a.data);a.out.mkdir(parents=True,exist_ok=True)
    plan=make_plan(rows); path=a.out/PLAN_FILE
    if a.action=="prepare":
        if path.exists(): raise FileExistsError("Manifest already exists")
        write(path,plan); print("Frozen manifest",path);return
    if read(path)!=plan: raise ValueError("Frozen manifest mismatch")
    if a.action=="develop": develop(rows,plan,a.out)
    else: evaluate(rows,plan,read(a.out/POLICY_FILE),a.out)
if __name__=="__main__":main()
