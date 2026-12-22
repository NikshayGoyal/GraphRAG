"""No-provider audit of the shipped Document Intelligence engine on fresh MuSiQue pairs."""
import argparse
import csv
import hashlib
import json
import platform
import re
import string
import time
from pathlib import Path
from statistics import mean
import numpy as np
from benchmarks import musique as m
from src import semantic
from src.chunking import digest
from src.document_api import build
from src.document_retrieval import document_search, VERSION

SEED=2026121604
PER_HOP=20
MODES=("TF-IDF baseline","Graph + text","Semantic + graph")
TOP_K=5
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
def write(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

def manifest(rows, results=OUT, per_hop=PER_HOP):
    base=read(results/"musique-full-dev-600.json")
    upgrade=read(results/"musique-upgrade.json")
    qa=read(results/"answer-quality-manifest.json")
    excluded=(set(base["pair_ids"])|set(upgrade["development_ids"])|set(upgrade["evaluation_ids"])
              |set(qa["splits"]["pilot"])|set(qa["splits"]["evaluation"]))
    chosen=m.sample_pairs([r for r in rows if r["id"] not in excluded],per_hop,seed=SEED)
    ids=[r["id"] for r in chosen if r["answerable"]]
    assert not set(ids)&excluded
    return {"seed":SEED,"dataset_sha256":m.DATA_HASH,"pairs_per_hop":per_hop,
            "excluded_pair_count":len(excluded),"pair_ids":ids,"top_k":TOP_K,
            "retrieval_version":VERSION,"source_layout":"One pre-parsed document; one page per dataset paragraph; title and text; production chunker."}

def selected(rows, plan):
    if plan["dataset_sha256"]!=m.DATA_HASH or plan["seed"]!=SEED or plan["top_k"]!=TOP_K:
        raise ValueError("Unexpected frozen manifest")
    expected=manifest(rows,per_hop=plan["pairs_per_hop"])
    if expected!=plan: raise ValueError("Manifest mismatch")
    lookup={(r["id"],r["answerable"]):r for r in rows}
    return [lookup[(pid,a)] for pid in plan["pair_ids"] for a in (True,False)]

def source(row):
    # Input contains only ordinary corpus titles/text, never answerability,
    # gold indices, question decomposition, reference answer or aliases.
    pages=[{"page":i+1,"text":p["title"]+"\n\n"+p["paragraph_text"]}
           for i,p in enumerate(row["paragraphs"])]
    document={"id":digest("\n".join(p["text"] for p in pages)),"source":"context.pdf","pages":pages}
    return document,{i+1:p["idx"] for i,p in enumerate(row["paragraphs"])}

def normalize(s):
    s=s.lower().translate(str.maketrans("","",string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",s).split())

def grade(row, page_map, result):
    gold=m.gold_indices(row)
    evidence={p["id"]:p for p in result["evidence"]}
    retrieved={page_map[p["page"]] for p in evidence.values()}
    trace=result.get("reasoning",{})
    output=trace.get("answer") if trace.get("status")=="supported" else None
    steps=trace.get("steps",[]) if output else []
    quotes_valid=bool(steps) and all(s["chunk_id"] in evidence and s["quote"] in evidence[s["chunk_id"]]["text"] for s in steps)
    cited={page_map[evidence[s["chunk_id"]]["page"]] for s in steps if s["chunk_id"] in evidence}
    match=bool(output and row["answerable"] and normalize(output) in {normalize(s) for s in [row["answer"],*row["answer_aliases"]]})
    if output and not quotes_valid: raise ValueError("Returned answer without exact retrieved citations")
    return {"retrieved_paragraphs":len(retrieved),"recall5":len(gold&retrieved)/len(gold) if row["answerable"] else None,
            "complete5":int(gold<=retrieved) if row["answerable"] else None,
            "answer":output,"reasoning_status":trace.get("status","retrieval_only"),
            "exact_match":int(match) if row["answerable"] else None,
            "match_with_all_gold_cited":int(match and gold<=cited and quotes_valid) if row["answerable"] else None,
            "exact_quotes_valid":int(quotes_valid) if output else None,
            "gold_cites":len(gold&cited) if row["answerable"] else None}

def summarize(records):
    a=[r for r in records if r["answerable"]]; u=[r for r in records if not r["answerable"]]
    answers=[r for r in records if r["answer"] is not None]
    correct=sum(r["exact_match"] for r in a)
    return {"answerable":len(a),"unanswerable":len(u),
            "recall@5":mean(r["recall5"] for r in a),"complete@5":mean(r["complete5"] for r in a),
            "complete_count":sum(r["complete5"] for r in a),
            "answered_answerable":sum(r["answer"] is not None for r in a),
            "matched_answerable":correct,"exact_match_rate":correct/len(a),
            "matched_all_gold_cited":sum(r["match_with_all_gold_cited"] for r in a),
            "answered_unanswerable":sum(r["answer"] is not None for r in u),
            "answers_returned":len(answers),"conditional_exact_match":correct/len(answers) if answers else None,
            "median_first_search_ms":float(np.median([r["first_ms"] for r in records])),
            "p95_first_search_ms":float(np.percentile([r["first_ms"] for r in records],95)),
            "median_repeat_search_ms":float(np.median([r["repeat_ms"] for r in records])),
            "p95_repeat_search_ms":float(np.percentile([r["repeat_ms"] for r in records],95))}

def run(rows, plan, out):
    records=[]; build_ms=[]
    start=time.perf_counter()
    semantic.public_encoder() # verify weights and exclude one-time model load from retrieval latencies
    init_ms=(time.perf_counter()-start)*1000
    for i,row in enumerate(selected(rows,plan),1):
        doc,page_map=source(row)
        start=time.perf_counter(); idx=build([doc],None); index_ms=(time.perf_counter()-start)*1000
        build_ms.append(index_ms)
        for mode in MODES:
            start=time.perf_counter(); result=document_search(row["question"],idx,mode,top_k=TOP_K)
            first=(time.perf_counter()-start)*1000
            start=time.perf_counter(); repeat=document_search(row["question"],idx,mode,top_k=TOP_K)
            second=(time.perf_counter()-start)*1000
            if mode=="Semantic + graph" and (result.get("semantic_status")!="MiniLM active" or repeat.get("semantic_status")!="MiniLM active"):
                raise RuntimeError("Do not report neural results when model falls back")
            assert [p["id"] for p in result["evidence"]]==[p["id"] for p in repeat["evidence"]]
            records.append({"id":row["id"],"answerable":row["answerable"],"hops":m.hop_count(row),"mode":mode,
                "chunks":len(idx["chunks"]),"nodes":len(idx["graph"]),"links":idx["graph"].number_of_edges(),
                "typed_links":sum(p!="co_occurs_with" for _,_,p in idx["graph"].edges(keys=True)),
                "first_ms":round(first,4),"repeat_ms":round(second,4),**grade(row,page_map,result)})
        if i%10==0 or i==len(plan["pair_ids"])*2: print(f"Evaluated {i}/{len(plan['pair_ids'])*2} contexts",flush=True)
    report={"manifest":plan,"platform":platform.platform(),"python":platform.python_version(),
            "encoder_init_ms":init_ms,"median_graph_build_ms":float(np.median(build_ms)),
            "modes":{mode:summarize([r for r in records if r["mode"]==mode]) for mode in MODES},
            "by_hop":{str(h):{mode:summarize([r for r in records if r["mode"]==mode and r["hops"]==h]) for mode in MODES} for h in m.HOPS},
            "limitations":["New IDs within same dev split, not hidden test; source texts may overlap with earlier questions.",
                "No model-generated answers; TF-IDF is retrieval only. Exact match and gold citation coverage are proxies, not human-verified factuality.",
                "First search includes per-workspace encoding, but excludes model initialization and index build. Repeat uses cached embeddings. No network or HTTP latency.",
                "Dataset paragraphs are passed as pre-parsed pages; this experiment measures indexing and retrieval, not PDF extraction."]}
    write(out/"document-audit.json",report)
    with (out/"document-audit.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    print(json.dumps(report["modes"],indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","run"])
    parser.add_argument("--data",default="data/musique_full_v1.0_dev.jsonl")
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args(); rows=m.load_rows(args.data); args.out.mkdir(parents=True,exist_ok=True)
    path=args.out/"document-audit-manifest.json"
    if args.action=="prepare":
        if path.exists(): raise FileExistsError("Refusing to overwrite frozen manifest")
        write(path,manifest(rows)); print("Manifest frozen",path)
    else:
        run(rows,read(path),args.out)
if __name__=="__main__":main()
