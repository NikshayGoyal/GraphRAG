"""Opt-in, human-reviewed answer generation pilot for Adaptive graph.

No calls in prepare/score. Probe sends one request; initial generate sends at most 36.
A bounded explicit continuation retries only the stopped transient failure.
Both require explicit confirmation and a local key.
"""
import argparse
import csv
import getpass
from itertools import groupby
import json
import os
import time
from pathlib import Path
from benchmarks import musique as m
from benchmarks.document_audit import source,read,write
from benchmarks.document_adaptive import cases
from benchmarks.answer_quality import create_reviews,score_records,read_labels,GRADE,LABELS
from src.document_api import build,key_from
from src.document_retrieval import document_search
from src.gemini_client import GeminiClient
from src.extraction import ProviderError

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"
SEED=2026121702
PER_HOP=2
PLAN=RESULTS/"document-generation-manifest.json"
FATAL_CODES={"missing_key","authentication","bad_request","model_unavailable","quota","network","provider_unavailable","provider_error"}
SAFE_CODES=FATAL_CODES|{"invalid_response","invalid_citations","request_error"}
RESUMABLE_CODES={"provider_unavailable","network","quota"}
MAX_RESUMES=2

def safe_code(code):
    return code if isinstance(code,str) and code in SAFE_CODES else "request_error"

def provider_key():
    from_env=os.getenv("GEMINI_API_KEY")
    print("Using key from GEMINI_API_KEY." if from_env else "Enter the same key used in the web app.")
    key=(from_env or getpass.getpass("Gemini API key (hidden): ")).strip()
    if not key: raise SystemExit("Missing Gemini key.")
    try:
        return key_from({"gemini_key":key})
    except ValueError:
        raise SystemExit("Gemini key contains invalid characters or has an invalid length.") from None

def probe(model,key):
    """One live call only; never print the key or raw provider responses."""
    client=GeminiClient(key,model=model,max_attempts=1,timeout=30,max_output_tokens=2500)
    print("Configured model:",model,flush=True)
    try:
        result=client.complete('Return exactly a JSON object with the key "ok" set to true.')
    except ProviderError as error:
        print("Provider check failed:",safe_code(error.code),flush=True)
        raise SystemExit(1) from None
    except Exception:
        print("Provider check failed: request_error",flush=True)
        raise SystemExit(1) from None
    if result.get("ok") is not True:
        print("Provider check reached Gemini, but the structured test response was invalid.",flush=True)
        raise SystemExit(1)
    print("Provider check: OK (one successful structured request).",flush=True)


def make_plan(rows,mode="Adaptive graph"):
    doc=read(RESULTS/"document-adaptive-manifest.json")
    previous=read(RESULTS/"musique-full-dev-600.json")
    up=read(RESULTS/"musique-upgrade.json")
    qa=read(RESULTS/"answer-quality-manifest.json")
    aud=read(RESULTS/"document-audit-manifest.json")
    excluded=set(previous["pair_ids"])|set(up["development_ids"])|set(up["evaluation_ids"])|set(qa["splits"]["pilot"])|set(qa["splits"]["evaluation"])|set(aud["pair_ids"])|set(doc["development_ids"])|set(doc["evaluation_ids"])
    seed=SEED
    if mode=="Iterative graph":
        from benchmarks.document_iterative import PLAN as ITERATIVE_PLAN
        iterative=read(RESULTS/ITERATIVE_PLAN)
        excluded.update(iterative["development_ids"]+iterative["evaluation_ids"])
        excluded.update(read(PLAN)["pair_ids"])
        seed=2026121704
    elif mode!="Adaptive graph":
        raise ValueError("Unsupported generation mode")
    selected=m.sample_pairs([r for r in rows if r["id"] not in excluded],PER_HOP,seed=seed)
    return {"seed":seed,"dataset_sha256":m.DATA_HASH,"pair_ids":[r["id"] for r in selected if r["answerable"]],
            "excluded_pair_count":len(excluded),"expected_contexts":12,"max_requests":36,"mode":mode,
            "scope":"New paired MuSiQue-Full dev contexts; no gold in provider prompts. Human review required."}

def case_record(row,result,page_map,seconds):
    response=result.get("answer") or {}
    raw=response.get("claims",[]) if response.get("abstain") is False else []
    evidence={p["id"]:p for p in result["evidence"]}
    claims=[]
    for i,c in enumerate(raw,1):
        refs=[]
        for q in c["quotes"]:
            if q["id"] not in evidence or q["text"] not in evidence[q["id"]]["text"]:
                raise ValueError("Invalid source quote")
            refs.append({"id":q["id"],"quote":q["text"]})
        claims.append({"id":"C"+str(i),"text":c["text"],"citations":refs,**({"dependencies":c["dependencies"]} if "dependencies" in c else {})})
    cited={page_map[evidence[q["id"]]["page"]] for c in claims for q in c["citations"]}
    gold=m.gold_indices(row)
    # Only generated claims are audited here. Deterministic path is separately
    # recorded, not conflated with provider synthesis.
    return {"case_id":row["id"]+("-A" if row["answerable"] else "-U"),
            "pair_id":row["id"],"hops":m.hop_count(row),"question":row["question"],
            "reference_answerable":row["answerable"],"reference_answer":row["answer"] if row["answerable"] else None,
            "reference_aliases":row["answer_aliases"] if row["answerable"] else [],
            "gold_retrieved":len(gold&{page_map[p["page"]] for p in evidence.values()}) if row["answerable"] else None,
            "gold_cited":len(gold&cited) if row["answerable"] else None,
            "status":result["status"],"error_code":safe_code(result.get("error_code")) if result["status"]=="error" else None,"answered":bool(claims),
            "provider_failure":result["status"]=="error" or any(e.get("status")!="ok" for e in result.get("provider_events",[])),
            "latency_seconds":seconds,"provider_events":result.get("provider_events",[]),
            "local_reasoning":result.get("reasoning",{}),"query_planner":result.get("query_planner"),
            **({"verification_diagnostics":result["verification_diagnostics"]} if "verification_diagnostics" in result else {}),
            "research":{"claims":claims,"evidence":list(evidence.values()),**({"target":response["target"],"final_claim_ids":response["final_claim_ids"]} if "target" in response else {})},
            **({"retrieval_rounds":result["retrieval_rounds"]} if "retrieval_rounds" in result else {})}

class CountingClient(GeminiClient):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.attempted_calls=0; self.failed_calls=0; self.failure_codes=[]; self.blocked_code=None
    def complete(self,*args,**kwargs):
        # A failed planner may be followed by synthesis. Don't send a second
        # request when the provider already rejected access or is unavailable.
        if self.blocked_code:
            raise ProviderError(self.blocked_code,"No further provider calls after fatal failure.")
        if self.attempted_calls>=3: raise RuntimeError("Per-case provider budget exhausted")
        self.attempted_calls+=1
        try:
            return super().complete(*args,**kwargs)
        except ProviderError as error:
            code=safe_code(error.code)
            self.failed_calls+=1; self.failure_codes.append(code)
            if code in FATAL_CODES: self.blocked_code=code
            raise
        except Exception:
            self.failed_calls+=1; self.failure_codes.append("request_error")
            self.blocked_code="request_error"
            raise ProviderError("request_error","Provider request failed.") from None

def protect_review_csv(out):
    # Spreadsheet users must not execute formula-like source/model strings.
    # Raw exact strings remain available in cases.jsonl.
    for filename in ("answer_review.csv","claim_review.csv","citation_review.csv"):
        path=out/filename
        with path.open(encoding="utf-8",newline="") as f:
            reader=csv.DictReader(f); rows=list(reader); fields=reader.fieldnames
        for row in rows:
            for k,v in row.items():
                if k not in ("case_id","id","grade","support","notes") and v and v.lstrip().startswith(("=","+","-","@")):
                    row[k]="'"+v
        with path.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader();w.writerows(rows)

def load_resume(directory,plan,model,selected):
    """Only continue a matching, explicitly stopped pilot.

    Keep every completed case before the outage unchanged; retry the single
    failed case at the stopping point. Preserve all attempts for reporting.
    """
    previous=read(directory/"run.json")
    prior=[json.loads(x) for x in (directory/"cases.jsonl").read_text(encoding="utf-8").splitlines()]
    ids=[r["id"]+("-A" if r["answerable"] else "-U") for r in selected]
    n=len(prior)
    if previous.get("complete") is not False or previous.get("stop_reason") not in RESUMABLE_CODES:
        raise ValueError("Only a pilot stopped by a transient provider failure can be resumed.")
    if (previous.get("manifest")!=plan or previous.get("model")!=model or
        previous.get("case_ids")!=ids or previous.get("expected_contexts")!=len(ids)):
        raise ValueError("Resume requires the same frozen manifest, case order and model.")
    if not 1<=n<=len(ids) or previous.get("completed_contexts")!=n or [r["case_id"] for r in prior]!=ids[:n]:
        raise ValueError("Invalid partial case sequence.")
    for record,row in zip(prior,selected):
        if (record.get("question")!=row["question"] or record.get("reference_answerable") is not row["answerable"] or
            record.get("reference_answer")!=(row["answer"] if row["answerable"] else None) or
            type(record.get("attempted_calls")) is not int or not 0<=record["attempted_calls"]<=3):
            raise ValueError("Partial result does not match the frozen evaluation case.")
    tail=prior[-1]
    if (tail.get("status")!="error" or tail.get("answered") is not False or
        tail.get("provider_failure") is not True or previous["stop_reason"] not in tail.get("provider_error_codes",[])):
        raise ValueError("The stopped case must be a recorded transient provider error, not a scored answer.")
    if previous.get("attempted_calls")!=sum(r["attempted_calls"] for r in prior):
        raise ValueError("Partial call total does not match.")
    resumes=previous.get("resume_count",0)
    if type(resumes) is not int or not 0<=resumes<MAX_RESUMES:
        raise ValueError("Manual continuation limit reached.")
    history_path=directory/"attempts.jsonl"
    if history_path.exists():
        history=[json.loads(x) for x in history_path.read_text(encoding="utf-8").splitlines()]
    elif resumes==0:
        # Original runner did not write a separate historical attempt log.
        history=list(prior)
    else:
        raise ValueError("Missing prior attempt history.")
    groups=[(cid,list(items)) for cid,items in groupby(history,key=lambda r:r.get("case_id"))]
    if [cid for cid,_ in groups]!=ids[:n] or len(history)-n!=resumes:
        raise ValueError("Invalid attempt history order or retry count.")
    for (_,attempts),final in zip(groups,prior):
        if attempts[-1]!=final:
            raise ValueError("Attempt history does not match retained results.")
        for attempt in attempts:
            if (type(attempt.get("attempted_calls")) is not int or not 0<=attempt["attempted_calls"]<=3):
                raise ValueError("Invalid historical call count.")
        # Repeat only a transient provider error; never replace an answer or abstention.
        for attempt in attempts[:-1]:
            if (attempt.get("status")!="error" or attempt.get("answered") is not False or
                not RESUMABLE_CODES.intersection(attempt.get("provider_error_codes",[]))):
                raise ValueError("Only transient errors can be replaced in attempt history.")
    historic_calls=sum(r["attempted_calls"] for r in history)
    if historic_calls!=previous.get("total_attempted_calls",previous["attempted_calls"]):
        raise ValueError("Attempt history call total does not match.")
    # Only the final stopped case is replaced, and its original attempt is retained.
    return prior[:-1],history,resumes+1


def generate(rows,plan,out,model,key,resume_from=None):
    # Never overwrite a prior run or score partial results.
    selected=cases(rows,plan["pair_ids"])
    records,history,resumes=load_resume(resume_from,plan,model,selected) if resume_from else ([],[],0)
    carried=len(records)
    max_new_calls=3*(len(selected)-carried)
    out.mkdir(parents=True,exist_ok=False)
    provenance={"complete":False,"model":model,"expected_contexts":len(selected),"case_ids":[r["id"]+("-A" if r["answerable"] else "-U") for r in selected],"manifest":plan,
                "resume_count":resumes,"carried_cases":carried,"max_new_calls":max_new_calls}
    if resume_from:
        print(f"Preserving {carried} existing cases; continuing at case {carried+1}/{len(selected)}. At most {max_new_calls} new calls.",flush=True)
    write(out/"run.json",provenance)
    consecutive_no_provider_success=0
    with (out/"cases.jsonl").open("x",encoding="utf-8") as f, (out/"attempts.jsonl").open("x",encoding="utf-8") as audit:
        for record in records: f.write(json.dumps(record,ensure_ascii=False)+"\n")
        for record in history: audit.write(json.dumps(record,ensure_ascii=False)+"\n")
        f.flush();audit.flush()
        for i,row in enumerate(selected[carried:],carried+1):
            client=CountingClient(key,model=model,max_attempts=1,timeout=30,max_output_tokens=2500)
            doc,page_map=source(row);idx=build([doc],None)
            start=time.perf_counter(); result=document_search(row["question"],idx,plan.get("mode","Adaptive graph"),client=client,top_k=5)
            record=case_record(row,result,page_map,time.perf_counter()-start)
            record["attempted_calls"]=client.attempted_calls
            record["provider_error_codes"]=list(client.failure_codes)
            record["provider_failure"]=record["provider_failure"] or bool(client.failed_calls)
            if client.attempted_calls>3: raise RuntimeError("Unexpected provider-call count")
            records.append(record);history.append(record)
            line=json.dumps(record,ensure_ascii=False)+"\n"
            f.write(line);f.flush();audit.write(line);audit.flush()
            codes=record["provider_error_codes"] or ([record["error_code"]] if record["error_code"] else [])
            print(f"Case {i}/{len(selected)} completed; {record['status']}"+(" ("+", ".join(codes)+")" if codes else ""),flush=True)
            if client.failed_calls and not client.events:
                consecutive_no_provider_success+=1
            else:
                consecutive_no_provider_success=0
            stop=client.blocked_code or ("repeated_provider_failures" if consecutive_no_provider_success>=2 else None)
            if stop:
                provenance.update(stop_reason=stop,completed_contexts=i,attempted_calls=sum(r["attempted_calls"] for r in records),
                                  total_attempted_calls=sum(r["attempted_calls"] for r in history))
                write(out/"run.json",provenance)
                raise SystemExit("Pilot stopped: "+stop+". Partial run cannot be scored. No more requests were sent.")
    create_reviews(out,records)
    protect_review_csv(out)
    provenance.update(complete=True,completed_contexts=len(records),attempted_calls=sum(r["attempted_calls"] for r in records),
                      total_attempted_calls=sum(r["attempted_calls"] for r in history),
                      historical_provider_failure_attempts=sum(bool(r.get("provider_failure")) for r in history))
    write(out/"run.json",provenance)
    print("Review answer_review.csv, claim_review.csv and citation_review.csv before scoring.",flush=True)

def score(out):
    provenance=read(out/"run.json")
    rows=[json.loads(x) for x in (out/"cases.jsonl").read_text(encoding="utf-8").splitlines()]
    if not provenance.get("complete") or [r["case_id"] for r in rows]!=provenance["case_ids"]:
        raise ValueError("Incomplete or changed pilot; no score")
    if rows and all(r.get("status")=="error" for r in rows):
        raise ValueError("Every case failed. This run cannot measure answer quality.")
    aa={r["case_id"] for r in rows if r["answered"]}
    claims={r["case_id"]+":"+c["id"] for r in rows for c in r["research"]["claims"]}
    citations={r["case_id"]+":"+c["id"]+":"+str(i) for r in rows for c in r["research"]["claims"] for i in range(1,len(c["citations"])+1)}
    stats=score_records(rows,read_labels(out/"answer_review.csv","case_id","grade",aa,GRADE),
                        read_labels(out/"claim_review.csv","id","support",claims,LABELS),
                        read_labels(out/"citation_review.csv","id","support",citations,LABELS))
    stats["scope"]=f"Reviewed {provenance['manifest'].get('mode','Adaptive graph')} Gemini pilot on supplied MuSiQue contexts; not live web accuracy. Review independence must be documented separately."
    stats["model"]=provenance["model"]
    stats["resume_count"]=provenance.get("resume_count",0)
    stats["total_attempted_calls"]=provenance.get("total_attempted_calls",provenance.get("attempted_calls"))
    stats["historical_provider_failure_attempts"]=provenance.get("historical_provider_failure_attempts",sum(bool(r.get("provider_failure")) for r in rows))
    write(out/"scores.json",stats);print(json.dumps(stats,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","generate","score","probe"])
    p.add_argument("--data",default="data/musique_full_v1.0_dev.jsonl")
    p.add_argument("--out",type=Path,default=RESULTS/"document-generation-pilot")
    p.add_argument("--model")
    p.add_argument("--mode",choices=["Adaptive graph","Iterative graph"],default="Adaptive graph")
    p.add_argument("--resume-from",type=Path,help="Continue a transiently interrupted pilot in a new --out directory.")
    p.add_argument("--confirm-provider-calls",action="store_true")
    a=p.parse_args()
    if a.resume_from and a.action!="generate":p.error("--resume-from requires generate")
    if a.action=="score":score(a.out);return
    if a.action=="probe":
        if not a.confirm_provider_calls or not a.model:
            p.error("Probe requires --model and --confirm-provider-calls; one Gemini request may incur costs.")
        probe(a.model,provider_key());return
    rows=m.load_rows(a.data);plan=make_plan(rows,a.mode)
    plan_path=PLAN if a.mode=="Adaptive graph" else RESULTS/"document-iterative-generation-manifest.json"
    if a.action=="prepare":
        if plan_path.exists():raise FileExistsError("Manifest already frozen")
        write(plan_path,plan);print("Reserved 12 contexts; no provider calls.");return
    if read(plan_path)!=plan:raise ValueError("Manifest mismatch")
    if not a.confirm_provider_calls or not a.model:
        p.error("Generate requires --model and --confirm-provider-calls; up to 36 Gemini requests may incur costs.")
    if a.out.exists():raise FileExistsError("Choose a new output folder")
    generate(rows,plan,a.out,a.model,provider_key(),resume_from=a.resume_from)

if __name__=="__main__":main()
