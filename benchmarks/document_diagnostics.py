"""Opt-in generation-only diagnostic and controlled paired test.

No planning/ranking/provider requests in inspect. Both methods receive the same
ordinary source passages; annotations and expected answers stay in local logs.
No new API dependencies. Resume from recorded transient failures only.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time
from benchmarks.document_generation import (CountingClient,provider_key,
    protect_review_csv,safe_code,RESUMABLE_CODES,FATAL_CODES)
from benchmarks.answer_quality import create_reviews,score_records,read_labels,GRADE,LABELS
from src.chain_answers import verified_chain_answer, VERSION as CHAIN_VERSION
from src.document_answers import verified_answer
from src.span_answers import verified_span_answer,VERSION as SPAN_VERSION
from src.extraction import ProviderError

ROOT=Path(__file__).resolve().parents[1]
SUITE=ROOT/"results/document-generation-diagnostic-suite.json"
# Hash fixed prior to any live generation; reject edited/relabelled fixtures.
SUITE_HASH="01973ff0a78745eae4b9325fe7d3a3b120cf96eac1e0fe31bed3f7e8a9abb9ce"
METHODS={"Adaptive graph":verified_answer,"Iterative graph":verified_chain_answer,"Span-verified graph":verified_span_answer}
MAX_RESUMES=2

def load_suite(path=SUITE):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SUITE_HASH:raise ValueError("Frozen suite hash mismatch")
    suite=json.loads(raw)
    if len(suite["diagnostic"])!=12 or len(suite["paired"])!=12:raise ValueError("Unexpected suite size")
    for cohort in ("diagnostic","paired"):
        for c in suite[cohort]:
            ev=c["evidence"]
            if not 1<=len(ev)<=5 or sum(len(e["text"]) for e in ev)>12000 or len({e["id"] for e in ev})!=len(ev):
                raise ValueError("Evidence budget or identity mismatch")
    return suite

def schedule(suite,phase):
    jobs=[]
    cohort="diagnostic" if phase=="diagnostic" else "paired"
    for i,case in enumerate(suite[cohort]):
        methods=(["Iterative graph"] if phase=="diagnostic" else
            ["Adaptive graph","Iterative graph"] if phase=="paired" else
            ["Iterative graph","Span-verified graph"])
        if (phase=="paired" and i%2) or (phase=="span_paired" and (i//2)%2):methods.reverse()
        for mode in methods:
            jobs.append((case["case_id"]+"::"+mode,case,mode))
    return jobs

def outcome(job,client):
    task_id,case,mode=job
    evidence=case["evidence"];trace={};start=time.perf_counter()
    try:
        # Only question and exact source passages are passed. Neither the
        # condition label, gold annotations, reference, nor previous results
        # reach the model.
        response=METHODS[mode](case["question"],evidence,client,trace)
        status="abstained" if response["abstain"] else "answered"
        code=None
    except (ProviderError,ValueError) as e:
        response={"abstain":True,"claims":[]}
        status="error";code=safe_code(getattr(e,"code","invalid_citations"))
    assertions=[]
    index={p["id"]:p["text"] for p in evidence}
    for c in response["claims"]:
        cites=[]
        for q in c["quotes"]:
            if q["id"] not in index or q["text"] not in index[q["id"]]:
                raise RuntimeError("Unexpected non-verbatim claim escaped verification")
            citation={"id":q["id"],"quote":q["text"]}
            if "span_id" in q:
                if index[q["id"]][q["quote_start"]:q["quote_end"]]!=q["text"]:
                    raise RuntimeError("Source span offset mismatch")
                citation.update(span_id=q["span_id"],quote_start=q["quote_start"],quote_end=q["quote_end"])
            cites.append(citation)
        assertions.append({"id":c["id"],"text":c["text"],"citations":cites,
                           **({"dependencies":c["dependencies"]} if "dependencies" in c else {})})
    if client.attempted_calls>2:raise RuntimeError("Unexpected extra provider call")
    return {"case_id":task_id,"context_id":case["case_id"],"pair_id":case["pair_id"],
            "hops":case["hops"],"condition":case["condition"],"mode":mode,
            "question":case["question"],"reference_answerable":case["reference_answerable"],
            "reference_answer":case["reference_answer"],"reference_aliases":case["reference_aliases"],
            "status":status,"answered":bool(assertions),"error_code":code,
            "verification_diagnostics":trace,"provider_failure":status=="error" or bool(client.failed_calls),
            "provider_error_codes":list(client.failure_codes),"provider_events":client.events,
            "attempted_calls":client.attempted_calls,"latency_seconds":time.perf_counter()-start,
            "research":{"claims":assertions,"evidence":evidence,
                        **({"target":response["target"],"final_claim_ids":response["final_claim_ids"]} if "target" in response else {})}}

def stop_code(record):
    return next((c for c in record["provider_error_codes"] if c in FATAL_CODES or c=="request_error"),None)

def checkpoint(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def load_progress(out,meta,jobs):
    prior=json.loads((out/"run.json").read_text(encoding="utf-8"))
    for k in ("phase","model","suite_sha256","job_ids","initial_max_requests"):
        if prior.get(k)!=meta[k]:raise ValueError("Resume manifest/model mismatch")
    if prior.get("chain_version") != meta.get("chain_version"):raise ValueError("Chain version mismatch")
    if prior.get("span_version")!=meta.get("span_version"):raise ValueError("Span version mismatch")
    if prior.get("complete") or prior.get("stop_reason") not in RESUMABLE_CODES or prior.get("resume_count",0)>=MAX_RESUMES:
        raise ValueError("Resume requires a recorded transient failure and remaining resume allowance")
    history=[json.loads(l) for l in (out/"attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    final=[];failures=0
    for record in history:
        pos=len(final)
        if pos>=len(jobs):raise ValueError("Attempt history too long")
        ident,c,mode=jobs[pos]
        if (record["case_id"]!=ident or record["mode"]!=mode or record["question"]!=c["question"] or
            record["research"]["evidence"]!=c["evidence"] or record["reference_answerable"]!=c["reference_answerable"] or
            record["reference_answer"]!=c["reference_answer"] or
            not 0<=record["attempted_calls"]<=2):raise ValueError("Attempt history mismatch")
        code=stop_code(record)
        if code:
            if code not in RESUMABLE_CODES or record["status"]!="error":raise ValueError("Non-resumable attempt")
            failures+=1
        else:final.append(record)
    if not history or stop_code(history[-1])!=prior["stop_reason"] or sum(r["attempted_calls"] for r in history)!=prior["total_attempted_calls"] or failures!=prior["resume_count"]+1:
        raise ValueError("Inconsistent checkpoint")
    return final,history,prior["resume_count"]+1

def counters(rows):
    return {"contexts":len(rows),"answered":sum(r["answered"] for r in rows),
            "abstained":sum(r["status"]=="abstained" for r in rows),"errors":sum(r["status"]=="error" for r in rows),
            "provider_requests":sum(r["attempted_calls"] for r in rows),
            "rejection_codes":dict(Counter(r["verification_diagnostics"].get("code","unknown") for r in rows))}
def report(rows,phase):
    groups={}
    for r in rows:groups.setdefault(r["condition"] if phase=="diagnostic" else r["mode"],[]).append(r)
    return {"scope":"Operational diagnostics only; answer/citation correctness requires review.",
            "groups":{name:counters(records) for name,records in groups.items()}}

class RequestPacer:
    """One shared completion-to-start cooldown across all evaluation jobs."""
    def __init__(self,interval,clock=time.monotonic,sleep=time.sleep):
        if not math.isfinite(interval) or not 0<=interval<=120:
            raise ValueError("Request interval must be between 0 and 120 seconds")
        self.interval=interval;self.clock=clock;self.sleep=sleep;self.last_finished=None
    def wait(self):
        if self.last_finished is None:return 0.0
        remaining=max(0.0,self.interval-(self.clock()-self.last_finished))
        start=self.clock()
        if remaining:self.sleep(remaining)
        return max(0.0,self.clock()-start)
    def finished(self):
        self.last_finished=self.clock()


class PacedClient:
    """Preserve provider counters, error codes and one-attempt policy."""
    def __init__(self,client,pacer):
        self.client=client;self.pacer=pacer;self.wait_seconds=0.0
    def __getattr__(self,name):
        return getattr(self.client,name)
    def complete(self,*args,**kwargs):
        self.wait_seconds+=self.pacer.wait()
        try:return self.client.complete(*args,**kwargs)
        finally:self.pacer.finished()


def generate(suite,phase,out,model,key,resume=False,client_factory=CountingClient,min_request_interval=0.0):
    pacer=RequestPacer(min_request_interval)
    jobs=schedule(suite,phase)
    meta={"complete":False,"phase":phase,"model":model,"suite_sha256":SUITE_HASH,
          "job_ids":[j[0] for j in jobs],"initial_max_requests":2*len(jobs),"resume_count":0}
    meta["chain_version"] = CHAIN_VERSION
    if phase=="span_paired":meta["span_version"]=SPAN_VERSION
    if resume:
        final,history,meta["resume_count"]=load_progress(out,meta,jobs)
    else:
        out.mkdir(parents=True,exist_ok=False);final=[];history=[]
    meta.update(completed_jobs=len(final),total_attempted_calls=sum(r["attempted_calls"] for r in history),
                latest_min_request_interval_seconds=min_request_interval)
    checkpoint(out/"run.json",meta)
    with (out/"attempts.jsonl").open("a" if resume else "x",encoding="utf-8") as journal:
        for i,job in enumerate(jobs[len(final):],len(final)+1):
            client=client_factory(key,model=model,max_attempts=1,timeout=30,max_output_tokens=2500)
            if min_request_interval:client=PacedClient(client,pacer)
            rec=outcome(job,client)
            rec["min_request_interval_seconds"]=min_request_interval
            rec["pacing_wait_seconds"]=client.wait_seconds if min_request_interval else 0.0
            history.append(rec);journal.write(json.dumps(rec,ensure_ascii=False)+"\n");journal.flush()
            stop=stop_code(rec)
            if not stop:final.append(rec)
            meta.update(completed_jobs=len(final),total_attempted_calls=sum(r["attempted_calls"] for r in history))
            if stop:meta["stop_reason"]=stop
            checkpoint(out/"run.json",meta)
            diag=rec["verification_diagnostics"]
            print(f"Job {i}/{len(jobs)} {rec['condition']} | {rec['mode']} | {rec['status']} | {diag.get('code','unknown')}",flush=True)
            if stop:
                raise SystemExit("Stopped: "+stop+". No more requests. Use --resume only for a recorded transient error.")
    with (out/"cases.jsonl").open("x",encoding="utf-8") as f:
        for rec in final:f.write(json.dumps(rec,ensure_ascii=False)+"\n")
    create_reviews(out,final);protect_review_csv(out)
    checkpoint(out/"diagnostics.json",report(final,phase))
    meta["complete"]=True
    checkpoint(out/"run.json",meta)
    print("Complete. Diagnostic codes saved; review CSVs before accuracy scoring.",flush=True)

def score(out,suite):
    meta=json.loads((out/"run.json").read_text(encoding="utf-8"))
    rows=[json.loads(l) for l in (out/"cases.jsonl").read_text(encoding="utf-8").splitlines()]
    jobs=schedule(suite,meta["phase"])
    if not meta.get("complete") or meta.get("suite_sha256")!=SUITE_HASH or meta["job_ids"]!=[j[0] for j in jobs] or meta["job_ids"]!=[r["case_id"] for r in rows]:raise ValueError("Incomplete or modified run")
    if meta.get("chain_version", "atomic-evidence-chain-v1") not in ("atomic-evidence-chain-v1",CHAIN_VERSION):
        raise ValueError("Chain version mismatch")
    if meta["phase"]=="span_paired" and meta.get("span_version") not in ("span-evidence-chain-v2", SPAN_VERSION):
        raise ValueError("Span version mismatch")
    for r,(_,c,mode) in zip(rows,jobs):
        if (r["mode"]!=mode or r["context_id"]!=c["case_id"] or
            r["question"]!=c["question"] or r["research"]["evidence"]!=c["evidence"] or
            r["reference_answerable"]!=c["reference_answerable"] or r["reference_answer"]!=c["reference_answer"]):
            raise ValueError("Recorded context differs from frozen test")
        claims = r["research"]["claims"]
        if (r["status"] not in {"answered","abstained","error"} or
                r["answered"] is not bool(claims) or bool(claims) != (r["status"]=="answered") or
                r["condition"] != c["condition"] or r["pair_id"] != c["pair_id"] or
                len({v["id"] for v in claims}) != len(claims) or
                any(not v["citations"] for v in claims)):
            raise ValueError("Inconsistent recorded outcome")
        passages={p["id"]:p["text"] for p in c["evidence"]}
        for claim in r["research"]["claims"]:
            for q in claim["citations"]:
                if q["id"] not in passages or not q["quote"].strip() or q["quote"] not in passages[q["id"]]:
                    raise ValueError("Recorded citation is not verbatim")
                if mode=="Span-verified graph" and ("span_id" not in q or
                    not 0<=q["quote_start"]<q["quote_end"]<=len(passages[q["id"]]) or
                    passages[q["id"]][q["quote_start"]:q["quote_end"]]!=q["quote"]):
                    raise ValueError("Recorded span offset mismatch")
    aa={r["case_id"] for r in rows if r["answered"]}
    ck={r["case_id"]+":"+c["id"] for r in rows for c in r["research"]["claims"]}
    refs={r["case_id"]+":"+c["id"]+":"+str(i) for r in rows for c in r["research"]["claims"] for i in range(1,len(c["citations"])+1)}
    labels=read_labels(out/"answer_review.csv","case_id","grade",aa,GRADE)
    claims=read_labels(out/"claim_review.csv","id","support",ck,LABELS)
    citations=read_labels(out/"citation_review.csv","id","support",refs,LABELS)
    result={"scope":"Reviewed diagnostic suite; not generalization evidence or standard MuSiQue score.",
            "phase":meta["phase"],"model":meta["model"],"groups":{}}
    result["pacing_intervals_seconds"]=sorted({r.get("min_request_interval_seconds",0.0) for r in rows})
    result["latency_note"]="End-to-end wall time includes pacing. Mixed pacing intervals invalidate direct latency comparisons."
    groups={}
    for r in rows:groups.setdefault(r["condition"] if meta["phase"]=="diagnostic" else r["mode"],[]).append(r)
    for name,rs in groups.items():
        # ':' is also used inside the case identifier; use explicit keys.
        local_a={r["case_id"] for r in rs if r["answered"]}
        local_c={r["case_id"]+":"+c["id"] for r in rs for c in r["research"]["claims"]}
        local_q={r["case_id"]+":"+c["id"]+":"+str(i) for r in rs for c in r["research"]["claims"] for i in range(1,len(c["citations"])+1)}
        group=score_records(rs,{k:labels[k] for k in local_a},{k:claims[k] for k in local_c},{k:citations[k] for k in local_q})
        def fully_grounded(r):
            return bool(r["answered"] and r["reference_answerable"] and labels[r["case_id"]]=="correct" and
                all(claims[r["case_id"]+":"+c["id"]]=="supported" and
                    all(citations[r["case_id"]+":"+c["id"]+":"+str(i)]=="supported" for i in range(1,len(c["citations"])+1)) for c in r["research"]["claims"]))
        a_count=sum(r["reference_answerable"] for r in rs)
        u_count=len(rs)-a_count
        group["fully_grounded_correct_count"]=sum(fully_grounded(r) for r in rs)
        group["fully_grounded_correct_rate"]=group["fully_grounded_correct_count"]/a_count if a_count else None
        group["correct_unanswerable_abstentions"]=sum(not r["reference_answerable"] and r["status"]=="abstained" for r in rs)
        group["correct_unanswerable_abstention_rate"]=group["correct_unanswerable_abstentions"]/u_count if u_count else None
        group["scope"]="Supplied-context diagnostic on reviewed cases; not standard MuSiQue accuracy."
        group["note"]="Review independence must be documented; errors are not counted as abstentions."
        result["groups"][name]=group
    if meta["phase"] in ("paired","span_paired"):
        def success(row):
            return fully_grounded(row) if row["reference_answerable"] else row["status"]=="abstained"
        pair_groups={}
        for r in rows:pair_groups.setdefault(r["context_id"],{})[r["mode"]]=r
        pair_counts={"answerable":Counter(),"unanswerable":Counter()}
        baseline,challenger=(("Adaptive graph","Iterative graph") if meta["phase"]=="paired" else ("Iterative graph","Span-verified graph"))
        base_key,challenger_key=(("adaptive_only","iterative_only") if meta["phase"]=="paired" else ("iterative_only","span_only"))
        result["paired_methods"]={"baseline":baseline,"challenger":challenger}
        for pair in pair_groups.values():
            a,i=pair[baseline],pair[challenger]
            aa,ii=success(a),success(i)
            key="both" if aa and ii else base_key if aa else challenger_key if ii else "neither"
            pair_counts["answerable" if a["reference_answerable"] else "unanswerable"][key]+=1
        result["paired_success_counts"]={k:{name:v[name] for name in ("both",base_key,challenger_key,"neither")} for k,v in pair_counts.items()}
    checkpoint(out/"scores.json",result)
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["inspect","generate","score"])
    p.add_argument("--phase",choices=["diagnostic","paired","span_paired"],default="diagnostic")
    p.add_argument("--out",type=Path)
    p.add_argument("--model")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--min-request-interval",type=float,default=0.0,help="Seconds to wait after each completed provider request, shared across jobs; 0 disables pacing.")
    p.add_argument("--confirm-provider-calls",action="store_true")
    a=p.parse_args();suite=load_suite()
    if a.action=="inspect":
        print(suite["scope"])
        for phase in ("diagnostic","paired","span_paired"):
            jobs=schedule(suite,phase)
            print(f"{phase}: {len(jobs)} jobs, at most {2*len(jobs)} initial provider requests")
        return
    if a.out is None:p.error("--out is required")
    if a.action=="score":score(a.out,suite);return
    if not math.isfinite(a.min_request_interval) or not 0<=a.min_request_interval<=120:p.error("--min-request-interval must be between 0 and 120")
    if not a.model or not a.confirm_provider_calls:p.error("An explicit model and --confirm-provider-calls are required")
    if a.out.exists()!=a.resume:p.error("Use a new output directory or an explicitly resumed recorded transient failure")
    if a.min_request_interval:print(f"Provider request cooldown: {a.min_request_interval:g}s; no automatic retries.",flush=True)
    generate(suite,a.phase,a.out,a.model,provider_key(),a.resume,min_request_interval=a.min_request_interval)
if __name__=="__main__":main()
