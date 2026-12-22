"""Local-only regressions for rejection telemetry, isolation, frozen jobs and resume."""
import copy
import json
from pathlib import Path
import pytest
from src.chain_answers import verified_chain_answer,parse_candidate
from src.document_answers import verified_answer
from src.extraction import ProviderError
from benchmarks import document_diagnostics as d
from test_iterative_documents import CANDIDATE,Q,SOURCES,VERDICT

EV=[{"id":k,"text":v} for k,v in SOURCES.items()]

class Stub:
    def __init__(self,*args,**kwargs):
        self.attempted_calls=0;self.failed_calls=0;self.failure_codes=[];self.events=[];self.prompts=[]
        self.responses=[{"abstain":True,"claims":[]}]
    def complete(self,prompt):
        self.attempted_calls+=1;self.prompts.append(prompt)
        response=self.responses.pop(0)
        if isinstance(response,ProviderError):
            self.failed_calls+=1;self.failure_codes.append(response.code);raise response
        self.events.append({"status":"ok"});return response

@pytest.mark.parametrize("mutation,code",[("bad_quote","quote_not_verbatim"),("unknown_source","unknown_source"),("fake_bridge","bridge_not_shared"),("numeric","numeric_mismatch"),("wrong_target","final_target_missing"),("orphan","orphan_claim"),("compound","claim_schema"),("duplicate_final","candidate_schema")])
def test_strict_local_codes(mutation,code):
    candidate=copy.deepcopy(CANDIDATE);c=candidate["claims"][-1]
    if mutation=="bad_quote":c["quotes"][0]["text"]="Invented fact not in the source."
    if mutation=="unknown_source":c["quotes"][0]["id"]="unknown-secret"
    if mutation=="fake_bridge":c["dependencies"][0]["bridge"]="invented entity"
    if mutation=="numeric":c["text"]+=" in 2025"
    if mutation=="wrong_target":candidate["target"]="Mars"
    if mutation=="orphan":candidate["target"]="Cedar Plant";candidate["final_claim_ids"]=["C2"]
    if mutation=="compound":c["text"]+="; claim"
    if mutation=="duplicate_final":candidate["final_claim_ids"]=["C3","C3"]
    diag={}
    assert parse_candidate(candidate,SOURCES,Q,diag) is None
    assert diag=={"stage":"local_validation","code":code}

@pytest.mark.parametrize("f",[verified_answer,verified_chain_answer])
def test_model_abstain_diagnostics(f):
    c=Stub();trace={}
    assert f(Q,EV,c,trace)["abstain"] and c.attempted_calls==1
    assert trace=={"stage":"synthesis","code":"model_abstained"}

def test_verified_chain_accepted_and_rejected():
    for expected in (True,False):
        v=copy.deepcopy(VERDICT);v["verdicts"][-1]["entailed"]=expected
        c=Stub();c.responses=[CANDIDATE,v];trace={}
        res=verified_chain_answer(Q,EV,c,trace)
        assert res["abstain"] is not expected
        assert trace=={"stage":"verification","code":"accepted" if expected else "claim_not_entailed"}
        assert c.attempted_calls==2

def test_provider_error_retains_stage_without_payload():
    c=Stub();c.responses=[ProviderError("quota","secret-token")];trace={}
    with pytest.raises(ProviderError):
        verified_chain_answer(Q,EV,c,trace)
    assert trace=={"stage":"synthesis","code":"provider_error"}

def test_frozen_suite_and_isolation():
    suite=d.load_suite();a=d.schedule(suite,"diagnostic");b=d.schedule(suite,"paired")
    assert len(a)==12 and len(b)==24
    assert len({j[1]["pair_id"] for j in a})==6
    for i in range(0,len(b),2):
        first,second=b[i:i+2]
        assert first[1]==second[1] and first[2]!=second[2]
        for job in (first,second):
            c=Stub();r=d.outcome(job,c)
            payload=json.loads(c.prompts[0].split("\n",1)[1])
            assert set(payload)<={"question","sources","nested_reference_hint"}
            assert payload["sources"]==[{"id":p["id"],"text":p["text"]} for p in job[1]["evidence"]]
            assert r["verification_diagnostics"]["code"]=="model_abstained"
    for i in range(0,12,2):
        a,u=suite["paired"][i:i+2]
        assert a["question"]==u["question"] and a["reference_answerable"] and not u["reference_answerable"]
        assert len({p["id"] for p in a["evidence"]}&{p["id"] for p in u["evidence"]})==4

def test_run_stop_resume_and_score(tmp_path):
    suite=d.load_suite();out=tmp_path/"run";n=0
    def client(*args,**kw):
        nonlocal n
        n+=1;c=Stub()
        if n==3:c.responses=[ProviderError("quota","secret-token")]
        return c
    with pytest.raises(SystemExit,match="quota"):
        d.generate(suite,"diagnostic",out,"mock","unused",client_factory=client)
    prior=json.loads((out/"run.json").read_text(encoding="utf-8"))
    assert prior["completed_jobs"]==2 and not prior["complete"] and n==3
    d.generate(suite,"diagnostic",out,"mock","unused",resume=True,client_factory=client)
    final=json.loads((out/"run.json").read_text(encoding="utf-8"));history=(out/"attempts.jsonl").read_text(encoding="utf-8").splitlines()
    assert final["complete"] and final["completed_jobs"]==12 and final["total_attempted_calls"]==13 and len(history)==13
    assert "secret-token" not in "\n".join(history)
    d.score(out,suite)
    result=json.loads((out/"scores.json").read_text(encoding="utf-8"))
    assert result["groups"]["annotated_gold_oracle"]["fully_grounded_correct_rate"]==0
    assert result["groups"]["replay_retrieved"]["claim_support_rate"] is None
    assert result["groups"]["replay_retrieved"]["correct_unanswerable_abstention_rate"] is None


def test_paired_score_and_honest_benchmark(tmp_path):
    from src.demo_page import render_benchmarks
    out=tmp_path/"paired";suite=d.load_suite()
    d.generate(suite,"paired",out,"mock","unused",client_factory=Stub)
    d.score(out,suite)
    result=json.loads((out/"scores.json").read_text(encoding="utf-8"))
    assert result["paired_success_counts"]["answerable"]=={"both":0,"adaptive_only":0,"iterative_only":0,"neither":6}
    assert result["paired_success_counts"]["unanswerable"]=={"both":6,"adaptive_only":0,"iterative_only":0,"neither":0}
    page=render_benchmarks()
    assert "Iterative graph · generation pilot" in page
    assert "All 12 contexts abstained" in page
