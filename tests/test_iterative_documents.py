"""Offline regression suite; model verdicts are simulated, not live accuracy evidence."""
import copy
import numpy as np
import pytest
from src import adaptive_retrieval as a
from src.iterative_retrieval import rank,MAX_PROBES_PER_ROUND
from src.chain_answers import parse_candidate,verified_chain_answer
from src.document_api import build,parse_inputs,validate_search
from src.document_retrieval import document_search

Q="Which reservoir supports the plant operated by the company owned by Aster Holdings?"
SOURCES={"a":"Aster Holdings owns Boreal Components.",
         "b":"Boreal Components operates Cedar Plant.",
         "c":"Cedar Plant depends on water from Echo Reservoir."}
CANDIDATE={"abstain":False,"target":"Echo Reservoir","final_claim_ids":["C3"],"claims":[
    {"id":"C1","text":SOURCES["a"],"quotes":[{"id":"a","text":SOURCES["a"]}],"dependencies":[]},
    {"id":"C2","text":SOURCES["b"],"quotes":[{"id":"b","text":SOURCES["b"]}],"dependencies":[{"id":"C1","bridge":"Boreal Components"}]},
    {"id":"C3","text":SOURCES["c"],"quotes":[{"id":"c","text":SOURCES["c"]}],"dependencies":[{"id":"C2","bridge":"Cedar Plant"}]}]}
VERDICT={"verdicts":[{"id":f"C{i}","atomic":True,"entailed":True,"citations_sufficient":True,"dependencies_valid":True}for i in range(1,4)],
         "target_matches":True,"all_requirements_met":True,"no_contradictions":True,"missing_requirements":[]}

def chunk(i,text):
    return {"id":str(i),"text":text,"document_id":str(i),"page":None,"source":f"{i}.txt","start_char":0,"end_char":len(text)}

def test_query_conditioned_frontier_requeries_bridge():
    chunks=[chunk(0,"Aster Holdings owns Boreal Components."),chunk(1,"Boreal Components\n\nBoreal Components operates Cedar Plant."),
            chunk(2,"Cedar Plant\n\nCedar Plant depends on water from Echo Reservoir."),chunk(3,"Aster Holdings astronomy unrelated.")]
    data={"chunks":chunks,"lex":np.array([[.9,0,.0,.25],[.8,.03,.01,.1]]),"sem":None,"links":a.build_links(chunks),
          "probes":[Q,"reservoir water supply"]}
    evidence,bridges,selected,rounds=rank(data,Q,top_k=3)
    assert selected==[0,1,2]
    assert len(bridges)==2 and rounds[0]["probes"]==[]
    assert rounds[1]["bridge"]=="boreal components" and rounds[2]["bridge"]=="cedar plant"
    assert all(len(x["probes"])<=MAX_PROBES_PER_ROUND for x in rounds)
    assert all("not a factual relation" in b["note"] for b in bridges)
    assert rank(data,Q,top_k=5,max_chars=5)[0]==[]
    assert sum(len(c["text"]) for c in rank(data,Q,top_k=5,max_chars=90)[0])<=90

def test_complete_path_passes():
    parsed=parse_candidate(CANDIDATE,SOURCES,Q)
    assert parsed["target"]=="Echo Reservoir" and parsed["claims"][2]["dependencies"][0]["id"]=="C2"

@pytest.mark.parametrize("mutation",["bad_quote","missing_dependency","wrong_target","unknown_source","fake_bridge","forward_edge","orphan","numeric","compound","duplicate_final"])
def test_reject_malformed_or_incomplete_chain(mutation):
    raw=copy.deepcopy(CANDIDATE)
    c=raw["claims"][-1]
    if mutation=="bad_quote":c["quotes"][0]["text"]="Invented fact about an unknown place."
    elif mutation=="missing_dependency":c["dependencies"]=[]
    elif mutation=="wrong_target":raw["target"]="Mars"
    elif mutation=="unknown_source":c["quotes"][0]["id"]="d"
    elif mutation=="fake_bridge":c["dependencies"][0]["bridge"]="Moon"
    elif mutation=="forward_edge":raw["claims"][0]["dependencies"]=[{"id":"C3","bridge":"Cedar Plant"}]
    elif mutation=="orphan":raw["final_claim_ids"]=["C2"];raw["target"]="Cedar Plant"
    elif mutation=="numeric":c["text"]+=" in 2025"
    elif mutation=="compound":c["text"]+="; further fact"
    elif mutation=="duplicate_final":raw["final_claim_ids"]=["C3","C3"]
    assert parse_candidate(raw,SOURCES,Q) is None

@pytest.mark.parametrize("field",["target_matches","all_requirements_met","no_contradictions","missing_requirements","atomic","entailed","citations_sufficient","dependencies_valid","duplicate_verdict",None])
def test_verification_is_fail_closed(field):
    verdict=copy.deepcopy(VERDICT)
    if field in verdict:verdict[field]=["missing"] if field=="missing_requirements" else False
    elif field=="duplicate_verdict":verdict["verdicts"][2]["id"]="C1"
    elif field:verdict["verdicts"][1][field]=False
    class Client:
        calls=0
        def complete(self,prompt):
            self.calls+=1
            if self.calls==1:return CANDIDATE
            assert "contradicts" in prompt and "Aster Holdings disputes this claim." in prompt
            return verdict
    client=Client()
    ev=[{"id":k,"text":v} for k,v in SOURCES.items()]+[{"id":"d","text":"Aster Holdings disputes this claim."}]
    # The mocked reviewer determines the verdict; this checks propagation, not entailment.
    result=verified_chain_answer(Q,ev,client)
    assert result["abstain"]==(field is not None) and client.calls==2

def test_iterative_path_and_model_budget(monkeypatch):
    index=build(parse_inputs({"sample":True}),None)
    def features(q,i,p,planned=None):
        n=len(i["chunks"])
        return {"chunks":i["chunks"],"lex":np.array([[.5]*n]),"sem":None,"links":a.build_links(i["chunks"]),"status":"fallback","probes":[q]}
    monkeypatch.setattr(a,"features",features)
    r=document_search(Q,index,"Iterative graph",top_k=5)
    assert r["reasoning"]["answer"]=="Echo Reservoir" and len(r["retrieval_rounds"])==3
    assert document_search(Q,index,"Iterative graph",top_k=2)["reasoning"]["status"]=="budget_limited"
    class Client:
        def __init__(self):self.events=[];self.calls=0
        def complete(self,prompt):
            self.calls+=1;self.events.append({"status":"ok"})
            if self.calls==1:return {"queries":["reservoir drought impacts"]}
            return {"abstain":True}
    c=Client()
    r=document_search("Explain the operational risks.",index,"Iterative graph",client=c)
    assert c.calls==2 and r["answer"]["abstain"]
    assert validate_search({"question":Q,"mode":"Iterative graph","top_k":5})[1]=="Iterative graph"

def test_generation_manifest_excludes_all_previous_ids():
    from benchmarks import document_iterative as i
    from benchmarks.document_generation import RESULTS
    from benchmarks.document_audit import read
    plan=read(RESULTS/i.PLAN)
    gen=read(RESULTS/"document-iterative-generation-manifest.json")
    dev,test,live=map(set,[plan["development_ids"],plan["evaluation_ids"],gen["pair_ids"]])
    assert len(dev)==30 and len(test)==60 and len(live)==6
    assert not ((dev|test|live)&i.excluded_ids())
    assert not(dev&test or dev&live or test&live)
    assert gen["max_requests"]==36

def test_live_mode_api_three_request_success(monkeypatch):
    """Mock HTTP provider; exercise the real API, extraction, rank, synthesis and review."""
    import httpx,json
    from fastapi.testclient import TestClient
    import api
    from src import document_api
    from src.gemini_client import GeminiClient

    key="test.key_token-1234567890"
    calls=[]
    def provider(request):
        assert request.headers["x-goog-api-key"]==key
        prompt=json.loads(request.content)["contents"][0]["parts"][0]["text"]
        data=json.loads(prompt.split("\n",1)[1]);calls.append(data)
        if len(calls)==1:
            raw={"queries":["Aster Holdings ownership","Cedar Plant water dependence"]}
        elif len(calls)==2:
            ss=data["sources"]
            def quote(value):
                source=next(s for s in ss if value in s["text"])
                return {"id":source["id"],"text":value}
            # One coherent source-backed chain across three documents.
            raw={"abstain":False,"target":"Echo Reservoir","final_claim_ids":["C3"],"claims":[
                {"id":"C1","text":"Aster Holdings owns Boreal Components.","quotes":[quote("Aster Holdings owns Boreal Components.")],"dependencies":[]},
                {"id":"C2","text":"Boreal Components operates the Cedar Plant.","quotes":[quote("Boreal Components operates the Cedar Plant.")],"dependencies":[{"id":"C1","bridge":"Boreal Components"}]},
                {"id":"C3","text":"Cedar Plant depends on water from Echo Reservoir.","quotes":[quote("Cedar Plant depends on water from Echo Reservoir.")],"dependencies":[{"id":"C2","bridge":"Cedar Plant"}]}]}
        else:
            assert len(calls)==3 and len(data["sources"])==3
            raw=VERDICT
        return httpx.Response(200,json={"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":json.dumps(raw)}]}}]})
    monkeypatch.setattr(document_api,"GeminiClient",lambda key,**kw:GeminiClient(key,transport=httpx.MockTransport(provider),**kw))
    with TestClient(api.app) as client:
        reply=client.post("/documents/index",json={"sample":True})
        assert reply.status_code==200
        headers={"X-Document-Session":reply.json()["session"]}
        try:
            response=client.post("/documents/search",headers=headers,json={"question":"Explain the relationships connecting Aster Holdings and Echo Reservoir.","mode":"Iterative graph","top_k":5,"gemini_key":key})
            assert response.status_code==200,response.text
            r=response.json()["result"]
            assert r["status"]=="answered" and r["answer"]["target"]=="Echo Reservoir" and len(calls)==3
            assert len(r["answer"]["claims"])==3 and key not in response.text
        finally:
            client.delete("/documents/session",headers=headers)

def test_benchmark_and_ui_render_actual_results():
    from src.demo_page import render_benchmarks,render_documents
    html=render_benchmarks()
    assert "24/60 (40.0%)" in html and "33/60 (55.0%)" in html
    assert "AI-assisted review" in html and "Fully grounded correct answer" in html
    assert "Iterative graph" in render_documents()
