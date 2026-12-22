"""Exact source span tests; all provider responses are mocked."""
import copy
import json
import pytest
from src.span_answers import source_spans,resolve_candidate,verified_span_answer,VERSION,MODE
from src.chain_answers import parse_candidate
from test_iterative_documents import CANDIDATE,Q,SOURCES,VERDICT
from test_generation_diagnostics import Stub
from benchmarks import document_diagnostics as d

EV=[{"id":k,"text":v} for k,v in SOURCES.items()]

def fixture():
    spans=source_spans(SOURCES)
    raw=copy.deepcopy(CANDIDATE)
    for claim in raw["claims"]:
        quotes=claim.pop("quotes")
        claim["span_ids"]=[next(k for k,s in spans.items() if s["id"]==q["id"] and q["text"] in s["text"]) for q in quotes]
    return spans,raw


def test_catalog_exact_unicode_and_long_text():
    sources={"a":" Title\n\nThe year was 1943–1992.  Next sentence.\n"+"x"*2400+"\nEnd."}
    spans=source_spans(sources)
    assert all(s["text"]==sources["a"][s["start"]:s["end"]] and len(s["text"])<=1000 for s in spans.values())
    assert "".join(c for s in spans.values() for c in s["text"] if not c.isspace())=="".join(c for c in sources["a"] if not c.isspace())
    assert any("1943–1992" in s["text"] for s in spans.values())


def test_span_chain_valid_and_offsets():
    spans,raw=fixture()
    trace={}
    result=resolve_candidate(raw,spans,SOURCES,Q,trace)
    assert result["target"]=="Echo Reservoir" and result["verification_version"]==VERSION
    for claim in result["claims"]:
        for quote in claim["quotes"]:
            assert SOURCES[quote["id"]][quote["quote_start"]:quote["quote_end"]]==quote["text"]
    assert trace["code"]=="candidate_valid"


@pytest.mark.parametrize("mutation,code",[
    ("invent_id","unknown_span"),("duplicate","span_schema"),("invent_quote","span_schema"),
    ("numeric","numeric_mismatch"),("bridge","bridge_not_shared"),("orphan","orphan_claim"),
    ("target","final_target_missing"),("tamper","span_integrity"),
])
def test_span_rejects_unsafe_candidates(mutation,code):
    spans,raw=fixture();trace={};claim=raw["claims"][-1]
    if mutation=="invent_id":claim["span_ids"]=["S999"]
    if mutation=="duplicate":claim["span_ids"]*=2
    if mutation=="invent_quote":claim["quotes"]=[{"id":"a","text":"fake"}]
    if mutation=="numeric":claim["text"]+=" in 2025"
    if mutation=="bridge":claim["dependencies"][0]["bridge"]="Moon"
    if mutation=="orphan":raw["final_claim_ids"]=["C2"];raw["target"]="Cedar Plant"
    if mutation=="target":raw["target"]="Moon"
    if mutation=="tamper":spans[claim["span_ids"][0]]["text"]="changed"
    assert resolve_candidate(raw,spans,SOURCES,Q,trace) is None
    assert trace["code"]==code


def test_span_same_reviewer_and_budget():
    _,raw=fixture()
    for accepted in (True,False):
        verdict=copy.deepcopy(VERDICT);verdict["all_requirements_met"]=accepted
        c=Stub();c.responses=[raw,verdict];trace={}
        answer=verified_span_answer(Q,EV,c,trace)
        assert answer["abstain"] is not accepted and c.attempted_calls==2
        prompt=json.loads(c.prompts[0].split("\n",1)[1])
        assert set(prompt)=={"question","nested_reference_hint","sources"}
        assert prompt["sources"][0]["spans"][0]["span_id"]=="S1"
        review=json.loads(c.prompts[1].split("\n",1)[1])
        assert review["sources"]==EV
        assert trace["code"]==("accepted" if accepted else "requirements_unmet")


def test_experimental_mode_same_retrieval_and_local_path(monkeypatch):
    from src import adaptive_retrieval as a
    import numpy as np
    from src.document_retrieval import document_search
    from src.document_api import build,parse_inputs,validate_search
    index=build(parse_inputs({"sample":True}),None)
    def features(q,i,p,planned=None):
        n=len(i["chunks"])
        return {"chunks":i["chunks"],"lex":np.array([[.5]*n]),"sem":None,"links":a.build_links(i["chunks"]),"status":"fallback","probes":[q]}
    monkeypatch.setattr(a,"features",features)
    old=document_search(Q,index,"Iterative graph",top_k=5)
    new=document_search(Q,index,MODE,top_k=5)
    assert new["evidence"]==old["evidence"] and new["reasoning"]==old["reasoning"]
    assert validate_search({"question":Q,"mode":MODE,"top_k":5})[1]==MODE


def test_span_paired_evaluation(tmp_path):
    suite=d.load_suite();jobs=d.schedule(suite,"span_paired")
    assert len(jobs)==24
    for i in range(0,24,2):
        a,b=jobs[i:i+2]
        assert a[1]==b[1] and {a[2],b[2]}=={"Iterative graph",MODE}
    for answerable in (True,False):
        first=[a[2] for a in jobs[::2] if a[1]["reference_answerable"] is answerable]
        assert first.count(MODE)==3 and first.count("Iterative graph")==3
    out=tmp_path/"run"
    d.generate(suite,"span_paired",out,"mock","unused",client_factory=Stub)
    d.score(out,suite)
    scores=json.loads((out/"scores.json").read_text())
    assert scores["paired_methods"]["challenger"]==MODE
    assert scores["paired_success_counts"]["answerable"]["neither"]==6
    assert scores["paired_success_counts"]["unanswerable"]["both"]==6


def test_span_live_document_search(monkeypatch):
    import numpy as np
    from src import adaptive_retrieval as a
    from src.document_api import build,parse_inputs
    from src.document_retrieval import document_search
    index=build(parse_inputs({"sample":True}),None)
    def features(q,i,p,planned=None):
        n=len(i["chunks"])
        return {"chunks":i["chunks"],"lex":np.array([[.5]*n]),"sem":None,"links":a.build_links(i["chunks"]),"status":"fallback","probes":[q]}
    monkeypatch.setattr(a,"features",features)
    class Client:
        def __init__(self):self.calls=0;self.events=[]
        def complete(self,prompt):
            self.calls+=1
            payload=json.loads(prompt.split("\n",1)[1])
            if self.calls==1:return {"queries":["Aster ownership Cedar Plant reservoir"]}
            if self.calls==2:
                raw=copy.deepcopy(CANDIDATE)
                raw["claims"][1]["text"]="Boreal Components operates the Cedar Plant."
                raw["claims"][1]["quotes"][0]["text"]="Boreal Components operates the Cedar Plant."
                spans=[s for p in payload["sources"] for s in p["spans"]]
                for claim in raw["claims"]:
                    quotes=claim.pop("quotes")
                    claim["span_ids"]=[next(s["span_id"] for s in spans if q["text"] in s["text"]) for q in quotes]
                return raw
            return VERDICT
    c=Client()
    r=document_search("Explain the relationships connecting Aster Holdings and Echo Reservoir.",index,MODE,client=c)
    assert r["status"]=="answered" and r["answer"]["target"]=="Echo Reservoir" and c.calls==3
    assert r["answer"]["verification_version"]==VERSION


def test_diagnostic_benchmark_and_span_option():
    from src.demo_page import render_benchmarks,render_documents
    assert "Generation failure diagnostic" in render_benchmarks()
    assert "Paired generation · source-span verification" in render_benchmarks()
    assert "Span-verified graph" in render_documents()
