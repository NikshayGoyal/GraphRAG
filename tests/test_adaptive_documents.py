import numpy as np
from src.adaptive_retrieval import build_links,probes,rank,POLICIES
from src.document_answers import plan_queries,verified_answer
from src.document_api import build,parse_inputs
from src.document_retrieval import adaptive_fuse,document_search
import pytest

def chunk(i,text,page=None,start=0,doc=None):
    return {"id":str(i),"text":text,"document_id":doc or str(i),"page":page,"source":f"{i}.txt","start_char":start,"end_char":start+len(text)}

def test_heading_mention_links_and_overlap():
    chunks=[chunk(0,"Northern Company\n\nIt works with Cedar Plant."),
            chunk(1,"Cedar Plant\n\nIt is based in Delta Region."),
            chunk(2,"Unrelated astronomy notes."),
            chunk(3,"Cedar Plant\n\nIt operates in this area.",doc="1",start=80)]
    links=build_links(chunks)
    assert links[0][1][1]=="cedar plant"
    assert links[1][3] # same-document nonoverlapping chunks permitted
    assert 2 not in links[0]
    assert all(len(a)<=8 for a in links)
    overlap=[chunk(0,"Cedar Plant operates.",doc="d",start=0),chunk(1,"Cedar Plant occupies land.",doc="d",start=4)]
    assert not build_links(overlap)[0]

def test_clause_probes_keep_original_and_bound():
    q="Who founded the company that operates the plant which is located in Delta Region?"
    p=probes(q)
    assert p[0]==q and 2<=len(p)<=4 and len(p)==len(set(p))

def test_rank_budget_and_bridge_without_fact_assertion():
    chunks=[chunk(0,"Cedar Plant works with Northwind Group."),chunk(1,"Northwind Group operates River Port."),chunk(2,"Astronomy and stars.")]
    data={"chunks":chunks,"lex":np.array([[.8,.02,.01],[.4,.3,.01]]),"sem":None,
          "links":build_links(chunks),"status":"fallback","probes":["original","probe"]}
    evidence,bridges,selected=rank(data,"bridge",2,200)
    assert [c["id"] for c in evidence]==["0","1"]
    assert bridges and bridges[0]["note"]=="Retrieval hint only; not a factual relation."
    forced,_,_=rank(data,"bridge",1,100,required=["1"])
    assert forced[0]["id"]=="1"
    assert rank(data,"bridge",2,5)[0]==[]

def test_adaptive_preserves_exact_path(monkeypatch):
    from src import adaptive_retrieval as a
    docs=parse_inputs({"sample":True}); index=build(docs,None)
    def fake(q,i,p,planned=None):
        n=len(i["chunks"])
        return {"chunks":i["chunks"],"lex":np.array([[.2]*n]),"sem":None,"links":a.build_links(i["chunks"]),"status":"fallback","probes":[q]}
    monkeypatch.setattr(a,"features",fake)
    q="Which reservoir supports the plant operated by the company owned by Aster Holdings?"
    r=adaptive_fuse(q,index,5)
    assert r["reasoning"]["answer"]=="Echo Reservoir"
    assert len(r["reasoning"]["steps"])==3
    assert r["semantic_status"]=="fallback"
    assert adaptive_fuse(q,index,2)["reasoning"]["status"]=="budget_limited"

@pytest.mark.parametrize("raw,expected",[
    ({"queries":["plant ownership"]},["plant ownership"]),
    ({"queries":["a"]},None),({"queries":["x"*221]},None),
    ({"queries":["valid query"]*4},None),({"queries":["valid query"],"answer":"wrong"},None),
    ({"queries":["question text"]},None)])
def test_optional_validated_plan(raw,expected):
    class Client:
        def complete(self,prompt):
            assert '"question": "question text"' in prompt
            return raw
    assert plan_queries("question text",Client())==expected

def test_verifier_sees_all_retrieved_passages():
    ev=[{"id":"a","text":"Alpha owns Beta."},{"id":"b","text":"Alpha does not own Beta."}]
    class Client:
        def __init__(self):self.n=0
        def complete(self,prompt):
            self.n+=1
            if self.n==1:return {"abstain":False,"claims":[{"text":"Alpha owns Beta.","quotes":[{"id":"a","text":"Alpha owns Beta."}]}]}
            assert "Alpha does not own Beta." in prompt
            return {"supported":[],"answers_question":False}
    assert verified_answer("Who owns Beta?",ev,Client())["abstain"]

def test_model_planning_and_synthesis_integration(monkeypatch):
    from src import adaptive_retrieval as a
    idx=build(parse_inputs({"sample":True}),None)
    def fake(q,i,p,planned=None):
        assert planned==["battery production"]
        n=len(i["chunks"])
        return {"chunks":i["chunks"],"lex":np.array([[.4]*n]),"sem":None,"links":a.build_links(i["chunks"]),"status":"fallback","probes":[q,*planned]}
    monkeypatch.setattr(a,"features",fake)
    class Client:
        def __init__(self):self.events=[];self.n=0
        def complete(self,prompt):
            self.n+=1;self.events.append({"status":"ok"})
            if self.n==1:return {"queries":["battery production"]}
            return {"abstain":True}
    c=Client()
    r=document_search("What risks affect production?",idx,"Adaptive graph",client=c)
    assert r["query_planner"]=="Gemini-assisted probes" and r["answer"]["abstain"]
    assert len(r["provider_events"])==2

def test_real_adaptive_report_visible():
    from src.demo_page import render_adaptive_audit
    rendered=render_adaptive_audit()
    assert "Adaptive graph retrieval evaluation" in rendered
    assert "19/60 (31.7%)" in rendered and "12/60 (20.0%)" in rendered
    assert "No Gemini calls" in rendered

def test_generation_case_record_marks_unanswerable_and_quotes():
    from benchmarks.document_generation import case_record
    r={"id":"2hop__1_2","question":"Who owns Beta?","answerable":False,"answer":"Alpha","answer_aliases":[],
       "paragraphs":[{"idx":2,"is_supporting":False}]}
    result={"answer":{"abstain":False,"claims":[{"text":"Alpha owns Beta.","quotes":[{"id":"p","text":"Alpha owns Beta."}]}]},
            "evidence":[{"id":"p","page":1,"text":"Alpha owns Beta."}],"status":"answered"}
    record=case_record(r,result,{1:2},.1)
    assert record["answered"] and not record["reference_answerable"]
    assert record["research"]["claims"][0]["citations"][0]["id"]=="p"
