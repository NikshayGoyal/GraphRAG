from src.question_anchor_guard import explicit_anchors,missing_anchors

def claim(text,quotes):
    return {"text":text,"quotes":[{"text":q} for q in quotes]}

def test_missing_nested_title_cannot_be_replaced_with_correct_date():
    q="What was the online release date of Girl with Guitar in the series whose pilot episode was The Bag or the Bat?"
    assert explicit_anchors(q)==["Girl with Guitar","The Bag or the Bat"]
    incomplete=[claim("Girl with Guitar aired on June 20.",["Girl with Guitar aired on June 20."])]
    assert missing_anchors(q,incomplete)==["The Bag or the Bat"]
    assert missing_anchors(q,incomplete+[claim("The Bag or the Bat was the pilot.",["The Bag or the Bat was the pilot."])])==[]
    assert missing_anchors(q,incomplete+[claim("The Bag or the Bat was the pilot.",["Another series premiered in 2013."])])==["The Bag or the Bat"]

def test_named_org_and_no_nesting():
    q="Which reservoir supports the plant operated by the company owned by Aster Holdings?"
    assert explicit_anchors(q)==["Aster Holdings"]
    assert not missing_anchors(q,[claim("Aster Holdings owns Boreal Components.",["Aster Holdings owns Boreal Components."])])
    assert not explicit_anchors("Tell me about Aster Holdings.")


def test_replay_completed_span_run():
    import json
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/"results/document-generation-span-paired-reviewed/cases.jsonl"
    accepted=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        record=json.loads(line)
        if record["mode"]!="Span-verified graph" or not record["answered"]:
            continue
        claims=[claim(c["text"],[q["quote"] for q in c["citations"]]) for c in record["research"]["claims"]]
        accepted.append((record["reference_answerable"],missing_anchors(record["question"],claims)))
    assert accepted.count((True,[]))==3
    assert accepted.count((False,["The Bag or the Bat"]))==1
    assert len(accepted)==4


def test_application_guard_preserves_evidence(monkeypatch):
    from src import document_retrieval as dr, span_answers, document_answers
    q="What was the online release date of Girl with Guitar in the series whose pilot episode was The Bag or the Bat?"
    evidence=[{"id":"p1","text":"Girl with Guitar aired on June 20."}]
    monkeypatch.setattr(dr,"trace_plan",lambda *args: {"status":"unsupported"})
    monkeypatch.setattr(dr,"adaptive_fuse",lambda *args,**kwargs: {"evidence":evidence,"reasoning":{"status":"unsupported"},"edges":[]})
    monkeypatch.setattr(document_answers,"plan_queries",lambda *args: None)
    monkeypatch.setattr(span_answers,"verified_span_answer",lambda *args: {
        "abstain":False,"claims":[claim(evidence[0]["text"],[evidence[0]["text"]])],
        "verification_version":"test"
    })
    run=dr.document_search(q,{"index_id":"test"},"Span-verified graph",client=object())
    assert run["status"]=="abstained" and run["answer"]["abstain"]
    assert run["verification_diagnostics"]["code"]=="explicit_anchor_missing"
    assert run["evidence"]==evidence
