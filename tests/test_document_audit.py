from benchmarks.document_audit import source, grade, summarize, normalize

def row(answerable=True):
    return {"id":"2hop__1_2","question":"Who owns Beta?","answerable":answerable,"answer":"Alpha",
            "answer_aliases":["Alpha Group"],"question_decomposition":[{"answer":"DO NOT LEAK"}],
            "paragraphs":[{"idx":17,"title":"First","paragraph_text":"Alpha Group owns Beta.","is_supporting":True},
                          {"idx":29,"title":"Second","paragraph_text":"Beta operates Cedar.","is_supporting":True}]}

def test_audit_source_omits_labels_and_preserves_paragraph_mapping():
    doc, mapping=source(row())
    assert mapping=={1:17,2:29}
    assert doc["pages"][0]["text"]=="First\n\nAlpha Group owns Beta."
    assert "DO NOT LEAK" not in str(doc) and "is_supporting" not in str(doc)
    assert normalize("The Alpha Group.")=="alpha group"

def test_audit_grade_tracks_insufficient_support_and_no_answer():
    evidence=[{"id":"p","page":1,"text":"Alpha Group owns Beta."}]
    result={"evidence":evidence,"reasoning":{"status":"supported","answer":"Alpha Group","steps":[{"chunk_id":"p","quote":"Alpha Group owns Beta."}]}}
    graded=grade(row(),{1:17,2:29},result)
    assert graded["recall5"]==.5 and graded["complete5"]==0
    assert graded["exact_match"]==1 and graded["match_with_all_gold_cited"]==0
    no_answer=grade(row(False),{1:17,2:29},{"evidence":evidence})
    assert no_answer["answer"] is None and no_answer["exact_match"] is None
    no_output=grade(row(),{1:17,2:29},{"evidence":evidence})
    report=summarize([{**no_output,"answerable":True,"first_ms":5,"repeat_ms":2},
                      {**no_answer,"answerable":False,"first_ms":5,"repeat_ms":2}])
    assert report["conditional_exact_match"] is None
    assert report["exact_match_rate"]==0 and report["answered_unanswerable"]==0

def test_benchmark_page_reads_recorded_document_results(tmp_path,monkeypatch):
    import json
    from src import demo_page
    from pathlib import Path
    (tmp_path/"src").mkdir(); (tmp_path/"results").mkdir()
    monkeypatch.setattr(demo_page,"ROOT",tmp_path/"src")
    mode={"answerable":60,"unanswerable":60,"recall@5":.8,"complete@5":.5,
          "complete_count":30,"matched_answerable":0,"answered_answerable":0,
          "answered_unanswerable":0,"median_first_search_ms":400,"median_repeat_search_ms":25}
    report={"manifest":{"excluded_pair_count":516},"modes":{
        "TF-IDF baseline":mode,"Graph + text":mode,"Semantic + graph":mode}}
    (tmp_path/"results"/"document-audit.json").write_text(json.dumps(report),encoding="utf-8")
    html=demo_page.render_document_audit()
    assert "Document retrieval and answer coverage" in html
    assert "30/60 (50.0%)" in html and "0/60" in html
    assert "not proof of zero hallucinations" in html
