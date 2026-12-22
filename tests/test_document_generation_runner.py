"""Local safety regressions for the evaluation runner; no live requests."""
import json

import pytest

from benchmarks import document_generation as runner
from src.extraction import ProviderError
from src.gemini_client import GeminiClient

KEY="test.key_token-123456789"
MODEL="test-model"

@pytest.mark.parametrize("code",["authentication","quota","model_unavailable","network","bad_request"])
def test_fatal_provider_error_blocks_followup(monkeypatch,code):
    calls=[]
    def complete(*args,**kwargs):
        calls.append(1)
        raise ProviderError(code,KEY)
    monkeypatch.setattr(GeminiClient,"complete",complete)
    client=runner.CountingClient(KEY,model=MODEL)
    for _ in range(3):
        with pytest.raises(ProviderError) as error:
            client.complete("test")
        assert error.value.code==code
    assert len(calls)==1 and client.attempted_calls==1
    assert client.failure_codes==[code]


def test_key_trims_same_as_browser(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY",raising=False)
    monkeypatch.setattr(runner.getpass,"getpass",lambda _: "  "+KEY+"  ")
    assert runner.provider_key()==KEY


def test_probe_one_call_and_safe_error(monkeypatch,capsys):
    calls=[]
    def complete(*args,**kwargs):
        calls.append(1)
        raise ProviderError("quota",KEY)
    monkeypatch.setattr(GeminiClient,"complete",complete)
    with pytest.raises(SystemExit) as error:
        runner.probe(MODEL,KEY)
    assert error.value.code==1 and len(calls)==1
    output=capsys.readouterr().out
    assert "quota" in output and KEY not in output


def test_probe_success(monkeypatch,capsys):
    calls=[]
    def complete(*args,**kwargs):
        calls.append(1)
        return {"ok":True}
    monkeypatch.setattr(GeminiClient,"complete",complete)
    runner.probe(MODEL,KEY)
    assert len(calls)==1 and "Provider check: OK" in capsys.readouterr().out


@pytest.mark.parametrize("code,expected", [("quota",1),("invalid_response",2)])
def test_pilot_stops_and_records_partial_failure(tmp_path,monkeypatch,code,expected):
    selected=[{"id":f"2hop__{i}_2","question":"test question","answerable":False,"answer":"Alpha",
               "answer_aliases":[],"paragraphs":[]} for i in range(4)]
    monkeypatch.setattr(runner,"cases",lambda *args:selected)
    monkeypatch.setattr(runner,"source",lambda _: (None,{}))
    monkeypatch.setattr(runner,"build",lambda *args:{})
    calls=[]
    def complete(*args,**kwargs):
        calls.append(1)
        raise ProviderError(code,KEY)
    monkeypatch.setattr(GeminiClient,"complete",complete)
    def search(*args,client,**kwargs):
        try: client.complete("test")
        except ProviderError as error:
            return {"status":"error","error_code":error.code,"evidence":[]}
        pytest.fail("expected failure")
    monkeypatch.setattr(runner,"document_search",search)
    out=tmp_path/"pilot"
    with pytest.raises(SystemExit,match="Pilot stopped"):
        runner.generate([],{"pair_ids":[]},out,MODEL,KEY)
    assert len(calls)==expected
    run=json.loads((out/"run.json").read_text(encoding="utf-8"))
    records=[json.loads(line) for line in (out/"cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not run["complete"] and run["completed_contexts"]==expected and len(records)==expected
    assert records[0]["error_code"]==code and records[0]["provider_error_codes"]==[code]
    assert KEY not in json.dumps(records)
    with pytest.raises(ValueError,match="Incomplete"):
        runner.score(out)


def test_legacy_all_error_run_cannot_be_scored(tmp_path):
    (tmp_path/"run.json").write_text(json.dumps({"complete":True,"case_ids":["a"]}),encoding="utf-8")
    (tmp_path/"cases.jsonl").write_text(json.dumps({"case_id":"a","status":"error"})+"\n",encoding="utf-8")
    with pytest.raises(ValueError,match="Every case failed"):
        runner.score(tmp_path)


def test_resume_legacy_partial_preserves_seven_cases_and_failure(tmp_path,monkeypatch):
    selected=[{"id":f"2hop__{i}_2","question":f"question {i}","answerable":False,
               "answer":"Alpha","answer_aliases":[],"paragraphs":[]} for i in range(12)]
    plan={"pair_ids":[]}
    monkeypatch.setattr(runner,"cases",lambda *args:selected)
    monkeypatch.setattr(runner,"source",lambda _: (None,{}))
    monkeypatch.setattr(runner,"build",lambda *args:{})
    calls=[]
    fail_at={8}
    def complete(*args,**kwargs):
        calls.append(1)
        if len(calls) in fail_at:
            raise ProviderError("provider_unavailable",KEY)
        return {"abstain":True}
    monkeypatch.setattr(GeminiClient,"complete",complete)
    def search(*args,client,**kwargs):
        try:
            client.complete("test")
        except ProviderError as error:
            return {"status":"error","error_code":error.code,"evidence":[]}
        return {"status":"abstained","answer":{"abstain":True},"evidence":[]}
    monkeypatch.setattr(runner,"document_search",search)
    out=tmp_path/"legacy"
    with pytest.raises(SystemExit,match="Pilot stopped"):
        runner.generate([],plan,out,MODEL,KEY)
    # Match the format of the user's already-stopped runner.
    (out/"attempts.jsonl").unlink()
    previous=json.loads((out/"run.json").read_text(encoding="utf-8"))
    for field in ("resume_count","carried_cases","max_new_calls","total_attempted_calls"):
        previous.pop(field)
    (out/"run.json").write_text(json.dumps(previous),encoding="utf-8")
    original=(out/"cases.jsonl").read_bytes()
    original_rows=[json.loads(x) for x in original.splitlines()]
    assert len(calls)==8 and len(original_rows)==8
    resumed=tmp_path/"resumed"
    runner.generate([],plan,resumed,MODEL,KEY,resume_from=out)
    final=[json.loads(x) for x in (resumed/"cases.jsonl").read_text(encoding="utf-8").splitlines()]
    history=[json.loads(x) for x in (resumed/"attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    prov=json.loads((resumed/"run.json").read_text(encoding="utf-8"))
    assert len(calls)==13 and len(final)==12 and len(history)==13
    assert original_rows[:7]==final[:7] and original_rows==history[:8]
    assert final[7:]==history[8:]
    assert (out/"cases.jsonl").read_bytes()==original
    assert prov["complete"] and prov["carried_cases"]==7 and prov["max_new_calls"]==15
    assert prov["total_attempted_calls"]==13 and prov["historical_provider_failure_attempts"]==1
    assert (resumed/"answer_review.csv").exists()
    with pytest.raises(ValueError):
        runner.load_resume(out,plan,"other-model",selected)
    with pytest.raises(ValueError):
        runner.load_resume(resumed,plan,MODEL,selected)


def test_two_interruptions_and_bound(tmp_path,monkeypatch):
    selected=[{"id":f"2hop__{i}_2","question":f"question {i}","answerable":False,
               "answer":"Alpha","answer_aliases":[],"paragraphs":[]} for i in range(4)]
    plan={"pair_ids":[]}
    monkeypatch.setattr(runner,"cases",lambda *args:selected)
    monkeypatch.setattr(runner,"source",lambda _: (None,{}))
    monkeypatch.setattr(runner,"build",lambda *args:{})
    calls=[]
    def complete(*args,**kwargs):
        calls.append(1)
        if len(calls) in (2,3,4):
            raise ProviderError("network",KEY)
        return {"abstain":True}
    monkeypatch.setattr(GeminiClient,"complete",complete)
    def search(*args,client,**kwargs):
        try:
            client.complete("test")
        except ProviderError as error:
            return {"status":"error","error_code":error.code,"evidence":[]}
        return {"status":"abstained","answer":{"abstain":True},"evidence":[]}
    monkeypatch.setattr(runner,"document_search",search)
    first=tmp_path/"first";second=tmp_path/"second";third=tmp_path/"third"
    with pytest.raises(SystemExit):runner.generate([],plan,first,MODEL,KEY)
    with pytest.raises(SystemExit):runner.generate([],plan,second,MODEL,KEY,resume_from=first)
    with pytest.raises(SystemExit):runner.generate([],plan,third,MODEL,KEY,resume_from=second)
    assert len(calls)==4
    with pytest.raises(ValueError,match="limit reached"):
        runner.generate([],plan,tmp_path/"fourth",MODEL,KEY,resume_from=third)
    assert len(calls)==4


def test_resume_rejects_cherry_picking(tmp_path):
    selected=[{"id":"2hop__1_2","question":"q","answerable":False,"answer":"x"}]
    plan={"pair_ids":[]}
    (tmp_path/"run.json").write_text(json.dumps({"complete":False,"stop_reason":"provider_unavailable","manifest":plan,"model":MODEL,
                            "case_ids":["2hop__1_2-U"],"expected_contexts":1,"completed_contexts":1,"attempted_calls":1}),encoding="utf-8")
    record={"case_id":"2hop__1_2-U","question":"q","reference_answerable":False,"reference_answer":None,
            "attempted_calls":1,"status":"answered","answered":True,"provider_failure":True,"provider_error_codes":["provider_unavailable"]}
    (tmp_path/"cases.jsonl").write_text(json.dumps(record)+"\n",encoding="utf-8")
    with pytest.raises(ValueError,match="not a scored answer"):
        runner.load_resume(tmp_path,plan,MODEL,selected)
