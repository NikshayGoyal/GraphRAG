"""Offline pacing, request budgets, and checkpoint compatibility."""
import json
import pytest
from benchmarks import document_diagnostics as d
from test_generation_diagnostics import Stub

class FakeClock:
    def __init__(self):self.now=0.;self.sleeps=[]
    def clock(self):return self.now
    def sleep(self,n):self.sleeps.append(n);self.now+=n

def test_shared_cooldown_across_two_clients_even_with_multiple_calls():
    clock=FakeClock();pacer=d.RequestPacer(7,clock.clock,clock.sleep)
    class Client:
        def complete(self,prompt):
            clock.now+=2
            return {"abstain":True}
    first=d.PacedClient(Client(),pacer);second=d.PacedClient(Client(),pacer)
    first.complete("one");first.complete("two");second.complete("three")
    assert clock.sleeps==[7,7]
    assert first.wait_seconds==7 and second.wait_seconds==7

def test_paced_resume_preserves_unpaced_checkpoint(tmp_path,monkeypatch):
    from src.extraction import ProviderError
    suite=d.load_suite();out=tmp_path/"run";n=0
    def factory(*args,**kw):
        nonlocal n
        n+=1;c=Stub()
        if n==3:c.responses=[ProviderError("quota","not retained")]
        return c
    with pytest.raises(SystemExit,match="quota"):
        d.generate(suite,"diagnostic",out,"mock","unused",client_factory=factory)
    before=(out/"attempts.jsonl").read_bytes()
    clock=FakeClock();original=d.RequestPacer
    monkeypatch.setattr(d,"RequestPacer",lambda interval:original(interval,clock.clock,clock.sleep))
    d.generate(suite,"diagnostic",out,"mock","unused",resume=True,client_factory=factory,min_request_interval=7)
    assert (out/"attempts.jsonl").read_bytes().startswith(before)
    assert len(clock.sleeps)==9
    records=[json.loads(l) for l in (out/"cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records)==12 and len([r for r in records if r.get("min_request_interval_seconds")==7])==10
    d.score(out,suite)
    scores=json.loads((out/"scores.json").read_text(encoding="utf-8"))
    assert scores["pacing_intervals_seconds"]==[0.,7.]

@pytest.mark.parametrize("value",[-1,float("inf"),float("nan"),121])
def test_invalid_interval(value):
    with pytest.raises(ValueError):d.RequestPacer(value)
