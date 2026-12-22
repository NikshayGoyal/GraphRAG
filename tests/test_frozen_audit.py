import json
import shutil
import pytest
from benchmarks import link_audit as audit, document_diagnostics as diag
from src.demo_page import render_benchmarks


@pytest.mark.parametrize("name,manifest", [("links","links-plan.json"), ("transfer","transfer-plan.json")])
def test_replay_results(name,manifest):
    path = audit.ROOT / name
    assert audit.replay(path,audit.ROOT/manifest) == audit.read(path/"summary.json")


@pytest.mark.parametrize("issue", ["duplicate","budget","mode","gold","overlap"])
def test_inconsistent_ledger(issue):
    path = audit.ROOT/"transfer"
    plan = audit.read(audit.ROOT/"transfer-plan.json")
    rows = [json.loads(l) for l in (path/"pairs.jsonl").read_text().splitlines()]
    if issue == "duplicate":
        rows[-1] = rows[0]
    if issue == "budget":
        rows[0]["choices"]["iterative"][0][1] = 12001
    if issue == "mode":
        del rows[0]["choices"]["tfidf"]
    if issue == "gold":
        rows[0]["gold"] = [2,2]
    if issue == "overlap":
        rows[0]["shared_support"] = True
    with pytest.raises(ValueError):
        audit.summarize(plan,rows)


@pytest.mark.parametrize("folder", ["document-generation-diagnostics-reviewed",
                                   "document-generation-span-paired-reviewed"])
def test_preserved_scores_and_reject_status_drift(tmp_path,folder):
    out = tmp_path/"review"
    shutil.copytree(audit.ROOT/folder,out)
    expected = audit.read(out/"scores.json")
    diag.score(out,diag.load_suite())
    actual = audit.read(out/"scores.json")
    # Older diagnoses predate the additive pacing fields. Verify every frozen field.
    assert set(actual) - set(expected) <= {"pacing_intervals_seconds", "latency_note"}
    assert {key: actual[key] for key in expected} == expected
    records = (out/"cases.jsonl").read_text(encoding="utf8").splitlines()
    r = json.loads(records[0])
    r["answered"] = not r["answered"]
    records[0] = json.dumps(r)
    (out/"cases.jsonl").write_text("\n".join(records),encoding="utf8")
    with pytest.raises(ValueError,match="Inconsistent"):
        diag.score(out,diag.load_suite())


def test_benchmark_panel():
    page = render_benchmarks()
    assert "Do passage links help?" in page and "61/120" in page and "45/60" in page
