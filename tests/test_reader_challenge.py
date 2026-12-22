import pytest
from benchmarks.reader_cases import evaluate, FACT, ASK
from src.chunking import parse_document
from src.document_api import build
from src.document_graph import trace_plan


def test_challenge():
    counts, failures = evaluate()
    assert counts == {"answerable":5,"withhold":15}
    assert failures == []


@pytest.mark.parametrize("negative", [
    "Cedar Plant ISN'T operated by Boreal Components.",
    "Boreal Components doesn\u2019t operate Cedar Plant.",
    "Boreal Components never operates Cedar Plant.",
])
def test_denial_before_positive(negative):
    idx = build([parse_document("memo.txt", (negative + " " + FACT).encode())], None)
    assert trace_plan(ASK, idx)["status"] == "insufficient"
    assert idx["chunks"][0]["text"].startswith(negative)
