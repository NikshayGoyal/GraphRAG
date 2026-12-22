"""Check water questions independently of the optional neural encoder."""
import pytest
from src.document_api import build, parse_inputs
from src.document_graph import trace_plan
from src.chunking import parse_document


@pytest.mark.parametrize("question,expected", [
    ("What does Boreal Components manufacture?", "battery packs"),
    ("Where is Cedar Plant located?", "Delta Region"),
    ("Which plant is operated by the company owned by Aster Holdings?", "Cedar Plant"),
    ("Which water source does Cedar Plant rely on?", "Echo Reservoir"),
    ("Which company owns Titan Industries?", None),
    ("Does Aster Holdings operate Cedar Plant directly?", None),
    ("What was the revenue of Aster Holdings in 2025?", None),
])
def test_sample_reader(question, expected):
    path = trace_plan(question, build(parse_inputs({"sample":True}), None))
    assert (path["status"] == "supported") == (expected is not None)
    assert path.get("answer") == expected


@pytest.mark.parametrize("text,expected", [
    ("Orchid Plant draws water from Pine Reservoir.", "Pine Reservoir"),
    ("Orchid Plant relies on Coal Depot.", None),
    ("Orchid Plant does not depend on water from Pine Reservoir.", None),
    ("Orchid Plant draws water from Pine Reservoir. Orchid Plant draws water from Lake Reservoir.", None),
])
def test_reservoir_requires_unique_water_edge(text, expected):
    index = build([parse_document("report.txt", text.encode())], None)
    path = trace_plan("What reservoir does Orchid Plant rely on?", index)
    assert path.get("answer") == expected
    if expected:
        assert path["steps"][0]["predicate"] == "depends_on_water_from"
        assert path["steps"][0]["quote"] in text
