"""Red/green tests for release candidate review. All providers are stubs."""
import pytest
from src.document_api import build
from src.chunking import parse_document
from src.document_graph import trace_plan
from src.search import run_search
from src.chain_answers import parse_candidate
from src.document_answers import verified_answer


def make_index(text):
    return build([parse_document("notes.txt", text.encode())], None)


def test_abstention_is_not_counted_as_answer():
    class Client:
        events = []
        def complete(self, prompt):
            return {"abstain": True, "claims": []}
    out = run_search("Who owns Cedar Plant?", make_index("Beta owns Cedar Plant."),
                     "TF-IDF baseline", client=Client())
    assert out["answer"]["abstain"] and out["status"] == "abstained"


@pytest.mark.parametrize("statement", [
    "word " * 184 + "If Alpha owns Cedar Plant. " + "word " * 50,
    "word " * 215 + "End. Alpha owns Cedar Plant only in a simulation.",
])
def test_clipped_sentence_does_not_create_a_fact(statement):
    assert trace_plan("Who owns Cedar Plant?", make_index(statement))["status"] != "supported"


@pytest.mark.parametrize("fact, denial, question", [
    ("Alex Reed founded Norco.", "Alex Reed did not found Norco.", "Who founded Norco?"),
    ("Norco manufactures solar panels.", "Norco does not manufacture solar panels.", "What does Norco produce?"),
    ("Cedar Plant draws water from Echo Reservoir.", "Cedar Plant does not draw water from Echo Reservoir.",
     "Which reservoir supports Cedar Plant?"),
    ("Cedar Plant is supplied by Norco.", "Cedar Plant is not supplied by Norco.", "Who supplies Cedar Plant?"),
])
def test_direct_contradictions(fact, denial, question):
    assert trace_plan(question, make_index(fact))["status"] == "supported"
    assert trace_plan(question, make_index(fact+" "+denial))["status"] == "insufficient"


def candidate(target, claim, quote):
    return {"abstain": False, "target": target, "final_claim_ids":["C1"],
            "claims":[{"id":"C1","text":claim,"dependencies":[], "quotes":[{"id":"p","text":quote}]}]}


@pytest.mark.parametrize("target,claim,quote", [
    ("5%", "Profit changed by 5%.", "Profit changed by -5%."),
    ("-5%", "Profit changed by 5%.", "Profit changed by 5%."),
    ("5%", "Output is 5 units.", "Output is 5 units."),
    ("5", "Output is 5.3 units.", "Output is 5.3 units."),
])
def test_numeric_target_and_evidence(target,claim,quote):
    assert parse_candidate(candidate(target,claim,quote), {"p":quote}, "How much?") is None


def test_standard_answer_sign_loss():
    quote = "Profit changed by -5%."
    class Client:
        def complete(self,prompt):
            if "Check each claim" in prompt:
                return {"supported":["C1"],"answers_question":True}
            return candidate("5%","Profit changed by 5%.",quote)
    assert verified_answer("Change?",[{"id":"p","text":quote}],Client())["abstain"]


def test_bridge_must_occur_in_one_quote():
    parts = {"a":"The builder was Cedar", "b":"Plant managers arrived.",
             "c":"Cedar Plant is located in Delta Region."}
    value = candidate("Delta Region","They built Cedar Plant",parts["a"])
    value["claims"][0]["quotes"][0]["id"] = "a"
    value["claims"][0]["quotes"].append({"id":"b","text":parts["b"]})
    value["claims"].append({"id":"C2","text":parts["c"],"quotes":[{"id":"c","text":parts["c"]}],
                             "dependencies":[{"id":"C1","bridge":"Cedar Plant"}]})
    value["final_claim_ids"] = ["C2"]
    assert parse_candidate(value, parts, "Where?") is None


def test_web_claim_does_not_invert_loss():
    from src.web_research import valid_claims
    quote = "Yearly margins changed by -5% in the latest report."
    result = {"abstain":False, "claims":[{"text":quote.replace("-5%", "5%"),
              "citations":[{"id":"a","quote":quote}]}]}
    assert not valid_claims(result,[{"id":"a","text":quote}])


def test_positive_numeric_controls():
    from src.chain_answers import numbers
    for target in ["-5%", "0.65", "2026-12-21", "5,000"]:
        quote = "The reported value was "+target+"."
        assert parse_candidate(candidate(target,quote,quote), {"p":quote}, "Value?")
    assert numbers("change: \u22125%") == numbers("change: -5%")


def test_intact_sentence_straddles_chunk_boundary():
    text = "word " * 217 + "End. Alpha owns Cedar Plant."
    plan = trace_plan("Who owns Cedar Plant?",make_index(text))
    assert plan["answer"] == "Alpha"
    assert plan["steps"][0]["quote"] == "Alpha owns Cedar Plant."


def test_reuse_workspace_tfidf(monkeypatch):
    from src import adaptive_retrieval as a, iterative_retrieval as it
    from src.search import lexical_scores
    fits = []
    original = a.lexical_index
    def spy(texts):
        fits.append(texts)
        return original(texts)
    def no_model(_):
        raise FileNotFoundError()
    monkeypatch.setattr(a,"lexical_index",spy)
    idx = make_index("Aster Holdings owns Boreal Components.")
    for question in ["Who owns Boreal Components?", "Which plant does Aster Holdings operate?"]:
        data = a.features(question,idx,no_model)
        assert data["sem"] is None
        assert data["lex"][0] == pytest.approx(lexical_scores(question, fits[0]))
        it.rank(data,question)
    assert len(fits)==1
    blank = a.features("Where?", make_index("and or the"), no_model)
    assert not blank["lex"].any()
