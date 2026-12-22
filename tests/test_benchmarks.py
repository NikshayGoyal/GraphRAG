from unittest.mock import Mock

import pytest

from benchmarks.generation import evaluate, score
from benchmarks.hotpot import rank_sentences, split

ITEM = {"question": "Who owns Boreal?", "answer": "Aster",
        "context": [["Boreal", ["Aster owns Boreal."]], ["Aster", ["Aster makes batteries."]]],
        "supporting_facts": [["Boreal", 0]]}


def test_rank_and_generation():
    pairs = list(rank_sentences(ITEM))
    assert len(pairs) == 2
    client = Mock()
    for _, sentences in pairs:
        assert sentences[0][:2] == ("Boreal", 0)
        client.complete.return_value = dict(answer="The Aster", abstain=False, citation_ids=["0"])
        result = evaluate(client, ITEM, sentences)
        assert result["em"] == result["citation_recall"] == result["citation_precision"] == 1
        client.complete.return_value["citation_ids"] = ["99"]
        assert evaluate(client, ITEM, sentences)["status"] == "error"


def test_answer_scoring():
    assert score("yes indeed", "yes") == (0, 0)
    assert score("Woody Allen", 'Heywood "Woody" Allen') == (0, 0.8)


def test_dataset_mismatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/hotpot_dev.json").write_text("[]")
    with pytest.raises(ValueError, match="Unexpected HotpotQA"):
        split(44)


@pytest.mark.parametrize("seed,ks", [(42, [2, 3, 5]), (43, [2, 3, 5]), (44, [5])])
def test_paragraph_runs(seed, ks):
    from benchmarks.hotpot import paragraph_metrics

    rows = list(paragraph_metrics([ITEM], seed))
    assert [(mode, k) for mode, k, *_ in rows] == [
        (mode, k) for k in ks for mode in ("TF-IDF baseline", "Graph + text")
    ]
    assert all(recall == complete == 1 for _, _, recall, complete, _ in rows)
