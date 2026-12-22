from copy import deepcopy
import json
import math

import numpy as np
import pytest

from benchmarks import validation as v


def test_bm25_and_rrf():
    values = v.bm25("spring", ["spring spring", "lake shore"])
    assert values[0] == pytest.approx(math.log(2)*2.2*2/(1.2+2))
    assert values[1] == 0
    np.testing.assert_array_equal(v.bm25("spring", ["and", "in"]), np.zeros(2))
    fused = v.fusion(values, [0,1], [{"id":"a"},{"id":"b"}])
    assert fused[0] == pytest.approx(1/61 + 1/62)
    assert fused[1] == pytest.approx(1/61)


def test_replay():
    assert v.replay(v.ROOT) == v.read(v.ROOT/"summary.json")


def test_strict_replay_errors():
    row = json.loads((v.ROOT/"cases.jsonl").read_text().splitlines()[0])
    v.validate(row)
    for picks in [[-1],[True],[0,0],[0,1,2,3,4,5],[len(row["chunks"])]]:
        bad = deepcopy(row)
        bad["ranks"]["iterative"] = picks
        with pytest.raises(ValueError):
            v.validate(bad)
    row["chunks"][row["ranks"]["iterative"][0]][1] = v.LIMIT+1
    with pytest.raises(ValueError):
        v.validate(row)


def test_stress_ledger():
    from benchmarks.pool_stress import FILE, score
    result = score(v.read(FILE))
    assert result == {"repeated":0, "before_after_gains_losses":{
        "bm25":[19,18,2,3], "dense":[20,20,0,0], "rrf":[19,17,1,3],
        "feedback":[20,18,0,2], "no_links":[20,17,2,5],
        "lexical_graph":[37,39,3,1], "iterative":[40,38,1,3]}}


def test_published_two_hop_counts_independently():
    ledger = (v.ROOT / "cases.jsonl").read_text().splitlines()
    pairs = []
    for record in map(json.loads,ledger):
        if len(record["gold"]) != 2:
            continue
        def all_found(method):
            hits = {record["chunks"][i][0] for i in record["ranks"][method][:5]}
            return all(idx in hits for idx in record["gold"])
        pairs.append((all_found("iterative"), all_found("no_links")))
    assert [pairs.count(pair) for pair in [(True,True),(True,False),(False,True),(False,False)]] == [39,46,4,31]
