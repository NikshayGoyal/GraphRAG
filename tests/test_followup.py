import json
import pytest
from benchmarks import blind_review as review, deep_score


def test_reviewers():
    decoded = []
    for reader in "AB":
        cases = review.order(reader)
        example = {"reader": reader, "rows":[dict(key=review.token(reader,c),
                    grade="uncertain",note="fixture") for c in cases]}
        decoded.append(review.decode(reader,example))
        example["rows"][-1] = example["rows"][0]
        with pytest.raises(ValueError):
            review.decode(reader,example)
        page = review.render(reader)
        assert page.count("<section ") == 24
        assert not any(c["case_id"] in page or c["mode"] in page for c in cases)
    assert list(decoded[0]) != list(decoded[1])
    assert review.compare(*decoded)["agreement_count"] == 24
    decoded[0][next(iter(decoded[0]))]["grade"]="changed"
    assert review.compare(*decoded)["agreement_count"] == 23


def test_deep_replay():
    folder = review.ROOT/"results/deep"
    assert deep_score.score(folder)==json.loads((folder/"summary.json").read_text())
