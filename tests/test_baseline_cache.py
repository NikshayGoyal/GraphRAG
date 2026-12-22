from unittest.mock import patch

from src import adaptive_retrieval as a, search


def test_reuse_requires_identical_order():
    texts = ["hot spring", "cold water", "a spring garden"]
    index = {"chunks": [{"text":t} for t in texts], "_adaptive_tfidf": a.lexical_index(texts),
             "_adaptive_texts": tuple(texts)}
    expected = search.lexical_scores("spring", texts)
    with patch.object(search,"lexical_index",side_effect=AssertionError):
        assert search._chunk_scores("spring", index) == expected
    index["chunks"].reverse()
    assert search._chunk_scores("spring", index) == expected[::-1]
    index["chunks"][1]["text"] = "spring"
    assert search._chunk_scores("spring", index)[1] > 0


def test_empty_vocabulary_cache():
    texts = ["the", "in"]
    index = {"chunks":[{"text":t} for t in texts], "_adaptive_tfidf":a.lexical_index(texts),
             "_adaptive_texts":tuple(texts)}
    assert search._chunk_scores("water", index) == [0.0, 0.0]
