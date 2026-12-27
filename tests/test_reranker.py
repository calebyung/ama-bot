import pytest

from ama_bot.retrieval.reranker import keep_top, reranker
from ama_bot.protocols import chunk_noul


def test_keep_top_sorts_by_score_and_keeps_r():
    items = ["a", "b", "c"]
    assert keep_top(items, [0.2, 0.9, 0.9], 2) == [("b", 0.9), ("c", 0.9)]


def test_keep_top_rejects_a_length_mismatch():
    with pytest.raises(ValueError):
        keep_top(["a"], [0.1, 0.2], 1)


def test_reranker_scores_once_and_keeps_r():
    chunks = [
        {"path": "resume.txt", "seq_id": 1, "text": "one"},
        {"path": "resume.txt", "seq_id": 2, "text": "two"},
        {"path": "notes.md", "seq_id": 1, "text": "three"},
    ]
    calls = []

    def score(questions):
        calls.append(questions)
        return [0.1, 0.8, 0.4]

    ranked, probabilities = reranker(chunks, score, 2)
    assert probabilities == [0.1, 0.8, 0.4]
    assert [item["text"] for item, _score in ranked] == ["two", "three"]
    assert len(calls) == 1
    assert calls[0][1].statement == chunk_noul("resume.txt", 2)
