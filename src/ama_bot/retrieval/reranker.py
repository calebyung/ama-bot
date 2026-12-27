"""Rerank retrieved chunks with one batched Jev Noul score, then keep top R.

Each chunk becomes a NoulQuestion (“does this chunk answer the question?”).
Scores are probabilities in [0, 1], not embedding similarity.
"""

from collections.abc import Callable, Sequence
from typing import TypeVar

from ama_bot.protocols import NoulQuestion, chunk_noul

T = TypeVar("T")


def keep_top(items: Sequence[T], scores: Sequence[float], r: int) -> list[tuple[T, float]]:
    if r < 1:
        raise ValueError("r must be at least 1")
    if len(items) != len(scores):
        raise ValueError("scores must match the items")
    order = sorted(range(len(items)), key=lambda index: (-scores[index], index))
    return [(items[index], float(scores[index])) for index in order[:r]]


def reranker(
    chunks: Sequence[T],
    score: Callable[[list[NoulQuestion]], list[float]],
    r: int,
) -> tuple[list[tuple[T, float]], list[float]]:
    if r < 1:
        raise ValueError("r must be at least 1")
    if len(chunks) == 0:
        return [], []
    statements = chunk_statements(chunks)
    probabilities = score(statements)
    if len(probabilities) != len(chunks):
        raise ValueError("score returned the wrong number of probabilities")
    return keep_top(chunks, probabilities, r), [float(value) for value in probabilities]


def chunk_statements(chunks: Sequence[dict]) -> list[NoulQuestion]:
    return [
        NoulQuestion(id=f"chunk-{index}", statement=chunk_noul(chunk["path"], int(chunk["seq_id"])))
        for index, chunk in enumerate(chunks)
    ]
