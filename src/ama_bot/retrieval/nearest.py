"""Top-k cosine similarity.

Vectors are stored and queried L2-normalized, so dot product equals cosine.
exclude holds row indices to skip (already-seen chunks).
"""

import numpy as np


def unit_vector(values: list[float] | np.ndarray) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    if vector.ndim != 1:
        raise ValueError("a vector must be one-dimensional")
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("a vector must not be zero")
    return vector / norm


def nearest(matrix: np.ndarray, query: np.ndarray, k: int, exclude: set[int] | None = None) -> list[int]:
    if k < 1:
        raise ValueError("k must be at least 1")
    if matrix.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if matrix.shape[0] == 0:
        return []
    if query.ndim != 1 or query.shape[0] != matrix.shape[1]:
        raise ValueError("query width must match the matrix")
    skipped = exclude or set()
    scores = matrix @ query
    order = np.argsort(-scores, kind="stable")
    chosen: list[int] = []
    for index in order.tolist():
        if index in skipped:
            continue
        chosen.append(int(index))
        if len(chosen) == k:
            break
    return chosen
