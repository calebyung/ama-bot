import numpy as np
import pytest

from ama_bot.retrieval.nearest import nearest


def test_nearest_returns_k_and_skips_excluded_rows():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)
    assert nearest(matrix, query, 2) == [0, 2]
    assert nearest(matrix, query, 2, {0}) == [2, 1]


def test_nearest_returns_what_remains_when_k_is_larger():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    query = np.array([0.0, 1.0], dtype=np.float32)
    assert nearest(matrix, query, 5, {1}) == [0]


def test_empty_matrix_returns_no_rows():
    matrix = np.zeros((0, 2), dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)
    assert nearest(matrix, query, 3) == []


def test_k_below_one_raises():
    matrix = np.array([[1.0, 0.0]], dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)
    with pytest.raises(ValueError):
        nearest(matrix, query, 0)
