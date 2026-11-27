import numpy as np
import pytest
from src.matryoshka_experiment import (
    DIMS, normalize_rows, truncate_and_normalize, rank_filtered,
)


def test_dimensions_supported():
    assert DIMS == (1024, 512, 256, 128, 64, 32)


def test_truncate_then_normalize():
    vectors = np.array([[3., 4., 8.], [6., 8., 1.]])
    result = truncate_and_normalize(vectors, 2)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), [1., 1.])
    np.testing.assert_allclose(result[0], [.6, .8])


def test_not_same_as_truncating_normalized_vector():
    vectors = np.array([[3., 4., 12.]])
    full_normalized = normalize_rows(vectors)
    cut = full_normalized[:, :2]
    assert np.linalg.norm(cut[0]) < 1.0
    np.testing.assert_allclose(np.linalg.norm(truncate_and_normalize(vectors, 2)[0]), 1.)


def test_reject_zero_and_invalid_dimension():
    with pytest.raises(ValueError):
        normalize_rows([[0., 0.]])
    with pytest.raises(ValueError):
        truncate_and_normalize([[1., 2.]], 3)


def test_ranking_only_eligible_candidates():
    docs = normalize_rows([[1., 0.], [0., 1.], [1., 1.]])
    ranking, scores = rank_filtered(docs, np.array([1., 0.]), [2, 1])
    assert ranking == [0, 1]
    assert len(scores) == 2
