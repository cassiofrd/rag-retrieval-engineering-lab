import numpy as np
import pytest

from src.embedding_similarity_experiment import (
    normalize_rows, score_vectors, rank, compute_all_scores,
)


def test_cosine_dot_and_unit_l2_have_same_ranking():
    docs = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 3.0]])
    query = np.array([1.0, 0.2])
    all_scores = compute_all_scores(docs, query)
    assert np.allclose(all_scores['cosine_raw'], all_scores['normalized_dot'])
    assert rank(all_scores['normalized_dot']) == rank(all_scores['negative_l2_unit'])


def test_raw_dot_can_change_ranking_due_to_magnitude():
    docs = np.array([[1.0, 0.0], [10.0, 10.0]])
    query = np.array([1.0, 0.0])
    assert rank(score_vectors(docs, query, 'cosine_raw'))[0] == 0
    assert rank(score_vectors(docs, query, 'raw_dot'))[0] == 1


def test_raw_euclidean_can_change_ranking():
    docs = np.array([[10.0, 0.0], [1.0, 1.0]])
    query = np.array([1.0, 0.0])
    assert rank(score_vectors(docs, query, 'cosine_raw'))[0] == 0
    assert rank(score_vectors(docs, query, 'negative_l2_raw'))[0] == 1


def test_normalization_and_input_validation():
    assert np.allclose(np.linalg.norm(normalize_rows([[3.0, 4.0]]), axis=1), [1.0])
    assert np.allclose(normalize_rows([0.0, 0.0]), [0.0, 0.0])
    with pytest.raises(ValueError):
        score_vectors([[1, 2]], [1, 2, 3], 'cosine_raw')
    with pytest.raises(ValueError):
        score_vectors([[1, 2]], [1, 2], 'unknown')
