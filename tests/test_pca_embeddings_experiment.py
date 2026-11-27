import numpy as np
import pytest

from src.pca_embeddings_experiment import (
    fit_pca, unit_norm, synthetic_vectors, evaluate_rankings, run
)


def test_unit_norm_and_nonzero_guard():
    vectors = unit_norm(np.array([[3., 4.], [5., 12.]]))
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    with pytest.raises(ValueError):
        unit_norm(np.array([[0., 0.]]))


def test_pca_dimensions_and_orthogonal_components():
    rng = np.random.default_rng(42)
    train = rng.normal(size=(60, 8))
    pca = fit_pca(train)
    result = pca.transform(train, 3)
    assert result.shape == (60, 3)
    assert np.allclose(pca.components @ pca.components.T, np.eye(8), atol=1e-9)
    assert np.isclose(pca.explained_variance_ratio.sum(), 1.0)
    assert np.all(np.diff(pca.explained_variance_ratio) <= 1e-12)


def test_train_and_eval_sets_separated_and_reproducible():
    train, docs, queries, ids = synthetic_vectors(42)
    train2, docs2, queries2, ids2 = synthetic_vectors(42)
    assert train.shape == (850, 384)
    assert docs.shape == (260, 384)
    assert queries.shape == (120, 384)
    assert np.array_equal(ids, ids2)
    assert np.array_equal(train, train2)
    assert np.array_equal(docs, docs2)
    assert np.array_equal(queries, queries2)
    assert not np.array_equal(train[:260], docs)


def test_evaluation_correct_ranks():
    docs = np.eye(3)
    queries = np.array([[1., 0., 0.], [0., 0., 1.]])
    result = evaluate_rankings(docs, queries, np.array([0, 2]))
    assert result['Hit@1'] == 1.0
    assert result['Hit@5'] == 1.0
    assert result['MRR@10'] == 1.0


def test_all_dimensions_and_csv(tmp_path):
    rows = run(tmp_path / 'pca_results.csv')
    assert len(rows) == 7
    assert [r['dims'] for r in rows] == [384,384,256,192,128,64,32]
    assert rows[0]['vector_storage_kib'] > rows[-1]['vector_storage_kib']
    assert (tmp_path / 'pca_results.csv').exists()
