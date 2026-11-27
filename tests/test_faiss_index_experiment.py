import json
import numpy as np
import pytest

from src.faiss_index_experiment import (
    normalize, ordered_numpy, search_scope, manifest_hash,
    persist, load, E5,
)


def test_normalize_unit_vectors():
    array = normalize([[3, 4], [0, 2]])
    assert array.dtype == np.float32
    assert np.allclose(np.linalg.norm(array, axis=1), 1.0)
    with pytest.raises(ValueError):
        normalize([[0, 0]])


def test_numpy_ranking():
    matrix = normalize([[1, 0], [0, 1], [0.6, 0.8]])
    assert ordered_numpy(matrix, normalize([[1, 0]])[0], 2) == [0, 2]


def test_manifest_hash_sensitive():
    assert manifest_hash([{'id': 1}]) != manifest_hash([{'id': 2}])


def test_acl_denies_without_scope():
    with pytest.raises(ValueError, match='ACL'):
        search_scope(normalize([[1, 0]]), normalize([[1, 0]])[0], None, 1)


def test_faiss_scoped_search_excludes_forbidden():
    pytest.importorskip('faiss')
    matrix = normalize([[1, 0], [0.8, 0.6], [0, 1]])
    query = normalize([[1, 0]])[0]
    assert search_scope(matrix, query, [1, 2], 10) == [1, 2]
    assert search_scope(matrix, query, [], 10) == []


def test_faiss_persistence_and_stale_manifest(tmp_path):
    pytest.importorskip('faiss')
    matrix = normalize([[1, 0], [0, 1]])
    records = [{'row': 0, 'chunk_id': 'a'}, {'row': 1, 'chunk_id': 'b'}]
    persist(tmp_path, matrix, records)
    idx, reloaded = load(tmp_path, records)
    assert idx.ntotal == 2
    assert np.allclose(reloaded, matrix)
    with pytest.raises(ValueError, match='Corpus/ACL'):
        load(tmp_path, records[::-1])
    meta = json.loads((tmp_path / 'manifest.json').read_text())
    assert meta['model'] == E5.model_id
