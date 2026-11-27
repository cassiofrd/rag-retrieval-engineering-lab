from types import SimpleNamespace
import pytest
from src.top_k_experiment import coverage_at_pool, rerank_pool


def test_pool_ceiling():
    assert coverage_at_pool([0,1],[{1},{2}]) == 0
    assert coverage_at_pool([0,1,2],[{1},{2}]) == 1
    assert coverage_at_pool([0],[]) is None


def test_reranking_only_selected_candidates():
    chunks=[SimpleNamespace(text=str(i)) for i in range(5)]
    def predict(pairs):
        assert pairs == [('q','3'),('q','1'),('q','4')]
        return [-2,3,0]
    rank,scores,_=rerank_pool('q',chunks,[3,1,4],predict)
    assert rank == [1,4,3]
    assert set(scores)=={1,3,4}


def test_invalid_scores():
    chunks=[SimpleNamespace(text='x')]
    with pytest.raises(ValueError):
        rerank_pool('q',chunks,[0],lambda pairs:[float('nan')])
    with pytest.raises(ValueError):
        rerank_pool('q',chunks,[0],lambda pairs:[])
