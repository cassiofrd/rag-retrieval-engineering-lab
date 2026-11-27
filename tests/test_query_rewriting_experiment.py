import numpy as np
import pytest
from src.query_rewriting_experiment import rewrite_query, query_variants, rrf_fuse, rank_by_vector


def test_rewrite_keeps_numbers_and_years():
    original = 'Em 2024, a compra emergencial custa 150 reais?'
    rewritten = rewrite_query(original)
    assert '2024' in rewritten and '150' in rewritten
    assert 'pedido emergencial' in rewritten


def test_original_is_preserved_and_no_duplicate():
    assert query_variants('Qual é a regra?') == ['Qual é a regra?']
    variants = query_variants('Quanto tempo para um pedido comum?')
    assert len(variants) == 2 and variants[0] == 'Quanto tempo para um pedido comum?'


def test_rrf_is_deduplicated_and_preserves_ranked_candidates():
    fused = rrf_fuse([[0,1,2], [1,0,3]], pool_size=3)
    assert len(fused) == len(set(fused))
    assert set(fused) == {0,1,2,3}
    assert fused[0] in (0,1)


def test_vector_ranking_uses_scores():
    x = np.asarray([[1,0], [0,1], [.6,.8]], dtype=float)
    assert rank_by_vector(x, np.asarray([1,0])) == [0,2,1]
    with pytest.raises(ValueError):
        rank_by_vector(x, np.asarray([1,0,0]))


def test_glossary_does_not_change_unauthorized_scope():
    q = 'Qual o reembolso de 2024 para funcionários?'
    variants = query_variants(q)
    assert all('2024' in v for v in variants)
    assert variants[0] == q
