"""Testes locais sem downloads de modelos."""
from types import SimpleNamespace

import pytest

from src.reranking_experiment import rerank_candidates


def test_rerank_only_reorders_selected_candidates():
    chunks = [SimpleNamespace(text=s) for s in ("A", "B", "C", "D")]
    def scorer(pairs):
        assert [p[1] for p in pairs] == ["C", "A", "B"]
        return [0.1, 0.9, 0.2]
    ranked, _ = rerank_candidates("pergunta", chunks, [2, 0, 1, 3], scorer, limit=3)
    assert ranked == [0, 1, 2, 3]


def test_empty_rank_does_not_call_model():
    result, elapsed = rerank_candidates("pergunta", [], [], lambda _: pytest.fail("Nao deve chamar"))
    assert result == [] and elapsed == 0


def test_wrong_score_count_fails_closed():
    chunks = [SimpleNamespace(text="A"), SimpleNamespace(text="B")]
    with pytest.raises(ValueError):
        rerank_candidates("pergunta", chunks, [0, 1], lambda pairs: [0.5])
