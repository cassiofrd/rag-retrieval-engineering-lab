from dataclasses import dataclass
from src.embedding_models_experiment import MODELS, apply_prefix, eligible_indices


@dataclass
class DummyChunk:
    document_id: str


def test_e5_prefixes():
    m = MODELS['e5_small']
    assert apply_prefix('Onde?', m.query_prefix) == 'query: Onde?'
    assert apply_prefix(['Texto'], m.document_prefix) == ['passage: Texto']


def test_models_have_distinct_identifiers():
    assert len({m.model_id for m in MODELS.values()}) == 3


def test_eligibility_filters_year_and_acl():
    chunks = [DummyChunk('a'), DummyChunk('b'), DummyChunk('c')]
    docs = {'a': {'as_of': 2026, 'allowed_groups': ['benchmark_readers']},
            'b': {'as_of': 2024, 'allowed_groups': ['benchmark_readers']},
            'c': {'as_of': 2026, 'allowed_groups': ['other_group']}}
    assert eligible_indices(chunks, docs, 2026, ['benchmark_readers']) == [0]
    assert eligible_indices(chunks, docs, 2024, ['benchmark_readers']) == [1]
    assert eligible_indices(chunks, docs, 2026, ['visitor']) == []


def test_no_prefix_on_baseline():
    m = MODELS['baseline']
    assert apply_prefix(['a','b'], m.document_prefix) == ['a','b']
