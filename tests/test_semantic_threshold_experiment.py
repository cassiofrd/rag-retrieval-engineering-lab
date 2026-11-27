import json
import numpy as np
from src.semantic_threshold_experiment import (
    ROOT, CONFIGS, THRESHOLDS, build_chunks, snapshot_manuals, semantic_split,
    evidence_sets,
)

class FakeEncoder:
    def encode(self, texts, **kwargs):
        return np.array([[1., 0.] if 'entrega' in t.lower() else [.3, np.sqrt(.91)] for t in texts])


def test_configurations():
    assert len(CONFIGS) == 8
    assert list(THRESHOLDS.values()) == [.15, .25, .35, .45, .55, .65]


def test_threshold_changes_boundary():
    manual = dict(document_id='M', department='logistica', version='2026',
                  allowed_groups=['benchmark_readers'], text='Prazo de entrega. Prazo de pagamento.')
    low, b_low = build_chunks([manual], 'semantic_015', FakeEncoder())
    high, b_high = build_chunks([manual], 'semantic_045', FakeEncoder())
    assert len(low) == 1 and len(high) == 2
    assert not b_low[0]['cut'] and b_high[0]['reason'] == 'semantic'
    assert all(c.metadata['allowed_groups'] == manual['allowed_groups'] for c in high)
    assert low[0].id != high[0].id


def test_size_limit_independent_of_threshold():
    chunks, decisions = semantic_split(['aaaa', 'bbbb'], [.99], .15, 8)
    assert chunks == ['aaaa', 'bbbb'] and decisions[0]['reason'] == 'size'


def test_same_corpus_and_all_configurations():
    docs = json.loads((ROOT/'data/corpus_v3.json').read_text(encoding='utf-8'))
    questions = json.loads((ROOT/'data/evaluation_v3.json').read_text(encoding='utf-8'))
    manuals, qs = snapshot_manuals(docs, questions)
    assert len(manuals) == 8 and len(qs) == 34
    for strategy in CONFIGS:
        chunks, _ = build_chunks(manuals, strategy, FakeEncoder())
        assert len({c.id for c in chunks}) == len(chunks)
        assert all(0 < len(c.text) <= 260 for c in chunks)
        assert sum(bool(q['evidence']) for q in qs) == 30
        # Gabarito não é usado para gerar chunks; a avaliação pode detectar perdas.
        assert all(len(evidence_sets(chunks, q)) == len(q['evidence']) for q in qs)
