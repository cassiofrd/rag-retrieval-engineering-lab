"""Query rewriting / multi-query RRF with frozen V3 corpus and E5 embeddings.

Run: python -m src.query_rewriting_experiment
Uses no generative LLM or network services beyond first model downloads.
"""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.embedding_models_experiment import MODELS, eligible_indices, prepare_frozen_chunks
from src.semantic_threshold_experiment import ROOT, GROUPS, snapshot_manuals, evidence_sets, metrics

MODEL = MODELS['e5_small']
CHUNK_MODEL = MODELS['baseline'].model_id
POOL = 10
RRF_K = 60

# Curated terminology of the fictional domain, not based on evaluation answers.
# Patterns are bounded; no invented amounts, names, years, or access privileges.
GLOSSARY = (
    (r'\bpedido comum\b', 'pedido padrão de materiais'),
    (r'\bcompra emergencial\b', 'pedido emergencial'),
    (r'\bchegada de um pedido\b', 'entrega de materiais'),
    (r'\binsumos do exterior\b', 'materiais importados'),
    (r'\bmercadoria recusada\b', 'materiais rejeitados'),
    (r'\bretorno de mercadoria\b', 'devolução de materiais'),
    (r'\bnota\s+fiscal\b', 'documento fiscal'),
    (r'\bfuncionário\b', 'colaborador'),
    (r'\bfuncionários\b', 'colaboradores'),
    (r'\blogin\b', 'autenticação'),
    (r'\bestoque\b', 'almoxarifado'),
    (r'\bfornecedor\b', 'empresa fornecedora'),
    (r'\breembolso\b', 'ressarcimento'),
    (r'\bhomologação\b', 'validação cadastral'),
)


def rewrite_query(question: str) -> str:
    """Single glossary-based paraphrase. Preserves numbers/year via untouched spans."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Question must be nonempty')
    output = question.strip()
    for pattern, replacement in GLOSSARY:
        output = re.sub(pattern, lambda m: replacement, output, flags=re.IGNORECASE)
    return output


def query_variants(question: str) -> list[str]:
    """Keep original. Add a rewrite only if it is meaningfully different."""
    original = question.strip()
    alt = rewrite_query(original)
    return [original] if alt.casefold() == original.casefold() else [original, alt]


def rrf_fuse(rankings: list[list[int]], pool_size: int = POOL, k: int = RRF_K) -> list[int]:
    """Fuse per-query rankings, deduplicating candidates; stable tie break by rank/index."""
    if k < 1 or pool_size < 1:
        raise ValueError('k and pool_size must be positive')
    scores = {}
    best_position = {}
    for ranking in rankings:
        seen = set()
        for pos, idx in enumerate(ranking[:pool_size], 1):
            if idx in seen:
                continue
            seen.add(idx)
            scores[idx] = scores.get(idx, 0.0) + 1 / (k + pos)
            best_position[idx] = min(best_position.get(idx, pos), pos)
    return sorted(scores, key=lambda idx: (-scores[idx], best_position[idx], idx))


def rank_by_vector(matrix, query_vector):
    import numpy as np
    if matrix.ndim != 2 or query_vector.ndim != 1 or matrix.shape[1] != query_vector.shape[0]:
        raise ValueError('Incompatible matrix/query dimensions')
    scores = matrix @ query_vector
    return list(map(int, np.argsort(-scores, kind='stable')))


def write_rows(filename, rows):
    if not rows:
        raise ValueError('Cannot write empty CSV')
    path = ROOT / 'experiments' / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--question', type=int, help='Inspect one question (1..34); by default all')
    args = parser.parse_args(argv)
    import numpy as np
    from sentence_transformers import SentenceTransformer

    docs = json.loads((ROOT/'data/corpus_v3.json').read_text(encoding='utf-8'))
    originals = json.loads((ROOT/'data/evaluation_v3.json').read_text(encoding='utf-8'))
    manuals, questions = snapshot_manuals(docs, originals)
    lookup = {d['document_id']: d for d in manuals}
    if args.question is not None:
        if not 1 <= args.question <= len(questions):
            parser.error(f'--question must be between 1 and {len(questions)}')
        questions = [questions[args.question - 1]]

    print(f'Corpus: {len(docs)} documentos -> {len(manuals)} manuais; {len(questions)} perguntas')
    print('Congelando semantic_015 com MiniLM (mesmos cortes dos experimentos anteriores)...')
    splitter = SentenceTransformer(CHUNK_MODEL)
    chunks = prepare_frozen_chunks(manuals, splitter)
    print(f'Chunks: {len(chunks)}')
    del splitter

    print('Carregando E5 Small para retrieval...')
    encoder = SentenceTransformer(MODEL.model_id)
    document_vectors = np.asarray(encoder.encode(
        [MODEL.document_prefix + c.text for c in chunks],
        normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)

    metrics_rows, rankings_rows, variants_rows = [], [], []
    for q in questions:
        idx = eligible_indices(chunks, lookup, q['as_of'], GROUPS)
        candidates = [chunks[i] for i in idx]
        evidence = evidence_sets(candidates, q)
        if any(not group for group in evidence):
            raise ValueError(f'Evidence not represented after filtering: {q["id"]}')
        variants = query_variants(q['question'])
        start = perf_counter()
        q_vectors = np.asarray(encoder.encode(
            [MODEL.query_prefix + v for v in variants],
            normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
        encode_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        candidate_matrix = document_vectors[idx]
        ranked = [rank_by_vector(candidate_matrix, v) for v in q_vectors]
        fused = rrf_fuse(ranked, pool_size=POOL)
        ranking_ms = (perf_counter() - start) * 1000

        # Rewriting alone and fusion are both compared to the unchanged query.
        modes = [('original', ranked[0], 1)]
        if len(ranked) > 1:
            modes.append(('rewritten_only', ranked[1], 1))
        modes.append(('multi_rrf', fused, len(variants)))
        relevant = set().union(*evidence) if evidence else set()
        for method, ordering, query_count in modes:
            result = metrics(ordering, evidence)
            metrics_rows.append(dict(question_id=q['id'], kind=q['kind'], as_of=q['as_of'],
                                     method=method, answerable=bool(evidence),
                                     n_variants=len(variants), n_candidates=len(candidates),
                                     **result,
                                     query_embedding_ms=round(encode_ms, 3),
                                     ranking_fusion_ms=round(ranking_ms, 3)))
            for pos, local_i in enumerate(ordering[:POOL], 1):
                c = candidates[local_i]
                rankings_rows.append(dict(question_id=q['id'], method=method, position=pos,
                                          relevant=local_i in relevant, document_id=c.document_id,
                                          chunk_id=c.id, text=c.text))
        for j, variant in enumerate(variants):
            variants_rows.append(dict(question_id=q['id'], variant_number=j+1,
                                      method='original' if j == 0 else 'glossary_rewrite', text=variant))

    print('\n=== QUERY REWRITING (respondiveis) ===')
    for method in ('original', 'rewritten_only', 'multi_rrf'):
        rs = [r for r in metrics_rows if r['method'] == method and r['answerable']]
        if not rs:
            continue
        print(f'{method:14} n={len(rs):2} | Hit@1={mean(r["Hit@1"] for r in rs):.3f} '
              f'| AllEvidence@3={mean(r["AllEvidence@3"] for r in rs):.3f} '
              f'| AllEvidence@10={mean(r["AllEvidence@10"] for r in rs):.3f} '
              f'| MRR@10={mean(r["MRR@10"] for r in rs):.3f}')
    print('\n=== COMPARACAO PAREADA (somente perguntas respondiveis com reformulacao) ===')
    by_q = {}
    for r in metrics_rows:
        if r['answerable'] and r['n_variants'] > 1:
            by_q.setdefault(r['question_id'], {})[r['method']] = r
    for method in ('rewritten_only', 'multi_rrf'):
        comparable = [(d['original'], d[method]) for d in by_q.values() if method in d]
        for metric in ('Hit@1', 'AllEvidence@3', 'MRR@10'):
            wins = sum(b[metric] > a[metric] for a,b in comparable)
            ties = sum(b[metric] == a[metric] for a,b in comparable)
            losses = sum(b[metric] < a[metric] for a,b in comparable)
            print(f'{method:14} {metric:15}: melhorou={wins} | igual={ties} | piorou={losses} | n={len(comparable)}')
    print('\n=== MUDANCAS NO TOP 1 ===')
    grouped = {}
    for row in rankings_rows:
        if row['position'] == 1:
            grouped.setdefault(row['question_id'], {})[row['method']] = row['chunk_id']
    changed = [qid for qid, x in grouped.items()
               if x.get('multi_rrf') != x.get('original')]
    print(f'Multi-query alterou Top 1 em {len(changed)}/{len(grouped)} perguntas: {", ".join(changed) or "nenhuma"}')
    print('\n=== EXEMPLOS DE REFORMULACAO ===')
    examples = [r for r in variants_rows if r['variant_number'] == 2][:8]
    for r in examples:
        print(f'{r["question_id"]}: {r["text"]}')
    for fn, data in [('query_rewriting_metrics.csv', metrics_rows),
                     ('query_rewriting_rankings.csv', rankings_rows),
                     ('query_rewriting_variants.csv', variants_rows)]:
        write_rows(fn, data)
    print('Avisos: regras lexicais demonstrativas, sem LLM; corpus sintetico; ACL simulada; '
          'sem reranker/geracao; latencia de embeddings agregada por pergunta e nao por metodo.')


if __name__ == '__main__':
    main()
