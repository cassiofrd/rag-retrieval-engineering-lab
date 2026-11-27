"""Compare similarity metrics using EXACTLY the same frozen E5 embeddings.

Run: python -m src.embedding_similarity_experiment

Only numpy, sentence-transformers and the earlier lab modules are needed.
No LLM or Cross-Encoder inference in this experiment.
"""
import argparse
import json
from statistics import mean
from time import perf_counter

import numpy as np

MODEL_ID = 'intfloat/multilingual-e5-small'
METHODS = ('normalized_dot', 'cosine_raw', 'negative_l2_unit', 'raw_dot', 'negative_l2_raw')


def normalize_rows(x):
    """L2-normalize 1D/2D arrays; zero vectors remain zero."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim not in (1, 2):
        raise ValueError('Expected 1D or 2D embeddings')
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(norm == 0, 1.0, norm)


def score_vectors(document_vectors, query_vector, method):
    """Higher score always means a better match (including negative L2 distances).

    'cosine_raw' computes cosine from raw vectors without requiring stored normalization.
    'normalized_dot' is the mathematically equivalent dot product on unit vectors.
    'negative_l2_unit' ranks by shortest Euclidean distance on unit vectors.
    'raw_dot' and 'negative_l2_raw' deliberately do NOT normalize.
    """
    d = np.asarray(document_vectors, dtype=np.float64)
    q = np.asarray(query_vector, dtype=np.float64)
    if d.ndim != 2 or q.ndim != 1 or d.shape[1] != q.shape[0]:
        raise ValueError('Document matrix and query vector have incompatible dimensions')
    if method not in METHODS:
        raise ValueError(f'Unknown method: {method}')
    if not np.all(np.isfinite(d)) or not np.all(np.isfinite(q)):
        raise ValueError('Embeddings must contain only finite numbers')
    if method == 'raw_dot':
        return d @ q
    if method == 'negative_l2_raw':
        return -np.linalg.norm(d - q[None, :], axis=1)
    dn, qn = normalize_rows(d), normalize_rows(q)
    if method in ('normalized_dot', 'cosine_raw'):
        return dn @ qn
    return -np.linalg.norm(dn - qn[None, :], axis=1)


def rank(scores):
    """Deterministic ranking for one query (stable tie breaking)."""
    return list(map(int, np.argsort(-np.asarray(scores), kind='stable')))


def compute_all_scores(document_vectors, query_vector):
    return {name: score_vectors(document_vectors, query_vector, name) for name in METHODS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL_ID,
                        help='SentenceTransformer model ID; defaults to multilingual-e5-small')
    args = parser.parse_args(argv)

    from sentence_transformers import SentenceTransformer
    from src.semantic_threshold_experiment import (
        ROOT, GROUPS, snapshot_manuals, evidence_sets, metrics, write_csv,
    )
    from src.embedding_models_experiment import prepare_frozen_chunks, BASELINE

    docs = json.loads((ROOT/'data/corpus_v3.json').read_text(encoding='utf-8'))
    original = json.loads((ROOT/'data/evaluation_v3.json').read_text(encoding='utf-8'))
    manuals, questions = snapshot_manuals(docs, original)
    lookup = {doc['document_id']: doc for doc in manuals}
    print(f'Corpus: {len(docs)} documentos -> {len(manuals)} manuais; {len(questions)} perguntas')
    print('Construindo semantic_015 uma unica vez, com MiniLM como referencia...')
    baseline = SentenceTransformer(BASELINE)
    chunks = prepare_frozen_chunks(manuals, baseline)
    print(f'Chunks congelados: {len(chunks)}')

    print(f'Carregando encoder de recuperacao: {args.model}')
    model = baseline if args.model == BASELINE else SentenceTransformer(args.model)
    e5 = args.model == MODEL_ID
    # E5 retrieval requires 'passage:' for chunks, 'query:' for queries.
    texts = [('passage: ' if e5 else '') + chunk.text for chunk in chunks]
    t0 = perf_counter()
    doc_vectors = np.asarray(model.encode(texts, normalize_embeddings=False,
                                          show_progress_bar=False), dtype=np.float64)
    indexing_ms = (perf_counter() - t0) * 1000
    if doc_vectors.ndim != 2 or doc_vectors.shape[0] != len(chunks):
        raise ValueError('Unexpected number or shape of document vectors')
    norms = np.linalg.norm(doc_vectors, axis=1)
    print(f'Dimensoes: {doc_vectors.shape[1]} | index_ms={indexing_ms:.1f} '
          f'| norma dos documentos min={min(norms):.3f}, media={mean(norms):.3f}, max={max(norms):.3f}')

    index_rows = [dict(model=args.model, chunks=len(chunks), dimensions=doc_vectors.shape[1],
                       index_embedding_ms=indexing_ms, min_doc_norm=min(norms),
                       mean_doc_norm=mean(norms), max_doc_norm=max(norms))]
    rows, details = [], []
    changed_top1 = {m: 0 for m in METHODS}
    checked = 0
    maximum_gap = 0.0
    for q in questions:
        eligible = [i for i,c in enumerate(chunks)
                    if lookup[c.document_id]['as_of'] == q['as_of']
                    and bool(set(GROUPS) & set(lookup[c.document_id].get('allowed_groups', [])))]
        candidates = [chunks[i] for i in eligible]
        if not candidates:
            raise ValueError(f'No eligible candidates: {q["id"]}')
        evidence = evidence_sets(candidates, q)
        if any(not e for e in evidence):
            raise ValueError(f'Expected evidence absent after chunking: {q["id"]}')
        t0 = perf_counter()
        query_input = ('query: ' if e5 else '') + q['question']
        query_vector = np.asarray(model.encode(query_input, normalize_embeddings=False,
                                               show_progress_bar=False), dtype=np.float64)
        query_ms = (perf_counter() - t0) * 1000
        t0 = perf_counter()
        scores = compute_all_scores(doc_vectors[eligible], query_vector)
        scoring_ms = (perf_counter() - t0) * 1000
        gap = float(np.max(np.abs(scores['normalized_dot'] - scores['cosine_raw'])))
        maximum_gap = max(maximum_gap, gap)
        if not np.allclose(scores['normalized_dot'], scores['cosine_raw'], atol=1e-10):
            raise AssertionError('Dot of unit vectors and cosine must agree')
        rankings = {method: rank(value) for method,value in scores.items()}
        # On normalized embeddings, L2 and cosine must have equivalent ranking
        if rankings['normalized_dot'] != rankings['negative_l2_unit']:
            # Floating-point differences can resolve near-exact ties differently.
            diffs = np.abs(np.diff(np.sort(scores['normalized_dot'])))
            if not np.any(diffs < 1e-10):
                raise AssertionError('Ranking mismatch between cosine and L2 of unit vectors')
        base = rankings['normalized_dot'][0]
        checked += 1
        for method in METHODS:
            ranking = rankings[method]
            changed_top1[method] += int(ranking[0] != base)
            m = metrics(ranking, evidence)
            rows.append(dict(question_id=q['id'], answerable=bool(evidence),
                             method=method, eligible_chunks=len(candidates),
                             top1_document_id=candidates[ranking[0]].document_id,
                             top1_changed_from_cosine=int(ranking[0] != base),
                             query_norm=float(np.linalg.norm(query_vector)),
                             query_embedding_ms=query_ms, scoring_ms=scoring_ms,
                             **m))
            relevant = set().union(*evidence) if evidence else set()
            for pos, idx in enumerate(ranking[:10], start=1):
                c = candidates[idx]
                details.append(dict(question_id=q['id'], method=method, position=pos,
                                    document_id=c.document_id, chunk_id=c.id,
                                    relevant=(idx in relevant),
                                    score=float(scores[method][idx]),
                                    raw_norm=float(np.linalg.norm(doc_vectors[eligible[idx]])),
                                    cosine=float(scores['cosine_raw'][idx]),
                                    raw_dot=float(scores['raw_dot'][idx]),
                                    raw_l2=float(-scores['negative_l2_raw'][idx]),
                                    text=c.text))

    print('\n=== COMPARACAO DE SIMILARIDADE (30 PERGUNTAS RESPONDIVEIS) ===')
    for method in METHODS:
        group = [r for r in rows if r['method'] == method and r['answerable']]
        print(f'{method:19} n={len(group)} | Hit@1={mean(r["Hit@1"] for r in group):.3f} '
              f'| AllEvidence@3={mean(r["AllEvidence@3"] for r in group):.3f} '
              f'| AllEvidence@10={mean(r["AllEvidence@10"] for r in group):.3f} '
              f'| MRR@10={mean(r["MRR@10"] for r in group):.3f} '
              f'| top1_changed={changed_top1[method]}/{checked}')
    print(f'Verificacao de equivalencia cosseno x dot normalizado: maior diferenca={maximum_gap:.2e}')
    print('Perguntas sem resposta entram nos CSVs, mas nao nas medias de recuperacao.')
    for filename, data in [('similarity_index.csv', index_rows),
                           ('similarity_metrics.csv', rows),
                           ('similarity_rankings.csv', details)]:
        write_csv(filename, data)
        print(f'experiments/{filename}')
    print('Sem reranking: apenas metricas matematicas de similaridade; corpus sintetico; ACL simulada.')
    print('Tempos parciais: excluem download e carga dos modelos. Scores de metricas distintas nao sao diretamente comparaveis.')


if __name__ == '__main__':
    main()
