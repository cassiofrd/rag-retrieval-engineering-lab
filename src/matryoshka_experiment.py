"""Matryoshka dimensionality sweep on frozen V3 chunks.

Run: python -m src.matryoshka_experiment
Requires existing src.semantic_threshold_experiment and src.embedding_models_experiment.
"""
import argparse
import json
from statistics import mean
from time import perf_counter

import numpy as np

from src.semantic_threshold_experiment import (
    ROOT, GROUPS, POOL, snapshot_manuals, evidence_sets, metrics, write_csv,
)
from src.embedding_models_experiment import (
    BASELINE, prepare_frozen_chunks, eligible_indices,
)

MRL_ID = 'sentence-transformers/static-similarity-mrl-multilingual-v1'
E5_ID = 'intfloat/multilingual-e5-small'
DIMS = (1024, 512, 256, 128, 64, 32)


def normalize_rows(vectors):
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError('Esperava matriz 2D')
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError('Vetor nulo: nao e possivel normalizar')
    return array / norms


def truncate_and_normalize(vectors, dims):
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or not 1 <= dims <= arr.shape[1]:
        raise ValueError('Dimensionalidade invalida')
    return normalize_rows(arr[:, :dims])


def rank_filtered(doc_vectors, query_vector, indices):
    # Returns indices LOCAL to the filtered candidate set.
    q = np.asarray(query_vector, dtype=np.float32)
    scores = doc_vectors[indices] @ q
    return list(map(int, np.argsort(-scores, kind='stable'))), scores


def evaluate_config(name, docs_matrix, questions_matrix, chunks, manual_lookup, questions):
    rows, rankings = [], []
    for qi, q in enumerate(questions):
        indices = eligible_indices(chunks, manual_lookup, q['as_of'], GROUPS)
        candidates = [chunks[i] for i in indices]
        evidence = evidence_sets(candidates, q)
        if not candidates or (q['evidence'] and any(not group for group in evidence)):
            raise ValueError(f'Evidencia elegivel ausente para {q["id"]}')
        ordering, scores = rank_filtered(docs_matrix, questions_matrix[qi], indices)
        m = metrics(ordering, evidence)
        rows.append(dict(model=name, question_id=q['id'], answerable=bool(evidence),
                         eligible_chunks=len(candidates), **m))
        relevant = set().union(*evidence) if evidence else set()
        for rank, local_index in enumerate(ordering[:POOL], 1):
            chunk = candidates[local_index]
            rankings.append(dict(model=name, question_id=q['id'], position=rank,
                                 chunk_id=chunk.id, document_id=chunk.document_id,
                                 relevant=local_index in relevant,
                                 score=float(scores[local_index]), text=chunk.text))
    return rows, rankings


def summarize(rows):
    answered = [row for row in rows if row['answerable']]
    return {key: mean(row[key] for row in answered)
            for key in ('Hit@1', 'Hit@3', 'AllEvidence@3', 'AllEvidence@10', 'MRR@10')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-e5', action='store_true', help='Nao carregar E5 como baseline')
    args = parser.parse_args(argv)
    from sentence_transformers import SentenceTransformer

    source_docs = json.loads((ROOT/'data/corpus_v3.json').read_text(encoding='utf-8'))
    evaluation = json.loads((ROOT/'data/evaluation_v3.json').read_text(encoding='utf-8'))
    manuals, questions = snapshot_manuals(source_docs, evaluation)
    lookup = {m['document_id']: m for m in manuals}
    print(f'Corpus V3: {len(source_docs)} docs -> {len(manuals)} manuais; {len(questions)} perguntas')
    print('Congelando chunks semantic_015 com MiniLM de referencia...')
    baseline = SentenceTransformer(BASELINE)
    chunks = prepare_frozen_chunks(manuals, baseline)
    print(f'Chunks congelados: {len(chunks)}')
    texts = [c.text for c in chunks]
    query_texts = [q['question'] for q in questions]

    model = SentenceTransformer(MRL_ID)
    start = perf_counter()
    full_docs = np.asarray(model.encode(texts, normalize_embeddings=False,
                                        show_progress_bar=False), dtype=np.float32)
    index_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    full_queries = np.asarray(model.encode(query_texts, normalize_embeddings=False,
                                           show_progress_bar=False), dtype=np.float32)
    query_batch_ms = (perf_counter() - start) * 1000
    if full_docs.shape != (len(chunks), 1024) or full_queries.shape != (len(questions), 1024):
        raise ValueError(f'Dimensoes inesperadas: {full_docs.shape}, {full_queries.shape}')
    index_rows, all_rows, all_rankings = [], [], []

    for dims in DIMS:
        d = truncate_and_normalize(full_docs, dims)
        q = truncate_and_normalize(full_queries, dims)
        label = f'matryoshka_{dims}'
        rows, ranks = evaluate_config(label, d, q, chunks, lookup, questions)
        summary = summarize(rows)
        kib = len(chunks) * dims * 4 / 1024
        index_rows.append(dict(model=label, dimensions=dims, indexed_chunks=len(chunks),
                               vector_storage_kib=kib, full_encoding_ms=index_ms,
                               query_batch_encoding_ms=query_batch_ms, **summary))
        all_rows.extend(rows)
        all_rankings.extend(ranks)
        print(f'{label:16} | dims={dims:4} | Hit@1={summary["Hit@1"]:.3f} '
              f'| AllEvidence@3={summary["AllEvidence@3"]:.3f} '
              f'| AllEvidence@10={summary["AllEvidence@10"]:.3f} '
              f'| MRR@10={summary["MRR@10"]:.3f} | KiB={kib:.1f}')

    if not args.skip_e5:
        print('\nCarregando E5 para baseline externo (nao e modelo Matryoshka)...')
        e5 = SentenceTransformer(E5_ID)
        start = perf_counter()
        d = np.asarray(e5.encode(['passage: ' + x for x in texts],
                                 normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
        baseline_ms = (perf_counter() - start)*1000
        start = perf_counter()
        q = np.asarray(e5.encode(['query: ' + x for x in query_texts],
                                 normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
        query_ms = (perf_counter() - start)*1000
        rows, ranks = evaluate_config('e5_384', d, q, chunks, lookup, questions)
        summary = summarize(rows)
        index_rows.append(dict(model='e5_384', dimensions=384, indexed_chunks=len(chunks),
                               vector_storage_kib=len(chunks)*384*4/1024,
                               full_encoding_ms=baseline_ms, query_batch_encoding_ms=query_ms,
                               **summary))
        all_rows.extend(rows)
        all_rankings.extend(ranks)
        print(f'e5_384           | dims= 384 | Hit@1={summary["Hit@1"]:.3f} '
              f'| AllEvidence@3={summary["AllEvidence@3"]:.3f} '
              f'| AllEvidence@10={summary["AllEvidence@10"]:.3f} '
              f'| MRR@10={summary["MRR@10"]:.3f}')

    for filename, data in [('matryoshka_index.csv', index_rows),
                           ('matryoshka_metrics.csv', all_rows),
                           ('matryoshka_rankings.csv', all_rankings)]:
        write_csv(filename, data)
    print('Aviso: modelo Matryoshka escolhido e de similaridade textual, nao otimizado para retrieval.')
    print('Comparacao exploratoria; corpus sintetico, ACL simulada, sem reranking ou geracao.')
    print('Tempos de encoding em batch nao incluem downloads, carga de modelos ou busca remota.')


if __name__ == '__main__':
    main()
