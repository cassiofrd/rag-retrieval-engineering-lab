"""Compare embedding models on one frozen semantic-chunk index (V3 manuals).

Run: python -m src.embedding_models_experiment
Optional: python -m src.embedding_models_experiment --models baseline e5_small
"""
import argparse
import json
from dataclasses import dataclass
from statistics import mean
from time import perf_counter

from src.semantic_threshold_experiment import (
    ROOT, GROUPS, POOL, snapshot_manuals, build_chunks,
    evidence_sets, metrics, write_csv, rerank_pool, coverage_at_pool,
)
from src.parent_child_experiment import build_parents, expand_context, context_metrics

BASELINE = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
RERANKER = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_id: str
    query_prefix: str = ''
    document_prefix: str = ''


MODELS = {
    'baseline': ModelSpec('baseline', BASELINE),
    'e5_small': ModelSpec('e5_small', 'intfloat/multilingual-e5-small', 'query: ', 'passage: '),
    'distiluse': ModelSpec('distiluse', 'sentence-transformers/distiluse-base-multilingual-cased-v2'),
}


def apply_prefix(texts, prefix):
    if isinstance(texts, str):
        return prefix + texts
    return [prefix + t for t in texts]


def eligible_indices(chunks, manual_lookup, year, groups):
    return [i for i, chunk in enumerate(chunks)
            if manual_lookup[chunk.document_id]['as_of'] == year
            and bool(set(groups) & set(manual_lookup[chunk.document_id].get('allowed_groups', [])))]


def prepare_frozen_chunks(manuals, encoder):
    """Chunk boundary generation ALWAYS uses baseline, not candidate model."""
    return build_chunks(manuals, 'semantic_015', encoder)[0]


def process_model(spec, encoder, chunks, parents, links, manual_lookup, questions, reranker):
    import numpy as np

    def encode(values):
        return np.asarray(encoder.encode(values, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)

    start = perf_counter()
    texts = [c.text for c in chunks]
    vectors = encode(apply_prefix(texts, spec.document_prefix))
    index_ms = (perf_counter() - start) * 1000
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError('Unexpected embedding array shape')
    dims = vectors.shape[1]
    tokenizer = encoder.tokenizer
    limit = encoder.max_seq_length
    document_too_long = sum(len(tokenizer.encode(t, add_special_tokens=True, truncation=False)) > limit
                            for t in apply_prefix(texts, spec.document_prefix))
    rows, rankings = [], []
    for q in questions:
        idx = eligible_indices(chunks, manual_lookup, q['as_of'], GROUPS)
        candidates = [chunks[i] for i in idx]
        if not candidates:
            raise ValueError(f'No eligible chunks for {q["id"]}')
        evidence = evidence_sets(candidates, q)
        if any(not e for e in evidence):
            raise ValueError(f'Missing evidence after frozen chunking: {q["id"]}')
        start = perf_counter()
        query_vec = encode(apply_prefix(q['question'], spec.query_prefix))
        query_ms = (perf_counter()-start)*1000
        if query_vec.shape != (dims,):
            raise ValueError('Query and document embeddings have different dimensions')
        start = perf_counter()
        scores = vectors[idx] @ query_vec
        initial = list(map(int, np.argsort(-scores, kind='stable')))
        pool = initial[:POOL]
        retrieval_ms = query_ms + (perf_counter()-start)*1000
        rr, rr_scores, rerank_ms = rerank_pool(
            q['question'], candidates, pool,
            lambda pairs: np.asarray(reranker.predict(pairs, batch_size=8, show_progress_bar=False)).reshape(-1))
        selected = [candidates[i] for i in rr[:3]]
        context = expand_context(selected, parents, links, manual_lookup, q['as_of'], GROUPS)
        for method, ranking, elapsed in (
            ('vector', initial, retrieval_ms),
            ('vector_rerank', rr, retrieval_ms + rerank_ms),
        ):
            m = metrics(ranking, evidence)
            rows.append(dict(model=spec.name, method=method, question_id=q['id'],
                             answerable=bool(evidence), eligible_chunks=len(candidates),
                             candidate_all_evidence=coverage_at_pool(pool, evidence),
                             **m, stage_ms=elapsed, rerank_ms=rerank_ms if method=='vector_rerank' else 0,
                             context_all_evidence=(context_metrics(context, q)['AllEvidence@3']
                                                   if method=='vector_rerank' and evidence else None),
                             context_tokens=(sum(len(tokenizer.encode(p.text, add_special_tokens=False,
                                                                     truncation=False)) for p in context)
                                             if method=='vector_rerank' else None)))
            relevant = set().union(*evidence) if evidence else set()
            for pos, i in enumerate(ranking[:10], 1):
                c = candidates[i]
                rankings.append(dict(model=spec.name, method=method, question_id=q['id'],
                                     position=pos, document_id=c.document_id, chunk_id=c.id,
                                     relevant=i in relevant, cosine=float(scores[i]),
                                     reranker_score=rr_scores.get(i, ''), text=c.text))
    info = dict(model=spec.name, model_id=spec.model_id, dimensions=dims, indexed_chunks=len(chunks),
                vector_storage_kb=round(len(chunks)*dims*4/1000, 3),
                index_embedding_ms=round(index_ms, 3),
                truncated_documents=document_too_long)
    return info, rows, rankings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
    args = parser.parse_args(argv)
    import numpy as np
    from sentence_transformers import SentenceTransformer, CrossEncoder
    docs = json.loads((ROOT/'data/corpus_v3.json').read_text(encoding='utf-8'))
    original = json.loads((ROOT/'data/evaluation_v3.json').read_text(encoding='utf-8'))
    manuals, questions = snapshot_manuals(docs, original)
    lookup = {d['document_id']: d for d in manuals}
    print(f'Corpus: {len(docs)} documentos -> {len(manuals)} manuais; {len(questions)} perguntas')
    print('Criando chunks semantic_015 UMA VEZ com o encoder de referencia...')
    baseline_encoder = SentenceTransformer(BASELINE)
    chunks = prepare_frozen_chunks(manuals, baseline_encoder)
    parents, links = build_parents(chunks, lookup, 600)
    print(f'Chunks congelados: {len(chunks)}; pais: {len(parents)}')
    ce = CrossEncoder(RERANKER, max_length=512)
    index_rows, metric_rows, ranking_rows = [], [], []
    for key in args.models:
        spec = MODELS[key]
        print(f'\nCarregando: {key} -> {spec.model_id}')
        encoder = baseline_encoder if key == 'baseline' else SentenceTransformer(spec.model_id)
        info, rows, ranks = process_model(spec, encoder, chunks, parents, links, lookup, questions, ce)
        index_rows.append(info); metric_rows.extend(rows); ranking_rows.extend(ranks)
        valid = [r for r in rows if r['answerable']]
        print(f'{key}: dimensoes={info["dimensions"]} | index_ms={info["index_embedding_ms"]:.1f} '
              f'| vetores_kb={info["vector_storage_kb"]:.1f} | truncados={info["truncated_documents"]}')
        for method in ('vector', 'vector_rerank'):
            m = [r for r in valid if r['method'] == method]
            print(f'  {method:13} n={len(m)} | Hit@1={mean(r["Hit@1"] for r in m):.3f} '
                  f'| AllEvidence@3={mean(r["AllEvidence@3"] for r in m):.3f} '
                  f'| AllEvidence@10={mean(r["AllEvidence@10"] for r in m):.3f} '
                  f'| MRR@10={mean(r["MRR@10"] for r in m):.3f} '
                  f'| stage_ms={mean(r["stage_ms"] for r in m):.1f}'
                  + (f' | parent600_coverage={mean(r["context_all_evidence"] for r in m):.3f}'
                     if method == 'vector_rerank' else ''))
        if key != 'baseline':
            del encoder
    for fname, data in [('embedding_models_index.csv', index_rows),
                        ('embedding_models_metrics.csv', metric_rows),
                        ('embedding_models_rankings.csv', ranking_rows)]:
        write_csv(fname, data)
    print('Nota: chunking fixo criado com MiniLM; reranker fixo; perfis simulados; corpus sintetico.')
    print('Tempos parciais nao incluem downloads, carga do modelo ou indexacao em servico remoto.')


if __name__ == '__main__':
    main()
