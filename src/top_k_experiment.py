"""Compare retrieval vector/RRF + Cross-Encoder at K=5,10,20 on V3."""
import json
from statistics import mean
from time import perf_counter
from src.benchmark_v3 import (ROOT, MODEL, RERANKER, eligible_documents,
                              evidence_sets, metrics, fuse, write_csv)

KS = (5, 10, 20)
METHODS = ('vector', 'hybrid_rrf')


def coverage_at_pool(pool, evidence):
    return int(all(set(pool) & group for group in evidence)) if evidence else None


def rerank_pool(query, candidates, pool, predict):
    pairs = [(query, candidates[i].text) for i in pool]
    start = perf_counter()
    scores = list(map(float, predict(pairs))) if pairs else []
    elapsed = (perf_counter() - start) * 1000
    from math import isfinite
    if len(scores) != len(pool) or not all(map(isfinite, scores)):
        raise ValueError('Invalid Cross-Encoder scores')
    by_id = dict(zip(pool, scores))
    return sorted(pool, key=lambda i: -by_id[i]), by_id, elapsed


def main():
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer, CrossEncoder
    from src.hybrid_retrieval_experiment import tokenize
    from src.pipeline import SourceDocument, make_chunks
    docs = json.loads((ROOT/'data/corpus_v3.json').read_text(encoding='utf-8'))
    questions = json.loads((ROOT/'data/evaluation_v3.json').read_text(encoding='utf-8'))
    chunks = [c for d in docs for c in make_chunks(SourceDocument(d['document_id'], d['text'], d['department'], d['version']), 'recursive', chunk_size=260, chunk_overlap=50)]
    plans = []
    for q in questions:
        allowed = eligible_documents(docs, q['as_of'], ['benchmark_readers'])
        indices = [i for i,c in enumerate(chunks) if c.document_id in allowed]
        candidates = [chunks[i] for i in indices]
        evidence = evidence_sets(candidates, q)
        if not candidates or any(not g for g in evidence):
            raise ValueError(f"Candidatos ou evidencias ausentes: {q['id']}")
        plans.append((q, indices, candidates, evidence))
    print(f'Corpus: {len(docs)} documentos; {len(chunks)} chunks; {len(questions)} perguntas')
    encoder = SentenceTransformer(MODEL)
    vectors = np.asarray(encoder.encode([c.text for c in chunks], normalize_embeddings=True))
    ce = CrossEncoder(RERANKER, max_length=512)
    def predict(pairs):
        return np.asarray(ce.predict(pairs, batch_size=8, show_progress_bar=False)).reshape(-1)
    # Warm-up fora da medicao, em candidatos autorizados.
    q, _, candidates, _ = plans[0]
    encoder.encode(q['question'], normalize_embeddings=True)
    predict([(q['question'], c.text) for c in candidates[:20]])
    rows, ranks = [], []
    configs = [(m,k) for m in METHODS for k in KS]
    for qi, (q, indices, candidates, evidence) in enumerate(plans):
        text = q['question']
        start = perf_counter()
        query = np.asarray(encoder.encode(text, normalize_embeddings=True))
        cosine = vectors[indices] @ query
        vector = list(map(int, np.argsort(-cosine, kind='stable')))
        vector_ms = (perf_counter()-start)*1000
        start = perf_counter()
        tokens = tokenize(text)
        corpus_tokens = [tokenize(c.text) for c in candidates]
        scores = BM25Okapi(corpus_tokens).get_scores(tokens)
        lexical = list(map(int, np.argsort(-scores, kind='stable')))
        matching = [i for i in lexical if set(tokens)&set(corpus_tokens[i])]
        hybrid = fuse(vector, matching)
        hybrid_ms = vector_ms + (perf_counter()-start)*1000
        retrieval = {'vector': (vector, vector_ms), 'hybrid_rrf': (hybrid, hybrid_ms)}
        # Alterna a ordem de execucao para reduzir vies de aquecimento.
        for method,k in configs[qi%6:]+configs[:qi%6]:
            initial, retrieval_ms = retrieval[method]
            pool = initial[:k]
            rank, ce_scores, ce_ms = rerank_pool(text, candidates, pool, predict)
            before, after = metrics(initial, evidence), metrics(rank, evidence)
            rows.append(dict(question_id=q['id'], question=text, kind=q['kind'], method=method,
                k=k, eligible=len(candidates), actual_k=len(pool), answerable=bool(evidence),
                candidate_all_evidence=coverage_at_pool(pool,evidence),
                **{f'before_{key}': before[key] for key in ('Hit@1','AllEvidence@3')},
                **{key:after[key] for key in ('Hit@1','Hit@3','AllEvidence@3','EvidenceCoverage@3')},
                retrieval_ms=round(retrieval_ms,3), rerank_ms=round(ce_ms,3),
                stage_ms=round(retrieval_ms+ce_ms,3), top1_ce=ce_scores[rank[0]]))
            relevant = set().union(*evidence) if evidence else set()
            for pos,i in enumerate(rank,1):
                c=candidates[i]
                ranks.append(dict(question_id=q['id'],method=method,k=k,initial_rank=pool.index(i)+1,
                    final_rank=pos,selected=pos<=3,document_id=c.document_id,chunk_id=c.id,
                    relevant=i in relevant,cross_encoder=ce_scores[i],text=c.text))
    print('\n=== TOP K: COMPARACAO (PERGUNTAS RESPONDIVEIS) ===')
    for method,k in configs:
        group=[r for r in rows if r['method']==method and r['k']==k and r['answerable']]
        keys=('actual_k','candidate_all_evidence','before_Hit@1','Hit@1','Hit@3','before_AllEvidence@3','AllEvidence@3','EvidenceCoverage@3','rerank_ms','stage_ms')
        print(f'{method:10} K={k:2} n={len(group)} | '+' | '.join(f'{key}={mean(r[key] for r in group):.3f}' for key in keys))
    print('\n=== SEM RESPOSTA (diagnostico, sem limiar) ===')
    for r in rows:
        if not r['answerable']:
            print(r['question_id'],r['method'],r['k'],'CE=',round(r['top1_ce'],3))
    write_csv('top_k_metrics.csv',rows)
    write_csv('top_k_rankings.csv',ranks)
    print('Latencias parciais; corpus sintetico; ACL simulada; sem geracao ou abstencao.')

if __name__ == '__main__':
    main()
