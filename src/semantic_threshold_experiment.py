"""Sweep semantic thresholds on the same V3 manuals as the previous experiment."""
import json
from statistics import mean
from time import perf_counter
from src.semantic_chunking_experiment import (
    ROOT, MODEL, RERANKER, GROUPS, POOL, MAX_CHARS, snapshot_manuals,
    sentence_units, semantic_split, as_chunks, build_chunks as previous_build_chunks,
    evidence_sets, metrics, write_csv, rerank_pool, coverage_at_pool,
)

THRESHOLDS = {f"semantic_{n:03d}": n / 100 for n in (15, 25, 35, 45, 55, 65)}
CONFIGS = ("recursive_50", "recursive_0", *THRESHOLDS)


def build_chunks(manuals, strategy, encoder):
    if strategy in ("recursive_50", "recursive_0"):
        return previous_build_chunks(manuals, strategy, encoder)
    import numpy as np
    threshold = THRESHOLDS[strategy]
    chunks, boundaries = [], []
    for doc in manuals:
        units = sentence_units(doc['text'])
        if not units:
            continue
        emb = np.asarray(encoder.encode(units, normalize_embeddings=True,
                                        show_progress_bar=False))
        similarities = np.sum(emb[:-1] * emb[1:], axis=1)
        parts, decisions = semantic_split(units, similarities, threshold, MAX_CHARS)
        chunks.extend(as_chunks(doc, parts, strategy))
        boundaries.extend(dict(strategy=strategy, document_id=doc['document_id'],
                               **b) for b in decisions)
    return chunks, boundaries


def main():
    import numpy as np
    from sentence_transformers import SentenceTransformer, CrossEncoder
    docs=json.loads((ROOT/'data/corpus_v3.json').read_text(encoding='utf-8'))
    original=json.loads((ROOT/'data/evaluation_v3.json').read_text(encoding='utf-8'))
    manuals,questions=snapshot_manuals(docs,original)
    manual_map={d['document_id']:d for d in manuals}
    print(f'{len(docs)} documentos V3 -> {len(manuals)} manuais por snapshot; {len(questions)} perguntas')
    encoder=SentenceTransformer(MODEL)
    ce=CrossEncoder(RERANKER,max_length=512)
    def predict(pairs):
        return np.asarray(ce.predict(pairs,batch_size=8,show_progress_bar=False)).reshape(-1)
    encoder.encode('Aquecimento',normalize_embeddings=True)
    predict([('Aquecimento','Texto sintetico')])
    prepared={}; index_rows=[]; boundary_rows=[]; chunk_rows=[]
    def token_count(text):
        return len(encoder.tokenizer.encode(text,add_special_tokens=False, truncation=False))
    for strategy in CONFIGS:
        start=perf_counter(); chunks,boundaries=build_chunks(manuals,strategy,encoder)
        split_ms=(perf_counter()-start)*1000
        start=perf_counter(); vectors=np.asarray(encoder.encode([c.text for c in chunks],normalize_embeddings=True,show_progress_bar=False))
        embed_ms=(perf_counter()-start)*1000
        counts=[token_count(c.text) for c in chunks]
        limit=encoder.max_seq_length-encoder.tokenizer.num_special_tokens_to_add(pair=False)
        index_rows.append(dict(strategy=strategy,chunks=len(chunks),mean_chars=mean(len(c.text) for c in chunks),
                               mean_tokens=mean(counts),total_tokens=sum(counts),truncated_chunks=sum(n>limit for n in counts),
                               split_ms=split_ms,index_embedding_ms=embed_ms,
                               semantic_cuts=sum(b["reason"] in ("semantic", "both") for b in boundaries),
                               size_cuts=sum(b["reason"] in ("size", "both") for b in boundaries)))
        prepared[strategy]=(chunks,vectors,counts)
        boundary_rows.extend(boundaries)
        chunk_rows.extend(dict(strategy=strategy,document_id=c.document_id,chunk_id=c.id,chars=len(c.text),tokens=n,text=c.text) for c,n in zip(chunks,counts))
    rows=[]; rankings=[]
    for qi,q in enumerate(questions):
        start=perf_counter(); vector=np.asarray(encoder.encode(q['question'],normalize_embeddings=True)); query_ms=(perf_counter()-start)*1000
        order=CONFIGS[qi%len(CONFIGS):]+CONFIGS[:qi%len(CONFIGS)]
        for strategy in order:
            chunks,vectors,counts=prepared[strategy]
            indices=[i for i,c in enumerate(chunks) if manual_map[c.document_id]['as_of']==q['as_of'] and set(GROUPS)&set(manual_map[c.document_id]['allowed_groups'])]
            candidates=[chunks[i] for i in indices]
            evidence=evidence_sets(candidates,q)
            start=perf_counter(); cosine=vectors[indices]@vector
            initial=list(map(int,np.argsort(-cosine,kind='stable')))
            retrieval_ms=query_ms+(perf_counter()-start)*1000
            pool=initial[:POOL]
            rank,scores,rerank_ms=rerank_pool(q['question'],candidates,pool,predict)
            for method,ranking,elapsed in [('vector',initial,retrieval_ms),('vector_rerank',rank,retrieval_ms+rerank_ms)]:
                m=metrics(ranking,evidence)
                rows.append(dict(strategy=strategy,method=method,question_id=q['id'],answerable=bool(evidence),
                                 representable=int(all(evidence)) if evidence else None,
                                 candidate_all_evidence=coverage_at_pool(pool,evidence),
                                 **m,actual_k=len(pool),tokens_at_3=sum(counts[indices[i]] for i in ranking[:3]),
                                 stage_ms=elapsed,rerank_ms=rerank_ms if method=='vector_rerank' else 0))
                relevant=set().union(*evidence) if evidence else set()
                for pos,i in enumerate(ranking[:POOL],1):
                    c=candidates[i]
                    rankings.append(dict(strategy=strategy,method=method,question_id=q['id'],position=pos,document_id=c.document_id,
                                         chunk_id=c.id,relevant=i in relevant,cosine=float(cosine[i]),cross_encoder=scores.get(i,''),text=c.text))
    print('\n=== INDEXACAO ===')
    for r in index_rows:
        print(r['strategy'],' | '.join(f'{k}={v:.2f}' for k,v in r.items() if k!='strategy'))
    print('\n=== THRESHOLD SWEEP: COMPARACAO ===')
    keys=('representable','candidate_all_evidence','Hit@1','Hit@3','AllEvidence@3','EvidenceCoverage@3','tokens_at_3','stage_ms','rerank_ms')
    for strategy in CONFIGS:
        for method in ('vector','vector_rerank'):
            group=[r for r in rows if r['strategy']==strategy and r['method']==method and r['answerable']]
            print(f'{strategy:14} {method:14} n={len(group)} | '+' | '.join(f'{k}={mean(r[k] for r in group):.3f}' for k in keys))
    for name,data in [('threshold_index.csv',index_rows),('threshold_metrics.csv',rows),('threshold_rankings.csv',rankings),('threshold_boundaries.csv',boundary_rows),('threshold_chunks.csv',chunk_rows)]:
        write_csv(name,data)
    print('Corpus de manuais sinteticos; gabarito literal; ACL de snapshot simulada; tokens do encoder, nao do LLM; latencias parciais.')

if __name__=='__main__':
    main()
