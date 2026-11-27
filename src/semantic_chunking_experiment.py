"""Compare semantic boundaries with recursive chunking on V3 snapshot manuals."""
import json
from collections import defaultdict
from hashlib import sha256
from statistics import mean
from time import perf_counter
from src.benchmark_v3 import ROOT, MODEL, RERANKER, eligible_documents, evidence_sets, metrics, write_csv
from src.pipeline import SourceDocument, Chunk, make_chunks, split_text
from src.top_k_experiment import rerank_pool, coverage_at_pool

MAX_CHARS = 260
POOL = 10
GROUPS = ('benchmark_readers',)
CONFIGS = ('recursive_50', 'recursive_0', 'semantic_045', 'semantic_065')


def snapshot_manuals(docs, questions):
    """Only for synthetic V3: materialize each authorized year separately."""
    manuals, remapped = [], []
    source_lookup = {d['document_id']: d for d in docs}
    mapping = {}
    for year in sorted({q['as_of'] for q in questions}):
        allowed = eligible_documents(docs, year, GROUPS)
        buckets = defaultdict(list)
        for d in docs:
            if d['document_id'] in allowed:
                buckets[(d['department'], tuple(sorted(d['allowed_groups'])))].append(d)
        for number, ((department, groups), members) in enumerate(buckets.items(), 1):
            doc_id = f'MANUAL-{department}-{year}-{number}'
            manual = dict(document_id=doc_id, department=department, version=str(year),
                          as_of=year, allowed_groups=list(groups),
                          source_ids=[d['document_id'] for d in members],
                          text='\n\n'.join(d['text'] for d in members))
            manuals.append(manual)
            for d in members:
                mapping[year, d['document_id']] = manual
    for q in questions:
        evidence = []
        for e in q['evidence']:
            manual = mapping[q['as_of'], e['document_id']]
            phrase = e['text']
            # Avoid accidentally matching the same phrase in a different section.
            if sum(source_lookup[i]['text'].casefold().count(phrase.casefold())
                   for i in manual['source_ids']) != 1:
                sentences = split_text(source_lookup[e['document_id']]['text'], 'sentences')
                hits = [s for s in sentences if phrase.casefold() in s.casefold()]
                if len(hits) != 1:
                    raise ValueError(f'Ambiguous evidence: {q["id"]}')
                phrase = hits[0]
            if manual['text'].casefold().count(phrase.casefold()) != 1:
                raise ValueError(f'Ambiguous manual evidence: {q["id"]}')
            evidence.append(dict(document_id=manual['document_id'], text=phrase))
        remapped.append(dict(q, evidence=evidence))
    return manuals, remapped


def sentence_units(text, max_chars=MAX_CHARS):
    units = []
    for sentence in split_text(text, 'sentences'):
        units.extend(split_text(sentence, 'recursive', max_chars, 0) if len(sentence)>max_chars else [sentence])
    return units


def semantic_split(units, similarities, threshold, max_chars=MAX_CHARS):
    """Cut before the next unit when cosine is low OR the size cap is exceeded."""
    if len(similarities) != max(0, len(units)-1):
        raise ValueError('Expected one similarity per adjacent pair')
    if max_chars < 1 or any(not u or len(u)>max_chars for u in units):
        raise ValueError('Invalid sentence units')
    if not units:
        return [], []
    chunks, boundaries = [], []
    current = units[0]
    for i, (unit, score) in enumerate(zip(units[1:], similarities), 1):
        size_cut = len(current)+1+len(unit)>max_chars
        topic_cut = float(score)<threshold
        cut = size_cut or topic_cut
        boundaries.append(dict(boundary=i, left=units[i-1], right=unit, similarity=float(score),
                               cut=cut, reason='both' if size_cut and topic_cut else 'size' if size_cut else 'semantic' if topic_cut else 'none'))
        if cut:
            chunks.append(current); current=unit
        else:
            current += ' '+unit
    chunks.append(current)
    return chunks, boundaries


def as_chunks(doc, parts, strategy):
    return [Chunk(sha256(f'{doc["document_id"]}|{strategy}|{MAX_CHARS}|{i}'.encode()).hexdigest()[:24],
                  doc['document_id'], part,
                  dict(department=doc['department'], version=doc['version'], strategy=strategy,
                       chunk_index=i, content_hash=sha256(part.encode()).hexdigest(),
                       allowed_groups=doc['allowed_groups'])) for i,part in enumerate(parts)]


def build_chunks(manuals, strategy, encoder):
    import numpy as np
    chunks, boundaries = [], []
    for d in manuals:
        if strategy.startswith('recursive'):
            source=SourceDocument(d['document_id'],d['text'],d['department'],d['version'])
            chunks.extend(make_chunks(source,'recursive',chunk_size=MAX_CHARS,
                                      chunk_overlap=50 if strategy=='recursive_50' else 0))
        else:
            threshold={'semantic_045': .45, 'semantic_065': .65}[strategy]
            units=sentence_units(d['text'])
            emb=np.asarray(encoder.encode(units,normalize_embeddings=True,show_progress_bar=False))
            similarities=np.sum(emb[:-1]*emb[1:],axis=1)
            parts, decisions=semantic_split(units,similarities,threshold)
            chunks.extend(as_chunks(d,parts,strategy))
            boundaries.extend(dict(strategy=strategy,document_id=d['document_id'],**b) for b in decisions)
    return chunks,boundaries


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
                               split_ms=split_ms,index_embedding_ms=embed_ms))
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
    print('\n=== SEMANTIC CHUNKING: COMPARACAO ===')
    keys=('representable','candidate_all_evidence','Hit@1','Hit@3','AllEvidence@3','EvidenceCoverage@3','tokens_at_3','stage_ms','rerank_ms')
    for strategy in CONFIGS:
        for method in ('vector','vector_rerank'):
            group=[r for r in rows if r['strategy']==strategy and r['method']==method and r['answerable']]
            print(f'{strategy:14} {method:14} n={len(group)} | '+' | '.join(f'{k}={mean(r[k] for r in group):.3f}' for k in keys))
    for name,data in [('semantic_index.csv',index_rows),('semantic_metrics.csv',rows),('semantic_rankings.csv',rankings),('semantic_boundaries.csv',boundary_rows),('semantic_chunks.csv',chunk_rows)]:
        write_csv(name,data)
    print('Corpus de manuais sinteticos; gabarito literal; ACL de snapshot simulada; tokens do encoder, nao do LLM; latencias parciais.')

if __name__=='__main__':
    main()
