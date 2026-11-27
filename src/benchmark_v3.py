"""Benchmark local de retrieval; executar python -m src.benchmark_v3."""
import csv
import json
from pathlib import Path
from time import perf_counter
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
RERANKER = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
TOP_K, POOL, RRF_K = 3, 10, 60


def eligible_documents(docs, year, groups):
    # Seleciona a versão vigente na data ANTES da ACL: não faz fallback
    # para uma edição antiga só porque a atual não está autorizada.
    latest = {}
    for d in docs:
        if int(d['version']) <= year:
            family = d['family']
            if family not in latest or int(d['version']) > int(latest[family]['version']):
                latest[family] = d
    return {d['document_id'] for d in latest.values()
            if set(groups) & set(d.get('allowed_groups', []))}


def evidence_sets(chunks, question):
    return [{i for i, c in enumerate(chunks)
             if c.document_id == e['document_id'] and e['text'].casefold() in c.text.casefold()}
            for e in question['evidence']]


def metrics(ranking, evidence):
    if not evidence:
        return dict.fromkeys(('Hit@1','Hit@3','AllEvidence@3','EvidenceCoverage@3','MRR@10','AllEvidence@10'), None)
    top = set(ranking[:TOP_K])
    coverage = sum(bool(top & group) for group in evidence)
    relevant = set().union(*evidence)
    return {'Hit@1': int(bool(ranking and ranking[0] in relevant)),
            'Hit@3': int(coverage > 0), 'AllEvidence@3': int(coverage == len(evidence)),
            'EvidenceCoverage@3': coverage / len(evidence),
            'MRR@10': next((1/r for r, i in enumerate(ranking[:POOL],1) if i in relevant),0),
            'AllEvidence@10': int(all(set(ranking[:POOL]) & g for g in evidence))}


def fuse(vector, lexical):
    scores = {}
    for ranking in (vector[:20], lexical[:20]):
        for pos,i in enumerate(ranking,1):
            scores[i] = scores.get(i,0) + 1/(RRF_K+pos)
    return sorted(scores, key=lambda i: -scores[i])


def write_csv(name, rows):
    path = ROOT/'experiments'/name
    path.parent.mkdir(exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(path)


def main():
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer, CrossEncoder
    from src.hybrid_retrieval_experiment import tokenize
    from src.pipeline import SourceDocument, make_chunks
    docs=json.loads((ROOT/'data/corpus_v3.json').read_text(encoding='utf-8'))
    questions=json.loads((ROOT/'data/evaluation_v3.json').read_text(encoding='utf-8'))
    chunks=[c for d in docs for c in make_chunks(SourceDocument(d['document_id'],d['text'],d['department'],d['version']), 'recursive',chunk_size=260,chunk_overlap=50)]
    print(f'Corpus: {len(docs)} documentos; {len(chunks)} chunks; {len(questions)} perguntas')
    # Perfil fictício explícito. Todos os documentos deste corpus são sintéticos.
    plans=[]
    for q in questions:
        allowed=eligible_documents(docs,q['as_of'],['benchmark_readers'])
        indices=[i for i,c in enumerate(chunks) if c.document_id in allowed]
        candidates=[chunks[i] for i in indices]
        evidence=evidence_sets(candidates,q)
        # Preflight do gabarito: falha visível, nunca descarta perguntas difíceis.
        if any(not g for g in evidence):
            raise ValueError(f"Evidência ausente após chunking/filtros: {q['id']}")
        plans.append((q,indices,candidates,evidence))
    encoder=SentenceTransformer(MODEL)
    vectors=np.asarray(encoder.encode([c.text for c in chunks],normalize_embeddings=True))
    reranker=CrossEncoder(RERANKER,max_length=512)
    results=[]; rankings=[]
    for q,indices,candidates,evidence in plans:
        text=q['question']; start=perf_counter()
        query=np.asarray(encoder.encode(text,normalize_embeddings=True))
        embed_ms=(perf_counter()-start)*1000
        start=perf_counter(); cosine=vectors[indices]@query
        vec=list(map(int,np.argsort(-cosine,kind='stable'))); vec_ms=(perf_counter()-start)*1000
        start=perf_counter(); tokens=tokenize(text)
        corpus_tokens=[tokenize(c.text) for c in candidates]
        bm=BM25Okapi(corpus_tokens); lex_scores=bm.get_scores(tokens)
        lex=list(map(int,np.argsort(-lex_scores,kind='stable'))); bm_ms=(perf_counter()-start)*1000
        # Preserva candidatos com correspondência lexical mesmo se IDF negativo.
        # Sem correspondência lexical, não há contribuição BM25 para RRF.
        matching=[i for i in lex if set(tokens)&set(corpus_tokens[i])]
        start=perf_counter(); hybrid=fuse(vec,matching); fusion_ms=(perf_counter()-start)*1000
        start=perf_counter(); head=hybrid[:POOL]
        ce=np.asarray(reranker.predict([(text,candidates[i].text) for i in head],batch_size=8,show_progress_bar=False)).reshape(-1)
        assert len(ce)==len(head) and np.isfinite(ce).all()
        ce_scores=dict(zip(head,map(float,ce)))
        reranked=sorted(head,key=lambda i:-ce_scores[i]); rerank_ms=(perf_counter()-start)*1000
        for method,rank,elapsed,extra in [('vector',vec,embed_ms+vec_ms,0),('bm25',lex,bm_ms,0),('hybrid_rrf',hybrid,embed_ms+vec_ms+bm_ms+fusion_ms,0),('hybrid_rerank',reranked,embed_ms+vec_ms+bm_ms+fusion_ms+rerank_ms,rerank_ms)]:
            results.append(dict(question_id=q['id'],question=text,kind=q['kind'],method=method,eligible=len(candidates),answerable=bool(evidence),**metrics(rank,evidence),stage_ms=round(elapsed,2),rerank_ms=round(extra,2)))
            relevant=set().union(*evidence) if evidence else set()
            for pos,i in enumerate(rank[:POOL],1):
                c=candidates[i]
                rankings.append(dict(question_id=q['id'],method=method,position=pos,document_id=c.document_id,chunk_id=c.id,relevant=i in relevant,cosine=float(cosine[i]),bm25=float(lex_scores[i]),cross_encoder=ce_scores.get(i,''),text=c.text))
    print('\n=== BENCHMARK V3 ===')
    for method in ('vector','bm25','hybrid_rrf','hybrid_rerank'):
        rows=[r for r in results if r['method']==method and r['answerable']]
        keys=tuple(metrics([], [{0}]))
        print(method, '| n=',len(rows),'|',' | '.join(f'{k}={mean(r[k] for r in rows):.3f}' for k in keys),f"| stage_ms={mean(r['stage_ms'] for r in rows):.1f} | rerank_ms={mean(r['rerank_ms'] for r in rows):.1f}")
    print('\n=== SEM RESPOSTA (diagnóstico; sem limiar de abstencao) ===')
    for q in questions:
        if not q['evidence']:
            row=next(r for r in rankings if r['question_id']==q['id'] and r['method']=='hybrid_rerank' and r['position']==1)
            print(q['id'],q['question'],'| top1:',row['document_id'],'| CE:',round(row['cross_encoder'],3))
    write_csv('benchmark_v3_metrics.csv',results); write_csv('benchmark_v3_rankings.csv',rankings)
    print('Latencias parciais; excluem carga dos modelos, filtros, E/S e geracao. Corpus sintetico e sem autenticacao real.')

if __name__=='__main__':
    main()
