"""Compare flat context with parent expansion, using the V3 snapshot manuals."""
import json
from collections import defaultdict
from hashlib import sha256
from statistics import mean
from time import perf_counter
from src.pipeline import Chunk
from src.semantic_threshold_experiment import (
    ROOT, MODEL, RERANKER, GROUPS, POOL, snapshot_manuals, build_chunks,
    evidence_sets, metrics, write_csv, rerank_pool, coverage_at_pool,
)

PARENT_LIMITS = (400, 600)
FINAL_K = 3


def build_parents(children, manuals, max_chars):
    """Group consecutive, nonoverlapping semantic children within one manual."""
    by_doc = defaultdict(list)
    for child in children:
        by_doc[child.document_id].append(child)
    parents, links = {}, {}
    for doc_id, group in by_doc.items():
        doc = manuals[doc_id]
        group.sort(key=lambda c: c.metadata['chunk_index'])
        batch = []
        def flush():
            if not batch:
                return
            text = ' '.join(c.text for c in batch)
            pid = sha256(f'{doc_id}|parent|{max_chars}|{batch[0].id}'.encode()).hexdigest()[:24]
            parents[pid] = Chunk(pid, doc_id, text, dict(
                version=doc['version'], department=doc['department'],
                as_of=doc['as_of'], allowed_groups=list(doc['allowed_groups']),
                child_ids=[c.id for c in batch], content_hash=sha256(text.encode()).hexdigest()))
            for c in batch:
                if c.id in links:
                    raise ValueError('Duplicate child ID')
                links[c.id] = pid
        for child in group:
            if len(child.text) > max_chars:
                raise ValueError('Parent limit smaller than child')
            if batch and len(' '.join(c.text for c in batch))+1+len(child.text)>max_chars:
                flush(); batch = []
            batch.append(child)
        flush()
    return parents, links


def authorized(doc, year, groups):
    return doc.get('as_of') == year and bool(set(groups) & set(doc.get('allowed_groups', [])))


def expand_context(selected, parents, links, manuals, year, groups):
    """No backfill: expand the SAME top 3 children, deduplicate, recheck ACL."""
    result, seen = [], set()
    for child in selected:
        parent = parents[links[child.id]]
        if (parent.document_id != child.document_id or child.id not in parent.metadata['child_ids']
            or child.text not in parent.text
            or not authorized(manuals[child.document_id], year, groups)
            or not authorized(parent.metadata, year, groups)
            or set(parent.metadata['allowed_groups']) != set(manuals[child.document_id]['allowed_groups'])
            or parent.metadata['version'] != manuals[child.document_id]['version']):
            raise PermissionError('Invalid parent scope or authorization')
        if parent.id not in seen:
            result.append(parent); seen.add(parent.id)
    return result


def context_metrics(context, question):
    evidence = evidence_sets(context, question)
    return metrics(list(range(len(context))), evidence)


def main():
    import numpy as np
    from sentence_transformers import SentenceTransformer, CrossEncoder
    docs = json.loads((ROOT/'data/corpus_v3.json').read_text(encoding='utf-8'))
    original = json.loads((ROOT/'data/evaluation_v3.json').read_text(encoding='utf-8'))
    manuals, questions = snapshot_manuals(docs, original)
    lookup = {d['document_id']: d for d in manuals}
    print(f'{len(docs)} documentos -> {len(manuals)} manuais; {len(questions)} perguntas')
    encoder = SentenceTransformer(MODEL)
    ce = CrossEncoder(RERANKER, max_length=512)
    def predict(pairs):
        return np.asarray(ce.predict(pairs, batch_size=8, show_progress_bar=False)).reshape(-1)
    def tokens(text):
        return len(encoder.tokenizer.encode(text, add_special_tokens=False, truncation=False))
    encoder.encode('Aquecimento', normalize_embeddings=True)
    predict([('Aquecimento', 'Texto sintetico')])
    prepared, index_rows, parent_rows = {}, [], []
    for strategy in ('recursive_50', 'semantic_015'):
        start = perf_counter(); chunks, _ = build_chunks(manuals, strategy, encoder)
        split_ms = (perf_counter()-start)*1000
        start = perf_counter(); vectors = np.asarray(encoder.encode([c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False))
        embedding_ms = (perf_counter()-start)*1000
        prepared[strategy] = chunks, vectors
        index_rows.append(dict(config=strategy, indexed_vectors=len(chunks), stored_parents=0,
            parent_tokens=0, child_tokens=sum(tokens(c.text) for c in chunks), split_ms=split_ms,
            embedding_ms=embedding_ms, parent_build_ms=0))
    children = prepared['semantic_015'][0]
    stores = {}
    for limit in PARENT_LIMITS:
        start = perf_counter(); parents, links = build_parents(children, lookup, limit)
        elapsed = (perf_counter()-start)*1000
        stores[limit] = parents, links
        base = index_rows[1]
        index_rows.append(dict(base, config=f'parent_{limit}', stored_parents=len(parents),
            parent_tokens=sum(tokens(p.text) for p in parents.values()), parent_build_ms=elapsed))
        parent_rows.extend(dict(config=f'parent_{limit}', parent_id=p.id, document_id=p.document_id,
            child_ids=';'.join(p.metadata['child_ids']), chars=len(p.text), tokens=tokens(p.text), text=p.text) for p in parents.values())
    rows, contexts = [], []
    for qi, q in enumerate(questions):
        start = perf_counter(); query = np.asarray(encoder.encode(q['question'], normalize_embeddings=True))
        query_ms = (perf_counter()-start)*1000
        order = list(prepared) if qi%2==0 else list(reversed(prepared))
        for strategy in order:
            chunks, vectors = prepared[strategy]
            idx = [i for i,c in enumerate(chunks) if authorized(lookup[c.document_id], q['as_of'], GROUPS)]
            candidates = [chunks[i] for i in idx]
            start = perf_counter(); cosine = vectors[idx]@query
            pool = list(map(int,np.argsort(-cosine,kind='stable')))[:POOL]
            retrieve_ms = query_ms+(perf_counter()-start)*1000
            rank, scores, rerank_ms = rerank_pool(q['question'],candidates,pool,predict)
            selected = [candidates[i] for i in rank[:FINAL_K]]
            ev = evidence_sets(candidates,q)
            child_metrics = context_metrics(selected,q)
            options = [(strategy,selected,0.0)]
            if strategy=='semantic_015':
                for limit,(parents,links) in stores.items():
                    start=perf_counter(); context=expand_context(selected,parents,links,lookup,q['as_of'],GROUPS)
                    options.append((f'parent_{limit}',context,(perf_counter()-start)*1000))
            for config,context,expand_ms in options:
                m=context_metrics(context,q)
                rows.append(dict(config=config, question_id=q['id'], answerable=bool(ev),
                    candidate_child_all_evidence=coverage_at_pool(pool,ev),
                    child_all_evidence=child_metrics['AllEvidence@3'], child_hit1=child_metrics['Hit@1'],
                    context_hit1=m['Hit@1'], context_hit3=m['Hit@3'], context_all_evidence=m['AllEvidence@3'],
                    context_evidence_coverage=m['EvidenceCoverage@3'], context_items=len(context),
                    context_tokens=sum(tokens(c.text) for c in context),
                    stage_ms=retrieve_ms+rerank_ms+expand_ms, rerank_ms=rerank_ms, expansion_ms=expand_ms))
                for pos,c in enumerate(context,1):
                    contexts.append(dict(config=config,question_id=q['id'],position=pos,document_id=c.document_id,
                        context_id=c.id, selected_child_ids=';'.join(x.id for x in selected),
                        source_child_ids=';'.join(c.metadata.get('child_ids',[c.id])),text=c.text))
    print('\n=== INDEXACAO ===')
    for r in index_rows:
        print(r['config'], ' | '.join(f'{k}={v:.2f}' for k,v in r.items() if k!='config'))
    print('\n=== PARENT-CHILD: COMPARACAO ===')
    keys=('candidate_child_all_evidence','child_all_evidence','child_hit1','context_hit1','context_hit3',
        'context_all_evidence','context_evidence_coverage','context_items','context_tokens','stage_ms','expansion_ms')
    for config in ('recursive_50','semantic_015',*(f'parent_{n}' for n in PARENT_LIMITS)):
        group=[r for r in rows if r['config']==config and r['answerable']]
        print(f'{config:14} n={len(group)} | '+' | '.join(f'{k}={mean(r[k] for r in group):.3f}' for k in keys))
    for name,data in [('parent_child_index.csv',index_rows),('parent_child_metrics.csv',rows),
                      ('parent_child_contexts.csv',contexts),('parent_child_parents.csv',parent_rows)]:
        write_csv(name,data)
    print('Sem geracao/abstencao; 4 perguntas sem resposta registradas no CSV, excluidas das medias; ACL simulada; latencias parciais e tokens do encoder.')

if __name__=='__main__':
    main()
