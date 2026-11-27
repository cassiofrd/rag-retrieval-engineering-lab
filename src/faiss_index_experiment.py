"""Indice FAISS local, escopo por ACL antes da busca e comparacao exata com NumPy.

Executar: python -m src.faiss_index_experiment [--rebuild]
Requer: python -m pip install faiss-cpu
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from src.embedding_models_experiment import MODELS, eligible_indices, prepare_frozen_chunks
from src.semantic_threshold_experiment import ROOT, GROUPS, snapshot_manuals, evidence_sets, metrics

E5 = MODELS['e5_small']
BASELINE = MODELS['baseline']
INDEX_DIR = ROOT / 'experiments' / 'faiss_e5_semantic015'
TOP_K = 10


def normalize(vectors):
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] == 0 or not np.isfinite(arr).all():
        raise ValueError('Esperado array float32 2D finito e nao vazio por vetor')
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError('Embedding com norma zero')
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def ordered_numpy(matrix, query, k):
    """Comparacao exata, com desempate estavel pelo indice de linha."""
    scores = np.asarray(matrix, dtype=np.float32) @ np.asarray(query, dtype=np.float32)
    return [int(i) for i in np.argsort(-scores, kind='stable')[:k]]


def search_scope(vectors, query, allowed, k, faiss_module=None):
    """Busca exata SOMENTE nos vetores elegiveis; retorna indices globais.

    `allowed` deve vir de uma politica de acesso confiavel e executada no backend.
    Se omitida, recusa a consulta para evitar busca global acidental.
    """
    if allowed is None:
        raise ValueError('Escopo ACL obrigatorio')
    allowed = list(allowed)
    if len(set(allowed)) != len(allowed) or any(i < 0 or i >= len(vectors) for i in allowed):
        raise ValueError('Indices de ACL invalidos')
    if not allowed or k < 1:
        return []
    import faiss
    faiss_module = faiss if faiss_module is None else faiss_module
    subset = np.ascontiguousarray(vectors[allowed], dtype=np.float32)
    q = np.asarray(query, dtype=np.float32).reshape(1, -1)
    if q.shape[1] != subset.shape[1]:
        raise ValueError('Dimensoes de consulta e indice diferentes')
    index = faiss_module.IndexFlatIP(subset.shape[1])
    index.add(subset)
    similarities, positions = index.search(q, min(k, len(allowed)))
    # FAISS e NumPy podem desempatar de maneira diferente; ordenacao deterministica.
    valid = [(int(pos), float(score)) for pos, score in zip(positions[0], similarities[0]) if pos >= 0]
    valid.sort(key=lambda x: (-x[1], x[0]))
    return [allowed[pos] for pos, _ in valid]


def manifest_records(chunks, lookup):
    return [dict(row=i, chunk_id=c.id, document_id=c.document_id,
                 as_of=int(lookup[c.document_id]['as_of']),
                 allowed_groups=sorted(lookup[c.document_id]['allowed_groups']),
                 text_sha256=hashlib.sha256(c.text.encode('utf-8')).hexdigest())
            for i, c in enumerate(chunks)]


def manifest_hash(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def persist(index_dir, vectors, records):
    """Cria arquivos locais; nao carregar artefatos de origem nao confiavel."""
    import faiss
    directory = Path(index_dir)
    directory.mkdir(parents=True, exist_ok=True)
    matrix = normalize(vectors)
    if len(matrix) != len(records):
        raise ValueError('Quantidade de vetores e registros diverge')
    if [r['row'] for r in records] != list(range(len(records))):
        raise ValueError('Manifesto fora de ordem')
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    # NPY e utilizado para reconstruir subindices autorizados, nao como cache de permissoes.
    np.save(directory / 'vectors.npy', matrix, allow_pickle=False)
    faiss.write_index(index, str(directory / 'global.faiss'))
    meta = dict(schema_version=1, model=E5.model_id,
                document_prefix=E5.document_prefix, query_prefix=E5.query_prefix,
                chunking='semantic_015', dims=int(matrix.shape[1]), rows=len(matrix),
                records=records, records_sha256=manifest_hash(records),
                vectors_sha256=hashlib.sha256(matrix.tobytes()).hexdigest())
    (directory / 'manifest.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return index


def load(index_dir, expected_records):
    import faiss
    directory = Path(index_dir)
    meta = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if meta.get('schema_version') != 1 or meta.get('model') != E5.model_id or meta.get('chunking') != 'semantic_015':
        raise ValueError('Indice de modelo/estrategia diferente: execute --rebuild')
    if meta.get('document_prefix') != E5.document_prefix or meta.get('query_prefix') != E5.query_prefix:
        raise ValueError('Prefixos E5 divergentes: execute --rebuild')
    if meta.get('records_sha256') != manifest_hash(expected_records) or meta.get('records') != expected_records:
        raise ValueError('Corpus/ACL/metadata mudou: execute --rebuild')
    vectors = np.load(directory / 'vectors.npy', allow_pickle=False)
    if vectors.dtype != np.float32 or vectors.ndim != 2 or vectors.shape != (meta['rows'], meta['dims']):
        raise ValueError('Vetores persistidos invalidos')
    if hashlib.sha256(vectors.tobytes()).hexdigest() != meta['vectors_sha256']:
        raise ValueError('Vetores modificados: execute --rebuild')
    index = faiss.read_index(str(directory / 'global.faiss'))
    if index.ntotal != len(vectors) or index.d != vectors.shape[1]:
        raise ValueError('Indice FAISS divergente dos vetores')
    # IndexFlatIP deve reproduzir exatamente os embeddings persistidos.
    reconstructed = np.vstack([index.reconstruct(i) for i in range(index.ntotal)])
    if not np.allclose(reconstructed, vectors, atol=1e-6, rtol=0):
        raise ValueError('Conteudo do arquivo FAISS diverge do manifesto')
    return index, vectors


def save_csv(filename, rows):
    if not rows:
        return
    path = ROOT / 'experiments' / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('CSV:', path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true', help='Recriar embeddings e indice')
    args = parser.parse_args(argv)
    try:
        import faiss
    except ImportError as e:
        raise SystemExit('FAISS ausente. Instale: python -m pip install faiss-cpu') from e
    from sentence_transformers import SentenceTransformer

    corpus = json.loads((ROOT / 'data/corpus_v3.json').read_text(encoding='utf-8'))
    evaluation = json.loads((ROOT / 'data/evaluation_v3.json').read_text(encoding='utf-8'))
    manuals, questions = snapshot_manuals(corpus, evaluation)
    lookup = {d['document_id']: d for d in manuals}
    baseline = SentenceTransformer(BASELINE.model_id)
    chunks = prepare_frozen_chunks(manuals, baseline)
    records = manifest_records(chunks, lookup)
    print(f'Corpus: {len(corpus)} docs -> {len(manuals)} manuais; {len(chunks)} chunks; {len(questions)} perguntas')
    if args.rebuild or not all((INDEX_DIR / p).is_file() for p in ('global.faiss', 'vectors.npy', 'manifest.json')):
        encoder = SentenceTransformer(E5.model_id)
        start = perf_counter()
        vectors = normalize(encoder.encode([E5.document_prefix + c.text for c in chunks],
                                           normalize_embeddings=True, show_progress_bar=False))
        encoding_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        persist(INDEX_DIR, vectors, records)
        index_ms = (perf_counter() - start) * 1000
        print(f'Indice criado: docs_encoding_ms={encoding_ms:.1f} persist_ms={index_ms:.1f}')
    else:
        print('Reutilizando indice persistido; validando manifesto e vetores...')
        encoder = SentenceTransformer(E5.model_id)
    _, vectors = load(INDEX_DIR, records)
    print(f'Indice validado: {len(vectors)} vetores x {vectors.shape[1]}D')

    results, samples = [], []
    changed = 0
    for q in questions:
        allowed = eligible_indices(chunks, lookup, q['as_of'], GROUPS)
        if not allowed:
            raise ValueError(f'Nenhum documento autorizado para {q["id"]}')
        local_chunks = [chunks[i] for i in allowed]
        evidence = evidence_sets(local_chunks, q)
        if any(not group for group in evidence):
            raise ValueError(f'Evidencia ausente antes do teste para {q["id"]}')
        qvector = normalize(encoder.encode([E5.query_prefix + q['question']],
                                           normalize_embeddings=True, show_progress_bar=False))[0]
        start = perf_counter()
        local_numpy = ordered_numpy(vectors[allowed], qvector, TOP_K)
        np_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        global_faiss = search_scope(vectors, qvector, allowed, TOP_K, faiss)
        faiss_ms = (perf_counter() - start) * 1000
        local_faiss = [allowed.index(i) for i in global_faiss]
        identical = local_numpy == local_faiss
        changed += int(not identical)
        for method, ranking in [('numpy', local_numpy), ('faiss', local_faiss)]:
            m = metrics(ranking, evidence)
            results.append(dict(question_id=q['id'], answerable=bool(evidence), method=method,
                                eligible=len(allowed), identical_ranking=identical,
                                search_ms=np_ms if method == 'numpy' else faiss_ms,
                                **m))
        samples.append(dict(question_id=q['id'], as_of=q['as_of'], eligible=len(allowed),
                            numpy_chunk_ids='|'.join(local_chunks[i].id for i in local_numpy),
                            faiss_chunk_ids='|'.join(local_chunks[i].id for i in local_faiss),
                            identical=identical))
    save_csv('faiss_comparison.csv', results)
    save_csv('faiss_rankings.csv', samples)
    print('\n=== FAISS x NUMPY (30 respondiveis, sem reranker) ===')
    for method in ('numpy', 'faiss'):
        rows = [r for r in results if r['method'] == method and r['answerable']]
        print(f'{method:6s} n={len(rows)} | Hit@1={mean(r["Hit@1"] for r in rows):.3f} '
              f'| AllEvidence@3={mean(r["AllEvidence@3"] for r in rows):.3f} '
              f'| AllEvidence@10={mean(r["AllEvidence@10"] for r in rows):.3f} '
              f'| MRR@10={mean(r["MRR@10"] for r in rows):.3f} '
              f'| busca_media_ms={mean(r["search_ms"] for r in rows):.3f}')
    print(f'Rankings Top {TOP_K} diferentes: {changed}/{len(questions)}')
    print('ATENCAO: criacao de subindice FAISS por consulta adiciona overhead; corpus pequeno nao prova ganho de velocidade.')
    print('ACL e snapshot sao SIMULADOS; autenticacao real nao foi implementada.')
    print('O indice global persistido serve a demonstracao de armazenamento; buscas retornadas usam subindices autorizados.')
    if changed:
        print('Diferencas podem resultar de empates ou precisao float32; inspecione faiss_rankings.csv.')


if __name__ == '__main__':
    main()
