"""Laboratorio local: reranking APOS filtros de ACL e versao.

Executar: python -m src.reranking_experiment
Nao autentica usuarios reais nem oferece seguranca de producao.
"""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.document_acl_experiment import eligible_chunks, load_acl, make_rankings
from src.hybrid_retrieval_experiment import (
    CHUNK_OVERLAP, CHUNK_SIZE, MODEL_NAME, evidence_sets, load_data,
)
from src.metadata_filter_experiment import load_policy as load_version_policy
from src.pipeline import make_chunks

ROOT = Path(__file__).resolve().parent.parent
SCOPES_PATH = ROOT / "data" / "access_policy.json"
METRICS_PATH = ROOT / "experiments" / "reranking_metrics.csv"
RANKINGS_PATH = ROOT / "experiments" / "reranking_rankings.csv"
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
TOP_K = 3
CANDIDATES_N = 10
METHODS = ("vector", "hybrid_rrf")


def rerank_candidates(question, candidates, first_stage, scorer, limit=CANDIDATES_N):
    """Reordena SOMENTE os primeiros candidatos previamente autorizados.

    scorer recebe [(pergunta, texto_do_chunk)] e retorna scores numericos.
    Nao usa gabarito nem metadados de autorizacao para ordenar.
    """
    if not first_stage:
        return [], 0.0
    head = first_stage[:limit]
    pairs = [(question, candidates[i].text) for i in head]
    start = perf_counter()
    scores = np.asarray(scorer(pairs), dtype=float).reshape(-1)
    elapsed_ms = (perf_counter() - start) * 1000
    if len(scores) != len(head) or not np.all(np.isfinite(scores)):
        raise ValueError("Reranker retornou scores invalidos.")
    order = sorted(range(len(head)), key=lambda j: (-scores[j], j))
    # O reranker NAO pode introduzir novos candidatos: apenas muda a ordem.
    return [head[j] for j in order] + first_stage[limit:], elapsed_ms


def evaluate(ranking, candidates, evidence):
    """Gabarito por evidencias distintas, com a mesma definicao dos testes v2."""
    top = {candidates[i].id for i in ranking[:TOP_K]}
    covered = sum(bool(top & group) for group in evidence)
    first_id = candidates[ranking[0]].id
    rr = next((1.0 / n for n, i in enumerate(ranking, start=1)
               if any(candidates[i].id in group for group in evidence)), 0.0)
    return {
        "Hit@1": float(any(first_id in group for group in evidence)),
        "AllEvidence@3": float(covered == len(evidence)),
        "EvidenceCoverage@3": covered / len(evidence),
        "MRR": rr,
    }


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    docs, questions = load_data()
    acl = load_acl()
    versions = load_version_policy(docs, questions)
    scopes = json.loads(SCOPES_PATH.read_text(encoding="utf-8"))["query_scope"]
    chunks = [chunk for doc in docs for chunk in make_chunks(
        doc, "recursive", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )]
    if len({c.id for c in chunks}) != len(chunks):
        raise ValueError("IDs de chunk duplicados.")

    print(f"Corpus: {len(docs)} documentos; {len(questions)} perguntas; {len(chunks)} chunks")
    print("Carregando bi-encoder local...")
    encoder = SentenceTransformer(MODEL_NAME)
    vectors = np.asarray(encoder.encode(
        [c.text for c in chunks], normalize_embeddings=True
    ))
    question_vectors = np.asarray(encoder.encode(
        [q["question"] for q in questions], normalize_embeddings=True
    ))
    print("Carregando cross-encoder local (primeira vez: download)...")
    reranker = CrossEncoder(RERANKER_MODEL, max_length=512)

    metrics_rows, ranking_rows = [], []
    print("\n=== COMPARACAO POR PERFIL (SOMENTE CONSULTAS COM EVIDENCIA AUTORIZADA) ===")
    for profile in acl["profiles"]:
        allowed_queries = 0
        skipped = 0
        for q, query_vec in zip(questions, question_vectors):
            text = q["question"]
            eligible_indices = eligible_chunks(chunks, profile, text, acl, versions, scopes)
            if not eligible_indices:
                skipped += 1
                continue
            candidates = [chunks[i] for i in eligible_indices]
            # Construcao de gabarito apenas dentro do conjunto autorizado.
            # Ausencia de evidencias: nao calcular metricas de retrieval.
            try:
                evidence = evidence_sets(candidates, q)
            except ValueError:
                skipped += 1
                continue
            allowed_queries += 1
            rankings = make_rankings(candidates, vectors[eligible_indices], query_vec, text)
            for method in METHODS:
                base = rankings[method]
                reranked, rerank_ms = rerank_candidates(
                    text, candidates, base,
                    lambda pairs: reranker.predict(pairs, batch_size=8,
                                                   show_progress_bar=False),
                )
                if set(reranked) != set(base) or len(reranked) != len(base):
                    raise AssertionError("Reranking alterou conjunto de candidatos")
                for stage, ranking in (("retrieval", base), ("reranked", reranked)):
                    values = evaluate(ranking, candidates, evidence)
                    metrics_rows.append({
                        "profile": profile, "question": text, "method": method,
                        "stage": stage, "rerank_ms": round(rerank_ms, 1) if stage == "reranked" else 0,
                        "eligible_chunks": len(candidates), **values,
                    })
                    for pos, i in enumerate(ranking[:TOP_K], start=1):
                        c = candidates[i]
                        ranking_rows.append({
                            "profile": profile, "question": text, "method": method,
                            "stage": stage, "position": pos,
                            "document_id": c.document_id, "version": c.metadata["version"],
                            "department": c.metadata["department"], "chunk_id": c.id,
                            "text": c.text,
                        })
        print(f"{profile}: {allowed_queries} consultas avaliadas; {skipped} sem evidencia autorizada")

    metrics_cols = ["profile", "question", "method", "stage", "rerank_ms",
                    "eligible_chunks", "Hit@1", "AllEvidence@3", "EvidenceCoverage@3", "MRR"]
    rankings_cols = ["profile", "question", "method", "stage", "position",
                     "document_id", "version", "department", "chunk_id", "text"]
    write_csv(METRICS_PATH, metrics_rows, metrics_cols)
    write_csv(RANKINGS_PATH, ranking_rows, rankings_cols)
    print("\n=== RESUMO (MEDIA SOBRE CONSULTAS AVALIADAS) ===")
    for method in METHODS:
        for stage in ("retrieval", "reranked"):
            rows = [r for r in metrics_rows if r["method"] == method and r["stage"] == stage]
            if not rows:
                continue
            print(f"{method:10} {stage:9} | n={len(rows):2} | " + " | ".join(
                f"{m}={np.mean([r[m] for r in rows]):.3f}"
                for m in ("Hit@1", "AllEvidence@3", "EvidenceCoverage@3", "MRR")
            ) + (f" | rerank_ms={np.mean([r['rerank_ms'] for r in rows]):.1f}" if stage == "reranked" else ""))
    print(f"\nMetricas: {METRICS_PATH}\nRankings: {RANKINGS_PATH}")
    print("Limites: corpus pequeno, gabarito literal e perfis simulados; latencia so do reranker.")


if __name__ == "__main__":
    main()
