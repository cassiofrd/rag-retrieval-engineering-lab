"""Laboratorio: politica de versoes + autorizacao simulada por departamento.

Execucao: python -m src.access_control_experiment
Nao autentica usuarios reais e nao consulta Azure ou um banco vetorial.
"""

import csv
import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.hybrid_retrieval_experiment import (
    CHUNK_OVERLAP, CHUNK_SIZE, METRICS, MODEL_NAME, TOP_K,
    bm25_ranking, evidence_sets, hybrid_ranking, load_data,
    metrics_for_ranking, tokenize, vector_ranking,
)
from src.metadata_filter_experiment import allowed as version_allowed
from src.metadata_filter_experiment import load_policy
from src.pipeline import make_chunks

ROOT = Path(__file__).resolve().parent.parent
ACCESS_POLICY_FILE = ROOT / "data" / "access_policy.json"
METRICS_FILE = ROOT / "experiments" / "access_control_metrics.csv"
RANKING_FILE = ROOT / "experiments" / "access_control_rankings.csv"
METHODS = ("vector", "bm25", "hybrid_rrf")


def read_access_policy(documents, questions):
    policy = json.loads(ACCESS_POLICY_FILE.read_text(encoding="utf-8"))
    departments = {doc.department for doc in documents}
    profiles = policy["profiles"]
    scopes = policy["query_scope"]
    if not profiles:
        raise ValueError("Nenhum perfil configurado.")
    if set(scopes) != {q["question"] for q in questions}:
        raise ValueError("Toda pergunta de teste deve ter um escopo explicito.")
    for name, profile in profiles.items():
        permitted = profile["departments"]
        if not permitted or not set(permitted) <= departments:
            raise ValueError(f"Departamentos invalidos para {name}")
    for question, scope in scopes.items():
        if scope["department"] not in departments:
            raise ValueError(f"Departamento desconhecido no escopo: {question}")
    return policy


def authorize(profile, question_text, access_policy):
    """Politica simulada, aplicada no backend e SEM usar o gabarito."""
    scope = access_policy["query_scope"].get(question_text)
    if scope is None:  # regra fail-closed para consultas nao cadastradas
        return False, None
    allowed_departments = set(access_policy["profiles"][profile]["departments"])
    return scope["department"] in allowed_departments, scope["department"]


def select_candidates(chunks, vectors, question_text, department, version_policy):
    """Aplica ambos os filtros ANTES de calcular os rankings."""
    selected = [
        i for i, chunk in enumerate(chunks)
        if chunk.metadata["department"] == department
        and version_allowed(chunk, question_text, version_policy)
    ]
    if not selected:
        raise ValueError(f"Nenhum chunk elegivel para consulta autorizada: {question_text}")
    return [chunks[i] for i in selected], vectors[selected]


def rank_candidates(candidates, candidate_vectors, query_vector, question_text):
    bm25 = BM25Okapi([tokenize(c.text) for c in candidates])
    vector = vector_ranking(candidate_vectors, query_vector)
    lexical, lexical_scores = bm25_ranking(bm25, question_text)
    hybrid = hybrid_ranking(vector, lexical, lexical_scores, len(candidates))
    return {"vector": vector, "bm25": lexical, "hybrid_rrf": hybrid}


def save_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    documents, questions = load_data()
    version_policy = load_policy(documents, questions)
    access_policy = read_access_policy(documents, questions)
    chunks = [
        chunk
        for document in documents
        for chunk in make_chunks(
            document, "recursive", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
    ]
    print(f"Corpus: {len(documents)} documentos, {len(questions)} perguntas, {len(chunks)} chunks")
    print("Carregando modelo local de embeddings...")
    model = SentenceTransformer(MODEL_NAME)
    vectors = np.asarray(model.encode([c.text for c in chunks], normalize_embeddings=True))
    query_vectors = np.asarray(model.encode(
        [q["question"] for q in questions], normalize_embeddings=True
    ))
    results = []
    rank_rows = []
    denied_count = 0
    permitted_count = 0
    for profile in access_policy["profiles"]:
        for question, query_vector in zip(questions, query_vectors):
            text = question["question"]
            is_allowed, department = authorize(profile, text, access_policy)
            if not is_allowed:
                denied_count += 1
                # Nao gera ranking, embedding adicional nem retorna trechos.
                results.append({"profile": profile, "question": text,
                                "status": "DENIED", "method": "-", "candidates": 0,
                                **{metric: "" for metric in METRICS}})
                continue
            permitted_count += 1
            subset, subset_vectors = select_candidates(
                chunks, vectors, text, department, version_policy
            )
            # O gabarito so e consultado DEPOIS da autorizacao para medir qualidade.
            evidence = evidence_sets(chunks, question)
            token_counts = [
                len(model.tokenizer.encode(c.text, add_special_tokens=False))
                for c in subset
            ]
            rankings = rank_candidates(subset, subset_vectors, query_vector, text)
            for method in METHODS:
                ranking = rankings[method]
                # Falha explicita se qualquer trecho de outro departamento vazar.
                if any(subset[i].metadata["department"] != department for i in ranking):
                    raise AssertionError("Falha no filtro: departamento fora do escopo.")
                values = metrics_for_ranking(ranking, subset, evidence, token_counts)
                results.append({"profile": profile, "question": text,
                                "status": "ALLOWED", "method": method,
                                "candidates": len(subset), **values})
                for pos, i in enumerate(ranking[:TOP_K], start=1):
                    chunk = subset[i]
                    rank_rows.append({
                        "profile": profile, "question": text, "method": method,
                        "position": pos, "document_id": chunk.document_id,
                        "department": chunk.metadata["department"],
                        "version": chunk.metadata["version"], "text": chunk.text,
                    })
    save_csv(METRICS_FILE, results,
             ["profile", "question", "status", "method", "candidates", *METRICS])
    save_csv(RANKING_FILE, rank_rows,
             ["profile", "question", "method", "position", "document_id",
              "department", "version", "text"])
    print("\n=== RESULTADOS POR PERFIL ===")
    for profile in access_policy["profiles"]:
        group = [r for r in results if r["profile"] == profile]
        granted = [r for r in group if r["status"] == "ALLOWED"]
        denied = sum(r["status"] == "DENIED" for r in group)
        print(f"\n{profile}: {len(granted)//len(METHODS)} consultas autorizadas; {denied} negadas")
        for method in METHODS:
            subset = [r for r in granted if r["method"] == method]
            if subset:
                print(f"  {method:10s}: " + " | ".join(
                    f"{metric}={np.mean([r[metric] for r in subset]):.3f}"
                    for metric in ("Hit@1", "AllEvidence@3", "MRR")
                ))
    print(f"\nTotal: {permitted_count} consultas permitidas; {denied_count} negadas")
    print(f"Metricas e negacoes: {METRICS_FILE}")
    print(f"Rankings permitidos: {RANKING_FILE}")
    print("IMPORTANTE: apenas simulacao. O perfil foi escolhido em codigo, nao autenticado.")


if __name__ == "__main__":
    main()
