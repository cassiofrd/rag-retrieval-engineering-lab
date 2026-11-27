"""Laboratorio: ACL por documento + filtro de versao antes da recuperacao.

Executar: python -m src.document_acl_experiment
Este codigo SIMULA perfis confiaveis e nao autentica usuarios reais.
"""

import csv
import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.hybrid_retrieval_experiment import (
    CHUNK_OVERLAP, CHUNK_SIZE, MODEL_NAME, TOP_K,
    bm25_ranking, hybrid_ranking, load_data, tokenize, vector_ranking,
)
from src.metadata_filter_experiment import allowed as version_allowed
from src.metadata_filter_experiment import load_policy as load_version_policy
from src.pipeline import make_chunks

ROOT = Path(__file__).resolve().parent.parent
ACL_FILE = ROOT / "data" / "document_acl_policy.json"
QUERY_SCOPE_FILE = ROOT / "data" / "access_policy.json"
OUT_FILE = ROOT / "experiments" / "document_acl_results.csv"
METHODS = ("vector", "bm25", "hybrid_rrf")


def load_acl():
    policy = json.loads(ACL_FILE.read_text(encoding="utf-8"))
    if not isinstance(policy.get("profiles"), dict) or not isinstance(policy.get("documents"), dict):
        raise ValueError("Politica ACL sem profiles ou documents.")
    return policy


def is_authorized(document_id, profile, policy):
    """Deny by default: exige perfil conhecido, grupos e ACL explicita."""
    person = policy["profiles"].get(profile)
    acl = policy["documents"].get(document_id)
    if not isinstance(person, dict) or not isinstance(acl, dict):
        return False
    groups = person.get("groups")
    allowed = acl.get("allowed_groups")
    if not isinstance(groups, list) or not isinstance(allowed, list):
        return False
    if not all(isinstance(g, str) for g in groups + allowed):
        return False
    return bool(set(groups) & set(allowed))


def eligible_chunks(chunks, profile, question, acl, versions, query_scopes):
    """A ACL e a versao atuam ANTES da classificacao/ranking."""
    scope = query_scopes.get(question)
    if not isinstance(scope, dict) or not isinstance(scope.get("department"), str):
        return []  # pergunta sem escopo definido: negacao por padrao
    department = scope["department"]
    return [i for i, chunk in enumerate(chunks)
            if chunk.metadata.get("department") == department
            and is_authorized(chunk.document_id, profile, acl)
            and version_allowed(chunk, question, versions)]


def make_rankings(candidates, vectors, query_vector, text):
    bm25 = BM25Okapi([tokenize(c.text) for c in candidates])
    vec = vector_ranking(vectors, query_vector)
    lexical, lexical_scores = bm25_ranking(bm25, text)
    hybrid = hybrid_ranking(vec, lexical, lexical_scores, len(candidates))
    return {"vector": vec, "bm25": lexical, "hybrid_rrf": hybrid}


def save_results(rows):
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "profile", "question", "method", "status", "eligible_chunks",
            "rank", "document_id", "version", "classification", "text",
        ])
        writer.writeheader()
        writer.writerows(rows)


def main():
    docs, questions = load_data()
    versions = load_version_policy(docs, questions)
    acl = load_acl()
    scopes = json.loads(QUERY_SCOPE_FILE.read_text(encoding="utf-8"))["query_scope"]
    chunks = [c for doc in docs for c in make_chunks(
        doc, "recursive", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)]
    if len({c.id for c in chunks}) != len(chunks):
        raise ValueError("Chunk IDs duplicados.")

    print(f"Corpus: {len(docs)} documentos, {len(chunks)} chunks")
    print("Carregando modelo local de embeddings...")
    model = SentenceTransformer(MODEL_NAME)
    vectors = np.asarray(model.encode([c.text for c in chunks], normalize_embeddings=True))
    query_vectors = np.asarray(model.encode(
        [q["question"] for q in questions], normalize_embeddings=True))

    rows = []
    print("\n=== RESULTADOS POR PERFIL ===")
    for profile in acl["profiles"]:
        permitidas, negadas = 0, 0
        for question, query_vector in zip(questions, query_vectors):
            text = question["question"]
            idx = eligible_chunks(chunks, profile, text, acl, versions, scopes)
            if not idx:
                negadas += 1
                rows.append({"profile": profile, "question": text,
                             "method": "-", "status": "DENIED", "eligible_chunks": 0,
                             "rank": "", "document_id": "", "version": "",
                             "classification": "", "text": ""})
                continue
            permitidas += 1
            candidates = [chunks[i] for i in idx]
            rankings = make_rankings(candidates, vectors[idx], query_vector, text)
            for method in METHODS:
                for rank, candidate_idx in enumerate(rankings[method][:TOP_K], start=1):
                    c = candidates[candidate_idx]
                    # Invariante: NENHUM registro retornado pode violar ACL/versao.
                    if not is_authorized(c.document_id, profile, acl):
                        raise AssertionError("VAZAMENTO DE DOCUMENTO NAO AUTORIZADO")
                    if c.metadata.get("department") != scopes[text]["department"]:
                        raise AssertionError("DEPARTAMENTO FORA DO ESCOPO")
                    if not version_allowed(c, text, versions):
                        raise AssertionError("VERSAO NAO PERMITIDA")
                    rows.append({"profile": profile, "question": text,
                                 "method": method, "status": "ALLOWED",
                                 "eligible_chunks": len(candidates), "rank": rank,
                                 "document_id": c.document_id,
                                 "version": c.metadata["version"],
                                 "classification": acl["documents"][c.document_id]["classification"],
                                 "text": c.text})
        print(f"{profile}: {permitidas} consultas com candidatos autorizados; "
              f"{negadas} sem candidatos (DENIED)")
    save_results(rows)
    print(f"\nCSV de rankings e negacoes: {OUT_FILE}")
    print("ATENCAO: perfil definido pelo codigo, nao autenticado. "
          "Nao usar como autorizacao de producao.")


if __name__ == "__main__":
    main()
