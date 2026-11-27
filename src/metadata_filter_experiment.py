"""Experimento local: busca vetorial, BM25 e RRF, com/sem filtro de versão.

Executar da raiz: python -m src.metadata_filter_experiment
Reutiliza corpus_v2.json, evaluation_v2.json e o pipeline já existente.
Não usa Azure nem implementa autenticação de usuário.
"""

import csv
import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.hybrid_retrieval_experiment import (
    MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, METRICS,
    evidence_sets, vector_ranking, bm25_ranking,
    hybrid_ranking, metrics_for_ranking, load_data, tokenize,
)
from src.pipeline import make_chunks

ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = ROOT / "data" / "version_policy.json"
OUTPUT = ROOT / "experiments" / "metadata_filter_comparison.csv"
RANKINGS = ROOT / "experiments" / "metadata_filter_rankings.csv"
METHODS = ("vector", "bm25", "hybrid_rrf")


def family_of(document_id: str) -> str:
    """Convenção válida apenas para este corpus: ENT-2026 -> ENT."""
    return document_id.rsplit("-", 1)[0]


def load_policy(docs, questions):
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    families = policy["families"]
    rules = policy["query_rules"]
    question_texts = {q["question"] for q in questions}
    if not set(rules).issubset(question_texts):
        raise ValueError("Há regras para perguntas que não existem no gabarito.")
    for family, info in families.items():
        matches = [d for d in docs if family_of(d.document_id) == family]
        if not matches or not any(d.version == info["current_version"] for d in matches):
            raise ValueError(f"Versão vigente não encontrada: {family}")
        if any(d.department != info["department"] for d in matches):
            raise ValueError(f"Departamento inconsistente na família {family}")
    for rule in rules.values():
        family = rule["family"]
        if family not in families:
            raise ValueError(f"Família desconhecida: {family}")
        version = families[family]["current_version"] if rule["version"] == "current" else rule["version"]
        if not any(family_of(d.document_id) == family and d.version == version for d in docs):
            raise ValueError(f"Versão não encontrada: {family}/{version}")
    return policy


def allowed(chunk, question_text, policy):
    """Regra demonstrativa: por padrão, exclui versões históricas conhecidas.

    Para consultas históricas explícitas, restringe à família e à versão pedidas.
    Não usa o campo evidence do gabarito para decidir o filtro.
    """
    family = family_of(chunk.document_id)
    rule = policy["query_rules"].get(question_text)
    if rule is not None:
        version = (policy["families"][rule["family"]]["current_version"]
                   if rule["version"] == "current" else rule["version"])
        return family == rule["family"] and chunk.metadata["version"] == version

    info = policy["families"].get(family)
    return info is None or chunk.metadata["version"] == info["current_version"]


def evaluate_subset(chunks, vectors, query_vector, question_text, keep):
    """Filtra candidatos ANTES de calcular os rankings."""
    idx = [i for i, c in enumerate(chunks) if keep(c)]
    if not idx:
        raise ValueError(f"Filtro sem candidatos para: {question_text}")
    subset = [chunks[i] for i in idx]
    v = vectors[idx]
    bm25 = BM25Okapi([tokenize(c.text) for c in subset])
    vec = vector_ranking(v, query_vector)
    lex, scores = bm25_ranking(bm25, question_text)
    hybrid = hybrid_ranking(vec, lex, scores, len(subset))
    return subset, {"vector": vec, "bm25": lex, "hybrid_rrf": hybrid}


def main():
    documents, questions = load_data()
    policy = load_policy(documents, questions)
    chunks = [c for doc in documents for c in make_chunks(
        doc, "recursive", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )]
    print(f"Corpus: {len(documents)} documentos, {len(questions)} perguntas, {len(chunks)} chunks")
    print("Carregando embeddings locais...")
    model = SentenceTransformer(MODEL_NAME)
    vectors = np.asarray(model.encode([c.text for c in chunks], normalize_embeddings=True))
    queries = np.asarray(model.encode([q["question"] for q in questions], normalize_embeddings=True))

    rows = []
    rank_rows = []
    for question, query_vector in zip(questions, queries):
        text = question["question"]
        # Gabarito criado a partir do corpus inteiro, antes dos filtros.
        evidences = evidence_sets(chunks, question)
        for mode in ("baseline", "filtered"):
            keep = (lambda c: True) if mode == "baseline" else (lambda c: allowed(c, text, policy))
            subset, rankings = evaluate_subset(chunks, vectors, query_vector, text, keep)
            # Contagem com o mesmo tokenizer em ambos os modos.
            token_counts = [len(model.tokenizer.encode(c.text, add_special_tokens=False)) for c in subset]
            for method in METHODS:
                ranking = rankings[method]
                # Para avaliação, mapeia evidências de IDs globais para o subset.
                values = metrics_for_ranking(ranking, subset, evidences, token_counts)
                rows.append({"mode": mode, "method": method, "question": text,
                             "candidates": len(subset), **values})
                for pos, i in enumerate(ranking[:TOP_K], start=1):
                    c = subset[i]
                    rank_rows.append({
                        "mode": mode, "method": method, "question": text,
                        "position": pos, "document_id": c.document_id,
                        "version": c.metadata["version"], "department": c.metadata["department"],
                        "evidence": int(any(c.id in ids for ids in evidences)), "text": c.text,
                    })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for path, data in ((OUTPUT, rows), (RANKINGS, rank_rows)):
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    print("\n=== COMPARAÇÃO — SEM FILTRO x COM FILTRO ===")
    for mode in ("baseline", "filtered"):
        for method in METHODS:
            group = [r for r in rows if r["mode"] == mode and r["method"] == method]
            mean = {m: float(np.mean([r[m] for r in group])) for m in METRICS}
            print(f"{mode:8s} {method:10s} " + " | ".join(f"{m}={mean[m]:.3f}" for m in METRICS))
    print(f"\nMétricas por pergunta: {OUTPUT}")
    print(f"Rankings e versões: {RANKINGS}")
    print("Filtros demonstrativos; não substituem autorização nem validam factualidade de respostas.")


if __name__ == "__main__":
    main()
