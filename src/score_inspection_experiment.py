"""Inspeciona scores vetorial, BM25, RRF e Cross-Encoder de chunks autorizados.

Execute: python -m src.score_inspection_experiment
Ou:      python -m src.score_inspection_experiment --profile gestor_corporativo --question 1

O score do Cross-Encoder e um score de relevancia, nao um cosseno.
A avaliacao usa evidencias APENAS para marcar resultados apos o ranking.
"""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.document_acl_experiment import eligible_chunks, load_acl
from src.hybrid_retrieval_experiment import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MODEL_NAME,
    RRF_K,
    evidence_sets,
    load_data,
    tokenize,
)
from src.metadata_filter_experiment import load_policy as load_version_policy
from src.pipeline import make_chunks
from src.reranking_experiment import RERANKER_MODEL

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "score_inspection.csv"
SCOPE_FILE = ROOT / "data" / "access_policy.json"
TOP_N = 10


def stable_ranking(scores):
    """Indices dos scores maiores primeiro, com desempate pela ordem original."""
    scores = np.asarray(scores, dtype=float)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Scores nao finitos")
    return [int(i) for i in np.argsort(-scores, kind="stable")]


def position_map(ranking):
    return {index: position for position, index in enumerate(ranking, 1)}


def rrf_ranking(vector_order, lexical_order, bm25_scores, k=RRF_K):
    """Mesma regra da etapa hibrida: BM25 com score 0 nao contribui.

    Usa TODOS os candidatos elegiveis, assim como o laboratorio atual quando
    o numero de chunks e menor que 20. Empates priorizam a ordem vetorial.
    """
    n = len(vector_order)
    if sorted(vector_order) != list(range(n)) or sorted(lexical_order) != list(range(n)):
        raise ValueError("Rankings invalidos")
    fusion = {i: 1.0 / (k + pos) for pos, i in enumerate(vector_order, 1)}
    lexical_positive = [i for i in lexical_order if bm25_scores[i] > 0]
    for pos, i in enumerate(lexical_positive, 1):
        fusion[i] += 1.0 / (k + pos)
    vpos = position_map(vector_order)
    return sorted(range(n), key=lambda i: (-fusion[i], vpos[i])), fusion


def run(profile, question_index):
    docs, questions = load_data()
    acl = load_acl()
    if profile not in acl["profiles"]:
        raise ValueError(f"Perfil desconhecido: {profile}")
    if not (1 <= question_index <= len(questions)):
        raise ValueError(f"A pergunta deve estar entre 1 e {len(questions)}")
    question = questions[question_index - 1]
    text = question["question"]
    versions = load_version_policy(docs, questions)
    scopes = json.loads(SCOPE_FILE.read_text(encoding="utf-8"))["query_scope"]
    chunks = [c for doc in docs for c in make_chunks(
        doc, "recursive", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )]
    indices = eligible_chunks(chunks, profile, text, acl, versions, scopes)
    print(f"Perfil: {profile}\nPergunta {question_index}: {text}")
    if not indices:
        print("DENIED: nenhum chunk autorizado. Nenhum modelo foi executado.")
        return
    candidates = [chunks[i] for i in indices]
    # As evidencias NAO interferem nos scores ou nos rankings.
    try:
        evidence = evidence_sets(candidates, question)
    except ValueError:
        evidence = []
        print("Aviso: nao ha evidencia completa autorizada no gabarito para esta pergunta.")

    print(f"Candidatos autorizados: {len(candidates)}")
    print("Carregando bi-encoder e Cross-Encoder locais...")
    encoder = SentenceTransformer(MODEL_NAME)
    reranker = CrossEncoder(RERANKER_MODEL, max_length=512)
    vectors = np.asarray(encoder.encode(
        [c.text for c in candidates], normalize_embeddings=True
    ))
    query_vector = np.asarray(encoder.encode(text, normalize_embeddings=True))
    cosine = np.asarray(vectors @ query_vector, dtype=float)

    bm25 = BM25Okapi([tokenize(c.text) for c in candidates])
    bm25_scores = np.asarray(bm25.get_scores(tokenize(text)), dtype=float)
    vector_order = stable_ranking(cosine)
    lexical_order = stable_ranking(bm25_scores)
    hybrid_order, rrf_scores = rrf_ranking(vector_order, lexical_order, bm25_scores)

    # Cross-Encoder recebe APENAS candidatos previamente autorizados.
    pairs = [(text, c.text) for c in candidates]
    start = perf_counter()
    ce_scores = np.asarray(reranker.predict(
        pairs, batch_size=8, show_progress_bar=False
    ), dtype=float).reshape(-1)
    elapsed_ms = (perf_counter() - start) * 1000
    if len(ce_scores) != len(candidates) or not np.all(np.isfinite(ce_scores)):
        raise ValueError("Cross-Encoder retornou scores invalidos")
    ce_order = stable_ranking(ce_scores)
    pv = position_map(vector_order)
    pb = position_map(lexical_order)
    ph = position_map(hybrid_order)
    pc = position_map(ce_order)

    rows = []
    for i, c in enumerate(candidates):
        rows.append({
            "profile": profile,
            "question": text,
            "document_id": c.document_id,
            "version": c.metadata["version"],
            "department": c.metadata["department"],
            "chunk_id": c.id,
            "relevant_evidence": int(any(c.id in group for group in evidence)),
            "cosine_score": round(float(cosine[i]), 6),
            "cosine_rank": pv[i],
            "bm25_score": round(float(bm25_scores[i]), 6),
            "bm25_rank": pb[i],
            "rrf_score": round(float(rrf_scores[i]), 8),
            "rrf_rank": ph[i],
            "cross_encoder_score": round(float(ce_scores[i]), 6),
            "cross_encoder_rank": pc[i],
            "text": c.text,
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["cosine_rank"]))

    for title, order, score in (
        ("VETORIAL (cosseno)", vector_order, cosine),
        ("BM25 (lexical)", lexical_order, bm25_scores),
        ("HIBRIDA (RRF)", hybrid_order, rrf_scores),
        ("CROSS-ENCODER", ce_order, ce_scores),
    ):
        print(f"\n=== TOP {min(TOP_N, len(order))} - {title} ===")
        for pos, i in enumerate(order[:TOP_N], 1):
            c = candidates[i]
            is_relevant = any(c.id in group for group in evidence)
            s = score[i] if not isinstance(score, dict) else score[i]
            preview = " ".join(c.text.split())[:105]
            print(f"{pos:2}. score={s:10.6f} | {'EVIDENCIA' if is_relevant else '         '} "
                  f"| {c.document_id} v{c.metadata['version']} | {preview}")
    print(f"\nTempo do Cross-Encoder: {elapsed_ms:.1f} ms (apenas inferencia, exclui carregamento)")
    print("O score BM25, cosseno e Cross-Encoder tem escalas diferentes; nao compare valores absolutos.")
    print("A ordenacao Cross-Encoder mostra o ranking direto do modelo sobre todos os candidatos autorizados.")
    print("Ela NAO garante relevancia perfeita nem mede a latencia total do RAG.")
    print(f"CSV completo: {OUT}")


def main():
    parser = argparse.ArgumentParser(description="Inspecao de scores de retrieval")
    parser.add_argument("--profile", default="gestor_corporativo")
    parser.add_argument("--question", type=int, default=1,
                        help="Numero da pergunta no evaluation_v2.json, a partir de 1")
    args = parser.parse_args()
    run(args.profile, args.question)


if __name__ == "__main__":
    main()
