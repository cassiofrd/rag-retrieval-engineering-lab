"""Compara busca vetorial, BM25 e híbrida (RRF) no corpus v2.

Executar da raiz: python -m src.hybrid_retrieval_experiment
Sem Azure, sem geração por LLM e sem escrita em banco vetorial.
"""

import csv
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.pipeline import SourceDocument, make_chunks


ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 260
CHUNK_OVERLAP = 50
TOP_K = 3
CANDIDATES_PER_METHOD = 20
RRF_K = 60
METRICS = (
    "Hit@1", "Hit@3", "AllEvidence@3", "EvidenceCoverage@3",
    "MRR", "Tokens@3",
)
OUTPUT_METRICS = ROOT / "experiments" / "hybrid_comparison_results.csv"
OUTPUT_RANKINGS = ROOT / "experiments" / "hybrid_rankings.csv"


def tokenize(text: str) -> list[str]:
    """Normalização lexical simples: minúsculas, sem acentos e termos alfanuméricos.

    Não faz stemming, remoção de stopwords nem compreensão semântica.
    """
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.findall(r"[a-z0-9]+", text)


def load_data():
    corpus = json.loads((ROOT / "data" / "corpus_v2.json").read_text(encoding="utf-8"))
    questions = json.loads((ROOT / "data" / "evaluation_v2.json").read_text(encoding="utf-8"))
    docs = [
        SourceDocument(
            document_id=d["document_id"],
            text=d["text"],
            department=d["department"],
            version=d["version"],
        )
        for d in corpus
    ]
    if len({d.document_id for d in docs}) != len(docs):
        raise ValueError("Existem IDs de documentos duplicados.")
    if not docs or not questions:
        raise ValueError("Corpus e perguntas não podem estar vazios.")
    return docs, questions


def evidence_sets(chunks, question):
    """Conjuntos de IDs que contêm cada evidência literal e origem correta."""
    result = []
    for evidence in question["evidence"]:
        matching_ids = {
            c.id for c in chunks
            if c.document_id == evidence["document_id"]
            and evidence["text"].casefold() in c.text.casefold()
        }
        if not matching_ids:
            raise ValueError(
                "Evidência ausente ou dividida entre chunks: "
                f"{question['question']} / {evidence['text']!r}"
            )
        result.append(matching_ids)
    if not result:
        raise ValueError(f"Pergunta sem evidência: {question['question']}")
    return result


def vector_ranking(vectors, query_vector):
    """Ordena TODOS os chunks por cosseno (vetores previamente normalizados)."""
    scores = vectors @ query_vector
    return [int(i) for i in np.argsort(-scores, kind="stable")]


def bm25_ranking(bm25, question):
    """Ordena chunks por score BM25. Empates têm ordem estável."""
    scores = bm25.get_scores(tokenize(question))
    return [int(i) for i in np.argsort(-scores, kind="stable")], scores


def hybrid_ranking(vector_ids, lexical_ids, lexical_scores, total):
    """RRF une até N candidatos de cada método, sem misturar scores brutos.

    Candidatos BM25 de score zero são ignorados, pois não encontraram termos
    lexicais. O ranking vetorial completa a lista se necessário.
    """
    fusion = {}
    for position, index in enumerate(vector_ids[:CANDIDATES_PER_METHOD], start=1):
        fusion[index] = fusion.get(index, 0.0) + 1.0 / (RRF_K + position)

    positive_lexical = [i for i in lexical_ids if lexical_scores[i] > 0]
    for position, index in enumerate(positive_lexical[:CANDIDATES_PER_METHOD], start=1):
        fusion[index] = fusion.get(index, 0.0) + 1.0 / (RRF_K + position)

    # Empates resolvidos pela ordem do ranking vetorial, de modo reproduzível.
    vector_position = {index: pos for pos, index in enumerate(vector_ids)}
    fused = sorted(fusion, key=lambda i: (-fusion[i], vector_position[i]))
    remaining = [i for i in vector_ids if i not in fusion]
    result = fused + remaining
    if len(result) != total:
        raise RuntimeError("O ranking híbrido não contempla todos os chunks.")
    return result


def metrics_for_ranking(ranking, chunks, evidence, token_counts):
    top = [chunks[i].id for i in ranking[:TOP_K]]
    first_id = chunks[ranking[0]].id
    covered = sum(bool(ids.intersection(top)) for ids in evidence)
    rr = next(
        (1.0 / pos for pos, i in enumerate(ranking, start=1)
         if any(chunks[i].id in ids for ids in evidence)),
        0.0,
    )
    return {
        "Hit@1": float(any(first_id in ids for ids in evidence)),
        "Hit@3": float(covered > 0),
        "AllEvidence@3": float(covered == len(evidence)),
        "EvidenceCoverage@3": covered / len(evidence),
        "MRR": rr,
        "Tokens@3": sum(token_counts[i] for i in ranking[:TOP_K]),
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    docs, questions = load_data()
    chunks = [
        chunk
        for doc in docs
        for chunk in make_chunks(
            doc, "recursive", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
    ]
    if not chunks or len({c.id for c in chunks}) != len(chunks):
        raise ValueError("Lista de chunks vazia ou com IDs duplicados.")

    print(f"Corpus: {len(docs)} documentos; {len(questions)} perguntas; {len(chunks)} chunks")
    print(f"Chunking: recursive ({CHUNK_SIZE} caracteres; overlap {CHUNK_OVERLAP})")
    print("Carregando modelo local de embeddings...")
    model = SentenceTransformer(MODEL_NAME)
    vectors = np.asarray(model.encode(
        [c.text for c in chunks], normalize_embeddings=True
    ))
    query_vectors = np.asarray(model.encode(
        [q["question"] for q in questions], normalize_embeddings=True
    ))
    token_counts = [
        len(model.tokenizer.encode(c.text, add_special_tokens=False)) for c in chunks
    ]
    bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
    metric_rows = []
    ranking_rows = []

    for question, query_vector in zip(questions, query_vectors):
        text = question["question"]
        relevant = evidence_sets(chunks, question)
        vec = vector_ranking(vectors, query_vector)
        lex, lex_scores = bm25_ranking(bm25, text)
        hybrid = hybrid_ranking(vec, lex, lex_scores, len(chunks))
        for method, ranking in (
            ("vector", vec), ("bm25", lex), ("hybrid_rrf", hybrid)
        ):
            values = metrics_for_ranking(ranking, chunks, relevant, token_counts)
            metric_rows.append({"method": method, "question": text, **values})
            for position, i in enumerate(ranking[:TOP_K], start=1):
                chunk = chunks[i]
                ranking_rows.append({
                    "method": method,
                    "question": text,
                    "position": position,
                    "document_id": chunk.document_id,
                    "version": chunk.metadata["version"],
                    "chunk_id": chunk.id,
                    "matches_any_evidence": int(any(chunk.id in s for s in relevant)),
                    "text": chunk.text,
                })

    write_csv(OUTPUT_METRICS, metric_rows)
    write_csv(OUTPUT_RANKINGS, ranking_rows)
    print("\n=== COMPARAÇÃO FINAL — VETORIAL x BM25 x HÍBRIDA (RRF) ===")
    for method in ("vector", "bm25", "hybrid_rrf"):
        rows = [r for r in metric_rows if r["method"] == method]
        means = {m: float(np.mean([r[m] for r in rows])) for m in METRICS}
        print(method + ": " + " | ".join(f"{m}={means[m]:.3f}" for m in METRICS))
    print(f"\nMétricas por pergunta: {OUTPUT_METRICS}")
    print(f"Top 3, com versões e trechos: {OUTPUT_RANKINGS}")
    print("Atenção: gabarito literal, corpus pequeno e BM25 com tokenização simplificada.")
    print("Os métodos NÃO aplicam filtro de versão vigente ou autorização.")


if __name__ == "__main__":
    main()
