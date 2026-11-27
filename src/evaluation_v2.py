"""Avalia cobertura de evidências em um corpus com versões e distratores.

Executar na raiz: python -m src.evaluation_v2
Usa apenas o modelo local já instalado; não grava em banco vetorial.
"""

import csv
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.pipeline import SourceDocument, make_chunks

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
K = 3
STRATEGIES = ("paragraphs", "sentences", "recursive")
OUTPUT = ROOT / "experiments" / "evaluation_v2_results.csv"


def load_data():
    corpus = json.loads((ROOT / "data/corpus_v2.json").read_text(encoding="utf-8"))
    questions = json.loads((ROOT / "data/evaluation_v2.json").read_text(encoding="utf-8"))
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
        raise ValueError("Há IDs de documentos repetidos no corpus.")
    return docs, questions


def relevant_chunk_ids(chunks, evidence):
    """Cada evidência tem documento de origem e frase obrigatória."""
    return {
        c.id
        for c in chunks
        if c.document_id == evidence["document_id"]
        and evidence["text"].casefold() in c.text.casefold()
    }


def evaluate_strategy(model, documents, questions, query_vectors, strategy):
    chunks = [
        c for document in documents
        for c in make_chunks(document, strategy, chunk_size=260, chunk_overlap=50)
    ]
    vectors = np.asarray(model.encode([c.text for c in chunks], normalize_embeddings=True))
    token_counts = [len(model.tokenizer.encode(c.text, add_special_tokens=False)) for c in chunks]
    rows = []

    for question, q_vector in zip(questions, query_vectors):
        evidence_sets = [relevant_chunk_ids(chunks, ev) for ev in question["evidence"]]
        for evidence, ids in zip(question["evidence"], evidence_sets):
            if not ids:
                raise ValueError(
                    f"Estratégia {strategy}: evidência foi cortada ou não existe: "
                    f"{question['question']} / {evidence['text']!r}. "
                    "Ajuste o gabarito ou a estratégia; não ignore o caso."
                )

        ranking = np.argsort(-(vectors @ q_vector), kind="stable")
        top3 = [chunks[int(i)].id for i in ranking[:K]]
        first = chunks[int(ranking[0])].id
        total = len(evidence_sets)
        covered = sum(bool(ids.intersection(top3)) for ids in evidence_sets)
        hit1 = float(any(first in ids for ids in evidence_sets))
        hit3 = float(covered > 0)
        all3 = float(covered == total)
        coverage = covered / total
        rr = 0.0
        for pos, i in enumerate(ranking, start=1):
            if any(chunks[int(i)].id in ids for ids in evidence_sets):
                rr = 1 / pos
                break
        tokens3 = sum(token_counts[int(i)] for i in ranking[:K])
        rows.append({
            "strategy": strategy,
            "question": question["question"],
            "evidence_count": total,
            "Hit@1": hit1,
            "Hit@3": hit3,
            "AllEvidence@3": all3,
            "EvidenceCoverage@3": coverage,
            "RR": rr,
            "Tokens@3": tokens3,
        })
        print(f"  {question['question']} | cobertura={covered}/{total} "
              f"| All@3={all3:.0f} | RR={rr:.2f} | tokens={tokens3}")

    metrics = ("Hit@1", "Hit@3", "AllEvidence@3", "EvidenceCoverage@3", "RR", "Tokens@3")
    summary = {m: float(np.mean([r[m] for r in rows])) for m in metrics}
    print(f"\n{strategy}: {len(chunks)} chunks | " + " | ".join(f"{k}={v:.3f}" for k, v in summary.items()))
    return rows, summary


def main():
    documents, questions = load_data()
    print(f"Corpus v2: {len(documents)} documentos; {len(questions)} perguntas")
    print("Carregando modelo de embeddings local...")
    model = SentenceTransformer(MODEL_NAME)
    query_vectors = np.asarray(model.encode(
        [q["question"] for q in questions], normalize_embeddings=True
    ))
    all_rows = []
    summaries = {}
    for strategy in STRATEGIES:
        print(f"\n=== {strategy.upper()} ===")
        rows, summary = evaluate_strategy(model, documents, questions, query_vectors, strategy)
        all_rows.extend(rows)
        summaries[strategy] = summary

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n=== COMPARAÇÃO FINAL (v2) ===")
    for metric in ("Hit@1", "Hit@3", "AllEvidence@3", "EvidenceCoverage@3", "RR", "Tokens@3"):
        print(metric + ": " + " | ".join(
            f"{s}={summaries[s][metric]:.3f}" for s in STRATEGIES
        ))
    print(f"CSV salvo em: {OUTPUT}")
    print("Atenção: evidências literais são um gabarito didático, não relevância humana validada.")


if __name__ == "__main__":
    main()
