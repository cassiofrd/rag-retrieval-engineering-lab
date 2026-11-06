"""Compare tamanhos de chunks localmente usando embeddings reais."""

import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from .chunking import split_words
from .metadata import to_index_records

ROOT = Path(__file__).resolve().parents[2]


def main():
    corpus = json.loads((ROOT / "data" / "corpus.json").read_text(encoding="utf-8"))
    questions = json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    query_vecs = model.encode([q["question"] for q in questions], normalize_embeddings=True)
    output = []
    for size in (30, 60, 100):
        records = [rec for d in corpus for rec in to_index_records(d, split_words(d["text"], size, 10))]
        vectors = model.encode([r["content"] for r in records], normalize_embeddings=True)
        scores = np.asarray(query_vecs) @ np.asarray(vectors).T
        hits = 0
        examples = []
        for query, row in zip(questions, scores):
            top = np.argsort(-row)[:3]
            retrieved = [records[int(i)]["parent_id"] for i in top]
            correct = query["relevant_document_id"] in retrieved
            hits += correct
            examples.append({"question": query["question"], "expected": query["relevant_document_id"], "retrieved": retrieved, "hit_at_3": bool(correct)})
        output.append({"chunk_size_words": size, "overlap_words": 10, "chunk_count": len(records), "document_recall_at_3": round(hits / len(questions), 3), "examples": examples})
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    (folder / "baseline.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in output:
        print(f"Chunk {item['chunk_size_words']:>3} palavras | chunks={item['chunk_count']:>2} | doc Recall@3={item['document_recall_at_3']:.1%}")
    print("Resultado salvo em results/baseline.json")


if __name__ == "__main__":
    main()
