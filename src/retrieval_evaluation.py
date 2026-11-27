"""Compara chunking usando recuperação de evidência e custo em tokens."""

import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from src.pipeline import SourceDocument, make_chunks
from src.extended_corpus import ampliar_corpus

BASE = Path(__file__).resolve().parent.parent
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
STRATEGIES = ("paragraphs", "sentences", "recursive")
K = 3
GOLD_EVIDENCE = {
    "Em quantos dias o fornecedor precisa entregar os materiais?": "em até 30 dias corridos",
    "Como comunicar atrasos na entrega?": "comunicar a ocorrência por escrito",
    "Quando ocorre o pagamento após a aprovação da nota fiscal?": "em até 15 dias úteis",
    "O que acontece se a nota fiscal estiver incorreta?": "devolvida ao fornecedor para correção",
    "Qual é a periodicidade da contagem cíclica de itens de alto giro?": "mensalmente para itens de alto giro",
    "Como movimentar produtos com validade?": "primeiro a vencer, primeiro a sair",
    "É obrigatório usar autenticação multifator?": "autenticação multifator",
    "É permitido compartilhar credenciais corporativas?": "compartilhamento de credenciais é proibido",
}


def carregar_dados():
    corpus = json.loads((BASE / "data/corpus.json").read_text(encoding="utf-8"))
    perguntas = json.loads((BASE / "data/questions.json").read_text(encoding="utf-8"))
    docs = [SourceDocument(d["document_id"], d["text"], d["department"], d["version"])
            for d in corpus]
    return ampliar_corpus(docs), perguntas


def metricas(ids, relevantes, k):
    acertos = sum(cid in relevantes for cid in ids[:k])
    recall = acertos / len(relevantes)
    precision = acertos / min(k, len(ids))
    rr = next((1 / i for i, cid in enumerate(ids, 1) if cid in relevantes), 0.0)
    return recall, precision, rr


def avaliar(model, documentos, perguntas, strategy):
    chunks = [chunk for doc in documentos for chunk in make_chunks(doc, strategy)]
    vetores = np.asarray(model.encode([c.text for c in chunks], normalize_embeddings=True))
    consultas = np.asarray(model.encode([p["question"] for p in perguntas], normalize_embeddings=True))
    token_counts = [len(model.tokenizer.encode(c.text, add_special_tokens=False)) for c in chunks]
    totais = {"Recall@1": [], "Recall@3": [], "Precision@3": [], "MRR": [], "Tokens@3": []}
    print(f"\n=== {strategy.upper()} | {len(chunks)} chunks ===")

    for pergunta, query_vector in zip(perguntas, consultas):
        enunciado = pergunta["question"]
        if enunciado not in GOLD_EVIDENCE:
            raise ValueError(f"Pergunta sem gabarito: {enunciado}")
        evidencia = GOLD_EVIDENCE[enunciado].casefold()
        relevantes = {c.id for c in chunks
                      if c.document_id == pergunta["relevant_document_id"]
                      and evidencia in c.text.casefold()}
        if not relevantes:
            raise ValueError(f"Evidência foi dividida ou não encontrada: {enunciado}")
        ranking = np.argsort(-(vetores @ query_vector), kind="stable")
        ids = [chunks[i].id for i in ranking]
        r1, _, _ = metricas(ids, relevantes, 1)
        r3, p3, rr = metricas(ids, relevantes, K)
        tokens = sum(token_counts[i] for i in ranking[:K])
        for nome, valor in zip(totais, (r1, r3, p3, rr, tokens)):
            totais[nome].append(valor)
        print(f"{enunciado}\n  Recall@1={r1:.2f} | Recall@3={r3:.2f} | "
              f"Precision@3={p3:.2f} | RR={rr:.2f} | Tokens@3={tokens}")

    medias = {chave: float(np.mean(valores)) for chave, valores in totais.items()}
    print("Médias: " + " | ".join(f"{k}={v:.2f}" for k, v in medias.items()))
    return medias


def main():
    documentos, perguntas = carregar_dados()
    print(f"Corpus ampliado: {len(documentos)} documentos; {len(perguntas)} perguntas")
    print("Carregando modelo local de embeddings...")
    model = SentenceTransformer(MODEL_NAME)
    resultados = {strategy: avaliar(model, documentos, perguntas, strategy)
                  for strategy in STRATEGIES}
    print("\n=== COMPARAÇÃO FINAL ===")
    for nome in ("Recall@1", "Recall@3", "Precision@3", "MRR", "Tokens@3"):
        print(nome + ": " + " | ".join(
            f"{s}={resultados[s][nome]:.2f}" for s in STRATEGIES))
    print("\nObservação: Tokens@3 mede volume recuperado, não qualidade de resposta.")


if __name__ == "__main__":
    main()
