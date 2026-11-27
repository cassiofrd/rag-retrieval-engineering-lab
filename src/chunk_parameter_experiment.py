"""Compara configurações de chunking recursivo em um RAG local.

Execute: python -m src.chunk_parameter_experiment
Não modifica o índice nem chama serviços pagos.
"""

import csv
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.pipeline import make_chunks
from src.retrieval_evaluation import (
    GOLD_EVIDENCE,
    MODEL_NAME,
    carregar_dados,
)

# (nome do experimento, limite em CARACTERES, overlap em CARACTERES)
CONFIGURACOES = [
    ("A", 150, 0),
    ("B", 150, 30),
    ("C", 260, 0),
    ("D", 260, 50),
    ("E", 400, 80),
]
K = 3
BASE = Path(__file__).resolve().parent.parent
ARQUIVO_RESULTADOS = BASE / "experiments" / "recursive_parameter_results.csv"


def avaliar_configuracao(model, documentos, perguntas, vetores_perguntas, nome, size, overlap):
    chunks = [
        chunk
        for documento in documentos
        for chunk in make_chunks(
            documento,
            "recursive",
            chunk_size=size,
            chunk_overlap=overlap,
        )
    ]
    if not chunks:
        raise ValueError("Nenhum chunk foi gerado.")
    # Vetores do corpus são recalculados, pois cada configuração muda o texto dos chunks.
    vetores = np.asarray(
        model.encode([c.text for c in chunks], normalize_embeddings=True)
    )
    tokens_por_chunk = [
        len(model.tokenizer.encode(c.text, add_special_tokens=False))
        for c in chunks
    ]

    resultados = {nome_metrica: [] for nome_metrica in (
        "Hit@1", "Hit@3", "Recall@3", "Precision@3", "MRR", "Tokens@3"
    )}

    for pergunta, vetor_pergunta in zip(perguntas, vetores_perguntas):
        texto_pergunta = pergunta["question"]
        if texto_pergunta not in GOLD_EVIDENCE:
            raise ValueError(f"Pergunta sem evidência cadastrada: {texto_pergunta}")

        evidencia = GOLD_EVIDENCE[texto_pergunta].casefold()
        relevantes = {
            chunk.id
            for chunk in chunks
            if chunk.document_id == pergunta["relevant_document_id"]
            and evidencia in chunk.text.casefold()
        }
        if not relevantes:
            raise ValueError(
                f"Configuração {nome} ({size}/{overlap}): nenhuma evidência "
                f"completa em um chunk para a pergunta: {texto_pergunta}. "
                "Revise os limites ou o gabarito antes de comparar resultados."
            )

        # Produto escalar = similaridade cosseno para embeddings normalizados.
        ranking = np.argsort(-(vetores @ vetor_pergunta), kind="stable")
        ids = [chunks[i].id for i in ranking]
        top_ids = ids[:K]
        acertos = sum(chunk_id in relevantes for chunk_id in top_ids)
        primeira_posicao = next(
            (pos for pos, chunk_id in enumerate(ids, start=1) if chunk_id in relevantes),
            None,
        )

        resultados["Hit@1"].append(float(ids[0] in relevantes))
        resultados["Hit@3"].append(float(any(c in relevantes for c in top_ids)))
        resultados["Recall@3"].append(acertos / len(relevantes))
        resultados["Precision@3"].append(acertos / len(top_ids))
        resultados["MRR"].append(1 / primeira_posicao if primeira_posicao else 0.0)
        resultados["Tokens@3"].append(
            sum(tokens_por_chunk[i] for i in ranking[:K])
        )

    medias = {metrica: float(np.mean(valores)) for metrica, valores in resultados.items()}
    return {
        "config": nome,
        "chunk_size": size,
        "chunk_overlap": overlap,
        "chunks": len(chunks),
        **medias,
    }


def main():
    documentos, perguntas = carregar_dados()
    print(f"Corpus: {len(documentos)} documentos; {len(perguntas)} perguntas")
    print("Modelo local:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    vetores_perguntas = np.asarray(
        model.encode([p["question"] for p in perguntas], normalize_embeddings=True)
    )

    todas_as_medias = []
    for nome, tamanho, sobreposicao in CONFIGURACOES:
        print(f"\nExecutando {nome}: chunk_size={tamanho}; overlap={sobreposicao}")
        dados = avaliar_configuracao(
            model, documentos, perguntas, vetores_perguntas,
            nome, tamanho, sobreposicao,
        )
        todas_as_medias.append(dados)
        print(
            f"Chunks={dados['chunks']} | Hit@1={dados['Hit@1']:.3f} | "
            f"Hit@3={dados['Hit@3']:.3f} | Recall@3={dados['Recall@3']:.3f} | "
            f"Precision@3={dados['Precision@3']:.3f} | "
            f"MRR={dados['MRR']:.3f} | Tokens@3={dados['Tokens@3']:.2f}"
        )

    ARQUIVO_RESULTADOS.parent.mkdir(parents=True, exist_ok=True)
    with ARQUIVO_RESULTADOS.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(todas_as_medias[0]))
        writer.writeheader()
        writer.writerows(todas_as_medias)

    print("\n=== COMPARAÇÃO FINAL ===")
    print("Config | Size | Overlap | Chunks | Hit@1 | Hit@3 | Recall@3 | Precision@3 | MRR | Tokens@3")
    for r in todas_as_medias:
        print(
            f"{r['config']:>6} | {r['chunk_size']:>4} | {r['chunk_overlap']:>7} | "
            f"{r['chunks']:>6} | {r['Hit@1']:.3f} | {r['Hit@3']:.3f} | "
            f"{r['Recall@3']:.3f} | {r['Precision@3']:.3f} | "
            f"{r['MRR']:.3f} | {r['Tokens@3']:.2f}"
        )
    print(f"\nCSV salvo em: {ARQUIVO_RESULTADOS}")
    print("Observação: Hit@K indica presença de pelo menos um chunk com a evidência literal.")
    print("Recall@K continua sensível a evidências duplicadas pelo overlap.")
    print("Tokens@3 indica volume recuperado, não custo real nem qualidade da resposta.")


if __name__ == "__main__":
    main()
