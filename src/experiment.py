"""Execute com `python -m src.experiment` na raiz do projeto."""
from sentence_transformers import SentenceTransformer
import numpy as np
from .pipeline import SourceDocument, make_chunks, recall_at_k

DOCUMENTS = [
    SourceDocument("contrato_2026", "Entrega: os materiais serão entregues em até 30 dias.\n\nPagamento: o fornecedor recebe em até 15 dias após aprovação.", "suprimentos", "2026"),
    SourceDocument("manual_2026", "Manutenção: o equipamento deverá ser revisado a cada 90 dias.\n\nSegurança: apenas técnicos autorizados podem realizar a manutenção.", "operacoes", "2026"),
    SourceDocument("politica_2026", "Reembolso: despesas aprovadas serão pagas em até 10 dias úteis.\n\nViagens: cada solicitação requer autorização do gestor.", "financeiro", "2026"),
]
QUERIES = [
    ("Qual é o prazo de entrega dos materiais?", {"contrato_2026"}),
    ("Quem pode fazer a manutenção do equipamento?", {"manual_2026"}),
    ("Quando são reembolsadas as despesas?", {"politica_2026"}),
]


def main():
    print("Carregando modelo de embeddings local...")
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    for strategy in ["paragraphs", "sentences"]:
        chunks = [chunk for doc in DOCUMENTS for chunk in make_chunks(doc, strategy)]
        vectors = model.encode([c.text for c in chunks], normalize_embeddings=True)
        print(f"\nEstratégia: {strategy} | total de chunks: {len(chunks)}")
        scores = []
        for query, relevant in QUERIES:
            qvec = model.encode([query], normalize_embeddings=True)[0]
            similarity = np.asarray(vectors) @ np.asarray(qvec)
            ranking = np.argsort(-similarity)[:3]
            ids = [chunks[i].document_id for i in ranking]
            score = recall_at_k(ids, relevant, k=3)
            scores.append(score)
            print(f"  Pergunta: {query}\n  Documentos recuperados: {ids} | Recall@3: {score:.2f}")
        print(f"  Recall@3 médio: {np.mean(scores):.2f}")


if __name__ == "__main__":
    main()
