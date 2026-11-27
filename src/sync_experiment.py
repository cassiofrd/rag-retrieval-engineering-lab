
"""Experimento de sincronização incremental de chunks."""

from src.pipeline import SourceDocument, make_chunks


def comparar_indices(antigos, novos):

    indice_antigo = {
        chunk.id: chunk
        for chunk in antigos
    }

    indice_novo = {
        chunk.id: chunk
        for chunk in novos
    }

    for chunk_id, novo in indice_novo.items():

        antigo = indice_antigo.get(chunk_id)

        if antigo is None:
            print(
                "CRIAR + GERAR EMBEDDING:",
                chunk_id
            )

        elif (
            antigo.metadata["content_hash"]
            != novo.metadata["content_hash"]
        ):
            print(
                "ATUALIZAR + GERAR EMBEDDING:",
                chunk_id
            )

        elif antigo.metadata != novo.metadata:
            print(
                "ATUALIZAR APENAS METADADOS:",
                chunk_id
            )

        else:
            print(
                "SEM ALTERACAO:",
                chunk_id
            )

    ids_excluidos = (
        indice_antigo.keys()
        - indice_novo.keys()
    )

    for chunk_id in sorted(ids_excluidos):
        print("EXCLUIR:", chunk_id)


def criar_documento(texto, departamento, versao):

    return SourceDocument(
        document_id="DOC-001",
        text=texto,
        department=departamento,
        version=versao
    )


def main():

    texto_original = (
        "O prazo de entrega e de 30 dias. "
        "O pagamento ocorre apos a entrega."
    )

    documento_original = criar_documento(
        texto_original,
        "logistica",
        "1.0"
    )

    chunks_originais = make_chunks(
        documento_original,
        "sentences"
    )

    # EXPERIMENTO 1:
    # Alterar apenas os metadados.

    print("\n=== EXPERIMENTO 1: METADADOS ===")

    documento_metadados = criar_documento(
        texto_original,
        "suprimentos",
        "2.0"
    )

    chunks_metadados = make_chunks(
        documento_metadados,
        "sentences"
    )

    comparar_indices(
        chunks_originais,
        chunks_metadados
    )

    # EXPERIMENTO 2:
    # Alterar o conteudo de um chunk.

    print("\n=== EXPERIMENTO 2: CONTEUDO ===")

    texto_modificado = (
        "O prazo de entrega e de 45 dias. "
        "O pagamento ocorre apos a entrega."
    )

    documento_conteudo = criar_documento(
        texto_modificado,
        "logistica",
        "1.0"
    )

    chunks_conteudo = make_chunks(
        documento_conteudo,
        "sentences"
    )

    comparar_indices(
        chunks_originais,
        chunks_conteudo
    )

    # EXPERIMENTO 3:
    # Alterar a estrategia de chunking.

    print("\n=== EXPERIMENTO 3: CHUNKING ===")

    chunks_paragraphs = make_chunks(
        documento_original,
        "paragraphs"
    )

    comparar_indices(
        chunks_originais,
        chunks_paragraphs
    )


if __name__ == "__main__":
    main()
