"""Metadados provenientes de sistema confiável (não inferidos por LLM)."""


def to_index_records(doc: dict, chunks: list[str]) -> list[dict]:
    required = ("document_id", "department", "version", "title")
    if any(not doc.get(k) for k in required):
        raise ValueError(f"Campos obrigatórios: {required}")
    return [
        {
            "id": f"{doc['document_id']}_chunk_{i:04d}",
            "parent_id": doc["document_id"],
            "content": text,
            "department": doc["department"],
            "version": doc["version"],
            "title": doc["title"],
            "chunk_number": i,
        }
        for i, text in enumerate(chunks)
    ]
