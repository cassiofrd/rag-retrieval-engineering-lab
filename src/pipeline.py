"""Componentes independentes do banco vetorial."""
from dataclasses import dataclass
from hashlib import sha256
import re


@dataclass(frozen=True)
class SourceDocument:
    document_id: str
    text: str
    department: str
    version: str


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    text: str
    metadata: dict


def split_text(text: str, strategy: str) -> list[str]:
    """Duas estratégias didáticas (não são splitters por tokens)."""
    if strategy == "paragraphs":
        parts = re.split(r"\n\s*\n", text.strip())
    elif strategy == "sentences":
        parts = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    else:
        raise ValueError(f"Estratégia desconhecida: {strategy}")
    return [part.strip() for part in parts if part.strip()]


def make_chunks(document: SourceDocument, strategy: str) -> list[Chunk]:
    results = []
    for i, part in enumerate(split_text(document.text, strategy)):
        digest = sha256(f"{document.document_id}|{document.version}|{strategy}|{i}|{part}".encode()).hexdigest()[:16]
        results.append(Chunk(
            id=digest,
            document_id=document.document_id,
            text=part,
            metadata={
                "department": document.department,
                "version": document.version,
                "chunk_index": i,
                "strategy": strategy,
            },
        ))
    return results


def recall_at_k(retrieved_document_ids: list[str], relevant_document_ids: set[str], k: int) -> float:
    """Recall em nível de documento (métrica didática para base pequena)."""
    if not relevant_document_ids:
        raise ValueError("O conjunto relevante não pode estar vazio")
    return len(set(retrieved_document_ids[:k]) & relevant_document_ids) / len(relevant_document_ids)
