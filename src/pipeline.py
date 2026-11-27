"""Preparação de documentos e estratégias didáticas de chunking."""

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


def split_text(text: str, strategy: str, chunk_size: int = 260,
               chunk_overlap: int = 50) -> list[str]:
    """Divide por parágrafos, frases ou janelas recursivas de caracteres."""
    if strategy == "paragraphs":
        return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if strategy == "sentences":
        return [p.strip() for p in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if p.strip()]
    if strategy != "recursive":
        raise ValueError(f"Estratégia desconhecida: {strategy}")
    if chunk_size < 1 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("É necessário 0 <= overlap < chunk_size e chunk_size positivo")

    # Recursão por separadores: parágrafos -> frases -> palavras.
    unidades = []
    for paragrafo in re.split(r"\n\s*\n", text.strip()):
        for frase in re.split(r"(?<=[.!?])\s+", " ".join(paragrafo.split())):
            if len(frase) <= chunk_size:
                if frase:
                    unidades.append(frase)
            else:
                palavras = frase.split()
                trecho = ""
                for palavra in palavras:
                    if len(palavra) > chunk_size:
                        if trecho:
                            unidades.append(trecho)
                            trecho = ""
                        unidades.extend(palavra[i:i + chunk_size] for i in range(0, len(palavra), chunk_size))
                    elif len((trecho + " " + palavra).strip()) <= chunk_size:
                        trecho = (trecho + " " + palavra).strip()
                    else:
                        unidades.append(trecho)
                        trecho = palavra
                if trecho:
                    unidades.append(trecho)

    blocos = []
    atual = ""
    for unidade in unidades:
        candidato = (atual + " " + unidade).strip()
        if len(candidato) <= chunk_size:
            atual = candidato
            continue
        if atual:
            blocos.append(atual)
        # Reaproveita palavras finais do chunk anterior como contexto.
        cauda = atual[-chunk_overlap:].lstrip() if chunk_overlap else ""
        if cauda and " " in cauda:
            cauda = cauda.split(" ", 1)[1]
        atual = (cauda + " " + unidade).strip()
        if len(atual) > chunk_size:
            atual = unidade
    if atual:
        blocos.append(atual)
    return blocos


def make_chunks(document: SourceDocument, strategy: str,
                chunk_size: int = 260, chunk_overlap: int = 50) -> list[Chunk]:
    results = []
    partes = split_text(document.text, strategy, chunk_size, chunk_overlap)
    for i, part in enumerate(partes):
        # Configuração muda a identidade apenas na estratégia recursive.
        config = f"|{chunk_size}|{chunk_overlap}" if strategy == "recursive" else ""
        chave = f"{document.document_id}|{strategy}{config}|{i}"
        chunk_id = sha256(chave.encode()).hexdigest()[:24]
        results.append(Chunk(
            id=chunk_id,
            document_id=document.document_id,
            text=part,
            metadata={
                "department": document.department,
                "version": document.version,
                "chunk_index": i,
                "strategy": strategy,
                "content_hash": sha256(part.encode()).hexdigest(),
            },
        ))
    return results


def recall_at_k(retrieved_document_ids: list[str],
                relevant_document_ids: set[str], k: int) -> float:
    if not relevant_document_ids:
        raise ValueError("O conjunto relevante não pode estar vazio")
    return len(set(retrieved_document_ids[:k]) & relevant_document_ids) / len(relevant_document_ids)
