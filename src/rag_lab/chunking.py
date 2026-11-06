"""Baseline didático de chunking por palavras, não substitui chunking por tokens."""


def split_words(text: str, size: int, overlap: int = 0) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("size deve ser positivo; overlap deve estar entre 0 e size-1")
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]
