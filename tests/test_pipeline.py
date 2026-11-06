from src.pipeline import SourceDocument, make_chunks, recall_at_k


def test_metadata_propagation():
    doc = SourceDocument("doc1", "Primeiro trecho.\n\nSegundo trecho.", "logistica", "v2")
    chunks = make_chunks(doc, "paragraphs")
    assert len(chunks) == 2
    assert all(c.metadata["version"] == "v2" for c in chunks)
    assert all(c.metadata["department"] == "logistica" for c in chunks)
    assert chunks[0].id != chunks[1].id


def test_recall():
    assert recall_at_k(["d1", "d2"], {"d2"}, 2) == 1.0
