import unittest
from src.rag_lab.chunking import split_words
from src.rag_lab.metadata import to_index_records


class ProcessingTests(unittest.TestCase):
    def test_chunking(self):
        chunks = split_words("um dois três quatro cinco seis", 4, 2)
        self.assertEqual(chunks, ["um dois três quatro", "três quatro cinco seis", "cinco seis"])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            split_words("teste", 4, 4)

    def test_metadata(self):
        doc = {"document_id":"D1", "department":"legal", "version":"1", "title":"Teste"}
        records = to_index_records(doc, ["parte 1", "parte 2"])
        self.assertEqual(records[1]["id"], "D1_chunk_0001")
        self.assertEqual(records[1]["parent_id"], "D1")


if __name__ == "__main__":
    unittest.main()
