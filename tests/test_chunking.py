import unittest

from src.chunking import chunk_page
from src.pdf_loader import PageText


class ChunkingTests(unittest.TestCase):
    def test_chunk_page_keeps_source_metadata(self):
        page = PageText(
            document="Example.pdf",
            page=2,
            text="First sentence. Second sentence. Third sentence.",
        )

        chunks = chunk_page(page, chunk_size=28, overlap=5)

        self.assertTrue(chunks)
        self.assertEqual(chunks[0].document, "Example.pdf")
        self.assertEqual(chunks[0].page, 2)
        self.assertTrue(chunks[0].id.startswith("Example.pdf:p2:c"))


if __name__ == "__main__":
    unittest.main()
