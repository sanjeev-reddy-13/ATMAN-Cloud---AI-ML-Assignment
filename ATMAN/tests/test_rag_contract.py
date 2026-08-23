import unittest

from src.rag import ask_question


class RagContractTests(unittest.TestCase):
    def test_ask_question_returns_expected_keys(self):
        result = ask_question("What documents are available?", top_k=2)

        self.assertIn("answer", result)
        self.assertIn("sources", result)
        self.assertIsInstance(result["sources"], list)


if __name__ == "__main__":
    unittest.main()
