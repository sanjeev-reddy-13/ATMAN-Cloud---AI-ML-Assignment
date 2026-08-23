import unittest

from src.answering import build_user_prompt
from src.retriever import Source


class NvidiaPromptTests(unittest.TestCase):
    def test_prompt_contains_question_and_retrieved_context(self):
        source = Source(
            document="Example.pdf",
            page=3,
            chunk_id="Example.pdf:p3:c0",
            score=0.91,
            text="The Standard plan includes 500 GB pooled storage.",
        )

        prompt = build_user_prompt(
            "What storage is included in the Standard plan?",
            [source],
        )

        self.assertIn("User question:", prompt)
        self.assertIn("Retrieved context:", prompt)
        self.assertIn("What storage is included in the Standard plan?", prompt)
        self.assertIn("Example.pdf, page 3", prompt)
        self.assertIn("500 GB pooled storage", prompt)
        self.assertIn("using only the retrieved context", prompt)


if __name__ == "__main__":
    unittest.main()
