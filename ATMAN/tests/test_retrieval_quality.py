import unittest

from src.rag import answer_question
from src.retriever import Retriever


class RetrievalQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever()

    def test_known_questions_retrieve_expected_documents(self):
        cases = [
            ("How much PTO do full-time employees accrue?", "Employee_Handbook.pdf"),
            ("What is the Enterprise SLA response time for Sev-1 issues?", "Pricing_and_SLA.pdf"),
            ("How do I authenticate against the API?", "API_Reference.pdf"),
            ("What should happen after a suspected data breach?", "Security_Policy.pdf"),
        ]

        for question, expected_document in cases:
            with self.subTest(question=question):
                sources = self.retriever.search(question, top_k=4)
                self.assertGreaterEqual(sources[0].score, 0.30)
                self.assertEqual(sources[0].document, expected_document)

    def test_unknown_questions_are_not_answered(self):
        questions = [
            "What is the capital of Brazil?",
            "Who won the 2026 FIFA World Cup?",
            "What is the CEO salary?",
            "What endpoint creates an incident ticket?",
        ]

        for question in questions:
            with self.subTest(question=question):
                result = answer_question(question, self.retriever, top_k=4)
                self.assertEqual(result["answer_mode"], "not_answerable")


if __name__ == "__main__":
    unittest.main()
