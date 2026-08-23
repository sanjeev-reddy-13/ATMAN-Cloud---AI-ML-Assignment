from src.rag import answer_question
from src.retriever import Retriever


EVAL_CASES = [
    {
        "question": "How much PTO do full-time employees accrue?",
        "document": "Employee_Handbook.pdf",
        "answerable": True,
    },
    {
        "question": "What is the Enterprise SLA response time for Sev-1 issues?",
        "document": "Pricing_and_SLA.pdf",
        "answerable": True,
    },
    {
        "question": "How do I authenticate against the API?",
        "document": "API_Reference.pdf",
        "answerable": True,
    },
    {
        "question": "What should happen after a suspected data breach?",
        "document": "Security_Policy.pdf",
        "answerable": True,
    },
    {
        "question": "What is the capital of Brazil?",
        "document": None,
        "answerable": False,
    },
    {
        "question": "Who won the 2026 FIFA World Cup?",
        "document": None,
        "answerable": False,
    },
    {
        "question": "What is the CEO salary?",
        "document": None,
        "answerable": False,
    },
    {
        "question": "What endpoint creates an incident ticket?",
        "document": None,
        "answerable": False,
    },
]


def main() -> None:
    retriever = Retriever()
    source_hits = 0
    answerable_hits = 0

    print("RAG Evaluation")
    print("==============")

    for case in EVAL_CASES:
        result = answer_question(case["question"], retriever, top_k=4)
        top_document = result["sources"][0]["document"] if result["sources"] else None
        is_answerable = result["answer_mode"] != "not_answerable"

        source_ok = case["document"] is None or top_document == case["document"]
        answerable_ok = is_answerable == case["answerable"]
        source_hits += int(source_ok)
        answerable_hits += int(answerable_ok)

        print()
        print(f"Question: {case['question']}")
        print(f"Expected document: {case['document']}")
        print(f"Top document: {top_document}")
        print(f"Answer mode: {result['answer_mode']}")
        print(f"Source hit: {source_ok}")
        print(f"Answerable hit: {answerable_ok}")

    total = len(EVAL_CASES)
    print()
    print("Metrics")
    print("-------")
    print(f"Source hit rate: {source_hits}/{total} = {source_hits / total:.2f}")
    print(f"Answerable accuracy: {answerable_hits}/{total} = {answerable_hits / total:.2f}")


if __name__ == "__main__":
    main()
