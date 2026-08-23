from src.answering import generate_answer
from src.retriever import Retriever


def answer_question(question: str, retriever: Retriever, top_k: int = 4) -> dict:
    sources = retriever.search(question, top_k=top_k)

    if not retriever.is_answerable(sources):
        return {
            "question": question,
            "answer": (
                "I could not find enough support for this question in the provided "
                "documents, so I should not fabricate an answer."
            ),
            "answer_mode": "not_answerable",
            "sources": [source.__dict__ for source in sources],
        }

    answer, mode = generate_answer(question, sources)
    return {
        "question": question,
        "answer": answer,
        "answer_mode": mode,
        "sources": [source.__dict__ for source in sources],
    }


def ask_question(question: str, top_k: int = 4) -> dict:
    retriever = Retriever()
    return answer_question(question, retriever, top_k=top_k)
