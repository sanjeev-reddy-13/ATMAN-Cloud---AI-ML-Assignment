import argparse

from src.rag import ask_question


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the RAG system a question.")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve")
    args = parser.parse_args()

    result = ask_question(args.question, top_k=args.top_k)
    print("\nAnswer:")
    print(result["answer"])
    print(f"\nMode: {result['answer_mode']}")
    print("\nSources:")
    for number, source in enumerate(result["sources"], start=1):
        print(
            f"[{number}] {source['document']} page {source['page']} "
            f"score={source['score']:.3f} chunk={source['chunk_id']}"
        )
        print(source["text"][:500].replace("\n", " "))
        print()


if __name__ == "__main__":
    main()

