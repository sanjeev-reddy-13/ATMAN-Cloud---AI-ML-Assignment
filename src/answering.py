from __future__ import annotations

import re

from src.config import (
    MIN_RELEVANCE_SCORE,
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    NVIDIA_MAX_TOKENS,
    NVIDIA_MODEL,
)
from src.retriever import Source


SYSTEM_PROMPT = """You are a RAG answer generator.
Use only the retrieved context given by the application.
Do not use outside knowledge.
If the retrieved context does not contain the answer, say:
"I could not find enough support for this question in the provided documents."
Give a clear, relevant answer and cite sources with [1], [2], etc."""

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "does",
    "for",
    "from",
    "has",
    "have",
    "how",
    "the",
    "their",
    "this",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "your",
}


def query_terms(question: str) -> set[str]:
    terms = {
        word.lower()
        for word in re.findall(r"[A-Za-z0-9_/-]+", question)
        if len(word) > 2 and word.lower() not in STOP_WORDS
    }

    lowered = question.lower()
    if "two-factor" in lowered or "2fa" in lowered:
        terms.update({"2fa", "mfa", "mandatory", "required", "requires", "optional"})
    if "authenticate" in lowered or "authentication" in lowered:
        terms.update({"auth", "token", "bearer", "oauth"})

    return terms


def format_context(sources: list[Source]) -> str:
    blocks = []
    for number, source in enumerate(sources, start=1):
        blocks.append(
            f"[{number}] {source.document}, page {source.page}, score {source.score:.3f}\n"
            f"{source.text}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(question: str, sources: list[Source]) -> str:
    return f"""User question:
{question}

Retrieved context:
{format_context(sources)}

Instruction:
Answer the user question using only the retrieved context.
Return only the final answer with source citations."""


def answer_with_nvidia(question: str, sources: list[Source]) -> str | None:
    if not NVIDIA_API_KEY:
        return None

    from openai import OpenAI

    client = OpenAI(
        base_url=NVIDIA_BASE_URL,
        api_key=NVIDIA_API_KEY,
    )
    completion = client.chat.completions.create(
        model=NVIDIA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, sources)},
        ],
        temperature=0.2,
        top_p=0.95,
        max_tokens=NVIDIA_MAX_TOKENS,
        extra_body={
            "chat_template_kwargs": {
                "thinking": True,
                "reasoning_effort": "high",
            }
        },
        stream=False,
    )
    message = completion.choices[0].message
    reasoning = (
        getattr(message, "reasoning", None)
        or getattr(message, "reasoning_content", None)
    )
    if reasoning:
        print(reasoning)
    return message.content.strip()


def answer_extractive(question: str, sources: list[Source]) -> str:
    if not sources:
        return "I could not find enough support in the provided documents."

    best_score = sources[0].score
    useful_sources = [
        (source_number, source)
        for source_number, source in enumerate(sources, start=1)
        if source.score >= MIN_RELEVANCE_SCORE and source.score >= best_score * 0.70
    ]

    query_words = query_terms(question)

    scored_sentences = []
    for source_number, source in useful_sources:
        raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", source.text)
        sentences = []
        index = 0
        while index < len(raw_sentences):
            sentence = raw_sentences[index].strip()
            next_sentence = raw_sentences[index + 1].strip() if index + 1 < len(raw_sentences) else ""
            if sentence.startswith("Q:") and next_sentence.startswith("A:"):
                sentences.append(f"{sentence} {next_sentence}")
                index += 2
            else:
                sentences.append(sentence)
                index += 1

        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            words = {w.lower() for w in re.findall(r"[A-Za-z0-9_/-]+", sentence)}
            overlap = len(query_words & words)
            if overlap:
                scored_sentences.append((overlap, source.score, source_number, sentence))

    scored_sentences.sort(reverse=True)
    selected = scored_sentences[:3]

    if not selected:
        return (
            "The retrieved sources are related, but I could not extract a direct answer. "
            "Please review the cited chunks below."
        )

    best_overlap = selected[0][0]
    selected = [item for item in selected if item[0] >= max(1, best_overlap - 1)]
    lines = [f"{sentence} [{source_number}]" for _, _, source_number, sentence in selected[:3]]
    return " ".join(lines)


def generate_answer(question: str, sources: list[Source]) -> tuple[str, str]:
    try:
        answer = answer_with_nvidia(question, sources)
    except Exception:
        answer = None

    if answer:
        return answer, "nvidia"

    answer = answer_extractive(question, sources)
    return answer, "extractive-fallback"
