from dataclasses import dataclass
import re

from src.pdf_loader import PageText


@dataclass
class Chunk:
    id: str
    document: str
    page: int
    chunk_index: int
    text: str


def split_into_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def overlap_sentences(sentences: list[str], overlap: int) -> list[str]:
    if overlap <= 0:
        return []

    selected = []
    total = 0
    for sentence in reversed(sentences):
        selected.insert(0, sentence)
        total += len(sentence) + 1
        if total >= overlap:
            break
    return selected


def chunk_page(page: PageText, chunk_size: int, overlap: int) -> list[Chunk]:
    sentences = split_into_sentences(page.text)
    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0
    chunk_index = 0

    for sentence in sentences:
        sentence_len = len(sentence)
        if current and current_len + sentence_len + 1 > chunk_size:
            chunk_text = " ".join(current).strip()
            chunks.append(
                Chunk(
                    id=f"{page.document}:p{page.page}:c{chunk_index}",
                    document=page.document,
                    page=page.page,
                    chunk_index=chunk_index,
                    text=chunk_text,
                )
            )
            chunk_index += 1

            current = overlap_sentences(current, overlap)
            current.append(sentence)
            current_len = sum(len(item) for item in current)
        else:
            current.append(sentence)
            current_len += sentence_len + 1

    if current:
        chunk_text = " ".join(current).strip()
        chunks.append(
            Chunk(
                id=f"{page.document}:p{page.page}:c{chunk_index}",
                document=page.document,
                page=page.page,
                chunk_index=chunk_index,
                text=chunk_text,
            )
        )

    return chunks


def chunk_pages(pages: list[PageText], chunk_size: int, overlap: int) -> list[Chunk]:
    all_chunks = []
    for page in pages:
        all_chunks.extend(chunk_page(page, chunk_size, overlap))
    return all_chunks
