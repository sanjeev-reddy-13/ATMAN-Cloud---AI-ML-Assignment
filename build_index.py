from src.chunking import chunk_pages
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, SOURCE_PDF_DIR
from src.embeddings import Embedder, content_hash
from src.pdf_loader import load_all_pdfs
from src.vector_store import save_store


def main() -> None:
    print(f"Reading PDFs from {SOURCE_PDF_DIR}")
    pages = load_all_pdfs(SOURCE_PDF_DIR)
    chunks = chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    texts = [chunk.text for chunk in chunks]

    print(f"Loaded {len(pages)} pages and created {len(chunks)} chunks")
    print(f"Content hash: {content_hash(texts)}")

    embedder = Embedder()
    print(f"Embedding backend: {embedder.info.backend} ({embedder.info.model_name})")
    embeddings = embedder.encode(texts)

    save_store(chunks, embeddings, embedder.info)
    print("Vector store saved to data/vector_store")


if __name__ == "__main__":
    main()

