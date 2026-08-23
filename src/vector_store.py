from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from src.chunking import Chunk
from src.config import CONFIG_FILE, INDEX_FILE, METADATA_FILE, VECTOR_STORE_DIR
from src.embeddings import EmbeddingInfo


def save_store(chunks: list[Chunk], embeddings: np.ndarray, info: EmbeddingInfo) -> None:
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatIP(info.dimension)
    index.add(embeddings.astype("float32"))

    faiss.write_index(index, str(INDEX_FILE))
    METADATA_FILE.write_text(
        json.dumps([asdict(chunk) for chunk in chunks], indent=2),
        encoding="utf-8",
    )
    CONFIG_FILE.write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")


def load_store(
    index_file: Path = INDEX_FILE,
    metadata_file: Path = METADATA_FILE,
    config_file: Path = CONFIG_FILE,
):
    if not index_file.exists() or not metadata_file.exists() or not config_file.exists():
        raise FileNotFoundError(
            "Vector store is missing. Run `python build_index.py` first."
        )

    index = faiss.read_index(str(index_file))
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    config = json.loads(config_file.read_text(encoding="utf-8"))
    return index, metadata, config

