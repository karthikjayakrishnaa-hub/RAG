import os
from glob import glob
from typing import List

from src.chunking.text_chunker import chunk_text
from src.embedding.embedder import Embedder
from src.vectorstore.faiss_store import FAISSStore


def _read_txt_files(data_dir: str) -> List[str]:
    txt_files = glob(os.path.join(data_dir, "*.txt"))
    docs = []
    for p in txt_files:
        with open(p, "r", encoding="utf-8") as f:
            docs.append(f.read())
    return docs


def ingest(data_dir: str = "data/raw_docs", index_path: str = "data/faiss_index") -> FAISSStore:
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(index_path, exist_ok=True)

    docs = _read_txt_files(data_dir)
    if not docs:
        return FAISSStore.load(index_path)

    embedder = Embedder()
    store = FAISSStore.load(index_path)

    all_chunks = []
    for d in docs:
        chunks = chunk_text(d)
        all_chunks.extend(chunks)

    if not all_chunks:
        return store

    embeddings = embedder.embed_texts(all_chunks)
    store.add_embeddings(embeddings, all_chunks)
    store.save(index_path)

    return store


if __name__ == "__main__":
    s = ingest()
    print("Ingested and saved index with", len(s.text_chunks), "chunks")