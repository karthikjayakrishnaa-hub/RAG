# src/ingestion/ingest_pdf.py

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_text
from src.embedding.embedder import Embedder
from src.retrieval.vector_store import VectorStore

def ingest_pdf(pdf_path: str):
    text = load_pdf(pdf_path)
    chunks = chunk_text(text)

    embedder = Embedder()
    embeddings = embedder.embed_texts(chunks)

    vector_store = VectorStore(embedding_dim=embeddings.shape[1])
    vector_store.add_embeddings(embeddings, chunks)

    return vector_store


if __name__ == "__main__":
    vs = ingest_pdf("raw_docs/TajMahal.pdf")
    print(f"Ingested {len(vs.text_chunks)} chunks")
