import faiss
import numpy as np

class VectorStore:
    def __init__(self, embedding_dim: int):
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.text_chunks = []

    def add_embeddings(self, embeddings, chunks):
        if len(embeddings) != len(chunks):
            raise ValueError("Embeddings and chunks length mismatch")

        self.index.add(embeddings)
        self.text_chunks.extend(chunks)

    def search(self, query_embedding, top_k=3):
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            results.append({
                "score": float(score),
                "text": self.text_chunks[idx]
            })

        return results
