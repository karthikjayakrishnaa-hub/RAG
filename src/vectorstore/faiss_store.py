import os
import json
import numpy as np

try:
    import faiss
    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False


class FAISSStore:
    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.text_chunks = []
        if _HAS_FAISS:
            self.index = faiss.IndexFlatIP(self.embedding_dim)
        else:
            # fallback in-memory numpy index
            self._embeddings = np.zeros((0, self.embedding_dim), dtype=np.float32)

    def add_embeddings(self, embeddings, chunks):
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError("Embeddings dimension mismatch")

        if len(embeddings) != len(chunks):
            raise ValueError("Embeddings and chunks length mismatch")

        if _HAS_FAISS:
            self.index.add(embeddings)
        else:
            if self._embeddings.size == 0:
                self._embeddings = embeddings
            else:
                self._embeddings = np.vstack([self._embeddings, embeddings])

        self.text_chunks.extend(chunks)

    def search(self, query_embedding, top_k: int = 3):
        qe = np.asarray(query_embedding, dtype=np.float32)
        if qe.ndim == 1:
            qe = qe.reshape(1, -1)

        if _HAS_FAISS:
            scores, indices = self.index.search(qe, top_k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1 or idx >= len(self.text_chunks):
                    continue
                results.append({"score": float(score), "text": self.text_chunks[idx]})
            return results

        # numpy fallback
        if self._embeddings.size == 0:
            return []

        scores = qe.dot(self._embeddings.T)[0]
        top_idx = np.argsort(-scores)[:top_k]
        results = []
        for idx in top_idx:
            results.append({"score": float(scores[idx]), "text": self.text_chunks[idx]})
        return results

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        if _HAS_FAISS:
            faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        else:
            np.save(os.path.join(path, "embeddings.npy"), self._embeddings)

        with open(os.path.join(path, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(self.text_chunks, f)

    @classmethod
    def load(cls, path: str):
        if not os.path.exists(path):
            return cls()

        inst = cls()
        if _HAS_FAISS:
            idx_path = os.path.join(path, "index.faiss")
            if os.path.exists(idx_path):
                inst.index = faiss.read_index(idx_path)
                inst.embedding_dim = inst.index.d
        else:
            emb_path = os.path.join(path, "embeddings.npy")
            if os.path.exists(emb_path):
                inst._embeddings = np.load(emb_path)
                if inst._embeddings.ndim == 2:
                    inst.embedding_dim = inst._embeddings.shape[1]

        chunks_path = os.path.join(path, "chunks.json")
        if os.path.exists(chunks_path):
            with open(chunks_path, "r", encoding="utf-8") as f:
                inst.text_chunks = json.load(f)

        return inst
