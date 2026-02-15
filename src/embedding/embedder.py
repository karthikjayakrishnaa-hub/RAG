import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    _HAS_ST = True
except Exception:
    _HAS_ST = False


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dim: int = 384):
        self.model_name = model_name
        self.dim = dim

        if _HAS_ST:
            self.model = SentenceTransformer(model_name)
            # try to infer dim
            try:
                self.dim = self.model.get_sentence_embedding_dimension()
            except Exception:
                pass
        else:
            self.model = None

    def _text_hash_vector(self, text: str):
        # deterministic pseudo-embedding fallback using simple hashing
        h = np.frombuffer(text.encode('utf-8', errors='ignore'), dtype=np.uint8).astype(np.float32)
        if h.size == 0:
            vec = np.zeros(self.dim, dtype=np.float32)
        else:
            # tile/truncate to desired dim
            tiled = np.tile(h, int(np.ceil(self.dim / h.size)))[: self.dim]
            vec = tiled / (np.linalg.norm(tiled) + 1e-12)
        return vec

    def embed_texts(self, texts):
        if _HAS_ST and self.model is not None:
            embeddings = self.model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return embeddings

        # fallback
        vecs = [self._text_hash_vector(t) for t in texts]
        return np.vstack(vecs)


if __name__ == "__main__":
    sample_chunks = [
        "Deep learning uses neural networks for representation learning.",
        "Backpropagation is used to train neural networks.",
        "I love eating pizza on weekends."
    ]

    embedder = Embedder()
    vectors = embedder.embed_texts(sample_chunks)

    print("Embedding shape:", vectors.shape)
    print("First vector (first 5 values):", vectors[0][:5])
