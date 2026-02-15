import numpy as np
from src.embedding.embedder import Embedder
from src.retrieval.vector_store import VectorStore

chunks = [
    "Deep learning uses neural networks.",
    "Backpropagation trains neural networks.",
    "Pizza is my favorite food."
]

embedder = Embedder()
embeddings = embedder.embed_texts(chunks)

vector_store = VectorStore(embedding_dim=embeddings.shape[1])
vector_store.add_embeddings(embeddings, chunks)

query = "How are neural networks trained?"
query_embedding = embedder.embed_texts([query])

results = vector_store.search(query_embedding, top_k=2)

for r in results:
    print("Score:", r["score"])
    print("Text:", r["text"])
    print("-----")
