from src.pipeline.rag_pipeline import RAGPipeline
from src.embedding.embedder import Embedder
from src.vectorstore.faiss_store import FAISSStore
from src.generation.llm import LLM as LocalLLM
from src.safety.hallucination import HallucinationDetector

# 1. Create components
embedder = Embedder()
vector_store = FAISSStore.load("data/faiss_index")

# If the index is empty, ingest docs into the store so the pipeline has context
if not vector_store.text_chunks:
    from src.ingestion.ingest_docs import ingest

    vector_store = ingest(data_dir="data/raw_docs", index_path="data/faiss_index")

llm = LocalLLM()
detector = HallucinationDetector()

# 2. Build RAG pipeline
rag = RAGPipeline(
    embedder=embedder,
    vector_store=vector_store,
    llm=llm,
    detector=detector
)

# 3. Ask question
response = rag.answer("Who built the Taj Mahal?")
print(response)
vector_store.save("data/faiss_index")  # Save any updates to the vector store