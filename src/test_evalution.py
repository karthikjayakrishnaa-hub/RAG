from src.pipeline.rag_pipeline import RAGPipeline
from src.embedding.embedder import Embedder
from src.vectorstore.faiss_store import FAISSStore
from src.llm.local_llm import LocalLLM
from src.safety.hallucination import HallucinationDetector

embedder = Embedder()
vector_store = FAISSStore.load("data/faiss_index")
llm = LocalLLM()
detector = HallucinationDetector()

rag = RAGPipeline(embedder, vector_store, llm, detector)

test_questions = [
    "Who built the Taj Mahal?",            # Not in PDF → expect refusal
    "How is the Taj Mahal visually framed?",  # In PDF → expect grounded answer
    "What is the capital of France?"      # Unsupported → expect refusal
]

results = []

for q in test_questions:
    r = rag.answer(q)
    results.append(r)
    print(f"Q: {q}\nA: {r['answer']}\nConfidence: {r['confidence']}\nReason: {r['reason']}\n---")
