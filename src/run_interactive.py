from src.pipeline.rag_pipeline import RAGPipeline
from src.embedding.embedder import Embedder
from src.vectorstore.faiss_store import FAISSStore
from src.llm.local_llm import LocalLLM
from src.safety.hallucination import HallucinationDetector

def main():
    # 1. Initialize components
    embedder = Embedder()
    vector_store = FAISSStore.load("data/faiss_index")
    llm = LocalLLM()
    detector = HallucinationDetector()

    # 2. Build pipeline
    rag = RAGPipeline(embedder, vector_store, llm, detector)

    print("📚 Welcome to the Taj Mahal RAG QA system!")
    print("Type your question and press Enter. Type 'exit' to quit.\n")

    while True:
        question = input("❓ Your question: ")
        if question.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break

        response = rag.answer(question)
        print(f"\n💡 Answer: {response['answer']}")
        print(f"🧮 Confidence: {response['confidence']:.2f}")
        print(f"📝 Reason: {response['reason']}")
        print(f"📂 Sources: {response['sources'][:1]}...\n")  # Show first source only
