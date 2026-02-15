from src.generation.prompt import build_prompt

class RAGPipeline:
    def __init__(self, embedder, vector_store, llm, detector):
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm = llm
        self.detector = detector

    def answer(self, question, top_k=3):
        # 1. Embed question
        query_embedding = self.embedder.embed_texts([question])

        # 2. Retrieve chunks
        retrieved = self.vector_store.search(
            query_embedding, top_k=top_k
        )

        # 3. Build context
        context_chunks = [r["text"] for r in retrieved]

        # 4. Prompt LLM
        prompt = build_prompt(context_chunks, question)
        answer = self.llm.generate(prompt)

        # 5. Safety check
        safety = self.detector.check(
            retrieved_chunks=retrieved,
            answer=answer,
            question=question
        )

        # 6. Final decision
        if safety["is_hallucinated"]:
            answer = "I don't know based on the provided context."

        return {
            "question": question,
            "answer": answer,
            "confidence": safety["confidence"],
            "reason": safety["reason"],
            "sources": context_chunks
        }
