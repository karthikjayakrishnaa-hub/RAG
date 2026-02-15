def build_prompt(context_chunks, question):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a factual question answering system.

Rules:
- Answer in 1–3 clear sentences.
- Do NOT list references, citations, or authors.
- Use only the provided context.
- If the answer is not explicitly stated, say:
  "I don't know based on the provided context."

Context:
{context}

Question:
{question}

Answer (concise factual explanation):
"""
    return prompt.strip()
