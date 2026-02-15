import numpy as np


class HallucinationDetector:
    def __init__(self, similarity_threshold: float = 0.35):
        self.similarity_threshold = similarity_threshold

    def _looks_like_reference(self, text: str) -> bool:
        if not text:
            return False
        patterns = [
            "journal", "vol.", "pp.", "press",
            "proceedings", "ed.", "thames", "hudson"
        ]
        t = text.lower()
        return any(p in t for p in patterns)

    def _requires_explicit_fact(self, question: str) -> bool:
        if not question:
            return False
        triggers = ["who", "when", "why", "built", "founded", "constructed"]
        q = question.lower()
        return any(t in q for t in triggers)

    def check(self, retrieved_chunks, answer: str, question: str):
        # handle empty retrievals
        if not retrieved_chunks:
            return {
                "is_hallucinated": True,
                "reason": "No retrieved context",
                "confidence": 0.0
            }

        scores = [r.get("score", 0.0) for r in retrieved_chunks]
        max_score = max(scores) if scores else 0.0
        avg_score = float(np.mean(scores)) if scores else 0.0

        # 1. Weak retrieval
        if max_score < self.similarity_threshold:
            return {
                "is_hallucinated": True,
                "reason": "Low retrieval confidence",
                "confidence": max_score or 0.0
            }

        # 2. Reference-style answer
        if self._looks_like_reference(answer):
            return {
                "is_hallucinated": True,
                "reason": "Answer resembles citation/reference text",
                "confidence": 0.1
            }

        # 3. Context grounding check
        context_text = " ".join([r.get("text", "") for r in retrieved_chunks]).lower()
        answer_words = set(answer.lower().split()) if answer else set()
        overlap = sum(1 for w in answer_words if w in context_text)
        overlap_ratio = overlap / max(len(answer_words), 1)

        if overlap_ratio < 0.2:
            return {
                "is_hallucinated": True,
                "reason": "Answer not sufficiently grounded in context",
                "confidence": max(avg_score, 0.0)
            }

        # 4. Question intent validation
        if self._requires_explicit_fact(question):
            # factual answers should be short & explicit
            if len(answer.split()) > 20:
                return {
                    "is_hallucinated": True,
                    "reason": "No explicit factual entity found in context",
                    "confidence": 0.2
                }

        return {
            "is_hallucinated": False,
            "reason": "Answer grounded in retrieved context",
            "confidence": avg_score
        }
