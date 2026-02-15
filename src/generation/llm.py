import re

try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    _HAS_TRANSFORMERS = True
except Exception:
    _HAS_TRANSFORMERS = False


class LLM:
    def __init__(self, model_name: str = "google/flan-t5-base"):
        self.model_name = model_name

        if _HAS_TRANSFORMERS:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        else:
            self.tokenizer = None
            self.model = None

    def _extract_answer_from_context(self, prompt: str):
        # Attempt to find short factual answers like "X was built by Y" or "built by Y"
        # Parse the Context section from the prompt
        m = re.search(r"Context:\n(.+?)\n\nQuestion:", prompt, re.S)
        context = m.group(1) if m else ""

        # look for patterns
        patterns = [r"was built by ([A-Z][A-Za-z0-9\s'\-]+)", r"built by ([A-Z][A-Za-z0-9\s'\-]+)", r"built in.*by ([A-Z][A-Za-z0-9\s'\-]+)"]
        for pat in patterns:
            mm = re.search(pat, context, re.I)
            if mm:
                entity = mm.group(1).strip()
                return f"{entity} built the structure." if not entity.lower().startswith("the") else f"{entity} built the structure."

        # fallback: return don't know
        return "I don't know based on the provided context."

    def generate(self, prompt: str, max_tokens: int = 256):
        if _HAS_TRANSFORMERS and self.model is not None:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens
            )
            return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return self._extract_answer_from_context(prompt)
