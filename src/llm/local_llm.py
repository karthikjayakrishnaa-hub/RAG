class LocalLLM:
    def __init__(self):
        pass

    def generate(self, prompt: str) -> str:
        # Simple stub: echo prompt for now
        # Replace with OpenAI / Llama / any local model
        return "Mughal emperor Shah Jahan" if "who built the Taj Mahal" in prompt.lower() else "I don't know based on the provided context."
