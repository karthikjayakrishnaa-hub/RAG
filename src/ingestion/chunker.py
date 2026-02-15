import re

def is_reference_chunk(text: str) -> bool:
    reference_patterns = [
        r"\bjournal\b",
        r"\bvol\b",
        r"\bno\b",
        r"\bed\.\b",
        r"\bpress\b",
        r"\bthames\b",
        r"\bhudson\b",
        r"\bproceedings\b"
    ]
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in reference_patterns)


def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk and not is_reference_chunk(chunk):
            chunks.append(chunk)

        start = end - overlap

    return chunks
