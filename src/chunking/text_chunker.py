def chunk_text(
    text: str,
    chunk_size: int = 400,
    overlap: int = 50
):
    words = text.split()
    chunks = []

    start = 0
    text_length = len(words)

    while start < text_length:
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":
    sample_text = " ".join([f"word{i}" for i in range(1200)])
    chunks = chunk_text(sample_text)

    print(f"Total chunks: {len(chunks)}")
    print("First chunk length:", len(chunks[0].split()))
