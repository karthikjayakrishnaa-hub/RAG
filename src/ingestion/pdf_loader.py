from pypdf import PdfReader

def load_pdf(path: str) -> str:
    """
    Load a PDF file and extract all readable text.

    Args:
        path (str): Path to the PDF file

    Returns:
        str: Extracted text from the PDF
    """
    reader = PdfReader(path)
    full_text = []

    for page_num, page in enumerate(reader.pages):
        try:
            text = page.extract_text()
            if text:
                full_text.append(text)
        except Exception as e:
            print(f"Warning: Failed to read page {page_num}: {e}")

    return "\n".join(full_text)
