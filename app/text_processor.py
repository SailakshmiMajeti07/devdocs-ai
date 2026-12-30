import re


def clean_text(text):
    """
    Clean extracted document text.
    """

    # Remove null characters
    text = text.replace("\x00", "")

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove trailing spaces from lines
    text = re.sub(r"[ \t]+\n", "\n", text)

    # Replace excessive blank lines with two newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

def chunk_text(text, chunk_size=500, overlap=100):
    """
    Divide text into overlapping chunks.
    Prefer word boundaries when creating chunks.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size"
        )

    text = clean_text(text)

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        next_start = max(start + 1, end - overlap)

        # Avoid starting in the middle of a word.
        next_boundary = text.find(" ", next_start)

        if next_boundary != -1 and next_boundary < end:
            next_start = next_boundary + 1

        start = next_start

    return chunks


def process_documents(documents, chunk_size=500, overlap=100):
    """
    Clean and chunk multiple extracted documents.
    Preserve filename and page metadata.
    """

    processed_chunks = []

    for document in documents:

        cleaned_text = clean_text(document["text"])

        chunks = chunk_text(
            cleaned_text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk in chunks:

            processed_chunks.append({
                "filename": document["filename"],
                "page": document["page"],
                "text": chunk
            })

    return processed_chunks