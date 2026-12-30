
import pymupdf
from pathlib import Path


def extract_pdf(file_path):
    """
    Extract text from a PDF document page by page.

    Returns a list of dictionaries containing:
    filename, page number and extracted text.
    """

    documents = []

    file_path = Path(file_path)

    with pymupdf.open(file_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text()

            documents.append({
                "filename": file_path.name,
                "page": page_number,
                "text": text
            })

    return documents



def extract_txt(file_path):
    """
    Extract text from a TXT document.

    Returns a dictionary containing:
    filename, page number and extracted text.
    """

    file_path = Path(file_path)

    text = file_path.read_text(encoding="utf-8")

    return [{
        "filename": file_path.name,
        "page": None,
        "text": text
    }]

def load_document(file_path):
    """
    Load a document based on its file extension.
    Supports PDF and TXT files.
    """

    file_path = Path(file_path)

    extension = file_path.suffix.lower()

    if extension not in [".pdf", ".txt"]:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    if extension == ".pdf":
        return extract_pdf(file_path)

    elif extension == ".txt":
        return extract_txt(file_path)

def load_multiple_documents(file_paths):
    """
    Load multiple PDF and TXT documents.
    """

    all_documents = []

    for file_path in file_paths:
        documents = load_document(file_path)
        all_documents.extend(documents)

    return all_documents