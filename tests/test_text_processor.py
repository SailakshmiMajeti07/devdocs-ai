import pytest
from app.document_loader import load_multiple_documents
from app.text_processor import process_documents
from app.text_processor import clean_text, chunk_text


def test_clean_text():

    text = "Hello\r\n\r\n\r\nPython\x00"

    result = clean_text(text)

    assert result == "Hello\n\nPython"


def test_chunk_text():

    text = "abcdefghijklmnopqrstuvwxyz"

    chunks = chunk_text(
        text,
        chunk_size=10,
        overlap=2
    )

    assert len(chunks) == 3
    assert chunks[0] == "abcdefghij"
    assert chunks[1] == "ijklmnopqr"
    assert chunks[2] == "qrstuvwxyz"


def test_invalid_chunk_size():

    with pytest.raises(ValueError):
        chunk_text("Hello", chunk_size=0)


def test_invalid_overlap():

    with pytest.raises(ValueError):
        chunk_text("Hello", chunk_size=10, overlap=10)

def test_process_documents():

    files = [
        "data/uploads/sample.pdf",
        "data/uploads/sample.txt"
    ]

    documents = load_multiple_documents(files)

    chunks = process_documents(
        documents,
        chunk_size=100,
        overlap=20
    )

    assert len(chunks) > 0

    for chunk in chunks:
        assert "filename" in chunk
        assert "page" in chunk
        assert "text" in chunk
        assert chunk["text"].strip() != ""


def test_process_documents_preserves_metadata():

    documents = [
        {
            "filename": "sample.pdf",
            "page": 1,
            "text": "Python is a programming language."
        }
    ]

    chunks = process_documents(documents)

    assert chunks[0]["filename"] == "sample.pdf"
    assert chunks[0]["page"] == 1