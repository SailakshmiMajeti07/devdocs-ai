from app.document_loader import extract_pdf, extract_txt


def test_extract_txt():
    result = extract_txt("data/uploads/sample.txt")

    assert len(result) == 1
    assert result[0]["filename"] == "sample.txt"
    assert result[0]["page"] is None
    assert "DevDocs AI" in result[0]["text"]


def test_extract_pdf():
    result = extract_pdf("data/uploads/sample.pdf")

    assert len(result) >= 1
    assert result[0]["filename"] == "sample.pdf"
    assert result[0]["page"] == 1
    assert "DevDocs AI" in result[0]["text"]

import pytest
from app.document_loader import load_document, load_multiple_documents


def test_load_document():
    result = load_document("data/uploads/sample.pdf")

    assert len(result) >= 1
    assert result[0]["filename"] == "sample.pdf"


def test_load_multiple_documents():
    files = [
        "data/uploads/sample.pdf",
        "data/uploads/sample.txt"
    ]

    result = load_multiple_documents(files)

    assert len(result) == 2
    assert result[0]["filename"] == "sample.pdf"
    assert result[1]["filename"] == "sample.txt"


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_document("data/uploads/missing.pdf")


def test_unsupported_file():
    with pytest.raises(ValueError):
        load_document("data/uploads/sample.docx")