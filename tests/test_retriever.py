
import numpy as np
import pytest

from app.vector_store import create_faiss_index, add_embeddings
from app.retriever import search_documents


def create_test_data():
    """Create a small FAISS index for testing."""

    index = create_faiss_index(dimension=3)

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

    add_embeddings(index, embeddings)

    chunks = [
        {
            "filename": "python.pdf",
            "page": 1,
            "text": "Python is a programming language."
        },
        {
            "filename": "java.pdf",
            "page": 2,
            "text": "Java is used for software development."
        },
        {
            "filename": "ai.txt",
            "page": None,
            "text": "Artificial intelligence."
        }
    ]

    return index, chunks


def test_search_documents(monkeypatch):
    index, chunks = create_test_data()

    # Use a controlled query vector for predictable testing.
    monkeypatch.setattr(
        "app.retriever.generate_embeddings",
        lambda texts: np.array([[0.9, 0.0, 0.0]], dtype=np.float32)
    )

    results = search_documents(
        query="What is Python?",
        index=index,
        chunks=chunks,
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["filename"] == "python.pdf"
    assert results[0]["text"] == "Python is a programming language."
    assert results[0]["distance"] < results[1]["distance"]


def test_top_k_larger_than_index(monkeypatch):
    index, chunks = create_test_data()

    monkeypatch.setattr(
        "app.retriever.generate_embeddings",
        lambda texts: np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    )

    results = search_documents(
        "Python",
        index,
        chunks,
        top_k=10
    )

    assert len(results) == 3


def test_empty_query():
    index, chunks = create_test_data()

    with pytest.raises(ValueError):
        search_documents("", index, chunks)


def test_invalid_top_k():
    index, chunks = create_test_data()

    with pytest.raises(ValueError):
        search_documents("Python", index, chunks, top_k=0)


def test_empty_index():
    index = create_faiss_index(dimension=3)

    with pytest.raises(ValueError):
        search_documents("Python", index, [])


def test_chunk_index_mismatch():
    index, chunks = create_test_data()

    with pytest.raises(ValueError):
        search_documents("Python", index, chunks[:2])
