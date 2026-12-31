
import numpy as np

from app.vector_store import create_faiss_index, add_embeddings
from app.rag_pipeline import answer_question
from app.embedding import generate_embeddings


class FakeResponses:
    def create(self, **kwargs):
        return type(
            "Response",
            (),
            {"output_text": "Python is a programming language."}
        )()


class FakeClient:
    def __init__(self):
        self.responses = FakeResponses()


def test_answer_question():

    # Generate a real 384-dimensional document embedding
    chunks = [
        {
            "filename": "sample.pdf",
            "page": 1,
            "text": "Python is a programming language."
        }
    ]

    embeddings = generate_embeddings(
        [chunks[0]["text"]]
    )

    # Create a FAISS index with matching dimension
    index = create_faiss_index(dimension=384)

    add_embeddings(index, embeddings)

    # Test complete RAG pipeline
    result = answer_question(
        question="What is Python?",
        index=index,
        chunks=chunks,
        top_k=1,
        client=FakeClient()
    )

    assert result["answer"] == "Python is a programming language."
    assert len(result["sources"]) == 1
    assert result["sources"][0]["filename"] == "sample.pdf"
    assert result["sources"][0]["page"] == 1
