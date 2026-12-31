
from types import SimpleNamespace

import pytest

from app.answer_generator import generate_answer


class FakeResponses:
    def create(self, **kwargs):
        return SimpleNamespace(
            output_text="Python is a programming language."
        )


class FakeClient:
    def __init__(self):
        self.responses = FakeResponses()


def test_generate_answer():
    chunks = [
        {
            "filename": "sample.pdf",
            "page": 1,
            "text": "Python is a programming language."
        }
    ]

    answer = generate_answer(
        "What is Python?",
        chunks,
        client=FakeClient()
    )

    assert answer == "Python is a programming language."


def test_empty_question():
    with pytest.raises(ValueError):
        generate_answer("", [], client=FakeClient())


def test_no_retrieved_chunks():
    answer = generate_answer(
        "What is Python?",
        [],
        client=FakeClient()
    )

    assert "couldn't find relevant information" in answer
