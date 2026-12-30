
from app.embedding import generate_embeddings


def test_generate_embeddings():
    texts = [
        "Python is a programming language.",
        "Java is used for software development.",
        "The weather is sunny today."
    ]

    embeddings = generate_embeddings(texts)

    assert embeddings.shape == (3, 384)


def test_single_text_embedding():
    texts = ["Python is easy to learn."]

    embeddings = generate_embeddings(texts)

    assert embeddings.shape == (1, 384)


def test_embeddings_are_numeric():
    texts = ["Artificial intelligence is interesting."]

    embeddings = generate_embeddings(texts)

    assert embeddings.dtype.kind == "f"
