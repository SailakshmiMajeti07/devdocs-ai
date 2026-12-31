from evaluation.evaluator import evaluate_retrieval


def test_evaluate_retrieval(monkeypatch):
    chunks = [
        {
            "filename": "sample.txt",
            "page": None,
            "text": "Python is used for backend development."
        },
        {
            "filename": "sample.pdf",
            "page": 1,
            "text": "Python is a programming language."
        }
    ]

    def fake_search_documents(query, index, chunks, top_k):
        return chunks

    monkeypatch.setattr(
        "evaluation.evaluator.search_documents",
        fake_search_documents
    )

    test_cases = [
        {
            "query": "What is Python used for?",
            "relevant_chunks": [chunks[0]]
        }
    ]

    results = evaluate_retrieval(
        test_cases=test_cases,
        index=None,
        chunks=chunks,
        k=2
    )

    assert len(results) == 1
    assert results[0]["precision@k"] == 0.5
    assert results[0]["recall@k"] == 1.0
    assert results[0]["hit_rate@k"] == 1.0


def test_evaluate_retrieval_invalid_k():
    try:
        evaluate_retrieval(
            test_cases=[],
            index=None,
            chunks=[],
            k=0
        )
        assert False, "Expected ValueError"
    except ValueError:
        pass