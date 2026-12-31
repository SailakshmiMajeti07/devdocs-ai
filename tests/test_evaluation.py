from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k
)


def test_precision_at_k():

    retrieved = ["A", "B", "C"]
    relevant = ["A", "C", "D"]

    result = precision_at_k(retrieved, relevant, 3)

    assert result == 2 / 3


def test_recall_at_k():

    retrieved = ["A", "B", "C"]
    relevant = ["A", "C", "D"]

    result = recall_at_k(retrieved, relevant, 3)

    assert result == 2 / 3


def test_hit_rate_at_k():

    retrieved = ["A", "B", "C"]
    relevant = ["A", "C", "D"]

    result = hit_rate_at_k(retrieved, relevant, 3)

    assert result == 1.0


def test_hit_rate_when_no_relevant_result():

    retrieved = ["A", "B", "C"]
    relevant = ["D", "E"]

    result = hit_rate_at_k(retrieved, relevant, 3)

    assert result == 0.0


def test_recall_when_no_relevant_documents():

    retrieved = ["A", "B", "C"]
    relevant = []

    result = recall_at_k(retrieved, relevant, 3)

    assert result == 0.0


def test_invalid_k():

    retrieved = ["A", "B"]
    relevant = ["A"]

    try:
        precision_at_k(retrieved, relevant, 0)
        assert False, "Expected ValueError"

    except ValueError:
        pass