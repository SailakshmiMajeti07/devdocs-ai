def precision_at_k(retrieved, relevant, k):
    """
    Calculate Precision@K.
    """

    if k <= 0:
        raise ValueError("K must be positive")

    retrieved_k = retrieved[:k]

    relevant_count = sum(
        1 for item in retrieved_k
        if item in relevant
    )

    return relevant_count / k


def recall_at_k(retrieved, relevant, k):
    """
    Calculate Recall@K.
    """

    if k <= 0:
        raise ValueError("K must be positive")

    if not relevant:
        return 0.0

    retrieved_k = retrieved[:k]

    relevant_count = sum(
        1 for item in retrieved_k
        if item in relevant
    )

    return relevant_count / len(relevant)


def hit_rate_at_k(retrieved, relevant, k):
    """
    Calculate Hit Rate@K.
    """

    if k <= 0:
        raise ValueError("K must be positive")

    retrieved_k = retrieved[:k]

    for item in retrieved_k:
        if item in relevant:
            return 1.0

    return 0.0