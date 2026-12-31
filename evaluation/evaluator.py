from app.retriever import search_documents

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k
)


def evaluate_retrieval(test_cases, index, chunks, k=3):
    """
    Evaluate semantic retrieval using Precision@K,
    Recall@K and Hit Rate@K.
    """

    if k <= 0:
        raise ValueError("K must be positive")

    results = []

    for test_case in test_cases:

        query = test_case["query"]
        relevant_chunks = test_case["relevant_chunks"]

        # Retrieve matching document chunks
        retrieved_chunks = search_documents(
            query=query,
            index=index,
            chunks=chunks,
            top_k=k
        )

        # Create unique identities for chunks
        retrieved_ids = [
            (
                chunk["filename"],
                chunk["page"],
                chunk["text"]
            )
            for chunk in retrieved_chunks
        ]

        relevant_ids = [
            (
                chunk["filename"],
                chunk["page"],
                chunk["text"]
            )
            for chunk in relevant_chunks
        ]

        # Calculate evaluation metrics
        precision = precision_at_k(
            retrieved_ids, relevant_ids, k
        )

        recall = recall_at_k(
            retrieved_ids, relevant_ids, k
        )

        hit_rate = hit_rate_at_k(
            retrieved_ids, relevant_ids, k
        )

        results.append({
            "query": query,
            "precision@k": precision,
            "recall@k": recall,
            "hit_rate@k": hit_rate
        })

    return results