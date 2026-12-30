
import numpy as np

from app.embedding import generate_embeddings


def search_documents(query, index, chunks, top_k=3):
    """
    Search for the most relevant document chunks
    using the FAISS index.
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if index.ntotal == 0:
        raise ValueError("FAISS index is empty")

    if index.ntotal != len(chunks):
        raise ValueError(
            "Number of indexed vectors and chunks do not match"
        )

    # Step 1: Generate embedding for the user query
    query_embedding = generate_embeddings([query])

    # Step 2: Convert query embedding to float32
    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # Step 3: Search FAISS for nearest vectors
    distances, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    # Step 4: Collect matching document chunks
    results = []

    for distance, chunk_index in zip(
        distances[0],
        indices[0]
    ):

        if chunk_index == -1:
            continue

        result = chunks[int(chunk_index)].copy()

        result["distance"] = float(distance)

        results.append(result)

    return results
