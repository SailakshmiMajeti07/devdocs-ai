
from app.retriever import search_documents
from app.answer_generator import generate_answer


def answer_question(question, index, chunks, top_k=3, client=None):
    """
    Retrieve relevant document chunks and generate an answer.
    """

    # Step 1: Retrieve relevant document chunks
    retrieved_chunks = search_documents(
        query=question,
        index=index,
        chunks=chunks,
        top_k=top_k
    )

    # Step 2: Generate an answer using retrieved context
    answer = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
        client=client
    )

    # Step 3: Return answer and source information
    sources = [
        {
            "filename": chunk["filename"],
            "page": chunk["page"],
            "text": chunk["text"]
        }
        for chunk in retrieved_chunks
    ]

    return {
        "answer": answer,
        "sources": sources
    }
