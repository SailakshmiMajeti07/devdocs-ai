
from openai import OpenAI
import os
from dotenv import load_dotenv


# Load environment variables from .env
load_dotenv()


def generate_answer(question, retrieved_chunks, client=None):
    """
    Generate an answer using retrieved document context.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    if not retrieved_chunks:
        return "I couldn't find relevant information in the uploaded documents."

    # Create OpenAI client if one was not provided
    if client is None:
        client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )

    # Combine retrieved chunks into context
    context = "\n\n".join(
        [
            f"Source: {chunk['filename']}, Page: {chunk['page']}\n"
            f"Content: {chunk['text']}"
            for chunk in retrieved_chunks
        ]
    )

    # Send context and question to OpenAI
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        instructions=(
            "You are a technical documentation assistant. "
            "Answer questions using only the provided document context. "
            "If the answer is not present in the context, "
            "clearly say that the uploaded documents do not contain "
            "enough information. Do not invent facts."
        ),
        input=(
            f"Document Context:\n{context}\n\n"
            f"User Question:\n{question}"
        )
    )

    return response.output_text
