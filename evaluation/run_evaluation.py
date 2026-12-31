from pathlib import Path

from app.document_loader import load_multiple_documents
from app.text_processor import process_documents
from app.embedding import generate_embeddings
from app.vector_store import create_faiss_index, add_embeddings

from evaluation.evaluator import evaluate_retrieval


# Step 1: Load sample documents
project_root = Path(__file__).resolve().parent.parent

file_paths = [
    project_root / "data" / "uploads" / "sample.pdf",
    project_root / "data" / "uploads" / "sample.txt"
]

documents = load_multiple_documents(file_paths)


# Step 2: Clean and chunk documents
chunks = process_documents(
    documents,
    chunk_size=500,
    overlap=100
)


# Step 3: Generate embeddings
texts = [chunk["text"] for chunk in chunks]

embeddings = generate_embeddings(texts)


# Step 4: Create FAISS index
index = create_faiss_index(
    dimension=embeddings.shape[1]
)

add_embeddings(index, embeddings)


# Step 5: Identify relevant document chunks
pdf_chunk = next(
    chunk for chunk in chunks
    if chunk["filename"] == "sample.pdf"
)

txt_chunk = next(
    chunk for chunk in chunks
    if chunk["filename"] == "sample.txt"
)


# Step 6: Prepare evaluation questions
test_cases = [
    {
        "query": "What is Python used for?",
        "relevant_chunks": [txt_chunk]
    },
    {
        "query": "What is Python as a programming language?",
        "relevant_chunks": [pdf_chunk]
    }
]


# Step 7: Evaluate retrieval
results = evaluate_retrieval(
    test_cases=test_cases,
    index=index,
    chunks=chunks,
    k=2
)


# Step 8: Display results
print("\nRETRIEVAL EVALUATION RESULTS")
print("=" * 50)

for result in results:

    print(f"\nQuery: {result['query']}")

    print(f"Precision@2: {result['precision@k']:.2f}")
    print(f"Recall@2: {result['recall@k']:.2f}")
    print(f"Hit Rate@2: {result['hit_rate@k']:.2f}")