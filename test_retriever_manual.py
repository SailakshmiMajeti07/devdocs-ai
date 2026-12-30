
from app.document_loader import load_multiple_documents
from app.text_processor import process_documents
from app.embedding import generate_embeddings

from app.vector_store import (
    create_faiss_index,
    add_embeddings
)

from app.retriever import search_documents


# Step 1: Load documents
files = [
    "data/uploads/sample.pdf",
    "data/uploads/sample.txt"
]

documents = load_multiple_documents(files)

print("EXTRACTED DOCUMENTS:", len(documents))


# Step 2: Clean and chunk documents
chunks = process_documents(
    documents,
    chunk_size=100,
    overlap=20
)

print("TOTAL CHUNKS:", len(chunks))


# Step 3: Generate document embeddings
texts = [chunk["text"] for chunk in chunks]

embeddings = generate_embeddings(texts)

print("EMBEDDING SHAPE:", embeddings.shape)


# Step 4: Create FAISS index
index = create_faiss_index(dimension=384)

add_embeddings(index, embeddings)

print("VECTORS STORED:", index.ntotal)


# Step 5: Ask a question
query = "What is Python used for?"

print("\nUSER QUESTION:", query)


# Step 6: Retrieve relevant chunks
results = search_documents(
    query=query,
    index=index,
    chunks=chunks,
    top_k=3
)


# Step 7: Display retrieved results
print("\nRETRIEVED DOCUMENT CHUNKS:")

for number, result in enumerate(results, start=1):

    print(f"\nRESULT {number}")

    print("Filename:", result["filename"])
    print("Page:", result["page"])
    print("Distance:", round(result["distance"], 4))
    print("Text:", result["text"])


print("\nSEMANTIC RETRIEVAL TEST COMPLETED!")
