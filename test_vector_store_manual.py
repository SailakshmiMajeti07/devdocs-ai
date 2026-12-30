
from app.document_loader import load_multiple_documents
from app.text_processor import process_documents
from app.embedding import generate_embeddings
from app.vector_store import (
    create_faiss_index,
    add_embeddings,
    save_faiss_index,
    load_faiss_index
)


# Step 1: Load sample documents
files = [
    "data/uploads/sample.pdf",
    "data/uploads/sample.txt"
]

documents = load_multiple_documents(files)

print("EXTRACTED DOCUMENTS:", len(documents))


# Step 2: Process documents into chunks
chunks = process_documents(
    documents,
    chunk_size=100,
    overlap=20
)

print("TOTAL CHUNKS:", len(chunks))


# Step 3: Generate embeddings
texts = [chunk["text"] for chunk in chunks]

embeddings = generate_embeddings(texts)

print("EMBEDDING SHAPE:", embeddings.shape)


# Step 4: Create FAISS index
index = create_faiss_index(dimension=384)

print("\nFAISS INDEX CREATED")
print("VECTOR DIMENSION:", index.d)


# Step 5: Add embeddings to index
index = add_embeddings(index, embeddings)

print("VECTORS STORED:", index.ntotal)


# Step 6: Save FAISS index
index_path = "data/faiss_index/sample.index"

save_faiss_index(index, index_path)

print("\nFAISS INDEX SAVED SUCCESSFULLY!")


# Step 7: Load FAISS index
loaded_index = load_faiss_index(index_path)

print("FAISS INDEX LOADED SUCCESSFULLY!")
print("LOADED VECTOR COUNT:", loaded_index.ntotal)
print("LOADED VECTOR DIMENSION:", loaded_index.d)


# Step 8: Verify
assert loaded_index.ntotal == len(chunks)
assert loaded_index.d == 384

print("\nCOMPLETE FAISS TEST PASSED!")
