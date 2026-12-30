from app.document_loader import load_multiple_documents
from app.text_processor import process_documents
from app.embedding import generate_embeddings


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


# Step 3: Extract text from chunks
texts = [chunk["text"] for chunk in chunks]


# Step 4: Generate embeddings
embeddings = generate_embeddings(texts)

print("NUMBER OF EMBEDDINGS:", len(embeddings))
print("EMBEDDING SHAPE:", embeddings.shape)


# Step 5: Verify metadata
print("\nSOURCE INFORMATION:")

for index, chunk in enumerate(chunks):
    print(
        f"Chunk {index + 1}: "
        f"{chunk['filename']} | Page: {chunk['page']}"
    )


# Step 6: Verify dimensions
assert embeddings.shape == (len(chunks), 384)

print("\nCOMPLETE PIPELINE TEST PASSED!")