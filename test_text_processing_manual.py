from app.document_loader import load_multiple_documents
from app.text_processor import process_documents


files = [
    "data/uploads/sample.pdf",
    "data/uploads/sample.txt"
]

# Step 1: Extract documents
documents = load_multiple_documents(files)

print("EXTRACTED DOCUMENTS:", len(documents))

# Step 2: Clean and chunk documents
chunks = process_documents(
    documents,
    chunk_size=100,
    overlap=20
)

print("\nTOTAL CHUNKS:", len(chunks))

# Step 3: Display chunks
for index, chunk in enumerate(chunks, start=1):

    print(f"\nCHUNK {index}")
    print("Filename:", chunk["filename"])
    print("Page:", chunk["page"])
    print("Text:", chunk["text"])