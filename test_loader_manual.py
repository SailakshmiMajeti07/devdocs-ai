from app.document_loader import load_document, load_multiple_documents

print("SINGLE DOCUMENT TEST:")

result = load_document("data/uploads/sample.pdf")
print(result)

print("\nMULTIPLE DOCUMENT TEST:")

files = [
    "data/uploads/sample.pdf",
    "data/uploads/sample.txt"
]

all_results = load_multiple_documents(files)

for document in all_results:
    print(document)

print("\nTOTAL DOCUMENTS/PAGES:", len(all_results))


from app.document_loader import load_document

print("\nERROR HANDLING TEST:")

# Test 1: Missing file
try:
    load_document("data/uploads/missing.pdf")
except FileNotFoundError as error:
    print("Missing file handled:", error)

# Test 2: Unsupported file
try:
    load_document("data/uploads/sample.docx")
except ValueError as error:
    print("Unsupported file handled:", error)