
from app.document_loader import load_multiple_documents
from app.text_processor import process_documents
from app.embedding import generate_embeddings
from app.vector_store import create_faiss_index, add_embeddings
from app.rag_pipeline import answer_question


# Mock OpenAI response to avoid API charges
class FakeResponses:
    def create(self, **kwargs):
        return type(
            "Response",
            (),
            {
                "output_text": (
                    "Python is a programming language "
                    "used to implement the backend."
                )
            }
        )()


class FakeClient:
    def __init__(self):
        self.responses = FakeResponses()


# Step 1: Load sample documents
files = [
    "data/uploads/sample.pdf",
    "data/uploads/sample.txt"
]

documents = load_multiple_documents(files)

print("DOCUMENTS LOADED:", len(documents))


# Step 2: Clean and split documents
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

add_embeddings(index, embeddings)

print("VECTORS STORED:", index.ntotal)


# Step 5: Ask a question
question = "What is Python used for?"

result = answer_question(
    question=question,
    index=index,
    chunks=chunks,
    top_k=3,
    client=FakeClient()
)


# Step 6: Display answer
print("\nUSER QUESTION:")
print(question)

print("\nGENERATED ANSWER:")
print(result["answer"])


# Step 7: Display source references
print("\nRETRIEVED SOURCES:")

for source in result["sources"]:
    print("\nFilename:", source["filename"])
    print("Page:", source["page"])
    print("Text:", source["text"])


print("\nCOMPLETE RAG PIPELINE TEST PASSED!")
