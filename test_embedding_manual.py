
from app.embedding import generate_embeddings


texts = [
    "Python is a programming language.",
    "Java is used for software development.",
    "The weather is sunny today."
]

embeddings = generate_embeddings(texts)

print("Number of input sentences:", len(texts))
print("Embedding shape:", embeddings.shape)
print("First embedding:")
print(embeddings[0])
