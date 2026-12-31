
flowchart TD
    A[User uploads PDF / TXT] --> B[Document Loader]
    B --> C[Text Cleaning and Chunking]
    C --> D[Sentence Transformer Embeddings]
    D --> E[FAISS Vector Index]

    F[User Question] --> G[Query Embedding]
    G --> H[Semantic Retrieval]
    E --> H

    H --> I[Relevant Document Chunks]
    I --> J[Answer Generation Module]
    J --> K[Answer and Source References]
    K --> L[Streamlit Interface]

    H --> M[Retrieval Evaluation]
    M --> N[Precision@K, Recall@K, Hit Rate@K]
