
# DevDocs AI

### AI-Powered Technical Documentation Assistant

DevDocs AI is a Retrieval-Augmented Generation (RAG) application that helps users understand technical documentation by uploading PDF and TXT files and asking questions in natural language.

## Features

- Upload multiple PDF and TXT documents.
- Extract and clean document text.
- Split documents into manageable chunks.
- Generate embeddings using Sentence Transformers.
- Store and search embeddings using FAISS.
- Retrieve relevant passages using semantic search.
- Generate grounded answers using the OpenAI API.
- Display source filenames and page references.
- Maintain session-based chat history.
- Evaluate retrieval using Precision@K, Recall@K and Hit Rate@K.

## Technology Stack

- Python 3.12
- Streamlit
- PyMuPDF
- Sentence Transformers
- FAISS CPU
- OpenAI API
- python-dotenv
- Pytest

## Project Status

Under Development 🚧

## Installation

Clone the repository:

```bash
git clone https://github.com/SailakshmiMajeti07/devdocs-ai.git
cd devdocs-ai
```

Create a virtual environment:

```bash
py -3.12 -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## License

MIT License
