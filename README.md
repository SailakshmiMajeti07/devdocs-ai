# DevDocs AI – AI-Powered Technical Documentation Assistant

DevDocs AI is a Retrieval-Augmented Generation (RAG) application that helps developers understand technical documentation by uploading PDF and TXT documents and asking questions in natural language.

The application uses semantic search to retrieve relevant document passages and provides source references to help users locate the information.

## Live Demo

Try DevDocs AI here:
https://devdocs-ai07.streamlit.app/

## Features

- Upload multiple PDF and TXT documents.
- Extract text from uploaded documents.
- Clean and split text into manageable chunks.
- Generate text embeddings using Sentence Transformers.
- Store document embeddings using FAISS.
- Perform semantic search to retrieve relevant passages.
- Display source filenames and page references.
- Maintain session-based conversation history.
- Clear conversation history.
- Evaluate retrieval performance using Precision@K, Recall@K and Hit Rate@K.
- Automated testing using Pytest.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Backend development |
| Streamlit | User interface |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| FAISS CPU | Vector indexing and similarity search |
| OpenAI API | Answer generation module |
| python-dotenv | Environment variable management |
| Pytest | Automated testing |

## System Architecture

The application follows a Retrieval-Augmented Generation workflow.

1. **Document Upload:** Users upload PDF and TXT files.
2. **Text Extraction:** Text is extracted from uploaded documents.
3. **Text Processing:** Extracted text is cleaned and divided into chunks.
4. **Embedding Generation:** Sentence Transformers converts chunks into numerical vectors.
5. **Vector Storage:** FAISS stores the vectors for efficient similarity search.
6. **Semantic Retrieval:** User questions are converted into embeddings and matched against stored vectors.
7. **Answer Generation:** Retrieved passages are passed to the answer-generation module.
8. **Source Display:** Relevant document passages and their source references are displayed.

## Project Structure

```text
devdocs-ai/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── document_loader.py
│   ├── text_processor.py
│   ├── embedding.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── answer_generator.py
│   └── rag_pipeline.py
│
├── data/
│   ├── uploads/
│   └── faiss_index/
│
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py
│   ├── evaluator.py
│   └── run_evaluation.py
│
├── tests/
│
├── docs/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/SailakshmiMajeti07/devdocs-ai.git
cd devdocs-ai
```

### 2. Create a virtual environment

```bash
py -3.12 -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a reference.

```env
OPENAI_API_KEY=your_openai_api_key_here
```

Keep your actual API key private. Never commit `.env` to GitHub.

### 6. Run the application

```bash
python -m streamlit run app/main.py
```

Open the local application at:

```text
http://localhost:8501
```

## Running Tests

Run the complete automated test suite:

```bash
python -m pytest -v
```

The current test suite contains 39 passing tests covering document extraction, text processing, embeddings, vector storage, retrieval, answer generation and evaluation.

## Retrieval Evaluation

The project evaluates semantic retrieval using:

- **Precision@K:** Measures the proportion of retrieved documents that are relevant.
- **Recall@K:** Measures the proportion of relevant documents successfully retrieved.
- **Hit Rate@K:** Measures whether at least one relevant document was retrieved.

Run the evaluation script:

```bash
python -m evaluation.run_evaluation
```

## Current Development Status

- PDF and TXT document processing: Implemented.
- Text cleaning and chunking: Implemented.
- Sentence Transformer embeddings: Implemented.
- FAISS vector search: Implemented.
- Retrieval pipeline: Implemented.
- Streamlit interface and conversation history: Implemented.
- Retrieval evaluation: Implemented and tested.
- Streamlit answer generation: Currently uses a mock response for development and testing.
- Live OpenAI-powered application integration: Pending.
- Deployment: Pending.

## Future Improvements

- Enable live LLM-powered grounded answers.
- Improve retrieval quality and evaluation with a larger document dataset.
- Deploy the application for public access.
- Improve document management and user experience.

## Application Screenshots

### Dashboard
![DevDocs AI Dashboard](docs/screenshots/dashboard.png)

### Document Upload and Processing
![Document Upload](docs/screenshots/document-upload.png)

### Question Answering and Source References
![Question Answering](docs/screenshots/question-answer.png)

## Author

**Majeti M V Durga Rukmini Sailakshmi**

GitHub: [SailakshmiMajeti07](https://github.com/SailakshmiMajeti07)

Project Repository: [DevDocs AI](https://github.com/SailakshmiMajeti07/devdocs-ai)