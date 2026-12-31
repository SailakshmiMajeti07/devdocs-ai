
import streamlit as st
import tempfile
from pathlib import Path

import sys
import streamlit as st
import tempfile
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retriever import search_documents
from app.rag_pipeline import answer_question
from types import SimpleNamespace

from app.rag_pipeline import answer_question
from types import SimpleNamespace

from app.document_loader import load_multiple_documents
from app.text_processor import process_documents
from app.embedding import generate_embeddings
from app.vector_store import create_faiss_index, add_embeddings

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="DevDocs AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Temporary mock client for testing without API credits

import re

def mock_response(**kwargs):
    prompt = kwargs["input"]

    question = prompt.split("User Question:")[-1].strip().lower()

    if re.search(r"\bjavascript\b", question):
        answer = (
            "The uploaded documents do not contain "
            "enough information about JavaScript."
        )

    elif re.search(r"\bjava\b", question):
        answer = (
            "The uploaded documents do not contain "
            "enough information about Java."
        )

    elif re.search(r"\bpython\b", question):
        answer = (
            "Python is a programming language. "
            "It is also used to implement the backend "
            "of the DevDocs AI application."
        )

    else:
        answer = (
            "The uploaded documents do not contain "
            "enough information to answer this question."
        )

    return SimpleNamespace(output_text=answer)
mock_client = SimpleNamespace(
    responses=SimpleNamespace(
        create=mock_response
    )
)
# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "index" not in st.session_state:
    st.session_state.index = None

if "processed" not in st.session_state:
    st.session_state.processed = False


# ---------------- CUSTOM STYLING ----------------

st.markdown("""
<style>

.stApp {
    background-color: #f7f8fc;
}

[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e5e7eb;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

.hero {
    background: linear-gradient(120deg, #253b80, #5368c5);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 35px;
    margin-bottom: 8px;
}

.hero p {
    color: #e5eaff;
    font-size: 16px;
}

.section-title {
    font-size: 24px;
    font-weight: 700;
    color: #202b46;
    margin-top: 25px;
    margin-bottom: 15px;
}

.info-card {
    background: white;
    padding: 20px;
    border: 1px solid #e6e9f2;
    border-radius: 14px;
    min-height: 105px;
}

.info-card h3 {
    color: #5368c5;
    font-size: 25px;
    margin: 0;
}

.info-card p {
    color: #667085;
    margin: 5px 0 0 0;
    font-size: 14px;
}

.question-card {
    background: white;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #e6e9f2;
    margin-top: 15px;
}

.stButton > button {
    background-color: #5368c5;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 25px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #3d50a4;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 📚 DevDocs AI")

    st.caption("Technical Documentation Assistant")

    st.divider()

    st.markdown("### 📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.success(f"{len(uploaded_files)} documents selected")

        st.markdown("#### Your Documents")

        for file in uploaded_files:
            st.markdown(f"📄 **{file.name}**")

        if st.button("Process Documents", use_container_width=True):

            try:
                with st.spinner("Processing your documents..."):

                    # Step 1: Temporarily save uploaded files
                    with tempfile.TemporaryDirectory() as temp_dir:

                        file_paths = []

                        for uploaded_file in uploaded_files:

                            safe_name = Path(uploaded_file.name).name
                            file_path = Path(temp_dir) / safe_name

                            file_path.write_bytes(
                                uploaded_file.getbuffer()
                            )

                            file_paths.append(file_path)

                        # Step 2: Extract document text
                        documents = load_multiple_documents(file_paths)

                        # Step 3: Clean and chunk documents
                        chunks = process_documents(
                            documents,
                            chunk_size=500,
                            overlap=100
                        )

                        if not chunks:
                            st.error("No readable text found in the documents.")
                            st.stop()

                        # Step 4: Generate embeddings
                        texts = [
                            chunk["text"] for chunk in chunks
                        ]

                        embeddings = generate_embeddings(texts)

                        # Step 5: Create FAISS index
                        index = create_faiss_index(
                            dimension=embeddings.shape[1]
                        )

                        add_embeddings(index, embeddings)

                        # Step 6: Save results in session state
                        st.session_state.chunks = chunks
                        st.session_state.index = index
                        st.session_state.processed = True

                st.success("Documents processed successfully!")

            except Exception as error:
                st.session_state.chunks = []
                st.session_state.index = None
                st.session_state.processed = False

                st.error(f"Document processing failed: {error}")

    else:
       st.info("Upload your technical documents to get started.")

    st.divider()

    st.caption("Supported formats: PDF, TXT")
    st.caption("DevDocs AI | Version 1.0")

if st.session_state.processed:

    st.success("Documents are ready for questions!")

    st.write(
        f"Total document chunks: "
        f"{len(st.session_state.chunks)}"
    )

    st.write(
        f"Vectors stored in FAISS: "
        f"{st.session_state.index.ntotal}"
    )


# ---------------- MAIN DASHBOARD ----------------

st.markdown("""
<div class="hero">
    <h1>Welcome to DevDocs AI 👋</h1>
    <p>
        Your intelligent assistant for understanding technical
        documentation. Upload documents, ask questions, and
        discover information faster.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- INFORMATION CARDS ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>📄 Documents</h3>
        <p>Upload your technical files</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>🔍 Semantic Search</h3>
        <p>Find relevant document content</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>🤖 AI Answers</h3>
        <p>Get context-based responses</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- QUESTION SECTION ----------------

st.markdown(
    '<div class="section-title">💬 Ask Your Documents</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="question-card">',
    unsafe_allow_html=True
)

st.write("Have a question about your technical documents?")

with st.form("question_form", clear_on_submit=True):

    question = st.text_input(
        "Your question",
        placeholder="Example: What is Python used for?",
        label_visibility="collapsed"
    )

    submitted = st.form_submit_button(
        "✨ Ask DevDocs AI",
        use_container_width=True
    )

if submitted:

    if not question.strip():
        st.warning("Please enter a question.")

    elif not st.session_state.processed:
        st.warning("Please upload and process documents first.")

    else:
        with st.spinner("Generating answer..."):

            result = answer_question(
                question=question,
                index=st.session_state.index,
                chunks=st.session_state.chunks,
                top_k=3,
                client=mock_client
            )

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"]
        })

st.markdown('</div>', unsafe_allow_html=True)


# ---------------- CONVERSATION HISTORY ----------------

if st.button("🗑️ Clear Chat"):

    st.session_state.messages = []

    st.rerun()

st.markdown("### 💬 Conversation History")

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if message["role"] == "assistant":

            with st.expander("📚 View Sources"):

                for source in message["sources"]:

                    st.write(f"File: {source['filename']}")
                    st.write(f"Page: {source['page']}")
                    st.write(source["text"])

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "DevDocs AI | Built with Python, FAISS, Sentence Transformers "
    "and OpenAI"
)
