
import faiss
import numpy as np
from pathlib import Path


def create_faiss_index(dimension=384):
    """
    Create a FAISS index for storing embeddings.
    """

    if dimension <= 0:
        raise ValueError("Dimension must be positive")

    index = faiss.IndexFlatL2(dimension)

    return index


def add_embeddings(index, embeddings):
    """
    Add numerical embeddings to the FAISS index.
    """

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array")

    if embeddings.shape[1] != index.d:
        raise ValueError("Embedding dimension does not match index")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid values")

    if len(embeddings) == 0:
        raise ValueError("Cannot add empty embeddings")

    index.add(embeddings)

    return index


def save_faiss_index(index, file_path):
    """
    Save the FAISS index to disk.
    """

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(index, str(file_path))


def load_faiss_index(file_path):
    """
    Load a saved FAISS index from disk.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {file_path}"
        )

    return faiss.read_index(str(file_path))
