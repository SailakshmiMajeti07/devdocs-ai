
import numpy as np
import pytest

from app.vector_store import (
    create_faiss_index,
    add_embeddings,
    save_faiss_index,
    load_faiss_index
)


def test_create_faiss_index():
    index = create_faiss_index(dimension=384)

    assert index.d == 384
    assert index.ntotal == 0


def test_invalid_dimension():
    with pytest.raises(ValueError):
        create_faiss_index(dimension=0)


def test_add_embeddings():
    index = create_faiss_index(dimension=3)

    embeddings = np.array([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ], dtype=np.float32)

    add_embeddings(index, embeddings)

    assert index.ntotal == 2


def test_dimension_mismatch():
    index = create_faiss_index(dimension=3)

    embeddings = np.array([
        [0.1, 0.2]
    ], dtype=np.float32)

    with pytest.raises(ValueError):
        add_embeddings(index, embeddings)


def test_save_and_load_index(tmp_path):
    index = create_faiss_index(dimension=3)

    embeddings = np.array([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ], dtype=np.float32)

    add_embeddings(index, embeddings)

    file_path = tmp_path / "test.index"

    save_faiss_index(index, file_path)

    loaded_index = load_faiss_index(file_path)

    assert loaded_index.d == 3
    assert loaded_index.ntotal == 2


def test_load_missing_index(tmp_path):
    file_path = tmp_path / "missing.index"

    with pytest.raises(FileNotFoundError):
        load_faiss_index(file_path)
