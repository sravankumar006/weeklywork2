from pathlib import Path
import numpy as np
import pytest
from src.chunking.registry import get_chunker
from src.document_loader.loader import DocumentLoader
from src.preprocessing.cleaner import TextCleaner
from src.vector_store.store import FAISSVectorStore


SAMPLE_MD = "# Heading\n\nParagraph one. Sentence two.\n\n## Sub\n\nMore text here."


@pytest.mark.parametrize("strategy", ["fixed_size", "recursive", "token_based", "markdown"])
def test_chunkers_return_valid_structure(strategy):
    chunker = get_chunker(strategy)
    chunks = chunker.chunk(SAMPLE_MD, metadata={"source": "test.md"})
    assert len(chunks) > 0
    for c in chunks:
        assert "chunk_id" in c and "text" in c and "metadata" in c
        assert c["metadata"]["chunking_strategy"] == strategy


def test_semantic_chunker_with_mock_embeddings():
    def mock_embed(sentences):
        return [[1.0, 0.0] if i % 2 == 0 else [0.0, 1.0] for i in range(len(sentences))]

    chunker = get_chunker("semantic", embedding_function=mock_embed, similarity_threshold=0.5)
    chunks = chunker.chunk(SAMPLE_MD)
    assert len(chunks) >= 2
    assert chunks[0]["metadata"]["chunking_strategy"] == "semantic"


def test_empty_text_returns_empty_list():
    for strategy in ["fixed_size", "recursive", "token_based", "markdown", "semantic"]:
        assert get_chunker(strategy).chunk("   ") == []


def test_cleaner_normalizes_whitespace():
    raw = "Hello\r\n\r\n\r\nworld\x00   test"
    assert TextCleaner.clean(raw) == "Hello\n\nworld test"


def test_loader_rejects_missing_file(tmp_path):
    loader = DocumentLoader(base_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        loader.load_file(tmp_path / "missing.txt")


def test_loader_rejects_path_traversal(tmp_path):
    loader = DocumentLoader(base_dir=tmp_path)
    with pytest.raises(ValueError):
        loader.load_file(Path("C:/Windows/win.ini"))


def test_vector_store_add_search_and_save_load(tmp_path):
    store = FAISSVectorStore(dimension=3, index_dir=tmp_path)
    vectors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="float32")
    chunks = [{"chunk_id": 0, "text": "alpha", "metadata": {}}, {"chunk_id": 1, "text": "beta", "metadata": {}}]

    store.add(vectors, chunks)
    hits = store.search(np.array([1.0, 0.0, 0.0], dtype="float32"), top_k=1)
    assert hits[0]["text"] == "alpha"

    store.save("test_idx")
    loaded = FAISSVectorStore.load("test_idx", index_dir=tmp_path)
    assert loaded.index.ntotal == 2


def test_vector_store_rejects_mismatched_counts(tmp_path):
    store = FAISSVectorStore(dimension=2, index_dir=tmp_path)
    vectors = np.array([[1.0, 0.0]], dtype="float32")
    with pytest.raises(ValueError):
        store.add(vectors, [{"text": "a"}, {"text": "b"}])


def test_vector_store_rejects_wrong_dimension(tmp_path):
    store = FAISSVectorStore(dimension=4, index_dir=tmp_path)
    vectors = np.array([[1.0, 0.0]], dtype="float32")
    with pytest.raises(ValueError):
        store.add(vectors, [{"text": "a"}])