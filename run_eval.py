import json
from pathlib import Path

from src.embeddings.embedder import Embedder
from src.retrieval.evaluate import evaluate_retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.vector_store.store import FAISSVectorStore

INDEX_NAME = "index_recursive"
VECTOR_DB_DIR = Path("vector_db")


def main():
    embedder = Embedder()
    store = FAISSVectorStore.load(INDEX_NAME, index_dir=VECTOR_DB_DIR)
    retriever = HybridRetriever(store, embedder)

    docs = store.documents
    for i, d in enumerate(docs):
        key = d.get("id", d.get("chunk_id", i))
        snippet = d.get("text", d.get("content", "")).replace("\n", " ")[:70]
        print(f"[{key}] {snippet}...")

    test_queries = [
        {"query": "What is chunking in RAG?", "relevant_ids": [1]},
        {"query": "What is FAISS used for?", "relevant_ids": [2]},
        {"query": "Why do dense embeddings miss exact identifiers?", "relevant_ids": [3]},
        {"query": "How is retrieval quality evaluated?", "relevant_ids": [4]},
    ]
    print()
    for mode in ("dense", "sparse", "hybrid"):
        metrics = evaluate_retriever(retriever, test_queries, k=3, mode=mode)
        print(metrics)


if __name__ == "__main__":
    main()