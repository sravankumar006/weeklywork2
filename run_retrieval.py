import json
from pathlib import Path

from src.embeddings.embedder import Embedder
from src.retrieval.hybrid_retriever import HybridRetriever
from src.vector_store.store import FAISSVectorStore

INDEX_NAME = "index_recursive"
VECTOR_DB_DIR = Path("vector_db")


def build_or_load_store(name: str, embedder: Embedder) -> FAISSVectorStore:
    index_path = VECTOR_DB_DIR / f"{name}.faiss"
    meta_path = VECTOR_DB_DIR / f"{name}_meta.json"

    if index_path.exists() and meta_path.exists():
        return FAISSVectorStore.load(name, index_dir=VECTOR_DB_DIR)

    chunks = json.loads(meta_path.read_text(encoding="utf-8"))
    texts = [c.get("text", c.get("content", "")) for c in chunks]
    embeddings = embedder.embed_texts(texts)

    store = FAISSVectorStore(dimension=embeddings.shape[1], index_dir=VECTOR_DB_DIR)
    store.add(embeddings, chunks)
    store.save(name)
    return store


def main():
    embedder = Embedder()
    store = build_or_load_store(INDEX_NAME, embedder)
    retriever = HybridRetriever(store, embedder)

    query = "What is chunking in RAG?"
    for mode in ("dense", "sparse", "hybrid"):
        print(f"\n=== {mode.upper()} ===")
        results = retriever.search(query, top_k=3, mode=mode)
        for i, res in enumerate(results, start=1):
            text = res.get("text", res.get("content", "")).replace("\n", " ")[:140]
            score = res.get("rrf_score", res.get("score", 0.0))
            print(f"{i}. [{score:.4f}] {text}...")


if __name__ == "__main__":
    main()