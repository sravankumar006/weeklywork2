from pathlib import Path
from src.chunking.registry import available_chunkers
from src.embeddings.embedder import Embedder
from src.pipeline.ingestion import IngestionPipeline
from src.vector_store.store import FAISSVectorStore


def load_or_build_store(strategy: str, index_dir: Path) -> FAISSVectorStore:
    index_name = f"index_{strategy}"
    if (index_dir / f"{index_name}.faiss").exists():
        return FAISSVectorStore.load(index_name, index_dir=index_dir)

    pipeline = IngestionPipeline(data_dir="data/raw", strategy=strategy, index_dir=index_dir)
    _, store = pipeline.run(save_name=index_name)
    return store


def main():
    index_dir = Path("vector_db")
    query = input("Enter your prompt: ").strip()
    if not query:
        print("Query cannot be empty.")
        return

    embedder = Embedder()
    query_vec = embedder.embed_query(query)

    for strategy in available_chunkers():
        store = load_or_build_store(strategy, index_dir)
        hits = store.search(query_vec, top_k=2)

        print("\n" + "=" * 70)
        print(f"STRATEGY: {strategy.upper()}  (total chunks: {store.index.ntotal})")
        print("=" * 70)

        for rank, hit in enumerate(hits, start=1):
            preview = hit["text"].replace("\n", " ")[:220]
            print(f"[{rank}] score={hit['score']:.4f} | chunk_id={hit.get('chunk_id')}")
            print(f"    {preview}...")


if __name__ == "__main__":
    main()
