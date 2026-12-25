import json
from pathlib import Path
from src.chunking.registry import available_chunkers
from src.embeddings.embedder import Embedder
from src.vector_store.store import FAISSVectorStore


TEST_QUERIES = [
    {"query": "How is RAG evaluated?", "keyword": "recall"},
    {"query": "When does BM25 outperform dense search?", "keyword": "E-4021"},
    {"query": "Why are FAISS indexes saved to disk?", "keyword": "restarts"},
]


def evaluate_strategy(strategy: str, embedder: Embedder, index_dir: Path, top_k: int = 3) -> dict:
    store = FAISSVectorStore.load(f"index_{strategy}", index_dir=index_dir)
    hits_at_k = 0
    reciprocal_ranks = []

    for item in TEST_QUERIES:
        query_vec = embedder.embed_query(item["query"])
        results = store.search(query_vec, top_k=top_k)
        target = item["keyword"].lower()

        rank = 0
        for idx, res in enumerate(results, start=1):
            if target in res["text"].lower():
                rank = idx
                break

        if rank > 0:
            hits_at_k += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    total = len(TEST_QUERIES)
    return {
        "total_queries": total,
        f"recall_at_{top_k}": round(hits_at_k / total, 4),
        "mrr": round(sum(reciprocal_ranks) / total, 4),
        "total_chunks": store.index.ntotal,
    }


def main():
    index_dir = Path("vector_db")
    output_dir = Path("evaluation_results")
    output_dir.mkdir(parents=True, exist_ok=True)
    embedder = Embedder()

    metrics = {}
    for strategy in available_chunkers():
        try:
            metrics[strategy] = evaluate_strategy(strategy, embedder, index_dir)
            m = metrics[strategy]
            print(f"[{strategy}] recall@3={m['recall_at_3']} | mrr={m['mrr']}")
        except Exception as exc:
            metrics[strategy] = {"error": str(exc)}
            print(f"[{strategy}] evaluation failed: {exc}")

    out_path = output_dir / "retrieval_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved retrieval metrics to {out_path}")


if __name__ == "__main__":
    main()
