def recall_at_k(retrieved_ids, relevant_ids, k):
    top_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return len(top_k & relevant) / len(relevant)


def mrr(retrieved_ids, relevant_ids):
    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_retriever(retriever, test_queries, k=3, mode="hybrid"):
    recalls = []
    mrrs = []
    doc_index = {
        d.get("text", d.get("content", "")): i
        for i, d in enumerate(retriever.documents)
    }
    for item in test_queries:
        results = retriever.search(item["query"], top_k=k, mode=mode)
        retrieved_ids = [
            r.get("id", r.get("chunk_id", doc_index.get(r.get("text", r.get("content", "")))))
            for r in results
        ]
        recalls.append(recall_at_k(retrieved_ids, item["relevant_ids"], k))
        mrrs.append(mrr(retrieved_ids, item["relevant_ids"]))
    return {
        "mode": mode,
        f"recall@{k}": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "mrr": round(sum(mrrs) / len(mrrs), 4) if mrrs else 0.0,
    }