import numpy as np
from rank_bm25 import BM25Okapi


class HybridRetriever:
    def __init__(self, vector_store, embedder, rrf_k=60):
        self.vector_store = vector_store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.documents = vector_store.documents
        tokenized = [
            doc.get("text", doc.get("content", "")).lower().split()
            for doc in self.documents
        ]
        self.bm25 = BM25Okapi(tokenized)

    def _doc_key(self, doc, fallback_idx=None):
        if "id" in doc:
            return doc["id"]
        if "chunk_id" in doc:
            return doc["chunk_id"]
        if fallback_idx is not None:
            return fallback_idx
        return doc.get("text", doc.get("content", ""))

    def _dense_search(self, query, top_k):
        query_vec = self.embedder.embed_query(query)
        results = self.vector_store.search(query_vec, top_k=top_k)
        return [(self._doc_key(r), r) for r in results]

    def _sparse_search(self, query, top_k):
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            (self._doc_key(self.documents[i], i), dict(self.documents[i], score=float(scores[i])))
            for i in top_indices
        ]

    def search(self, query, top_k=5, candidate_k=20, mode="hybrid"):
        if mode == "dense":
            return [doc for _, doc in self._dense_search(query, top_k)]
        if mode == "sparse":
            return [doc for _, doc in self._sparse_search(query, top_k)]

        dense_results = self._dense_search(query, candidate_k)
        sparse_results = self._sparse_search(query, candidate_k)

        scores = {}
        doc_map = {}

        for rank, (key, doc) in enumerate(dense_results):
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            doc_map[key] = doc

        for rank, (key, doc) in enumerate(sparse_results):
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            if key not in doc_map:
                doc_map[key] = doc

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for key, rrf_score in ranked:
            item = dict(doc_map[key])
            item["rrf_score"] = rrf_score
            results.append(item)
        return results