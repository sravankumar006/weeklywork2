import json
from pathlib import Path
import faiss
import numpy as np


class FAISSVectorStore:

    def __init__(self, dimension: int, index_dir: str | Path = "vector_db"):
        if dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")

        self.dimension = dimension
        self.index_dir = Path(index_dir).resolve()
        self.index = faiss.IndexFlatIP(dimension)
        self.documents: list[dict] = []

    def add(self, embeddings: np.ndarray, chunks: list[dict]) -> None:
        arr = np.asarray(embeddings, dtype="float32")

        if arr.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")
        if arr.shape[0] != len(chunks):
            raise ValueError("Number of embeddings must match number of chunks.")
        if arr.shape[1] != self.dimension:
            raise ValueError(f"Expected embedding dimension {self.dimension}, got {arr.shape[1]}.")
        if arr.shape[0] == 0:
            return

        faiss.normalize_L2(arr)
        self.index.add(arr)
        self.documents.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict]:
        if self.index.ntotal == 0:
            return []
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        q = np.asarray(query_embedding, dtype="float32")
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != self.dimension:
            raise ValueError(f"Expected query dimension {self.dimension}, got {q.shape[1]}.")

        faiss.normalize_L2(q)
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            item = dict(self.documents[idx])
            item["score"] = float(score)
            results.append(item)

        return results

    def save(self, name: str) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        index_path = (self.index_dir / f"{name}.faiss").resolve()
        meta_path = (self.index_dir / f"{name}_meta.json").resolve()

        if not index_path.is_relative_to(self.index_dir) or not meta_path.is_relative_to(self.index_dir):
            raise ValueError("Invalid index name.")

        faiss.write_index(self.index, str(index_path))
        meta_path.write_text(json.dumps(self.documents, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, name: str, index_dir: str | Path = "vector_db") -> "FAISSVectorStore":
        base = Path(index_dir).resolve()
        index_path = (base / f"{name}.faiss").resolve()
        meta_path = (base / f"{name}_meta.json").resolve()

        if not index_path.is_relative_to(base) or not meta_path.is_relative_to(base):
            raise ValueError("Invalid index name.")
        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"Saved store '{name}' not found in {base}.")

        index = faiss.read_index(str(index_path))
        documents = json.loads(meta_path.read_text(encoding="utf-8"))

        store = cls(dimension=index.d, index_dir=base)
        store.index = index
        store.documents = documents
        return store