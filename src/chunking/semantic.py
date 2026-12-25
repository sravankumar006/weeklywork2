
import re
from typing import Callable

from src.chunking.base import BaseChunker


class SemanticChunker(BaseChunker):

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 50,
        similarity_threshold: float = 0.5,
        embedding_function: Callable | None = None,
        model_name: str = "all-MiniLM-L6-v2"
    ):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "Overlap must be non-negative and smaller than chunk size."
            )

        if not -1 <= similarity_threshold <= 1:
            raise ValueError(
                "Similarity threshold must be between -1 and 1."
            )

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.similarity_threshold = similarity_threshold
        self.embedding_function = embedding_function
        self.model_name = model_name
        self._model = None

    def _default_embedding_function(self, sentences):

        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "Install sentence-transformers to use the default "
                    "semantic embedding model."
                ) from exc

            self._model = SentenceTransformer(self.model_name)

        return self._model.encode(sentences)

    @staticmethod
    def _split_sentences(text: str) -> list[str]:

        parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip())

        return [part.strip() for part in parts if part.strip()]

    @staticmethod
    def _cosine_similarity(vector_a, vector_b) -> float:

        a = list(vector_a)
        b = list(vector_b)

        if len(a) != len(b):
            raise ValueError("Embedding vectors must have equal dimensions.")

        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(y * y for y in b) ** 0.5

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    def _create_semantic_groups(self, sentences, embeddings):

        groups = []
        current_group = [sentences[0]]

        for index in range(1, len(sentences)):

            similarity = self._cosine_similarity(
                embeddings[index - 1],
                embeddings[index]
            )

            if similarity < self.similarity_threshold:
                groups.append(current_group)
                current_group = []

            current_group.append(sentences[index])

        if current_group:
            groups.append(current_group)

        return groups

    def _split_large_group(self, sentences):

        chunks = []
        current = ""

        for sentence in sentences:

            if len(sentence) > self.chunk_size:

                if current:
                    chunks.append(current)
                    current = ""

                for start in range(0, len(sentence), self.chunk_size):
                    chunks.append(
                        sentence[start:start + self.chunk_size]
                    )

                continue

            candidate = (
                current + " " + sentence
                if current else sentence
            )

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)

                current = sentence

        if current:
            chunks.append(current)

        return chunks

    def chunk(
        self,
        text: str,
        metadata: dict | None = None
    ) -> list[dict]:

        if not text or not text.strip():
            return []

        sentences = self._split_sentences(text)

        if not sentences:
            return []

        embed = (
            self.embedding_function
            if self.embedding_function is not None
            else self._default_embedding_function
        )

        embeddings = embed(sentences)

        if len(embeddings) != len(sentences):
            raise ValueError(
                "The embedding function must return one vector per sentence."
            )

        groups = self._create_semantic_groups(sentences, embeddings)

        semantic_chunks = []

        for group_id, group in enumerate(groups):
            group_chunks = self._split_large_group(group)

            for chunk_text in group_chunks:
                semantic_chunks.append({
                    "text": chunk_text,
                    "group_id": group_id
                })

        results = []

        for index, item in enumerate(semantic_chunks):

            chunk_text = item["text"]

            if index > 0 and self.overlap > 0:
                previous_text = semantic_chunks[index - 1]["text"]
                available_overlap = min(
                    self.overlap,
                    self.chunk_size - len(chunk_text)
                )

                prefix = previous_text[-available_overlap:] if available_overlap else ""
                chunk_text = prefix + chunk_text

            results.append({
                "chunk_id": index,
                "text": chunk_text,
                "metadata": {
                    **(metadata or {}),
                    "chunk_id": index,
                    "chunking_strategy": "semantic",
                    "semantic_group": item["group_id"]
                }
            })

        return results
