import tiktoken

from src.chunking.base import BaseChunker


class TokenBasedChunker(BaseChunker):

    def __init__(
        self,
        chunk_size: int = 128,
        overlap: int = 20,
        encoding_name: str = "cl100k_base"
    ):
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("Overlap must be non-negative and smaller than chunk size.")

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.encoding = tiktoken.get_encoding(encoding_name)

    def chunk(self, text: str, metadata: dict | None = None) -> list[dict]:
        if not text or not text.strip():
            return []

        tokens = self.encoding.encode(text)
        step = self.chunk_size - self.overlap
        results = []
        index = 0

        for start in range(0, len(tokens), step):
            token_slice = tokens[start:start + self.chunk_size]
            chunk_text = self.encoding.decode(token_slice).strip()
            if not chunk_text:
                continue

            results.append({
                "chunk_id": index,
                "text": chunk_text,
                "metadata": {
                    **(metadata or {}),
                    "chunk_id": index,
                    "chunking_strategy": "token_based",
                    "token_count": len(token_slice),
                }
            })
            index += 1

            if start + self.chunk_size >= len(tokens):
                break

        return results
