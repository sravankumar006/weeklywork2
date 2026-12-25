from src.chunking.base import BaseChunker


class RecursiveChunker(BaseChunker):

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 50,
        separators: list[str] | None = None
    ):
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("Overlap must be non-negative and smaller than chunk size.")

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size or not separators:
            return [text] if text else []

        sep = separators[0]
        remaining = separators[1:]

        if sep == "":
            return [
                text[i:i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        parts = text.split(sep)
        chunks = []
        current = ""

        for part in parts:
            if not part:
                continue

            if len(part) > self.chunk_size:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(self._split_text(part, remaining))
                continue

            candidate = current + sep + part if current else part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = part

        if current:
            chunks.append(current)

        return chunks

    def chunk(self, text: str, metadata: dict | None = None) -> list[dict]:
        if not text or not text.strip():
            return []

        raw_chunks = [c.strip() for c in self._split_text(text.strip(), self.separators) if c.strip()]
        results = []

        for index, chunk_text in enumerate(raw_chunks):
            if index > 0 and self.overlap > 0:
                prev = raw_chunks[index - 1]
                avail = min(self.overlap, self.chunk_size - len(chunk_text))
                if avail > 0:
                    chunk_text = prev[-avail:] + chunk_text

            results.append({
                "chunk_id": index,
                "text": chunk_text,
                "metadata": {
                    **(metadata or {}),
                    "chunk_id": index,
                    "chunking_strategy": "recursive",
                }
            })

        return results
