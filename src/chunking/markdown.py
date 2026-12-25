from markdown_it import MarkdownIt

from src.chunking.base import BaseChunker


class MarkdownChunker(BaseChunker):

    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("Overlap must be non-negative and smaller than chunk size.")

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.md = MarkdownIt()

    def _extract_sections(self, text: str) -> list[dict]:
        lines = text.splitlines()
        tokens = self.md.parse(text)
        heading_lines = []

        i = 0
        while i < len(tokens):
            if tokens[i].type == "heading_open" and tokens[i].map:
                level = int(tokens[i].tag[1])
                title = tokens[i + 1].content.strip() if i + 1 < len(tokens) else ""
                heading_lines.append((tokens[i].map[0], level, title))
            i += 1

        if not heading_lines:
            return [{"header": "", "level": 0, "content": text.strip()}]

        sections = []
        first_start = heading_lines[0][0]
        if first_start > 0:
            intro = "\n".join(lines[:first_start]).strip()
            if intro:
                sections.append({"header": "", "level": 0, "content": intro})

        for idx, (start_line, level, title) in enumerate(heading_lines):
            end_line = heading_lines[idx + 1][0] if idx + 1 < len(heading_lines) else len(lines)
            content = "\n".join(lines[start_line:end_line]).strip()
            if content:
                sections.append({"header": title, "level": level, "content": content})

        return sections

    def _split_long_section(self, content: str) -> list[str]:
        if len(content) <= self.chunk_size:
            return [content]

        step = self.chunk_size - self.overlap
        return [
            content[start:start + self.chunk_size].strip()
            for start in range(0, len(content), step)
            if content[start:start + self.chunk_size].strip()
        ]

    def chunk(self, text: str, metadata: dict | None = None) -> list[dict]:
        if not text or not text.strip():
            return []

        sections = self._extract_sections(text)
        results = []
        index = 0

        for section in sections:
            for part in self._split_long_section(section["content"]):
                results.append({
                    "chunk_id": index,
                    "text": part,
                    "metadata": {
                        **(metadata or {}),
                        "chunk_id": index,
                        "chunking_strategy": "markdown",
                        "section_header": section["header"],
                        "heading_level": section["level"],
                    }
                })
                index += 1

        return results
