
from abc import ABC, abstractmethod


class BaseChunker(ABC):

    @abstractmethod
    def chunk(self, text: str, metadata: dict | None = None) -> list[dict]:
        """
        Split input text into chunks.

        Args:
            text: Document text to split.
            metadata: Optional document metadata.

        Returns:
            A list of dictionaries containing chunk text and metadata.
        """
        pass
