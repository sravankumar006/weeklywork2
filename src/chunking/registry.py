
from src.chunking.fixed_size import FixedSizeChunker
from src.chunking.recursive import RecursiveChunker
from src.chunking.token_based import TokenBasedChunker
from src.chunking.markdown import MarkdownChunker
from src.chunking.semantic import SemanticChunker


CHUNKER_REGISTRY = {
    "fixed_size": FixedSizeChunker,
    "recursive": RecursiveChunker,
    "token_based": TokenBasedChunker,
    "markdown": MarkdownChunker,
    "semantic": SemanticChunker,
}


def get_chunker(strategy: str, **kwargs):
    """
    Create a chunker using its registered strategy name.
    """
    chunker_class = CHUNKER_REGISTRY.get(strategy.lower())

    if chunker_class is None:
        available = ", ".join(CHUNKER_REGISTRY.keys())
        raise ValueError(
            f"Unknown chunking strategy '{strategy}'. "
            f"Available strategies: {available}"
        )

    return chunker_class(**kwargs)


def available_chunkers() -> list[str]:
    """Return the names of all registered chunking strategies."""
    return list(CHUNKER_REGISTRY.keys())
