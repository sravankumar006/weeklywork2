from pathlib import Path
from src.chunking.registry import get_chunker
from src.document_loader.loader import DocumentLoader
from src.embeddings.embedder import Embedder
from src.preprocessing.cleaner import TextCleaner
from src.vector_store.store import FAISSVectorStore


class IngestionPipeline:

    def __init__(
        self,
        data_dir: str | Path = "data/raw",
        strategy: str = "recursive",
        chunker_kwargs: dict | None = None,
        model_name: str = "all-MiniLM-L6-v2",
        index_dir: str | Path = "vector_db",
    ):
        self.loader = DocumentLoader(base_dir=data_dir)
        self.cleaner = TextCleaner()
        self.chunker = get_chunker(strategy, **(chunker_kwargs or {}))
        self.embedder = Embedder(model_name=model_name)
        self.strategy = strategy
        self.index_dir = index_dir

    def run(self, save_name: str | None = None) -> tuple[list[dict], FAISSVectorStore]:
        documents = self.loader.load_directory()
        all_chunks: list[dict] = []

        for doc in documents:
            cleaned = self.cleaner.clean(doc["text"])
            if not cleaned:
                continue
            chunks = self.chunker.chunk(cleaned, metadata=doc["metadata"])
            all_chunks.extend(chunks)

        if not all_chunks:
            raise ValueError("No chunks were generated from the input documents.")

        texts = [c["text"] for c in all_chunks]
        embeddings = self.embedder.embed_texts(texts)

        store = FAISSVectorStore(dimension=embeddings.shape[1], index_dir=self.index_dir)
        store.add(embeddings, all_chunks)

        if save_name:
            store.save(save_name)

        return all_chunks, store