# Week 01: RAG Data Ingestion Pipeline

Modular RAG data ingestion pipeline implementing and comparing five chunking strategies over `data/raw/rag_overview.md`, backed by `sentence-transformers` (`all-MiniLM-L6-v2`) embeddings and a FAISS `IndexFlatIP` vector store.

## Chunking Comparison Results

| Strategy | Chunks | Avg Length (chars) | Ingestion Time (ms) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `fixed_size` | 5 | 456.60 | 4590.23 | Baseline character slicing with overlap |
| `recursive` | 5 | 446.00 | 2138.97 | Fastest run; respects paragraph and sentence breaks |
| `token_based` | 4 | 590.50 | 2404.21 | Fewest, largest chunks via `tiktoken` (`cl100k_base`) |
| `markdown` | 6 | 354.33 | 2220.81 | Splits along headings and preserves section metadata |
| `semantic` | 20 | 146.50 | 6954.62 | Loads embedding model twice; finest topical splits |

## Setup & Usage

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt