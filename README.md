# Week 2: Data Retrieval Pipeline

A modular retrieval pipeline built on top of the Week 1 RAG ingestion project (`document_loader`, `preprocessing`, `chunking`, `embeddings`, and `vector_store`). It implements and benchmarks three retrieval strategies—**Dense (FAISS)**, **Sparse (BM25)**, and **Hybrid (Reciprocal Rank Fusion)**—using Recall@K and Mean Reciprocal Rank (MRR).

## Retrieval Modes

* **Dense (`dense`)**: Embeds the query with `Embedder` (`all-MiniLM-L6-v2`) and performs vector similarity search using `FAISSVectorStore`. Captures semantic meaning across paraphrases.
* **Sparse (`sparse`)**: Uses `BM25Okapi` over lowercased, whitespace-tokenized chunks. Excels at exact keyword and identifier matching.
* **Hybrid (`hybrid`)**: Retrieves the top `candidate_k` results from both dense and sparse search and merges them with **Reciprocal Rank Fusion (RRF)**:
  $$\text{score}(d) = \sum_{r \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_r(d)}$$
  where `k = 60` by default.

## Key Files

* `src/retrieval/hybrid_retriever.py` — `HybridRetriever` class supporting `dense`, `sparse`, and `hybrid` search modes, wired directly into `Embedder` and `FAISSVectorStore`.
* `src/retrieval/evaluate.py` — `recall_at_k`, `mrr`, and `evaluate_retriever` utilities for benchmarking retrieval quality.
* `run_retrieval.py` — Automatically rebuilds the local FAISS index from `vector_db/index_recursive_meta.json` if the binary `.faiss` file is missing, then prints side-by-side results for all three modes.
* `run_eval.py` — Runs Recall@3 and MRR benchmarks across four targeted queries covering the chunks in `index_recursive`.

## Setup & Usage

Install dependencies:

```powershell
pip install -r requirements.txt
