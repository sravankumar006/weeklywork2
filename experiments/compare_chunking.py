import json
import time
from pathlib import Path
from src.chunking.registry import available_chunkers
from src.pipeline.ingestion import IngestionPipeline


def main():
    output_dir = Path("evaluation_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for strategy in available_chunkers():
        start = time.perf_counter()
        pipeline = IngestionPipeline(data_dir="data/raw", strategy=strategy)
        chunks, store = pipeline.run(save_name=f"index_{strategy}")
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        lengths = [len(c["text"]) for c in chunks]
        results[strategy] = {
            "num_chunks": len(chunks),
            "avg_chunk_length": round(sum(lengths) / len(lengths), 2),
            "min_chunk_length": min(lengths),
            "max_chunk_length": max(lengths),
            "total_vectors": store.index.ntotal,
            "ingestion_time_ms": elapsed_ms,
        }

        print(
            f"[{strategy}] chunks={len(chunks)} | "
            f"avg_len={results[strategy]['avg_chunk_length']} | "
            f"time={elapsed_ms} ms"
        )

    out_path = output_dir / "chunking_comparison.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved comparison to {out_path}")


if __name__ == "__main__":
    main()