"""
benchmarks/benchmark_topk.py
-----------------------------
Stage 3.3 — Top-k Tuning Benchmark

Tests k = 1, 2, 3, 5, 7, 10 against the golden test set and records
Precision@k and Recall@k for each value.

The results table from this experiment is a direct deliverable for your
academic report — it demonstrates data-driven parameter selection.

Usage:
    python -m benchmarks.benchmark_topk
"""

from __future__ import annotations
import csv
import os
from datetime import datetime

from retrieval.encoder import encode_query
from retrieval.searcher import STGSearcher
from evaluation.golden_dataset import load_golden_dataset
from evaluation.metrics import precision_at_k, recall_at_k
from utils.logger import get_logger

log = get_logger(__name__)

K_VALUES    = [1, 2, 3, 5, 7, 10]
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "benchmark_results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_topk_benchmark() -> str:
    """
    Run the k-tuning experiment and save results to CSV.

    Returns:
        Path to the saved CSV file.
    """
    queries  = load_golden_dataset()
    searcher = STGSearcher()

    # Map section names → chunk IDs (coordinate with Role 1 for this mapping)
    # For now we simulate: in practice replace with real chunk IDs from Chroma.
    log.warning(
        "NOTE: relevant_chunk_ids not yet mapped. "
        "Coordinate with Role 1 (Athuman) to map STG section names → chunk IDs. "
        "Metrics will be 0 until mapping is complete."
    )

    rows = []
    for k in K_VALUES:
        log.info(f"\nEvaluating k={k}...")
        precisions, recalls = [], []

        for gq in queries:
            query_vec = encode_query(gq.query)
            chunks    = searcher.search(query_vec, k=k)
            retrieved_ids = [c.chunk_id for c in chunks]

            p = precision_at_k(retrieved_ids, gq.relevant_chunk_ids, k)
            r = recall_at_k(retrieved_ids, gq.relevant_chunk_ids, k)
            precisions.append(p)
            recalls.append(r)

        mean_p = sum(precisions) / len(precisions)
        mean_r = sum(recalls)    / len(recalls)

        log.info(f"  k={k:2d}  |  Precision@k={mean_p:.4f}  |  Recall@k={mean_r:.4f}")
        rows.append({"k": k, "precision_at_k": mean_p, "recall_at_k": mean_r})

    # Save CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path  = os.path.join(RESULTS_DIR, f"topk_benchmark_{timestamp}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["k", "precision_at_k", "recall_at_k"])
        writer.writeheader()
        writer.writerows(rows)

    log.info(f"\nTop-k benchmark complete. Results saved to: {csv_path}")

    # Print summary table
    print(f"\n{'k':>4}  {'Precision@k':>14}  {'Recall@k':>12}")
    print("-" * 35)
    for row in rows:
        print(f"{row['k']:>4}  {row['precision_at_k']:>14.4f}  {row['recall_at_k']:>12.4f}")

    return csv_path


if __name__ == "__main__":
    run_topk_benchmark()