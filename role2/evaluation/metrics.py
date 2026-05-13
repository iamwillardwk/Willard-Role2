"""
evaluation/metrics.py
---------------------
Stage 2.2 — Retrieval Evaluation Metrics

Implements the four metrics you need to prove your retrieval works:

1. Precision@k — of the top-k results, what fraction are relevant?
        P@k = |relevant ∩ retrieved_top_k| / k

2. Recall@k — of ALL relevant items, what fraction did we retrieve?
        R@k = |relevant ∩ retrieved_top_k| / |relevant|

3. Mean Reciprocal Rank (MRR) — where is the FIRST relevant result?
        MRR = mean over queries of (1 / rank_of_first_relevant)

4. NDCG@k — penalises relevant results ranked lower (normalised).
        nDCG@k = DCG@k / IDCG@k
        DCG@k  = Σ rel_i / log2(i+1)   for i=1..k
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field


@dataclass
class MetricResult:
    """Holds evaluation results for a single query."""
    query_id: str
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float      # 1/rank of first relevant; 0 if none found
    ndcg_at_k: float


@dataclass
class AggregateMetrics:
    """Holds mean metrics across all queries in the golden test set."""
    mean_precision: float
    mean_recall: float
    mean_reciprocal_rank: float   # MRR
    mean_ndcg: float
    k: int
    n_queries: int
    per_query: list[MetricResult] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"\n{'='*50}\n"
            f"  RETRIEVAL EVALUATION RESULTS (k={self.k}, n={self.n_queries})\n"
            f"{'='*50}\n"
            f"  Precision@{self.k}: {self.mean_precision:.4f}\n"
            f"  Recall@{self.k}:    {self.mean_recall:.4f}\n"
            f"  MRR:          {self.mean_reciprocal_rank:.4f}\n"
            f"  NDCG@{self.k}:      {self.mean_ndcg:.4f}\n"
            f"{'='*50}"
        )


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    Precision@k: fraction of top-k retrieved that are relevant.

    Args:
        retrieved_ids: List of chunk IDs in retrieval rank order (best first).
        relevant_ids:  Set of chunk IDs that are labelled correct for this query.
        k:             Cutoff rank.
    """
    top_k = retrieved_ids[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    Recall@k: fraction of all relevant items found in top-k.

    Args:
        retrieved_ids: List of chunk IDs in retrieval rank order.
        relevant_ids:  Set of chunk IDs labelled as correct.
        k:             Cutoff rank.
    """
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """
    Reciprocal Rank: 1/rank of the first relevant result. 0 if none found.
    Used to compute MRR (Mean Reciprocal Rank) over many queries.
    """
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def dcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    Discounted Cumulative Gain @k.
    Binary relevance: relevant=1, not relevant=0.
    DCG@k = Σ rel_i / log2(i+1) for i=1..k
    """
    dcg = 0.0
    for i, cid in enumerate(retrieved_ids[:k], start=1):
        rel = 1.0 if cid in relevant_ids else 0.0
        dcg += rel / math.log2(i + 1)
    return dcg


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    Normalised DCG@k — DCG / ideal DCG (all relevant items at top).
    Range: 0.0 (worst) to 1.0 (perfect ranking).
    """
    actual_dcg = dcg_at_k(retrieved_ids, relevant_ids, k)
    # Ideal: all relevant items ranked first
    ideal_ids = list(relevant_ids) + [f"__dummy_{i}__" for i in range(k)]
    ideal_dcg = dcg_at_k(ideal_ids, relevant_ids, k)
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def evaluate_single(
    query_id: str,
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> MetricResult:
    """Compute all metrics for a single query."""
    return MetricResult(
        query_id=query_id,
        precision_at_k=precision_at_k(retrieved_ids, relevant_ids, k),
        recall_at_k=recall_at_k(retrieved_ids, relevant_ids, k),
        reciprocal_rank=reciprocal_rank(retrieved_ids, relevant_ids),
        ndcg_at_k=ndcg_at_k(retrieved_ids, relevant_ids, k),
    )


def evaluate_all(
    results: list[tuple[str, list[str], set[str]]],
    k: int,
) -> AggregateMetrics:
    """
    Evaluate retrieval across multiple queries and compute aggregate metrics.

    Args:
        results: List of (query_id, retrieved_chunk_ids, relevant_chunk_ids).
        k:       Evaluation cutoff.

    Returns:
        AggregateMetrics with mean scores and per-query breakdown.
    """
    per_query = [
        evaluate_single(qid, retrieved, relevant, k)
        for qid, retrieved, relevant in results
    ]
    n = len(per_query)
    if n == 0:
        return AggregateMetrics(0, 0, 0, 0, k=k, n_queries=0)

    return AggregateMetrics(
        mean_precision=sum(r.precision_at_k    for r in per_query) / n,
        mean_recall=   sum(r.recall_at_k       for r in per_query) / n,
        mean_reciprocal_rank=sum(r.reciprocal_rank for r in per_query) / n,
        mean_ndcg=     sum(r.ndcg_at_k         for r in per_query) / n,
        k=k,
        n_queries=n,
        per_query=per_query,
    )