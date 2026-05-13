"""
evaluation/ragas_eval.py
------------------------
Stage 7.3 & 7.4 — RAGAS-Based RAG Evaluation

RAGAS (RAG Assessment) measures four dimensions automatically:
  1. Faithfulness     — Does the answer stay within the retrieved context?
                        (Hallucination detection — most important for patient safety)
  2. Answer Relevance — Does the answer address the actual question?
  3. Context Precision — Are the retrieved chunks actually relevant?
  4. Context Recall   — Were all necessary chunks retrieved?

Source paper: arxiv.org/abs/2309.15217 (cite in your report)
Library:      github.com/explodinggradients/ragas

Usage:
    python -m evaluation.ragas_eval

NOTE: RAGAS calls an LLM internally to judge faithfulness and relevance.
Set OPENAI_API_KEY or configure Ollama before running.
"""

from __future__ import annotations
import json
import os
from datetime import datetime

from utils.config import config
from utils.logger import get_logger

log = get_logger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "ragas_results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _build_ragas_dataset(queries, retrieve_fn, llm_call_fn) -> list[dict]:
    """
    Build the dataset format RAGAS expects:
    [
      {
        "question":  str,
        "answer":    str,        # LLM output
        "contexts":  list[str],  # retrieved chunk texts
        "ground_truths": list[str]  # correct section texts (optional)
      }
    ]
    """
    from prompts.builder import build_prompt

    dataset = []
    for gq in queries:
        log.info(f"Building RAGAS sample for query {gq.id}...")
        chunks = retrieve_fn(gq.query)
        contexts = [c.text for c in chunks]

        system_msg, user_msg = build_prompt(gq.query, chunks)
        answer = llm_call_fn(system_msg, user_msg)

        dataset.append({
            "question":    gq.query,
            "answer":      answer,
            "contexts":    contexts,
            "ground_truths": gq.relevant_sections,
        })
    return dataset


def run_ragas_evaluation(limit: int | None = None) -> dict:
    """
    Run the RAGAS evaluation pipeline over golden test queries.

    Args:
        limit: If set, evaluate only the first N queries (for testing).

    Returns:
        Dict of mean RAGAS scores: {faithfulness, answer_relevancy, ...}
    """
    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from datasets import Dataset
    except ImportError:
        log.error(
            "RAGAS not installed. Run: pip install ragas datasets\n"
            "Then re-run this script."
        )
        return {}

    from evaluation.golden_dataset import load_golden_dataset
    from retrieval.pipeline import retrieve
    from evaluation.ablation import _call_llm

    queries = load_golden_dataset()
    if limit:
        queries = queries[:limit]

    log.info(f"Building RAGAS dataset for {len(queries)} queries...")
    raw_dataset = _build_ragas_dataset(queries, retrieve, _call_llm)

    hf_dataset = Dataset.from_list(raw_dataset)

    log.info("Running RAGAS evaluation (this may take a few minutes)...")
    result = evaluate(
        hf_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )

    scores = dict(result)
    log.info("\nRAGAS RESULTS:")
    for metric, score in scores.items():
        log.info(f"  {metric:<25}: {score:.4f}")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"ragas_{timestamp}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"scores": scores, "n_queries": len(queries)}, f, indent=2)
    log.info(f"Results saved to: {out_path}")

    return scores


if __name__ == "__main__":
    import sys
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run_ragas_evaluation(limit=limit)