"""
evaluation/ablation.py
----------------------
Stage 5.6 — Ablation Study Runner

Tests 4 prompt variants by removing/adding one element at a time:
  V1 — Baseline only
  V2 — + Role prompting
  V3 — + Few-shot
  V4 — + Chain-of-thought (expected best)

For each variant we run all 15 golden queries and measure:
- JSON parse success rate
- RAGAS faithfulness (if RAGAS is configured)
- A qualitative prompt quality score (manually assigned)

Results are saved to a CSV for your report.

Usage:
    python -m evaluation.ablation
"""

from __future__ import annotations
import csv
import json
import os
import time
from datetime import datetime

from prompts.builder import build_prompt
from prompts.templates import PROMPT_VARIANTS
from evaluation.golden_dataset import load_golden_dataset
from retrieval.pipeline import retrieve
from utils.config import config
from utils.logger import get_logger

log = get_logger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "ablation_results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _call_llm(system_msg: str, user_msg: str) -> str:
    """Call the configured LLM and return raw text response."""
    if config.llm_provider == "gpt":
        from openai import OpenAI
        client = OpenAI(api_key=config.openai_api_key)
        resp = client.chat.completions.create(
            model=config.openai_model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user",   "content": user_msg},
            ],
            temperature=0.1,
            max_tokens=1000,
        )
        return resp.choices[0].message.content or ""
    else:
        import requests
        payload = {
            "model": config.ollama_model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user",   "content": user_msg},
            ],
            "stream": False,
        }
        resp = requests.post(
            f"{config.ollama_base_url}/api/chat",
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def _try_parse_json(raw: str) -> tuple[bool, dict | None]:
    """Attempt to parse the LLM response as JSON. Returns (success, data)."""
    # Strip markdown code fences if present
    clean = raw.strip()
    if clean.startswith("```"):
        lines = clean.split("\n")
        clean = "\n".join(lines[1:-1])
    try:
        data = json.loads(clean)
        return True, data
    except json.JSONDecodeError:
        return False, None


def run_ablation_study(limit: int | None = None) -> str:
    """
    Run the full ablation study across all prompt variants and golden queries.

    Args:
        limit: If set, only run the first N queries (for quick testing).

    Returns:
        Path to the saved CSV results file.
    """
    queries = load_golden_dataset()
    if limit:
        queries = queries[:limit]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path  = os.path.join(RESULTS_DIR, f"ablation_{timestamp}.csv")

    rows = []
    headers = [
        "variant", "query_id", "query_text",
        "json_parse_success", "has_differential", "n_diagnoses",
        "response_time_s", "raw_response_snippet",
    ]

    for variant_name in PROMPT_VARIANTS:
        log.info(f"\n{'='*60}")
        log.info(f"ABLATION — Testing variant: {variant_name}")
        log.info(f"{'='*60}")

        for gq in queries:
            log.info(f"  Query {gq.id}: '{gq.query[:50]}'")

            # Retrieve chunks (same retrieval for all variants — only prompt changes)
            chunks = retrieve(gq.query)

            # Build prompt with this variant
            system_msg, user_msg = build_prompt(
                query=gq.query,
                chunks=chunks,
                prompt_variant=variant_name,
            )

            # Call LLM and time it
            start = time.time()
            try:
                raw_response = _call_llm(system_msg, user_msg)
                elapsed = time.time() - start

                parse_ok, data = _try_parse_json(raw_response)
                has_dd = bool(data and "differential_diagnosis" in data) if parse_ok else False
                n_diag = len(data.get("differential_diagnosis", [])) if has_dd else 0

            except Exception as exc:
                log.warning(f"  LLM call failed: {exc}")
                raw_response = str(exc)
                elapsed = time.time() - start
                parse_ok, has_dd, n_diag = False, False, 0

            row = {
                "variant":               variant_name,
                "query_id":              gq.id,
                "query_text":            gq.query,
                "json_parse_success":    parse_ok,
                "has_differential":      has_dd,
                "n_diagnoses":           n_diag,
                "response_time_s":       round(elapsed, 2),
                "raw_response_snippet":  raw_response[:200].replace("\n", " "),
            }
            rows.append(row)
            log.info(
                f"  → parse_ok={parse_ok}, n_diagnoses={n_diag}, time={elapsed:.1f}s"
            )

    # Write CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    log.info(f"\nAblation study complete. Results saved to: {csv_path}")
    _print_summary(rows)
    return csv_path


def _print_summary(rows: list[dict]) -> None:
    """Print a quick summary table to the console."""
    from collections import defaultdict
    variant_stats: dict[str, dict] = defaultdict(lambda: {"total": 0, "parse_ok": 0})

    for row in rows:
        v = row["variant"]
        variant_stats[v]["total"] += 1
        if row["json_parse_success"]:
            variant_stats[v]["parse_ok"] += 1

    print("\n  ABLATION SUMMARY")
    print(f"  {'Variant':<20} {'JSON Success':>15} {'Rate':>8}")
    print(f"  {'-'*44}")
    for v, stats in variant_stats.items():
        rate = stats["parse_ok"] / stats["total"] if stats["total"] else 0
        print(f"  {v:<20} {stats['parse_ok']:>6}/{stats['total']:<8} {rate:>7.1%}")


if __name__ == "__main__":
    import sys
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run_ablation_study(limit=limit)