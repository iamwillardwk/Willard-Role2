"""
Provider comparison benchmark — GPT vs Llama across the 20 clinical cases.

This is the empirical centrepiece of Phase 7 / Stage 7.3 of the reference
document. For each clinical test case in test_cases.json, we run the case
through every available provider and record four metrics:

    1. Schema compliance — did parse_llm_response() succeed on the FIRST
       try, without falling back to FALLBACK_RESPONSE? Indicates whether
       the LLM produced valid, schema-conformant JSON.
    2. Latency           — wall-clock time for the LLM call.
    3. Cost              — USD per call (GPT only; 0 for local Llama).
    4. Top diagnosis     — captured for later qualitative scoring against
       the rubric in Stage 7.3 of the reference document.

Output is a Markdown table that pastes directly into your final report.

Run from the project root:

    (.venv) PS C:\\Users\\USER\\Desktop\\MediassistRole_3> python -m benchmarks.benchmark_comparison

To save the report to disk:

    python -m benchmarks.benchmark_comparison > comparison_results.md

Behaviour when a provider is unavailable:

    The benchmark calls health_check() on each provider before running it.
    If health_check returns False (for instance, no OPENAI_API_KEY in
    .env, or Ollama not running), that provider is silently skipped and
    the table only contains rows for available providers. This means the
    same script works with one or two providers — no code changes when
    you eventually add an OpenAI key.
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from role3.parser import parse_llm_response
from role3.providers.base import LLMProvider
from role3.providers.gpt_provider import GPTProvider
from role3.providers.llama_provider import LlamaProvider


# Path to the 20 clinical test cases. Built in Step 23.
TEST_CASES_PATH = Path(__file__).parent / "test_cases.json"


# Optional limit on the number of cases to run. Set the environment
# variable BENCHMARK_LIMIT to a positive integer to run only the first N
# cases — useful for development on slow hardware where 20 full cases
# would take an hour. Unset (or 0) runs all cases.
def _get_case_limit() -> Optional[int]:
    raw = os.getenv("BENCHMARK_LIMIT", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
        return value if value > 0 else None
    except ValueError:
        return None


# OpenAI GPT-3.5-turbo pricing (per 1,000 tokens), Stage 3.2 of the reference.
# These are USED ONLY for the cost column. Llama is always $0.
GPT_INPUT_COST_PER_1K = 0.0005
GPT_OUTPUT_COST_PER_1K = 0.0015


def _build_messages(case: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Assemble the chat messages for a single test case.

    Mirrors the Query Planner in role3/main.py but does not import it —
    we want the benchmark to drive providers directly without the
    full pipeline's validation, so we can measure RAW provider output.

    Args:
        case: A single test-case dict with keys "symptoms" and "chunks".

    Returns:
        A two-message chat list (system + user) ready for provider.generate().
    """
    guidelines_text = "\n\n".join(case["chunks"])

    system_prompt = (
        "You are a clinical decision support assistant for Tanzanian "
        "healthcare facilities. Reason from the provided STG excerpts and "
        "respond ONLY with valid JSON in this schema:\n"
        "{\n"
        '  "diagnoses": [\n'
        '    {"rank": int, "condition": str, "probability": int, '
        '"reasoning": str, "evidence": str, "source_section": str}\n'
        "  ],\n"
        '  "follow_up_questions": [str],\n'
        '  "recommended_tests": [str],\n'
        '  "confidence_overall": "low" | "medium" | "high"\n'
        "}\n"
        "Probabilities sum to ~100. List 1-5 diagnoses ranked by likelihood."
    )

    user_message = (
        f"Patient symptoms: {case['symptoms']}\n\n"
        f"Relevant STG excerpts:\n{guidelines_text}\n\n"
        f"Provide a ranked differential diagnosis in the required JSON format."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]


def _estimate_gpt_cost(messages: List[Dict[str, str]], output_text: str) -> float:
    """
    Rough cost estimate for one GPT-3.5-turbo call.

    We do not call tiktoken here — a 4-chars-per-token approximation is
    accurate enough for cost reporting at three-decimal-place precision.
    """
    input_chars = sum(len(message["content"]) for message in messages)
    output_chars = len(output_text)
    input_tokens = input_chars / 4
    output_tokens = output_chars / 4
    return (
        (input_tokens / 1000) * GPT_INPUT_COST_PER_1K
        + (output_tokens / 1000) * GPT_OUTPUT_COST_PER_1K
    )


def _run_one_case(
    provider: LLMProvider, case: Dict[str, Any], is_gpt: bool
) -> Dict[str, Any]:
    """
    Run a single test case against one provider and capture metrics.

    Returns a dict with:
        case_id           — the identifier from the test case
        provider          — provider name (e.g. "GPTProvider")
        latency_seconds   — wall-clock time for the call
        schema_compliant  — True iff parse_llm_response() succeeded
        top_diagnosis     — first diagnosis condition (or None on failure)
        cost_usd          — for GPT only; 0 for Llama
        error             — exception message if the call raised; None otherwise
    """
    messages = _build_messages(case)
    start_time = time.perf_counter()

    try:
        raw_response = provider.generate(messages)
    except Exception as exc:
        return {
            "case_id": case["id"],
            "provider": provider.get_provider_name(),
            "latency_seconds": time.perf_counter() - start_time,
            "schema_compliant": False,
            "top_diagnosis": None,
            "cost_usd": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }

    latency = time.perf_counter() - start_time

    # Schema compliance check: parse_llm_response returns None on any
    # parsing or validation failure, so a non-None return is exactly the
    # property we want to count for compliance rate.
    parsed = parse_llm_response(raw_response)
    schema_compliant = parsed is not None
    top_diagnosis = parsed.diagnoses[0].condition if parsed is not None else None

    cost = _estimate_gpt_cost(messages, raw_response) if is_gpt else 0.0

    return {
        "case_id": case["id"],
        "provider": provider.get_provider_name(),
        "latency_seconds": latency,
        "schema_compliant": schema_compliant,
        "top_diagnosis": top_diagnosis,
        "cost_usd": cost,
        "error": None,
    }


def _build_available_providers() -> List[LLMProvider]:
    """
    Construct provider instances for those whose health_check passes.

    Returns an empty list if neither provider is reachable. This makes
    the benchmark work in any environment — single provider, both
    providers, or none — without code changes.
    """
    available: List[LLMProvider] = []

    # Try GPT first. May raise during construction if OPENAI_API_KEY is the
    # placeholder string from .env.example — we treat that as "unavailable".
    try:
        gpt = GPTProvider()
        if gpt.health_check():
            available.append(gpt)
            print(f"  ✓ {gpt.get_provider_name()} reachable")
        else:
            print("  ✗ GPTProvider health_check failed (skipping)")
    except Exception as exc:
        print(f"  ✗ GPTProvider not configured: {type(exc).__name__}")

    # Try Llama. Construction does not require credentials.
    try:
        llama = LlamaProvider()
        if llama.health_check():
            available.append(llama)
            print(f"  ✓ {llama.get_provider_name()} reachable")
        else:
            print("  ✗ LlamaProvider health_check failed (skipping)")
    except Exception as exc:
        print(f"  ✗ LlamaProvider not configured: {type(exc).__name__}")

    return available


def _print_summary_table(all_results: List[Dict[str, Any]]) -> None:
    """Render the per-case table and the aggregate per-provider summary."""
    print()
    print("# Provider Comparison Results")
    print()

    # Per-case detail table.
    print("## Per-case results")
    print()
    print(
        "| Case | Provider | Latency (s) | Schema OK | Top Diagnosis | Cost ($) | Error |"
    )
    print(
        "|------|----------|------------:|:---------:|---------------|---------:|:------|"
    )
    for result in all_results:
        schema_ok = "yes" if result["schema_compliant"] else "no"
        top = result["top_diagnosis"] or "—"
        error = result["error"] or ""
        print(
            f"| {result['case_id']} "
            f"| {result['provider']} "
            f"| {result['latency_seconds']:.2f} "
            f"| {schema_ok} "
            f"| {top} "
            f"| {result['cost_usd']:.5f} "
            f"| {error} |"
        )

    # Aggregate per-provider summary.
    print()
    print("## Per-provider summary")
    print()
    print(
        "| Provider | Cases | Schema Compliance | Mean Latency (s) | Total Cost ($) |"
    )
    print(
        "|----------|------:|------------------:|------------------:|---------------:|"
    )

    # Group results by provider, then aggregate.
    providers_seen: List[str] = []
    for result in all_results:
        if result["provider"] not in providers_seen:
            providers_seen.append(result["provider"])

    for provider_name in providers_seen:
        provider_results = [r for r in all_results if r["provider"] == provider_name]
        case_count = len(provider_results)
        compliance_count = sum(1 for r in provider_results if r["schema_compliant"])
        compliance_rate = compliance_count / case_count if case_count else 0
        mean_latency = (
            sum(r["latency_seconds"] for r in provider_results) / case_count
            if case_count else 0
        )
        total_cost = sum(r["cost_usd"] for r in provider_results)

        print(
            f"| {provider_name} "
            f"| {case_count} "
            f"| {compliance_rate * 100:.1f}% ({compliance_count}/{case_count}) "
            f"| {mean_latency:.2f} "
            f"| {total_cost:.4f} |"
        )

    print()


def main() -> None:
    """Run the comparison benchmark across every test case + every provider."""
    print("=" * 72)
    print("MediAssist Role 3 — provider comparison benchmark")
    print("=" * 72)

    # Load the 20 test cases.
    if not TEST_CASES_PATH.exists():
        print(f"ERROR: test_cases.json not found at {TEST_CASES_PATH}")
        print("Run Step 23 (create test_cases.json) before this benchmark.")
        return

    with open(TEST_CASES_PATH, "r", encoding="utf-8") as cases_file:
        cases: List[Dict[str, Any]] = json.load(cases_file)
    print(f"Loaded {len(cases)} test cases from {TEST_CASES_PATH.name}")

    # Honour BENCHMARK_LIMIT env var if set. Cases beyond the limit are
    # never sent to any provider, saving time for partial-run development.
    case_limit = _get_case_limit()
    if case_limit is not None and case_limit < len(cases):
        cases = cases[:case_limit]
        print(f"Limit applied: running first {case_limit} case(s) only "
              f"(BENCHMARK_LIMIT env var).")

    # Decide which providers to run.
    print()
    print("Checking provider availability:")
    providers = _build_available_providers()
    if not providers:
        print()
        print("ERROR: No providers reachable. Configure GPT or start Ollama.")
        return

    # Run every (case, provider) pair.
    all_results: List[Dict[str, Any]] = []
    for case in cases:
        print()
        print(f"Case {case['id']}: {case['symptoms'][:60]}...")
        for provider in providers:
            is_gpt = isinstance(provider, GPTProvider)
            print(f"  → {provider.get_provider_name()}...")
            result = _run_one_case(provider, case, is_gpt)
            all_results.append(result)
            status = "OK" if result["schema_compliant"] else "FAIL"
            note = result["error"] or result["top_diagnosis"] or "—"
            print(
                f"    {status} in {result['latency_seconds']:.1f}s — {note}"
            )

    _print_summary_table(all_results)


if __name__ == "__main__":
    main()
