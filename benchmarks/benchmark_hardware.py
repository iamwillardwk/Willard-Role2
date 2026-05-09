"""
Hardware benchmark for local LLM models served via Ollama.

Stage 4.5 of the reference document defines four metrics worth measuring:

    1. First token latency  — seconds from request to first token streamed.
    2. Tokens per second    — steady-state generation speed.
    3. Total response time  — feeds the NFR-03 check (must be < 5 seconds).
    4. Memory delta         — RAM consumed by the process during inference.

The output is a Markdown table that pastes directly into your final report.

Run from the project root:

    (.venv) PS C:\\Users\\USER\\Desktop\\MediassistRole_3> python -m benchmarks.benchmark_hardware

To save the report:

    python -m benchmarks.benchmark_hardware > benchmark_results.md

To benchmark different quantization levels (the comparison Stage 4.5 of the
reference doc recommends), pull each variant in Ollama first:

    ollama pull llama3:8b-instruct-q4_K_M
    ollama pull llama3:8b-instruct-q5_K_M
    ollama pull llama3:8b-instruct-q8_0

…then add the names to BENCHMARK_MODELS below and re-run.
"""

import time
from typing import Any, Dict, List, Optional

import psutil
from openai import OpenAI


# Models to benchmark. Each must already be pulled in Ollama (verify with
# `ollama list` from your terminal). Comment / uncomment lines to change
# the comparison set without editing the rest of the file.
BENCHMARK_MODELS: List[str] = [
    "mistral:7b-instruct",
    # "llama3",
    # "llama3:8b-instruct-q5_K_M",
    # "llama3:8b-instruct-q8_0",
]

# Number of warmup runs per model. The first call always includes a model
# load into RAM, which inflates first-token latency. We discard warmups
# and average the runs that follow.
WARMUP_RUNS = 1

# Number of measurement runs averaged per model. Three is the reference's
# recommendation — enough to smooth out per-call jitter without making
# the benchmark take an hour.
MEASUREMENT_RUNS = 3

# NFR-03 target: end-to-end response time below this is "production-viable"
# from the project's spec. Stage 4.5 says: if you cannot meet this, document
# the finding honestly rather than hiding it.
NFR_03_TARGET_SECONDS = 5.0

# Hard ceiling on output tokens per benchmark call. Bounds each run's wall
# time to predictable limits even on slow hardware.
MAX_TOKENS = 400

# Fixed test prompt used across every run so model latencies are
# apples-to-apples comparable. Mimics a realistic MediAssist call:
# system prompt + symptoms + a small retrieved STG excerpt + JSON request.
TEST_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are a clinical decision support assistant for Tanzanian "
            "healthcare facilities. Reason from the provided STG excerpt and "
            "respond ONLY with valid JSON in the format "
            "{\"diagnoses\": [{\"condition\": \"...\", \"probability\": 50, "
            "\"reasoning\": \"...\"}]}."
        ),
    },
    {
        "role": "user",
        "content": (
            "Patient symptoms: fever, chills, severe headache for 3 days, "
            "with rigors and body aches.\n\n"
            "STG excerpt: 'Malaria is endemic in mainland Tanzania. Cardinal "
            "features of uncomplicated falciparum malaria include fever with "
            "rigors, headache, chills, sweating, and myalgia. Diagnosis must "
            "be confirmed with mRDT or microscopy before treatment.'\n\n"
            "Provide a single most-likely diagnosis with brief reasoning."
        ),
    },
]


def _benchmark_single_call(client: OpenAI, model: str) -> Dict[str, float]:
    """
    Run one streaming generation and capture timing + memory metrics.

    Streaming is required to measure first-token latency. A non-streaming
    call would only let us measure total response time, not the wait until
    the first token appears.

    Returns a dict with five fields:
        first_token_latency  — seconds until the first token arrived
        total_response_time  — seconds for the full response to finish
        tokens_generated     — total token count produced
        tokens_per_second    — generation throughput
        memory_delta_mb      — change in process RSS during the call
    """
    process = psutil.Process()
    mem_before_mb = process.memory_info().rss / 1024 / 1024

    overall_start = time.perf_counter()
    first_token_time: Optional[float] = None
    token_count = 0

    stream = client.chat.completions.create(
        model=model,
        messages=TEST_MESSAGES,
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta is None:
            # Some chunks contain only role/finish_reason metadata, not text.
            continue
        if first_token_time is None:
            first_token_time = time.perf_counter() - overall_start
        token_count += 1

    total_time = time.perf_counter() - overall_start
    mem_after_mb = process.memory_info().rss / 1024 / 1024

    return {
        "first_token_latency": first_token_time or 0.0,
        "total_response_time": total_time,
        "tokens_generated": token_count,
        "tokens_per_second": token_count / total_time if total_time > 0 else 0.0,
        "memory_delta_mb": mem_after_mb - mem_before_mb,
    }


def _benchmark_one_model(
    client: OpenAI, model: str
) -> Optional[Dict[str, Any]]:
    """
    Run WARMUP_RUNS + MEASUREMENT_RUNS calls and return the averaged metrics.

    Returns None if the model failed entirely (not pulled, network error,
    Ollama not running, etc.) so the table-printing code can skip the row
    rather than crash.
    """
    print(f"\n{'=' * 72}")
    print(f"Benchmarking: {model}")
    print(f"{'=' * 72}")

    # Warmup — first call loads the model into RAM. We discard these.
    for warmup_index in range(WARMUP_RUNS):
        print(f"  warmup {warmup_index + 1}/{WARMUP_RUNS} (loading model)...")
        try:
            _benchmark_single_call(client, model)
        except Exception as exc:
            print(f"  WARMUP FAILED: {type(exc).__name__}: {exc}")
            return None

    # Measurement — these are averaged into the final report.
    runs: List[Dict[str, float]] = []
    for run_index in range(MEASUREMENT_RUNS):
        print(f"  measurement {run_index + 1}/{MEASUREMENT_RUNS}...")
        try:
            result = _benchmark_single_call(client, model)
            runs.append(result)
            print(
                f"    → first token: {result['first_token_latency']:.2f}s, "
                f"total: {result['total_response_time']:.2f}s, "
                f"{result['tokens_per_second']:.1f} tok/s, "
                f"{int(result['tokens_generated'])} tokens"
            )
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            continue

    if not runs:
        return None

    # Average each metric across the measurement runs.
    return {
        "model": model,
        "first_token_latency": sum(r["first_token_latency"] for r in runs) / len(runs),
        "total_response_time": sum(r["total_response_time"] for r in runs) / len(runs),
        "tokens_per_second": sum(r["tokens_per_second"] for r in runs) / len(runs),
        "tokens_generated": sum(r["tokens_generated"] for r in runs) / len(runs),
        "memory_delta_mb": sum(r["memory_delta_mb"] for r in runs) / len(runs),
    }


def _print_results_table(results: List[Optional[Dict[str, Any]]]) -> None:
    """Render results as a Markdown table — copy/paste-ready for the report."""
    print()
    print("# Hardware Benchmark Results")
    print()
    print(f"NFR-03 target: total response time < {NFR_03_TARGET_SECONDS}s")
    print(
        f"Runs averaged: {MEASUREMENT_RUNS} measurement runs per model "
        f"(after {WARMUP_RUNS} warmup run(s))."
    )
    print()
    print(
        "| Model | First Token (s) | Total Time (s) | "
        "Tokens/s | Tokens | Memory Δ (MB) | NFR-03 |"
    )
    print(
        "|-------|----------------:|---------------:|"
        "---------:|-------:|--------------:|:------:|"
    )

    for result in results:
        if result is None:
            continue
        meets_nfr03 = (
            "PASS" if result["total_response_time"] < NFR_03_TARGET_SECONDS
            else "FAIL"
        )
        print(
            f"| {result['model']} "
            f"| {result['first_token_latency']:.2f} "
            f"| {result['total_response_time']:.2f} "
            f"| {result['tokens_per_second']:.1f} "
            f"| {int(result['tokens_generated'])} "
            f"| {result['memory_delta_mb']:.1f} "
            f"| {meets_nfr03} |"
        )
    print()


def main() -> None:
    """Entry point — runs the full benchmark across every BENCHMARK_MODELS entry."""
    print("=" * 72)
    print("MediAssist Role 3 — hardware benchmark")
    print("=" * 72)
    print(f"Models to test:        {BENCHMARK_MODELS}")
    print(f"Warmup runs / model:   {WARMUP_RUNS}")
    print(f"Measurement runs / model: {MEASUREMENT_RUNS}")
    print(f"Max tokens per call:   {MAX_TOKENS}")
    print(f"NFR-03 target:         < {NFR_03_TARGET_SECONDS}s")

    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

    results: List[Optional[Dict[str, Any]]] = []
    for model in BENCHMARK_MODELS:
        results.append(_benchmark_one_model(client, model))

    _print_results_table(results)


if __name__ == "__main__":
    main()
