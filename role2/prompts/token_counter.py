"""
prompts/token_counter.py
------------------------
Stage 6.2 — Token Counting and Context Window Management

Every LLM has a hard token limit:
  - GPT-3.5-turbo: ~4,096 tokens (some variants: 16,384)
  - Llama 3 8B:    ~8,192 tokens

Your prompt = system message + retrieved chunks + user query + output buffer.
If you exceed the limit the API errors or silently truncates your input.

This module:
1. Counts tokens accurately (tiktoken for GPT, HuggingFace for Llama).
2. Implements a greedy context-packing algorithm:
       Reserve space for system message + user query + output buffer (500 tok).
       Fill remaining space with chunks, best-ranked first.
"""

from __future__ import annotations

from retrieval.searcher import RetrievedChunk
from utils.config import config
from utils.logger import get_logger

log = get_logger(__name__)

# Token budget reserved for the LLM's output
_OUTPUT_BUFFER_TOKENS = 500
# Token budget reserved for system message overhead
_SYSTEM_OVERHEAD_TOKENS = 300


# ── Token counting ────────────────────────────────────────────────────────────

def count_tokens_gpt(text: str, model: str = "gpt-3.5-turbo") -> int:
    """Count tokens for an OpenAI model using tiktoken."""
    try:
        import tiktoken
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def count_tokens_llama(text: str) -> int:
    """Count tokens for Llama 3 using the HuggingFace tokenizer."""
    try:
        from transformers import AutoTokenizer
        # Cache the tokenizer at module level to avoid reloading
        if not hasattr(count_tokens_llama, "_tokenizer"):
            log.info("Loading Llama tokenizer for token counting...")
            count_tokens_llama._tokenizer = AutoTokenizer.from_pretrained(  # type: ignore
                "meta-llama/Meta-Llama-3-8B",
                use_fast=True,
            )
        tok = count_tokens_llama._tokenizer  # type: ignore
        return len(tok.encode(text))
    except Exception as exc:
        # Fallback: rough estimate (1 token ≈ 4 characters for English text)
        log.warning(f"Llama tokenizer unavailable ({exc}). Using char-based estimate.")
        return len(text) // 4


def count_tokens(text: str) -> int:
    """
    Count tokens for the currently configured LLM provider.
    """
    if config.llm_provider == "gpt":
        return count_tokens_gpt(text, model=config.openai_model)
    return count_tokens_llama(text)


# ── Context packing ───────────────────────────────────────────────────────────

def pack_chunks(
    chunks: list[RetrievedChunk],
    system_message: str,
    user_query: str,
    max_tokens: int | None = None,
) -> list[RetrievedChunk]:
    """
    Select as many top-ranked chunks as fit within the token budget.

    Algorithm:
        1. Reserve tokens for system message, user query, and output.
        2. Iterate through chunks in rank order (best first).
        3. Add each chunk until the budget is exhausted.

    Args:
        chunks:         Re-ranked chunks in best-first order.
        system_message: The system prompt text (to measure its token cost).
        user_query:     The user's query (to measure its token cost).
        max_tokens:     Total token limit. Defaults to config.max_context_tokens.

    Returns:
        Subset of chunks that fit within the budget.
    """
    max_tokens = max_tokens or config.max_context_tokens

    # Calculate fixed costs
    system_tokens = count_tokens(system_message)
    query_tokens  = count_tokens(user_query)
    fixed_tokens  = system_tokens + query_tokens + _OUTPUT_BUFFER_TOKENS + _SYSTEM_OVERHEAD_TOKENS

    available = max_tokens - fixed_tokens
    if available <= 0:
        log.warning(
            f"System message ({system_tokens} tok) + query ({query_tokens} tok) "
            f"already exceed budget ({max_tokens} tok). No chunks can be added."
        )
        return []

    log.info(
        f"Token budget: {max_tokens} total | {fixed_tokens} fixed | "
        f"{available} available for chunks."
    )

    selected: list[RetrievedChunk] = []
    used_tokens = 0

    for chunk in chunks:
        chunk_tokens = count_tokens(chunk.text)
        if used_tokens + chunk_tokens <= available:
            selected.append(chunk)
            used_tokens += chunk_tokens
            log.debug(
                f"  Added chunk {chunk.chunk_id} ({chunk_tokens} tok). "
                f"Running total: {used_tokens}/{available}."
            )
        else:
            log.info(
                f"  Skipping chunk {chunk.chunk_id} ({chunk_tokens} tok) — "
                f"would exceed budget."
            )

    log.info(
        f"Context packing complete: {len(selected)}/{len(chunks)} chunks selected "
        f"({used_tokens} tokens)."
    )
    return selected