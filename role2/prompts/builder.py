"""
prompts/builder.py
------------------
Stage 5.1 & 5.5 — Prompt Assembly

Assembles the three-part prompt:
  1. System message  — role, rules, output schema (from templates.py)
  2. Context section — retrieved STG chunks (after token packing)
  3. User message    — doctor's symptom query

This module is the last step before Role 3 (Peter) calls the LLM.

Interface with Role 3:
    from prompts.builder import build_prompt
    system_msg, user_msg = build_prompt(query, chunks)
    # Pass system_msg and user_msg to the LLM provider
"""

from __future__ import annotations

from retrieval.searcher import RetrievedChunk
from prompts.templates import DEFAULT_SYSTEM_PROMPT, get_prompt_variant
from prompts.token_counter import pack_chunks
from utils.config import config
from utils.logger import get_logger

log = get_logger(__name__)


def _format_chunks_as_context(chunks: list[RetrievedChunk]) -> str:
    """
    Format retrieved chunks into a readable context block.

    Each chunk is labelled with its source metadata so the LLM can
    cite specific guideline sections in its output.
    """
    if not chunks:
        return "[No relevant guideline sections were retrieved.]"

    lines = ["=== TANZANIA STG GUIDELINE EXCERPTS ===\n"]
    for i, chunk in enumerate(chunks, start=1):
        section  = chunk.metadata.get("section", "Unknown Section")
        disease  = chunk.metadata.get("disease", "")
        page     = chunk.metadata.get("page", "")

        header_parts = [f"[Excerpt {i}]"]
        if section:
            header_parts.append(f"Section: {section}")
        if disease:
            header_parts.append(f"Disease: {disease}")
        if page:
            header_parts.append(f"Page: {page}")

        lines.append(" | ".join(header_parts))
        lines.append(chunk.text.strip())
        lines.append("")   # blank line between chunks

    lines.append("=== END OF GUIDELINE EXCERPTS ===")
    return "\n".join(lines)


def build_prompt(
    query: str,
    chunks: list[RetrievedChunk],
    prompt_variant: str | None = None,
    apply_token_packing: bool = True,
) -> tuple[str, str]:
    """
    Build the final (system_message, user_message) pair for the LLM.

    Args:
        query:               Original clinical symptom query from the doctor.
        chunks:              Re-ranked chunks from the retrieval pipeline.
        prompt_variant:      Name of the prompt template variant to use.
                             None → uses DEFAULT_SYSTEM_PROMPT (v4_cot).
                             Pass "v1_baseline", "v2_role", etc. for ablation.
        apply_token_packing: If True, trim chunks to fit within context window.

    Returns:
        (system_message, user_message) — pass both directly to the LLM.
    """
    # ── Select system prompt ──────────────────────────────────────────────
    if prompt_variant:
        system_message = get_prompt_variant(prompt_variant)
    else:
        system_message = DEFAULT_SYSTEM_PROMPT

    # ── Token-aware chunk selection ───────────────────────────────────────
    if apply_token_packing:
        packed_chunks = pack_chunks(
            chunks=chunks,
            system_message=system_message,
            user_query=query,
            max_tokens=config.max_context_tokens,
        )
    else:
        packed_chunks = chunks

    # ── Format context block ──────────────────────────────────────────────
    context_block = _format_chunks_as_context(packed_chunks)

    # ── Assemble user message ─────────────────────────────────────────────
    user_message = (
        f"{context_block}\n\n"
        f"=== PATIENT SYMPTOM DESCRIPTION ===\n"
        f"{query.strip()}\n"
        f"=== END ===\n\n"
        f"Based ONLY on the guideline excerpts above, provide a ranked differential diagnosis."
    )

    log.info(
        f"Prompt built: {len(packed_chunks)} chunks included, "
        f"variant={'default' if not prompt_variant else prompt_variant}."
    )

    return system_message, user_message


def build_prompt_from_pipeline(
    query: str,
    prompt_variant: str | None = None,
) -> tuple[str, str]:
    """
    Convenience function: run the full retrieval pipeline AND build the prompt.

    Useful for quick end-to-end testing without calling pipeline.retrieve()
    separately.
    """
    from retrieval.pipeline import retrieve
    chunks = retrieve(query)
    return build_prompt(query, chunks, prompt_variant=prompt_variant)