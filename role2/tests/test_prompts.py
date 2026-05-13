"""
tests/test_prompts.py
---------------------
Unit tests for:
  - prompts/templates.py  (4 ablation variants, grounding rules)
  - prompts/token_counter.py  (counting, context packing)
  - prompts/builder.py  (prompt assembly, context formatting)

No ChromaDB needed. No LLM needed.
Run with:  python -m pytest tests/test_prompts.py -v
"""

import pytest
import sys, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ── prompts/templates.py ──────────────────────────────────────────────────────

class TestPromptTemplates:

    def test_all_four_variants_exist(self):
        from prompts.templates import PROMPT_VARIANTS
        for name in ["v1_baseline", "v2_role", "v3_fewshot", "v4_cot"]:
            assert name in PROMPT_VARIANTS, f"Missing variant: '{name}'"

    def test_all_variants_are_non_empty_strings(self):
        from prompts.templates import PROMPT_VARIANTS
        for name, text in PROMPT_VARIANTS.items():
            assert isinstance(text, str)
            assert len(text) > 50, f"Variant '{name}' is suspiciously short"

    def test_all_variants_contain_tanzania_stg_reference(self):
        """Every variant must instruct the LLM to use the Tanzania STG."""
        from prompts.templates import PROMPT_VARIANTS
        for name, text in PROMPT_VARIANTS.items():
            assert "Tanzania STG" in text or "Tanzania" in text, (
                f"Variant '{name}' missing Tanzania STG grounding reference"
            )

    def test_all_variants_contain_json_instruction(self):
        """Every variant must ask for JSON output."""
        from prompts.templates import PROMPT_VARIANTS
        for name, text in PROMPT_VARIANTS.items():
            assert "JSON" in text, f"Variant '{name}' missing JSON output instruction"

    def test_all_variants_contain_grounding_rule(self):
        """Every variant must have the 'ONLY' grounding constraint."""
        from prompts.templates import PROMPT_VARIANTS
        for name, text in PROMPT_VARIANTS.items():
            assert "exclusively" in text.lower() or "only" in text.lower(), (
                f"Variant '{name}' missing grounding constraint keyword"
            )

    def test_v1_is_the_shortest_variant(self):
        """V1 (baseline) has no persona/few-shot/CoT so it should be shortest."""
        from prompts.templates import PROMPT_VARIANTS
        lengths = {name: len(text) for name, text in PROMPT_VARIANTS.items()}
        assert lengths["v1_baseline"] < lengths["v2_role"]
        assert lengths["v2_role"]     < lengths["v3_fewshot"]

    def test_v3_contains_few_shot_example(self):
        from prompts.templates import PROMPT_VARIANTS
        assert "EXAMPLE" in PROMPT_VARIANTS["v3_fewshot"]

    def test_v4_contains_chain_of_thought(self):
        """V4 must instruct the model to reason step by step."""
        from prompts.templates import PROMPT_VARIANTS
        text = PROMPT_VARIANTS["v4_cot"]
        has_cot = "step" in text.lower() or "reason" in text.lower()
        assert has_cot, "v4_cot should contain a chain-of-thought instruction"

    def test_v4_contains_fewshot_and_cot(self):
        """V4 should have both the few-shot example AND CoT."""
        from prompts.templates import PROMPT_VARIANTS
        text = PROMPT_VARIANTS["v4_cot"]
        assert "EXAMPLE" in text,   "v4_cot missing few-shot example"
        has_cot = "step" in text.lower() or "reason" in text.lower()
        assert has_cot,              "v4_cot missing chain-of-thought"

    def test_get_prompt_variant_returns_correct_text(self):
        from prompts.templates import get_prompt_variant, PROMPT_VARIANTS
        for name in PROMPT_VARIANTS:
            assert get_prompt_variant(name) == PROMPT_VARIANTS[name]

    def test_get_prompt_variant_raises_on_unknown_name(self):
        from prompts.templates import get_prompt_variant
        with pytest.raises(KeyError):
            get_prompt_variant("v99_nonexistent")

    def test_default_system_prompt_is_v4(self):
        from prompts.templates import DEFAULT_SYSTEM_PROMPT, PROMPT_VARIANTS
        assert DEFAULT_SYSTEM_PROMPT == PROMPT_VARIANTS["v4_cot"], (
            "DEFAULT_SYSTEM_PROMPT should be the most complete variant (v4_cot)"
        )


# ── prompts/token_counter.py ──────────────────────────────────────────────────

class TestTokenCounter:

    def test_count_tokens_returns_positive_int(self):
        from prompts.token_counter import count_tokens
        result = count_tokens("patient has fever and headache")
        assert isinstance(result, int)
        assert result > 0

    def test_longer_text_has_more_tokens(self):
        from prompts.token_counter import count_tokens
        short = count_tokens("fever")
        long  = count_tokens(
            "patient has fever and chills and severe headache and myalgia for three days"
        )
        assert long > short

    def test_empty_string_has_zero_or_few_tokens(self):
        from prompts.token_counter import count_tokens
        result = count_tokens("")
        assert result == 0 or result <= 2  # some tokenisers add BOS/EOS

    def test_count_increases_proportionally(self):
        """Doubling the text should roughly double the token count."""
        from prompts.token_counter import count_tokens
        text = "patient with fever and headache "
        n1   = count_tokens(text)
        n2   = count_tokens(text * 2)
        ratio = n2 / n1 if n1 > 0 else 0
        assert 1.5 < ratio < 2.5, f"Expected ~2x tokens, got ratio {ratio:.2f}"


class TestPackChunks:

    def test_pack_chunks_returns_list(self, sample_chunks):
        from prompts.token_counter import pack_chunks
        from prompts.templates import DEFAULT_SYSTEM_PROMPT
        result = pack_chunks(
            chunks=sample_chunks,
            system_message=DEFAULT_SYSTEM_PROMPT,
            user_query="patient has fever",
            max_tokens=3000,
        )
        assert isinstance(result, list)

    def test_pack_respects_token_budget(self, sample_chunks):
        """Packed chunks must not push total tokens over the budget."""
        from prompts.token_counter import pack_chunks, count_tokens
        from prompts.templates import DEFAULT_SYSTEM_PROMPT
        max_tokens = 1000
        packed = pack_chunks(
            chunks=sample_chunks,
            system_message=DEFAULT_SYSTEM_PROMPT,
            user_query="fever",
            max_tokens=max_tokens,
        )
        # Count what we would actually use
        total = (
            count_tokens(DEFAULT_SYSTEM_PROMPT)
            + count_tokens("fever")
            + sum(count_tokens(c.text) for c in packed)
        )
        assert total <= max_tokens + 100, (  # +100 for overhead allowance
            f"Packed prompt uses {total} tokens, budget was {max_tokens}"
        )

    def test_pack_empty_chunks_returns_empty(self):
        from prompts.token_counter import pack_chunks
        result = pack_chunks([], "system msg", "query", max_tokens=3000)
        assert result == []

    def test_pack_preserves_best_first_order(self, sample_chunks):
        """
        Chunks are added in rank order (best first).
        The packed result should be a prefix of the input.
        """
        from prompts.token_counter import pack_chunks
        packed = pack_chunks(
            chunks=sample_chunks,
            system_message="You are a clinical assistant.",
            user_query="fever",
            max_tokens=3000,
        )
        original_ids = [c.chunk_id for c in sample_chunks]
        packed_ids   = [c.chunk_id for c in packed]
        # Every packed chunk_id must appear in the original order
        indices = [original_ids.index(cid) for cid in packed_ids]
        assert indices == sorted(indices), (
            "Packed chunks are not in the same order as the input (best-first)"
        )


# ── prompts/builder.py ────────────────────────────────────────────────────────

class TestPromptBuilder:

    def test_returns_two_element_tuple(self, sample_chunks):
        from prompts.builder import build_prompt
        result = build_prompt("patient has fever", sample_chunks, apply_token_packing=False)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_system_message_is_non_empty_string(self, sample_chunks):
        from prompts.builder import build_prompt
        system_msg, _ = build_prompt("patient has fever", sample_chunks, apply_token_packing=False)
        assert isinstance(system_msg, str)
        assert len(system_msg) > 10

    def test_user_message_is_non_empty_string(self, sample_chunks):
        from prompts.builder import build_prompt
        _, user_msg = build_prompt("patient has fever", sample_chunks, apply_token_packing=False)
        assert isinstance(user_msg, str)
        assert len(user_msg) > 10

    def test_user_message_contains_original_query(self, sample_chunks):
        from prompts.builder import build_prompt
        query = "patient has fits and high temp"
        _, user_msg = build_prompt(query, sample_chunks, apply_token_packing=False)
        assert query in user_msg, "Original query not found in assembled user message"

    def test_user_message_contains_guideline_context_header(self, sample_chunks):
        from prompts.builder import build_prompt
        _, user_msg = build_prompt("fever", sample_chunks, apply_token_packing=False)
        assert "GUIDELINE EXCERPTS" in user_msg

    def test_user_message_contains_chunk_text(self, sample_chunks):
        from prompts.builder import build_prompt
        _, user_msg = build_prompt("fever", sample_chunks, apply_token_packing=False)
        # At least the first chunk's text should appear in the context
        assert sample_chunks[0].text[:40] in user_msg

    def test_user_message_contains_section_metadata(self, sample_chunks):
        from prompts.builder import build_prompt
        _, user_msg = build_prompt("fever", sample_chunks, apply_token_packing=False)
        # Section names from metadata should appear in the formatted context
        assert "Malaria" in user_msg or "Section" in user_msg

    def test_empty_chunks_shows_no_results_message(self):
        from prompts.builder import build_prompt
        _, user_msg = build_prompt("fever", [], apply_token_packing=False)
        assert "No relevant" in user_msg

    def test_variant_v1_produces_shortest_system_message(self, sample_chunks):
        from prompts.builder import build_prompt
        sys_v1, _ = build_prompt("fever", sample_chunks,
                                  prompt_variant="v1_baseline", apply_token_packing=False)
        sys_v4, _ = build_prompt("fever", sample_chunks,
                                  prompt_variant="v4_cot", apply_token_packing=False)
        assert len(sys_v1) < len(sys_v4), (
            "v1_baseline system message should be shorter than v4_cot"
        )

    def test_all_variants_produce_valid_prompts(self, sample_chunks):
        from prompts.builder import build_prompt
        for variant in ["v1_baseline", "v2_role", "v3_fewshot", "v4_cot"]:
            sys_msg, usr_msg = build_prompt(
                "fever and chills",
                sample_chunks,
                prompt_variant=variant,
                apply_token_packing=False,
            )
            assert len(sys_msg) > 0, f"Empty system message for variant {variant}"
            assert len(usr_msg) > 0, f"Empty user message for variant {variant}"

    def test_with_token_packing_does_not_exceed_budget(self, sample_chunks):
        """With packing enabled, the system message + context should be reasonable."""
        from prompts.builder import build_prompt
        from prompts.token_counter import count_tokens
        sys_msg, usr_msg = build_prompt(
            "fever and chills",
            sample_chunks,
            apply_token_packing=True,
        )
        total = count_tokens(sys_msg) + count_tokens(usr_msg)
        assert total < 4000, f"Total token count {total} exceeds expected budget"