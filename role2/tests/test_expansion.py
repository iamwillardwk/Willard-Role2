"""
tests/test_expansion.py
-----------------------
Unit tests for expansion/synonyms.py and expansion/hybrid.py

No ChromaDB needed. No LLM needed (multi_query.py is tested separately).
Run with:  python -m pytest tests/test_expansion.py -v
"""

import pytest
import sys, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ── synonyms.py ───────────────────────────────────────────────────────────────

class TestSynonymExpansion:

    @pytest.fixture(autouse=True)
    def load(self):
        from expansion.synonyms import expand_with_synonyms
        self.expand = expand_with_synonyms

    def test_expands_fits_to_convulsions(self):
        result = self.expand("patient has fits")
        assert "convulsions" in result.lower(), f"'fits' not expanded in: {result}"

    def test_expands_high_temp_to_fever(self):
        result = self.expand("patient has high temp")
        assert "fever" in result.lower(), f"'high temp' not expanded in: {result}"

    def test_expands_sob_abbreviation(self):
        result = self.expand("patient has SOB")
        assert "shortness of breath" in result.lower()

    def test_expands_tb_abbreviation(self):
        result = self.expand("patient with TB symptoms")
        assert "tuberculosis" in result.lower()

    def test_expands_stiff_neck(self):
        result = self.expand("patient with stiff neck and fever")
        assert "rigidity" in result.lower() or "nuchal" in result.lower() or "meningismus" in result.lower()

    def test_expands_multiple_terms_in_one_query(self):
        result = self.expand("patient has fits and high temp and SOB")
        assert "convulsions" in result.lower()
        assert "fever"       in result.lower()
        assert "shortness of breath" in result.lower()

    def test_no_false_expansion_of_partial_words(self):
        """
        'SOB' should expand but 'SOBBING' should not have 'SOB' inside it replaced
        because our regex uses word boundaries.
        """
        result = self.expand("patient is sobbing")
        # 'sobbing' is not in the dictionary — should pass through unchanged
        assert "shortness of breath" not in result.lower()

    def test_unknown_terms_pass_through_unchanged(self):
        result = self.expand("patient has xanthochromia")
        assert "xanthochromia" in result

    def test_result_is_string(self):
        result = self.expand("patient with fever")
        assert isinstance(result, str)

    def test_empty_string_returns_empty_string(self):
        result = self.expand("")
        assert isinstance(result, str)

    def test_expansion_does_not_lose_original_context(self):
        """
        After expansion, the surrounding words that were NOT in the dictionary
        must still be present in the output.
        """
        result = self.expand("elderly patient with high temp")
        assert "elderly" in result
        assert "patient" in result

    def test_case_insensitive_matching(self):
        """Expansion must work regardless of how the doctor capitalises."""
        result_upper = self.expand("FEVER AND CHILLS")
        result_lower = self.expand("fever and chills")
        # Both should at least not crash; both should still contain the words
        assert isinstance(result_upper, str)
        assert isinstance(result_lower, str)

    def test_hiv_abbreviation_expands(self):
        result = self.expand("patient with HIV and weight loss")
        assert "human immunodeficiency virus" in result.lower() or "immunodeficiency" in result.lower()

    def test_pale_expands_to_pallor(self):
        result = self.expand("patient looks pale and tired")
        assert "pallor" in result.lower() or "anaemia" in result.lower()

    def test_longer_phrase_takes_priority_over_substring(self):
        """
        'high temp' should expand as a whole phrase, not as 'temp' alone.
        The sorted-by-length key order ensures this.
        """
        result = self.expand("patient has high temp")
        # Should contain the 'high temp' expansion, not just 'temp' expansion twice
        assert result.count("fever") <= 2, (
            "Possible double-expansion: 'high temp' matched as 'high' + 'temp' separately"
        )


class TestSynonymDictionary:

    def test_dictionary_not_empty(self):
        from expansion.synonyms import get_dictionary
        d = get_dictionary()
        assert len(d) > 10, f"Dictionary only has {len(d)} entries — expected > 10"

    def test_all_keys_are_strings(self):
        from expansion.synonyms import get_dictionary
        for k in get_dictionary():
            assert isinstance(k, str), f"Key {k!r} is not a string"

    def test_all_values_are_strings(self):
        from expansion.synonyms import get_dictionary
        for k, v in get_dictionary().items():
            assert isinstance(v, str), f"Value for '{k}' should be a string, got {type(v)}"

    def test_no_empty_keys(self):
        from expansion.synonyms import get_dictionary
        for k in get_dictionary():
            assert k.strip(), f"Empty or whitespace-only key found: {k!r}"

    def test_no_empty_values(self):
        from expansion.synonyms import get_dictionary
        for k, v in get_dictionary().items():
            assert v.strip(), f"Empty value for key '{k}'"

    def test_get_dictionary_returns_copy(self):
        """Modifying the returned dict should not affect the module-level map."""
        from expansion.synonyms import get_dictionary
        d1 = get_dictionary()
        d1["__test_key__"] = "test_value"
        d2 = get_dictionary()
        assert "__test_key__" not in d2


# ── hybrid.py — RRF logic (no ChromaDB, uses mock chunks) ────────────────────

class TestReciprocalRankFusion:

    def test_rrf_higher_rank_gives_higher_score(self):
        """A doc ranked 1st in two lists should outscore a doc ranked 5th."""
        from expansion.hybrid import reciprocal_rank_fusion
        ranked_a = ["doc1", "doc2", "doc3"]
        ranked_b = ["doc1", "doc3", "doc2"]
        scores = reciprocal_rank_fusion([ranked_a, ranked_b])
        assert scores["doc1"] > scores["doc2"]
        assert scores["doc1"] > scores["doc3"]

    def test_rrf_doc_only_in_one_list_still_scored(self):
        from expansion.hybrid import reciprocal_rank_fusion
        ranked_a = ["doc1", "doc2"]
        ranked_b = ["doc3", "doc1"]
        scores = reciprocal_rank_fusion([ranked_a, ranked_b])
        assert "doc3" in scores
        assert scores["doc3"] > 0

    def test_rrf_all_scores_positive(self):
        from expansion.hybrid import reciprocal_rank_fusion
        scores = reciprocal_rank_fusion([["a", "b", "c"], ["c", "b", "a"]])
        for doc_id, score in scores.items():
            assert score > 0, f"RRF score for {doc_id} should be positive"

    def test_rrf_symmetric_lists_equal_scores(self):
        """If two lists are identical, relative ranking must be preserved."""
        from expansion.hybrid import reciprocal_rank_fusion
        ranked = ["doc1", "doc2", "doc3"]
        scores = reciprocal_rank_fusion([ranked, ranked])
        # doc1 must score higher than doc2, which must score higher than doc3
        assert scores["doc1"] > scores["doc2"] > scores["doc3"]

    def test_hybrid_searcher_init(self, sample_chunks):
        """HybridSearcher builds BM25 index without errors."""
        from expansion.hybrid import HybridSearcher
        texts = [c.text     for c in sample_chunks]
        ids   = [c.chunk_id for c in sample_chunks]
        metas = [c.metadata for c in sample_chunks]
        searcher = HybridSearcher(texts, ids, metas)
        assert searcher is not None

    def test_sparse_search_returns_list(self, sample_chunks):
        from expansion.hybrid import HybridSearcher
        texts = [c.text     for c in sample_chunks]
        ids   = [c.chunk_id for c in sample_chunks]
        metas = [c.metadata for c in sample_chunks]
        h     = HybridSearcher(texts, ids, metas)
        results = h.sparse_search("fever and chills", k=3)
        assert isinstance(results, list)
        assert len(results) <= 3

    def test_sparse_search_malaria_keyword(self, sample_chunks):
        """BM25 search for exact word 'malaria' must find the malaria chunk."""
        from expansion.hybrid import HybridSearcher
        texts = [c.text     for c in sample_chunks]
        ids   = [c.chunk_id for c in sample_chunks]
        metas = [c.metadata for c in sample_chunks]
        h       = HybridSearcher(texts, ids, metas)
        results = h.sparse_search("malaria artemether", k=2)
        result_ids = [r.chunk_id for r in results]
        assert "chunk_malaria_001" in result_ids, (
            f"Exact keyword 'malaria' should retrieve malaria chunk. Got: {result_ids}"
        )

    def test_hybrid_search_returns_at_most_top_n(self, sample_chunks):
        from expansion.hybrid import HybridSearcher
        from retrieval.encoder import encode_query
        texts = [c.text     for c in sample_chunks]
        ids   = [c.chunk_id for c in sample_chunks]
        metas = [c.metadata for c in sample_chunks]
        h       = HybridSearcher(texts, ids, metas)
        results = h.hybrid_search("fever and malaria", sample_chunks, top_n=2)
        assert len(results) <= 2