"""
tests/test_encoder.py
---------------------
Unit tests for retrieval/encoder.py

No ChromaDB needed. No internet needed after first model download.
Run with:  python -m pytest tests/test_encoder.py -v
"""

import pytest
import numpy as np
import sys, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class TestPreprocessQuery:

    @pytest.fixture(autouse=True)
    def load(self):
        from retrieval.encoder import preprocess_query
        self.preprocess = preprocess_query

    def test_strips_leading_trailing_whitespace(self):
        assert self.preprocess("  fever and chills  ") == "fever and chills"

    def test_collapses_internal_spaces(self):
        assert self.preprocess("fever   and   chills") == "fever and chills"

    def test_rejects_query_under_3_chars(self):
        with pytest.raises(ValueError, match="too short"):
            self.preprocess("ab")

    def test_rejects_non_string_input(self):
        with pytest.raises(TypeError):
            self.preprocess(123)

    def test_rejects_none_input(self):
        with pytest.raises(TypeError):
            self.preprocess(None)

    def test_preserves_uppercase_abbreviations(self):
        result = self.preprocess("patient has SOB and high BP")
        assert "SOB" in result
        assert "BP"  in result

    def test_accepts_minimum_3_char_query(self):
        result = self.preprocess("HIV")
        assert result == "HIV"


class TestEncodeQuery:

    @pytest.fixture(autouse=True)
    def load(self):
        from retrieval.encoder import encode_query
        self.encode = encode_query

    def test_returns_numpy_array(self):
        assert isinstance(self.encode("patient has fever"), np.ndarray)

    def test_dtype_is_float32(self):
        assert self.encode("fever and chills").dtype == np.float32

    def test_output_is_1d(self):
        assert self.encode("fever and headache").ndim == 1

    def test_embedding_dimension_is_384(self):
        """all-MiniLM-L6-v2 produces 384-d embeddings."""
        result = self.encode("fever and chills")
        assert result.shape[0] == 384, (
            f"Expected 384-d embedding, got {result.shape[0]}. "
            "Confirm EMBEDDING_MODEL=all-MiniLM-L6-v2"
        )

    def test_output_is_unit_normalised(self):
        norm = float(np.linalg.norm(self.encode("patient with high fever")))
        assert abs(norm - 1.0) < 1e-5, f"Norm should be 1.0, got {norm:.6f}"

    def test_encoding_is_deterministic(self):
        q = "adult with fever and headache"
        np.testing.assert_array_almost_equal(self.encode(q), self.encode(q), decimal=6)

    def test_different_queries_produce_different_vectors(self):
        v1 = self.encode("patient has malaria")
        v2 = self.encode("patient has tuberculosis")
        assert not np.allclose(v1, v2)

    def test_whitespace_cleaned_before_encoding(self):
        v_clean = self.encode("fever and chills")
        v_messy = self.encode("  fever   and   chills  ")
        np.testing.assert_array_almost_equal(v_clean, v_messy, decimal=6)


class TestCosineSimilarity:

    @pytest.fixture(autouse=True)
    def load(self):
        from retrieval.encoder import cosine_similarity
        self.sim = cosine_similarity

    def test_identical_vectors_score_1(self):
        v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        assert abs(self.sim(v, v) - 1.0) < 1e-5

    def test_orthogonal_vectors_score_0(self):
        v1 = np.array([1.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0], dtype=np.float32)
        assert abs(self.sim(v1, v2)) < 1e-5

    def test_opposite_vectors_score_minus_1(self):
        v1 = np.array([1.0, 0.0], dtype=np.float32)
        v2 = np.array([-1.0, 0.0], dtype=np.float32)
        assert abs(self.sim(v1, v2) - (-1.0)) < 1e-5

    def test_zero_vector_returns_0(self):
        assert self.sim(np.zeros(2, dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32)) == 0.0

    def test_score_is_symmetric(self):
        from retrieval.encoder import encode_query
        v1 = encode_query("malaria with fever")
        v2 = encode_query("tuberculosis with cough")
        assert abs(self.sim(v1, v2) - self.sim(v2, v1)) < 1e-5

    def test_similar_clinical_queries_score_above_07(self):
        from retrieval.encoder import encode_query
        v1 = encode_query("patient with fever and chills")
        v2 = encode_query("adult has high temperature and rigors")
        score = self.sim(v1, v2)
        assert score > 0.7, f"Similar queries scored only {score:.4f}, expected > 0.70"

    def test_dissimilar_queries_score_lower_than_similar(self):
        from retrieval.encoder import encode_query
        v_fever1 = encode_query("fever and chills")
        v_fever2 = encode_query("high temperature and rigors")
        v_tb     = encode_query("cough for 3 weeks and weight loss")
        assert self.sim(v_fever1, v_fever2) > self.sim(v_fever1, v_tb)

    def test_result_always_in_range(self, random_unit_vectors):
        for i in range(len(random_unit_vectors)):
            for j in range(i + 1, min(i + 4, len(random_unit_vectors))):
                score = self.sim(random_unit_vectors[i], random_unit_vectors[j])
                assert -1.0 <= score <= 1.0, f"Score out of range: {score}"


class TestBatchEncoding:

    def test_batch_shape_matches_input_count(self, sample_queries):
        from retrieval.encoder import encode_batch
        result = encode_batch(sample_queries)
        assert result.shape == (len(sample_queries), 384)

    def test_batch_matches_individual_encodings(self, sample_queries):
        from retrieval.encoder import encode_query, encode_batch
        individual = np.stack([encode_query(q) for q in sample_queries])
        batch      = encode_batch(sample_queries)
        np.testing.assert_array_almost_equal(individual, batch, decimal=5)

    def test_batch_all_unit_normalised(self, sample_queries):
        from retrieval.encoder import encode_batch
        norms = np.linalg.norm(encode_batch(sample_queries), axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)