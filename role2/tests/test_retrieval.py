"""
tests/test_retrieval.py
------------------------
Unit tests for:
  - evaluation/metrics.py  (Precision@k, Recall@k, MRR, NDCG)
  - reranking/reranker.py  (cross-encoder re-ranking)

No ChromaDB needed. No internet after first model download.
Run with:  python -m pytest tests/test_retrieval.py -v
"""

import pytest
import sys, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ── Precision@k ───────────────────────────────────────────────────────────────

class TestPrecisionAtK:

    @pytest.fixture(autouse=True)
    def load(self):
        from evaluation.metrics import precision_at_k
        self.p = precision_at_k

    def test_perfect_precision(self):
        assert abs(self.p(["a", "b", "c"], {"a", "b", "c"}, k=3) - 1.0) < 1e-9

    def test_zero_precision(self):
        assert abs(self.p(["x", "y", "z"], {"a", "b"}, k=3) - 0.0) < 1e-9

    def test_partial_precision(self):
        # 2 hits out of 3 retrieved
        assert abs(self.p(["a", "x", "b"], {"a", "b", "c"}, k=3) - 2/3) < 1e-9

    def test_k_cutoff_respected(self):
        # Only look at first 2 — 1 hit → 0.5
        assert abs(self.p(["a", "x", "b", "y"], {"a", "b"}, k=2) - 0.5) < 1e-9

    def test_k_larger_than_results(self):
        # Only 2 results but k=5 — 2 hits out of 5 slots → 0.4
        assert abs(self.p(["a", "b"], {"a", "b", "c"}, k=5) - 2/5) < 1e-9

    def test_empty_retrieved(self):
        assert self.p([], {"a", "b"}, k=3) == 0.0

    def test_empty_relevant(self):
        # All retrieved but nothing is relevant → 0
        assert self.p(["a", "b"], set(), k=2) == 0.0


# ── Recall@k ──────────────────────────────────────────────────────────────────

class TestRecallAtK:

    @pytest.fixture(autouse=True)
    def load(self):
        from evaluation.metrics import recall_at_k
        self.r = recall_at_k

    def test_perfect_recall(self):
        assert abs(self.r(["a", "b"], {"a", "b"}, k=2) - 1.0) < 1e-9

    def test_zero_recall(self):
        assert abs(self.r(["x", "y"], {"a", "b"}, k=2) - 0.0) < 1e-9

    def test_partial_recall(self):
        # Found 1 of 2 relevant → 0.5
        assert abs(self.r(["a", "x", "y"], {"a", "b"}, k=3) - 0.5) < 1e-9

    def test_empty_relevant_returns_0(self):
        assert self.r(["a", "b"], set(), k=2) == 0.0

    def test_recall_can_exceed_precision(self):
        """
        Recall and precision measure different things.
        With 10 relevant items and k=10, recall can be 1.0
        even if precision is low.
        """
        relevant = {f"doc_{i}" for i in range(10)}
        retrieved = list(relevant)
        assert abs(self.r(retrieved, relevant, k=10) - 1.0) < 1e-9


# ── Mean Reciprocal Rank ──────────────────────────────────────────────────────

class TestReciprocalRank:

    @pytest.fixture(autouse=True)
    def load(self):
        from evaluation.metrics import reciprocal_rank
        self.rr = reciprocal_rank

    def test_first_result_relevant(self):
        assert abs(self.rr(["a", "b", "c"], {"a"}) - 1.0) < 1e-9

    def test_second_result_relevant(self):
        assert abs(self.rr(["x", "a", "c"], {"a"}) - 0.5) < 1e-9

    def test_third_result_relevant(self):
        assert abs(self.rr(["x", "y", "a"], {"a"}) - 1/3) < 1e-6

    def test_none_relevant_returns_0(self):
        assert self.rr(["x", "y", "z"], {"a"}) == 0.0

    def test_multiple_relevant_uses_first(self):
        """MRR uses rank of FIRST relevant hit only."""
        # First hit is at rank 2 → 0.5, not rank 1
        assert abs(self.rr(["x", "a", "b"], {"a", "b"}) - 0.5) < 1e-9

    def test_empty_retrieved_returns_0(self):
        assert self.rr([], {"a"}) == 0.0


# ── NDCG@k ────────────────────────────────────────────────────────────────────

class TestNDCG:

    @pytest.fixture(autouse=True)
    def load(self):
        from evaluation.metrics import ndcg_at_k
        self.ndcg = ndcg_at_k

    def test_perfect_ndcg_is_1(self):
        assert abs(self.ndcg(["a", "b"], {"a", "b"}, k=2) - 1.0) < 1e-9

    def test_zero_ndcg(self):
        assert abs(self.ndcg(["x", "y"], {"a", "b"}, k=2) - 0.0) < 1e-9

    def test_ndcg_between_0_and_1(self):
        score = self.ndcg(["a", "x", "b"], {"a", "b"}, k=3)
        assert 0.0 <= score <= 1.0

    def test_ndcg_penalises_lower_rank(self):
        """
        'a' at rank 1 should score higher NDCG than 'a' at rank 2.
        This tests the discounting mechanism.
        """
        score_rank1 = self.ndcg(["a", "x"], {"a"}, k=2)
        score_rank2 = self.ndcg(["x", "a"], {"a"}, k=2)
        assert score_rank1 > score_rank2, (
            f"Rank-1 NDCG ({score_rank1:.4f}) should exceed rank-2 ({score_rank2:.4f})"
        )

    def test_empty_relevant_returns_0(self):
        assert self.ndcg(["a", "b"], set(), k=2) == 0.0


# ── evaluate_all ──────────────────────────────────────────────────────────────

class TestEvaluateAll:

    def test_returns_aggregate_metrics_object(self):
        from evaluation.metrics import evaluate_all, AggregateMetrics
        results = [("q1", ["a", "b"], {"a", "b"})]
        agg = evaluate_all(results, k=2)
        assert isinstance(agg, AggregateMetrics)

    def test_n_queries_correct(self):
        from evaluation.metrics import evaluate_all
        results = [
            ("q1", ["a", "b", "c"], {"a", "b"}),
            ("q2", ["x", "a", "c"], {"a", "b"}),
        ]
        agg = evaluate_all(results, k=3)
        assert agg.n_queries == 2

    def test_perfect_results_all_ones(self):
        from evaluation.metrics import evaluate_all
        results = [("q1", ["a", "b"], {"a", "b"})]
        agg = evaluate_all(results, k=2)
        assert abs(agg.mean_precision - 1.0) < 1e-9
        assert abs(agg.mean_recall    - 1.0) < 1e-9
        assert abs(agg.mean_ndcg      - 1.0) < 1e-9

    def test_all_metrics_in_range(self):
        from evaluation.metrics import evaluate_all
        results = [
            ("q1", ["a", "b", "c"], {"a", "b"}),
            ("q2", ["x", "y", "a"], {"a", "b"}),
            ("q3", ["x", "y", "z"], {"a", "b"}),
        ]
        agg = evaluate_all(results, k=3)
        assert 0.0 <= agg.mean_precision          <= 1.0
        assert 0.0 <= agg.mean_recall             <= 1.0
        assert 0.0 <= agg.mean_reciprocal_rank    <= 1.0
        assert 0.0 <= agg.mean_ndcg               <= 1.0

    def test_empty_results_returns_zero_metrics(self):
        from evaluation.metrics import evaluate_all
        agg = evaluate_all([], k=3)
        assert agg.n_queries == 0


# ── Reranker ──────────────────────────────────────────────────────────────────

class TestReranker:
    """
    Tests the cross-encoder reranker.
    Requires sentence-transformers cross-encoder model download on first run.
    """

    def test_reranker_initialises(self):
        from reranking.reranker import Reranker
        r = Reranker()
        assert r is not None

    def test_rerank_returns_list(self, sample_chunks):
        from reranking.reranker import Reranker
        r       = Reranker()
        results = r.rerank("patient with fever and chills", sample_chunks, top_n=3)
        assert isinstance(results, list)

    def test_rerank_respects_top_n(self, sample_chunks):
        from reranking.reranker import Reranker
        r       = Reranker()
        results = r.rerank("fever and headache", sample_chunks, top_n=2)
        assert len(results) == 2

    def test_rerank_empty_input_returns_empty(self):
        from reranking.reranker import Reranker
        r = Reranker()
        assert r.rerank("any query", [], top_n=3) == []

    def test_rerank_scores_are_floats(self, sample_chunks):
        from reranking.reranker import Reranker
        r       = Reranker()
        results = r.rerank("fever", sample_chunks, top_n=3)
        for chunk in results:
            assert isinstance(chunk.score, float)

    def test_rerank_can_change_order(self, sample_chunks):
        """
        Cross-encoder may reorder bi-encoder results.
        This test checks the reranker DOES something — not that it gives
        a specific order (which depends on the model).
        We verify by checking the top result is still in our original chunk set.
        """
        from reranking.reranker import Reranker
        r       = Reranker()
        results = r.rerank("severe malaria with convulsions and unconsciousness", sample_chunks, top_n=3)
        original_ids = {c.chunk_id for c in sample_chunks}
        for chunk in results:
            assert chunk.chunk_id in original_ids, (
                f"Reranker returned an unknown chunk_id: {chunk.chunk_id}"
            )

    def test_severe_malaria_query_promotes_severe_chunk(self, sample_chunks):
        """
        A query about severe malaria should promote chunk_malaria_002
        (severe malaria) over chunk_malaria_001 (uncomplicated).
        This is a semantic quality check on the cross-encoder.
        """
        from reranking.reranker import Reranker
        r = Reranker()
        results = r.rerank(
            "patient is unconscious with convulsions and severe anaemia",
            sample_chunks,
            top_n=3,
        )
        top_id = results[0].chunk_id
        assert top_id == "chunk_malaria_002", (
            f"Expected severe malaria chunk at top, got {top_id}. "
            "Cross-encoder should rank severe malaria higher for this query."
        )