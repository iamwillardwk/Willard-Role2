"""
tests/test_pipeline.py
----------------------
Integration tests for the full Role 2 pipeline.

STAGE 1 — Unit-level (no DB, no LLM):
    Tests individual components using the conftest fixtures.

STAGE 2 — Mock DB integration:
    Uses a temporary in-memory ChromaDB seeded with 5 STG chunks.
    Full pipeline runs: expand → encode → retrieve → rerank → build_prompt.
    NO real Role 1 DB needed. NO LLM needed.

STAGE 3 — Real Role 1 DB (auto-skipped if not available):
    Connects to the actual Chroma path from config.
    Skipped until Athuman's DB is set up.

Run with:
    python -m pytest tests/test_pipeline.py -v               # all
    python -m pytest tests/test_pipeline.py -v -k "Stage1"   # unit only
    python -m pytest tests/test_pipeline.py -v -k "Stage2"   # mock DB only
"""

import pytest
import sys, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — No DB needed
# ══════════════════════════════════════════════════════════════════════════════

class TestStage1PipelineComponents:
    """
    Tests that don't touch ChromaDB.
    Validate that each step can run in isolation using conftest mock data.
    """

    def test_synonym_expansion_runs(self):
        from expansion.synonyms import expand_with_synonyms
        result = expand_with_synonyms("patient has fits and high temp")
        assert "convulsions" in result.lower()
        assert "fever" in result.lower()

    def test_encoder_produces_valid_vector(self):
        import numpy as np
        from retrieval.encoder import encode_query
        vec = encode_query("adult patient with fever and chills")
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (384,)
        assert abs(float(vec @ vec) - 1.0) < 1e-5   # unit norm check

    def test_cosine_similarity_manual_check(self):
        import numpy as np
        from retrieval.encoder import encode_query, cosine_similarity
        v1 = encode_query("malaria with fever and chills")
        v2 = encode_query("high temperature and rigors malaria")
        v3 = encode_query("chronic cough with weight loss")
        sim_related   = cosine_similarity(v1, v2)
        sim_unrelated = cosine_similarity(v1, v3)
        assert sim_related > sim_unrelated, (
            f"Malaria-malaria sim ({sim_related:.3f}) should exceed "
            f"malaria-TB sim ({sim_unrelated:.3f})"
        )

    def test_prompt_builder_with_mock_chunks(self, sample_chunks):
        from prompts.builder import build_prompt
        sys_msg, usr_msg = build_prompt(
            "child with fits and fever",
            sample_chunks,
            apply_token_packing=False,
        )
        assert "Tanzania" in sys_msg
        assert "child with fits and fever" in usr_msg
        assert "Malaria" in usr_msg  # chunk metadata appears in context

    def test_golden_dataset_loads_15_queries(self):
        from evaluation.golden_dataset import load_golden_dataset
        queries = load_golden_dataset()
        assert len(queries) == 15
        for q in queries:
            assert q.query, f"Empty query for id {q.id}"
            assert q.relevant_sections, f"No relevant sections for id {q.id}"

    def test_metrics_precision_recall_symmetry(self):
        """Quick sanity check: 5 relevant, retrieve all 5 → both = 1.0"""
        from evaluation.metrics import precision_at_k, recall_at_k
        retrieved = ["a", "b", "c", "d", "e"]
        relevant  = {"a", "b", "c", "d", "e"}
        assert abs(precision_at_k(retrieved, relevant, k=5) - 1.0) < 1e-9
        assert abs(recall_at_k(retrieved, relevant, k=5)    - 1.0) < 1e-9

    def test_deduplication_of_multi_query_results(self, sample_chunks):
        """When same chunk appears from two query vectors, keep highest score."""
        from retrieval.searcher import STGSearcher, RetrievedChunk
        import copy
        chunk_copy = copy.copy(sample_chunks[0])
        chunk_copy.score = 0.55   # lower than the original 0.92
        merged = STGSearcher.deduplicate([sample_chunks, [chunk_copy]])
        ids    = [c.chunk_id for c in merged]
        assert ids.count(sample_chunks[0].chunk_id) == 1
        kept_score = next(c.score for c in merged if c.chunk_id == sample_chunks[0].chunk_id)
        assert kept_score == 0.92  # original higher score preserved


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — Mock ChromaDB (in-memory, 5 seeded STG chunks)
# ══════════════════════════════════════════════════════════════════════════════

class TestStage2MockDBPipeline:
    """
    Full pipeline tests against a temporary disk-based ChromaDB.
    Uses conftest.populated_collection to seed the DB, then patches
    config so STGSearcher points at it.
    """

    @pytest.fixture(autouse=True)
    def patch_config_to_mock_db(self, tmp_path, sample_chunk_dicts):
        """
        For every test in this class: create a temp ChromaDB on disk,
        seed it, patch config, yield, then clean up automatically.
        """
        from sentence_transformers import SentenceTransformer
        import chromadb
        from unittest.mock import patch

        model   = SentenceTransformer("all-MiniLM-L6-v2")
        texts   = [d["text"]     for d in sample_chunk_dicts]
        ids     = [d["chunk_id"] for d in sample_chunk_dicts]
        metas   = [d["metadata"] for d in sample_chunk_dicts]
        vectors = model.encode(texts, normalize_embeddings=True).tolist()

        db_path = str(tmp_path / "mock_chroma")
        client  = chromadb.PersistentClient(path=db_path)
        col     = client.get_or_create_collection(
            "stg_chunks",
            metadata={"hnsw:space": "cosine"},
        )
        col.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)

        with patch("utils.config.config.chroma_path", db_path), \
             patch("utils.config.config.chroma_collection", "stg_chunks"), \
             patch("utils.config.config.use_multi_query", False), \
             patch("utils.config.config.top_k", 5), \
             patch("utils.config.config.rerank_top_n", 3):
            yield

    def test_retrieve_returns_list(self):
        from retrieval.pipeline import retrieve
        results = retrieve("patient with fever and chills", use_multi_query=False)
        assert isinstance(results, list)

    def test_retrieve_returns_at_most_rerank_top_n_chunks(self):
        from retrieval.pipeline import retrieve
        results = retrieve("fever", use_multi_query=False)
        assert len(results) <= 3   # rerank_top_n patched to 3

    def test_retrieve_chunks_have_required_fields(self):
        from retrieval.pipeline import retrieve
        from retrieval.searcher import RetrievedChunk
        results = retrieve("patient has headache and fever", use_multi_query=False)
        for chunk in results:
            assert isinstance(chunk, RetrievedChunk)
            assert chunk.chunk_id
            assert chunk.text
            assert isinstance(chunk.score, float)
            assert isinstance(chunk.metadata, dict)

    def test_malaria_query_retrieves_malaria_chunk(self):
        """
        A clear malaria query should surface a malaria chunk in the top 2.
        Core semantic quality test.
        """
        from retrieval.pipeline import retrieve
        results = retrieve(
            "adult patient with fever, chills, and body aches for 3 days",
            use_multi_query=False,
        )
        top_2_ids = [c.chunk_id for c in results[:2]]
        assert any("malaria" in cid.lower() for cid in top_2_ids), (
            f"Expected malaria chunk in top 2. Got: {top_2_ids}"
        )

    def test_tb_query_retrieves_tb_chunk(self):
        from retrieval.pipeline import retrieve
        results   = retrieve(
            "patient with cough for 3 weeks, night sweats, weight loss",
            use_multi_query=False,
        )
        result_ids = [c.chunk_id for c in results]
        assert "chunk_tb_001" in result_ids, (
            f"TB chunk not found. Retrieved: {result_ids}"
        )

    def test_synonym_expansion_improves_retrieval(self):
        """
        Query with abbreviations (SOB) should still retrieve pneumonia chunk
        after synonym expansion converts it to 'shortness of breath'.
        """
        from retrieval.pipeline import retrieve
        results    = retrieve(
            "patient has SOB and fever and chest pain",
            use_expansion=True,
            use_multi_query=False,
        )
        result_ids = [c.chunk_id for c in results]
        assert "chunk_pneumonia_001" in result_ids, (
            f"Pneumonia chunk not retrieved with SOB expansion. Got: {result_ids}"
        )

    def test_full_prompt_build_from_pipeline(self):
        """Retrieve → build_prompt produces non-empty (system, user) strings."""
        from retrieval.pipeline import retrieve
        from prompts.builder import build_prompt
        query   = "child with stiff neck and fever"
        chunks  = retrieve(query, use_multi_query=False)
        sys_msg, usr_msg = build_prompt(query, chunks, apply_token_packing=True)
        assert len(sys_msg) > 100
        assert query in usr_msg
        assert "GUIDELINE EXCERPTS" in usr_msg

    def test_pipeline_with_reranking_enabled(self):
        """Pipeline with use_reranking=True should still return valid chunks."""
        from retrieval.pipeline import retrieve
        results = retrieve(
            "severe malaria with unconsciousness",
            use_multi_query=False,
            use_reranking=True,
            rerank_top_n=2,
        )
        assert isinstance(results, list)
        assert len(results) <= 2

    def test_pipeline_with_reranking_disabled(self):
        from retrieval.pipeline import retrieve
        results = retrieve(
            "fever and chills",
            use_multi_query=False,
            use_reranking=False,
        )
        assert isinstance(results, list)
        assert len(results) > 0

    def test_pipeline_degradation_on_empty_query_raises(self):
        """A too-short query should raise before hitting ChromaDB."""
        from retrieval.pipeline import retrieve
        with pytest.raises((ValueError, Exception)):
            retrieve("ab")


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — Real Role 1 database (auto-skipped until available)
# ══════════════════════════════════════════════════════════════════════════════

class TestStage3RealDatabase:
    """
    End-to-end tests against Athuman's real ChromaDB.
    All tests skip automatically if the DB path doesn't exist.
    """

    @pytest.fixture(autouse=True)
    def skip_if_no_real_db(self):
        from utils.config import config
        if not os.path.exists(config.chroma_path):
            pytest.skip(
                f"Real Role 1 DB not found at '{config.chroma_path}'. "
                "These tests will run automatically once the DB is set up."
            )

    def test_real_db_pipeline_malaria(self):
        from retrieval.pipeline import retrieve
        chunks = retrieve(
            "adult patient with fever, chills, and headache for 3 days",
            use_multi_query=False,
        )
        assert len(chunks) > 0
        assert chunks[0].score > 0.3, (
            f"Top similarity {chunks[0].score:.4f} too low. "
            "Check that EMBEDDING_MODEL matches Role 1's encoding model."
        )

    def test_real_db_pipeline_full_prompt(self):
        from retrieval.pipeline import retrieve
        from prompts.builder import build_prompt
        query   = "patient with cough and night sweats"
        chunks  = retrieve(query, use_multi_query=False)
        sys_msg, usr_msg = build_prompt(query, chunks)
        assert "Tanzania" in sys_msg
        assert query in usr_msg
        assert len(chunks) > 0

    def test_real_db_chunks_have_section_metadata(self):
        """Role 1 must store 'section' in chunk metadata."""
        from retrieval.pipeline import retrieve
        chunks = retrieve("fever", use_multi_query=False)
        for chunk in chunks[:3]:
            assert "section" in chunk.metadata, (
                f"Chunk {chunk.chunk_id} missing 'section' metadata key. "
                "Coordinate with Role 1 (Athuman) to confirm metadata schema."
            )

    def test_real_db_meningitis_query(self):
        from retrieval.pipeline import retrieve
        chunks = retrieve(
            "patient with stiff neck, severe headache, and fever",
            use_multi_query=False,
        )
        assert len(chunks) > 0
        # At least one of the top 3 should mention meningitis
        top_texts = " ".join(c.text.lower() for c in chunks[:3])
        assert "meningitis" in top_texts or "neck" in top_texts, (
            "Meningitis query did not retrieve relevant content from the real DB"
        )