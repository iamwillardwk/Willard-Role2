# MediAssist — Role 2: Retrieval Engine & Prompt Engineering Specialist

**Owner:** Willard Willbroad Karugaba  
**Project:** MediAssist — Clinical Decision Support System  
**University:** University of Dar es Salaam  

---

## Role Summary

Role 2 is the bridge between:
- **Role 1** (Athuman) — ChromaDB vector database of embedded STG chunks
- **Role 3** (Peter) — LLM integration and AI reasoning engine

Your pipeline: `symptom query → encode → retrieve → expand → re-rank → pack context → build prompt → LLM`

---

## Directory Structure

```
role2/
├── retrieval/
│   ├── encoder.py          # Query encoding with sentence-transformers
│   ├── searcher.py         # ChromaDB querying and top-k retrieval
│   └── pipeline.py         # Full retrieval pipeline (encode → search → rerank)
│
├── expansion/
│   ├── synonyms.py         # Medical synonym & abbreviation dictionary
│   ├── multi_query.py      # LLM-based multi-query generation
│   └── hybrid.py           # Hybrid dense+sparse (BM25) search
│
├── reranking/
│   └── reranker.py         # Cross-encoder re-ranking of top-k candidates
│
├── prompts/
│   ├── builder.py          # Prompt assembly (system + context + query)
│   ├── templates.py        # All prompt templates (role, few-shot, CoT)
│   ├── token_counter.py    # Token counting and context window management
│   └── versions/           # Versioned prompt files for ablation study
│       ├── prompt_v1.txt
│       ├── prompt_v2.txt
│       ├── prompt_v3.txt
│       └── prompt_v4.txt
│
├── evaluation/
│   ├── metrics.py          # Precision@k, Recall@k, MRR, NDCG
│   ├── golden_dataset.py   # Load and validate the golden test set
│   ├── ablation.py         # Ablation study runner (4+ prompt variants)
│   └── ragas_eval.py       # RAGAS faithfulness & relevance evaluation
│
├── utils/
│   ├── config.py           # Env vars and shared configuration
│   └── logger.py           # Structured logging for the pipeline
│
├── data/
│   └── golden_test_set/
│       └── queries.json    # 15 clinical queries with labelled correct chunks
│
├── tests/
│   ├── test_encoder.py     # Unit tests for query encoding
│   ├── test_retrieval.py   # Unit tests for ChromaDB retrieval
│   ├── test_expansion.py   # Unit tests for query expansion
│   ├── test_prompts.py     # Unit tests for prompt building
│   └── test_pipeline.py    # End-to-end integration test
│
├── benchmarks/
│   ├── benchmark_topk.py   # k-tuning experiment (k=1,2,3,5,7,10)
│   └── benchmark_rerank.py # Before/after re-ranking comparison
│
├── requirements/
│   └── role2.txt             # Role 2 dependency list
└── README.md
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\Activate.ps1    # Windows PowerShell

pip install -r requirements/role2.txt
```

Copy `.env.example` from the project root and set:
- `CHROMA_PATH` — path to Role 1's ChromaDB directory
- `EMBEDDING_MODEL` — must match Role 1's model (default: `all-MiniLM-L6-v2`)
- `LLM_PROVIDER` — `gpt` or `llama`
- `OPENAI_API_KEY` — only needed for `gpt` provider

---

## Running Tests

```bash
python -m tests.test_encoder
python -m tests.test_retrieval
python -m tests.test_expansion
python -m tests.test_prompts
python -m tests.test_pipeline
```

## Running Benchmarks

```bash
python -m benchmarks.benchmark_topk
python -m benchmarks.benchmark_rerank
```