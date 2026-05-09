# MediAssist

An AI-powered Clinical Decision Support System (CDSS) for Tanzanian
healthcare facilities. Final-year capstone project at the University
of Dar es Salaam.

## Project overview

MediAssist receives patient symptoms, retrieves relevant **Tanzania
Standard Treatment Guidelines (STG)** via a local RAG pipeline, and
produces a ranked differential diagnosis as structured JSON. The system
is **offline-first** — patient data never leaves the device — using a
local LLM (Llama 3 8B via Ollama) as the production model and OpenAI
GPT-3.5 as a development model.

## Team

| Role | Owner                       | Reg. Number   | Component                                                |
|------|-----------------------------|---------------|----------------------------------------------------------|
| 1    | Athuman Rajab Athuman       | 2023-04-00565 | Knowledge Engineering & Vector Database Architect        |
| 2    | Willard Willbroad Karugaba  | 2023-04-04012 | Retrieval Engine & Prompt Engineering Specialist         |
| 3    | Peter Sadick Ulomi          | 2023-04-13538 | LLM Integration & AI Reasoning Engineer                  |
| 4    | Benson Godfrey Lyezia       | 2023-04-05800 | Backend API & System Integration Architect               |
| 5    | Jesca John Kessy            | 2023-04-0432  | Frontend Engineer & Dual-Mode Interface Developer        |

Project supervisor: **Dr. Masoud H. Mahundi**, University of Dar es Salaam.

## Repository structure

```
mediassist/
├── shared/         Pydantic schemas (used by Role 3 and Role 4)
├── role3/          LLM integration & AI reasoning (Peter)
│   ├── providers/  GPT and Llama provider implementations
│   └── validation/ Gatekeeper, Auditor, Strategist nodes
├── tests/          Test suites
├── benchmarks/     Hardware and model-comparison benchmarks
│
├── role1/          (To be added by Athuman — knowledge & vector DB)
├── role2/          (To be added by Willard — retrieval & prompt engineering)
├── role4/          (To be added by Benson  — backend API)
└── role5/          (To be added by Jesca   — frontend)
```

## Quickstart (Windows / PowerShell)

```powershell
# Clone the repo (replace <username> with the GitHub owner once created)
git clone https://github.com/<username>/mediassist.git
cd mediassist

# Create and activate the virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Copy the environment template and fill in your real credentials
Copy-Item .env.example .env
```

Then open `.env` in your editor and set:

- `LLM_PROVIDER` — `gpt` for development or `llama` for local Ollama.
- `OPENAI_API_KEY` — your OpenAI key (only needed if `LLM_PROVIDER=gpt`).
- `OLLAMA_MODEL` — which local Ollama model to use (defaults to `llama3`).

## Running the verification tests

```powershell
python verify_setup.py                  # confirm dependencies installed
python -m tests.test_schemas            # Pydantic schema validation
python -m tests.test_parser             # parser + 5 LLM failure modes
python -m tests.test_calibration        # probability calibration
python -m tests.test_providers          # round-trip an LLM call
python -m tests.test_pipeline           # end-to-end pipeline (slow)
```

## Running the benchmarks

```powershell
# Hardware benchmark — measures latency/throughput at the chosen model
python -m benchmarks.benchmark_hardware

# Provider comparison — runs 20 clinical cases through each available provider
$env:BENCHMARK_LIMIT="5"
python -m benchmarks.benchmark_comparison
Remove-Item Env:BENCHMARK_LIMIT
```

## Contributing

Team members work on **feature branches** and submit **Pull Requests** for
review. The `main` branch is protected — direct pushes are blocked, and
merges require approval from the team lead.

Branch naming convention: `<role>/<short-description>`, e.g.
`role3/streaming-support`, `role4/diagnose-endpoint`,
`role2/chunking-strategy`.

## License

Academic capstone project — not currently licensed for commercial use.
