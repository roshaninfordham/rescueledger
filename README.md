# RescueLedger - Track 01 Data Rescue

Hackathon product for **Track 01 - Data Rescue**. RescueLedger helps a non-technical compliance officer find, rank, fix, flag, and explain corrupted manufacturing CSV data before a regulatory audit.

The core rescue workflow is deterministic and runs without model keys. Cognee is integrated as the memory control plane for the agent context packet once `LLM_API_KEY` is configured.

## Product Flow

1. **Define**: `PRODUCT_BRIEF.md` states the user, one-sentence product, success, and exclusions.
2. **Find It**: Agent 1 reads the warehouse CSV and customer master, then finds duplicates, orphan references, malformed part IDs, impossible quantities, date contradictions, peer-median weight anomalies, and systemic schema risks.
3. **Rank It**: Agent 2 sorts findings by severity, confidence, row impact, and shipped/completed audit exposure.
4. **Act On It**: Agent 3 auto-fixes only defensible cases, quarantines duplicate rows, flags systemic risks, and escalates unsafe records.
5. **Explain It**: Agent 4 writes a sign-off narrative and exports an audit packet.
6. **Show It**: Streamlit presents the workflow as a compliance console, not a developer chat.

## Agent Layer

The Streamlit **Agent Run** tab shows the orchestration trace one agent at a time:

- **Scopewright** defines the mission scope.
- **Atlas Finder** profiles tables and calls the deterministic scanner.
- **Risk Marshal** reviews worst-first prioritization with the deep reasoning model when configured.
- **Remedy Pilot** validates that repairs are defensible and unsafe changes are escalated.
- **Audit Scribe** reviews the sign-off narrative with the writing model.
- **Safety Gate** checks report boundaries and residual-risk language.

Each agent records tool calls, elapsed time, model route, confidence, reasoning summary, and action summary. The app does not expose hidden chain-of-thought; it shows concise audit reasoning that a compliance officer can read.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run InsightFlow.py
```

Open the local URL Streamlit prints, usually `http://localhost:8501`.

## Model and Cognee Setup

Create a `.env` file when you are ready to use NVIDIA agent reasoning and Cognee memory:

```bash
LLM_API_KEY=your-nvidia-49b-key
LLM_PROVIDER=custom
LLM_MODEL=hosted_vllm/nvidia/llama-3.3-nemotron-super-49b-v1.5
LLM_ENDPOINT=https://integrate.api.nvidia.com/v1
LLM_MAX_COMPLETION_TOKENS=2048
COGNEE_SKIP_CONNECTION_TEST=true
COGNEE_RUN_COGNIFY=false
MOCK_EMBEDDING=true
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=openai/text-embedding-3-small
EMBEDDING_DIMENSIONS=1536

NVIDIA_API_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_NEMOTRON_3_SUPER_API_KEY=your-nvidia-key
NVIDIA_NEMOTRON_3_SUPER_MODEL=nvidia/nemotron-3-super-120b-a12b
NVIDIA_NEMOTRON_49B_API_KEY=your-nvidia-key
NVIDIA_NEMOTRON_49B_MODEL=nvidia/llama-3.3-nemotron-super-49b-v1.5
NVIDIA_NEMOTRON_NANO_API_KEY=your-nvidia-key
NVIDIA_NEMOTRON_NANO_MODEL=nvidia/llama-3.1-nemotron-nano-8b-v1
NVIDIA_NEMOTRON_SAFETY_API_KEY=your-nvidia-key
NVIDIA_NEMOTRON_SAFETY_MODEL=nvidia/llama-3.1-nemotron-safety-guard-8b-v3
NVIDIA_REASONING_BUDGET=1024
NVIDIA_LLM_TIMEOUT_SECONDS=18
```

The deterministic audit pipeline does not require these keys. NVIDIA models add bounded agent reasoning summaries, ranking critique, remediation review, report review, and safety review. The Cognee tab uses `LLM_API_KEY` plus `LLM_ENDPOINT` to ingest the product brief, ranked findings, action log, and officer narrative into the `harven_data_rescue_audit` dataset. If `LLM_API_KEY` is absent but `NVIDIA_NEMOTRON_49B_API_KEY` is present, the app configures Cognee from the NVIDIA 49B route automatically.

Cognee otherwise defaults to a live embedding provider and can time out before ingestion. The demo configuration sets `COGNEE_SKIP_CONNECTION_TEST=true` and `MOCK_EMBEDDING=true` so the memory build does not block on an external embedding endpoint. `COGNEE_RUN_COGNIFY=false` stores the audit packet in Cognee without running full graph extraction, which can be slow with the NVIDIA structured-output route. Set it to `true` only when you want to run Cognee graph extraction and enable Cognee search. `LLM_MAX_COMPLETION_TOKENS=2048` keeps Cognee's structured summarizer bounded. For production, replace the embedding fallback values with a real embedding service by setting `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_ENDPOINT`, `EMBEDDING_API_KEY`, and `EMBEDDING_DIMENSIONS`.

## Included Data

- `data/track01_data_rescue.csv`
- `data/track01_customers.csv`
- `data/README_track01.md`

## Downloads From The App

- Clean CSV with duplicate rows excluded and defensible field fixes applied.
- Action log CSV with rule-backed reasons for every action.
- Ranked findings JSON.
- Sign-off report in HTML or Markdown.

## Verification

```bash
python -m compileall InsightFlow.py data_rescue
python -m pytest
```
