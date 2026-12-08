# AtlasFlow — Multi-Agent AI Travel Planner

[![Live Demo](https://img.shields.io/badge/Live%20Demo-atlasflow--ai.streamlit.app-FF4B4B?logo=streamlit&logoColor=white)](https://atlasflow-ai.streamlit.app/)
[![CI](https://github.com/grvv-vv/atlasflow/actions/workflows/ci.yml/badge.svg)](https://github.com/grvv-vv/atlasflow/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-green)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED)

**AtlasFlow** is a production-style, multi-agent AI travel planning system built with **LangGraph**, **Pydantic v2**, **FastAPI**, and **Streamlit**. Instead of relying on single-pass LLM guesses, specialized agents fetch live weather, live currency exchange rates, and real destination info **in parallel**, draft a strict JSON itinerary, and validate total spend plus structural feasibility (day-count, currency, anti-zero-cost) using **deterministic Python arithmetic** inside a **cyclic self-correction loop**.

---

## System Architecture

```mermaid
flowchart TD
    A["TripRequest (Pydantic v2)"] --> B["Research Agent"]
    B -->|"Open-Meteo Weather + Frankfurter FX + Web Search"| C["Itinerary Planner Agent"]
    C -->|"Structured ItineraryPlan JSON"| D["Budget Critic Agent (Python Math)"]
    D -->|"Over budget & revisions <= max_revisions"| C
    D -->|"Approved or max_revisions reached"| E["Final Verified Plan + Budget Report + Trace"]
```

### Key Engineering Highlights
- **Cyclic LangGraph `StateGraph`:** Conditional routing (`budget_critic` → `planner`) automatically revises over-budget plans with itemized cost-reduction feedback, bounded by `MAX_REVISIONS` to prevent infinite loops.
- **Deterministic Budget Auditing:** All category totals (`stay`, `food`, `transport`, `activity`) and budget constraints are computed in pure Python (`audit_budget`)—eliminating LLM arithmetic hallucinations.
- **Zero-Cost Real Tools:** Integrates **Open-Meteo** (live geocoding & multi-day forecast), **Frankfurter** (live ECB exchange rates), and **DuckDuckGo + Wikipedia REST** fallback with zero paid tool API keys.
- **Pluggable Free-Tier LLMs:** Supports **Google Gemini (`gemini-3.5-flash-lite`)** and **Groq (`llama-3.3-70b-versatile`)** via `.env` config.
- **REST + SSE Streaming API & Interactive UI:** FastAPI backend (`/health`, `/plan`, `/plan/stream`) paired with a Streamlit dashboard displaying live agent traces, category charts, and Markdown/JSON export.
- **Deterministic CI Testing & Eval Harness:** Mocked-LLM unit tests run in CI without API keys; `evals/run_eval.py` benchmarks schema validity, single-pass vs. post-critic budget compliance, and p50 latency across 12 multi-constraint test trips.

---

## Quickstart (Local)

```bash
git clone https://github.com/grvv-vv/atlasflow.git
cd atlasflow

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
```

### Configure Free Gemini API Key
1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Add your free key from [Google AI Studio](https://aistudio.google.com/apikey) (`GEMINI_API_KEY=...`).

### Run Backend & UI
```bash
# Terminal 1 — FastAPI backend (Swagger docs at http://localhost:8000/docs)
uvicorn api.main:app --reload

# Terminal 2 — Streamlit dashboard (http://localhost:8501)
streamlit run ui/app.py
```

### Run With Docker Compose
```bash
docker compose up --build
```

---

## Example API Request

```bash
curl -X POST http://localhost:8000/plan \
  -H "Content-Type: application/json" \
  -d '{
    "origin": "Lucknow",
    "destination": "Manali",
    "days": 4,
    "travelers": 2,
    "budget": 18000,
    "currency": "INR",
    "interests": ["nature", "cafes", "adventure"]
  }'
```

---

## Testing & Evaluation

```bash
# Lint + unit & mocked-LLM LangGraph tests (no API key needed)
ruff check src api evals tests
pytest -v

# Dry-run evaluation harness (offline verification)
python evals/run_eval.py --mode mock

# Live Gemini benchmark across all 12 multi-constraint test cases
python evals/run_eval.py --mode live
```

Results are written automatically to `evals/results.md` and `evals/results.json`.

### Live Benchmark Results (`gemini-3.5-flash-lite`, 12 Domestic & International Trips)

| Metric | Measured Result |
| :--- | :--- |
| Benchmark Dataset | 12 multi-constraint trips (INR, USD, EUR) |
| Pydantic v2 Schema Pass Rate | **100.0% (12/12)** |
| Strict Budget Compliance (Audited in Python) | **100.0% (12/12)** |
| Median (p50) End-to-End Latency (Live Tools + LLM) | **12.6 s** |

Full per-trip logs are tracked in [`evals/results.md`](evals/results.md).

---

## Project Structure

```text
atlasflow/
├── src/travelbrain/
│   ├── config.py                  # Env loader + Gemini/Groq provider factory
│   ├── schemas.py                 # Strict Pydantic v2 contracts
│   ├── state.py                   # Typed LangGraph TravelState
│   ├── graph.py                   # Compiled StateGraph + budget-revision router
│   ├── tools/                     # Open-Meteo weather, Frankfurter FX, web search
│   └── agents/                    # Researcher, structured Planner, deterministic Budget Critic
├── api/main.py                    # FastAPI REST + SSE streaming service
├── ui/app.py                      # Streamlit interactive UI + Offline Demo mode
├── evals/                         # 12-case benchmark dataset + evaluation runner
├── tests/                         # Schema, tool, FastAPI, and mocked-LLM graph tests
├── .github/workflows/ci.yml       # Automated Ruff + Pytest CI pipeline
├── Dockerfile & docker-compose.yml
└── pyproject.toml
```

---

## Author
**Gaurav Chaudhary** — B.Tech CSE (AI & ML), UPES  
GitHub: [github.com/grvv-vv](https://github.com/grvv-vv) | Email: `grvv.off@gmail.com`
