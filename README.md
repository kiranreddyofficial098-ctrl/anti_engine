# AntiEngine — Multi-Agent Orchestration Engine

A dynamic multi-agent orchestration engine built with **LangGraph**, **LangChain**, **FastAPI**, and **MongoDB**. It simulates **NovaGrid Retail India Pvt. Ltd.** sales (INR ₹), inventory, warehouse, and supplier data and orchestrates a team of specialized agents with shared state, conditional parallel routing, plan validation with retry loop, live Server-Sent Events (SSE) streaming, and persistent workflow memory in MongoDB.

## Architecture

```
User Request
   │
   ▼
Planning Agent ◄───────────┐
   │                       │ (retry loop if validation fails)
   ▼                       │
Plan Validator (6 gates) ──┘
   │
   ├──► Sales Research Agent (MongoDB LangChain tools)     ─┐ (parallel fan-out,
   └──► Inventory Research Agent (MongoDB LangChain tools) ─┘  conditional skip)
                │
                ▼
         Analysis Agent (Pandas KPIs, DOS, ROP, turnover, ABC, anomalies)
                │
                ▼
         Decision Agent (Prioritized recommendations, USD impact, owners)
                │
                ▼
         Response Agent (Executive summary, charts, cited evidence, follow-ups)
```

Every node reads/writes a shared `OrchestrationState` persisted step-by-step via a custom `MongoDBCheckpointSaver(BaseCheckpointSaver)` into:
- `langgraph_checkpoints` & `langgraph_writes` (LangGraph state snapshots)
- `workflows` (run metadata, plan, validation, final state snapshot)
- `workflow_events` (granular live event log for replay)
- `conversation_memory` (multi-turn thread recall)

## Quick Start

1. **Ensure dependencies are installed** (already installed in this environment):
   ```powershell
   pip install -r requirements.txt
   ```

2. **(Optional) Configure `.env`**:
   Copy `.env.example` to `.env`.
   - Start local MongoDB (`mongodb://localhost:27017`) for full disk persistence. If MongoDB isn't running, the engine gracefully falls back to in-memory `mongomock` (and displays a clear status pill in the UI).
   - Set `GEMINI_API_KEY` (Google Gemini) or `XAI_API_KEY` (xAI Grok) in `.env` and optionally choose `LLM_PROVIDER=gemini` or `LLM_PROVIDER=grok` (`auto` tries Gemini first, then Grok). Without a key, it automatically runs in `local-analytical` mode using the exact same LangGraph DAG, real MongoDB LangChain `@tool` calls, and real pandas calculations.

3. **Run the server**:
   ```powershell
   uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
   ```
   Open **http://127.0.0.1:8000** in your browser.

4. **Run tests**:
   ```powershell
   pytest -v
   ```

## Frontend Views
- **Orchestrator**: Prompt bar + presets, interactive live SVG LangGraph DAG (with traveling edge pulses, tool counts, skipped branches, node state inspector), Executive Response & Evidence (KPIs, Decision cards, 4 SVG charts, raw MongoDB citations), Plan & Validation Audit, SKU Analytics Table, Shared State JSON Viewer, MongoDB Checkpoints tab, and Live Event Trace sidebar.
- **Workflow Memory**: Persistent MongoDB history of all workflow runs — inspect, replay, continue any thread with prior memory, or delete.
- **Company Data**: Live MongoDB explorer for `inventory`, `sales_transactions`, `suppliers`, and `warehouses` with search, pagination, and one-click re-seed.
