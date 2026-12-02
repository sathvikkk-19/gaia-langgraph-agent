# LangGraph Multi-Agent Task Solver & Evaluation Harness (Mini-GAIA)

A **$0-cost, localhost-deployed** multi-agent AI system built with **LangGraph**, **LangChain**, **Google Gemini**, **Hugging Face (`sentence-transformers` + FAISS)**, and **SQLite checkpointing**, paired with an automated GAIA-style exact-match evaluation harness.

## Architecture

```mermaid
flowchart LR
    U[User / Eval Harness] --> P[Planner Node<br/>Pydantic Structured Plan]
    P --> E[Executor Node<br/>Gemini Tool-Calling Agent]
    E -->|tool_calls| T[ToolNode]
    T -->|web_search / fetch_webpage / wikipedia<br/>semantic_doc_search / python_sandbox / inspect_local_file| E
    E -->|final draft| V[Verifier Node<br/>GAIA Exact-Answer Extractor]
    V --> O[Final Answer + Trace]
    E -.->|State Persistence| DB[(SQLite Checkpointer)]
```

## Key Features
- **Stateful LangGraph Orchestration:** `Planner -> Executor <-> Tools -> Verifier` loop with `SqliteSaver` thread persistence (`data/agent_checkpoints.sqlite`).
- **Local Hugging Face RAG:** Indexes PDF, Markdown, TXT, and CSV files locally using `BAAI/bge-small-en-v1.5` (`langchain-huggingface`) + **FAISS**.
- **Multi-Tool Execution:**
  - `web_search` (DuckDuckGo, free / no key)
  - `fetch_webpage` & `wikipedia_lookup`
  - `python_sandbox` (isolated subprocess with AST auto-print and 8s timeout)
  - `inspect_local_file` (CSV/Excel via Pandas, PDF via `pypdf`, plus Gemini multimodal inspection for images/audio/scanned PDFs)
  - `semantic_doc_search` (FAISS + Hugging Face embeddings)
- **Modern FastAPI + SSE Web UI (`server.py`):** Streams real-time LangGraph node transitions (`Planner → Executor ↔ Tools → Verifier`) over Server-Sent Events to a custom HTML/CSS/JS dashboard on `http://127.0.0.1:7860`, complete with a live pipeline visualizer, file dropzone, RAG modal, and light/dark mode. *(Gradio fallback UI also included in `app.py`.)*
- **Automated Benchmark Runner (`eval.py`):** Evaluates the agent on `benchmarks/sample_tasks.json` or live public GAIA Level 1 questions and records strict/normalized accuracy, tool calls, and latency.

## Setup (Localhost, $0)

1. **Create & activate virtual environment**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure your free Gemini API key**
   ```bash
   copy .env.example .env
   ```
   Add your key from [Google AI Studio](https://aistudio.google.com/apikey) to `.env`:
   ```env
   GOOGLE_API_KEY=your_key_here
   ```

3. **Run offline unit tests**
   ```bash
   pytest -v
   ```

4. **Launch the localhost FastAPI web UI**
   ```bash
   python server.py
   ```
   Open `http://127.0.0.1:7860` in your browser. *(Or run `python app.py` for the Gradio UI.)*
   - Includes `/privacy` (Privacy Policy), `/terms` (Terms & Conditions), `/favicon.ico`, and optional `CUSTOM_DOMAIN` host configuration in `.env`.

5. **Run the automated evaluation harness**
   ```bash
   # Local curated 5-task suite:
   python eval.py --source local

   # Live public GAIA Level 1 validation subset (e.g., first 5 tasks):
   python eval.py --source gaia --limit 5
   ```
