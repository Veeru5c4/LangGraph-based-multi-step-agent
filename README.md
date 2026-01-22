# Multi-Step Support Agent (LangGraph)

This repo contains a minimal example of a **LangGraph-based multi-step support agent** with:

- **Frontend**: Streamlit app (`streamlit_app.py`)
- **Backend**: FastAPI app (`backend.py`) using **LangGraph**
- **Logic**:
  - Accepts a support ticket as input
  - Classifies it as **Billing / Technical / Other** (via LLM)
  - **Billing** → calls a **Billing API tool** that hits your real billing service
  - **Technical** → calls a **RAG retriever** and then the LLM
  - **Other** → answered directly by the LLM
  - Returns both:
    - A **final user-facing response** (`final_answer`)
    - A **structured JSON summary** (`summary_json`)

## Setup

1. **Install dependencies** (ideally in a virtualenv):

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure LLM credentials**.

   This example uses `langchain-openai` and expects an OpenAI-compatible API key. For OpenAI:

   ```bash
   export OPENAI_API_KEY="YOUR_KEY_HERE"
   ```

   Or configure another provider and adjust `backend.py` accordingly.

## Running the Backend (FastAPI)

```bash
uvicorn backend:app --host localhost --port 8000 --reload
```

Health check:

```bash
curl http://localhost:8000/health
```

## Running the Frontend (Streamlit)

In another terminal:

```bash
streamlit run streamlit_app.py

```
## Running the frontend and backend project

python run_all.py 

Then open the URL that Streamlit prints (usually `http://localhost:8501`).

## Flow Overview

1. **User submits ticket** from Streamlit → POST `/support` on FastAPI.
2. **LangGraph workflow** (in `backend.py`):
   - Node `classify_ticket`: LLM classifies ticket into `billing` / `technical` / `other` and extracts an `intent`.
   - Conditional edge routes to:
     - `handle_billing`: calls stub `billing_api`, then LLM explains resolution.
     - `handle_technical`: calls stub `kb_retriever` (RAG-style), then LLM answers using the docs.
     - `handle_other`: simple LLM answer.
   - `summarize_ticket`: builds a structured `summary_json` including category, tent, tool calls, and KB doc IDs.
3. Response sent back to Streamlit and rendered.

## Notes

- The **Billing API** is implemented in `billing_api` inside `backend.py` and is ready to call a real HTTP billing service.
  - Configure:
    - **`BILLING_API_BASE_URL`** – e.g. `https://billing.your-company.com`
    - **`BILLING_API_KEY`** – bearer token or API key for the billing service
  - Adjust the URL path (`/tickets`), request payload, and response field mapping to match your actual API.
- The **RAG retriever** uses `kb_docs.json` (or a default KB) with OpenAI-style embeddings; replace this with your production vector store when ready.
- The graph definition lives entirely in `backend.py` for simplicity, but you can refactor into modules.

## Next Steps / Extensions

- Add authentication to the FastAPI backend.
- Persist `summary_json` to a database for analytics.
- Use a real vector store and ingestion pipeline for documentation.
- Add streaming responses from the LLM to Streamlit using server-sent events or websockets.
# LangGraph-based-multi-step-agent
