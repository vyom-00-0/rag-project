# Internal Knowledge Assistant (RAG)

An AI assistant that answers questions from your own documents — with every claim
traced back to the exact source chunk it came from. Built with a hybrid retrieval
pipeline (vector + keyword search), a cross-encoder reranker, and evaluated with
RAGAS instead of eyeballed.

**Stack:** FastAPI · Qdrant · sentence-transformers (bge-small) · Groq (Llama 3.3 70B) · Streamlit

## Why this project, and why this stack

This mirrors what's called "enterprise search" or "internal knowledge copilot" in
industry — the same category of product as Glean, Notion AI, and most internal
support-bot tools. The design choices below are deliberate, not default:

- **Hybrid retrieval (BM25 + vector), not vector-only.** Vector search alone
  misses exact matches on things like product codes, policy numbers, or names.
  This is the single most common gap in RAG projects that only do vector search.
- **A reranker on top of retrieval.** Initial retrieval casts a wide net for
  speed; the reranker reads each candidate against the actual query for
  precision. This two-stage pattern is standard in production search systems.
- **Free, open-weight LLM via Groq**, not a hosted local model. This gets you a
  genuinely open-source model (Llama 3.3) with production-grade latency and
  zero cost, so the project stays free to run *and* deployable live — running a
  70B model on your own hardware for free isn't realistic, and this sidesteps
  that without giving up "open source."
- **RAGAS evaluation.** Most portfolio RAG projects stop at "it works when I
  tried it." This one measures faithfulness, answer relevancy, and context
  precision on a labeled test set — this is what to screenshot for your README
  or point to in an interview.

## Architecture

```
Documents -> chunk + embed -> Qdrant (vector DB)
                                    |
User query -> hybrid search (BM25 + vector) -> rerank -> Groq LLM -> answer + citations
```

## Project structure

```
backend/          FastAPI app (ingestion, retrieval, generation)
frontend/         Streamlit chat UI
evaluation/       RAGAS scoring script + test question set
```

## Setup (local)

1. **Get a free Groq API key**: https://console.groq.com

2. **Backend**
   ```bash
   cd backend
   python -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env   # then paste your GROQ_API_KEY into .env
   uvicorn app.main:app --reload
   ```
   Runs at `http://localhost:8000`. With no `QDRANT_URL` set, it uses a local
   on-disk Qdrant instance automatically — no external setup needed to start.

3. **Frontend**
   ```bash
   cd frontend
   pip install -r requirements.txt
   streamlit run streamlit_app.py
   ```
   Runs at `http://localhost:8501`. Upload a PDF/docx/txt in the sidebar, then ask questions.

## Evaluation

1. Fill in real question/answer pairs in `evaluation/eval_dataset.json`, based
   on documents you've actually indexed.
2. `pip install -r evaluation/requirements.txt`
3. `python evaluation/run_eval.py`

**Note:** RAGAS defaults to using OpenAI as the LLM judge. If you don't have an
OpenAI key, configure RAGAS's `llm=` parameter with a `langchain-groq`
wrapper instead — see [RAGAS's custom LLM docs](https://docs.ragas.io) for the
few lines needed. Either way, the resulting scores and CSV are what you want to
show off.

## Deploying live (all free tiers)

1. **Vector DB:** Create a free cluster at https://cloud.qdrant.io, copy the
   URL and API key into your backend's environment variables.
2. **Backend:** Push `backend/` to a GitHub repo, deploy on
   [Render](https://render.com) (free web service) — set `GROQ_API_KEY`,
   `QDRANT_URL`, `QDRANT_API_KEY` as environment variables there. Start
   command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
3. **Frontend:** Deploy `frontend/streamlit_app.py` on
   [Streamlit Community Cloud](https://streamlit.io/cloud) (free), set
   `BACKEND_URL` to your Render backend's public URL.
4. You now have a live link to put on your resume/LinkedIn.

## What to say about this in interviews / on your resume

> Built a production-pattern RAG system with hybrid (BM25 + vector) retrieval
> and cross-encoder reranking, achieving [X]% faithfulness and [Y]% context
> precision on a RAGAS-evaluated test set; deployed live with a FastAPI
> backend, Qdrant vector store, and open-weight LLM inference via Groq.

Fill in your actual X/Y numbers after running the evaluation — a real number
beats "high accuracy" every time in an interview.

## Next steps to push this further (optional, for an even stronger project)

- Add conversation memory (multi-turn follow-up questions)
- Add a "confidence" indicator when retrieval scores are low, instead of
  answering anyway
- Add access control / per-user document scoping (mirrors real enterprise RAG)
- Swap Streamlit for a React frontend for extra visual polish
