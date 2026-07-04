"""
FastAPI backend for the internal-knowledge RAG assistant.

Three endpoints:
- POST /ingest   -> upload a document, it gets chunked, embedded, indexed
- POST /query    -> ask a question, get an answer with citations
- GET  /health   -> liveness + how many chunks are indexed (useful for demos)

CORS is open here for portfolio-project simplicity; in a real company
deployment you'd restrict allow_origins to your actual frontend domain.
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.models import QueryRequest, QueryResponse, IngestResponse, HealthResponse
from app.chunking import chunk_document
from app.vectorstore import upsert_chunks, hybrid_search, count_indexed, ensure_collection
from app.generation import generate_answer
from app.config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_FINAL

app = FastAPI(title="Internal Knowledge RAG Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    try:
        ensure_collection()
        indexed = count_indexed()
        return HealthResponse(status="ok", vector_db_connected=True, documents_indexed=indexed)
    except Exception:
        return HealthResponse(status="degraded", vector_db_connected=False, documents_indexed=0)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    file_bytes = await file.read()
    try:
        chunks = chunk_document(file.filename, file_bytes, CHUNK_SIZE, CHUNK_OVERLAP)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text found in this file.")

    n = upsert_chunks(chunks)
    return IngestResponse(filename=file.filename, chunks_created=n, status="indexed")


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    top_k = req.top_k or TOP_K_FINAL
    chunks = hybrid_search(req.question, top_k_final=top_k)
    answer, citations = generate_answer(req.question, chunks)
    return QueryResponse(answer=answer, citations=citations, query=req.question)
