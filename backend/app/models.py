"""Request/response schemas for the API. Keeping these separate from
business logic makes the FastAPI routes self-documenting (auto Swagger docs)."""
from pydantic import BaseModel
from typing import List, Optional


class Citation(BaseModel):
    chunk_id: str
    source_document: str
    page: Optional[int] = None
    text_snippet: str
    relevance_score: float


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    query: str


class IngestResponse(BaseModel):
    filename: str
    chunks_created: int
    status: str


class HealthResponse(BaseModel):
    status: str
    vector_db_connected: bool
    documents_indexed: int
