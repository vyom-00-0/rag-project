"""
Central configuration for the RAG backend.

Why this pattern: every setting comes from environment variables with a
sensible default, so the same code runs locally (with a .env file) and in
production (Render/Railway env vars) without any code changes.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM (Groq) ---
# Groq hosts open-weight models (Llama 3.3 70B, etc.) and serves them for
# free with very low latency. This is what lets us say "open-source model"
# AND "live deployed app" without needing our own GPU server.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# --- Embeddings ---
# Runs locally on CPU, free, no API call needed. bge-small is a strong
# open-source retrieval embedding model for its size (~130MB).
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIM = 384  # bge-small output dimension

# --- Reranker ---
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")

# --- Vector DB (Qdrant) ---
# QDRANT_URL/QDRANT_API_KEY point to a free Qdrant Cloud cluster in prod.
# If left empty, we fall back to an in-memory/local Qdrant instance so the
# project still runs with zero setup during development.
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "company_knowledge")

# --- Chunking ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))       # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))  # overlap between chunks

# --- Retrieval ---
TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", "15"))  # candidates before rerank
TOP_K_FINAL = int(os.getenv("TOP_K_FINAL", "5"))          # chunks sent to the LLM
