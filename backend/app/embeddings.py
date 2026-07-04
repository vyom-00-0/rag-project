"""
Wraps the open-source embedding model.

Why a singleton: loading a sentence-transformers model takes a few seconds
and ~130MB of memory. If we reloaded it on every request, every query would
be slow and wasteful. Loading it once at import time and reusing it is the
standard pattern for ML model serving.
"""
from sentence_transformers import SentenceTransformer
from functools import lru_cache
from app.config import EMBEDDING_MODEL
from typing import List


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(texts: List[str]) -> List[List[float]]:
    model = get_embedding_model()
    # normalize_embeddings=True -> cosine similarity becomes a plain dot
    # product, which is what Qdrant's default distance metric expects.
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return embeddings.tolist()


def embed_query(query: str) -> List[float]:
    # bge models recommend prefixing queries (not documents) with an
    # instruction — this measurably improves retrieval accuracy for bge.
    prefixed = f"Represent this question for retrieving supporting documents: {query}"
    return embed_texts([prefixed])[0]
