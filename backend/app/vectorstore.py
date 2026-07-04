"""
Vector storage and hybrid retrieval.

Why hybrid (BM25 + vector) instead of vector-only: vector search is great at
"meaning" matches but weak on exact keywords - product codes, names, acronyms,
numbers. BM25 (classic keyword search) catches exactly those. Combining both
and reranking the merged set is what production RAG systems actually do;
vector-only search is the thing that makes toy RAG projects fail on real
company documents (SKUs, policy numbers, employee names, etc).

Why a reranker on top: the initial retrieval (both BM25 and vector) is
optimized for speed over large collections, so it over-fetches (top 15) and
casts a wide net. The cross-encoder reranker then reads each candidate
alongside the actual query and scores relevance far more accurately than
either retriever alone - it's slower, so we only run it on the 15 finalists,
not the whole collection.
"""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi
from functools import lru_cache
from typing import List, Dict
import uuid
import os

from app.config import (
    QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION, EMBEDDING_DIM,
    RERANKER_MODEL, TOP_K_RETRIEVE, TOP_K_FINAL,
)
from app.embeddings import embed_texts, embed_query
from app.chunking import Chunk


def get_client() -> QdrantClient:
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    local_db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "qdrant_local_data")
    return QdrantClient(path=local_db_path)


def ensure_collection():
    client = get_client()
    collections = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION not in collections:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    return client


def upsert_chunks(chunks: List[Chunk]) -> int:
    client = ensure_collection()
    vectors = embed_texts([c.text for c in chunks])
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vectors[i],
            payload={
                "text": c.text,
                "source_document": c.source_document,
                "page": c.page,
                "chunk_index": c.chunk_index,
            },
        )
        for i, c in enumerate(chunks)
    ]
    client.upsert(collection_name=QDRANT_COLLECTION, points=points)
    return len(points)


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL)


def _fetch_all_payloads(client: QdrantClient) -> List[Dict]:
    results, _ = client.scroll(collection_name=QDRANT_COLLECTION, limit=10000, with_payload=True, with_vectors=False)
    return [{"id": r.id, **r.payload} for r in results]


def hybrid_search(query: str, top_k_final: int = TOP_K_FINAL) -> List[Dict]:
    client = ensure_collection()

    query_vector = embed_query(query)
    vector_hits = client.search(collection_name=QDRANT_COLLECTION, query_vector=query_vector, limit=TOP_K_RETRIEVE)
    vector_results = {h.id: {"text": h.payload["text"], "source_document": h.payload["source_document"],
                              "page": h.payload.get("page"), "score": h.score} for h in vector_hits}

    all_payloads = _fetch_all_payloads(client)
    if all_payloads:
        tokenized_corpus = [p["text"].lower().split() for p in all_payloads]
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = bm25.get_scores(query.lower().split())
        ranked_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:TOP_K_RETRIEVE]
        for i in ranked_idx:
            p = all_payloads[i]
            if p["id"] not in vector_results:
                vector_results[p["id"]] = {"text": p["text"], "source_document": p["source_document"],
                                            "page": p.get("page"), "score": 0.0}

    candidates = list(vector_results.values())
    if not candidates:
        return []

    reranker = get_reranker()
    pairs = [[query, c["text"]] for c in candidates]
    rerank_scores = reranker.predict(pairs)
    for c, score in zip(candidates, rerank_scores):
        c["rerank_score"] = float(score)

    candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
    return candidates[:top_k_final]


def count_indexed() -> int:
    client = ensure_collection()
    return client.count(collection_name=QDRANT_COLLECTION).count
