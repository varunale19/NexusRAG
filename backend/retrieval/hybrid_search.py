"""Hybrid search: ChromaDB dense cosine search + persisted BM25 keyword search."""

from __future__ import annotations

from typing import Any

from backend.config import settings
from backend.embeddings.embedding_manager import embedding_manager
from backend.storage.chroma_store import chroma_bm25_store


def hybrid_search_collections(
    query: str,
    collections: list[str],
    *,
    selected_doc_ids: list[str] | None = None,
    dense_top_k: int | None = None,
    bm25_top_k: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run dense + BM25 search per active collection with doc_id filtering.

    Returns dict of list_key -> ranked list of hit dicts.
    (Does NOT combine raw scores — passes separate ranked lists to RRF fusion.)
    """
    if not collections or not query.strip():
        return {}

    d_k = dense_top_k or settings.DENSE_TOP_K
    b_k = bm25_top_k or settings.BM25_TOP_K

    query_vec = embedding_manager.embed_query(query)
    ranked_lists: dict[str, list[dict[str, Any]]] = {}

    for col_name in collections:
        dense_hits = chroma_bm25_store.query_dense(
            col_name,
            query_embedding=query_vec,
            top_k=d_k,
            selected_doc_ids=selected_doc_ids,
        )
        bm25_hits = chroma_bm25_store.query_bm25(
            col_name,
            query=query,
            top_k=b_k,
            selected_doc_ids=selected_doc_ids,
        )
        if dense_hits:
            ranked_lists[f"{col_name}:dense"] = dense_hits
        if bm25_hits:
            ranked_lists[f"{col_name}:bm25"] = bm25_hits

    return ranked_lists
