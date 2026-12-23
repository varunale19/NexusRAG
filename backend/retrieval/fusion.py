"""Reciprocal Rank Fusion (RRF) — NEVER adds raw BM25 and cosine scores directly."""

from __future__ import annotations

from typing import Any

from backend.config import settings


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[dict[str, Any]]],
    *,
    rrf_k: int | None = None,
    top_n: int | None = None,
    intent: str = "general",
) -> list[dict[str, Any]]:
    """Fuse multiple ranked hit lists strictly by rank position using RRF.

    Formula: RRF(d) = sum_i( weight_i / (k + rank_i) )
    """
    if not ranked_lists:
        return []

    k = rrf_k if rrf_k is not None else settings.RRF_K
    limit = top_n if top_n is not None else settings.RRF_TOP_N

    # Light modality-intent weights applied to rank reciprocals (never raw scores)
    def _weight_for(list_name: str) -> float:
        col = list_name.split(":", 1)[0]
        if intent == "table" and col == settings.TABLE_COLLECTION:
            return 1.25
        if intent == "visual" and col == settings.IMAGE_COLLECTION:
            return 1.25
        if intent == "multimodal_table_visual" and col in {settings.TABLE_COLLECTION, settings.IMAGE_COLLECTION}:
            return 1.2
        return 1.0

    fused_scores: dict[str, float] = {}
    records: dict[str, dict[str, Any]] = {}
    sources: dict[str, set[str]] = {}

    for list_name, hits in ranked_lists.items():
        w = _weight_for(list_name)
        for rank, hit in enumerate(hits, start=1):
            cid = hit["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (w / (k + rank))
            sources.setdefault(cid, set()).add(list_name)
            if cid not in records:
                rec = dict(hit)
                rec["expansion_source"] = "direct"
                records[cid] = rec
            else:
                # Keep richer metadata/ranks
                if "dense_rank" in hit:
                    records[cid]["dense_rank"] = hit["dense_rank"]
                    records[cid]["cosine_similarity"] = hit.get("cosine_similarity")
                if "bm25_rank" in hit:
                    records[cid]["bm25_rank"] = hit["bm25_rank"]
                    records[cid]["bm25_score"] = hit.get("bm25_score")

    merged: list[dict[str, Any]] = []
    for cid, score in fused_scores.items():
        item = records[cid]
        item["rrf_score"] = float(score)
        item["matched_lists"] = sorted(sources[cid])
        merged.append(item)

    merged.sort(key=lambda x: x["rrf_score"], reverse=True)
    return merged[:limit]
