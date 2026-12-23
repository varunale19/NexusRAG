"""Cross-modal retrieval expansion using explicit `related_elements` links.

Expands top RRF hits by pulling their linked elements across text_collection,
table_collection, and image_collection (does NOT rely on page_number alone).
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from typing import Any

from backend.config import settings
from backend.storage.chroma_store import chroma_bm25_store
from backend.storage.sqlite_db import sqlite_db

logger = logging.getLogger(__name__)


def _parse_related_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed if x]
        except json.JSONDecodeError:
            return []
    return []


def expand_cross_modal(
    candidates: list[dict[str, Any]],
    *,
    selected_doc_ids: list[str] | None = None,
    seed_top_k: int | None = None,
    max_extra: int | None = None,
) -> list[dict[str, Any]]:
    """Expand top RRF hits via SQLite `document_elements.related_elements` links."""
    if not candidates:
        return []

    top_k = seed_top_k if seed_top_k is not None else settings.CROSS_MODAL_EXPAND_TOP_K
    extra_cap = max_extra if max_extra is not None else settings.CROSS_MODAL_MAX_EXTRA

    seen_chunk_ids = {c["chunk_id"] for c in candidates}
    seed_hits = candidates[:top_k]

    # Collect seed element_ids and any inline related_elements
    seed_el_ids = [
        str((h.get("metadata") or {}).get("element_id") or "")
        for h in seed_hits
        if (h.get("metadata") or {}).get("element_id")
    ]
    el_lookup = sqlite_db.get_elements_by_ids(seed_el_ids)

    # Map linked_element_id -> reason string + parent seed score
    linked_targets: dict[str, tuple[str, float, str]] = {}
    for hit in seed_hits:
        meta = hit.get("metadata") or {}
        src_el_id = str(meta.get("element_id") or "")
        src_col = hit.get("collection_name", "")
        src_rrf = float(hit.get("rrf_score", 0.0))

        rel_ids = set(_parse_related_list(meta.get("related_elements")))
        if src_el_id and src_el_id in el_lookup:
            rel_ids.update(el_lookup[src_el_id].get("related_elements") or [])

        for rid in rel_ids:
            if not rid or rid == src_el_id:
                continue
            prev = linked_targets.get(rid)
            if prev is None or src_rrf > prev[1]:
                linked_targets[rid] = (src_el_id, src_rrf, src_col)

    if not linked_targets:
        return candidates

    # Look up matching chunks across ALL 3 collections via chunk_manifest
    linked_chunks_meta = sqlite_db.get_chunks_by_element_ids(
        list(linked_targets.keys()),
        doc_ids=selected_doc_ids,
    )

    # Prefer cross-modal links (e.g. text -> table or table -> image) first!
    def _priority(cm: dict[str, Any]) -> tuple[int, float]:
        el_id = cm.get("element_id", "")
        _, parent_rrf, src_col = linked_targets.get(el_id, ("", 0.0, ""))
        is_cross_modal = 0 if cm.get("collection_name") != src_col else 1
        return (is_cross_modal, -parent_rrf)

    linked_chunks_meta.sort(key=_priority)

    to_fetch_by_col: dict[str, list[str]] = defaultdict(list)
    chunk_reason: dict[str, tuple[str, float]] = {}
    chosen = 0
    for cm in linked_chunks_meta:
        cid = cm["chunk_id"]
        if cid in seen_chunk_ids:
            continue
        col = cm["collection_name"]
        if col not in settings.ALL_COLLECTIONS:
            continue
        src_el_id, parent_rrf, _ = linked_targets.get(cm.get("element_id", ""), ("", 0.0, ""))
        to_fetch_by_col[col].append(cid)
        chunk_reason[cid] = (src_el_id, parent_rrf)
        seen_chunk_ids.add(cid)
        chosen += 1
        if chosen >= extra_cap:
            break

    expanded: list[dict[str, Any]] = list(candidates)
    for col_name, cids in to_fetch_by_col.items():
        fetched = chroma_bm25_store.get_chunks_by_ids(col_name, cids)
        for item in fetched:
            src_el_id, parent_rrf = chunk_reason.get(item["chunk_id"], ("", 0.0))
            item["rrf_score"] = parent_rrf * 0.85
            item["expansion_source"] = "cross_modal_link"
            item["linked_from_element"] = src_el_id
            expanded.append(item)

    logger.debug("Cross-modal expansion added %d linked chunk(s)", len(expanded) - len(candidates))
    return expanded
