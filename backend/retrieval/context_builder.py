"""Context builder: token budget, [E#] evidence ID lookup map, full Markdown tables, raw PNGs.

Rules enforced:
- Assigns short unique IDs (E1, E2, E3, ...) to every chunk sent to Gemini.
- Maintains exact lookup dict: evidence_map["E#"] -> real verified metadata.
- Always attaches FULL Markdown tables (never just summaries) and ORIGINAL raw
  PNG image bytes (from asset_path) to Gemini Flash at generation time.
- Wraps all retrieved content inside <context>...</context> untrusted-data delimiters.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from backend.config import settings
from backend.ingestion.chunker import VISUAL_TYPES, count_tokens
from backend.storage.asset_store import asset_store
from backend.storage.sqlite_db import sqlite_db

logger = logging.getLogger(__name__)


def _parse_bbox(raw: Any) -> list[float] | None:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            val = json.loads(raw)
            return val if isinstance(val, list) else None
        except json.JSONDecodeError:
            return None
    return None


def build_multimodal_context(
    ranked_candidates: list[dict[str, Any]],
    *,
    max_tokens: int | None = None,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Build untrusted <context> prompt block, [E#] lookup map, and raw PNG image parts."""
    budget = max_tokens or settings.MAX_CONTEXT_TOKENS
    img_cap = max_images or settings.MAX_CONTEXT_IMAGES

    # Fetch authoritative document_elements rows so tables/images always have full content & bbox
    el_ids = [
        str((c.get("metadata") or {}).get("element_id") or "")
        for c in ranked_candidates
        if (c.get("metadata") or {}).get("element_id")
    ]
    elements_db = sqlite_db.get_elements_by_ids(el_ids)
    # Cache document source_uri/source_type for clickable URL citations on ingested URL docs
    doc_info_cache: dict[str, dict[str, Any]] = {}

    evidence_map: dict[str, dict[str, Any]] = {}
    context_blocks: list[str] = []
    image_parts: list[dict[str, Any]] = []
    used_tokens = 0
    seen_assets: set[str] = set()
    e_counter = 0

    for cand in ranked_candidates:
        meta = cand.get("metadata") or {}
        el_id = str(meta.get("element_id") or "")
        db_el = elements_db.get(el_id) or {}

        el_type = str(db_el.get("element_type") or meta.get("element_type") or "text")
        filename = str(meta.get("filename") or "Unknown document")
        page_number = int(db_el.get("page_number") or meta.get("page_number") or 1)
        section = str(db_el.get("section") or meta.get("section") or "General")
        bbox = db_el.get("bbox") if db_el.get("bbox") is not None else _parse_bbox(meta.get("bbox"))
        asset_path = db_el.get("asset_path") or meta.get("asset_path") or None
        if asset_path == "":
            asset_path = None

        # Always supply FULL Markdown table or FULL text/vision description to Gemini
        if el_type == "table":
            full_content = (meta.get("full_table") or db_el.get("content") or cand.get("text") or "").strip()
            snippet = (meta.get("summary") or db_el.get("summary") or full_content[:300]).strip()
        elif el_type in VISUAL_TYPES:
            full_content = (db_el.get("content") or cand.get("text") or meta.get("summary") or "").strip()
            snippet = (db_el.get("summary") or meta.get("summary") or full_content[:300]).strip()
        else:
            full_content = (cand.get("text") or db_el.get("content") or "").strip()
            snippet = full_content[:400].strip()

        if not full_content:
            continue

        header_line = f"[{f'E{e_counter + 1}'}] Type={el_type} | Doc={filename} | Section={section} | Page={page_number}"
        if meta.get("sheet_name"):
            header_line += f" | Sheet={meta['sheet_name']}"
        if cand.get("expansion_source") == "cross_modal_link":
            header_line += " | CrossModalLink=true"

        block_text = f"{header_line}\n{full_content}"
        block_tokens = count_tokens(block_text)

        # Always keep at least E1 even if large; otherwise respect token budget
        if e_counter > 0 and used_tokens + block_tokens > budget:
            continue

        e_counter += 1
        eid = f"E{e_counter}"
        used_tokens += block_tokens

        # Attach original raw PNG bytes for visual elements!
        has_attached_image = False
        if el_type in VISUAL_TYPES and asset_path and asset_path not in seen_assets and len(image_parts) < img_cap:
            png_bytes = asset_store.read_bytes(asset_path)
            if png_bytes:
                image_parts.append(
                    {
                        "label": eid,
                        "mime_type": "image/png",
                        "data": png_bytes,
                        "asset_path": asset_path,
                    }
                )
                seen_assets.add(asset_path)
                has_attached_image = True

        if has_attached_image:
            block_text += f"\n(Note: Original raw PNG image for [{eid}] is attached visually below.)"

        context_blocks.append(block_text)
        doc_id_val = str(meta.get("doc_id") or "")
        if doc_id_val and doc_id_val not in doc_info_cache:
            doc_info_cache[doc_id_val] = sqlite_db.get_document(doc_id_val) or {}
        doc_rec = doc_info_cache.get(doc_id_val) or {}
        el_meta = db_el.get("metadata") if isinstance(db_el.get("metadata"), dict) else {}
        source_url = (el_meta.get("url") or doc_rec.get("source_uri") or "").strip() or None
        source_title = (el_meta.get("title") or (filename if source_url else "")).strip() or None
        doc_source_type = doc_rec.get("source_type") or ("url" if source_url else "document")

        evidence_map[eid] = {
            "evidence_id": eid,
            "chunk_id": cand.get("chunk_id"),
            "element_id": el_id or None,
            "doc_id": meta.get("doc_id"),
            "source_type": doc_source_type,
            "title": source_title or filename,
            "url": source_url,
            "filename": filename,
            "page_number": page_number,
            "section": section,
            "element_type": el_type,
            "snippet": snippet,
            "full_content": full_content,
            "asset_path": asset_path,
            "asset_url": asset_store.public_url_path(asset_path),
            "bbox": bbox,
            "score": round(float(cand.get("rerank_score", cand.get("rrf_score", 0.0))), 4),
            "expansion_source": cand.get("expansion_source", "direct"),
            "image_attached": has_attached_image,
        }

    context_str = "<context>\n" + "\n\n---\n\n".join(context_blocks) + "\n</context>" if context_blocks else "<context></context>"
    return {
        "context_text": context_str,
        "evidence_map": evidence_map,
        "image_parts": image_parts,
        "token_count": used_tokens,
    }
