"""Modality-aware chunking and explicit cross-modal related_elements linking.

Rules implemented:
- Text: heading-aware recursive splitting (500-800 tokens, 100-150 overlap)
  with prepended [Doc: <filename> | Section: <heading> | Page: <p>].
- Tables: Markdown row-based chunking with repeated headers; compact 2-3 line
  summary + headers stored for embedding & bge-reranker-base (512-token safe)
  while full Markdown table is preserved for Gemini generation.
- Images/Charts/Diagrams: structured caption + extracted data + entities +
  relationships + asset_path to original raw PNG.
- Cross-modal linking populates element['related_elements'] via:
  1. Explicit text references ("Table X", "Figure Y", "Chart Z", "see above/below").
  2. Shared section headings spanning consecutive pages (e.g. Page 5 -> 6 -> 7).
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from backend.config import settings
from backend.ingestion.hasher import sha256_text, stable_chunk_id
from backend.ingestion.table_extractor import chunk_markdown_table

VISUAL_TYPES = {"image", "chart", "diagram", "table_image", "photo", "figure"}

# Explicit cross-reference regexes
_REF_NUMBERED_RE = re.compile(
    r"\b(table|tbl\.?|figure|fig\.?|chart|diagram|exhibit)\s+(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_REF_DIRECTION_RE = re.compile(
    r"\b(see\s+(?:the\s+)?(?:table|figure|chart|diagram)?\s*(above|below)|"
    r"as\s+shown\s+(above|below|in\s+the\s+(?:table|figure|chart|diagram)\s*(?:above|below)?)|"
    r"(?:table|figure|chart|diagram)\s+(above|below))\b",
    re.IGNORECASE,
)
_CAPTION_NUM_RE = re.compile(
    r"^\s*(table|tbl\.?|figure|fig\.?|chart|diagram|exhibit)\s+(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)

# Optional tiktoken encoder for accurate token counting
_TIKTOKEN_ENC = None
try:
    import tiktoken

    _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _TIKTOKEN_ENC = None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _TIKTOKEN_ENC is not None:
        return len(_TIKTOKEN_ENC.encode(text))
    # Fallback estimate (~1.3 tokens per whitespace word)
    return max(1, int(len(text.split()) * 1.33))


def _canonical_ref_kind(raw: str) -> str:
    low = raw.lower().rstrip(".")
    if low in {"table", "tbl"}:
        return "table"
    if low in {"figure", "fig", "exhibit"}:
        return "visual"
    if low in {"chart", "diagram"}:
        return "visual"
    return "any"


def _normalize_section_key(section: str | None) -> str:
    s = (section or "").strip().lower()
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s in {"", "document overview", "introduction", "web content"}:
        return ""
    return s


# ----------------------------------------------------------------------
# Cross-modal related_elements linker
# ----------------------------------------------------------------------
def link_related_elements(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Populate bidirectional `related_elements` lists across document elements."""
    if not elements:
        return elements

    rel_map: dict[str, set[str]] = {el["element_id"]: set() for el in elements}
    id_to_el = {el["element_id"]: el for el in elements}

    # Index numbered captions / titles (e.g., "Table 2", "Figure 3.1")
    numbered_targets: dict[tuple[str, str], list[str]] = defaultdict(list)
    tables_ordered: list[dict[str, Any]] = []
    visuals_ordered: list[dict[str, Any]] = []

    for idx, el in enumerate(elements):
        el_type = el["element_type"]
        if el_type == "table":
            tables_ordered.append(el)
            t_num = str(len(tables_ordered))
            numbered_targets[("table", t_num)].append(el["element_id"])
        elif el_type in VISUAL_TYPES:
            visuals_ordered.append(el)
            v_num = str(len(visuals_ordered))
            numbered_targets[("visual", v_num)].append(el["element_id"])

        # Check explicit caption numbers in content, summary, or adjacent text
        probe = f"{el.get('summary', '')}\n{el.get('content', '')[:200]}"
        for m in _CAPTION_NUM_RE.finditer(probe):
            kind = _canonical_ref_kind(m.group(1))
            num = m.group(2)
            if el_type == "table" and kind == "table":
                numbered_targets[(kind, num)].append(el["element_id"])
            elif el_type in VISUAL_TYPES and kind == "visual":
                numbered_targets[(kind, num)].append(el["element_id"])
            elif el_type == "text":
                # Caption paragraph right above/below a table or visual -> link neighbor
                for neighbor_idx in (idx + 1, idx - 1):
                    if 0 <= neighbor_idx < len(elements):
                        nb = elements[neighbor_idx]
                        if (kind == "table" and nb["element_type"] == "table") or (
                            kind == "visual" and nb["element_type"] in VISUAL_TYPES
                        ):
                            numbered_targets[(kind, num)].append(nb["element_id"])
                            rel_map[el["element_id"]].add(nb["element_id"])
                            rel_map[nb["element_id"]].add(el["element_id"])
                            break

    # Rule 1: Explicit text references ("Table X", "Figure Y", "Chart Z", "see above/below")
    for idx, el in enumerate(elements):
        if el["element_type"] != "text":
            continue
        text = el.get("content", "")

        # 1a. Numbered references
        for m in _REF_NUMBERED_RE.finditer(text):
            kind = _canonical_ref_kind(m.group(1))
            num = m.group(2)
            targets = numbered_targets.get((kind, num), [])
            for tid in targets:
                if tid != el["element_id"]:
                    rel_map[el["element_id"]].add(tid)
                    rel_map[tid].add(el["element_id"])

        # 1b. Directional references ("see above", "as shown below", etc.)
        for m in _REF_DIRECTION_RE.finditer(text):
            phrase = m.group(0).lower()
            is_above = "above" in phrase
            want_table = "table" in phrase
            want_visual = any(w in phrase for w in ("figure", "chart", "diagram"))
            rng = range(idx - 1, max(-1, idx - 6), -1) if is_above else range(idx + 1, min(len(elements), idx + 6))
            for n_idx in rng:
                nb = elements[n_idx]
                nb_type = nb["element_type"]
                matches_modality = (
                    (want_table and nb_type == "table")
                    or (want_visual and nb_type in VISUAL_TYPES)
                    or (not want_table and not want_visual and (nb_type == "table" or nb_type in VISUAL_TYPES))
                )
                if matches_modality:
                    rel_map[el["element_id"]].add(nb["element_id"])
                    rel_map[nb["element_id"]].add(el["element_id"])
                    break

    # Rule 2: Shared section heading spanning consecutive pages (or same page)
    # e.g. Page 5 paragraph -> Page 6 table -> Page 7 chart under the same section
    by_section: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for el in elements:
        key = _normalize_section_key(el.get("section"))
        if key:
            by_section[key].append(el)

    for _sec_key, sec_els in by_section.items():
        if len(sec_els) < 2:
            continue
        # Connect cross-modal elements within the same section within ±2 pages
        non_text = [e for e in sec_els if e["element_type"] == "table" or e["element_type"] in VISUAL_TYPES]
        texts = [e for e in sec_els if e["element_type"] == "text"]

        if not non_text:
            continue

        # Link each table/visual with text elements in the same section spanning consecutive pages
        for nt in non_text:
            nt_page = int(nt.get("page_number", 1))
            # Pick up to 4 nearest text elements in the same section (preferring consecutive pages)
            candidates = sorted(
                [t for t in texts if abs(int(t.get("page_number", 1)) - nt_page) <= 2],
                key=lambda t: (abs(int(t.get("page_number", 1)) - nt_page), abs(t.get("order_index", 0) - nt.get("order_index", 0))),
            )[:4]
            for t in candidates:
                rel_map[nt["element_id"]].add(t["element_id"])
                rel_map[t["element_id"]].add(nt["element_id"])

        # Link tables and visuals within the same section across consecutive pages
        for i in range(len(non_text)):
            for j in range(i + 1, len(non_text)):
                a, b = non_text[i], non_text[j]
                if abs(int(a.get("page_number", 1)) - int(b.get("page_number", 1))) <= 2:
                    rel_map[a["element_id"]].add(b["element_id"])
                    rel_map[b["element_id"]].add(a["element_id"])

    # Assign sorted deterministic lists (capped to avoid runaway fan-out)
    for el in elements:
        eid = el["element_id"]
        linked = sorted(
            [lid for lid in rel_map[eid] if lid in id_to_el],
            key=lambda lid: (
                0 if id_to_el[lid]["element_type"] != el["element_type"] else 1,
                id_to_el[lid].get("order_index", 0),
            ),
        )[:12]
        el["related_elements"] = linked

    return elements


# ----------------------------------------------------------------------
# Recursive heading-aware text splitter
# ----------------------------------------------------------------------
def _split_text_recursive(
    text: str,
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    clean = (text or "").strip()
    if not clean:
        return []
    if count_tokens(clean) <= max_tokens:
        return [clean]

    # Split by paragraph boundaries first, then sentences, then words
    units = [p.strip() for p in re.split(r"\n{2,}", clean) if p.strip()]
    if len(units) == 1:
        units = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    if len(units) == 1:
        words = clean.split()
        step = max(50, int(target_tokens * 0.75))
        ov = max(20, int(overlap_tokens * 0.75))
        chunks = []
        start = 0
        while start < len(words):
            end = min(len(words), start + step)
            chunks.append(" ".join(words[start:end]))
            if end >= len(words):
                break
            start = max(start + 1, end - ov)
        return chunks

    chunks: list[str] = []
    cur: list[str] = []
    cur_toks = 0

    for unit in units:
        u_toks = count_tokens(unit)
        if u_toks > max_tokens:
            if cur:
                chunks.append("\n\n".join(cur))
                cur, cur_toks = [], 0
            chunks.extend(_split_text_recursive(unit, target_tokens, max_tokens, overlap_tokens))
            continue

        if cur and cur_toks + u_toks > target_tokens:
            chunks.append("\n\n".join(cur))
            # Keep trailing overlap
            ov_buf: list[str] = []
            ov_toks = 0
            for prev in reversed(cur):
                pt = count_tokens(prev)
                if ov_toks + pt > overlap_tokens and ov_buf:
                    break
                ov_buf.insert(0, prev)
                ov_toks += pt
            cur = ov_buf
            cur_toks = ov_toks

        cur.append(unit)
        cur_toks += u_toks

    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def _format_context_prefix(filename: str, section: str, page_number: int, extra: str = "") -> str:
    sec = (section or "General").strip()
    parts = [f"Doc: {filename}", f"Section: {sec}", f"Page: {page_number}"]
    if extra:
        parts.append(extra)
    return "[" + " | ".join(parts) + "]"


def build_chunks_from_elements(
    *,
    doc_id: str,
    filename: str,
    elements: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert linked document_elements into modality-routed chunks with SHA-256 hashes."""
    chunks: list[dict[str, Any]] = []
    seen_hashes: dict[str, int] = defaultdict(int)

    # Group consecutive small text elements in the same (section, page_number) so text chunks
    # naturally hit the 500-800 token sweet spot instead of fragmenting per paragraph.
    grouped_text_runs: list[list[dict[str, Any]]] = []
    cur_run: list[dict[str, Any]] = []
    cur_run_key: tuple[str, int] | None = None
    cur_run_tokens = 0

    non_text_elements: list[dict[str, Any]] = []

    for el in elements:
        el_type = el["element_type"]
        if el_type == "text":
            key = (el.get("section") or "", int(el.get("page_number", 1)))
            el_toks = count_tokens(el.get("content", ""))
            if cur_run and (key != cur_run_key or cur_run_tokens + el_toks > settings.CHUNK_MAX_TOKENS):
                grouped_text_runs.append(cur_run)
                cur_run = []
                cur_run_tokens = 0
            cur_run.append(el)
            cur_run_key = key
            cur_run_tokens += el_toks
        else:
            if cur_run:
                grouped_text_runs.append(cur_run)
                cur_run = []
                cur_run_key = None
                cur_run_tokens = 0
            non_text_elements.append(el)

    if cur_run:
        grouped_text_runs.append(cur_run)

    # 1. Text chunks -> text_collection
    for run in grouped_text_runs:
        section = run[0].get("section") or "General"
        page_no = int(run[0].get("page_number", 1))
        combined = "\n\n".join(el.get("content", "").strip() for el in run if el.get("content", "").strip())
        if not combined:
            continue

        # Aggregate related_elements across the merged text run
        related_union: set[str] = set()
        for el in run:
            related_union.update(el.get("related_elements", []))
        primary_el = run[0]
        prefix = _format_context_prefix(filename, section, page_no)

        parts = _split_text_recursive(
            combined,
            target_tokens=settings.CHUNK_TARGET_TOKENS,
            max_tokens=settings.CHUNK_MAX_TOKENS,
            overlap_tokens=settings.CHUNK_OVERLAP_TOKENS,
        )
        for part in parts:
            full_text = f"{prefix}\n{part}".strip()
            c_hash = sha256_text(full_text)
            ordinal = seen_hashes[f"{settings.TEXT_COLLECTION}:{c_hash}"]
            seen_hashes[f"{settings.TEXT_COLLECTION}:{c_hash}"] += 1
            chunk_id = stable_chunk_id(doc_id, settings.TEXT_COLLECTION, c_hash, ordinal)
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "element_id": primary_el["element_id"],
                    "collection_name": settings.TEXT_COLLECTION,
                    "content_hash": c_hash,
                    "embed_text": full_text,
                    "bm25_text": full_text,
                    "rerank_text": full_text,
                    "full_content": part,
                    "summary": "",
                    "token_count": count_tokens(full_text),
                    "section": section,
                    "page_number": page_no,
                    "asset_path": primary_el.get("asset_path"),
                    "image_hash": None,
                    "metadata": {
                        "doc_id": doc_id,
                        "filename": filename,
                        "element_id": primary_el["element_id"],
                        "element_type": "text",
                        "page_number": page_no,
                        "section": section,
                        "bbox": primary_el.get("bbox"),
                        "asset_path": primary_el.get("asset_path") or "",
                        "related_elements": sorted(related_union),
                        "bm25_text": full_text[:4000],
                    },
                }
            )

    # 2. Table chunks -> table_collection (summary for embedding/reranking, full Markdown for LLM)
    for el in non_text_elements:
        el_type = el["element_type"]
        section = el.get("section") or "General"
        page_no = int(el.get("page_number", 1))
        meta_in = el.get("metadata") or {}
        related = list(el.get("related_elements", []))

        if el_type == "table":
            md_table = el.get("content", "").strip()
            if not md_table:
                continue
            sheet_name = meta_in.get("sheet_name", "")
            extra_lbl = f"Sheet: {sheet_name}" if sheet_name else "Type: table"
            prefix = _format_context_prefix(filename, section, page_no, extra=extra_lbl)
            base_summary = el.get("summary") or f"Table in {section} on page {page_no}."

            row_chunks = chunk_markdown_table(md_table, max_rows_per_chunk=settings.TABLE_MAX_ROWS_PER_CHUNK)
            for r_idx, (chunk_md, start_r, end_r) in enumerate(row_chunks):
                range_note = f"Rows {start_r}-{end_r}." if len(row_chunks) > 1 else ""
                # Embed & rerank compact summary + headers (safe for 512-token bge-reranker-base!)
                summary_text = f"{prefix}\n{base_summary} {range_note}".strip()
                # BM25 includes summary + table content so exact numbers/cells match keyword search!
                bm25_text = f"{summary_text}\n{chunk_md}"
                c_hash = sha256_text(f"{summary_text}\n{chunk_md}")
                ordinal = seen_hashes[f"{settings.TABLE_COLLECTION}:{c_hash}"]
                seen_hashes[f"{settings.TABLE_COLLECTION}:{c_hash}"] += 1
                chunk_id = stable_chunk_id(doc_id, settings.TABLE_COLLECTION, c_hash, ordinal)
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_id": doc_id,
                        "element_id": el["element_id"],
                        "collection_name": settings.TABLE_COLLECTION,
                        "content_hash": c_hash,
                        "embed_text": summary_text,
                        "bm25_text": bm25_text,
                        "rerank_text": summary_text,
                        "full_content": chunk_md,
                        "summary": base_summary,
                        "token_count": count_tokens(chunk_md),
                        "section": section,
                        "page_number": page_no,
                        "asset_path": None,
                        "image_hash": None,
                        "metadata": {
                            "doc_id": doc_id,
                            "filename": filename,
                            "element_id": el["element_id"],
                            "element_type": "table",
                            "page_number": page_no,
                            "section": section,
                            "sheet_name": sheet_name,
                            "bbox": el.get("bbox"),
                            "summary": base_summary[:1000],
                            "full_table": chunk_md[:12000],
                            "row_range": f"{start_r}-{end_r}" if end_r else "",
                            "part_index": r_idx,
                            "related_elements": related,
                            "bm25_text": bm25_text[:8000],
                        },
                    }
                )

        # 3. Images / Charts / Diagrams -> image_collection
        elif el_type in VISUAL_TYPES:
            content = el.get("content", "").strip()
            if not content:
                continue
            prefix = _format_context_prefix(filename, section, page_no, extra=f"Type: {el_type}")
            full_text = f"{prefix}\n{content}".strip()
            summary = el.get("summary") or content[:400]
            asset_path = el.get("asset_path")
            c_hash = sha256_text(f"{full_text}:{el.get('image_hash') or ''}")
            ordinal = seen_hashes[f"{settings.IMAGE_COLLECTION}:{c_hash}"]
            seen_hashes[f"{settings.IMAGE_COLLECTION}:{c_hash}"] += 1
            chunk_id = stable_chunk_id(doc_id, settings.IMAGE_COLLECTION, c_hash, ordinal)
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "element_id": el["element_id"],
                    "collection_name": settings.IMAGE_COLLECTION,
                    "content_hash": c_hash,
                    "embed_text": full_text,
                    "bm25_text": full_text,
                    "rerank_text": f"{prefix}\n{summary}".strip(),
                    "full_content": content,
                    "summary": summary,
                    "token_count": count_tokens(full_text),
                    "section": section,
                    "page_number": page_no,
                    "asset_path": asset_path,
                    "image_hash": el.get("image_hash"),
                    "metadata": {
                        "doc_id": doc_id,
                        "filename": filename,
                        "element_id": el["element_id"],
                        "element_type": el_type,
                        "page_number": page_no,
                        "section": section,
                        "bbox": el.get("bbox"),
                        "asset_path": asset_path or "",
                        "image_hash": el.get("image_hash") or "",
                        "summary": summary[:1000],
                        "related_elements": related,
                        "bm25_text": full_text[:4000],
                    },
                }
            )

    return chunks
