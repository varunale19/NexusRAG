"""Layout-aware, multi-column-safe PDF parser using PyMuPDF + Docling.

Features:
- Uses Docling when enabled and available for layout-aware reading order and tables.
- Falls back smoothly to PyMuPDF multi-column-aware block sorting + find_tables().
- Extracts embedded images with junk filtering (<100x100 px, blank, duplicate hash).
- Runs mixed-page-aware PaddleOCR on embedded image regions EVEN when normal text
  already exists on the page, plus full-page OCR on scanned pages.
- Calls Gemini Vision for visual meaning (charts, diagrams, figures) while preserving
  raw PNG assets on disk.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from backend.config import settings
from backend.ingestion.chart_extractor import extract_visual_understanding, inspect_image_junk
from backend.ingestion.hasher import sha256_text, stable_element_id
from backend.ingestion.ocr import is_meaningful_novel_ocr, ocr_manager
from backend.ingestion.table_extractor import build_table_summary, rows_to_markdown
from backend.storage.asset_store import asset_store

logger = logging.getLogger(__name__)

_HEADING_NUM_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+|[A-Z][A-Z\s\-:&/]{3,60}$)")
_CAPTION_RE = re.compile(r"^\s*(?:table|figure|fig\.?|chart|diagram|exhibit)\s*\d+", re.IGNORECASE)


def _estimate_median_font_size(doc: fitz.Document) -> float:
    sizes: list[float] = []
    sample_pages = min(len(doc), 8)
    for idx in range(sample_pages):
        blocks = doc[idx].get_text("dict").get("blocks", [])
        for b in blocks:
            if b.get("type") != 0:
                continue
            for ln in b.get("lines", []):
                for sp in ln.get("spans", []):
                    text = (sp.get("text") or "").strip()
                    if text:
                        sizes.append(float(sp.get("size", 10.0)))
    if not sizes:
        return 10.5
    sizes.sort()
    return sizes[len(sizes) // 2]


def _is_heading_block(text: str, max_font_size: float, is_bold: bool, median_size: float) -> bool:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean or len(clean) > 140 or len(clean.split()) > 18:
        return False
    if clean.endswith((".", ";", "!", "?")):
        return False
    if _CAPTION_RE.match(clean):
        return False
    if max_font_size >= median_size * 1.18:
        return True
    if is_bold and max_font_size >= median_size * 1.02 and len(clean.split()) <= 12:
        return True
    if _HEADING_NUM_RE.match(clean) and len(clean.split()) <= 10 and is_bold:
        return True
    return False


def _sort_blocks_reading_order(blocks: list[dict[str, Any]], page_width: float) -> list[dict[str, Any]]:
    """Multi-column-safe reading-order sort (handles 1-column and 2-column layouts)."""
    if len(blocks) <= 2 or page_width <= 0:
        return sorted(blocks, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))

    mid_x = page_width / 2.0
    left_col = []
    right_col = []
    spanning = []

    for b in blocks:
        x0, _, x1, _ = b["bbox"]
        width = x1 - x0
        if width > page_width * 0.62 or (x0 < mid_x - 18 and x1 > mid_x + 18):
            spanning.append(b)
        elif (x0 + x1) / 2.0 < mid_x:
            left_col.append(b)
        else:
            right_col.append(b)

    # Detect genuine multi-column layout only when both left & right have meaningful blocks
    is_two_col = len(left_col) >= 2 and len(right_col) >= 2
    if not is_two_col:
        return sorted(blocks, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))

    # Partition by spanning headers/tables along Y
    spanning.sort(key=lambda b: b["bbox"][1])
    bands: list[tuple[float, float, list[dict[str, Any]]]] = []
    prev_y = -1e9
    ordered: list[dict[str, Any]] = []
    for sp in spanning:
        sp_y0, sp_y1 = sp["bbox"][1], sp["bbox"][3]
        band_left = sorted(
            [b for b in left_col if prev_y <= b["bbox"][1] < sp_y0],
            key=lambda b: (b["bbox"][1], b["bbox"][0]),
        )
        band_right = sorted(
            [b for b in right_col if prev_y <= b["bbox"][1] < sp_y0],
            key=lambda b: (b["bbox"][1], b["bbox"][0]),
        )
        ordered.extend(band_left)
        ordered.extend(band_right)
        ordered.append(sp)
        prev_y = max(prev_y, sp_y1 - 2)
        bands.append((prev_y, sp_y1, []))

    tail_left = sorted(
        [b for b in left_col if b["bbox"][1] >= prev_y],
        key=lambda b: (b["bbox"][1], b["bbox"][0]),
    )
    tail_right = sorted(
        [b for b in right_col if b["bbox"][1] >= prev_y],
        key=lambda b: (b["bbox"][1], b["bbox"][0]),
    )
    ordered.extend(tail_left)
    ordered.extend(tail_right)

    # Ensure no block dropped due to slight spanning overlap
    seen_ids = {id(b) for b in ordered}
    leftover = [b for b in blocks if id(b) not in seen_ids]
    if leftover:
        leftover.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        ordered.extend(leftover)
    return ordered


def _try_docling_extract(file_path: Path, doc_id: str) -> tuple[list[dict[str, Any]], int] | None:
    """Attempt layout-aware extraction via Docling. Returns None if unavailable/fails."""
    if not settings.USE_DOCLING:
        return None
    try:
        from docling.document_converter import DocumentConverter
    except Exception:
        logger.debug("Docling not installed; using PyMuPDF layout-aware fallback.")
        return None

    try:
        converter = DocumentConverter()
        conv_result = converter.convert(str(file_path))
        dl_doc = conv_result.document
        elements: list[dict[str, Any]] = []
        current_section = "Introduction"
        order_idx = 0
        max_page = 1

        for item, _level in dl_doc.iterate_items():
            label = str(getattr(item, "label", "")).lower()
            prov = getattr(item, "prov", None) or []
            page_no = 1
            bbox: list[float] | None = None
            if prov:
                p0 = prov[0]
                page_no = int(getattr(p0, "page_no", 1) or 1)
                max_page = max(max_page, page_no)
                b_obj = getattr(p0, "bbox", None)
                if b_obj is not None:
                    try:
                        bbox = [
                            round(float(b_obj.l), 2),
                            round(float(b_obj.t), 2),
                            round(float(b_obj.r), 2),
                            round(float(b_obj.b), 2),
                        ]
                    except Exception:
                        bbox = None

            if "table" in label and hasattr(item, "export_to_markdown"):
                md_table = (item.export_to_markdown(doc=dl_doc) or "").strip()
                if not md_table:
                    continue
                # Extract headers/rows for summary
                rows = []
                if hasattr(item, "export_to_dataframe"):
                    try:
                        df = item.export_to_dataframe()
                        headers = [str(c) for c in df.columns]
                        data_rows = [[str(v) for v in r] for r in df.fillna("").values.tolist()]
                        rows = [headers] + data_rows
                    except Exception:
                        rows = []
                if rows:
                    summary = build_table_summary(headers=rows[0], data_rows=rows[1:], section=current_section)
                    headers_out = rows[0]
                else:
                    summary = f"Table in section '{current_section}' (page {page_no}).\n{md_table[:220]}"
                    headers_out = []

                elements.append(
                    {
                        "element_id": stable_element_id(doc_id, "table", page_no, order_idx),
                        "element_type": "table",
                        "page_number": page_no,
                        "section": current_section,
                        "bbox": bbox,
                        "content": md_table,
                        "summary": summary,
                        "asset_path": None,
                        "image_hash": None,
                        "content_hash": sha256_text(md_table),
                        "metadata": {"extractor": "docling", "table_headers": headers_out},
                        "order_index": order_idx,
                    }
                )
                order_idx += 1
                continue

            if "section_header" in label or "title" in label:
                heading = (getattr(item, "text", "") or "").strip()
                if heading:
                    current_section = heading[:140]
                    elements.append(
                        {
                            "element_id": stable_element_id(doc_id, "text", page_no, order_idx),
                            "element_type": "text",
                            "page_number": page_no,
                            "section": current_section,
                            "bbox": bbox,
                            "content": heading,
                            "summary": "",
                            "asset_path": None,
                            "image_hash": None,
                            "content_hash": sha256_text(heading),
                            "metadata": {"extractor": "docling", "is_heading": True},
                            "order_index": order_idx,
                        }
                    )
                    order_idx += 1
                continue

            text = (getattr(item, "text", "") or "").strip()
            if text and label not in {"picture", "page_header", "page_footer"}:
                elements.append(
                    {
                        "element_id": stable_element_id(doc_id, "text", page_no, order_idx),
                        "element_type": "text",
                        "page_number": page_no,
                        "section": current_section,
                        "bbox": bbox,
                        "content": text,
                        "summary": "",
                        "asset_path": None,
                        "image_hash": None,
                        "content_hash": sha256_text(text),
                        "metadata": {"extractor": "docling", "label": label},
                        "order_index": order_idx,
                    }
                )
                order_idx += 1

        if not elements:
            return None
        return elements, max_page
    except Exception as exc:
        logger.warning("Docling extraction failed for %s (%s). Falling back to PyMuPDF.", file_path.name, exc)
        return None


def _rects_overlap(a: list[float], b: list[float], thresh: float = 0.5) -> bool:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    return inter / min(area_a, area_b) >= thresh


def parse_pdf(file_path: Path, doc_id: str) -> tuple[list[dict[str, Any]], int]:
    """Parse a PDF using Docling (text/tables if available) + PyMuPDF (images, OCR, fallback)."""
    doc = fitz.open(str(file_path))
    try:
        page_count = doc.page_count
        docling_res = _try_docling_extract(file_path, doc_id)
        elements: list[dict[str, Any]] = []
        order_idx = 0
        seen_image_hashes: set[str] = set()
        page_sections: dict[int, str] = {}
        page_digital_text: dict[int, str] = {}

        if docling_res is not None:
            dl_elements, _ = docling_res
            elements.extend(dl_elements)
            order_idx = len(elements)
            for el in dl_elements:
                pno = el["page_number"]
                if el.get("section"):
                    page_sections[pno] = el["section"]
                if el["element_type"] == "text":
                    page_digital_text[pno] = (page_digital_text.get(pno, "") + " " + el["content"]).strip()
        else:
            # PyMuPDF multi-column-aware text + table extraction
            median_size = _estimate_median_font_size(doc)
            current_section = "Document Overview"

            for page_idx in range(page_count):
                page = doc[page_idx]
                page_no = page_idx + 1
                table_bboxes: list[list[float]] = []

                # 1. Extract tables via PyMuPDF find_tables()
                try:
                    tf = page.find_tables()
                    for t_idx, table in enumerate(tf.tables):
                        raw_rows = table.extract() or []
                        md_table, headers, data_rows = rows_to_markdown(raw_rows)
                        if not md_table:
                            continue
                        t_bbox = [round(float(v), 2) for v in table.bbox]
                        table_bboxes.append(t_bbox)
                        summary = build_table_summary(
                            headers=headers,
                            data_rows=data_rows,
                            section=current_section,
                            notes=f"Extracted from page {page_no}.",
                        )
                        elements.append(
                            {
                                "element_id": stable_element_id(doc_id, "table", page_no, order_idx),
                                "element_type": "table",
                                "page_number": page_no,
                                "section": current_section,
                                "bbox": t_bbox,
                                "content": md_table,
                                "summary": summary,
                                "asset_path": None,
                                "image_hash": None,
                                "content_hash": sha256_text(md_table),
                                "metadata": {
                                    "extractor": "pymupdf",
                                    "table_index": t_idx,
                                    "table_headers": headers,
                                    "row_count": len(data_rows),
                                },
                                "order_index": order_idx,
                            }
                        )
                        order_idx += 1
                except Exception as exc:
                    logger.debug("PyMuPDF find_tables failed on page %d: %s", page_no, exc)

                # 2. Extract text blocks in multi-column-safe reading order
                raw_dict = page.get_text("dict")
                text_blocks: list[dict[str, Any]] = []
                for b in raw_dict.get("blocks", []):
                    if b.get("type") != 0:
                        continue
                    b_bbox = [round(float(v), 2) for v in b.get("bbox", [0, 0, 0, 0])]
                    # Skip blocks inside already-extracted tables
                    if any(_rects_overlap(b_bbox, tb, thresh=0.55) for tb in table_bboxes):
                        continue
                    lines_out: list[str] = []
                    max_font = 0.0
                    bold_chars = 0
                    total_chars = 0
                    for ln in b.get("lines", []):
                        ln_text_parts = []
                        for sp in ln.get("spans", []):
                            st = sp.get("text") or ""
                            if st:
                                ln_text_parts.append(st)
                                max_font = max(max_font, float(sp.get("size", 0.0)))
                                font_name = (sp.get("font") or "").lower()
                                total_chars += len(st)
                                if "bold" in font_name or (int(sp.get("flags", 0)) & 16):
                                    bold_chars += len(st)
                        joined = "".join(ln_text_parts).strip()
                        if joined:
                            lines_out.append(joined)
                    block_text = "\n".join(lines_out).strip()
                    if not block_text:
                        continue
                    is_bold = (bold_chars / max(total_chars, 1)) >= 0.65
                    text_blocks.append(
                        {
                            "bbox": b_bbox,
                            "text": block_text,
                            "max_font": max_font,
                            "is_bold": is_bold,
                        }
                    )

                ordered_blocks = _sort_blocks_reading_order(text_blocks, page.rect.width)
                page_text_acc: list[str] = []
                for tb in ordered_blocks:
                    txt = tb["text"]
                    page_text_acc.append(txt)
                    is_heading = _is_heading_block(txt, tb["max_font"], tb["is_bold"], median_size)
                    if is_heading:
                        current_section = re.sub(r"\s+", " ", txt).strip()[:140]
                    elements.append(
                        {
                            "element_id": stable_element_id(doc_id, "text", page_no, order_idx),
                            "element_type": "text",
                            "page_number": page_no,
                            "section": current_section,
                            "bbox": tb["bbox"],
                            "content": txt,
                            "summary": "",
                            "asset_path": None,
                            "image_hash": None,
                            "content_hash": sha256_text(txt),
                            "metadata": {"extractor": "pymupdf", "is_heading": is_heading},
                            "order_index": order_idx,
                        }
                    )
                    order_idx += 1

                page_sections[page_no] = current_section
                page_digital_text[page_no] = " ".join(page_text_acc)

        # ------------------------------------------------------------------
        # 3. Always run PyMuPDF visual extraction + mixed-page-aware OCR
        #    (even when Docling handled text/tables)
        # ------------------------------------------------------------------
        for page_idx in range(page_count):
            page = doc[page_idx]
            page_no = page_idx + 1
            section = page_sections.get(page_no, "Document Overview")
            digital_text = page_digital_text.get(page_no, "") or page.get_text("text").strip()
            context_hint = f"Section: {section}. Page {page_no}. Nearby text: {digital_text[:300]}"

            # Case A: Nearly-empty / fully scanned page -> full-page OCR
            if len(digital_text) < 40:
                pix = page.get_pixmap(dpi=200, alpha=False)
                page_png = pix.tobytes("png")
                ocr_text = ocr_manager.extract_text_from_bytes(page_png)
                if is_meaningful_novel_ocr(ocr_text, digital_text, min_chars=25):
                    asset_path = asset_store.save_raw_png(doc_id, f"p{page_no}_scanned.png", page_png)
                    elements.append(
                        {
                            "element_id": stable_element_id(doc_id, "text", page_no, order_idx),
                            "element_type": "text",
                            "page_number": page_no,
                            "section": section,
                            "bbox": [0.0, 0.0, round(float(page.rect.width), 2), round(float(page.rect.height), 2)],
                            "content": ocr_text,
                            "summary": "",
                            "asset_path": asset_path,
                            "image_hash": None,
                            "content_hash": sha256_text(ocr_text),
                            "metadata": {"extractor": "paddleocr_fullpage", "ocr_used": True},
                            "order_index": order_idx,
                        }
                    )
                    order_idx += 1
                    digital_text = (digital_text + " " + ocr_text).strip()

            # Case B: Embedded images (runs on BOTH normal pages and MIXED pages!)
            seen_xrefs: set[int] = set()
            for img_idx, img_info in enumerate(page.get_images(full=True)):
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    extracted = doc.extract_image(xref)
                    img_bytes = extracted.get("image")
                    if not img_bytes:
                        continue
                except Exception:
                    continue

                is_junk, reason, img_hash, (w, h) = inspect_image_junk(
                    img_bytes, seen_hashes=seen_image_hashes
                )
                if is_junk:
                    logger.debug("Skipping PDF image p%d#%d (%s)", page_no, img_idx, reason)
                    continue

                rects = page.get_image_rects(xref)
                bbox = (
                    [round(float(v), 2) for v in rects[0]]
                    if rects
                    else None
                )

                # Mixed-page OCR: check embedded image region even when page has digital text!
                ocr_text = ocr_manager.extract_text_from_bytes(img_bytes)
                novel_ocr = is_meaningful_novel_ocr(ocr_text, digital_text, min_chars=25)

                # Save original raw PNG asset
                asset_name = f"p{page_no}_img{img_idx}_{img_hash[:8]}.png"
                asset_path = asset_store.save_png(doc_id, asset_name, img_bytes)
                saved_png_bytes = asset_store.read_bytes(asset_path) or img_bytes

                # Gemini Vision visual understanding (reuses cache by image_hash)
                vision = extract_visual_understanding(
                    saved_png_bytes,
                    image_hash=img_hash,
                    mime_type="image/png",
                    context_hint=context_hint,
                    ocr_text=ocr_text if novel_ocr else "",
                )

                elements.append(
                    {
                        "element_id": stable_element_id(doc_id, vision["element_type"], page_no, order_idx),
                        "element_type": vision["element_type"],
                        "page_number": page_no,
                        "section": section,
                        "bbox": bbox,
                        "content": vision["content"],
                        "summary": vision["summary"],
                        "asset_path": asset_path,
                        "image_hash": img_hash,
                        "content_hash": sha256_text(vision["content"] + img_hash),
                        "metadata": {
                            "extractor": "pymupdf_vision",
                            "width": w,
                            "height": h,
                            "ocr_used": novel_ocr,
                            "vision_analysis": vision.get("vision_analysis", {}),
                            "vision_cached": vision.get("vision_cached", False),
                        },
                        "order_index": order_idx,
                    }
                )
                order_idx += 1

                # Emit a dedicated OCR text element when an embedded scanned region on a mixed page
                # carries substantial text not present in the digital text layer.
                if novel_ocr and len(ocr_text.strip()) >= 80:
                    elements.append(
                        {
                            "element_id": stable_element_id(doc_id, "text", page_no, order_idx),
                            "element_type": "text",
                            "page_number": page_no,
                            "section": section,
                            "bbox": bbox,
                            "content": ocr_text.strip(),
                            "summary": "",
                            "asset_path": asset_path,
                            "image_hash": None,
                            "content_hash": sha256_text(ocr_text.strip()),
                            "metadata": {"extractor": "paddleocr_mixed_region", "ocr_used": True},
                            "order_index": order_idx,
                        }
                    )
                    order_idx += 1

        # Re-sort per page so interleaved Docling/PyMuPDF + image/OCR elements stay deterministic
        for idx, el in enumerate(elements):
            el["order_index"] = idx

        return elements, page_count
    finally:
        doc.close()
