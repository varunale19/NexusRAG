"""Office & text/data parsers: DOCX, XLSX, CSV, TXT, and Markdown."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

from backend.ingestion.chart_extractor import extract_visual_understanding, inspect_image_junk
from backend.ingestion.hasher import sha256_text, stable_element_id
from backend.ingestion.ocr import ocr_manager
from backend.ingestion.table_extractor import (
    build_table_summary,
    dataframe_to_markdown,
    extract_units_from_headers,
    parse_markdown_table_string,
    rows_to_markdown,
)
from backend.storage.asset_store import asset_store

logger = logging.getLogger(__name__)


def _read_text_safe(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return file_path.read_text(encoding="latin-1", errors="replace")


# ----------------------------------------------------------------------
# DOCX (python-docx)
# ----------------------------------------------------------------------
def parse_docx(file_path: Path, doc_id: str) -> tuple[list[dict[str, Any]], int]:
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(file_path))
    elements: list[dict[str, Any]] = []
    order_idx = 0
    current_section = "Document Overview"
    page_est = 1
    chars_on_page = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = (para.text or "").strip()
            if not text:
                continue
            style_name = (para.style.name if para.style else "") or ""
            is_heading = style_name.lower().startswith("heading") or style_name.lower() == "title"
            if is_heading:
                current_section = text[:140]
            chars_on_page += len(text)
            if chars_on_page > 2800:
                page_est += 1
                chars_on_page = len(text)

            elements.append(
                {
                    "element_id": stable_element_id(doc_id, "text", page_est, order_idx),
                    "element_type": "text",
                    "page_number": page_est,
                    "section": current_section,
                    "bbox": None,
                    "content": text,
                    "summary": "",
                    "asset_path": None,
                    "image_hash": None,
                    "content_hash": sha256_text(text),
                    "metadata": {"extractor": "python-docx", "style": style_name, "is_heading": is_heading},
                    "order_index": order_idx,
                }
            )
            order_idx += 1

        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            raw_rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            md_table, headers, data_rows = rows_to_markdown(raw_rows)
            if not md_table:
                continue
            summary = build_table_summary(
                headers=headers,
                data_rows=data_rows,
                section=current_section,
            )
            elements.append(
                {
                    "element_id": stable_element_id(doc_id, "table", page_est, order_idx),
                    "element_type": "table",
                    "page_number": page_est,
                    "section": current_section,
                    "bbox": None,
                    "content": md_table,
                    "summary": summary,
                    "asset_path": None,
                    "image_hash": None,
                    "content_hash": sha256_text(md_table),
                    "metadata": {
                        "extractor": "python-docx",
                        "table_headers": headers,
                        "units": extract_units_from_headers(headers),
                        "row_count": len(data_rows),
                    },
                    "order_index": order_idx,
                }
            )
            order_idx += 1

    # Extract embedded images from DOCX relationships
    seen_hashes: set[str] = set()
    img_counter = 0
    for rel in doc.part.rels.values():
        if "image" not in str(rel.reltype).lower():
            continue
        try:
            img_bytes = rel.target_part.blob
        except Exception:
            continue
        is_junk, reason, img_hash, (w, h) = inspect_image_junk(img_bytes, seen_hashes=seen_hashes)
        if is_junk:
            logger.debug("Skipping DOCX image (%s)", reason)
            continue
        img_counter += 1
        asset_path = asset_store.save_png(doc_id, f"docx_img{img_counter}_{img_hash[:8]}.png", img_bytes)
        png_bytes = asset_store.read_bytes(asset_path) or img_bytes
        ocr_text = ocr_manager.extract_text_from_bytes(png_bytes)
        vision = extract_visual_understanding(
            png_bytes,
            image_hash=img_hash,
            mime_type="image/png",
            context_hint=f"DOCX file {file_path.name}",
            ocr_text=ocr_text,
        )
        elements.append(
            {
                "element_id": stable_element_id(doc_id, vision["element_type"], 1, order_idx),
                "element_type": vision["element_type"],
                "page_number": 1,
                "section": current_section,
                "bbox": None,
                "content": vision["content"],
                "summary": vision["summary"],
                "asset_path": asset_path,
                "image_hash": img_hash,
                "content_hash": sha256_text(vision["content"] + img_hash),
                "metadata": {
                    "extractor": "python-docx_vision",
                    "width": w,
                    "height": h,
                    "vision_analysis": vision.get("vision_analysis", {}),
                },
                "order_index": order_idx,
            }
        )
        order_idx += 1

    return elements, max(page_est, 1)


# ----------------------------------------------------------------------
# XLSX (openpyxl + pandas) — preserves sheet names, headers, units
# ----------------------------------------------------------------------
def parse_xlsx(file_path: Path, doc_id: str) -> tuple[list[dict[str, Any]], int]:
    import openpyxl

    wb = openpyxl.load_workbook(str(file_path), data_only=True, read_only=True)
    elements: list[dict[str, Any]] = []
    order_idx = 0
    sheet_names = wb.sheetnames

    try:
        for s_idx, sheet_name in enumerate(sheet_names, start=1):
            ws = wb[sheet_name]
            all_rows: list[list[Any]] = []
            for row in ws.iter_rows(values_only=True):
                all_rows.append(list(row))

            # Trim fully empty rows
            non_empty = [(i, r) for i, r in enumerate(all_rows) if any(v is not None and str(v).strip() for v in r)]
            if not non_empty:
                continue

            # Detect leading note/title rows before actual multi-column table header
            notes: list[str] = []
            table_start = 0
            for pos, (_, r) in enumerate(non_empty[:5]):
                filled = [str(v).strip() for v in r if v is not None and str(v).strip()]
                if len(filled) == 1 and pos < len(non_empty) - 1:
                    notes.append(filled[0])
                    table_start = pos + 1
                else:
                    break

            table_rows = [r for _, r in non_empty[table_start:]]
            md_table, headers, data_rows = rows_to_markdown(table_rows)
            if not md_table:
                continue

            notes_str = " | ".join(notes)
            units = extract_units_from_headers(headers, notes_str)
            if notes_str:
                elements.append(
                    {
                        "element_id": stable_element_id(doc_id, "text", s_idx, order_idx),
                        "element_type": "text",
                        "page_number": s_idx,
                        "section": f"Sheet: {sheet_name}",
                        "bbox": None,
                        "content": f"Sheet '{sheet_name}' notes: {notes_str}",
                        "summary": "",
                        "asset_path": None,
                        "image_hash": None,
                        "content_hash": sha256_text(f"{sheet_name}:{notes_str}"),
                        "metadata": {"extractor": "openpyxl", "sheet_name": sheet_name},
                        "order_index": order_idx,
                    }
                )
                order_idx += 1

            summary = build_table_summary(
                headers=headers,
                data_rows=data_rows,
                title=f"Workbook sheet '{sheet_name}'",
                sheet_name=sheet_name,
                units=units,
                notes=notes_str,
            )
            elements.append(
                {
                    "element_id": stable_element_id(doc_id, "table", s_idx, order_idx),
                    "element_type": "table",
                    "page_number": s_idx,
                    "section": f"Sheet: {sheet_name}",
                    "bbox": None,
                    "content": md_table,
                    "summary": summary,
                    "asset_path": None,
                    "image_hash": None,
                    "content_hash": sha256_text(f"{sheet_name}:{md_table}"),
                    "metadata": {
                        "extractor": "openpyxl",
                        "sheet_name": sheet_name,
                        "table_headers": headers,
                        "units": units,
                        "row_count": len(data_rows),
                    },
                    "order_index": order_idx,
                }
            )
            order_idx += 1
    finally:
        wb.close()

    return elements, max(len(sheet_names), 1)


# ----------------------------------------------------------------------
# CSV (pandas)
# ----------------------------------------------------------------------
def parse_csv(file_path: Path, doc_id: str) -> tuple[list[dict[str, Any]], int]:
    try:
        df = pd.read_csv(str(file_path), sep=None, engine="python", encoding="utf-8")
    except Exception:
        df = pd.read_csv(str(file_path), encoding="latin-1")

    md_table, headers, data_rows = dataframe_to_markdown(df)
    if not md_table:
        return [], 1

    units = extract_units_from_headers(headers)
    summary = build_table_summary(
        headers=headers,
        data_rows=data_rows,
        title=file_path.stem,
        section=file_path.stem,
        units=units,
    )
    element = {
        "element_id": stable_element_id(doc_id, "table", 1, 0),
        "element_type": "table",
        "page_number": 1,
        "section": file_path.stem,
        "bbox": None,
        "content": md_table,
        "summary": summary,
        "asset_path": None,
        "image_hash": None,
        "content_hash": sha256_text(md_table),
        "metadata": {
            "extractor": "pandas_csv",
            "table_headers": headers,
            "units": units,
            "row_count": len(data_rows),
        },
        "order_index": 0,
    }
    return [element], 1


# ----------------------------------------------------------------------
# TXT / Markdown (heading-aware + embedded Markdown table separation)
# ----------------------------------------------------------------------
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


def parse_text_or_markdown(file_path: Path, doc_id: str, is_markdown: bool = False) -> tuple[list[dict[str, Any]], int]:
    raw = _read_text_safe(file_path)
    lines = raw.splitlines()
    elements: list[dict[str, Any]] = []
    order_idx = 0
    current_section = file_path.stem
    text_buf: list[str] = []
    table_buf: list[str] = []

    def _flush_text() -> None:
        nonlocal order_idx
        content = "\n".join(text_buf).strip()
        text_buf.clear()
        if not content:
            return
        elements.append(
            {
                "element_id": stable_element_id(doc_id, "text", 1, order_idx),
                "element_type": "text",
                "page_number": 1,
                "section": current_section,
                "bbox": None,
                "content": content,
                "summary": "",
                "asset_path": None,
                "image_hash": None,
                "content_hash": sha256_text(content),
                "metadata": {"extractor": "markdown" if is_markdown else "text"},
                "order_index": order_idx,
            }
        )
        order_idx += 1

    def _flush_table() -> None:
        nonlocal order_idx
        md_table = "\n".join(table_buf).strip()
        table_buf.clear()
        if not md_table:
            return
        headers, data_rows = parse_markdown_table_string(md_table)
        if not headers:
            text_buf.append(md_table)
            _flush_text()
            return
        summary = build_table_summary(
            headers=headers,
            data_rows=data_rows,
            section=current_section,
        )
        elements.append(
            {
                "element_id": stable_element_id(doc_id, "table", 1, order_idx),
                "element_type": "table",
                "page_number": 1,
                "section": current_section,
                "bbox": None,
                "content": md_table,
                "summary": summary,
                "asset_path": None,
                "image_hash": None,
                "content_hash": sha256_text(md_table),
                "metadata": {
                    "extractor": "markdown_table",
                    "table_headers": headers,
                    "units": extract_units_from_headers(headers),
                    "row_count": len(data_rows),
                },
                "order_index": order_idx,
            }
        )
        order_idx += 1

    for line in lines:
        stripped = line.strip()
        if is_markdown and stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            if text_buf:
                _flush_text()
            table_buf.append(stripped)
            continue
        elif table_buf:
            _flush_table()

        h_match = _MD_HEADING_RE.match(stripped) if is_markdown else None
        if h_match:
            _flush_text()
            current_section = h_match.group(2).strip()[:140]
            elements.append(
                {
                    "element_id": stable_element_id(doc_id, "text", 1, order_idx),
                    "element_type": "text",
                    "page_number": 1,
                    "section": current_section,
                    "bbox": None,
                    "content": stripped,
                    "summary": "",
                    "asset_path": None,
                    "image_hash": None,
                    "content_hash": sha256_text(stripped),
                    "metadata": {"extractor": "markdown", "is_heading": True},
                    "order_index": order_idx,
                }
            )
            order_idx += 1
        elif not stripped:
            if len("\n".join(text_buf)) > 1500:
                _flush_text()
            else:
                text_buf.append("")
        else:
            text_buf.append(line)

    if table_buf:
        _flush_table()
    if text_buf:
        _flush_text()

    return elements, 1
