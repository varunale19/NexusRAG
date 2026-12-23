"""Direct image parser for PNG/JPG/JPEG uploads with junk filter, OCR & Gemini Vision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.ingestion.chart_extractor import extract_visual_understanding, inspect_image_junk
from backend.ingestion.hasher import sha256_text, stable_element_id
from backend.ingestion.ocr import ocr_manager
from backend.storage.asset_store import asset_store


def parse_image_file(file_path: Path, doc_id: str) -> tuple[list[dict[str, Any]], int]:
    """Parse a standalone PNG, JPG, or JPEG image."""
    raw_bytes = file_path.read_bytes()
    is_junk, reason, img_hash, (w, h) = inspect_image_junk(
        raw_bytes,
        min_width=40,
        min_height=40,
    )
    if is_junk and not reason.startswith("uniform"):
        raise ValueError(f"Image '{file_path.name}' rejected by quality filter: {reason}")

    asset_path = asset_store.save_png(doc_id, f"img_{img_hash[:10]}.png", raw_bytes)
    png_bytes = asset_store.read_bytes(asset_path) or raw_bytes

    # Supplementary OCR for crisp printed labels/numbers + Gemini Vision for meaning
    ocr_text = ocr_manager.extract_text_from_bytes(png_bytes)
    vision = extract_visual_understanding(
        png_bytes,
        image_hash=img_hash,
        mime_type="image/png",
        context_hint=f"Standalone uploaded image file: {file_path.name}",
        ocr_text=ocr_text,
    )

    element = {
        "element_id": stable_element_id(doc_id, vision["element_type"], 1, 0),
        "element_type": vision["element_type"],
        "page_number": 1,
        "section": file_path.stem,
        "bbox": [0.0, 0.0, float(w), float(h)],
        "content": vision["content"],
        "summary": vision["summary"],
        "asset_path": asset_path,
        "image_hash": img_hash,
        "content_hash": sha256_text(vision["content"] + img_hash),
        "metadata": {
            "extractor": "image_parser",
            "width": w,
            "height": h,
            "ocr_used": bool(ocr_text.strip()),
            "vision_analysis": vision.get("vision_analysis", {}),
            "vision_cached": vision.get("vision_cached", False),
        },
        "order_index": 0,
    }
    return [element], 1
