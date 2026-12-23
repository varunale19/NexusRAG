"""Image junk filtering and Gemini Vision chart/diagram extraction.

Filters out:
- Images smaller than MIN_IMAGE_WIDTH x MIN_IMAGE_HEIGHT (default 100x100 px)
- Extreme aspect-ratio decorative dividers/banners
- Uniform/blank/solid-color images (near-zero pixel std dev)
- Duplicate image SHA-256 hashes (before calling Gemini Vision)
"""

from __future__ import annotations

import io
import logging
from typing import Any

import numpy as np
from PIL import Image

from backend.config import settings
from backend.ingestion.hasher import sha256_bytes
from backend.llm_client import GeminiConfigError, gemini_client
from backend.storage.sqlite_db import sqlite_db

logger = logging.getLogger(__name__)


def inspect_image_junk(
    image_bytes: bytes,
    *,
    seen_hashes: set[str] | None = None,
    min_width: int | None = None,
    min_height: int | None = None,
) -> tuple[bool, str, str, tuple[int, int]]:
    """Return (is_junk, reason, image_hash, (width, height))."""
    img_hash = sha256_bytes(image_bytes)
    min_w = min_width if min_width is not None else settings.MIN_IMAGE_WIDTH
    min_h = min_height if min_height is not None else settings.MIN_IMAGE_HEIGHT

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            if width < min_w or height < min_h:
                return True, f"too_small_{width}x{height}", img_hash, (width, height)

            aspect = max(width / max(height, 1), height / max(width, 1))
            if aspect > 8.0 and min(width, height) < 180:
                return True, f"banner_or_divider_aspect_{aspect:.1f}", img_hash, (width, height)

            # Check for blank / solid-color decorative rectangles
            thumb = img.convert("L").resize((64, 64))
            arr = np.asarray(thumb, dtype=np.float32)
            std = float(arr.std())
            if std < 3.5:
                return True, f"uniform_low_variance_{std:.2f}", img_hash, (width, height)
    except Exception as exc:
        return True, f"invalid_image:{exc}", img_hash, (0, 0)

    if seen_hashes is not None:
        if img_hash in seen_hashes:
            return True, "duplicate_image_hash", img_hash, (width, height)
        seen_hashes.add(img_hash)

    return False, "", img_hash, (width, height)


def format_vision_description(analysis: dict[str, Any], ocr_text: str = "") -> tuple[str, str]:
    """Turn structured Gemini Vision JSON into (rich_text, compact_summary)."""
    el_type = str(analysis.get("element_type") or "figure").strip()
    title = str(analysis.get("title") or "").strip()
    summary = str(analysis.get("summary") or "").strip()
    axes = analysis.get("axes") if isinstance(analysis.get("axes"), dict) else {}
    units = [str(u) for u in (analysis.get("units") or []) if u]
    trends = [str(t) for t in (analysis.get("trends") or []) if t]
    key_values = [str(v) for v in (analysis.get("key_values") or []) if v]
    entities = [str(e) for e in (analysis.get("entities") or []) if e]
    relationships = [str(r) for r in (analysis.get("relationships") or []) if r]
    labels = [str(lb) for lb in (analysis.get("visible_labels") or []) if lb]

    lines: list[str] = []
    if title:
        lines.append(f"Visual ({el_type}): {title}")
    else:
        lines.append(f"Visual Type: {el_type}")

    if summary:
        lines.append(f"Summary: {summary}")
    if axes.get("x") or axes.get("y"):
        ax_parts = []
        if axes.get("x"):
            ax_parts.append(f"X-axis: {axes['x']}")
        if axes.get("y"):
            ax_parts.append(f"Y-axis: {axes['y']}")
        lines.append("Axes: " + "; ".join(ax_parts))
    if units:
        lines.append("Units: " + ", ".join(units))
    if trends:
        lines.append("Trends: " + "; ".join(trends))
    if key_values:
        lines.append("Key Values: " + "; ".join(key_values))
    if entities:
        lines.append("Entities: " + ", ".join(entities))
    if relationships:
        lines.append("Relationships: " + "; ".join(relationships))
    if labels:
        lines.append("Labels: " + ", ".join(labels[:25]))
    if ocr_text and ocr_text.strip():
        lines.append("Extracted Image Text (OCR): " + ocr_text.strip()[:800])

    rich_text = "\n".join(lines).strip()
    compact = f"{el_type.capitalize()}: {title or 'Untitled'}. {summary}"[:450].strip()
    return rich_text, compact


def extract_visual_understanding(
    image_bytes: bytes,
    *,
    image_hash: str,
    mime_type: str = "image/png",
    context_hint: str = "",
    ocr_text: str = "",
) -> dict[str, Any]:
    """Run Gemini Vision on an image, reusing cached results for identical hashes."""
    cached = sqlite_db.find_cached_vision_by_image_hash(image_hash)
    if cached:
        logger.debug("Reusing cached Vision analysis for image hash %s", image_hash[:10])
        return {
            "element_type": cached["element_type"],
            "content": cached["content"],
            "summary": cached["summary"],
            "vision_analysis": cached["vision_analysis"],
            "vision_cached": True,
        }

    try:
        analysis = gemini_client.analyze_image(
            image_bytes=image_bytes,
            mime_type=mime_type,
            context_hint=context_hint,
        )
        el_type = str(analysis.get("element_type") or "figure").lower()
        if el_type not in {"chart", "diagram", "table_image", "photo", "figure", "image"}:
            el_type = "figure"
        rich_text, compact = format_vision_description(analysis, ocr_text=ocr_text)
        return {
            "element_type": el_type,
            "content": rich_text,
            "summary": compact,
            "vision_analysis": analysis,
            "vision_cached": False,
        }
    except GeminiConfigError as exc:
        logger.warning("Gemini Vision skipped (not configured): %s", exc)
        fallback = ocr_text.strip() or "Visual asset extracted (configure GEMINI_API_KEY for visual analysis)."
        return {
            "element_type": "image",
            "content": fallback,
            "summary": fallback[:300],
            "vision_analysis": {},
            "vision_error": str(exc),
            "vision_cached": False,
        }
    except Exception as exc:
        logger.warning("Gemini Vision failed for image %s: %s", image_hash[:10], exc)
        fallback = ocr_text.strip() or f"Visual asset extracted (Vision API error: {exc})."
        return {
            "element_type": "image",
            "content": fallback,
            "summary": fallback[:300],
            "vision_analysis": {},
            "vision_error": str(exc),
            "vision_cached": False,
        }
