"""Mixed-page-aware PaddleOCR wrapper.

Triggers PaddleOCR on:
1. Standalone scanned pages (no/minimal digital text)
2. Embedded image regions on MIXED pages that already contain normal digital text
3. Standalone images (supplementary label/text capture alongside Gemini Vision)

Lazy-loads PaddleOCR on first use so server startup remains fast.
"""

from __future__ import annotations

import io
import logging
import re
import threading
from typing import Any

import numpy as np
from PIL import Image

from backend.config import settings

logger = logging.getLogger(__name__)


class PaddleOCRManager:
    """Thread-safe lazy singleton wrapper for PaddleOCR."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ocr: Any = None
        self._init_failed: bool = False

    def _get_ocr(self) -> Any:
        if not settings.ENABLE_OCR or self._init_failed:
            return None
        with self._lock:
            if self._ocr is not None:
                return self._ocr
            try:
                from paddleocr import PaddleOCR

                # PaddleOCR 3.x first, fallback to 2.x kwargs
                try:
                    self._ocr = PaddleOCR(
                        use_textline_orientation=True,
                        lang=settings.OCR_LANG,
                    )
                except (TypeError, ValueError):
                    self._ocr = PaddleOCR(
                        use_angle_cls=True,
                        lang=settings.OCR_LANG,
                        show_log=False,
                    )
                logger.info("PaddleOCR initialized (lang=%s)", settings.OCR_LANG)
                return self._ocr
            except Exception as exc:
                logger.warning("PaddleOCR unavailable (%s). OCR will be skipped.", exc)
                self._init_failed = True
                return None

    def extract_text_from_bytes(self, image_bytes: bytes, min_conf: float = 0.55) -> str:
        """Run OCR on image bytes and return cleaned reading-order text."""
        ocr = self._get_ocr()
        if ocr is None or not image_bytes:
            return ""
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                rgb = img.convert("RGB")
                arr = np.asarray(rgb)
        except Exception as exc:
            logger.debug("Failed to decode image for OCR: %s", exc)
            return ""

        try:
            raw_result = ocr.ocr(arr)
        except (TypeError, ValueError):
            try:
                raw_result = ocr.ocr(arr, cls=True)
            except Exception as exc:
                logger.debug("PaddleOCR call failed: %s", exc)
                return ""
        except Exception as exc:
            logger.debug("PaddleOCR call failed: %s", exc)
            return ""

        return _parse_ocr_output(raw_result, min_conf=min_conf)


def _parse_ocr_output(raw_result: Any, min_conf: float = 0.55) -> str:
    if not raw_result:
        return ""
    lines: list[tuple[float, float, str]] = []

    # Handle PaddleOCR 3.x dict-like result objects
    first = raw_result[0] if isinstance(raw_result, list) and raw_result else raw_result
    if hasattr(first, "get") and "rec_texts" in first:
        texts = first.get("rec_texts") or []
        scores = first.get("rec_scores") or [1.0] * len(texts)
        for text, score in zip(texts, scores):
            if text and float(score) >= min_conf:
                lines.append((float(len(lines)), 0.0, str(text).strip()))
        return "\n".join(item[2] for item in lines if item[2]).strip()

    # Handle PaddleOCR 2.x list of [box, (text, conf)]
    page_items = (
        raw_result[0]
        if isinstance(raw_result, list) and len(raw_result) == 1 and isinstance(raw_result[0], list)
        else raw_result
    )
    if not isinstance(page_items, list):
        return ""

    for entry in page_items:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        box, rec = entry[0], entry[1]
        if not isinstance(rec, (list, tuple)) or len(rec) < 2:
            continue
        text, conf = str(rec[0]).strip(), float(rec[1])
        if not text or conf < min_conf:
            continue
        y_top = 0.0
        x_left = 0.0
        try:
            y_top = min(pt[1] for pt in box)
            x_left = min(pt[0] for pt in box)
        except Exception:
            pass
        lines.append((y_top, x_left, text))

    lines.sort(key=lambda t: (round(t[0] / 12.0), t[1]))
    return " ".join(t[2] for t in lines).strip()


def is_meaningful_novel_ocr(ocr_text: str, existing_page_text: str, min_chars: int = 20) -> bool:
    """Return True if OCR text contains substantive words missing from digital text layer."""
    cleaned = re.sub(r"\s+", " ", (ocr_text or "")).strip()
    if len(cleaned) < min_chars:
        return False
    ocr_words = set(re.findall(r"[a-z0-9]{3,}", cleaned.lower()))
    if len(ocr_words) < 3:
        return False
    if not existing_page_text:
        return True
    page_words = set(re.findall(r"[a-z0-9]{3,}", existing_page_text.lower()))
    novel_words = ocr_words - page_words
    novel_ratio = len(novel_words) / max(len(ocr_words), 1)
    return novel_ratio >= 0.35 and len(novel_words) >= 3


ocr_manager = PaddleOCRManager()