"""Local BAAI/bge-reranker-base cross-encoder reranker with threshold gate.

Important engineering rules:
- Treat reranker scores strictly as ranking signals, NOT calibrated probabilities.
- For tables, pass the compact 2-3 line summary + column headers so bge-reranker-base's
  512-token limit never truncates large tables.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from backend.config import settings

logger = logging.getLogger(__name__)


class BGEReranker:
    """Lazy-loaded singleton wrapper for BAAI/bge-reranker-base."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.RERANKER_MODEL
        self._model: Any = None
        self._lock = threading.Lock()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from sentence_transformers import CrossEncoder

            logger.info("Loading local reranker model: %s", self.model_name)
            self._model = CrossEncoder(self.model_name, max_length=512)
            return self._model

    def _text_for_rerank(self, candidate: dict[str, Any]) -> str:
        """Use compact summary for tables/visuals to avoid 512-token truncation."""
        meta = candidate.get("metadata") or {}
        el_type = (meta.get("element_type") or "").lower()
        if el_type == "table":
            summary = (meta.get("summary") or candidate.get("text") or "").strip()
            prefix = f"[Doc: {meta.get('filename', '')} | Section: {meta.get('section', '')} | Page: {meta.get('page_number', 1)} | Table]"
            return f"{prefix}\n{summary}"[:1600]
        if el_type in {"image", "chart", "diagram", "table_image", "photo", "figure"}:
            summary = (meta.get("summary") or candidate.get("text") or "").strip()
            prefix = f"[Doc: {meta.get('filename', '')} | Section: {meta.get('section', '')} | Page: {meta.get('page_number', 1)} | {el_type}]"
            return f"{prefix}\n{summary}"[:1600]
        return (candidate.get("text") or "")[:1600]

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Rerank candidates and return (top_candidates, is_weak_evidence).

        Scores are raw cross-encoder logits used strictly as ranking signals.
        """
        if not candidates:
            return [], True

        limit = top_k or settings.RERANK_TOP_K
        gate = threshold if threshold is not None else settings.RERANK_THRESHOLD

        try:
            model = self._get_model()
            pairs = [(query, self._text_for_rerank(c)) for c in candidates]
            scores = model.predict(pairs, show_progress_bar=False)
            scored: list[dict[str, Any]] = []
            for c, s in zip(candidates, scores):
                item = dict(c)
                item["rerank_score"] = float(s)
                scored.append(item)
        except Exception as exc:
            logger.warning("BGE reranker failed (%s); falling back to RRF rank ordering.", exc)
            fallback = []
            for c in candidates:
                item = dict(c)
                item["rerank_score"] = float(c.get("rrf_score", 0.0))
                fallback.append(item)
            fallback.sort(key=lambda x: x["rerank_score"], reverse=True)
            return fallback[:limit], False

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        top_score = scored[0]["rerank_score"]
        is_weak = top_score < gate

        # Keep top results; if evidence is strong, also preserve top cross-modal linked support
        selected = scored[:limit]
        return selected, is_weak

    @property
    def is_loaded(self) -> bool:
        return self._model is not None


bge_reranker = BGEReranker()
