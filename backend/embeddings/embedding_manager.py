"""Local BAAI/bge-base-en-v1.5 embedding manager (shared vector space across all 3 collections)."""

from __future__ import annotations

import logging
import threading
from typing import Any

from backend.config import settings

logger = logging.getLogger(__name__)

# Standard BGE retrieval instruction applied ONLY to queries, never passages.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingManager:
    """Lazy-loaded singleton wrapper for SentenceTransformer BGE embeddings."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self._model: Any = None
        self._lock = threading.Lock()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from sentence_transformers import SentenceTransformer

            logger.info("Loading local embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            return self._model

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vecs = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vecs]

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        prefixed = query if query.startswith(BGE_QUERY_PREFIX) else f"{BGE_QUERY_PREFIX}{query}"
        vec = model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vec.tolist()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None


embedding_manager = EmbeddingManager()
