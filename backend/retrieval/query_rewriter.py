"""SQLite sliding-window conversation history -> standalone search query via Gemini Flash."""

from __future__ import annotations

import logging

from backend.config import settings
from backend.llm_client import GeminiConfigError, gemini_client
from backend.storage.sqlite_db import sqlite_db

logger = logging.getLogger(__name__)


def rewrite_with_history(
    question: str,
    session_id: str | None,
    *,
    latest_image_caption: str | None = None,
    latest_source_context: str | None = None,
) -> tuple[str, bool]:
    """Rewrite a follow-up question using SQLite history OR newly added source context.

    When `latest_source_context` or `latest_image_caption` is provided, older chat
    history is intentionally omitted so stale topics/entities from prior uploads
    cannot carry over.

    Returns (standalone_query, was_rewritten).
    Never treats chat history as a factual source.
    """
    cleaned = (question or "").strip()
    if not cleaned:
        return cleaned, False

    source_clean = (latest_source_context or latest_image_caption or "").strip()
    if source_clean:
        try:
            rewritten = gemini_client.rewrite_query(
                cleaned,
                [],
                latest_image_caption=latest_image_caption,
                latest_source_context=latest_source_context,
            )
            if rewritten and rewritten.strip():
                return rewritten.strip(), rewritten.strip().lower() != cleaned.lower()
        except GeminiConfigError:
            pass
        except Exception as exc:
            logger.warning("Latest-source query rewrite failed; using original query: %s", exc)
        return cleaned, False

    if not session_id:
        return cleaned, False

    history = sqlite_db.get_session_messages(session_id, limit=settings.HISTORY_WINDOW)
    if not history:
        return cleaned, False

    # Build clean role/content list (only prior turns)
    slim_history = [
        {"role": m["role"], "content": m["content"]}
        for m in history[-settings.HISTORY_WINDOW :]
        if m.get("content")
    ]
    if not slim_history:
        return cleaned, False

    try:
        rewritten = gemini_client.rewrite_query(cleaned, slim_history)
        if rewritten and rewritten.strip():
            return rewritten.strip(), rewritten.strip().lower() != cleaned.lower()
    except GeminiConfigError:
        pass
    except Exception as exc:
        logger.warning("Query rewrite failed; using original query: %s", exc)

    return cleaned, False


def rewrite_for_weak_evidence(original_question: str, failed_query: str) -> str | None:
    """Single retry query rewrite when reranked evidence is weak."""
    try:
        alt = gemini_client.rewrite_query_for_retry(original_question, failed_query)
        if alt and alt.strip() and alt.strip().lower() != failed_query.strip().lower():
            return alt.strip()
    except Exception as exc:
        logger.warning("Retry query rewrite failed: %s", exc)
    return None
