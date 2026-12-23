"""SHA-256 hashing helpers for files, images, and incremental chunks."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """Normalized SHA-256 content hash so trivial whitespace changes don't churn embeddings."""
    normalized = re.sub(r"\s+", " ", (text or "").strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def stable_chunk_id(doc_id: str, collection_name: str, content_hash: str, ordinal: int = 0) -> str:
    raw = f"{doc_id}:{collection_name}:{content_hash}:{ordinal}"
    return f"chk_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def stable_element_id(doc_id: str, element_type: str, page_number: int, order_index: int) -> str:
    raw = f"{doc_id}:{element_type}:{page_number}:{order_index}"
    return f"el_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:14]}"
