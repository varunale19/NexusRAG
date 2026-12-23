"""Single persistent ChromaDB instance (3 collections) strictly synced with BM25 on disk.

Collections:
- text_collection
- table_collection
- image_collection

Every add/update/delete goes through a single shared sync helper protected by
an RLock, persisting BM25 atomically to disk so ChromaDB and BM25 never drift.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
import threading
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Plus

from backend.config import settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\$?[a-z0-9]+(?:[._/%-][a-z0-9]+)*%?")


def bm25_tokenize(text: str) -> list[str]:
    """Tokenizer preserving words, numbers, percentages, decimals, and identifiers."""
    if not text:
        return []
    lowered = text.lower()
    raw_tokens = _TOKEN_RE.findall(lowered)
    tokens: list[str] = []
    for tok in raw_tokens:
        clean = tok.replace(",", "")
        tokens.append(clean)
        if clean.startswith("$") and len(clean) > 1:
            tokens.append(clean[1:])
        # Also split compound identifiers on _ or - for better recall
        if "_" in clean or "-" in clean:
            parts = [p for p in re.split(r"[_-]+", clean) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


def sanitize_chroma_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """ChromaDB metadata values must be str, int, float, or bool (never None/list/dict)."""
    out: dict[str, str | int | float | bool] = {}
    for k, v in meta.items():
        if v is None:
            continue
        if isinstance(v, (bool, int, float, str)):
            out[k] = v
        elif isinstance(v, (list, dict)):
            out[k] = json.dumps(v)
        else:
            out[k] = str(v)
    return out


class ChromaBM25Store:
    """Unified ChromaDB + persisted BM25 index manager."""

    def __init__(
        self,
        chroma_dir: Path | None = None,
        bm25_path: Path | None = None,
    ) -> None:
        self.chroma_dir = Path(chroma_dir or settings.CHROMA_DIR).resolve()
        self.bm25_path = Path(bm25_path or settings.BM25_INDEX_PATH).resolve()
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.bm25_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._client: Any = None
        self._collections: dict[str, Any] = {}

        # Per-collection BM25 entries: chunk_id -> {"doc_id", "text", "tokens", "metadata"}
        self._bm25_entries: dict[str, dict[str, dict[str, Any]]] = {
            name: {} for name in settings.ALL_COLLECTIONS
        }
        # Cached BM25Plus objects + aligned chunk_id lists
        self._bm25_models: dict[str, tuple[list[str], BM25Plus | None]] = {}
        self._load_bm25_from_disk()

    def _ensure_chroma(self) -> None:
        if self._client is not None:
            return
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self._client = chromadb.PersistentClient(
            path=str(self.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        for name in settings.ALL_COLLECTIONS:
            self._collections[name] = self._client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )

    def get_collection(self, collection_name: str) -> Any:
        if collection_name not in settings.ALL_COLLECTIONS:
            raise ValueError(f"Unknown collection: {collection_name}")
        with self._lock:
            self._ensure_chroma()
            return self._collections[collection_name]

    # ------------------------------------------------------------------
    # BM25 disk persistence (atomic write)
    # ------------------------------------------------------------------
    def _load_bm25_from_disk(self) -> None:
        with self._lock:
            if not self.bm25_path.exists():
                self._rebuild_all_bm25_models()
                return
            try:
                with open(self.bm25_path, "rb") as fh:
                    payload = pickle.load(fh)
                if isinstance(payload, dict):
                    for name in settings.ALL_COLLECTIONS:
                        col_data = payload.get(name, {})
                        if isinstance(col_data, dict):
                            self._bm25_entries[name] = col_data
            except Exception as exc:
                logger.warning("Failed to load BM25 index from %s: %s. Rebuilding empty.", self.bm25_path, exc)
                self._bm25_entries = {name: {} for name in settings.ALL_COLLECTIONS}
            self._rebuild_all_bm25_models()

    def _save_bm25_to_disk(self) -> None:
        tmp_path = self.bm25_path.with_suffix(".pkl.tmp")
        with open(tmp_path, "wb") as fh:
            pickle.dump(self._bm25_entries, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, self.bm25_path)

    def _rebuild_bm25_model(self, collection_name: str) -> None:
        entries = self._bm25_entries[collection_name]
        chunk_ids = list(entries.keys())
        if not chunk_ids:
            self._bm25_models[collection_name] = ([], None)
            return
        corpus = [entries[cid]["tokens"] or ["_empty_"] for cid in chunk_ids]
        self._bm25_models[collection_name] = (chunk_ids, BM25Plus(corpus))

    def _rebuild_all_bm25_models(self) -> None:
        for name in settings.ALL_COLLECTIONS:
            self._rebuild_bm25_model(name)

    # ------------------------------------------------------------------
    # Single Shared Sync Helpers (ChromaDB + BM25 never drift)
    # ------------------------------------------------------------------
    def sync_upsert(
        self,
        collection_name: str,
        records: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> int:
        """Atomically upsert records into BOTH ChromaDB and BM25 index.

        Each record requires: chunk_id, doc_id, embed_text, bm25_text, metadata.
        """
        if not records:
            return 0
        if len(records) != len(embeddings):
            raise ValueError("records and embeddings length mismatch.")

        with self._lock:
            col = self.get_collection(collection_name)
            ids = [r["chunk_id"] for r in records]
            docs = [r.get("embed_text", "") for r in records]
            metas = [sanitize_chroma_metadata(r.get("metadata", {})) for r in records]

            col.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=docs,
                metadatas=metas,
            )

            col_entries = self._bm25_entries[collection_name]
            for r, clean_meta in zip(records, metas):
                bm25_text = r.get("bm25_text") or r.get("embed_text", "")
                col_entries[r["chunk_id"]] = {
                    "doc_id": r["doc_id"],
                    "text": bm25_text,
                    "tokens": bm25_tokenize(bm25_text),
                    "metadata": clean_meta,
                }

            self._rebuild_bm25_model(collection_name)
            self._save_bm25_to_disk()
            return len(records)

    def sync_delete_chunks(self, collection_name: str, chunk_ids: list[str]) -> int:
        """Atomically delete chunk IDs from BOTH ChromaDB and BM25 index."""
        if not chunk_ids:
            return 0
        with self._lock:
            col = self.get_collection(collection_name)
            col.delete(ids=chunk_ids)

            col_entries = self._bm25_entries[collection_name]
            removed = 0
            for cid in chunk_ids:
                if col_entries.pop(cid, None) is not None:
                    removed += 1

            self._rebuild_bm25_model(collection_name)
            self._save_bm25_to_disk()
            return removed

    def sync_delete_document(self, doc_id: str) -> dict[str, int]:
        """Wipe a document from ALL 3 ChromaDB collections and BM25 indices."""
        counts: dict[str, int] = {}
        with self._lock:
            self._ensure_chroma()
            for name in settings.ALL_COLLECTIONS:
                col = self._collections[name]
                existing = col.get(where={"doc_id": doc_id}, include=[])
                chroma_ids = existing.get("ids") or []
                if chroma_ids:
                    col.delete(ids=chroma_ids)

                col_entries = self._bm25_entries[name]
                bm25_ids = [cid for cid, entry in col_entries.items() if entry.get("doc_id") == doc_id]
                for cid in bm25_ids:
                    col_entries.pop(cid, None)

                self._rebuild_bm25_model(name)
                counts[name] = max(len(chroma_ids), len(bm25_ids))

            self._save_bm25_to_disk()
        return counts

    def sync_update_metadata(self, collection_name: str, chunk_id: str, metadata: dict[str, Any]) -> None:
        """Update metadata in both ChromaDB and BM25 (used when linking related_elements)."""
        clean_meta = sanitize_chroma_metadata(metadata)
        with self._lock:
            col = self.get_collection(collection_name)
            existing = col.get(ids=[chunk_id], include=["metadatas"])
            if not existing.get("ids"):
                return
            col.update(ids=[chunk_id], metadatas=[clean_meta])
            if chunk_id in self._bm25_entries[collection_name]:
                self._bm25_entries[collection_name][chunk_id]["metadata"] = clean_meta
                self._save_bm25_to_disk()

    def verify_sync(self, doc_id: str | None = None) -> dict[str, Any]:
        """Verify ChromaDB and BM25 contain identical chunk ID sets."""
        report: dict[str, Any] = {"in_sync": True, "collections": {}}
        with self._lock:
            self._ensure_chroma()
            for name in settings.ALL_COLLECTIONS:
                col = self._collections[name]
                if doc_id is not None:
                    res = col.get(where={"doc_id": doc_id}, include=[])
                    chroma_ids = set(res.get("ids") or [])
                    bm25_ids = {
                        cid for cid, entry in self._bm25_entries[name].items() if entry.get("doc_id") == doc_id
                    }
                else:
                    res = col.get(include=[])
                    chroma_ids = set(res.get("ids") or [])
                    bm25_ids = set(self._bm25_entries[name].keys())

                only_chroma = sorted(chroma_ids - bm25_ids)
                only_bm25 = sorted(bm25_ids - chroma_ids)
                col_ok = not only_chroma and not only_bm25
                if not col_ok:
                    report["in_sync"] = False
                report["collections"][name] = {
                    "chroma_count": len(chroma_ids),
                    "bm25_count": len(bm25_ids),
                    "in_sync": col_ok,
                    "only_in_chroma": len(only_chroma),
                    "only_in_bm25": len(only_bm25),
                }
        return report

    def rebuild_bm25_from_chroma(self) -> None:
        """Emergency repair helper if BM25 file was deleted externally."""
        with self._lock:
            self._ensure_chroma()
            for name in settings.ALL_COLLECTIONS:
                col = self._collections[name]
                res = col.get(include=["documents", "metadatas"])
                entries: dict[str, dict[str, Any]] = {}
                ids = res.get("ids") or []
                docs = res.get("documents") or []
                metas = res.get("metadatas") or []
                for cid, doc, meta in zip(ids, docs, metas):
                    meta = meta or {}
                    text = meta.get("bm25_text") or doc or ""
                    entries[cid] = {
                        "doc_id": meta.get("doc_id", ""),
                        "text": text,
                        "tokens": bm25_tokenize(text),
                        "metadata": meta,
                    }
                self._bm25_entries[name] = entries
                self._rebuild_bm25_model(name)
            self._save_bm25_to_disk()

    # ------------------------------------------------------------------
    # Search helpers
    # ------------------------------------------------------------------
    def _build_where(self, selected_doc_ids: list[str] | None) -> dict[str, Any] | None:
        if selected_doc_ids is None:
            return None
        if len(selected_doc_ids) == 1:
            return {"doc_id": selected_doc_ids[0]}
        return {"doc_id": {"$in": selected_doc_ids}}

    def query_dense(
        self,
        collection_name: str,
        query_embedding: list[float],
        top_k: int,
        selected_doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if selected_doc_ids is not None and len(selected_doc_ids) == 0:
            return []
        with self._lock:
            col = self.get_collection(collection_name)
            total = col.count()
            if total == 0:
                return []
            where = self._build_where(selected_doc_ids)
            kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": min(top_k, total),
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where
            try:
                res = col.query(**kwargs)
            except Exception as exc:
                logger.warning("Chroma dense query failed on %s: %s", collection_name, exc)
                return []

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for rank, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
            results.append(
                {
                    "chunk_id": cid,
                    "collection_name": collection_name,
                    "text": doc or "",
                    "metadata": meta or {},
                    "dense_rank": rank,
                    "cosine_similarity": float(1.0 - dist),
                    "retrieval_source": "dense",
                }
            )
        return results

    def query_bm25(
        self,
        collection_name: str,
        query: str,
        top_k: int,
        selected_doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if selected_doc_ids is not None and len(selected_doc_ids) == 0:
            return []
        q_tokens = bm25_tokenize(query)
        if not q_tokens:
            return []

        q_token_set = set(q_tokens)
        with self._lock:
            chunk_ids, model = self._bm25_models.get(collection_name, ([], None))
            if not model or not chunk_ids:
                return []
            scores = model.get_scores(q_tokens)
            entries = self._bm25_entries[collection_name]
            allowed_docs = set(selected_doc_ids) if selected_doc_ids is not None else None

            scored: list[tuple[float, str]] = []
            for cid, score in zip(chunk_ids, scores):
                if score <= 0.0:
                    continue
                entry = entries.get(cid)
                if not entry:
                    continue
                if not q_token_set.intersection(entry.get("tokens", ())):
                    continue
                if allowed_docs is not None and entry.get("doc_id") not in allowed_docs:
                    continue
                scored.append((float(score), cid))

            scored.sort(key=lambda x: x[0], reverse=True)
            results: list[dict[str, Any]] = []
            for rank, (score, cid) in enumerate(scored[:top_k], start=1):
                entry = entries[cid]
                results.append(
                    {
                        "chunk_id": cid,
                        "collection_name": collection_name,
                        "text": entry.get("text", ""),
                        "metadata": entry.get("metadata", {}),
                        "bm25_rank": rank,
                        "bm25_score": score,
                        "retrieval_source": "bm25",
                    }
                )
            return results

    def get_chunks_by_ids(self, collection_name: str, chunk_ids: list[str]) -> list[dict[str, Any]]:
        if not chunk_ids:
            return []
        with self._lock:
            col = self.get_collection(collection_name)
            res = col.get(ids=chunk_ids, include=["documents", "metadatas"])
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        return [
            {
                "chunk_id": cid,
                "collection_name": collection_name,
                "text": doc or "",
                "metadata": meta or {},
            }
            for cid, doc, meta in zip(ids, docs, metas)
        ]


chroma_bm25_store = ChromaBM25Store()