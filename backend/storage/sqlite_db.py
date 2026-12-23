"""SQLite relational database & memory store with all 7 required tables:

1. documents
2. document_elements
3. chunk_manifest
4. ingestion_jobs
5. doc_manifest
6. chat_sessions
7. chat_messages
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from backend.config import settings


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_uri TEXT,
    stored_path TEXT,
    file_hash TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    file_size INTEGER NOT NULL DEFAULT 0,
    mime_type TEXT,
    page_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_file_hash ON documents(file_hash);
CREATE INDEX IF NOT EXISTS idx_documents_filename ON documents(filename);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

CREATE TABLE IF NOT EXISTS document_elements (
    element_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    element_type TEXT NOT NULL,
    page_number INTEGER NOT NULL DEFAULT 1,
    section TEXT,
    bbox TEXT,
    content TEXT NOT NULL,
    summary TEXT,
    related_elements TEXT NOT NULL DEFAULT '[]',
    asset_path TEXT,
    image_hash TEXT,
    content_hash TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    order_index INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_elements_doc_id ON document_elements(doc_id);
CREATE INDEX IF NOT EXISTS idx_elements_type ON document_elements(element_type);
CREATE INDEX IF NOT EXISTS idx_elements_image_hash ON document_elements(image_hash);

CREATE TABLE IF NOT EXISTS chunk_manifest (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    element_id TEXT,
    collection_name TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    section TEXT,
    page_number INTEGER NOT NULL DEFAULT 1,
    asset_path TEXT,
    image_hash TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunk_manifest_doc_id ON chunk_manifest(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunk_manifest_hash ON chunk_manifest(content_hash);
CREATE INDEX IF NOT EXISTS idx_chunk_manifest_collection ON chunk_manifest(collection_name);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    job_id TEXT PRIMARY KEY,
    doc_id TEXT,
    filename TEXT NOT NULL,
    source_type TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0.0,
    stage TEXT NOT NULL DEFAULT 'queued',
    chunks_added INTEGER NOT NULL DEFAULT 0,
    chunks_updated INTEGER NOT NULL DEFAULT 0,
    chunks_removed INTEGER NOT NULL DEFAULT 0,
    chunks_skipped INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_doc_id ON ingestion_jobs(doc_id);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON ingestion_jobs(status);

CREATE TABLE IF NOT EXISTS doc_manifest (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    source_type TEXT NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    has_text INTEGER NOT NULL DEFAULT 0,
    has_table INTEGER NOT NULL DEFAULT 0,
    has_image INTEGER NOT NULL DEFAULT 0,
    text_count INTEGER NOT NULL DEFAULT 0,
    table_count INTEGER NOT NULL DEFAULT 0,
    image_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'indexing',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'New Chat',
    selected_doc_ids TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    rewritten_query TEXT,
    citations_json TEXT NOT NULL DEFAULT '[]',
    abstained INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_session_id ON chat_messages(session_id, created_at);
"""


def _loads_json(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return default


class SQLiteDB:
    """Thread-safe SQLite manager covering all 7 tables."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path or settings.SQLITE_DB_PATH).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._write_lock, self.connection() as conn:
            conn.executescript(SCHEMA_SQL)

    def health_check(self) -> dict[str, Any]:
        with self.connection() as conn:
            tables = [
                r["name"]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
        return {"ok": True, "path": str(self.db_path), "tables": sorted(tables)}

    # ------------------------------------------------------------------
    # 1. documents
    # ------------------------------------------------------------------
    def get_document_by_hash(self, file_hash: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ? AND status = 'ready' ORDER BY updated_at DESC LIMIT 1",
                (file_hash,),
            ).fetchone()
            return dict(row) if row else None

    def get_document_by_filename(self, filename: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE filename = ? ORDER BY updated_at DESC LIMIT 1",
                (filename,),
            ).fetchone()
            return dict(row) if row else None

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return dict(row) if row else None

    def upsert_document(
        self,
        *,
        doc_id: str,
        filename: str,
        source_type: str,
        source_uri: str | None = None,
        stored_path: str | None = None,
        file_hash: str,
        version: int = 1,
        file_size: int = 0,
        mime_type: str | None = None,
        page_count: int = 0,
        status: str = "pending",
    ) -> dict[str, Any]:
        now = _utcnow()
        with self._write_lock, self.connection() as conn:
            existing = conn.execute("SELECT created_at FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            created_at = existing["created_at"] if existing else now
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, source_type, source_uri, stored_path,
                    file_hash, version, file_size, mime_type, page_count,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename = excluded.filename,
                    source_type = excluded.source_type,
                    source_uri = excluded.source_uri,
                    stored_path = excluded.stored_path,
                    file_hash = excluded.file_hash,
                    version = excluded.version,
                    file_size = excluded.file_size,
                    mime_type = excluded.mime_type,
                    page_count = excluded.page_count,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    doc_id,
                    filename,
                    source_type,
                    source_uri,
                    stored_path,
                    file_hash,
                    version,
                    file_size,
                    mime_type,
                    page_count,
                    status,
                    created_at,
                    now,
                ),
            )
        return self.get_document(doc_id) or {}

    def update_document_status(self, doc_id: str, status: str, page_count: int | None = None) -> None:
        now = _utcnow()
        with self._write_lock, self.connection() as conn:
            if page_count is not None:
                conn.execute(
                    "UPDATE documents SET status = ?, page_count = ?, updated_at = ? WHERE doc_id = ?",
                    (status, page_count, now, doc_id),
                )
            else:
                conn.execute(
                    "UPDATE documents SET status = ?, updated_at = ? WHERE doc_id = ?",
                    (status, now, doc_id),
                )

    def list_documents_with_manifest(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    d.*,
                    COALESCE(m.has_text, 0) AS has_text,
                    COALESCE(m.has_table, 0) AS has_table,
                    COALESCE(m.has_image, 0) AS has_image,
                    COALESCE(m.text_count, 0) AS text_count,
                    COALESCE(m.table_count, 0) AS table_count,
                    COALESCE(m.image_count, 0) AS image_count,
                    COALESCE(m.chunk_count, 0) AS chunk_count,
                    COALESCE(m.status, d.status) AS manifest_status
                FROM documents d
                LEFT JOIN doc_manifest m ON d.doc_id = m.doc_id
                ORDER BY d.updated_at DESC
                """
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["has_text"] = bool(item["has_text"])
                item["has_table"] = bool(item["has_table"])
                item["has_image"] = bool(item["has_image"])
                out.append(item)
            return out

    def delete_document(self, doc_id: str) -> bool:
        with self._write_lock, self.connection() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM ingestion_jobs WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # 2. document_elements
    # ------------------------------------------------------------------
    def replace_document_elements(self, doc_id: str, elements: list[dict[str, Any]]) -> None:
        with self._write_lock, self.connection() as conn:
            conn.execute("DELETE FROM document_elements WHERE doc_id = ?", (doc_id,))
            if not elements:
                return
            conn.executemany(
                """
                INSERT INTO document_elements (
                    element_id, doc_id, element_type, page_number, section, bbox,
                    content, summary, related_elements, asset_path, image_hash,
                    content_hash, metadata_json, order_index
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        el["element_id"],
                        doc_id,
                        el["element_type"],
                        int(el.get("page_number", 1)),
                        el.get("section") or "",
                        json.dumps(el["bbox"]) if el.get("bbox") is not None else None,
                        el.get("content", ""),
                        el.get("summary") or "",
                        json.dumps(el.get("related_elements", [])),
                        el.get("asset_path"),
                        el.get("image_hash"),
                        el.get("content_hash"),
                        json.dumps(el.get("metadata", {})),
                        int(el.get("order_index", idx)),
                    )
                    for idx, el in enumerate(elements)
                ],
            )

    def _hydrate_element(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["bbox"] = _loads_json(item.get("bbox"), None)
        item["related_elements"] = _loads_json(item.get("related_elements"), [])
        item["metadata"] = _loads_json(item.pop("metadata_json", "{}"), {})
        return item

    def get_element(self, element_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM document_elements WHERE element_id = ?", (element_id,)
            ).fetchone()
            return self._hydrate_element(row) if row else None

    def get_elements_by_ids(self, element_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not element_ids:
            return {}
        placeholders = ",".join("?" for _ in element_ids)
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM document_elements WHERE element_id IN ({placeholders})",
                tuple(element_ids),
            ).fetchall()
            return {r["element_id"]: self._hydrate_element(r) for r in rows}

    def get_document_elements(self, doc_id: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM document_elements WHERE doc_id = ? ORDER BY order_index ASC",
                (doc_id,),
            ).fetchall()
            return [self._hydrate_element(r) for r in rows]

    def find_cached_vision_by_image_hash(self, image_hash: str) -> dict[str, Any] | None:
        """Reuse prior Gemini Vision extraction for identical image hashes."""
        if not image_hash:
            return None
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT content, summary, metadata_json, element_type
                FROM document_elements
                WHERE image_hash = ? AND element_type IN ('image', 'chart', 'diagram', 'table_image', 'photo', 'figure')
                  AND LENGTH(content) > 20
                LIMIT 1
                """,
                (image_hash,),
            ).fetchone()
            if not row:
                return None
            meta = _loads_json(row["metadata_json"], {})
            if meta.get("vision_analysis"):
                return {
                    "element_type": row["element_type"],
                    "content": row["content"],
                    "summary": row["summary"],
                    "vision_analysis": meta["vision_analysis"],
                }
        return None

    # ------------------------------------------------------------------
    # 3. chunk_manifest
    # ------------------------------------------------------------------
    def get_chunk_manifest(self, doc_id: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chunk_manifest WHERE doc_id = ?", (doc_id,)
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["metadata"] = _loads_json(item.pop("metadata_json", "{}"), {})
                out.append(item)
            return out

    def replace_chunk_manifest(self, doc_id: str, chunks: list[dict[str, Any]]) -> None:
        now = _utcnow()
        with self._write_lock, self.connection() as conn:
            conn.execute("DELETE FROM chunk_manifest WHERE doc_id = ?", (doc_id,))
            if not chunks:
                return
            conn.executemany(
                """
                INSERT INTO chunk_manifest (
                    chunk_id, doc_id, element_id, collection_name, content_hash,
                    token_count, section, page_number, asset_path, image_hash,
                    metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["chunk_id"],
                        doc_id,
                        c.get("element_id"),
                        c["collection_name"],
                        c["content_hash"],
                        int(c.get("token_count", 0)),
                        c.get("section") or "",
                        int(c.get("page_number", 1)),
                        c.get("asset_path"),
                        c.get("image_hash"),
                        json.dumps(c.get("metadata", {})),
                        now,
                    )
                    for c in chunks
                ],
            )

    def get_chunks_by_element_ids(
        self,
        element_ids: list[str],
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not element_ids:
            return []
        el_ph = ",".join("?" for _ in element_ids)
        params: list[Any] = list(element_ids)
        query = f"SELECT * FROM chunk_manifest WHERE element_id IN ({el_ph})"
        if doc_ids is not None:
            if not doc_ids:
                return []
            doc_ph = ",".join("?" for _ in doc_ids)
            query += f" AND doc_id IN ({doc_ph})"
            params.extend(doc_ids)
        with self.connection() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["metadata"] = _loads_json(item.pop("metadata_json", "{}"), {})
                out.append(item)
            return out

    # ------------------------------------------------------------------
    # 4. ingestion_jobs
    # ------------------------------------------------------------------
    def create_job(
        self,
        *,
        filename: str,
        source_type: str,
        doc_id: str | None = None,
        status: str = "queued",
        stage: str = "queued",
    ) -> dict[str, Any]:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        now = _utcnow()
        with self._write_lock, self.connection() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_jobs (
                    job_id, doc_id, filename, source_type, status, progress,
                    stage, started_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, doc_id, filename, source_type, status, 0.0, stage, now, now),
            )
        return self.get_job(job_id) or {}

    def update_job(
        self,
        job_id: str,
        *,
        doc_id: str | None = None,
        status: str | None = None,
        progress: float | None = None,
        stage: str | None = None,
        chunks_added: int | None = None,
        chunks_updated: int | None = None,
        chunks_removed: int | None = None,
        chunks_skipped: int | None = None,
        error_message: str | None = None,
        finished: bool = False,
    ) -> None:
        now = _utcnow()
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [now]

        if doc_id is not None:
            fields.append("doc_id = ?")
            values.append(doc_id)
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if progress is not None:
            fields.append("progress = ?")
            values.append(float(progress))
        if stage is not None:
            fields.append("stage = ?")
            values.append(stage)
        if chunks_added is not None:
            fields.append("chunks_added = ?")
            values.append(int(chunks_added))
        if chunks_updated is not None:
            fields.append("chunks_updated = ?")
            values.append(int(chunks_updated))
        if chunks_removed is not None:
            fields.append("chunks_removed = ?")
            values.append(int(chunks_removed))
        if chunks_skipped is not None:
            fields.append("chunks_skipped = ?")
            values.append(int(chunks_skipped))
        if error_message is not None:
            fields.append("error_message = ?")
            values.append(error_message)
        if finished:
            fields.append("finished_at = ?")
            values.append(now)

        values.append(job_id)
        with self._write_lock, self.connection() as conn:
            conn.execute(f"UPDATE ingestion_jobs SET {', '.join(fields)} WHERE job_id = ?", tuple(values))

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM ingestion_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM ingestion_jobs ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # 5. doc_manifest
    # ------------------------------------------------------------------
    def upsert_doc_manifest(
        self,
        *,
        doc_id: str,
        filename: str,
        source_type: str,
        page_count: int,
        text_count: int,
        table_count: int,
        image_count: int,
        chunk_count: int,
        status: str,
    ) -> None:
        now = _utcnow()
        with self._write_lock, self.connection() as conn:
            conn.execute(
                """
                INSERT INTO doc_manifest (
                    doc_id, filename, source_type, page_count,
                    has_text, has_table, has_image,
                    text_count, table_count, image_count, chunk_count,
                    status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename = excluded.filename,
                    source_type = excluded.source_type,
                    page_count = excluded.page_count,
                    has_text = excluded.has_text,
                    has_table = excluded.has_table,
                    has_image = excluded.has_image,
                    text_count = excluded.text_count,
                    table_count = excluded.table_count,
                    image_count = excluded.image_count,
                    chunk_count = excluded.chunk_count,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    doc_id,
                    filename,
                    source_type,
                    int(page_count),
                    1 if text_count > 0 else 0,
                    1 if table_count > 0 else 0,
                    1 if image_count > 0 else 0,
                    int(text_count),
                    int(table_count),
                    int(image_count),
                    int(chunk_count),
                    status,
                    now,
                ),
            )

    def get_manifests(self, doc_ids: list[str] | None = None, ready_only: bool = True) -> list[dict[str, Any]]:
        query = "SELECT * FROM doc_manifest WHERE 1=1"
        params: list[Any] = []
        if ready_only:
            query += " AND status = 'ready'"
        if doc_ids is not None:
            if not doc_ids:
                return []
            ph = ",".join("?" for _ in doc_ids)
            query += f" AND doc_id IN ({ph})"
            params.extend(doc_ids)
        query += " ORDER BY updated_at DESC"
        with self.connection() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["has_text"] = bool(item["has_text"])
                item["has_table"] = bool(item["has_table"])
                item["has_image"] = bool(item["has_image"])
                out.append(item)
            return out

    # ------------------------------------------------------------------
    # 6. chat_sessions
    # ------------------------------------------------------------------
    def create_session(
        self, title: str = "New Chat", selected_doc_ids: list[str] | None = None
    ) -> dict[str, Any]:
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        now = _utcnow()
        with self._write_lock, self.connection() as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (session_id, title, selected_doc_ids, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    title,
                    json.dumps(selected_doc_ids) if selected_doc_ids is not None else None,
                    now,
                    now,
                ),
            )
        return self.get_session(session_id) or {}

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["selected_doc_ids"] = _loads_json(item.get("selected_doc_ids"), None)
            return item

    def list_sessions(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_sessions ORDER BY updated_at DESC"
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["selected_doc_ids"] = _loads_json(item.get("selected_doc_ids"), None)
                out.append(item)
            return out

    def update_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        selected_doc_ids: list[str] | None = None,
        update_docs: bool = False,
    ) -> None:
        now = _utcnow()
        fields = ["updated_at = ?"]
        values: list[Any] = [now]
        if title is not None:
            fields.append("title = ?")
            values.append(title)
        if update_docs:
            fields.append("selected_doc_ids = ?")
            values.append(json.dumps(selected_doc_ids) if selected_doc_ids is not None else None)
        values.append(session_id)
        with self._write_lock, self.connection() as conn:
            conn.execute(
                f"UPDATE chat_sessions SET {', '.join(fields)} WHERE session_id = ?",
                tuple(values),
            )

    def delete_session(self, session_id: str) -> bool:
        with self._write_lock, self.connection() as conn:
            cur = conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # 7. chat_messages
    # ------------------------------------------------------------------
    def add_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        rewritten_query: str | None = None,
        citations: list[dict[str, Any]] | None = None,
        abstained: bool = False,
    ) -> dict[str, Any]:
        message_id = f"msg_{uuid.uuid4().hex[:12]}"
        now = _utcnow()
        with self._write_lock, self.connection() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (
                    message_id, session_id, role, content, rewritten_query,
                    citations_json, abstained, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    session_id,
                    role,
                    content,
                    rewritten_query,
                    json.dumps(citations or []),
                    1 if abstained else 0,
                    now,
                ),
            )
            conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))
        return {
            "message_id": message_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "rewritten_query": rewritten_query,
            "citations": citations or [],
            "abstained": abstained,
            "created_at": now,
        }

    def get_session_messages(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if limit is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM chat_messages
                        WHERE session_id = ?
                        ORDER BY created_at DESC
                        LIMIT ?
                    ) sub ORDER BY created_at ASC
                    """,
                    (session_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY created_at ASC",
                    (session_id,),
                ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["citations"] = _loads_json(item.pop("citations_json", "[]"), [])
                item["abstained"] = bool(item["abstained"])
                out.append(item)
            return out


sqlite_db = SQLiteDB()
