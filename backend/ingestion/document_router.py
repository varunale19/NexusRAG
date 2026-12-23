"""Document router & end-to-end ingestion orchestrator with incremental SHA-256 delta sync.

Handles:
1. File hash duplicate detection (skips exact & renamed duplicates immediately).
2. Incremental delta updates when the same filename is re-uploaded with edits:
   - Unchanged chunks (old & new) -> skip embedding & Vision calls.
   - Added/edited chunks (new - old) -> embed & upsert only those.
   - Removed chunks (old - new) -> delete from ChromaDB, BM25, and disk assets.
3. Strict readiness gate: never marks a document `ready` in doc_manifest /
   ingestion_jobs unless ChromaDB + BM25 sync succeeds.
4. Full delete cleanup for DELETE /documents/{doc_id}.
"""

from __future__ import annotations

import logging
import traceback
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from backend.config import settings
from backend.embeddings.embedding_manager import embedding_manager
from backend.ingestion.chunker import VISUAL_TYPES, build_chunks_from_elements, link_related_elements
from backend.ingestion.hasher import sha256_bytes, sha256_text
from backend.ingestion.image_parser import parse_image_file
from backend.ingestion.office_parser import parse_csv, parse_docx, parse_text_or_markdown, parse_xlsx
from backend.ingestion.pdf_parser import parse_pdf
from backend.ingestion.url_parser import parse_url_to_elements
from backend.storage.asset_store import asset_store
from backend.storage.chroma_store import chroma_bm25_store
from backend.storage.sqlite_db import sqlite_db

logger = logging.getLogger(__name__)


def _route_parse(
    file_path: Path,
    source_type: str,
    doc_id: str,
) -> tuple[list[dict[str, Any]], int]:
    if source_type == "pdf":
        return parse_pdf(file_path, doc_id)
    if source_type == "docx":
        return parse_docx(file_path, doc_id)
    if source_type == "xlsx":
        return parse_xlsx(file_path, doc_id)
    if source_type == "csv":
        return parse_csv(file_path, doc_id)
    if source_type == "txt":
        return parse_text_or_markdown(file_path, doc_id, is_markdown=False)
    if source_type == "md":
        return parse_text_or_markdown(file_path, doc_id, is_markdown=True)
    if source_type == "image":
        return parse_image_file(file_path, doc_id)
    if source_type == "html":
        from backend.ingestion.web_parser import parse_html_file

        return parse_html_file(file_path, doc_id)
    raise ValueError(f"Unsupported source_type: {source_type}")


def _compute_element_counts(elements: list[dict[str, Any]]) -> tuple[int, int, int]:
    text_cnt = sum(1 for e in elements if e["element_type"] == "text")
    table_cnt = sum(1 for e in elements if e["element_type"] == "table")
    img_cnt = sum(1 for e in elements if e["element_type"] in VISUAL_TYPES)
    return text_cnt, table_cnt, img_cnt


def _sync_chunks_incremental(
    *,
    doc_id: str,
    new_chunks: list[dict[str, Any]],
    old_manifest: list[dict[str, Any]],
) -> dict[str, int]:
    """Perform exact delta sync between old manifest and new chunks.

    Returns counts: {"added", "updated", "removed", "skipped"}.
    """
    old_by_id = {c["chunk_id"]: c for c in old_manifest}
    new_by_id = {c["chunk_id"]: c for c in new_chunks}

    # Build hash-based lookup for detecting unchanged content
    old_hashes_by_col: dict[str, set[str]] = defaultdict(set)
    for c in old_manifest:
        old_hashes_by_col[c["collection_name"]].add(c["content_hash"])

    to_upsert_by_col: dict[str, list[dict[str, Any]]] = defaultdict(list)
    to_meta_refresh: list[dict[str, Any]] = []
    skipped = 0
    added = 0
    updated = 0

    for c in new_chunks:
        cid = c["chunk_id"]
        col = c["collection_name"]
        old_c = old_by_id.get(cid)
        if old_c and old_c["content_hash"] == c["content_hash"] and old_c["collection_name"] == col:
            # Unchanged chunk -> SKIP embedding completely!
            skipped += 1
            # Refresh metadata only if related_elements/element_id changed
            old_rel = (old_c.get("metadata") or {}).get("related_elements", [])
            new_rel = (c.get("metadata") or {}).get("related_elements", [])
            if old_rel != new_rel or old_c.get("element_id") != c.get("element_id"):
                to_meta_refresh.append(c)
        elif old_c:
            updated += 1
            to_upsert_by_col[col].append(c)
        else:
            added += 1
            to_upsert_by_col[col].append(c)

    # Removed chunks (present in old manifest, absent in new chunks)
    removed_by_col: dict[str, list[str]] = defaultdict(list)
    new_asset_paths = {c.get("asset_path") for c in new_chunks if c.get("asset_path")}
    orphan_assets: set[str] = set()
    for cid, old_c in old_by_id.items():
        if cid not in new_by_id:
            removed_by_col[old_c["collection_name"]].append(cid)
            old_asset = old_c.get("asset_path")
            if old_asset and old_asset not in new_asset_paths:
                orphan_assets.add(old_asset)

    # 1. Embed and upsert only added/edited chunks via shared sync helper
    for col_name, records in to_upsert_by_col.items():
        embed_texts = [r["embed_text"] for r in records]
        vectors = embedding_manager.embed_documents(embed_texts)
        chroma_bm25_store.sync_upsert(col_name, records, vectors)

    # 2. Refresh metadata for unchanged chunks whose cross-modal links changed
    for c in to_meta_refresh:
        chroma_bm25_store.sync_update_metadata(c["collection_name"], c["chunk_id"], c["metadata"])

    # 3. Delete removed chunks from BOTH ChromaDB and BM25 via shared sync helper
    removed_count = 0
    for col_name, cids in removed_by_col.items():
        removed_count += chroma_bm25_store.sync_delete_chunks(col_name, cids)

    # 4. Delete orphaned disk assets no longer referenced by any chunk
    for asset_rel in orphan_assets:
        asset_store.delete_asset(asset_rel)

    return {
        "added": added,
        "updated": updated,
        "removed": removed_count,
        "skipped": skipped,
    }


def _finalize_document_ingestion(
    *,
    job_id: str,
    doc_id: str,
    filename: str,
    source_type: str,
    elements: list[dict[str, Any]],
    page_count: int,
    old_manifest: list[dict[str, Any]],
) -> None:
    sqlite_db.update_job(job_id, progress=0.55, stage="linking_cross_modal")
    linked_elements = link_related_elements(elements)
    sqlite_db.replace_document_elements(doc_id, linked_elements)

    sqlite_db.update_job(job_id, progress=0.70, stage="chunking")
    chunks = build_chunks_from_elements(doc_id=doc_id, filename=filename, elements=linked_elements)
    if not chunks:
        raise RuntimeError(f"No extractable content chunks found in '{filename}'.")

    sqlite_db.update_job(job_id, progress=0.82, stage="embedding_and_syncing")
    stats = _sync_chunks_incremental(
        doc_id=doc_id,
        new_chunks=chunks,
        old_manifest=old_manifest,
    )

    # Verify strict ChromaDB <-> BM25 sync BEFORE marking document ready
    sync_report = chroma_bm25_store.verify_sync(doc_id=doc_id)
    if not sync_report.get("in_sync"):
        raise RuntimeError(f"Index sync verification failed for {doc_id}: {sync_report}")

    sqlite_db.replace_chunk_manifest(doc_id, chunks)
    text_cnt, table_cnt, img_cnt = _compute_element_counts(linked_elements)
    sqlite_db.upsert_doc_manifest(
        doc_id=doc_id,
        filename=filename,
        source_type=source_type,
        page_count=page_count,
        text_count=text_cnt,
        table_count=table_cnt,
        image_count=img_cnt,
        chunk_count=len(chunks),
        status="ready",
    )
    sqlite_db.update_document_status(doc_id, "ready", page_count=page_count)
    sqlite_db.update_job(
        job_id,
        doc_id=doc_id,
        status="ready",
        progress=1.0,
        stage="ready",
        chunks_added=stats["added"],
        chunks_updated=stats["updated"],
        chunks_removed=stats["removed"],
        chunks_skipped=stats["skipped"],
        finished=True,
    )


def prepare_file_ingestion(
    *,
    filename: str,
    source_type: str,
    mime_type: str,
    data: bytes,
) -> dict[str, Any]:
    """Validate duplicate/version status and enqueue a file ingestion job."""
    file_hash = sha256_bytes(data)

    # Exact / renamed duplicate check
    dup = sqlite_db.get_document_by_hash(file_hash)
    if dup:
        job = sqlite_db.create_job(
            filename=filename,
            source_type=source_type,
            doc_id=dup["doc_id"],
            status="skipped_duplicate",
            stage="duplicate_detected",
        )
        sqlite_db.update_job(
            job["job_id"],
            progress=1.0,
            error_message=f"Exact duplicate of '{dup['filename']}' (doc_id={dup['doc_id']}). Skipped.",
            finished=True,
        )
        return {
            "job_id": job["job_id"],
            "doc_id": dup["doc_id"],
            "filename": filename,
            "status": "skipped_duplicate",
            "duplicate_of": dup["filename"],
            "should_process": False,
        }

    # Same filename re-upload -> incremental delta update (version += 1)
    existing_same_name = sqlite_db.get_document_by_filename(filename)
    if existing_same_name:
        doc_id = existing_same_name["doc_id"]
        version = int(existing_same_name["version"]) + 1
    else:
        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        version = 1

    # Persist original upload bytes
    ext = Path(filename).suffix.lower() or f".{source_type}"
    stored_path = settings.UPLOADS_DIR / f"{doc_id}{ext}"
    stored_path.write_bytes(data)

    sqlite_db.upsert_document(
        doc_id=doc_id,
        filename=filename,
        source_type=source_type,
        source_uri=None,
        stored_path=str(stored_path),
        file_hash=file_hash,
        version=version,
        file_size=len(data),
        mime_type=mime_type,
        status="pending",
    )
    sqlite_db.upsert_doc_manifest(
        doc_id=doc_id,
        filename=filename,
        source_type=source_type,
        page_count=0,
        text_count=0,
        table_count=0,
        image_count=0,
        chunk_count=0,
        status="indexing",
    )
    job = sqlite_db.create_job(
        filename=filename,
        source_type=source_type,
        doc_id=doc_id,
        status="queued",
        stage="queued",
    )
    return {
        "job_id": job["job_id"],
        "doc_id": doc_id,
        "filename": filename,
        "version": version,
        "stored_path": str(stored_path),
        "status": "queued",
        "should_process": True,
    }


def run_file_ingestion_job(
    *,
    job_id: str,
    doc_id: str,
    filename: str,
    source_type: str,
    stored_path: str,
) -> None:
    """Background worker for file ingestion (never leaves status falsely `ready`)."""
    try:
        sqlite_db.update_job(job_id, status="running", progress=0.1, stage="parsing")
        sqlite_db.update_document_status(doc_id, "processing")
        old_manifest = sqlite_db.get_chunk_manifest(doc_id)

        elements, page_count = _route_parse(Path(stored_path), source_type, doc_id)
        if not elements:
            raise RuntimeError(f"Parser extracted zero elements from '{filename}'.")

        _finalize_document_ingestion(
            job_id=job_id,
            doc_id=doc_id,
            filename=filename,
            source_type=source_type,
            elements=elements,
            page_count=page_count,
            old_manifest=old_manifest,
        )
    except Exception as exc:
        logger.error("Ingestion failed for %s (%s): %s\n%s", filename, doc_id, exc, traceback.format_exc())
        sqlite_db.update_document_status(doc_id, "failed")
        sqlite_db.upsert_doc_manifest(
            doc_id=doc_id,
            filename=filename,
            source_type=source_type,
            page_count=0,
            text_count=0,
            table_count=0,
            image_count=0,
            chunk_count=0,
            status="failed",
        )
        sqlite_db.update_job(
            job_id,
            status="failed",
            progress=1.0,
            stage="failed",
            error_message=str(exc)[:1000],
            finished=True,
        )


def prepare_url_ingestion(url: str) -> dict[str, Any]:
    """Create a pending document and job for SSRF-validated URL ingestion."""
    existing = sqlite_db.get_document_by_filename(url)
    if existing:
        doc_id = existing["doc_id"]
        version = int(existing["version"]) + 1
    else:
        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        version = 1

    url_hash = sha256_text(url)
    sqlite_db.upsert_document(
        doc_id=doc_id,
        filename=url[:180],
        source_type="url",
        source_uri=url,
        stored_path=None,
        file_hash=url_hash,
        version=version,
        file_size=0,
        mime_type="text/html",
        status="pending",
    )
    sqlite_db.upsert_doc_manifest(
        doc_id=doc_id,
        filename=url[:180],
        source_type="url",
        page_count=0,
        text_count=0,
        table_count=0,
        image_count=0,
        chunk_count=0,
        status="indexing",
    )
    job = sqlite_db.create_job(
        filename=url[:180],
        source_type="url",
        doc_id=doc_id,
        status="queued",
        stage="queued",
    )
    return {
        "job_id": job["job_id"],
        "doc_id": doc_id,
        "url": url,
        "status": "queued",
    }


def run_url_ingestion_job(*, job_id: str, doc_id: str, url: str) -> dict[str, Any]:
    """Worker for universal URL ingestion (PDF, LeetCode GraphQL, or Web Article)."""
    filename = url[:180]
    try:
        sqlite_db.update_job(job_id, status="running", progress=0.1, stage="fetching_url")
        sqlite_db.update_document_status(doc_id, "processing")
        old_manifest = sqlite_db.get_chunk_manifest(doc_id)

        elements, page_count, title, final_url = parse_url_to_elements(url, doc_id)
        if not elements:
            raise RuntimeError(f"No readable content extracted from URL: {url}")

        # Update file_hash to actual content hash so unchanged re-crawls skip embeddings
        content_sig = sha256_text("\n".join(el.get("content", "") for el in elements))
        doc_rec = sqlite_db.get_document(doc_id) or {}
        display_name = (title or filename)[:180]
        sqlite_db.upsert_document(
            doc_id=doc_id,
            filename=display_name,
            source_type="url",
            source_uri=final_url,
            stored_path=None,
            file_hash=content_sig,
            version=int(doc_rec.get("version", 1)),
            file_size=sum(len(el.get("content", "").encode("utf-8")) for el in elements),
            mime_type="text/html",
            page_count=page_count,
            status="processing",
        )

        _finalize_document_ingestion(
            job_id=job_id,
            doc_id=doc_id,
            filename=display_name,
            source_type="url",
            elements=elements,
            page_count=page_count,
            old_manifest=old_manifest,
        )
        manifest_list = sqlite_db.get_manifests(doc_ids=[doc_id], ready_only=False)
        manifest = manifest_list[0] if manifest_list else {}
        job_rec = sqlite_db.get_job(job_id) or {}
        return {
            "job_id": job_id,
            "doc_id": doc_id,
            "title": display_name,
            "url": final_url,
            "source_type": "url",
            "status": "ready",
            "page_count": page_count,
            "chunk_count": manifest.get("chunk_count", 0),
            "chunks_added": job_rec.get("chunks_added", 0),
            "chunks_updated": job_rec.get("chunks_updated", 0),
            "chunks_skipped": job_rec.get("chunks_skipped", 0),
        }
    except Exception as exc:
        logger.error("URL ingestion failed for %s (%s): %s\n%s", url, doc_id, exc, traceback.format_exc())
        sqlite_db.update_document_status(doc_id, "failed")
        sqlite_db.upsert_doc_manifest(
            doc_id=doc_id,
            filename=filename,
            source_type="url",
            page_count=0,
            text_count=0,
            table_count=0,
            image_count=0,
            chunk_count=0,
            status="failed",
        )
        sqlite_db.update_job(
            job_id,
            status="failed",
            progress=1.0,
            stage="failed",
            error_message=str(exc)[:1000],
            finished=True,
        )
        return {
            "job_id": job_id,
            "doc_id": doc_id,
            "url": url,
            "source_type": "url",
            "status": "failed",
            "error": str(exc)[:1000],
        }


def delete_document_completely(doc_id: str) -> dict[str, Any]:
    """Wipe a document from all 3 ChromaDB collections, BM25, SQLite, assets, and uploads."""
    doc = sqlite_db.get_document(doc_id)
    if not doc:
        return {"deleted": False, "doc_id": doc_id}

    # 1. Wipe from ChromaDB (all 3 collections) + BM25 index atomically
    vector_counts = chroma_bm25_store.sync_delete_document(doc_id)

    # 2. Delete raw PNG assets directory
    assets_removed = asset_store.delete_document_assets(doc_id)

    # 3. Delete uploaded original file if present
    stored_path = doc.get("stored_path")
    if stored_path:
        p = Path(stored_path)
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass

    # 4. Delete SQLite records (cascades to elements, chunk_manifest, doc_manifest + jobs)
    sqlite_db.delete_document(doc_id)

    return {
        "deleted": True,
        "doc_id": doc_id,
        "filename": doc.get("filename"),
        "vector_entries_removed": vector_counts,
        "assets_removed": assets_removed,
    }
