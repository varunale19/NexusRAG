"""FastAPI backend for the Evidence-Based Multimodal RAG system (Phases 1-4).

Features:
- Async upload & URL ingestion with background tasks + job status tracking
- Static /assets mount serving raw PNG visual assets
- Document listing with doc_manifest stats + full DELETE cleanup
- Multi-document filtering & SQLite chat session memory
- Sync (/chat) and SSE streaming (/chat/stream) endpoints
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import settings
from backend.embeddings.embedding_manager import embedding_manager
from backend.generation.generator import generate_chat_response, stream_chat_events
from backend.ingestion.document_router import (
    delete_document_completely,
    prepare_file_ingestion,
    prepare_url_ingestion,
    run_file_ingestion_job,
    run_url_ingestion_job,
)
from backend.ingestion.validators import ValidationError, validate_upload
from backend.llm_client import gemini_client
from backend.retrieval.reranker import bge_reranker
from backend.security.url_safety import UnsafeURLError, validate_url
from backend.storage.asset_store import asset_store
from backend.storage.chroma_store import chroma_bm25_store
from backend.storage.sqlite_db import sqlite_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

settings.ensure_dirs()

app = FastAPI(
    title="Evidence-Based Multimodal RAG API",
    description="Document-understanding & cross-modal retrieval engine with verifiable [E#] citations.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve original raw PNG images/charts/diagrams
app.mount("/assets", StaticFiles(directory=str(settings.ASSETS_DIR)), name="assets")


# ----------------------------------------------------------------------
# Request / Response Models
# ----------------------------------------------------------------------
class URLIngestRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)


class CreateSessionRequest(BaseModel):
    title: str = "New Chat"
    selected_doc_ids: list[str] | None = None


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None
    selected_doc_ids: list[str] | None = None


# ----------------------------------------------------------------------
# Health
# ----------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, Any]:
    sync_status = chroma_bm25_store.verify_sync()
    sqlite_status = sqlite_db.health_check()
    return {
        "status": "ok" if sync_status["in_sync"] and sqlite_status["ok"] else "degraded",
        "gemini_configured": gemini_client.is_configured,
        "gemini_model": gemini_client.model,
        "embedding_model": settings.EMBEDDING_MODEL,
        "embedding_loaded": embedding_manager.is_loaded,
        "reranker_model": settings.RERANKER_MODEL,
        "reranker_loaded": bge_reranker.is_loaded,
        "sqlite": sqlite_status,
        "index_sync": sync_status,
    }


# ----------------------------------------------------------------------
# Document Ingestion & Management
# ----------------------------------------------------------------------
@app.post("/documents/upload")
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    results: list[dict[str, Any]] = []
    for upload in files:
        raw_bytes = await upload.read()
        try:
            safe_name, source_type, mime_type = validate_upload(upload.filename or "file", raw_bytes)
        except ValidationError as exc:
            results.append(
                {
                    "filename": upload.filename,
                    "status": "rejected",
                    "error": str(exc),
                }
            )
            continue

        prep = prepare_file_ingestion(
            filename=safe_name,
            source_type=source_type,
            mime_type=mime_type,
            data=raw_bytes,
        )
        if prep.get("should_process"):
            background_tasks.add_task(
                run_file_ingestion_job,
                job_id=prep["job_id"],
                doc_id=prep["doc_id"],
                filename=safe_name,
                source_type=source_type,
                stored_path=prep["stored_path"],
            )
        results.append(
            {
                "job_id": prep["job_id"],
                "doc_id": prep["doc_id"],
                "filename": safe_name,
                "source_type": source_type,
                "status": prep["status"],
                "version": prep.get("version"),
                "duplicate_of": prep.get("duplicate_of"),
            }
        )

    return {"results": results}


@app.post("/ingest/url")
def ingest_url_sync(payload: URLIngestRequest) -> dict[str, Any]:
    """Universal URL ingestion: validates SSRF, parses PDF/LeetCode/Web, embeds into Chroma+BM25."""
    try:
        safe_url = validate_url(payload.url)
    except UnsafeURLError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    prep = prepare_url_ingestion(safe_url)
    result = run_url_ingestion_job(
        job_id=prep["job_id"],
        doc_id=prep["doc_id"],
        url=safe_url,
    )
    if result.get("status") != "ready":
        raise HTTPException(status_code=422, detail=result.get("error") or "URL ingestion failed.")
    return result


@app.post("/documents/url")
async def ingest_url(
    payload: URLIngestRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    try:
        safe_url = validate_url(payload.url)
    except UnsafeURLError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    prep = prepare_url_ingestion(safe_url)
    background_tasks.add_task(
        run_url_ingestion_job,
        job_id=prep["job_id"],
        doc_id=prep["doc_id"],
        url=safe_url,
    )
    return prep


@app.get("/documents")
def list_documents() -> dict[str, Any]:
    docs = sqlite_db.list_documents_with_manifest()
    return {"documents": docs}


@app.get("/documents/{doc_id}")
def get_document_detail(doc_id: str) -> dict[str, Any]:
    doc = sqlite_db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    manifests = sqlite_db.get_manifests(doc_ids=[doc_id], ready_only=False)
    elements = sqlite_db.get_document_elements(doc_id)
    for el in elements:
        el["asset_url"] = asset_store.public_url_path(el.get("asset_path"))
    return {
        "document": doc,
        "manifest": manifests[0] if manifests else None,
        "elements_count": len(elements),
        "elements": elements[:200],
    }


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, Any]:
    res = delete_document_completely(doc_id)
    if not res["deleted"]:
        raise HTTPException(status_code=404, detail="Document not found.")
    return res


@app.get("/elements/{element_id}")
def get_element_detail(element_id: str) -> dict[str, Any]:
    el = sqlite_db.get_element(element_id)
    if not el:
        raise HTTPException(status_code=404, detail="Element not found.")
    el["asset_url"] = asset_store.public_url_path(el.get("asset_path"))
    return el


# ----------------------------------------------------------------------
# Ingestion Jobs
# ----------------------------------------------------------------------
@app.get("/jobs")
def list_jobs(limit: int = 30) -> dict[str, Any]:
    return {"jobs": sqlite_db.list_jobs(limit=min(max(limit, 1), 100))}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = sqlite_db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


# ----------------------------------------------------------------------
# Chat Sessions & Messages
# ----------------------------------------------------------------------
@app.post("/sessions")
def create_session(payload: CreateSessionRequest) -> dict[str, Any]:
    return sqlite_db.create_session(title=payload.title, selected_doc_ids=payload.selected_doc_ids)


@app.get("/sessions")
def list_sessions() -> dict[str, Any]:
    return {"sessions": sqlite_db.list_sessions()}


@app.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str) -> dict[str, Any]:
    if not sqlite_db.get_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"messages": sqlite_db.get_session_messages(session_id)}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, Any]:
    ok = sqlite_db.delete_session(session_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"deleted": True, "session_id": session_id}


# ----------------------------------------------------------------------
# Chat (Sync + SSE Streaming)
# ----------------------------------------------------------------------
@app.post("/chat")
def chat_sync(payload: ChatRequest) -> dict[str, Any]:
    return generate_chat_response(
        question=payload.question,
        session_id=payload.session_id,
        selected_doc_ids=payload.selected_doc_ids,
    )


@app.post("/chat/stream")
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    def _event_generator():
        for evt in stream_chat_events(
            question=payload.question,
            session_id=payload.session_id,
            selected_doc_ids=payload.selected_doc_ids,
        ):
            name = evt["event"]
            data = json.dumps(evt["data"], ensure_ascii=False)
            yield f"event: {name}\ndata: {data}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=False,
    )
