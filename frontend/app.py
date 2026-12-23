"""Streamlit frontend for the Evidence-Based Multimodal RAG system (Phases 1-4).

Features:
- Multi-file upload (PDF, DOCX, TXT, MD, CSV, XLSX, PNG, JPG, JPEG, HTML)
- Website URL ingestion (SSRF-guarded on backend)
- Background ingestion job status tracking
- Multi-document scope selector (search all docs or filter/compare specific docs)
- Document management with doc_manifest modality badges + delete button
- Persistent SQLite chat sessions & history
- Streaming SSE chat with inline [E#] citations
- Clickable/expandable Verifiable Evidence ([E#]) panel rendering exact snippets,
  full Markdown tables, bbox coordinates, and original raw PNG chart/diagram images
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Multimodal RAG — Evidence Engine",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling for citation badges & evidence cards
st.markdown(
    """
    <style>
    .cite-badge {
        display: inline-block;
        background: #1f4e79;
        color: #ffffff;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 1px 6px;
        border-radius: 6px;
        margin: 0 2px;
        vertical-align: middle;
    }
    .web-cite-badge {
        display: inline-block;
        background: #0f766e;
        color: #ffffff;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 1px 6px;
        border-radius: 6px;
        margin: 0 2px;
        vertical-align: middle;
    }
    .web-fallback-banner {
        display: inline-block;
        background: rgba(15, 118, 110, 0.14);
        border: 1px solid rgba(15, 118, 110, 0.45);
        color: #0f766e;
        font-size: 0.82rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 14px;
        margin-bottom: 8px;
    }
    .web-source-card {
        border: 1px solid rgba(15, 118, 110, 0.28);
        border-left: 4px solid #0f766e;
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 8px;
        background: rgba(15, 118, 110, 0.05);
    }
    .meta-pill {
        display: inline-block;
        background: rgba(128, 128, 128, 0.16);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 1px 8px;
        font-size: 0.75rem;
        margin-right: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# API helpers
# ----------------------------------------------------------------------
def api_get(path: str, timeout: float = 15.0) -> dict[str, Any] | None:
    try:
        r = requests.get(f"{API_BASE_URL}{path}", timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"Backend request failed (`GET {path}`): {exc}")
        return None


def api_post(path: str, **kwargs: Any) -> tuple[bool, Any]:
    try:
        r = requests.post(f"{API_BASE_URL}{path}", timeout=kwargs.pop("timeout", 60.0), **kwargs)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except Exception:
                detail = r.text
            return False, detail
        return True, r.json()
    except Exception as exc:
        return False, str(exc)


def api_delete(path: str) -> tuple[bool, Any]:
    try:
        r = requests.delete(f"{API_BASE_URL}{path}", timeout=30.0)
        if r.status_code >= 400:
            return False, r.text
        return True, r.json()
    except Exception as exc:
        return False, str(exc)


def format_answer_with_badges(text: str) -> str:
    """Turn [E#] (local doc) and [W#] (web search) tokens into distinct visual badges."""
    if not text:
        return ""
    formatted = re.sub(
        r"\[(E\d+)\]",
        r'<span class="cite-badge">\1</span>',
        text,
    )
    formatted = re.sub(
        r"\[(W\d+)\]",
        r'<span class="web-cite-badge">\1</span>',
        formatted,
    )
    return formatted


def has_web_citations(citations: list[dict[str, Any]] | None) -> bool:
    return any((c or {}).get("source_type") == "web_search" for c in (citations or []))


def stream_chat(question: str, session_id: str | None, selected_doc_ids: list[str] | None):
    payload = {
        "question": question,
        "session_id": session_id,
        "selected_doc_ids": selected_doc_ids,
    }
    with requests.post(
        f"{API_BASE_URL}/chat/stream",
        json=payload,
        stream=True,
        timeout=180.0,
    ) as resp:
        resp.raise_for_status()
        event_name = "message"
        data_lines: list[str] = []
        for raw_line in resp.iter_lines(decode_unicode=True):
            if raw_line is None:
                continue
            line = raw_line.strip()
            if not line:
                if data_lines:
                    raw_data = "\n".join(data_lines)
                    try:
                        parsed = json.loads(raw_data)
                    except json.JSONDecodeError:
                        parsed = {"raw": raw_data}
                    yield event_name, parsed
                    event_name = "message"
                    data_lines = []
                continue
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())


def render_citations_panel(citations: list[dict[str, Any]], key_prefix: str) -> None:
    """Render verifiable local [E#] evidence cards and separate [W#] Web Search Sources."""
    if not citations:
        return

    local_citations = [c for c in citations if c.get("source_type") != "web_search"]
    web_citations = [c for c in citations if c.get("source_type") == "web_search"]

    with st.expander(f"🔎 Verifiable Evidence ({len(citations)} source{'s' if len(citations) != 1 else ''})", expanded=False):
        if local_citations:
            if web_citations:
                st.markdown("#### 📄 Uploaded Document Evidence")
            tabs = st.tabs([f"[{c['evidence_id']}] {c.get('element_type', 'text').title()}" for c in local_citations])
            for tab, c in zip(tabs, local_citations):
                with tab:
                    el_type = (c.get("element_type") or "text").lower()
                    filename = c.get("filename") or "Unknown"
                    page = c.get("page_number", 1)
                    section = c.get("section") or "General"
                    bbox = c.get("bbox")
                    score = c.get("score")
                    exp_src = c.get("expansion_source")

                    meta_html = (
                        f'<span class="meta-pill">📄 <b>{filename}</b></span>'
                        f'<span class="meta-pill">Page {page}</span>'
                        f'<span class="meta-pill">§ {section}</span>'
                        f'<span class="meta-pill">Type: {el_type}</span>'
                    )
                    if exp_src == "cross_modal_link":
                        meta_html += '<span class="meta-pill">🔗 Cross-Modal Link</span>'
                    if score is not None:
                        meta_html += f'<span class="meta-pill">Signal: {score}</span>'
                    if bbox:
                        meta_html += f'<span class="meta-pill">bbox: {[round(x, 1) for x in bbox]}</span>'
                    st.markdown(meta_html, unsafe_allow_html=True)

                    # Clickable source URL & page title for ingested URL documents ([E#])
                    source_url = c.get("url")
                    source_title = c.get("title") or filename
                    if source_url:
                        st.markdown(f"🔗 **Source:** [{source_title}]({source_url})")

                    # Visual asset preview (original raw PNG from FastAPI /assets)
                    asset_url = c.get("asset_url")
                    if asset_url:
                        full_img_url = asset_url if asset_url.startswith("http") else f"{API_BASE_URL}{asset_url}"
                        st.image(full_img_url, caption=f"[{c['evidence_id']}] Original extracted image ({filename}, p.{page})", use_container_width=True)

                    # Table preview (rendered full Markdown table)
                    if el_type == "table":
                        full_tbl = c.get("full_content") or c.get("snippet") or ""
                        st.markdown("**Rendered Table:**")
                        st.markdown(full_tbl)
                        if c.get("snippet") and c.get("snippet") != full_tbl:
                            st.caption(f"Index summary: {c['snippet']}")
                    elif el_type in {"image", "chart", "diagram", "table_image", "photo", "figure"}:
                        st.markdown("**Extracted Visual Description:**")
                        st.code(c.get("full_content") or c.get("snippet") or "", language=None)
                    else:
                        st.markdown("**Supporting Passage:**")
                        st.info(c.get("full_content") or c.get("snippet") or "")

        if web_citations:
            st.markdown("#### 🌐 Web Search Sources")
            st.caption("Fetched live via inline URL parser, Gemini Google Search grounding, or Wikipedia fallback (not stored in your document index).")
            for c in web_citations:
                wid = c.get("evidence_id") or "W?"
                title = c.get("title") or c.get("filename") or "Web Source"
                url = c.get("url") or ""
                grounding_label = c.get("grounding_label") or "Google Search grounding"
                snippet = (c.get("snippet") or c.get("full_content") or "").strip()

                with st.container():
                    if url:
                        st.markdown(
                            f'<span class="web-cite-badge">{wid}</span> **[{title}]({url})**',
                            unsafe_allow_html=True,
                        )
                        st.caption(f"{grounding_label} · {url}")
                    else:
                        st.markdown(
                            f'<span class="web-cite-badge">{wid}</span> **{title}**',
                            unsafe_allow_html=True,
                        )
                        st.caption(grounding_label)
                    if snippet:
                        st.markdown(f"> {snippet}")
                    st.divider()


# ----------------------------------------------------------------------
# Session State Defaults
# ----------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "selected_doc_ids" not in st.session_state:
    st.session_state.selected_doc_ids = []  # empty UI selection = all docs when toggle is on
if "search_all_docs" not in st.session_state:
    st.session_state.search_all_docs = True


def load_session_messages(session_id: str) -> None:
    data = api_get(f"/sessions/{session_id}/messages")
    if data is not None:
        st.session_state.session_id = session_id
        st.session_state.messages = data.get("messages", [])


# ----------------------------------------------------------------------
# Sidebar: Health, Upload, URL, Jobs, Documents, Sessions
# ----------------------------------------------------------------------
with st.sidebar:
    st.title("📑 Multimodal RAG")
    st.caption("Evidence-based cross-modal retrieval (Phases 1–4)")

    health = api_get("/health", timeout=5.0)
    if health:
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            st.success("API Online" if health.get("status") == "ok" else "API Degraded")
        with col_h2:
            if health.get("gemini_configured"):
                st.info(f"{health.get('gemini_model', 'Gemini')}")
            else:
                st.warning("No API Key")
        if not health.get("index_sync", {}).get("in_sync", True):
            st.error("ChromaDB / BM25 index out of sync!")
    else:
        st.error(f"Cannot reach backend at {API_BASE_URL}")

    st.divider()

    # Upload Files
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "PDF, DOCX, TXT, MD, CSV, XLSX, PNG, JPG, HTML",
        type=["pdf", "docx", "txt", "md", "markdown", "csv", "xlsx", "png", "jpg", "jpeg", "html", "htm"],
        accept_multiple_files=True,
    )
    if st.button("Ingest Uploaded Files", use_container_width=True, disabled=not uploaded_files):
        files_payload = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in uploaded_files]
        with st.spinner("Uploading and queueing ingestion..."):
            ok, res = api_post("/documents/upload", files=files_payload, timeout=120.0)
        if ok:
            for item in res.get("results", []):
                status = item.get("status")
                if status == "queued":
                    st.success(f"Queued: `{item['filename']}` (v{item.get('version', 1)})")
                elif status == "skipped_duplicate":
                    st.info(f"Duplicate skipped: `{item['filename']}` (matches `{item.get('duplicate_of')}`)")
                else:
                    st.error(f"Rejected `{item['filename']}`: {item.get('error')}")
            st.rerun()
        else:
            st.error(f"Upload failed: {res}")

    # Universal URL Ingestion
    st.subheader("Add URL")
    url_input = st.text_input(
        "URL",
        placeholder="https://... (article, docs, GitHub, PDF, LeetCode)",
        label_visibility="collapsed",
    )
    if st.button("Add URL", use_container_width=True, disabled=not url_input.strip()):
        with st.spinner("Fetching, parsing, and indexing URL..."):
            ok, res = api_post("/ingest/url", json={"url": url_input.strip()}, timeout=120.0)
        if ok:
            st.success(
                f"Indexed: **{res.get('title', res.get('url'))}** "
                f"({res.get('chunk_count', 0)} chunk(s))"
            )
            st.rerun()
        else:
            st.error(f"URL failed: {res}")

    # Ingestion Jobs Status
    jobs_resp = api_get("/jobs?limit=8", timeout=5.0)
    jobs = (jobs_resp or {}).get("jobs", [])
    active_jobs = [j for j in jobs if j.get("status") in {"queued", "running"}]
    with st.expander(f"Ingestion Jobs ({len(active_jobs)} active)", expanded=bool(active_jobs)):
        if st.button("Refresh Status", use_container_width=True):
            st.rerun()
        for j in jobs[:6]:
            st_label = j.get("status", "unknown")
            icon = {"ready": "✅", "running": "⏳", "queued": "🕒", "skipped_duplicate": "⏭️", "failed": "❌"}.get(st_label, "•")
            st.markdown(f"{icon} **{j.get('filename', '')[:32]}** — `{st_label}` ({j.get('stage', '')})")
            if st_label in {"running", "queued"}:
                st.progress(min(max(float(j.get("progress", 0.0)), 0.0), 1.0))
            elif st_label == "ready":
                st.caption(
                    f"+{j.get('chunks_added', 0)} added, ~{j.get('chunks_updated', 0)} updated, "
                    f"-{j.get('chunks_removed', 0)} removed, {j.get('chunks_skipped', 0)} skipped"
                )
            elif j.get("error_message"):
                st.caption(f"Note: {j['error_message'][:180]}")

    st.divider()

    # Document Library & Multi-Doc Selector
    st.subheader("Document Library")
    docs_resp = api_get("/documents", timeout=8.0)
    documents = (docs_resp or {}).get("documents", [])
    ready_docs = [d for d in documents if d.get("status") == "ready"]

    search_all = st.checkbox("Search ALL ready documents", value=st.session_state.search_all_docs)
    st.session_state.search_all_docs = search_all

    active_doc_ids: list[str] | None = None
    if not search_all:
        doc_options = {f"{d['filename']} (v{d['version']})": d["doc_id"] for d in ready_docs}
        chosen_labels = st.multiselect(
            "Select documents to query / compare:",
            options=list(doc_options.keys()),
            default=[k for k, v in doc_options.items() if v in st.session_state.selected_doc_ids],
        )
        active_doc_ids = [doc_options[lbl] for lbl in chosen_labels]
        st.session_state.selected_doc_ids = active_doc_ids
    else:
        active_doc_ids = None

    if not documents:
        st.caption("No documents uploaded yet.")
    else:
        for d in documents:
            doc_id = d["doc_id"]
            status_icon = {"ready": "🟢", "processing": "🟡", "pending": "🟡", "failed": "🔴"}.get(d["status"], "⚪")
            col_d1, col_d2 = st.columns([4, 1])
            with col_d1:
                st.markdown(f"{status_icon} **{d['filename']}** `v{d['version']}`")
                st.caption(
                    f"{d['source_type'].upper()} · {d['page_count']}p · "
                    f"T:{d['text_count']} · Tbl:{d['table_count']} · Img:{d['image_count']} · Chk:{d['chunk_count']}"
                )
            with col_d2:
                if st.button("🗑️", key=f"del_{doc_id}", help=f"Delete {d['filename']} everywhere"):
                    ok, res = api_delete(f"/documents/{doc_id}")
                    if ok:
                        if doc_id in st.session_state.selected_doc_ids:
                            st.session_state.selected_doc_ids.remove(doc_id)
                        st.success("Deleted")
                        st.rerun()
                    else:
                        st.error(f"Delete failed: {res}")

    st.divider()

    # Chat Sessions
    st.subheader("Chat Sessions")
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.session_id = None
        st.session_state.messages = []
        st.rerun()

    sess_resp = api_get("/sessions", timeout=5.0)
    sessions = (sess_resp or {}).get("sessions", [])
    for s in sessions[:10]:
        sid = s["session_id"]
        label = ("▶ " if sid == st.session_state.session_id else "") + (s.get("title") or "Untitled Chat")[:28]
        cs1, cs2 = st.columns([4, 1])
        with cs1:
            if st.button(label, key=f"sess_{sid}", use_container_width=True):
                load_session_messages(sid)
                st.rerun()
        with cs2:
            if st.button("✕", key=f"delsess_{sid}", help="Delete session"):
                api_delete(f"/sessions/{sid}")
                if st.session_state.session_id == sid:
                    st.session_state.session_id = None
                    st.session_state.messages = []
                st.rerun()


# ----------------------------------------------------------------------
# Main Chat Area
# ----------------------------------------------------------------------
st.header("Evidence-Based Multimodal Chat")
if active_doc_ids is None:
    st.caption(f"Scope: **All {len(ready_docs)} ready document(s)**")
elif active_doc_ids:
    st.caption(f"Scope: **{len(active_doc_ids)} selected document(s)**")
else:
    st.warning("Select at least one document in the sidebar, or enable 'Search ALL ready documents'.")

# Render history
for idx, msg in enumerate(st.session_state.messages):
    role = msg.get("role", "user")
    with st.chat_message(role):
        if role == "assistant":
            msg_citations = msg.get("citations") or []
            if msg.get("web_search_used") or has_web_citations(msg_citations):
                st.markdown(
                    '<span class="web-fallback-banner">🌐 Web Search Fallback (Not in uploaded documents)</span>',
                    unsafe_allow_html=True,
                )
            if msg.get("rewritten_query"):
                st.caption(f"🔍 *Standalone query:* `{msg['rewritten_query']}`")
            if msg.get("abstained"):
                st.warning("Abstained due to insufficient grounded evidence.")
            st.markdown(format_answer_with_badges(msg.get("content", "")), unsafe_allow_html=True)
            render_citations_panel(msg_citations, key_prefix=f"hist_{idx}")
        else:
            st.markdown(msg.get("content", ""))

# Chat input
prompt = st.chat_input("Ask across text, tables, charts, and diagrams...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_box = st.empty()
        banner_box = st.empty()
        meta_box = st.empty()
        answer_box = st.empty()
        citations_out: list[dict[str, Any]] = []
        rewritten_q: str | None = None
        abstained = False
        web_search_used = False
        dropped_ids: list[str] = []
        acc_text = ""

        try:
            for event_name, data in stream_chat(prompt, st.session_state.session_id, active_doc_ids):
                if event_name == "status":
                    stage = data.get("stage", "")
                    status_box.caption(f"⏳ {stage.replace('_', ' ').title()}...")
                elif event_name == "meta":
                    st.session_state.session_id = data.get("session_id") or st.session_state.session_id
                    rewritten_q = data.get("rewritten_query")
                    web_search_used = bool(data.get("web_search_used", False))
                    if web_search_used:
                        banner_box.markdown(
                            '<span class="web-fallback-banner">🌐 Web Search Fallback (Not in uploaded documents)</span>',
                            unsafe_allow_html=True,
                        )
                    notes = []
                    if data.get("routed_collections") == ["inline_url"]:
                        notes.append("Inline URL auto-fetch (grounded [W#])")
                    elif web_search_used:
                        notes.append("Gemini Google Search grounding / web fallback")
                    elif data.get("fast_path"):
                        notes.append("SQLite manifest fast-path")
                    elif data.get("routed_collections"):
                        notes.append("Collections: " + ", ".join(c.replace("_collection", "") for c in data["routed_collections"]))
                    if data.get("images_used"):
                        notes.append(f"{data['images_used']} raw PNG image(s) sent to Gemini")
                    if data.get("retry_used"):
                        notes.append("retry rewrite triggered")
                    caption_parts = []
                    if rewritten_q:
                        caption_parts.append(f"🔍 *Standalone query:* `{rewritten_q}`")
                    if notes:
                        caption_parts.append(" · ".join(notes))
                    if caption_parts:
                        meta_box.caption(" | ".join(caption_parts))
                elif event_name == "token":
                    status_box.empty()
                    acc_text += data.get("text", "")
                    answer_box.markdown(format_answer_with_badges(acc_text) + "▌", unsafe_allow_html=True)
                elif event_name == "citations":
                    citations_out = data.get("citations") or []
                    dropped_ids = data.get("dropped_citations") or []
                    abstained = bool(data.get("abstained", False))
                    if data.get("web_search_used") or has_web_citations(citations_out):
                        web_search_used = True
                        banner_box.markdown(
                            '<span class="web-fallback-banner">🌐 Web Search Fallback (Not in uploaded documents)</span>',
                            unsafe_allow_html=True,
                        )
                elif event_name == "error":
                    st.error(data.get("message", "Unknown streaming error"))
                elif event_name == "done":
                    status_box.empty()
                    if data.get("session_id"):
                        st.session_state.session_id = data["session_id"]

            answer_box.markdown(format_answer_with_badges(acc_text), unsafe_allow_html=True)
            if abstained:
                st.warning("Abstained due to insufficient grounded evidence.")
            if dropped_ids:
                st.caption(f"🛡️ Dropped invalid/hallucinated citation tag(s): {', '.join(dropped_ids)}")
            render_citations_panel(citations_out, key_prefix="live_last")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": acc_text,
                    "rewritten_query": rewritten_q,
                    "citations": citations_out,
                    "abstained": abstained,
                    "web_search_used": web_search_used,
                }
            )
        except Exception as exc:
            status_box.empty()
            st.error(f"Chat request failed: {exc}")
