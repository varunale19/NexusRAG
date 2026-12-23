"""Modality query router (using doc_manifest) and SQLite count/metadata fast-path."""

from __future__ import annotations

import re
from typing import Any

from backend.config import settings
from backend.storage.sqlite_db import sqlite_db

# Patterns for count/metadata questions answered directly from doc_manifest / SQLite
_COUNT_RE = re.compile(
    r"\b(?:how many|number of|total|count of|list (?:all|the))\s+"
    r"(?:uploaded\s+|indexed\s+|available\s+|my\s+)?"
    r"(docs?|documents?|files?|pdfs?|pages?|tables?|images?|charts?|diagrams?|figures?|visuals?|chunks?|sheets?)\b",
    re.IGNORECASE,
)
_TABLE_INTENT_RE = re.compile(
    r"\b(table|spreadsheet|excel|xlsx|csv|row|column|metric|revenue|budget|profit|total|compare|sheet|values?|figures?)\b",
    re.IGNORECASE,
)
_VISUAL_INTENT_RE = re.compile(
    r"\b(chart|graph|plot|diagram|figure|image|screenshot|architecture|flow|axis|axes|trend|bar|line|pie|visual|picture)\b",
    re.IGNORECASE,
)


def try_metadata_fast_path(
    question: str,
    selected_doc_ids: list[str] | None = None,
) -> dict[str, Any] | None:
    """Answer 'how many tables/pages/docs/images' directly from doc_manifest / SQLite.

    Returns a ready-to-return response dict if matched, else None.
    """
    q = (question or "").strip()
    # Skip fast-path if the question is asking for analytical content inside tables/charts
    analytical_markers = ("what is the", "why ", "explain", "describe", "compare the values", "trend", "highest", "lowest", "average", "sum of")
    low = q.lower()
    if any(m in low for m in analytical_markers):
        return None

    m = _COUNT_RE.search(q)
    if not m:
        return None

    target = m.group(1).lower()
    manifests = sqlite_db.get_manifests(doc_ids=selected_doc_ids, ready_only=True)
    scope_label = (
        f"the {len(manifests)} selected document(s)"
        if selected_doc_ids is not None
        else f"all {len(manifests)} indexed document(s)"
    )

    if not manifests:
        return {
            "answer": "There are currently **0 ready documents** indexed matching your selection.",
            "citations": [],
            "fast_path": True,
            "abstained": False,
        }

    total_pages = sum(int(d["page_count"]) for d in manifests)
    total_tables = sum(int(d["table_count"]) for d in manifests)
    total_images = sum(int(d["image_count"]) for d in manifests)
    total_texts = sum(int(d["text_count"]) for d in manifests)
    total_chunks = sum(int(d["chunk_count"]) for d in manifests)

    per_doc_lines = []
    citations = []
    for idx, d in enumerate(manifests, start=1):
        eid = f"E{idx}"
        per_doc_lines.append(
            f"- **{d['filename']}** ({d['source_type'].upper()}): "
            f"{d['page_count']} page(s), {d['table_count']} table(s), "
            f"{d['image_count']} image(s)/chart(s), {d['chunk_count']} chunk(s) [{eid}]"
        )
        citations.append(
            {
                "evidence_id": eid,
                "doc_id": d["doc_id"],
                "filename": d["filename"],
                "page_number": 1,
                "section": "Document Manifest",
                "element_type": "metadata",
                "snippet": (
                    f"pages={d['page_count']}, text_elements={d['text_count']}, "
                    f"tables={d['table_count']}, images/charts={d['image_count']}, chunks={d['chunk_count']}"
                ),
                "full_content": "",
                "asset_path": None,
                "asset_url": None,
                "bbox": None,
                "score": None,
            }
        )

    if target.startswith(("doc", "file", "pdf")):
        headline = f"There are **{len(manifests)}** indexed document(s) in {scope_label}:"
    elif target.startswith(("page", "sheet")):
        headline = f"There are **{total_pages}** total page(s)/sheet(s) across {scope_label}:"
    elif target.startswith("table"):
        headline = f"There are **{total_tables}** extracted table(s) across {scope_label}:"
    elif target.startswith(("image", "chart", "diagram", "figure", "visual")):
        headline = f"There are **{total_images}** extracted image(s)/chart(s)/diagram(s) across {scope_label}:"
    elif target.startswith("chunk"):
        headline = f"There are **{total_chunks}** indexed chunk(s) across {scope_label} (plus {total_texts} text element(s)):"
    else:
        headline = (
            f"Summary across {scope_label}: **{len(manifests)}** document(s), **{total_pages}** page(s), "
            f"**{total_tables}** table(s), **{total_images}** image(s)/chart(s), **{total_chunks}** chunk(s)."
        )

    answer = headline + "\n\n" + "\n".join(per_doc_lines)
    return {
        "answer": answer,
        "citations": citations,
        "fast_path": True,
        "abstained": False,
    }


def route_collections(
    query: str,
    selected_doc_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Use doc_manifest to skip empty collections and identify active modalities."""
    manifests = sqlite_db.get_manifests(doc_ids=selected_doc_ids, ready_only=True)
    if not manifests:
        return {
            "collections": [],
            "ready_doc_ids": [],
            "manifests": [],
            "intent": "none",
        }

    has_text = any(m["has_text"] for m in manifests)
    has_table = any(m["has_table"] for m in manifests)
    has_image = any(m["has_image"] for m in manifests)

    active: list[str] = []
    if has_text:
        active.append(settings.TEXT_COLLECTION)
    if has_table:
        active.append(settings.TABLE_COLLECTION)
    if has_image:
        active.append(settings.IMAGE_COLLECTION)

    # Intent tagging (note: we still search all non-empty collections for cross-modal recall
    # unless empty, while giving downstream fusion a light priority awareness)
    want_table = bool(_TABLE_INTENT_RE.search(query))
    want_visual = bool(_VISUAL_INTENT_RE.search(query))
    if want_table and want_visual:
        intent = "multimodal_table_visual"
    elif want_table:
        intent = "table"
    elif want_visual:
        intent = "visual"
    else:
        intent = "general"

    # If user explicitly asks for docs with specific IDs, restrict to ready ones
    ready_ids = [m["doc_id"] for m in manifests]
    return {
        "collections": active,
        "ready_doc_ids": ready_ids,
        "manifests": manifests,
        "intent": intent,
    }
