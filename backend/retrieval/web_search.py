"""Grounded Live Web Search Fallback via Gemini Google Search grounding.

Strict rules:
- Local RAG (ChromaDB + BM25 + reranker) ALWAYS runs first.
- Document-scoped queries (PDFs, tables, metrics, equations, citations) are
  deterministically blocked from web fallback and continue to abstain.
- Web search runs ONLY when local evidence is insufficient AND a lightweight
  classifier confirms an open-ended real-world / entity background query.
- Uses gemini-3.5-flash-lite with tools=[{"google_search": {}}].
- Extracts real URLs and titles strictly from grounding_metadata.grounding_chunks
  (never invents or guesses URLs).
- Labels every web evidence item distinctly with source_type="web_search" and
  IDs [W1], [W2], ... — never mixes into ChromaDB, BM25, or doc_manifest.
"""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from backend.config import settings
from backend.llm_client import GeminiConfigError, gemini_client

logger = logging.getLogger(__name__)

WIKIPEDIA_USER_AGENT = "MultimodalRAGApp/1.0 (local evidence-based RAG fallback)"
WIKIPEDIA_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
WIKIPEDIA_SEARCH_URL = "https://en.wikipedia.org/w/api.php"

# Exact system prompt required for grounded web search fallback
WEB_SEARCH_SYSTEM_PROMPT = (
    "Answer strictly using facts returned by the Google Search results. "
    "Do not invent dates, roles, or numbers. If the search results do not confirm a fact, omit it. "
    "Clearly state concise factual bullets."
)

# Deterministic veto patterns: queries targeting uploaded documents, tables, metrics, or equations
_DOC_SCOPED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:in|from|of|on|per|according\s+to)\s+(?:this|the|that|my|our|uploaded|attached)\s+(?:pdf|doc|document|file|report|paper|article|spreadsheet|workbook|sheet|excel|csv|slide|deck|html|page)\b", re.IGNORECASE),
    re.compile(r"\b(?:this|the|my|our)\s+(?:pdf|document|uploaded\s+file|attached\s+file|spreadsheet|workbook)\b", re.IGNORECASE),
    re.compile(r"\b(?:page|table|tbl\.?|figure|fig\.?|chart|diagram|exhibit|section|slide|sheet|row|column)\s+\d+\b", re.IGNORECASE),
    re.compile(r"\b(?:based\s+on|cited\s+in|mentioned\s+in|shown\s+in|stated\s+in)\s+(?:the\s+|this\s+)?(?:doc|document|pdf|report|table|chart|file|context|text)\b", re.IGNORECASE),
    re.compile(r"\b(?:equation|formula|derivation|balance\s+sheet|income\s+statement|cash\s+flow|ebitda|p&l|revenue\s+table|financial\s+statement|citation|citations|source\s+page|bounding\s+box|bbox)\b", re.IGNORECASE),
    re.compile(r"\b(?:uploaded\s+documents?|provided\s+documents?|in\s+the\s+context|internal\s+report|my\s+notes|our\s+q[1-4]|fy\s*20\d{2}\s+report)\b", re.IGNORECASE),
)

# Heuristic patterns indicating an open-ended general/biographical/entity follow-up
_ENTITY_FOLLOWUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*who\s+(?:is|was|are|were)\s+.+", re.IGNORECASE),
    re.compile(r"\b(?:tell\s+me\s+(?:more\s+)?about|say\s+(?:some|a\s+few)\s+(?:lines|words|facts)\s+about|write\s+(?:some|a\s+few)\s+lines\s+about|brief\s+(?:me\s+)?on|give\s+(?:me\s+)?(?:background|bio|biography|overview|info|information)\s+(?:on|about)|biography\s+of|background\s+(?:on|of)|history\s+of|what\s+is\s+(?:he|she|they|this\s+person)\s+known\s+for|what\s+does\s+(?:he|she|they)\s+do)\b", re.IGNORECASE),
    re.compile(r"\b(?:when\s+was\s+(?:he|she|they)\s+born|where\s+is\s+(?:he|she|they)\s+from|what\s+is\s+(?:his|her|their)\s+(?:role|job|position|title|background|bio|career))\b", re.IGNORECASE),
)


def is_document_scoped_query(text: str) -> bool:
    """Return True if the query explicitly targets uploaded documents, metrics, tables, or equations."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    return any(pat.search(cleaned) for pat in _DOC_SCOPED_PATTERNS)


def looks_like_entity_followup(text: str) -> bool:
    """Fast heuristic check for open-ended entity/biographical queries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return any(pat.search(cleaned) for pat in _ENTITY_FOLLOWUP_PATTERNS)


def should_trigger_web_fallback(
    *,
    question: str,
    rewritten_query: str,
    local_context_summary: str = "",
    history: list[dict[str, str]] | None = None,
) -> tuple[bool, str, str]:
    """Decide whether to invoke Gemini Google Search grounding fallback.

    Returns:
        (should_search, search_query, reason)
    """
    if not settings.ENABLE_WEB_SEARCH_FALLBACK:
        return False, "", "web_search_disabled"

    # Hard veto: document-specific queries MUST continue to abstain
    if is_document_scoped_query(question):
        return False, "", "document_scoped_question"
    if rewritten_query and is_document_scoped_query(rewritten_query):
        return False, "", "document_scoped_rewritten_query"

    # Check if classifier can confirm an open-ended general entity/background request
    try:
        verdict = gemini_client.classify_web_fallback(
            question=question,
            rewritten_query=rewritten_query or question,
            local_context_summary=local_context_summary,
            history=history,
        )
    except GeminiConfigError as exc:
        logger.debug("Web fallback classifier skipped (Gemini not configured): %s", exc)
        return False, "", "gemini_not_configured"
    except Exception as exc:
        logger.warning("Web fallback classifier failed closed: %s", exc)
        return False, "", f"classifier_error:{exc}"

    allow = bool(verdict.get("allow_web_search", False))
    search_query = (verdict.get("search_query") or "").strip()
    entity = (verdict.get("entity_or_topic") or "").strip()
    reason = (verdict.get("reason") or "").strip() or "classified"

    if not allow:
        return False, "", reason

    # Extra safety: if classifier produced an empty query, build safely from entity or rewritten query
    final_query = search_query or entity or rewritten_query or question
    if not final_query.strip() or is_document_scoped_query(final_query):
        return False, "", "empty_or_doc_scoped_search_query"

    return True, final_query.strip(), reason


def _is_valid_http_url(url: str) -> bool:
    if not url:
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _domain_label(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower()
        return host[4:] if host.startswith("www.") else (host or "web")
    except Exception:
        return "web"


def _build_web_evidence_and_annotate(
    answer_text: str,
    grounding_chunks: list[dict[str, str]],
    grounding_supports: list[dict[str, Any]],
    *,
    max_sources: int | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Build distinctly labeled [W#] web evidence items from verified grounding_chunks.

    Inserts [W#] citations strictly based on Gemini grounding_supports byte offsets
    (never invents URLs or sources).
    """
    cap = max_sources if max_sources is not None else settings.WEB_SEARCH_MAX_SOURCES

    # Map original grounding chunk index -> new W# evidence ID (deduped by URL)
    raw_idx_to_wid: dict[int, str] = {}
    url_to_wid: dict[str, str] = {}
    wid_to_item: dict[str, dict[str, Any]] = {}
    wid_snippets: dict[str, list[str]] = {}
    ordered_wids: list[str] = []

    for ch in grounding_chunks:
        url = (ch.get("url") or "").strip()
        if not _is_valid_http_url(url):
            continue
        raw_idx = int(ch.get("index", 0))
        if url in url_to_wid:
            raw_idx_to_wid[raw_idx] = url_to_wid[url]
            continue
        if len(ordered_wids) >= cap:
            continue

        wid = f"W{len(ordered_wids) + 1}"
        title = (ch.get("title") or "").strip() or _domain_label(url)
        domain = _domain_label(url)
        url_to_wid[url] = wid
        raw_idx_to_wid[raw_idx] = wid
        ordered_wids.append(wid)
        wid_snippets[wid] = []
        wid_to_item[wid] = {
            "evidence_id": wid,
            "source_type": "web_search",
            "element_type": "web_search",
            "title": title,
            "url": url,
            "filename": title,
            "page_number": None,
            "section": "Web Search",
            "snippet": "",
            "full_content": "",
            "grounding_label": f"Google Search grounding · {domain}",
            "domain": domain,
            "asset_path": None,
            "asset_url": None,
            "bbox": None,
            "score": None,
        }

    if not ordered_wids:
        return answer_text, []

    # Collect genuine grounding snippet text per [W#] and prepare byte-offset insertions
    insertions: list[tuple[int, str]] = []
    for sup in grounding_supports:
        seg_text = (sup.get("text") or "").strip()
        chunk_indices = sup.get("chunk_indices") or []
        end_index = sup.get("end_index")

        mapped_wids: list[str] = []
        for ci in chunk_indices:
            wid = raw_idx_to_wid.get(int(ci))
            if wid and wid not in mapped_wids:
                mapped_wids.append(wid)
                if seg_text and seg_text not in wid_snippets[wid]:
                    wid_snippets[wid].append(seg_text)

        if mapped_wids and isinstance(end_index, int) and end_index > 0:
            tag = " " + "".join(f"[{w}]" for w in mapped_wids)
            insertions.append((end_index, tag))

    # Populate snippets from real grounding supports (or concise domain label if absent)
    web_citations: list[dict[str, Any]] = []
    for wid in ordered_wids:
        item = wid_to_item[wid]
        snippets = wid_snippets.get(wid) or []
        combined_snippet = " ... ".join(snippets[:2]).strip()
        if not combined_snippet:
            combined_snippet = f"Verified Google Search grounding source: {item['title']}"
        item["snippet"] = combined_snippet[:500]
        item["full_content"] = combined_snippet[:1500]
        web_citations.append(item)

    # Insert [W#] tags cleanly using UTF-8 byte offsets (descending order keeps offsets valid)
    annotated = answer_text
    if insertions:
        # Merge tags that land on the exact same byte offset
        by_offset: dict[int, list[str]] = {}
        for offset, tag in insertions:
            for wid in re.findall(r"W\d+", tag):
                bucket = by_offset.setdefault(offset, [])
                if wid not in bucket:
                    bucket.append(wid)

        raw_bytes = answer_text.encode("utf-8")
        for offset in sorted(by_offset.keys(), reverse=True):
            if 0 < offset <= len(raw_bytes):
                # Avoid splitting a multi-byte UTF-8 sequence if offset is slightly off
                try:
                    raw_bytes[:offset].decode("utf-8")
                except UnicodeDecodeError:
                    continue
                tag_bytes = (" " + "".join(f"[{w}]" for w in by_offset[offset])).encode("utf-8")
                raw_bytes = raw_bytes[:offset] + tag_bytes + raw_bytes[offset:]
        annotated = raw_bytes.decode("utf-8", errors="ignore")

    return annotated.strip(), web_citations


def _format_extract_bullets(extract: str, *, max_bullets: int = 5) -> str:
    """Split a Wikipedia extract strictly into concise factual bullets labeled [W1].

    Adds nothing beyond the returned Wikipedia summary text.
    """
    cleaned = re.sub(r"\s+", " ", (extract or "").strip())
    if not cleaned:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    selected = sentences[:max_bullets] if sentences else [cleaned]
    return "\n".join(f"- {sent} [W1]" for sent in selected)


def fetch_wikipedia_fallback(query: str, *, timeout: float = 10.0) -> dict[str, Any] | None:
    """Free Wikipedia REST API fallback when Gemini Google Search grounding fails or is empty.

    1. Tries https://en.wikipedia.org/api/rest_v1/page/summary/{url_encoded_query}
    2. On 404 (or missing extract), searches via en.wikipedia.org/w/api.php (srlimit=1)
       and fetches the top result's /page/summary/{title}.
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return None

    headers = {"User-Agent": WIKIPEDIA_USER_AGENT, "Accept": "application/json"}

    def _get_summary(client: httpx.Client, page_title: str) -> tuple[int, dict[str, Any] | None]:
        encoded = quote(page_title.strip().replace(" ", "_"), safe="")
        url = WIKIPEDIA_SUMMARY_URL.format(title=encoded)
        resp = client.get(url)
        if resp.status_code == 404:
            return 404, None
        resp.raise_for_status()
        data = resp.json()
        return resp.status_code, data if isinstance(data, dict) else None

    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            status, summary = _get_summary(client, cleaned)

            if status == 404 or not summary or not (summary.get("extract") or "").strip():
                search_resp = client.get(
                    WIKIPEDIA_SEARCH_URL,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": cleaned,
                        "format": "json",
                        "srlimit": 1,
                    },
                )
                search_resp.raise_for_status()
                search_data = search_resp.json()
                hits = (search_data.get("query") or {}).get("search") or []
                if not hits:
                    logger.info("Wikipedia search returned no results for '%s'.", cleaned)
                    return None
                top_title = str(hits[0].get("title") or "").strip()
                if not top_title:
                    return None
                _, summary = _get_summary(client, top_title)
    except Exception as exc:
        logger.warning("Wikipedia REST fallback failed for '%s': %s", cleaned, exc)
        return None

    if not summary:
        return None

    extract = (summary.get("extract") or "").strip()
    if not extract:
        return None

    title = str(summary.get("title") or cleaned).strip()
    page_url = str(((summary.get("content_urls") or {}).get("desktop") or {}).get("page") or "").strip()
    if not _is_valid_http_url(page_url):
        logger.info("Wikipedia summary missing valid content_urls.desktop.page for '%s'.", title)
        return None

    bullet_answer = _format_extract_bullets(extract)
    if not bullet_answer:
        return None

    evidence_item = {
        "evidence_id": "W1",
        "source_type": "web_search",
        "element_type": "web_search",
        "title": title,
        "url": page_url,
        "filename": title,
        "page_number": None,
        "section": "Web Search",
        "snippet": extract[:500],
        "full_content": extract[:1500],
        "grounding_label": "Wikipedia REST API fallback · en.wikipedia.org",
        "domain": "en.wikipedia.org",
        "asset_path": None,
        "asset_url": None,
        "bbox": None,
        "score": None,
    }
    return {
        "answer": bullet_answer,
        "citations": [evidence_item],
        "model": "wikipedia-rest-v1",
        "web_search_queries": [cleaned],
        "search_query": cleaned,
    }


def run_web_search_fallback(
    *,
    search_query: str,
    original_question: str,
    entity_context: str = "",
) -> dict[str, Any] | None:
    """Execute grounded Google Search fallback via gemini-3.5-flash-lite.

    Automatically falls back to Wikipedia's free REST summary API on any Gemini
    error (e.g. 429 RESOURCE_EXHAUSTED) or empty grounding result.
    """
    wiki_query = search_query.strip() or original_question.strip()
    prompt = wiki_query
    if entity_context.strip():
        prompt = (
            f"User question: {original_question.strip()}\n"
            f"Resolved search topic: {search_query.strip()}\n"
            f"Context identifying the entity (from user's document/image): {entity_context.strip()[:400]}\n\n"
            "Provide concise factual bullets using only verified Google Search results."
        )

    try:
        result = gemini_client.web_search_grounded(
            query=prompt,
            system_prompt=WEB_SEARCH_SYSTEM_PROMPT,
            model=settings.GEMINI_WEB_SEARCH_MODEL or "gemini-3.5-flash-lite",
        )
    except Exception as exc:
        logger.warning(
            "Grounded web search fallback failed (%s); falling back to Wikipedia REST API for '%s'.",
            exc,
            wiki_query,
        )
        return fetch_wikipedia_fallback(wiki_query)

    raw_text = (result.get("text") or "").strip()
    grounding_chunks = result.get("grounding_chunks") or []
    grounding_supports = result.get("grounding_supports") or []
    if not raw_text or not grounding_chunks:
        logger.info(
            "Gemini grounding returned empty result; falling back to Wikipedia REST API for '%s'.",
            wiki_query,
        )
        return fetch_wikipedia_fallback(wiki_query)

    annotated_answer, web_citations = _build_web_evidence_and_annotate(
        raw_text,
        grounding_chunks,
        grounding_supports,
    )
    if not web_citations:
        logger.info(
            "Gemini grounding had no valid HTTP(S) URLs; falling back to Wikipedia REST API for '%s'.",
            wiki_query,
        )
        return fetch_wikipedia_fallback(wiki_query)

    return {
        "answer": annotated_answer,
        "citations": web_citations,
        "model": result.get("model", settings.GEMINI_WEB_SEARCH_MODEL),
        "web_search_queries": result.get("web_search_queries") or [],
        "search_query": search_query,
    }
