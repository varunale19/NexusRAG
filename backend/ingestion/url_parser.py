"""Universal URL parser with SSRF protection and smart multi-handler routing.

Handlers:
1. Direct PDF URLs (Content-Type: application/pdf or .pdf path):
   Downloads bytes (max MAX_URL_PDF_BYTES, default 25 MB) and passes into
   the existing PDF ingestion pipeline (Docling / PyMuPDF / PaddleOCR).
2. LeetCode / Code Problem URLs (leetcode.com/problems/<slug>/):
   Fetches title, difficulty, topic tags, description, examples, and constraints
   via LeetCode's public GraphQL endpoint and converts HTML to clean Markdown.
3. Universal Web Page Fallback (articles, docs, blogs, GitHub repos/READMEs, etc.):
   Lightweight httpx fetch (10s timeout, redirect-safe, realistic User-Agent),
   readable main-content extraction via trafilatura -> readability-lxml ->
   BeautifulSoup fallback preserving headings, paragraphs, code blocks, and tables.
   Gracefully handles JS-rendered SPAs / blocked sites with optional Jina Reader
   fallback (`ENABLE_JINA_READER_FALLBACK=true`).
"""

from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag

from backend.config import settings
from backend.ingestion.hasher import sha256_text, stable_element_id
from backend.ingestion.table_extractor import (
    build_table_summary,
    extract_units_from_headers,
    parse_markdown_table_string,
    rows_to_markdown,
)
from backend.security.url_safety import UnsafeURLError, safe_fetch_bytes, validate_url

logger = logging.getLogger(__name__)

REALISTIC_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

LEETCODE_GRAPHQL_URL = "https://leetcode.com/graphql/"
LEETCODE_SLUG_RE = re.compile(
    r"^/problems/([a-z0-9\-]+)(?:/|$)",
    re.IGNORECASE,
)
YOUTUBE_OEMBED_URL = "https://www.youtube.com/oembed"
YOUTUBE_VIDEO_ID_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|embed/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})(?:[?&#/]|$)",
    re.IGNORECASE,
)
INLINE_URL_RE = re.compile(r"https?://[^\s<>'\"`\]\)]+", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")

_MIN_EXTRACTED_CHARS = 120
_STRIP_TAGS = ("script", "style", "noscript", "svg", "nav", "footer", "aside", "form", "iframe", "button", "header")
_NOISE_ATTR_RE = re.compile(
    r"\b(?:ad|ads|advert|banner|cookie|consent|popup|modal|sidebar|newsletter|subscribe|social-share|share-buttons|comments?|related-posts|promo|breadcrumb|toolbar)\b",
    re.IGNORECASE,
)


class URLFetchError(RuntimeError):
    """Raised when a URL cannot be fetched or yields insufficient readable content."""


# ----------------------------------------------------------------------
# URL Extraction & Handler Detection
# ----------------------------------------------------------------------
def extract_urls_from_text(text: str, *, max_urls: int = 3) -> list[str]:
    """Extract unique http(s) URLs from a user chat message, stripping trailing punctuation."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for match in INLINE_URL_RE.findall(text):
        cleaned = match.rstrip(".,;:!?`'\"")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            found.append(cleaned)
            if len(found) >= max_urls:
                break
    return found


def is_pdf_url(url: str, content_type: str = "") -> bool:
    """Return True if the URL path ends with .pdf or Content-Type is application/pdf."""
    if content_type and "application/pdf" in content_type.lower():
        return True
    parsed = urlparse(url.strip())
    return parsed.path.lower().endswith(".pdf")


def extract_leetcode_slug(url: str) -> str | None:
    """Extract problem slug from leetcode.com/problems/<slug>/ URLs."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if host not in {"leetcode.com", "www.leetcode.com"}:
        return None
    m = LEETCODE_SLUG_RE.match(parsed.path or "")
    return m.group(1).lower() if m else None


def extract_youtube_video_id(url: str) -> str | None:
    """Extract the 11-character video_id from YouTube watch, youtu.be, shorts, embed, or live URLs."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if host not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtu.be"}:
        return None
    m = YOUTUBE_VIDEO_ID_RE.search(cleaned)
    return m.group(1) if m else None


# ----------------------------------------------------------------------
# HTML -> Clean Markdown Converter (preserves headings, code, tables, lists)
# ----------------------------------------------------------------------
def _inline_html_to_md(node: Any) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""
    name = node.name.lower()
    if name in {"script", "style", "noscript", "svg"}:
        return ""
    if name == "br":
        return "\n"
    if name == "code" and node.find_parent("pre") is None:
        return f"`{node.get_text()}`"
    if name in {"strong", "b"}:
        inner = "".join(_inline_html_to_md(c) for c in node.children).strip()
        return f"**{inner}**" if inner else ""
    if name in {"em", "i"}:
        inner = "".join(_inline_html_to_md(c) for c in node.children).strip()
        return f"*{inner}*" if inner else ""
    if name == "sup":
        return f"^{node.get_text(strip=True)}"
    if name == "sub":
        return f"_{node.get_text(strip=True)}"
    if name == "a":
        label = "".join(_inline_html_to_md(c) for c in node.children).strip()
        href = (node.get("href") or "").strip()
        if href.startswith(("http://", "https://")) and label:
            return f"[{label}]({href})"
        return label
    return "".join(_inline_html_to_md(c) for c in node.children)


def _node_is_noise(tag: Tag) -> bool:
    if not isinstance(tag, Tag):
        return False
    classes = " ".join(tag.get("class") or [])
    el_id = str(tag.get("id") or "")
    role = str(tag.get("role") or "").lower()
    if role in {"navigation", "banner", "contentinfo", "complementary", "dialog"}:
        return True
    combined = f"{classes} {el_id}".strip()
    if combined and _NOISE_ATTR_RE.search(combined):
        # Never discard the main content container accidentally
        if tag.name.lower() in {"article", "main", "body", "html"}:
            return False
        return True
    return False


def html_fragment_to_markdown(html: str, *, strip_boilerplate: bool = True) -> tuple[str, str]:
    """Convert HTML into clean Markdown preserving headings, paragraphs, code blocks, lists, tables.

    Returns (markdown, page_title).
    """
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.string.strip() if soup.title and soup.title.string else ""

    if strip_boilerplate:
        for tag in soup.find_all(list(_STRIP_TAGS)):
            tag.decompose()
        for tag in list(soup.find_all(["div", "section", "ul", "span"])):
            if tag.decomposed or tag.attrs is None:
                continue
            if _node_is_noise(tag):
                tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    blocks: list[str] = []

    def _emit_table(tbl: Tag) -> None:
        rows: list[list[str]] = []
        for tr in tbl.find_all("tr"):
            cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(cells)
        md_tbl, _, _ = rows_to_markdown(rows)
        if md_tbl:
            blocks.append(md_tbl)

    def _walk(container: Tag) -> None:
        for child in container.children:
            if isinstance(child, NavigableString):
                txt = str(child).strip()
                if txt:
                    blocks.append(txt)
                continue
            if not isinstance(child, Tag):
                continue

            name = child.name.lower()
            if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                level = int(name[1])
                heading = re.sub(r"\s+", " ", child.get_text(" ", strip=True)).strip()
                if heading:
                    blocks.append(f"{'#' * level} {heading}")
            elif name == "pre":
                code_tag = child.find("code")
                lang = ""
                if code_tag:
                    for cls in code_tag.get("class") or []:
                        m = re.search(r"(?:language|lang)-([a-z0-9_+-]+)", str(cls), re.IGNORECASE)
                        if m:
                            lang = m.group(1)
                            break
                    code_text = code_tag.get_text()
                else:
                    code_text = child.get_text()
                code_text = code_text.strip("\n")
                if code_text.strip():
                    blocks.append(f"```{lang}\n{code_text}\n```")
            elif name == "table":
                _emit_table(child)
            elif name in {"ul", "ol"}:
                for idx, li in enumerate(child.find_all("li", recursive=False), start=1):
                    # Handle nested pre/code inside list items
                    li_text = re.sub(r"[ \t]+", " ", _inline_html_to_md(li)).strip()
                    if li_text:
                        prefix = f"{idx}." if name == "ol" else "-"
                        blocks.append(f"{prefix} {li_text}")
            elif name == "p":
                p_text = re.sub(r"[ \t]+", " ", _inline_html_to_md(child)).strip()
                if p_text:
                    blocks.append(p_text)
            elif name == "blockquote":
                q_text = re.sub(r"\s+", " ", _inline_html_to_md(child)).strip()
                if q_text:
                    blocks.append(f"> {q_text}")
            else:
                _walk(child)

    _walk(root)
    markdown = "\n\n".join(b for b in blocks if b.strip()).strip()
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)
    return markdown, title


def _extract_readable_markdown(html: str) -> tuple[str, str]:
    """Extract clean readable Markdown using trafilatura -> readability-lxml -> BeautifulSoup."""
    soup_title = ""
    try:
        s = BeautifulSoup(html, "lxml")
        if s.title and s.title.string:
            soup_title = s.title.string.strip()
    except Exception:
        pass

    # 1. Try trafilatura (optional dependency)
    try:
        import trafilatura

        extracted = trafilatura.extract(
            html,
            output_format="markdown",
            include_tables=True,
            include_formatting=True,
            include_links=False,
        )
        if extracted and len(extracted.strip()) >= _MIN_EXTRACTED_CHARS:
            return extracted.strip(), soup_title
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("trafilatura extraction failed: %s", exc)

    # 2. Try readability-lxml (optional dependency)
    try:
        from readability import Document

        doc = Document(html)
        summary_html = doc.summary(html_partial=True)
        r_title = (doc.short_title() or soup_title).strip()
        md, _ = html_fragment_to_markdown(summary_html, strip_boilerplate=True)
        if len(md.strip()) >= _MIN_EXTRACTED_CHARS:
            return md.strip(), r_title
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("readability-lxml extraction failed: %s", exc)

    # 3. Built-in BeautifulSoup structured HTML -> Markdown extractor
    md, bs_title = html_fragment_to_markdown(html, strip_boilerplate=True)
    return md.strip(), (bs_title or soup_title).strip()


# ----------------------------------------------------------------------
# Handler 1: Direct PDF URLs
# ----------------------------------------------------------------------
def _fetch_pdf_bytes_as_content(url: str, pdf_bytes: bytes, final_url: str, doc_id: str | None = None) -> dict[str, Any]:
    """Save downloaded PDF bytes temporarily and parse with the existing PDF pipeline."""
    from backend.ingestion.pdf_parser import parse_pdf

    if not pdf_bytes[:1024].lstrip().startswith(b"%PDF-"):
        raise URLFetchError(f"URL did not return a valid PDF document: {final_url}")

    parsed_name = Path(urlparse(final_url).path).name or "remote_document.pdf"
    if not parsed_name.lower().endswith(".pdf"):
        parsed_name = f"{parsed_name}.pdf"

    tmp_id = doc_id or f"inline_{sha256_text(final_url)[:10]}"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
            tf.write(pdf_bytes)
            tmp_path = Path(tf.name)
        elements, page_count = parse_pdf(tmp_path, tmp_id)
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    for el in elements:
        meta = el.setdefault("metadata", {})
        meta["url"] = final_url
        meta["title"] = parsed_name

    combined_md = "\n\n".join(el.get("content", "").strip() for el in elements if el.get("content", "").strip())
    return {
        "url": final_url,
        "title": parsed_name,
        "content": combined_md,
        "elements": elements,
        "page_count": page_count,
        "handler": "pdf_url",
        "content_type": "application/pdf",
    }


# ----------------------------------------------------------------------
# Handler 2: LeetCode GraphQL
# ----------------------------------------------------------------------
def parse_leetcode_question_payload(question_data: dict[str, Any], source_url: str) -> dict[str, Any]:
    """Convert a LeetCode GraphQL `data.question` dict into clean Markdown & metadata."""
    q_num = str(question_data.get("questionFrontendId") or question_data.get("questionId") or "").strip()
    raw_title = str(question_data.get("title") or "LeetCode Problem").strip()
    title = f"{q_num}. {raw_title}" if q_num else raw_title
    difficulty = str(question_data.get("difficulty") or "Unknown").strip()
    tags = [
        str(t.get("name") or "").strip()
        for t in (question_data.get("topicTags") or [])
        if isinstance(t, dict) and t.get("name")
    ]
    html_content = str(question_data.get("content") or "")
    body_md, _ = html_fragment_to_markdown(html_content, strip_boilerplate=False)

    sections: list[str] = [f"# {title}"]
    meta_lines = [f"- **Difficulty:** {difficulty}"]
    if tags:
        meta_lines.append(f"- **Topic Tags:** {', '.join(tags)}")
    meta_lines.append(f"- **URL:** {source_url}")
    sections.append("\n".join(meta_lines))

    if body_md:
        sections.append("## Problem Description\n\n" + body_md)

    sample_cases = str(question_data.get("exampleTestcases") or "").strip()
    if sample_cases:
        sections.append(f"## Example Testcases\n\n```\n{sample_cases}\n```")

    hints = [str(h).strip() for h in (question_data.get("hints") or []) if str(h).strip()]
    if hints:
        hint_md = "\n".join(f"{i}. {h}" for i, h in enumerate(hints, start=1))
        sections.append("## Hints\n\n" + hint_md)

    markdown = "\n\n".join(sections).strip()
    return {
        "url": source_url,
        "title": f"LeetCode {title}",
        "content": markdown,
        "handler": "leetcode_graphql",
        "content_type": "text/markdown",
        "metadata": {
            "difficulty": difficulty,
            "topic_tags": tags,
            "question_id": q_num,
        },
    }


def _fetch_leetcode_problem(url: str, slug: str) -> dict[str, Any]:
    safe_url = validate_url(url)
    validate_url(LEETCODE_GRAPHQL_URL)

    graphql_query = (
        "query questionData($titleSlug: String!) {"
        "  question(titleSlug: $titleSlug) {"
        "    questionId"
        "    questionFrontendId"
        "    title"
        "    difficulty"
        "    content"
        "    exampleTestcases"
        "    hints"
        "    topicTags { name slug }"
        "  }"
        "}"
    )
    headers = {
        "User-Agent": REALISTIC_USER_AGENT,
        "Content-Type": "application/json",
        "Referer": f"https://leetcode.com/problems/{slug}/",
        "Origin": "https://leetcode.com",
    }
    try:
        with httpx.Client(timeout=settings.URL_FETCH_TIMEOUT_SEC, follow_redirects=True) as client:
            resp = client.post(
                LEETCODE_GRAPHQL_URL,
                json={"query": graphql_query, "variables": {"titleSlug": slug}},
                headers=headers,
            )
            resp.raise_for_status()
            payload = resp.json()
    except Exception as exc:
        raise URLFetchError(f"Failed to fetch LeetCode problem '{slug}' via GraphQL: {exc}") from exc

    question_data = ((payload or {}).get("data") or {}).get("question")
    if not question_data or not question_data.get("content"):
        raise URLFetchError(
            f"LeetCode GraphQL returned no public description for '{slug}' (it may be premium or unavailable)."
        )
    return parse_leetcode_question_payload(question_data, safe_url)


# ----------------------------------------------------------------------
# Handler 2b: YouTube Video Transcripts (youtube-transcript-api + oEmbed)
# ----------------------------------------------------------------------
def _format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _snippet_fields(item: Any) -> tuple[str, float]:
    """Extract (text, start_sec) from either dict (v0.6.x) or FetchedTranscriptSnippet (v1.x)."""
    if isinstance(item, dict):
        return str(item.get("text") or ""), float(item.get("start") or 0.0)
    return str(getattr(item, "text", "") or ""), float(getattr(item, "start", 0.0) or 0.0)


def group_transcript_paragraphs(
    snippets: list[Any],
    *,
    target_chars: int = 480,
    max_window_sec: float = 45.0,
) -> list[str]:
    """Group caption snippets into readable timestamped Markdown paragraphs (e.g., `[02:15] ...`)."""
    paragraphs: list[str] = []
    buf: list[str] = []
    para_start: float | None = None
    buf_len = 0

    for item in snippets or []:
        raw_text, start = _snippet_fields(item)
        text = re.sub(r"\s+", " ", raw_text).strip()
        if not text:
            continue
        if para_start is None:
            para_start = start

        buf.append(text)
        buf_len += len(text) + 1
        elapsed = start - para_start

        ends_sentence = text.endswith((".", "?", "!"))
        if (buf_len >= target_chars and ends_sentence) or buf_len >= target_chars * 1.5 or elapsed >= max_window_sec:
            paragraphs.append(f"[{_format_timestamp(para_start)}] {' '.join(buf)}")
            buf = []
            para_start = None
            buf_len = 0

    if buf and para_start is not None:
        paragraphs.append(f"[{_format_timestamp(para_start)}] {' '.join(buf)}")

    return paragraphs


def _fetch_youtube_oembed(video_id: str) -> tuple[str, str]:
    """Fetch video title & channel name via YouTube's free oEmbed endpoint."""
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        with httpx.Client(timeout=settings.URL_FETCH_TIMEOUT_SEC, follow_redirects=True) as client:
            resp = client.get(
                YOUTUBE_OEMBED_URL,
                params={"url": watch_url, "format": "json"},
                headers={"User-Agent": REALISTIC_USER_AGENT},
            )
            if resp.status_code == 200:
                data = resp.json()
                title = str(data.get("title") or "").strip()
                author = str(data.get("author_name") or "").strip()
                if title:
                    return title, author
    except Exception as exc:
        logger.debug("YouTube oEmbed lookup failed for %s: %s", video_id, exc)
    return f"YouTube Video ({video_id})", ""


def _get_youtube_transcript_snippets(video_id: str) -> tuple[list[Any], str]:
    """Fetch English captions (or fallback to any available/auto-generated transcript).

    Compatible with both youtube-transcript-api v1.x (instance methods) and v0.6.x (class methods).
    Returns (snippets, language_code).
    """
    preferred_langs = ["en", "en-US", "en-GB"]
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as exc:
        raise URLFetchError(
            "youtube-transcript-api is not installed. Run: pip install youtube-transcript-api"
        ) from exc

    # Fast path 1: direct English fetch (v0.6.x classmethod vs v1.x instance method)
    try:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            snippets = YouTubeTranscriptApi.get_transcript(video_id, languages=preferred_langs)
            if snippets:
                return list(snippets), "en"
        else:
            api = YouTubeTranscriptApi()
            fetched = api.fetch(video_id, languages=preferred_langs)
            snippets = list(fetched)
            lang = str(getattr(fetched, "language_code", "") or "en")
            if snippets:
                return snippets, lang
    except Exception as en_exc:
        logger.debug("Direct English transcript fetch failed for %s (%s); trying any available transcript.", video_id, en_exc)

    # Fallback: list all transcripts (prefer auto-generated English, then any available transcript)
    try:
        if hasattr(YouTubeTranscriptApi, "list_transcripts"):
            t_list = YouTubeTranscriptApi.list_transcripts(video_id)
        else:
            t_list = YouTubeTranscriptApi().list(video_id)

        available = list(t_list)
        if not available:
            raise URLFetchError("No transcript/captions available for this YouTube video.")

        # Prefer English auto-generated, then any generated, then first manual
        chosen = None
        for t in available:
            code = str(getattr(t, "language_code", "") or "").lower()
            is_gen = bool(getattr(t, "is_generated", False))
            if code.startswith("en") and is_gen:
                chosen = t
                break
        if chosen is None:
            for t in available:
                if bool(getattr(t, "is_generated", False)):
                    chosen = t
                    break
        if chosen is None:
            chosen = available[0]

        fetched = chosen.fetch()
        snippets = list(fetched)
        lang = str(getattr(chosen, "language_code", "") or getattr(fetched, "language_code", "") or "unknown")
        if snippets:
            return snippets, lang
    except URLFetchError:
        raise
    except Exception as exc:
        logger.warning("YouTube transcript unavailable for %s: %s", video_id, exc)

    raise URLFetchError("No transcript/captions available for this YouTube video.")


def _fetch_youtube_video(url: str, video_id: str) -> dict[str, Any]:
    """Fetch YouTube title/channel (oEmbed) and timestamped transcript as clean Markdown."""
    safe_url = validate_url(url)
    title, channel = _fetch_youtube_oembed(video_id)
    snippets, lang = _get_youtube_transcript_snippets(video_id)
    paragraphs = group_transcript_paragraphs(snippets)
    if not paragraphs:
        raise URLFetchError("No transcript/captions available for this YouTube video.")

    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    header_lines = [f"# {title}"]
    if channel:
        header_lines.append(f"- **Channel:** {channel}")
    header_lines.append(f"- **Video URL:** {watch_url}")
    header_lines.append(f"- **Transcript Language:** {lang}")

    markdown = "\n".join(header_lines) + "\n\n## Transcript\n\n" + "\n\n".join(paragraphs)
    return {
        "url": watch_url,
        "title": f"YouTube: {title}"[:180],
        "content": markdown,
        "handler": "youtube_transcript",
        "content_type": "text/markdown",
        "metadata": {
            "video_id": video_id,
            "channel": channel,
            "language": lang,
            "source_platform": "youtube",
            "original_url": safe_url,
        },
    }


# ----------------------------------------------------------------------
# Handler 3: Optional Jina Reader Fallback
# ----------------------------------------------------------------------
def _try_jina_reader(safe_url: str) -> dict[str, Any] | None:
    if not settings.ENABLE_JINA_READER_FALLBACK:
        return None
    jina_url = f"https://r.jina.ai/{safe_url}"
    try:
        body, _, _ = safe_fetch_bytes(
            jina_url,
            timeout=max(settings.URL_FETCH_TIMEOUT_SEC, 15),
            max_bytes=5 * 1024 * 1024,
            headers={"User-Agent": REALISTIC_USER_AGENT, "Accept": "text/plain"},
        )
        text = body.decode("utf-8", errors="replace").strip()
        if len(text) < _MIN_EXTRACTED_CHARS:
            return None
        title = ""
        m = re.search(r"^Title:\s*(.+)$", text, flags=re.MULTILINE)
        if m:
            title = m.group(1).strip()
        return {
            "url": safe_url,
            "title": title or urlparse(safe_url).netloc,
            "content": text,
            "handler": "jina_reader",
            "content_type": "text/markdown",
        }
    except Exception as exc:
        logger.warning("Jina Reader fallback failed for %s: %s", safe_url, exc)
        return None


# ----------------------------------------------------------------------
# Markdown -> Structured document_elements (text + tables)
# ----------------------------------------------------------------------
def markdown_to_elements(
    markdown: str,
    doc_id: str,
    *,
    url: str,
    title: str,
    handler: str,
    extra_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Convert extracted Markdown into heading-aware text and table elements."""
    lines = (markdown or "").splitlines()
    elements: list[dict[str, Any]] = []
    order_idx = 0
    current_section = (title or urlparse(url).netloc or "Web Content")[:140]
    text_buf: list[str] = []
    table_buf: list[str] = []
    in_code_block = False
    base_meta = {"extractor": handler, "url": url, "title": title, **(extra_meta or {})}

    def _flush_text() -> None:
        nonlocal order_idx
        content = "\n".join(text_buf).strip()
        text_buf.clear()
        if not content:
            return
        elements.append(
            {
                "element_id": stable_element_id(doc_id, "text", 1, order_idx),
                "element_type": "text",
                "page_number": 1,
                "section": current_section,
                "bbox": None,
                "content": content,
                "summary": "",
                "asset_path": None,
                "image_hash": None,
                "content_hash": sha256_text(content),
                "metadata": dict(base_meta),
                "order_index": order_idx,
            }
        )
        order_idx += 1

    def _flush_table() -> None:
        nonlocal order_idx
        md_table = "\n".join(table_buf).strip()
        table_buf.clear()
        if not md_table:
            return
        headers, data_rows = parse_markdown_table_string(md_table)
        if not headers:
            text_buf.append(md_table)
            _flush_text()
            return
        summary = build_table_summary(headers=headers, data_rows=data_rows, section=current_section)
        elements.append(
            {
                "element_id": stable_element_id(doc_id, "table", 1, order_idx),
                "element_type": "table",
                "page_number": 1,
                "section": current_section,
                "bbox": None,
                "content": md_table,
                "summary": summary,
                "asset_path": None,
                "image_hash": None,
                "content_hash": sha256_text(md_table),
                "metadata": {
                    **base_meta,
                    "table_headers": headers,
                    "units": extract_units_from_headers(headers),
                    "row_count": len(data_rows),
                },
                "order_index": order_idx,
            }
        )
        order_idx += 1

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if table_buf:
                _flush_table()
            in_code_block = not in_code_block
            text_buf.append(line)
            continue

        if not in_code_block:
            if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
                if text_buf:
                    _flush_text()
                table_buf.append(stripped)
                continue
            elif table_buf:
                _flush_table()

            h_match = _MD_HEADING_RE.match(stripped)
            if h_match:
                _flush_text()
                current_section = h_match.group(2).strip()[:140]
                elements.append(
                    {
                        "element_id": stable_element_id(doc_id, "text", 1, order_idx),
                        "element_type": "text",
                        "page_number": 1,
                        "section": current_section,
                        "bbox": None,
                        "content": stripped,
                        "summary": "",
                        "asset_path": None,
                        "image_hash": None,
                        "content_hash": sha256_text(stripped),
                        "metadata": {**base_meta, "is_heading": True},
                        "order_index": order_idx,
                    }
                )
                order_idx += 1
                continue

        if not stripped and not in_code_block and len("\n".join(text_buf)) > 1600:
            _flush_text()
        else:
            text_buf.append(line)

    if table_buf:
        _flush_table()
    if text_buf:
        _flush_text()
    return elements


# ----------------------------------------------------------------------
# Public Entrypoints
# ----------------------------------------------------------------------
def fetch_url_content(url: str, *, doc_id: str | None = None) -> dict[str, Any]:
    """Validate URL (SSRF guard) and route to PDF, LeetCode GraphQL, or Universal Web handler.

    Returns dict with keys: url, title, content, handler, content_type
    (and optionally elements, page_count for PDFs).
    """
    safe_url = validate_url(url)

    # Handler 2: LeetCode problem URL -> public GraphQL API
    slug = extract_leetcode_slug(safe_url)
    if slug:
        logger.info("URL handler selected: leetcode_graphql (%s)", slug)
        return _fetch_leetcode_problem(safe_url, slug)

    # Handler 2b: YouTube video URL -> oEmbed + youtube-transcript-api
    video_id = extract_youtube_video_id(safe_url)
    if video_id:
        logger.info("URL handler selected: youtube_transcript (%s)", video_id)
        return _fetch_youtube_video(safe_url, video_id)

    # Download with SSRF-safe redirect hopping and realistic User-Agent
    headers = {
        "User-Agent": REALISTIC_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/pdf,text/plain,text/markdown;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        body, content_type, final_url = safe_fetch_bytes(
            safe_url,
            timeout=settings.URL_FETCH_TIMEOUT_SEC,
            max_bytes=settings.MAX_URL_PDF_BYTES,
            headers=headers,
        )
    except UnsafeURLError:
        raise
    except Exception as exc:
        jina = _try_jina_reader(safe_url)
        if jina:
            return jina
        raise URLFetchError(
            f"Could not fetch URL '{safe_url}' (the site may have blocked automated fetching or timed out): {exc}"
        ) from exc

    # Handler 1: Direct PDF URLs
    if is_pdf_url(final_url, content_type) or body[:1024].lstrip().startswith(b"%PDF-"):
        logger.info("URL handler selected: pdf_url (%s)", final_url)
        return _fetch_pdf_bytes_as_content(safe_url, body, final_url, doc_id=doc_id)

    ct_low = (content_type or "").lower()
    if ct_low and not any(t in ct_low for t in ("text/", "html", "xml", "json", "markdown")):
        raise URLFetchError(f"Unsupported URL content type: {content_type}")

    decoded = body.decode("utf-8", errors="replace")

    # Raw Markdown / plain text URLs (e.g., raw.githubusercontent.com README.md)
    if "text/markdown" in ct_low or "text/plain" in ct_low or urlparse(final_url).path.lower().endswith((".md", ".txt")):
        title = Path(urlparse(final_url).path).name or urlparse(final_url).netloc
        if len(decoded.strip()) < _MIN_EXTRACTED_CHARS:
            raise URLFetchError(f"URL '{final_url}' returned very little readable text.")
        return {
            "url": final_url,
            "title": title,
            "content": decoded.strip(),
            "handler": "raw_text",
            "content_type": content_type or "text/plain",
        }

    # Handler 3: Universal Web Page HTML extraction
    logger.info("URL handler selected: universal_html (%s)", final_url)
    markdown, title = _extract_readable_markdown(decoded)

    if len(markdown.strip()) < _MIN_EXTRACTED_CHARS:
        jina = _try_jina_reader(final_url)
        if jina:
            return jina
        raise URLFetchError(
            f"Very little readable text could be extracted from '{final_url}'. "
            "The site appears to be JavaScript-rendered or blocked automated fetching. "
            "Enable ENABLE_JINA_READER_FALLBACK=true in .env or upload the saved page/PDF instead."
        )

    return {
        "url": final_url,
        "title": (title or urlparse(final_url).netloc or final_url)[:180],
        "content": markdown,
        "handler": "universal_html",
        "content_type": content_type or "text/html",
    }


def parse_url_to_elements(url: str, doc_id: str) -> tuple[list[dict[str, Any]], int, str, str]:
    """Ingest any supported URL into `(elements, page_count, title, final_url)`."""
    result = fetch_url_content(url, doc_id=doc_id)
    final_url = result["url"]
    title = result["title"]
    handler = result["handler"]

    if handler == "pdf_url" and result.get("elements"):
        return result["elements"], int(result.get("page_count", 1)), title, final_url

    elements = markdown_to_elements(
        result["content"],
        doc_id,
        url=final_url,
        title=title,
        handler=handler,
        extra_meta=result.get("metadata"),
    )
    if not elements:
        raise URLFetchError(f"No indexable content extracted from URL: {final_url}")
    return elements, 1, title, final_url
