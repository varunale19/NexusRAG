"""Web & HTML parser using Crawl4AI + BeautifulSoup with strict SSRF protection."""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from backend.config import settings
from backend.ingestion.chart_extractor import extract_visual_understanding, inspect_image_junk
from backend.ingestion.hasher import sha256_text, stable_element_id
from backend.ingestion.table_extractor import build_table_summary, extract_units_from_headers, rows_to_markdown
from backend.security.url_safety import UnsafeURLError, safe_fetch_bytes, validate_url
from backend.storage.asset_store import asset_store

logger = logging.getLogger(__name__)


async def _try_crawl4ai(url: str) -> tuple[str, str] | None:
    """Attempt rendering/fetching URL with Crawl4AI (returns (html, title) or None)."""
    try:
        from crawl4ai import AsyncWebCrawler
    except Exception:
        logger.debug("Crawl4AI not installed; falling back to SSRF-safe httpx + BeautifulSoup.")
        return None

    try:
        async with AsyncWebCrawler() as crawler:
            result = await asyncio.wait_for(
                crawler.arun(url=url),
                timeout=settings.CRAWL_TIMEOUT_SEC,
            )
            html = getattr(result, "html", None) or getattr(result, "cleaned_html", None) or ""
            if not html:
                return None
            meta = getattr(result, "metadata", None) or {}
            title = meta.get("title", "") if isinstance(meta, dict) else ""
            return html, title
    except Exception as exc:
        logger.warning("Crawl4AI failed for %s (%s). Falling back to httpx + BeautifulSoup.", url, exc)
        return None


def fetch_url_html(url: str) -> tuple[str, str, str]:
    """Validate URL for SSRF and fetch HTML via Crawl4AI (with safe httpx fallback).

    Returns (html, final_url, title).
    """
    safe_url = validate_url(url)

    # Try Crawl4AI in a clean thread/loop if available
    crawled: tuple[str, str] | None = None
    try:
        asyncio.get_running_loop()
        # Already inside an event loop -> skip nested run and use safe httpx directly
        crawled = None
    except RuntimeError:
        crawled = asyncio.run(_try_crawl4ai(safe_url))

    if crawled is not None:
        html, title = crawled
        return html, safe_url, title

    body, content_type, final_url = safe_fetch_bytes(
        safe_url,
        timeout=settings.CRAWL_TIMEOUT_SEC,
        max_bytes=settings.MAX_WEB_DOWNLOAD_BYTES,
    )
    if "html" not in content_type.lower() and "text/" not in content_type.lower():
        raise ValueError(f"URL returned non-HTML content type: {content_type}")
    html = body.decode("utf-8", errors="replace")
    return html, final_url, ""


def parse_html_content(
    html: str,
    doc_id: str,
    *,
    base_url: str | None = None,
    page_title: str = "",
    fetch_remote_images: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Parse HTML into text, table, and (optionally downloaded) visual elements."""
    soup = BeautifulSoup(html, "lxml")

    # Strip non-content boilerplate tags
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside", "form", "iframe"]):
        tag.decompose()

    title = page_title or (soup.title.string.strip() if soup.title and soup.title.string else "")
    current_section = title[:140] or "Web Content"
    elements: list[dict[str, Any]] = []
    order_idx = 0

    root = soup.find("main") or soup.find("article") or soup.body or soup
    seen_text: set[str] = set()

    for node in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "table"]):
        # Avoid re-emitting paragraphs/lists nested inside tables
        if node.name != "table" and node.find_parent("table") is not None:
            continue

        if node.name in {"h1", "h2", "h3", "h4"}:
            heading = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
            if not heading or heading in seen_text:
                continue
            seen_text.add(heading)
            current_section = heading[:140]
            elements.append(
                {
                    "element_id": stable_element_id(doc_id, "text", 1, order_idx),
                    "element_type": "text",
                    "page_number": 1,
                    "section": current_section,
                    "bbox": None,
                    "content": heading,
                    "summary": "",
                    "asset_path": None,
                    "image_hash": None,
                    "content_hash": sha256_text(heading),
                    "metadata": {"extractor": "beautifulsoup", "is_heading": True, "url": base_url},
                    "order_index": order_idx,
                }
            )
            order_idx += 1

        elif node.name == "table":
            rows = []
            for tr in node.find_all("tr"):
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if any(cells):
                    rows.append(cells)
            md_table, headers, data_rows = rows_to_markdown(rows)
            if not md_table:
                continue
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
                        "extractor": "beautifulsoup_table",
                        "table_headers": headers,
                        "units": extract_units_from_headers(headers),
                        "row_count": len(data_rows),
                        "url": base_url,
                    },
                    "order_index": order_idx,
                }
            )
            order_idx += 1

        else:
            txt = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
            if len(txt) < 20 or txt in seen_text:
                continue
            seen_text.add(txt)
            elements.append(
                {
                    "element_id": stable_element_id(doc_id, "text", 1, order_idx),
                    "element_type": "text",
                    "page_number": 1,
                    "section": current_section,
                    "bbox": None,
                    "content": txt,
                    "summary": "",
                    "asset_path": None,
                    "image_hash": None,
                    "content_hash": sha256_text(txt),
                    "metadata": {"extractor": "beautifulsoup", "tag": node.name, "url": base_url},
                    "order_index": order_idx,
                }
            )
            order_idx += 1

    # Optional SSRF-safe image download for remote web pages
    if fetch_remote_images and base_url:
        seen_hashes: set[str] = set()
        downloaded = 0
        for img in root.find_all("img"):
            if downloaded >= settings.MAX_WEB_IMAGES:
                break
            src = (img.get("src") or "").strip()
            if not src or src.startswith("data:"):
                continue
            abs_img_url = urljoin(base_url, src)
            parsed = urlparse(abs_img_url)
            if parsed.scheme.lower() not in {"http", "https"}:
                continue
            try:
                validate_url(abs_img_url)
                img_bytes, img_ct, _ = safe_fetch_bytes(
                    abs_img_url,
                    timeout=12.0,
                    max_bytes=5 * 1024 * 1024,
                )
            except (UnsafeURLError, Exception):
                continue
            if not img_ct.lower().startswith("image/"):
                continue
            is_junk, _, img_hash, (w, h) = inspect_image_junk(img_bytes, seen_hashes=seen_hashes)
            if is_junk:
                continue
            downloaded += 1
            asset_path = asset_store.save_png(doc_id, f"web_img{downloaded}_{img_hash[:8]}.png", img_bytes)
            png_bytes = asset_store.read_bytes(asset_path) or img_bytes
            alt_text = (img.get("alt") or "").strip()
            vision = extract_visual_understanding(
                png_bytes,
                image_hash=img_hash,
                mime_type="image/png",
                context_hint=f"Web page: {title}. Image alt: {alt_text}",
            )
            elements.append(
                {
                    "element_id": stable_element_id(doc_id, vision["element_type"], 1, order_idx),
                    "element_type": vision["element_type"],
                    "page_number": 1,
                    "section": current_section,
                    "bbox": None,
                    "content": vision["content"],
                    "summary": vision["summary"],
                    "asset_path": asset_path,
                    "image_hash": img_hash,
                    "content_hash": sha256_text(vision["content"] + img_hash),
                    "metadata": {
                        "extractor": "web_image_vision",
                        "source_image_url": abs_img_url,
                        "alt": alt_text,
                        "width": w,
                        "height": h,
                        "vision_analysis": vision.get("vision_analysis", {}),
                    },
                    "order_index": order_idx,
                }
            )
            order_idx += 1

    return elements, 1


def parse_html_file(file_path: Path, doc_id: str) -> tuple[list[dict[str, Any]], int]:
    html = file_path.read_text(encoding="utf-8", errors="replace")
    return parse_html_content(html, doc_id, base_url=None, fetch_remote_images=False)


def parse_web_url(url: str, doc_id: str) -> tuple[list[dict[str, Any]], int, str]:
    html, final_url, title = fetch_url_html(url)
    elements, pages = parse_html_content(
        html,
        doc_id,
        base_url=final_url,
        page_title=title,
        fetch_remote_images=True,
    )
    return elements, pages, (title or urlparse(final_url).netloc)
