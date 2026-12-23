"""Core unit & integration tests (no live Gemini API or HF download required)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from backend.config import settings
from backend.generation.citations import (
    StreamingCitationFilter,
    detect_abstention,
    parse_and_validate_citations,
)
from backend.ingestion.chunker import build_chunks_from_elements, link_related_elements
from backend.ingestion.chart_extractor import inspect_image_junk
from backend.ingestion.hasher import sha256_text
from backend.ingestion.office_parser import parse_csv, parse_text_or_markdown
from backend.ingestion.table_extractor import (
    build_table_summary,
    chunk_markdown_table,
    rows_to_markdown,
)
from backend.ingestion.validators import ValidationError, validate_upload
from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.query_router import try_metadata_fast_path
from backend.security.url_safety import UnsafeURLError, validate_url
from backend.storage.chroma_store import ChromaBM25Store, bm25_tokenize
from backend.storage.sqlite_db import SQLiteDB


def test_ssrf_blocks_private_and_local_urls():
    for bad in [
        "http://localhost:8000/secret",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/router",
        "http://[::1]:8080/",
        "file:///etc/passwd",
        "ftp://example.com/data",
        "http://user:pass@example.com/",
    ]:
        with pytest.raises(UnsafeURLError):
            validate_url(bad)


def test_sqlite_has_all_seven_tables(tmp_path: Path):
    db = SQLiteDB(tmp_path / "test.db")
    health = db.health_check()
    expected = {
        "chat_messages",
        "chat_sessions",
        "chunk_manifest",
        "doc_manifest",
        "document_elements",
        "documents",
        "ingestion_jobs",
    }
    assert expected.issubset(set(health["tables"]))


def test_table_markdown_summary_and_repeated_header_chunking():
    rows = [["Quarter", "Revenue ($M)", "Growth (%)"]] + [
        [f"Q{i}", f"{100 + i}", f"{i}%"] for i in range(1, 56)
    ]
    md, headers, data_rows = rows_to_markdown(rows)
    assert headers == ["Quarter", "Revenue ($M)", "Growth (%)"]
    assert len(data_rows) == 55

    summary = build_table_summary(headers=headers, data_rows=data_rows, sheet_name="Financials")
    assert "Financials" in summary
    assert "Revenue ($M)" in summary
    assert len(summary) < 500  # well inside bge-reranker-base 512-token limit

    chunks = chunk_markdown_table(md, max_rows_per_chunk=20)
    assert len(chunks) == 3
    for chunk_md, _, _ in chunks:
        first_line = chunk_md.splitlines()[0]
        assert "Quarter" in first_line and "Revenue ($M)" in first_line


def test_image_junk_filter():
    # Small icon < 100x100 px should be rejected
    small_buf = io.BytesIO()
    Image.new("RGB", (64, 64), (20, 40, 200)).save(small_buf, format="PNG")
    is_junk, reason, _, _ = inspect_image_junk(small_buf.getvalue())
    assert is_junk and "too_small" in reason

    # Solid blank image should be rejected
    blank_buf = io.BytesIO()
    Image.new("RGB", (200, 200), (255, 255, 255)).save(blank_buf, format="PNG")
    is_junk, reason, _, _ = inspect_image_junk(blank_buf.getvalue())
    assert is_junk and "uniform" in reason

    # Meaningful patterned image passes once, duplicate rejected second time
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    for x in range(0, 200, 4):
        for y in range(20, 180):
            if (x + y) % 10 < 4:
                img.putpixel((x, y), (30, 80, 180))
    good_buf = io.BytesIO()
    img.save(good_buf, format="PNG")
    seen: set[str] = set()
    is_junk1, _, _, _ = inspect_image_junk(good_buf.getvalue(), seen_hashes=seen)
    is_junk2, reason2, _, _ = inspect_image_junk(good_buf.getvalue(), seen_hashes=seen)
    assert not is_junk1
    assert is_junk2 and reason2 == "duplicate_image_hash"


def test_cross_modal_linking_by_reference_and_shared_section():
    elements = [
        {
            "element_id": "el_p5_txt",
            "element_type": "text",
            "page_number": 5,
            "section": "Q4 Performance",
            "content": "As shown in Table 1 and Figure 1, revenue grew sharply in Q4.",
            "summary": "",
            "order_index": 0,
            "metadata": {},
        },
        {
            "element_id": "el_p6_tbl",
            "element_type": "table",
            "page_number": 6,
            "section": "Q4 Performance",
            "content": "| Quarter | Rev |\n| --- | --- |\n| Q4 | 150 |",
            "summary": "Table 1: Quarterly revenue.",
            "order_index": 1,
            "metadata": {},
        },
        {
            "element_id": "el_p7_chart",
            "element_type": "chart",
            "page_number": 7,
            "section": "Q4 Performance",
            "content": "Figure 1: Bar chart showing Q4 revenue peak at 150.",
            "summary": "Bar chart of revenue.",
            "asset_path": "doc1/p7_chart.png",
            "order_index": 2,
            "metadata": {},
        },
    ]
    linked = link_related_elements(elements)
    by_id = {e["element_id"]: e for e in linked}
    assert "el_p6_tbl" in by_id["el_p5_txt"]["related_elements"]
    assert "el_p7_chart" in by_id["el_p5_txt"]["related_elements"]
    assert "el_p7_chart" in by_id["el_p6_tbl"]["related_elements"]
    assert "el_p5_txt" in by_id["el_p7_chart"]["related_elements"]

    chunks = build_chunks_from_elements(doc_id="doc1", filename="report.pdf", elements=linked)
    collections = {c["collection_name"] for c in chunks}
    assert collections == {settings.TEXT_COLLECTION, settings.TABLE_COLLECTION, settings.IMAGE_COLLECTION}
    text_chk = [c for c in chunks if c["collection_name"] == settings.TEXT_COLLECTION][0]
    assert "[Doc: report.pdf | Section: Q4 Performance | Page: 5]" in text_chk["embed_text"]


def test_rrf_fusion_uses_ranks_not_raw_scores():
    ranked = {
        "text_collection:dense": [
            {"chunk_id": "c1", "collection_name": "text_collection", "cosine_similarity": 0.91},
            {"chunk_id": "c2", "collection_name": "text_collection", "cosine_similarity": 0.85},
        ],
        "text_collection:bm25": [
            {"chunk_id": "c2", "collection_name": "text_collection", "bm25_score": 42.5},
            {"chunk_id": "c3", "collection_name": "text_collection", "bm25_score": 18.0},
        ],
    }
    fused = reciprocal_rank_fusion(ranked, rrf_k=60)
    # c2 appears in both lists (rank 2 + rank 1) -> must outrank c1 (rank 1 only)
    assert fused[0]["chunk_id"] == "c2"
    assert fused[0]["rrf_score"] > fused[1]["rrf_score"]
    assert fused[0]["rrf_score"] < 1.0  # pure rank reciprocal scale, never raw BM25 added


def test_citation_validation_drops_hallucinated_ids():
    evidence_map = {
        "E1": {"evidence_id": "E1", "filename": "a.pdf", "page_number": 2, "element_type": "text"},
        "E2": {"evidence_id": "E2", "filename": "b.xlsx", "page_number": 1, "element_type": "table"},
    }
    raw = "Revenue was $10M [E1]. Profit rose 12% [E2, E99] and costs fell [E42]."
    cleaned, resolved, dropped = parse_and_validate_citations(raw, evidence_map)
    assert "[E1]" in cleaned
    assert "[E2]" in cleaned
    assert "[E99]" not in cleaned
    assert "[E42]" not in cleaned
    assert [c["evidence_id"] for c in resolved] == ["E1", "E2"]
    assert dropped == ["E42", "E99"]

    # Streaming filter must handle tags split across chunks
    sf = StreamingCitationFilter(evidence_map)
    out = sf.feed("Sales hit $5M [E") + sf.feed("1] and fake [E7") + sf.feed("7] ended.") + sf.flush()
    assert "[E1]" in out
    assert "[E77]" not in out
    assert detect_abstention("I cannot answer this based on the provided documents.") is True


def test_chroma_bm25_sync_upsert_query_and_delete(tmp_path: Path):
    store = ChromaBM25Store(
        chroma_dir=tmp_path / "chroma",
        bm25_path=tmp_path / "bm25.pkl",
    )
    records = [
        {
            "chunk_id": "chk_1",
            "doc_id": "doc_a",
            "embed_text": "Quarterly revenue reached $45.2M in Q4 2025.",
            "bm25_text": "Quarterly revenue reached $45.2M in Q4 2025.",
            "metadata": {"doc_id": "doc_a", "filename": "q4.pdf", "element_type": "text", "page_number": 1},
        },
        {
            "chunk_id": "chk_2",
            "doc_id": "doc_b",
            "embed_text": "Employee headcount grew to 320 engineers globally.",
            "bm25_text": "Employee headcount grew to 320 engineers globally.",
            "metadata": {"doc_id": "doc_b", "filename": "hr.pdf", "element_type": "text", "page_number": 3},
        },
    ]
    # Lightweight deterministic unit vectors (dimension 4)
    vecs = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    store.sync_upsert(settings.TEXT_COLLECTION, records, vecs)

    assert store.verify_sync()["in_sync"] is True
    bm25_hits = store.query_bm25(settings.TEXT_COLLECTION, "revenue $45.2M", top_k=5)
    assert len(bm25_hits) == 1 and bm25_hits[0]["chunk_id"] == "chk_1"

    filtered_dense = store.query_dense(
        settings.TEXT_COLLECTION,
        [1.0, 0.0, 0.0, 0.0],
        top_k=5,
        selected_doc_ids=["doc_b"],
    )
    assert len(filtered_dense) == 1 and filtered_dense[0]["chunk_id"] == "chk_2"

    # Delete doc_a -> both ChromaDB and BM25 stay in sync
    store.sync_delete_document("doc_a")
    sync_after = store.verify_sync()
    assert sync_after["in_sync"] is True
    assert sync_after["collections"][settings.TEXT_COLLECTION]["chroma_count"] == 1
    assert sync_after["collections"][settings.TEXT_COLLECTION]["bm25_count"] == 1

    # Reload from disk to verify BM25 persistence
    reloaded = ChromaBM25Store(chroma_dir=tmp_path / "chroma", bm25_path=tmp_path / "bm25.pkl")
    assert reloaded.verify_sync()["in_sync"] is True
    assert "45.2m" in bm25_tokenize("$45.2M")


def test_file_validator_and_parsers(tmp_path: Path):
    # Reject invalid extension and spoofed PDF signature
    with pytest.raises(ValidationError):
        validate_upload("malware.exe", b"MZ...")
    with pytest.raises(ValidationError):
        validate_upload("fake.pdf", b"not a real pdf")

    # CSV parsing
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text("Month,Sales ($K),Margin (%)\nJan,120,22\nFeb,150,25\n", encoding="utf-8")
    els, pages = parse_csv(csv_path, "doc_csv")
    assert pages == 1 and len(els) == 1 and els[0]["element_type"] == "table"
    assert "Sales ($K)" in els[0]["summary"]

    # Markdown parsing with embedded table separation
    md_path = tmp_path / "notes.md"
    md_path.write_text(
        "# Revenue Report\n\nSummary paragraph referring to Table 1.\n\n"
        "| Region | Sales |\n| --- | --- |\n| NA | 50 |\n| EU | 30 |\n",
        encoding="utf-8",
    )
    md_els, _ = parse_text_or_markdown(md_path, "doc_md", is_markdown=True)
    types = {e["element_type"] for e in md_els}
    assert "text" in types and "table" in types


def test_metadata_fast_path(monkeypatch):
    from backend.retrieval import query_router

    fake_manifests = [
        {
            "doc_id": "d1",
            "filename": "annual_report.pdf",
            "source_type": "pdf",
            "page_count": 12,
            "text_count": 30,
            "table_count": 4,
            "image_count": 2,
            "chunk_count": 42,
        }
    ]
    monkeypatch.setattr(query_router.sqlite_db, "get_manifests", lambda **kw: fake_manifests)
    res = try_metadata_fast_path("How many tables are in my uploaded documents?")
    assert res is not None and res["fast_path"] is True
    assert "**4**" in res["answer"]
    assert len(res["citations"]) == 1 and res["citations"][0]["evidence_id"] == "E1"


def test_web_search_fallback_guards_and_grounding(monkeypatch):
    from backend.llm_client import _extract_grounding_metadata
    from backend.retrieval import web_search

    # 1. Document-scoped queries MUST be deterministically blocked
    for doc_q in [
        "What is the revenue in this PDF?",
        "Explain Table 2 from the document",
        "Derive equation 4 mentioned in the uploaded report",
        "According to the attached file, what was Q3 EBITDA?",
        "Show the financial statement on page 5",
    ]:
        assert web_search.is_document_scoped_query(doc_q) is True
        allow, _, _ = web_search.should_trigger_web_fallback(question=doc_q, rewritten_query=doc_q)
        assert allow is False

    # 2. Open-ended entity follow-ups are NOT document-scoped
    for entity_q in [
        "who is he?",
        "tell me about him",
        "say some lines about him",
        "Who is Narendra Modi?",
    ]:
        assert web_search.is_document_scoped_query(entity_q) is False
        assert web_search.looks_like_entity_followup(entity_q) is True

    # 3. Extract verified URLs from response.candidates[0].grounding_metadata.grounding_chunks
    fake_resp = {
        "candidates": [
            {
                "grounding_metadata": {
                    "grounding_chunks": [
                        {"web": {"uri": "https://www.pmindia.gov.in/en/", "title": "PM India"}},
                        {"web": {"uri": "https://en.wikipedia.org/wiki/Narendra_Modi", "title": "Wikipedia"}},
                        {"web": {"uri": "https://www.pmindia.gov.in/en/", "title": "PM India Dup"}},
                        {"web": {"uri": "javascript:alert(1)", "title": "Bad URL"}},
                    ],
                    "grounding_supports": [
                        {
                            "segment": {"text": "He is the Prime Minister of India.", "end_index": 34},
                            "grounding_chunk_indices": [0, 1],
                        }
                    ],
                    "web_search_queries": ["Narendra Modi biography"],
                }
            }
        ]
    }
    chunks, supports, queries = _extract_grounding_metadata(fake_resp)
    assert len(chunks) == 4 and queries == ["Narendra Modi biography"]

    monkeypatch.setattr(
        web_search.gemini_client,
        "web_search_grounded",
        lambda **kw: {
            "text": "He is the Prime Minister of India.",
            "model": "gemini-3.5-flash-lite",
            "grounding_chunks": chunks,
            "grounding_supports": supports,
            "web_search_queries": queries,
        },
    )
    res = web_search.run_web_search_fallback(
        search_query="Narendra Modi",
        original_question="who is he?",
        entity_context="Photo caption: Narendra Modi at podium.",
    )
    assert res is not None
    assert "[W1]" in res["answer"] and "[W2]" in res["answer"]
    assert len(res["citations"]) == 2  # deduped + bad javascript URL filtered
    assert all(c["source_type"] == "web_search" for c in res["citations"])
    assert res["citations"][0]["url"] == "https://www.pmindia.gov.in/en/"
    assert res["citations"][1]["url"] == "https://en.wikipedia.org/wiki/Narendra_Modi"

    # 4. Empty grounding_chunks falls back to Wikipedia; if Wikipedia also returns None -> abstain
    monkeypatch.setattr(
        web_search.gemini_client,
        "web_search_grounded",
        lambda **kw: {
            "text": "Some ungrounded claim.",
            "model": "gemini-3.5-flash-lite",
            "grounding_chunks": [],
            "grounding_supports": [],
            "web_search_queries": [],
        },
    )
    monkeypatch.setattr(web_search, "fetch_wikipedia_fallback", lambda q: None)
    assert web_search.run_web_search_fallback(search_query="Unknown", original_question="who is he?") is None


def test_wikipedia_fallback_on_429_and_404_search(monkeypatch):
    from backend.retrieval import web_search

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._payload

    calls: list[tuple[str, dict | None]] = []

    class _FakeClient:
        def __init__(self, **kw):
            assert "MultimodalRAGApp/1.0" in (kw.get("headers") or {}).get("User-Agent", "")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, params=None):
            calls.append((url, params))
            if "page/summary/Modi" in url:
                return _FakeResp(404, {})
            if "w/api.php" in url:
                assert params["srlimit"] == 1
                return _FakeResp(200, {"query": {"search": [{"title": "Narendra Modi"}]}})
            if "page/summary/Narendra_Modi" in url:
                return _FakeResp(
                    200,
                    {
                        "title": "Narendra Modi",
                        "extract": "Narendra Damodardas Modi is an Indian politician. He has served as the prime minister of India since 2014.",
                        "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Narendra_Modi"}},
                    },
                )
            return _FakeResp(404, {})

    monkeypatch.setattr(web_search.httpx, "Client", _FakeClient)
    monkeypatch.setattr(
        web_search.gemini_client,
        "web_search_grounded",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("429 RESOURCE_EXHAUSTED")),
    )

    res = web_search.run_web_search_fallback(search_query="Modi", original_question="who is he?")
    assert res is not None
    assert res["model"] == "wikipedia-rest-v1"
    assert "- Narendra Damodardas Modi is an Indian politician. [W1]" in res["answer"]
    assert "- He has served as the prime minister of India since 2014. [W1]" in res["answer"]
    assert len(res["citations"]) == 1
    c = res["citations"][0]
    assert c["evidence_id"] == "W1"
    assert c["source_type"] == "web_search"
    assert c["title"] == "Narendra Modi"
    assert c["url"] == "https://en.wikipedia.org/wiki/Narendra_Modi"
    assert "Indian politician" in c["snippet"]
    assert any("w/api.php" in u for u, _ in calls)


def test_visual_only_followup_and_rewriter_cleanup(monkeypatch):
    from backend.generation import generator
    from backend.generation.prompts import SYSTEM_PROMPT
    from backend.retrieval import web_search

    # 1. Local system prompt explicitly covers visual-only biographical abstention
    low_prompt = SYSTEM_PROMPT.lower()
    assert "biographical" in low_prompt and "portrait" in low_prompt and "clothing" in low_prompt

    # 2. _is_visual_only_context accurately separates visual-only vs mixed/text contexts
    assert generator._is_visual_only_context({"E1": {"element_type": "photo"}}) is True
    assert generator._is_visual_only_context({"E1": {"element_type": "image"}, "E2": {"element_type": "chart"}}) is True
    assert generator._is_visual_only_context({"E1": {"element_type": "photo"}, "E2": {"element_type": "text"}}) is False
    assert generator._is_visual_only_context({}) is False

    # 3. Follow-up referencing "latest photo i send to u" is NOT vetoed as doc-scoped
    q = "can u say some lines about him, from latest photo i send to u?"
    assert web_search.is_document_scoped_query(q) is False
    assert web_search.looks_like_entity_followup(q) is True

    # 4. Visual-only pre-check in _prepare_rag_turn fires web fallback BEFORE local Gemini
    monkeypatch.setattr(generator, "_ensure_session", lambda *a, **kw: "sess_test")
    monkeypatch.setattr(generator, "try_metadata_fast_path", lambda *a, **kw: None)
    monkeypatch.setattr(generator, "_get_latest_image_doc_and_caption", lambda *a, **kw: ("d1", "Photo of Narendra Modi"))
    monkeypatch.setattr(generator, "_get_recent_history", lambda *a, **kw: [
        {"role": "assistant", "content": "Formal portrait of Narendra Modi wearing a white kurta and dark grey waistcoat [E3]."}
    ])
    monkeypatch.setattr(generator, "rewrite_with_history", lambda *a, **kw: ("Narendra Modi", True))
    monkeypatch.setattr(generator.sqlite_db, "add_message", lambda **kw: kw)
    monkeypatch.setattr(
        generator,
        "_retrieve_and_rerank",
        lambda *a, **kw: (
            [{"chunk_id": "c1", "metadata": {"element_type": "photo", "summary": "Photo of Narendra Modi"}, "rerank_score": 1.2}],
            False,
            {"collections": ["image_collection"], "intent": "visual", "ready_doc_ids": ["d1"]},
        ),
    )
    monkeypatch.setattr(
        generator,
        "build_multimodal_context",
        lambda *a, **kw: {
            "evidence_map": {"E1": {"element_type": "photo", "snippet": "Formal portrait of Narendra Modi."}},
            "context_text": "<context>Photo of Narendra Modi</context>",
            "image_parts": [],
        },
    )
    captured: dict = {}

    def _fake_attempt(**kw):
        captured.update(kw)
        return {
            "answer": "Narendra Modi is the Prime Minister of India. [W1]",
            "citations": [{"evidence_id": "W1", "source_type": "web_search", "url": "https://www.pmindia.gov.in/en/", "title": "PM India"}],
            "search_query": "Narendra Modi",
            "model": "gemini-3.5-flash-lite",
            "web_search_queries": ["Narendra Modi"],
        }

    monkeypatch.setattr(generator, "_attempt_web_search_fallback", _fake_attempt)
    prep = generator._prepare_rag_turn(q, "sess_test", None)
    assert prep["ready"] is False
    assert prep["web_search_used"] is True
    assert captured["question"] == q  # original user question passed to classifier
    assert "Narendra Modi" in captured["local_context_summary"]
    assert prep["citations"][0]["source_type"] == "web_search"


def test_stale_entity_carryover_uses_latest_image_only(monkeypatch):
    import types

    from backend.generation import generator
    from backend.llm_client import GeminiClient

    # 1. Latest-image reference detection
    for q in [
        "who is in the latest photo?",
        "tell me about him from this photo",
        "say some lines about her in the new image",
        "who is him from the photo I just sent?",
    ]:
        assert generator._is_latest_image_reference(q) is True
    assert generator._is_latest_image_reference("What was Q4 revenue in Table 2?") is False

    # 2. _get_latest_image_doc_and_caption selects the newest ready image doc
    fake_docs = [
        {
            "doc_id": "img_old",
            "source_type": "image",
            "status": "ready",
            "manifest_status": "ready",
            "has_image": True,
            "created_at": "2026-12-23T10:00:00+00:00",
            "updated_at": "2026-12-23T10:00:00+00:00",
        },
        {
            "doc_id": "img_new",
            "source_type": "image",
            "status": "ready",
            "manifest_status": "ready",
            "has_image": True,
            "created_at": "2026-12-23T12:00:00+00:00",
            "updated_at": "2026-12-23T12:00:00+00:00",
        },
        {
            "doc_id": "pdf_newer",
            "source_type": "pdf",
            "status": "ready",
            "manifest_status": "ready",
            "has_image": True,
            "created_at": "2026-12-23T13:00:00+00:00",
            "updated_at": "2026-12-23T13:00:00+00:00",
        },
    ]
    fake_elements = {
        "img_old": [
            {
                "element_type": "photo",
                "summary": "Portrait of Narendra Modi.",
                "metadata": {"vision_analysis": {"title": "Narendra Modi", "entities": ["Narendra Modi"]}},
            }
        ],
        "img_new": [
            {
                "element_type": "photo",
                "summary": "Portrait of Elon Musk.",
                "metadata": {"vision_analysis": {"title": "Elon Musk", "entities": ["Elon Musk"]}},
            }
        ],
    }
    monkeypatch.setattr(generator.sqlite_db, "list_documents_with_manifest", lambda: fake_docs)
    monkeypatch.setattr(generator.sqlite_db, "get_document_elements", lambda doc_id: fake_elements.get(doc_id, []))

    latest_id, latest_caption = generator._get_latest_image_doc_and_caption(None)
    assert latest_id == "img_new"
    assert "Elon Musk" in latest_caption and "Narendra Modi" not in latest_caption

    # 3. _prepare_rag_turn isolates doc_ids, rewrite_with_history, and classify_web_fallback
    captured_rewrite: dict = {}
    captured_retrieve: dict = {}
    captured_web: dict = {}

    monkeypatch.setattr(generator, "_ensure_session", lambda *a, **kw: "sess_stale")
    monkeypatch.setattr(generator, "try_metadata_fast_path", lambda *a, **kw: None)
    monkeypatch.setattr(
        generator,
        "_get_recent_history",
        lambda *a, **kw: [{"role": "assistant", "content": "Narendra Modi is the Prime Minister of India."}],
    )
    monkeypatch.setattr(generator.sqlite_db, "add_message", lambda **kw: kw)

    def _fake_rewrite(question, session_id, *, latest_image_caption=None):
        captured_rewrite["caption"] = latest_image_caption
        return "Elon Musk", True

    def _fake_retrieve(query, doc_ids):
        captured_retrieve["query"] = query
        captured_retrieve["doc_ids"] = doc_ids
        return (
            [{"chunk_id": "c_new", "metadata": {"element_type": "photo", "summary": "Portrait of Elon Musk"}, "rerank_score": 1.5}],
            False,
            {"collections": ["image_collection"], "intent": "visual", "ready_doc_ids": ["img_new"]},
        )

    def _fake_web(**kw):
        captured_web.update(kw)
        return {
            "answer": "- Elon Musk is a businessman. [W1]",
            "citations": [{"evidence_id": "W1", "source_type": "web_search", "url": "https://en.wikipedia.org/wiki/Elon_Musk", "title": "Elon Musk"}],
            "search_query": "Elon Musk",
            "model": "wikipedia-rest-v1",
            "web_search_queries": ["Elon Musk"],
        }

    monkeypatch.setattr(generator, "rewrite_with_history", _fake_rewrite)
    monkeypatch.setattr(generator, "_retrieve_and_rerank", _fake_retrieve)
    monkeypatch.setattr(
        generator,
        "build_multimodal_context",
        lambda *a, **kw: {
            "evidence_map": {"E1": {"element_type": "photo", "snippet": "Portrait of Elon Musk."}},
            "context_text": "<context>Portrait of Elon Musk.</context>",
            "image_parts": [],
        },
    )
    monkeypatch.setattr(generator, "_attempt_web_search_fallback", _fake_web)

    prep = generator._prepare_rag_turn("tell me about him from the photo I just sent", "sess_stale", None)
    assert prep["web_search_used"] is True
    assert captured_retrieve["doc_ids"] == ["img_new"]
    assert "Elon Musk" in (captured_rewrite["caption"] or "")
    assert captured_web["history"] == []  # old Narendra Modi turn NOT passed
    assert "Elon Musk" in captured_web["local_context_summary"]
    assert "Narendra Modi" not in captured_web["local_context_summary"]

    # 4. GeminiClient.rewrite_query with latest_image_caption omits old chat history
    client = GeminiClient(api_key="fake-key", model="gemini-3.5-flash-lite")
    seen_prompt: dict = {}

    class _FakeModels:
        def generate_content(self, model, contents, config):
            seen_prompt["text"] = contents
            return types.SimpleNamespace(text="Elon Musk")

    class _FakeTypes:
        GenerateContentConfig = staticmethod(lambda **kw: kw)

    client._get_client = lambda: types.SimpleNamespace(models=_FakeModels())
    client._build_types = lambda: _FakeTypes()
    out = client.rewrite_query(
        "tell me about him from the photo I just sent",
        [{"role": "assistant", "content": "Narendra Modi is the Prime Minister of India."}],
        latest_image_caption="Title: Elon Musk | Entities: Elon Musk | Portrait of Elon Musk.",
    )
    assert out == "Elon Musk"
    assert "Elon Musk" in seen_prompt["text"]
    assert "Narendra Modi" not in seen_prompt["text"].split("Rules:")[-1].replace("'Narendra Modi'", "")
    assert "Do NOT carry over topics or entities from earlier chat turns" in seen_prompt["text"]


def test_universal_url_parser_ssrf_html_pdf_leetcode(monkeypatch):
    from backend.ingestion import pdf_parser, url_parser
    from backend.security.url_safety import UnsafeURLError

    # 1. SSRF guard blocks private/loopback/link-local/reserved IPs & bad schemes
    for bad in [
        "http://localhost/admin",
        "http://127.0.0.1:8080/internal",
        "http://10.0.0.1/secret",
        "http://172.16.0.5/private",
        "http://172.31.255.1/private",
        "http://192.168.1.10/router",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/loopback",
        "file:///etc/passwd",
        "ftp://example.com/file.pdf",
    ]:
        with pytest.raises(UnsafeURLError):
            url_parser.fetch_url_content(bad)

    # 2. Inline URL extractor strips trailing punctuation and deduplicates
    urls = url_parser.extract_urls_from_text(
        "Compare https://example.com/a, and https://leetcode.com/problems/two-sum/. Repeat https://example.com/a."
    )
    assert urls == ["https://example.com/a", "https://leetcode.com/problems/two-sum/"]

    # 3. Direct PDF URL detection (.pdf path or Content-Type) & routing to parse_pdf
    assert url_parser.is_pdf_url("https://arxiv.org/pdf/2301.00001.pdf") is True
    assert url_parser.is_pdf_url("https://example.com/download?id=9", "application/pdf; charset=binary") is True
    assert url_parser.is_pdf_url("https://example.com/article", "text/html") is False

    monkeypatch.setattr(url_parser, "validate_url", lambda u: u)
    monkeypatch.setattr(
        url_parser,
        "safe_fetch_bytes",
        lambda u, **kw: (b"%PDF-1.4\nfake pdf bytes", "application/pdf", u),
    )
    monkeypatch.setattr(
        pdf_parser,
        "parse_pdf",
        lambda path, doc_id: (
            [{"element_id": "el_1", "element_type": "text", "page_number": 1, "content": "PDF parsed body", "metadata": {}}],
            3,
        ),
    )
    pdf_res = url_parser.fetch_url_content("https://example.com/paper.pdf")
    assert pdf_res["handler"] == "pdf_url"
    assert pdf_res["page_count"] == 3
    assert "PDF parsed body" in pdf_res["content"]

    # 4. General HTML article extraction (strips boilerplate, keeps headings/code/tables)
    sample_html = """
    <html>
      <head><title>Vector Search Guide</title><script>var x=1;</script><style>body{color:red;}</style></head>
      <body>
        <nav><a href="/home">Home Nav Link</a></nav>
        <aside class="sidebar">Sidebar noise</aside>
        <div class="ad-banner">Buy now!</div>
        <main>
          <h1>Vector Search Basics</h1>
          <p>Reciprocal Rank Fusion combines ranked lists without mixing raw BM25 and cosine scores directly.</p>
          <pre><code class="language-python">def rrf(rank, k=60):
    return 1.0 / (k + rank)</code></pre>
          <table>
            <tr><th>Method</th><th>Type</th></tr>
            <tr><td>BM25</td><td>Lexical</td></tr>
            <tr><td>BGE</td><td>Dense</td></tr>
          </table>
        </main>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    md, title = url_parser.html_fragment_to_markdown(sample_html)
    assert title == "Vector Search Guide"
    assert "# Vector Search Basics" in md
    assert "Reciprocal Rank Fusion" in md
    assert "```python" in md and "def rrf(rank, k=60):" in md
    assert "| Method | Type |" in md and "| BM25 | Lexical |" in md
    for stripped in ("var x=1", "Home Nav Link", "Sidebar noise", "Buy now!", "Copyright 2026"):
        assert stripped not in md

    # 5. LeetCode slug detection & GraphQL payload -> Markdown
    assert url_parser.extract_leetcode_slug("https://leetcode.com/problems/two-sum/description/") == "two-sum"
    assert url_parser.extract_leetcode_slug("https://example.com/problems/two-sum/") is None
    lc_payload = {
        "questionFrontendId": "1",
        "title": "Two Sum",
        "difficulty": "Easy",
        "topicTags": [{"name": "Array"}, {"name": "Hash Table"}],
        "content": "<p>Given an array of integers <code>nums</code> and an integer <code>target</code>.</p><pre>Input: nums = [2,7,11,15], target = 9</pre><p>Constraints: 2 &lt;= nums.length &lt;= 10<sup>4</sup></p>",
        "exampleTestcases": "[2,7,11,15]\n9",
        "hints": ["Use a hash map to store seen numbers."],
    }
    lc_res = url_parser.parse_leetcode_question_payload(lc_payload, "https://leetcode.com/problems/two-sum/")
    assert lc_res["handler"] == "leetcode_graphql"
    assert lc_res["title"] == "LeetCode 1. Two Sum"
    assert "**Difficulty:** Easy" in lc_res["content"]
    assert "Array, Hash Table" in lc_res["content"]
    assert "10^4" in lc_res["content"]
    assert "Use a hash map" in lc_res["content"]

    # 6. Thin JS-rendered SPA returns clear error when Jina Reader fallback disabled
    monkeypatch.setattr(url_parser.settings, "ENABLE_JINA_READER_FALLBACK", False)
    monkeypatch.setattr(
        url_parser,
        "safe_fetch_bytes",
        lambda u, **kw: (b"<html><body><div id='root'></div><script>app()</script></body></html>", "text/html", u),
    )
    with pytest.raises(url_parser.URLFetchError, match="JavaScript-rendered"):
        url_parser.fetch_url_content("https://spa.example.com/app")

    # 7. Inline URL auto-fetch in generator builds [W#] evidence & never hallucinates on failure
    from backend.generation import generator
    from backend.generation.citations import parse_and_validate_citations

    monkeypatch.setattr(generator.sqlite_db, "add_message", lambda **kw: kw)
    monkeypatch.setattr(
        generator,
        "fetch_url_content",
        lambda u: {
            "url": u,
            "title": "Two Sum",
            "content": "Given nums and target, return indices of two numbers that add up to target.",
            "handler": "leetcode_graphql",
        },
    )
    turn = generator._build_inline_url_turn(
        session_id="sess_url",
        question="Summarize https://leetcode.com/problems/two-sum/",
        urls=["https://leetcode.com/problems/two-sum/"],
    )
    assert turn["ready"] is True and turn["web_search_used"] is True
    assert "W1" in turn["evidence_map"]
    assert turn["evidence_map"]["W1"]["source_type"] == "web_search"
    cleaned, resolved, dropped = parse_and_validate_citations(
        "Return two indices adding to target [W1]. Fake claim [W9].",
        turn["evidence_map"],
    )
    assert "[W1]" in cleaned and "[W9]" not in cleaned and dropped == ["W9"]
    assert resolved[0]["url"] == "https://leetcode.com/problems/two-sum/"

    monkeypatch.setattr(
        generator,
        "fetch_url_content",
        lambda u: (_ for _ in ()).throw(url_parser.URLFetchError("403 Forbidden")),
    )
    fail_turn = generator._build_inline_url_turn(
        session_id="sess_url",
        question="Summarize https://blocked.example.com",
        urls=["https://blocked.example.com"],
    )
    assert fail_turn["ready"] is False and fail_turn["abstained"] is True
    assert "403 Forbidden" in fail_turn["answer"]


def test_youtube_url_handler_and_timestamped_paragraphs(monkeypatch):
    import types

    from backend.ingestion import url_parser

    # 1. Extract 11-char video_id across all supported formats
    assert url_parser.extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s") == "dQw4w9WgXcQ"
    assert url_parser.extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ?si=abc") == "dQw4w9WgXcQ"
    assert url_parser.extract_youtube_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert url_parser.extract_youtube_video_id("https://m.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert url_parser.extract_youtube_video_id("https://example.com/watch?v=dQw4w9WgXcQ") is None

    # 2. Timestamp formatting & paragraph grouping (supports both dict and object snippets)
    snippets = [
        {"text": "Welcome to this tutorial on vector search.", "start": 0.0},
        types.SimpleNamespace(text="Today we cover BM25 and dense embeddings.", start=135.4),
        {"text": "At the end we combine both with RRF.", "start": 3665.0},
    ]
    paras = url_parser.group_transcript_paragraphs(snippets, target_chars=30, max_window_sec=40.0)
    assert paras[0].startswith("[00:00]")
    assert paras[1].startswith("[02:15]")
    assert paras[2].startswith("[01:01:05]")

    # 3. Full YouTube fetch with oEmbed + transcript
    monkeypatch.setattr(url_parser, "validate_url", lambda u: u)
    monkeypatch.setattr(url_parser, "_fetch_youtube_oembed", lambda vid: ("Intro to RAG", "AI Channel"))
    monkeypatch.setattr(
        url_parser,
        "_get_youtube_transcript_snippets",
        lambda vid: (
            [
                {"text": "RAG grounds answers in real sources.", "start": 5.0},
                {"text": "It reduces hallucinations significantly.", "start": 12.0},
            ],
            "en",
        ),
    )
    yt = url_parser.fetch_url_content("https://youtu.be/dQw4w9WgXcQ")
    assert yt["handler"] == "youtube_transcript"
    assert yt["title"] == "YouTube: Intro to RAG"
    assert "**Channel:** AI Channel" in yt["content"]
    assert "[00:05]" in yt["content"] and "RAG grounds answers" in yt["content"]

    # 4. Disabled/missing transcript raises clear URLFetchError (no empty shell fallback)
    def _no_transcript(vid):
        raise url_parser.URLFetchError("No transcript/captions available for this YouTube video.")

    monkeypatch.setattr(url_parser, "_get_youtube_transcript_snippets", _no_transcript)
    with pytest.raises(url_parser.URLFetchError, match="No transcript/captions available for this YouTube video."):
        url_parser.fetch_url_content("https://www.youtube.com/watch?v=dQw4w9WgXcQ")


def test_stale_source_carryover_for_url_wiki_youtube_and_pdf(monkeypatch):
    import types

    from backend.generation import generator
    from backend.llm_client import GeminiClient

    fake_docs = [
        {
            "doc_id": "doc_img",
            "filename": "modi.png",
            "source_type": "image",
            "source_uri": None,
            "status": "ready",
            "manifest_status": "ready",
            "has_image": True,
            "created_at": "2026-12-23T10:00:00+00:00",
            "updated_at": "2026-12-23T10:00:00+00:00",
        },
        {
            "doc_id": "doc_wiki",
            "filename": "Albert Einstein - Wikipedia",
            "source_type": "url",
            "source_uri": "https://en.wikipedia.org/wiki/Albert_Einstein",
            "status": "ready",
            "manifest_status": "ready",
            "has_image": False,
            "created_at": "2026-12-23T11:00:00+00:00",
            "updated_at": "2026-12-23T11:00:00+00:00",
        },
        {
            "doc_id": "doc_yt",
            "filename": "YouTube: Transformers Explained",
            "source_type": "url",
            "source_uri": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "status": "ready",
            "manifest_status": "ready",
            "has_image": False,
            "created_at": "2026-12-23T12:00:00+00:00",
            "updated_at": "2026-12-23T12:00:00+00:00",
        },
        {
            "doc_id": "doc_pdf",
            "filename": "q4_report.pdf",
            "source_type": "pdf",
            "source_uri": None,
            "status": "ready",
            "manifest_status": "ready",
            "has_image": False,
            "created_at": "2026-12-23T13:00:00+00:00",
            "updated_at": "2026-12-23T13:00:00+00:00",
        },
    ]
    fake_elements = {
        "doc_wiki": [{"element_type": "text", "content": "Albert Einstein was a theoretical physicist."}],
        "doc_yt": [{"element_type": "text", "content": "[00:00] Attention is all you need."}],
        "doc_pdf": [{"element_type": "text", "content": "Q4 revenue was $50M."}],
    }
    monkeypatch.setattr(generator.sqlite_db, "list_documents_with_manifest", lambda: fake_docs)
    monkeypatch.setattr(generator.sqlite_db, "get_document_elements", lambda did: fake_elements.get(did, []))

    # 1. Explicit source type hints filter properly even when another doc is newer
    wiki_id, wiki_ctx, _ = generator._get_latest_matching_doc_and_context(
        None, source_hint=generator._detect_source_type_hint("summarize this wikipedia link")
    )
    assert wiki_id == "doc_wiki" and "Albert Einstein" in wiki_ctx

    yt_id, yt_ctx, _ = generator._get_latest_matching_doc_and_context(
        None, source_hint=generator._detect_source_type_hint("what is covered in this youtube video?")
    )
    assert yt_id == "doc_yt" and "Attention" in yt_ctx

    pdf_id, pdf_ctx, _ = generator._get_latest_matching_doc_and_context(
        None, source_hint=generator._detect_source_type_hint("summarize the latest pdf")
    )
    assert pdf_id == "doc_pdf" and "Q4 revenue" in pdf_ctx

    # 2. Pronoun follow-up right after a newly ingested doc isolates doc_ids & clears old history
    captured_retrieve: dict = {}
    captured_rewrite: dict = {}
    monkeypatch.setattr(generator, "_ensure_session", lambda *a, **kw: "sess_src")
    monkeypatch.setattr(generator, "try_metadata_fast_path", lambda *a, **kw: None)
    monkeypatch.setattr(
        generator.sqlite_db,
        "get_session_messages",
        lambda *a, **kw: [
            {"role": "assistant", "content": "Narendra Modi is PM of India.", "created_at": "2026-12-23T12:30:00+00:00"}
        ],
    )
    monkeypatch.setattr(generator.sqlite_db, "add_message", lambda **kw: kw)
    monkeypatch.setattr(
        generator,
        "rewrite_with_history",
        lambda q, sid, **kw: (captured_rewrite.update(kw) or ("Q4 report summary", True)),
    )
    monkeypatch.setattr(
        generator,
        "_retrieve_and_rerank",
        lambda q, doc_ids: (
            captured_retrieve.update({"doc_ids": doc_ids})
            or (
                [{"chunk_id": "c1", "metadata": {"element_type": "text", "doc_id": "doc_pdf"}, "text": "Q4 revenue was $50M.", "rerank_score": 1.0}],
                False,
                {"collections": ["text_collection"], "intent": "general", "ready_doc_ids": doc_ids},
            )
        ),
    )
    monkeypatch.setattr(
        generator,
        "build_multimodal_context",
        lambda *a, **kw: {
            "evidence_map": {"E1": {"element_type": "text", "snippet": "Q4 revenue was $50M."}},
            "context_text": "<context>Q4 revenue was $50M.</context>",
            "image_parts": [],
        },
    )
    prep = generator._prepare_rag_turn("summarize it", "sess_src", None)
    assert prep["ready"] is True
    assert captured_retrieve["doc_ids"] == ["doc_pdf"]
    assert prep["prior_history"] == []
    assert "q4_report.pdf" in (captured_rewrite.get("latest_source_context") or "")

    # 3. rewrite_query omits old history when latest_source_context is provided
    client = GeminiClient(api_key="fake-key", model="gemini-3.5-flash-lite")
    seen: dict = {}

    class _FakeModels:
        def generate_content(self, model, contents, config):
            seen["text"] = contents
            return types.SimpleNamespace(text="Albert Einstein summary")

    class _FakeTypes:
        GenerateContentConfig = staticmethod(lambda **kw: kw)

    client._get_client = lambda: types.SimpleNamespace(models=_FakeModels())
    client._build_types = lambda: _FakeTypes()
    out = client.rewrite_query(
        "summarize this wikipedia link",
        [{"role": "assistant", "content": "Elon Musk founded SpaceX."}],
        latest_source_context="Title: Albert Einstein - Wikipedia\nAlbert Einstein was a theoretical physicist.",
    )
    assert out == "Albert Einstein summary"
    assert "Conversation history:" not in seen["text"]
    assert "Elon Musk" not in seen["text"]
    assert "Do NOT carry over topics or entities from earlier chat turns" in seen["text"]
