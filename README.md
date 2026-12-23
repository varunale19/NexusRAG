# Evidence-Based Multimodal RAG System (Phases 1–4)

A local, end-to-end **document-understanding and cross-modal retrieval engine** that connects information across **text, tables, images, charts, and diagrams** with verifiable claim-level `[E#]` citations and anti-hallucination guardrails.

> Scope: Phases 1–4 complete (FastAPI backend + Streamlit UI). Cleanly structured so Phase 5 (Ragas evaluation suite) and Phase 6 (auth/RBAC & production deployment) can plug in later.

## Key Capabilities

- **Supported Inputs:** `PDF`, `DOCX`, `TXT`, `Markdown`, `CSV`, `XLSX`, `PNG`, `JPG`, `JPEG`, `HTML`, and website URLs (SSRF-guarded).
- **Layout-Aware & Mixed-Page Parsing:**
  - `Docling` + `PyMuPDF` multi-column-safe PDF extraction
  - `PaddleOCR` triggered on embedded scanned regions **even on mixed pages** containing digital text
  - `python-docx`, `openpyxl`, `pandas` (preserving Excel sheet names, headers, and units)
  - `Crawl4AI` + `BeautifulSoup` with SSRF/private-IP & redirect validation
  - Junk image filter (`<100×100 px`, banners, blank images, duplicate image SHA-256 hashes)
  - `Gemini Flash` (`google-genai`) visual understanding for charts, diagrams, axes, units, trends, and relationships
- **Incremental Indexing & Storage Integrity:**
  - Single persistent **ChromaDB** (`./chroma_data`) with 3 separate collections: `text_collection`, `table_collection`, `image_collection`
  - **Persisted BM25** (`./data/bm25_index.pkl`) strictly synced with ChromaDB via a single locked helper
  - **SQLite** with all 7 tables (`documents`, `document_elements`, `chunk_manifest`, `ingestion_jobs`, `doc_manifest`, `chat_sessions`, `chat_messages`)
  - SHA-256 file duplicate detection + SHA-256 chunk delta updates (skip unchanged embeddings & cached Vision hashes)
  - Full `DELETE /documents/{doc_id}` cleanup across ChromaDB, BM25, SQLite, assets, and uploads
- **Cross-Modal Hybrid Retrieval:**
  - `BAAI/bge-base-en-v1.5` local embeddings (shared vector space)
  - Modality routing & count/metadata fast-path from `doc_manifest`/SQLite
  - Hybrid Dense + BM25 fused strictly via **Reciprocal Rank Fusion (RRF)**
  - Explicit `related_elements` linking (`"Table X"`, `"Figure Y"`, `"see above/below"`, and shared sections across consecutive pages)
  - `BAAI/bge-reranker-base` cross-encoder (uses compact 2–3 line table summaries so large tables don't truncate at 512 tokens) + weak-evidence gate with one retry rewrite
- **Explainable Claim-Level Citations:**
  - Unique `[E1]`, `[E2]`, ... lookup map built in `context_builder.py`
  - Untrusted `<context>...</context>` prompt delimiters & conflict/abstention rules
  - Full Markdown tables + original raw PNG images passed directly to Gemini Flash
  - Invalid/hallucinated `[E#]` tags parsed & dropped in `citations.py` (sync & streaming)
  - Streamlit UI displays verifiable snippets, rendered tables, bbox metadata, and raw PNG previews

## Setup (Recommended: Python 3.12)

```powershell
# 1. Create virtual environment with Python 3.12 (recommended for PyTorch/PaddleOCR/ChromaDB)
uv venv --python 3.12 .venv
.venv\Scripts\activate

# 2. Install dependencies
uv pip install -r requirements.txt

# 3. Optional: install Playwright browser for Crawl4AI JS-rendered pages
# crawl4ai-setup

# 4. Configure environment
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=<your-key>
```

## Run Locally

**Terminal 1 — FastAPI Backend:**
```powershell
.venv\Scripts\activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Streamlit UI:**
```powershell
.venv\Scripts\activate
streamlit run frontend/app.py --server.port 8501
```

Open `http://localhost:8501` in your browser. API docs are available at `http://127.0.0.1:8000/docs`.

## Run Core Tests

```powershell
pytest -v
```
