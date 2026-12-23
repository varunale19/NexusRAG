"""Central configuration loaded from environment / .env."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(raw: str, default_rel: str) -> Path:
    value = raw or default_rel
    p = Path(value)
    if not p.is_absolute():
        p = (BASE_DIR / p).resolve()
    return p


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return int(val)


def _get_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return float(val)


class Settings:
    """Application settings resolved once at startup."""

    BASE_DIR: Path = BASE_DIR

    # Gemini Flash
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

    # Live Web Search Fallback (Gemini Google Search grounding)
    ENABLE_WEB_SEARCH_FALLBACK: bool = _get_bool("ENABLE_WEB_SEARCH_FALLBACK", True)
    GEMINI_WEB_SEARCH_MODEL: str = os.getenv("GEMINI_WEB_SEARCH_MODEL", "gemini-3.5-flash-lite").strip()
    WEB_SEARCH_MAX_SOURCES: int = _get_int("WEB_SEARCH_MAX_SOURCES", 6)

    # Universal URL Ingestion
    ENABLE_JINA_READER_FALLBACK: bool = _get_bool("ENABLE_JINA_READER_FALLBACK", False)
    URL_FETCH_TIMEOUT_SEC: int = _get_int("URL_FETCH_TIMEOUT_SEC", 10)
    MAX_URL_PDF_BYTES: int = _get_int("MAX_URL_PDF_BYTES", 25 * 1024 * 1024)

    # Local HuggingFace models
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5").strip()
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base").strip()

    # Storage paths
    DATA_DIR: Path = _resolve_path(os.getenv("DATA_DIR", ""), "./data")
    ASSETS_DIR: Path = _resolve_path(os.getenv("ASSETS_DIR", ""), "./assets")
    CHROMA_DIR: Path = _resolve_path(os.getenv("CHROMA_DIR", ""), "./chroma_data")
    UPLOADS_DIR: Path = _resolve_path(os.getenv("UPLOADS_DIR", ""), "./data/uploads")
    SQLITE_DB_PATH: Path = _resolve_path(os.getenv("SQLITE_DB_PATH", ""), "./data/rag.db")
    BM25_INDEX_PATH: Path = _resolve_path(os.getenv("BM25_INDEX_PATH", ""), "./data/bm25_index.pkl")

    # API & Frontend
    API_HOST: str = os.getenv("API_HOST", "127.0.0.1").strip()
    API_PORT: int = _get_int("API_PORT", 8000)
    API_BASE_URL: str = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").strip().rstrip("/")
    CORS_ORIGINS: list[str] = [
        o.strip()
        for o in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",")
        if o.strip()
    ]

    # Ingestion limits & filtering
    MAX_UPLOAD_MB: int = _get_int("MAX_UPLOAD_MB", 50)
    MAX_UPLOAD_BYTES: int = MAX_UPLOAD_MB * 1024 * 1024
    MIN_IMAGE_WIDTH: int = _get_int("MIN_IMAGE_WIDTH", 100)
    MIN_IMAGE_HEIGHT: int = _get_int("MIN_IMAGE_HEIGHT", 100)
    USE_DOCLING: bool = _get_bool("USE_DOCLING", True)
    ENABLE_OCR: bool = _get_bool("ENABLE_OCR", True)
    OCR_LANG: str = os.getenv("OCR_LANG", "en").strip()
    CRAWL_TIMEOUT_SEC: int = _get_int("CRAWL_TIMEOUT_SEC", 30)
    MAX_WEB_DOWNLOAD_BYTES: int = _get_int("MAX_WEB_DOWNLOAD_BYTES", 15 * 1024 * 1024)
    MAX_WEB_IMAGES: int = _get_int("MAX_WEB_IMAGES", 12)

    # Chunking
    CHUNK_TARGET_TOKENS: int = _get_int("CHUNK_TARGET_TOKENS", 650)
    CHUNK_MIN_TOKENS: int = _get_int("CHUNK_MIN_TOKENS", 500)
    CHUNK_MAX_TOKENS: int = _get_int("CHUNK_MAX_TOKENS", 800)
    CHUNK_OVERLAP_TOKENS: int = _get_int("CHUNK_OVERLAP_TOKENS", 120)
    TABLE_MAX_ROWS_PER_CHUNK: int = _get_int("TABLE_MAX_ROWS_PER_CHUNK", 25)

    # Retrieval & Generation
    HISTORY_WINDOW: int = _get_int("HISTORY_WINDOW", 8)
    DENSE_TOP_K: int = _get_int("DENSE_TOP_K", 15)
    BM25_TOP_K: int = _get_int("BM25_TOP_K", 15)
    RRF_K: int = _get_int("RRF_K", 60)
    RRF_TOP_N: int = _get_int("RRF_TOP_N", 20)
    CROSS_MODAL_EXPAND_TOP_K: int = _get_int("CROSS_MODAL_EXPAND_TOP_K", 8)
    CROSS_MODAL_MAX_EXTRA: int = _get_int("CROSS_MODAL_MAX_EXTRA", 8)
    RERANK_TOP_K: int = _get_int("RERANK_TOP_K", 8)
    RERANK_THRESHOLD: float = _get_float("RERANK_THRESHOLD", -2.5)
    MAX_CONTEXT_TOKENS: int = _get_int("MAX_CONTEXT_TOKENS", 6000)
    MAX_CONTEXT_IMAGES: int = _get_int("MAX_CONTEXT_IMAGES", 4)
    MAX_OUTPUT_TOKENS: int = _get_int("MAX_OUTPUT_TOKENS", 2048)
    LLM_TEMPERATURE: float = _get_float("LLM_TEMPERATURE", 0.1)

    # ChromaDB collection names
    TEXT_COLLECTION: str = "text_collection"
    TABLE_COLLECTION: str = "table_collection"
    IMAGE_COLLECTION: str = "image_collection"
    ALL_COLLECTIONS: tuple[str, ...] = (TEXT_COLLECTION, TABLE_COLLECTION, IMAGE_COLLECTION)

    @classmethod
    def ensure_dirs(cls) -> None:
        for path in (cls.DATA_DIR, cls.ASSETS_DIR, cls.CHROMA_DIR, cls.UPLOADS_DIR):
            path.mkdir(parents=True, exist_ok=True)
        cls.SQLITE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        cls.BM25_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
