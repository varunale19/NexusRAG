"""Input file validation: extension allowlist, size limit, magic bytes, corruption checks."""

from __future__ import annotations

import io
import os
import re
import zipfile
from pathlib import Path

from PIL import Image

from backend.config import settings

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
    ".csv": "csv",
    ".xlsx": "xlsx",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".html": "html",
    ".htm": "html",
}

EXTENSION_TO_MIME: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".csv": "text/csv",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".html": "text/html",
    ".htm": "text/html",
}


class ValidationError(ValueError):
    """Raised when an uploaded file fails security or integrity validation."""


def sanitize_filename(filename: str) -> str:
    base = os.path.basename(filename or "uploaded_file").strip()
    base = re.sub(r"[^\w.\- ()]+", "_", base)
    return base[:180] or "uploaded_file"


def validate_upload(filename: str, data: bytes) -> tuple[str, str, str]:
    """Validate uploaded bytes and return (safe_filename, source_type, mime_type)."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS.keys()))
        raise ValidationError(f"Unsupported file extension '{ext}'. Allowed: {allowed}")

    if not data:
        raise ValidationError(f"File '{safe_name}' is empty.")

    if len(data) > settings.MAX_UPLOAD_BYTES:
        raise ValidationError(
            f"File '{safe_name}' exceeds maximum upload size of {settings.MAX_UPLOAD_MB} MB."
        )

    source_type = SUPPORTED_EXTENSIONS[ext]
    mime_type = EXTENSION_TO_MIME[ext]

    # Magic-byte & structural integrity verification
    if source_type == "pdf":
        if not data[:1024].lstrip().startswith(b"%PDF-"):
            raise ValidationError(f"'{safe_name}' does not have a valid PDF file signature.")
        try:
            import fitz

            with fitz.open(stream=data, filetype="pdf") as doc:
                if doc.is_encrypted:
                    raise ValidationError(f"'{safe_name}' is password-protected/encrypted.")
                if doc.page_count == 0:
                    raise ValidationError(f"'{safe_name}' contains zero pages.")
        except ValidationError:
            raise
        except Exception as exc:
            raise ValidationError(f"'{safe_name}' appears corrupted or unreadable PDF: {exc}") from exc

    elif source_type in {"docx", "xlsx"}:
        if not data.startswith(b"PK\x03\x04"):
            raise ValidationError(f"'{safe_name}' is not a valid ZIP-based Office document.")
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = set(zf.namelist())
                if source_type == "docx" and "word/document.xml" not in names:
                    raise ValidationError(f"'{safe_name}' is missing word/document.xml.")
                if source_type == "xlsx" and not any(n.startswith("xl/") for n in names):
                    raise ValidationError(f"'{safe_name}' is missing Excel xl/ structure.")
                bad = zf.testzip()
                if bad is not None:
                    raise ValidationError(f"'{safe_name}' has a corrupted archive member: {bad}")
        except ValidationError:
            raise
        except Exception as exc:
            raise ValidationError(f"'{safe_name}' appears corrupted: {exc}") from exc

    elif source_type == "image":
        if ext == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValidationError(f"'{safe_name}' does not have a valid PNG signature.")
        if ext in {".jpg", ".jpeg"} and not data.startswith(b"\xff\xd8\xff"):
            raise ValidationError(f"'{safe_name}' does not have a valid JPEG signature.")
        try:
            with Image.open(io.BytesIO(data)) as img:
                img.verify()
        except Exception as exc:
            raise ValidationError(f"'{safe_name}' is a corrupted or invalid image: {exc}") from exc

    elif source_type in {"txt", "md", "csv", "html"}:
        if b"\x00" in data[:4096]:
            raise ValidationError(f"'{safe_name}' appears to be a binary file, not {source_type}.")
        try:
            data[:8192].decode("utf-8")
        except UnicodeDecodeError:
            # Allow latin-1 fallback for CSV/TXT
            try:
                data[:8192].decode("latin-1")
            except UnicodeDecodeError as exc:
                raise ValidationError(f"'{safe_name}' has an unsupported text encoding.") from exc

    return safe_name, source_type, mime_type
