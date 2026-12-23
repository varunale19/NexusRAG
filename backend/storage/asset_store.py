"""Safe persistence, serving, and deletion of raw PNG visual assets."""

from __future__ import annotations

import io
import logging
import shutil
from pathlib import Path

from PIL import Image

from backend.config import settings

logger = logging.getLogger(__name__)


class AssetStore:
    """Stores raw cropped/extracted visual assets under ASSETS_DIR/<doc_id>/."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = Path(base_dir or settings.ASSETS_DIR).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _safe_resolve(self, relative_path: str) -> Path:
        target = (self.base_dir / relative_path).resolve()
        if target != self.base_dir and self.base_dir not in target.parents:
            raise ValueError(f"Unsafe asset path rejected: {relative_path}")
        return target

    def save_png(self, doc_id: str, asset_name: str, image_bytes: bytes) -> str:
        """Save image bytes as a normalized PNG and return relative path (POSIX slashes)."""
        safe_doc = "".join(ch for ch in doc_id if ch.isalnum() or ch in ("-", "_"))
        safe_name = "".join(ch for ch in asset_name if ch.isalnum() or ch in ("-", "_", "."))
        if not safe_name.lower().endswith(".png"):
            safe_name = f"{safe_name}.png"

        rel_path = f"{safe_doc}/{safe_name}"
        abs_path = self._safe_resolve(rel_path)
        abs_path.parent.mkdir(parents=True, exist_ok=True)

        # Normalize to PNG without degrading chart legibility
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.mode not in ("RGB", "RGBA", "L"):
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=False)
            abs_path.write_bytes(buf.getvalue())

        return rel_path

    def save_raw_png(self, doc_id: str, asset_name: str, png_bytes: bytes) -> str:
        """Write raw PNG bytes directly when already encoded as PNG."""
        safe_doc = "".join(ch for ch in doc_id if ch.isalnum() or ch in ("-", "_"))
        safe_name = "".join(ch for ch in asset_name if ch.isalnum() or ch in ("-", "_", "."))
        if not safe_name.lower().endswith(".png"):
            safe_name = f"{safe_name}.png"

        rel_path = f"{safe_doc}/{safe_name}"
        abs_path = self._safe_resolve(rel_path)
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_bytes(png_bytes)
        return rel_path

    def read_bytes(self, relative_path: str) -> bytes | None:
        if not relative_path:
            return None
        try:
            abs_path = self._safe_resolve(relative_path)
            if abs_path.is_file():
                return abs_path.read_bytes()
        except Exception as exc:
            logger.warning("Failed to read asset %s: %s", relative_path, exc)
        return None

    def get_absolute_path(self, relative_path: str) -> Path | None:
        if not relative_path:
            return None
        try:
            abs_path = self._safe_resolve(relative_path)
            return abs_path if abs_path.is_file() else None
        except ValueError:
            return None

    def delete_asset(self, relative_path: str) -> bool:
        if not relative_path:
            return False
        try:
            abs_path = self._safe_resolve(relative_path)
            if abs_path.is_file():
                abs_path.unlink()
                return True
        except Exception as exc:
            logger.warning("Failed to delete asset %s: %s", relative_path, exc)
        return False

    def delete_document_assets(self, doc_id: str) -> int:
        safe_doc = "".join(ch for ch in doc_id if ch.isalnum() or ch in ("-", "_"))
        doc_dir = self._safe_resolve(safe_doc)
        if not doc_dir.exists():
            return 0
        count = sum(1 for p in doc_dir.rglob("*") if p.is_file())
        shutil.rmtree(doc_dir, ignore_errors=True)
        return count

    def public_url_path(self, relative_path: str | None) -> str | None:
        if not relative_path:
            return None
        cleaned = relative_path.replace("\\", "/").lstrip("/")
        return f"/assets/{cleaned}"


asset_store = AssetStore()
