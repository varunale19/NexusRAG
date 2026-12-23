"""Table extraction, Markdown conversion, summary generation, and row-based chunking.

Key rule:
- Always preserve full Markdown tables for LLM generation.
- Generate a compact 2-3 line summary + column headers for embedding and
  bge-reranker-base so its 512-token limit never truncates large tables.
- Split large tables by rows while repeating header rows in every chunk.
"""

from __future__ import annotations

import re
from typing import Any

from backend.config import settings

_UNIT_PATTERN = re.compile(
    r"\(([^)]*(?:%|usd|\$|eur|€|gbp|£|inr|₹|million|billion|thousand|m\b|bn\b|k\b|kg|g\b|ms|s\b|sec|hrs?|days?|yrs?|°c|°f|gb|mb|tb|hz|kw|mw)[^)]*)\)",
    re.IGNORECASE,
)


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    s = str(val)
    if s.lower() in {"nan", "nat", "none"}:
        return ""
    s = re.sub(r"\s+", " ", s.replace("|", "\\|")).strip()
    return s


def rows_to_markdown(rows: list[list[Any]]) -> tuple[str, list[str], list[list[str]]]:
    """Convert 2D row list to (markdown_table, headers, data_rows)."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        c_row = [_clean_cell(cell) for cell in row]
        if any(c_row):
            cleaned_rows.append(c_row)

    if not cleaned_rows:
        return "", [], []

    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]

    headers = padded[0]
    # Replace completely blank header names with Column N
    headers = [h if h else f"Column {i + 1}" for i, h in enumerate(headers)]
    data_rows = padded[1:]

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in data_rows:
        md_lines.append("| " + " | ".join(r) + " |")

    return "\n".join(md_lines), headers, data_rows


def dataframe_to_markdown(df: Any) -> tuple[str, list[str], list[list[str]]]:
    """Convert a pandas DataFrame into Markdown plus structured headers/rows."""
    headers = [_clean_cell(col) or f"Column {i + 1}" for i, col in enumerate(df.columns)]
    data_rows = [[_clean_cell(val) for val in row] for row in df.itertuples(index=False, name=None)]
    data_rows = [r for r in data_rows if any(r)]
    if not headers and not data_rows:
        return "", [], []
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in data_rows:
        md_lines.append("| " + " | ".join(r) + " |")
    return "\n".join(md_lines), headers, data_rows


def extract_units_from_headers(headers: list[str], notes: str = "") -> list[str]:
    units: list[str] = []
    seen: set[str] = set()
    for text in [*headers, notes]:
        if not text:
            continue
        for match in _UNIT_PATTERN.findall(text):
            u = match.strip()
            if u and u.lower() not in seen:
                seen.add(u.lower())
                units.append(u)
        if "%" in text and "%" not in seen:
            seen.add("%")
            units.append("%")
        if "$" in text and "USD/$" not in seen:
            seen.add("USD/$")
            units.append("USD/$")
    return units[:10]


def build_table_summary(
    *,
    headers: list[str],
    data_rows: list[list[str]],
    title: str = "",
    sheet_name: str = "",
    section: str = "",
    units: list[str] | None = None,
    notes: str = "",
) -> str:
    """Build a compact 2-3 line summary + column headers for embedding & bge-reranker-base."""
    label_parts = []
    if title:
        label_parts.append(title)
    if sheet_name:
        label_parts.append(f"Sheet: {sheet_name}")
    elif section:
        label_parts.append(f"Section: {section}")
    heading = " | ".join(label_parts) if label_parts else "Data Table"

    clean_headers = [h for h in headers if h][:20]
    header_str = ", ".join(clean_headers) if clean_headers else "unnamed columns"
    unit_list = units if units is not None else extract_units_from_headers(headers, notes)
    unit_str = f" Units: {', '.join(unit_list)}." if unit_list else ""

    row_count = len(data_rows)
    col_count = len(headers)

    sample_row_labels = []
    if data_rows:
        for r in data_rows[:4]:
            if r and r[0]:
                sample_row_labels.append(r[0][:40])
    sample_str = f" Example entries: {', '.join(sample_row_labels)}." if sample_row_labels else ""

    line1 = f"Table: {heading} ({row_count} rows x {col_count} columns)."
    line2 = f"Columns: {header_str}.{unit_str}"
    line3 = (notes.strip()[:160] + " " if notes.strip() else "") + sample_str.strip()
    lines = [line1, line2]
    if line3.strip():
        lines.append(line3.strip())
    return "\n".join(lines)


def parse_markdown_table_string(md_table: str) -> tuple[list[str], list[list[str]]]:
    """Parse a Markdown pipe table back into (headers, data_rows)."""
    lines = [ln.strip() for ln in md_table.splitlines() if ln.strip() and "|" in ln]
    if len(lines) < 2:
        return [], []

    def _split(line: str) -> list[str]:
        s = line.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return [c.strip() for c in re.split(r"(?<!\\)\|", s)]

    headers = _split(lines[0])
    start_idx = 1
    if len(lines) > 1 and re.match(r"^[\|\s:\-]+$", lines[1]):
        start_idx = 2
    data_rows = [_split(ln) for ln in lines[start_idx:]]
    return headers, data_rows


def chunk_markdown_table(
    md_table: str,
    *,
    max_rows_per_chunk: int | None = None,
) -> list[tuple[str, int, int]]:
    """Split a Markdown table by rows, repeating headers in every chunk.

    Returns list of (markdown_chunk, start_row_1based, end_row_1based).
    """
    max_rows = max_rows_per_chunk or settings.TABLE_MAX_ROWS_PER_CHUNK
    headers, data_rows = parse_markdown_table_string(md_table)
    if not headers:
        return [(md_table.strip(), 1, 1)] if md_table.strip() else []
    if not data_rows:
        return [(md_table.strip(), 0, 0)]

    header_block = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    if len(data_rows) <= max_rows:
        return [(md_table.strip(), 1, len(data_rows))]

    chunks: list[tuple[str, int, int]] = []
    for start in range(0, len(data_rows), max_rows):
        batch = data_rows[start : start + max_rows]
        lines = header_block + ["| " + " | ".join(r + [""] * max(0, len(headers) - len(r))) + " |" for r in batch]
        chunks.append(("\n".join(lines), start + 1, start + len(batch)))
    return chunks
