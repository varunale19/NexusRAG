"""Claim-level [E#] citation parser, resolver, and hallucinated-tag stripper."""

from __future__ import annotations

import re
from typing import Any

# Matches [E1], [W1], [E12], and also grouped forms like [E1, E2] or [W1; W2]
_GROUP_TAG_RE = re.compile(r"\[([EW]\d+(?:\s*[,;/]\s*[EW]\d+)*)\]")
_SINGLE_ID_RE = re.compile(r"\b[EW]\d+\b")

_ABSTENTION_MARKERS = (
    "cannot answer this based on the provided documents",
    "cannot answer this reliably based on the provided documents",
    "not enough information in the provided",
    "insufficient evidence in the provided",
    "do not contain enough information",
    "does not contain enough information",
    "not mentioned in the provided documents",
)


def parse_and_validate_citations(
    answer_text: str,
    evidence_map: dict[str, dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Parse all [E#] tags, resolve valid ones against evidence_map, and DROP invalid IDs.

    Returns:
        (cleaned_answer_text, resolved_citations_in_order, dropped_invalid_ids)
    """
    if not answer_text:
        return "", [], []

    seen_valid: list[str] = []
    seen_set: set[str] = set()
    dropped: list[str] = []

    def _replace_tag(match: re.Match[str]) -> str:
        inner = match.group(1)
        ids = _SINGLE_ID_RE.findall(inner)
        kept: list[str] = []
        for eid in ids:
            if eid in evidence_map:
                kept.append(f"[{eid}]")
                if eid not in seen_set:
                    seen_set.add(eid)
                    seen_valid.append(eid)
            else:
                dropped.append(eid)
        return "".join(kept)

    cleaned = _GROUP_TAG_RE.sub(_replace_tag, answer_text)
    # Clean up double spaces or orphan spaces before punctuation caused by stripped tags
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = cleaned.strip()

    resolved_citations = [evidence_map[eid] for eid in seen_valid]
    return cleaned, resolved_citations, sorted(set(dropped))


def detect_abstention(answer_text: str) -> bool:
    low = (answer_text or "").lower()
    return any(marker in low for marker in _ABSTENTION_MARKERS)


class StreamingCitationFilter:
    """Buffers partial '[' tokens during streaming so invalid [E#] tags are dropped live."""

    def __init__(self, evidence_map: dict[str, dict[str, Any]]) -> None:
        self.evidence_map = evidence_map
        self._buffer = ""
        self.seen_valid: list[str] = []
        self._seen_set: set[str] = set()
        self.dropped: list[str] = []

    def _resolve_match(self, match: re.Match[str]) -> str:
        ids = _SINGLE_ID_RE.findall(match.group(1))
        kept = []
        for eid in ids:
            if eid in self.evidence_map:
                kept.append(f"[{eid}]")
                if eid not in self._seen_set:
                    self._seen_set.add(eid)
                    self.seen_valid.append(eid)
            else:
                self.dropped.append(eid)
        return "".join(kept)

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buffer += chunk
        output_parts: list[str] = []

        while "[" in self._buffer:
            idx = self._buffer.index("[")
            if idx > 0:
                output_parts.append(self._buffer[:idx])
                self._buffer = self._buffer[idx:]

            close_idx = self._buffer.find("]")
            if close_idx == -1:
                # Hold back if it could still be an [E#] tag
                if len(self._buffer) <= 24:
                    break
                # Too long to be a citation tag -> flush '[' literally
                output_parts.append(self._buffer[0])
                self._buffer = self._buffer[1:]
                continue

            candidate = self._buffer[: close_idx + 1]
            self._buffer = self._buffer[close_idx + 1 :]
            if _GROUP_TAG_RE.fullmatch(candidate):
                output_parts.append(_GROUP_TAG_RE.sub(self._resolve_match, candidate))
            else:
                output_parts.append(candidate)

        if "[" not in self._buffer:
            output_parts.append(self._buffer)
            self._buffer = ""

        return "".join(output_parts)

    def flush(self) -> str:
        if not self._buffer:
            return ""
        tail = _GROUP_TAG_RE.sub(self._resolve_match, self._buffer)
        self._buffer = ""
        return tail

    def resolved_citations(self) -> list[dict[str, Any]]:
        return [self.evidence_map[eid] for eid in self.seen_valid]
