"""Single wrapper for Gemini Flash (google-genai SDK) with tenacity retries.

Used exclusively for:
1. Image, chart, and diagram visual understanding
2. Query rewriting (follow-ups -> standalone search queries; retry queries)
3. Final multimodal answer generation (sync and streaming)
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Iterator

from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from backend.config import settings

logger = logging.getLogger(__name__)


def _is_retryable_error(exc: BaseException) -> bool:
    """Retry only transient network/rate-limit/server errors."""
    msg = str(exc).lower()
    retry_markers = (
        "429",
        "resource_exhausted",
        "resourceexhausted",
        "rate limit",
        "quota",
        "503",
        "500",
        "unavailable",
        "deadline",
        "timeout",
        "temporarily",
        "connection reset",
    )
    return any(marker in msg for marker in retry_markers)


class GeminiConfigError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or google-genai is unavailable."""


class GeminiClient:
    """Thread-safe lazy wrapper around the google-genai SDK."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = (api_key if api_key is not None else settings.GEMINI_API_KEY).strip()
        self.model = (model if model is not None else settings.GEMINI_MODEL).strip() or "gemini-3.5-flash-lite"
        self._client: Any = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key != "your_gemini_api_key_here")

    def _get_client(self) -> Any:
        if not self.is_configured:
            raise GeminiConfigError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and set a valid Gemini API key."
            )
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise GeminiConfigError(
                    "google-genai SDK is not installed. Run: pip install google-genai"
                ) from exc
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _build_types(self) -> Any:
        from google.genai import types

        return types

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1.5, min=2, max=20),
        retry=retry_if_exception(_is_retryable_error),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def analyze_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/png",
        context_hint: str = "",
    ) -> dict[str, Any]:
        """Extract structured visual meaning from an image, chart, or diagram.

        Focuses on visual semantics (labels, axes, units, trends, entities,
        relationships, data points) rather than duplicating plain OCR.
        """
        client = self._get_client()
        types = self._build_types()

        prompt = (
            "Analyze this image, chart, or diagram extracted from a document.\n"
            "Return ONLY a valid JSON object (no markdown fences) with these keys:\n"
            "{\n"
            '  "element_type": "chart" | "diagram" | "table_image" | "photo" | "figure",\n'
            '  "title": "title or short descriptive name",\n'
            '  "summary": "2-4 sentence factual summary of what this visual shows",\n'
            '  "axes": {"x": "label and unit or null", "y": "label and unit or null"},\n'
            '  "units": ["units visible such as %, USD, $M, ms"],\n'
            '  "trends": ["key observed trends, peaks, drops, or comparisons"],\n'
            '  "key_values": ["exact labeled values/data points visible"],\n'
            '  "entities": ["named products, metrics, categories, systems, people"],\n'
            '  "relationships": ["structural/causal/flow relationships shown in diagrams/charts"],\n'
            '  "visible_labels": ["important legend/axis/node labels"]\n'
            "}\n"
            "Rules: Report only what is visually grounded in the image. Do not guess hidden numbers."
        )
        if context_hint:
            prompt += f"\nSurrounding document context hint (for terminology only): {context_hint[:400]}"

        contents = [
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ]

        config = types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=1024,
            response_mime_type="application/json",
        )
        response = client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        raw_text = (getattr(response, "text", None) or "").strip()
        return _parse_vision_json(raw_text)

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.0, min=1, max=10),
        retry=retry_if_exception(_is_retryable_error),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def rewrite_query(
        self,
        question: str,
        history: list[dict[str, str]],
        *,
        latest_image_caption: str | None = None,
        latest_source_context: str | None = None,
    ) -> str:
        """Rewrite a follow-up question into a standalone search query.

        When `latest_source_context` or `latest_image_caption` is provided (user
        referenced a newly added link, article, PDF, video, or image), pronouns
        are resolved strictly from that newest source's context and earlier
        conversation turns are NOT used.
        """
        source_clean = (latest_source_context or latest_image_caption or "").strip()
        if not history and not source_clean:
            return question.strip()

        client = self._get_client()
        types = self._build_types()

        if source_clean:
            # Hard isolation: never leak stale topics/entities from older conversation turns
            label = "Latest uploaded image caption" if latest_image_caption and not latest_source_context else "Newly added source context"
            context_block = f"{label}:\n{source_clean[:1000]}"
        else:
            history_lines = []
            for msg in history[-settings.HISTORY_WINDOW :]:
                role = "User" if msg.get("role") == "user" else "Assistant"
                content = (msg.get("content") or "").strip()
                if len(content) > 500:
                    content = content[:500] + "..."
                history_lines.append(f"{role}: {content}")
            context_block = "Conversation history:\n" + "\n".join(history_lines)

        prompt = (
            "Rewrite the user's latest question into ONE concise standalone search query.\n"
            "Rules:\n"
            "- Do NOT carry over topics or entities from earlier chat turns when the user refers "
            "to a newly added link, article, PDF, video, or image (e.g., 'this link', 'new link', "
            "'latest url', 'wikipedia link', 'just added', 'this article', 'this video', 'this pdf', "
            "'latest photo', 'this photo', 'new image', 'photo I just sent'). Resolve pronouns ONLY "
            "from the newly added source's title/caption/context.\n"
            "- Resolve pronouns/references (e.g., 'it', 'him', 'her', 'they', 'this person', 'that chart', 'compare them', 'those numbers') "
            "using the provided context.\n"
            "- When resolving a person or entity pronoun ('him', 'her', 'this person'), substitute ONLY the entity name "
            "(e.g., 'Narendra Modi'). NEVER copy visual descriptions from the assistant's previous answer "
            "or image caption (do NOT include words like 'formal portrait', 'headshot', 'smiling', 'white kurta', 'dark grey waistcoat', clothing, colors, poses, or backgrounds).\n"
            "- NEVER include citation tags or evidence IDs (like [E1], E3, [W1]) in the standalone query.\n"
            "- Do NOT answer the question.\n"
            "- Do NOT introduce facts not mentioned in the context or question.\n"
            "- Preserve exact document names, metrics, dates, table/figure labels, and technical terms when directly relevant to the user's question.\n"
            "- If the question is already standalone, return it unchanged.\n"
            "- Output ONLY the rewritten query text, with no quotes or preamble.\n\n"
            f"{context_block}\n\n"
            f"Latest question: {question.strip()}\n"
            "Standalone query:"
        )
        config = types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=160,
        )
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )
        rewritten = (getattr(response, "text", None) or "").strip().strip('"').strip("'")
        # Strip any accidental citation tags/IDs like [E3], [W1], or bare "E3"
        rewritten = re.sub(r"\[[EW]\d+(?:\s*[,;/]\s*[EW]\d+)*\]", "", rewritten)
        rewritten = re.sub(r"\b[EW]\d+\b", "", rewritten)
        rewritten = re.sub(r"\s{2,}", " ", rewritten).strip()
        return rewritten or question.strip()

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.0, min=1, max=10),
        retry=retry_if_exception(_is_retryable_error),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def rewrite_query_for_retry(self, question: str, failed_query: str) -> str:
        """Broaden/rephrase a query once when initial reranked evidence is weak."""
        client = self._get_client()
        types = self._build_types()

        prompt = (
            "The initial document retrieval query did not find strong evidence.\n"
            "Generate ONE alternative standalone search query with clearer keywords, synonyms, "
            "or expanded terminology to locate the answer in documents, tables, or charts.\n"
            "Do NOT answer the question. Output ONLY the new search query.\n\n"
            f"Original question: {question.strip()}\n"
            f"Previous query: {failed_query.strip()}\n"
            "Alternative search query:"
        )
        config = types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=160,
        )
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )
        alt = (getattr(response, "text", None) or "").strip().strip('"').strip("'")
        return alt or question.strip()

    def _build_multimodal_contents(
        self,
        user_text: str,
        image_parts: list[dict[str, Any]] | None = None,
    ) -> list[Any]:
        types = self._build_types()
        parts: list[Any] = [user_text]
        for img in image_parts or []:
            data = img.get("data")
            if not data:
                continue
            label = img.get("label", "")
            mime_type = img.get("mime_type", "image/png")
            if label:
                parts.append(f"\n[Attached raw visual asset for evidence {label}]")
            parts.append(types.Part.from_bytes(data=data, mime_type=mime_type))
        return parts

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1.5, min=2, max=20),
        retry=retry_if_exception(_is_retryable_error),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def generate_answer(
        self,
        system_prompt: str,
        user_text: str,
        image_parts: list[dict[str, Any]] | None = None,
    ) -> str:
        """Run non-streaming multimodal Gemini generation."""
        client = self._get_client()
        types = self._build_types()

        contents = self._build_multimodal_contents(user_text, image_parts)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=settings.LLM_TEMPERATURE,
            max_output_tokens=settings.MAX_OUTPUT_TOKENS,
        )
        response = client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        return (getattr(response, "text", None) or "").strip()

    def stream_answer(
        self,
        system_prompt: str,
        user_text: str,
        image_parts: list[dict[str, Any]] | None = None,
    ) -> Iterator[str]:
        """Yield text chunks from streaming multimodal Gemini generation."""
        client = self._get_client()
        types = self._build_types()

        contents = self._build_multimodal_contents(user_text, image_parts)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=settings.LLM_TEMPERATURE,
            max_output_tokens=settings.MAX_OUTPUT_TOKENS,
        )

        # Retry establishing the stream before yielding any chunks.
        stream = self._open_stream(client, contents, config)
        for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield text

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.5, min=2, max=15),
        retry=retry_if_exception(_is_retryable_error),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def _open_stream(self, client: Any, contents: list[Any], config: Any) -> Any:
        return client.models.generate_content_stream(
            model=self.model,
            contents=contents,
            config=config,
        )

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.0, min=1, max=8),
        retry=retry_if_exception(_is_retryable_error),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def classify_web_fallback(
        self,
        *,
        question: str,
        rewritten_query: str,
        local_context_summary: str = "",
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Lightweight classifier deciding if an unanswered query warrants live web search.

        Returns JSON dict:
          {"allow_web_search": bool, "entity_or_topic": str, "search_query": str, "reason": str}
        """
        client = self._get_client()
        types = self._build_types()

        history_lines = []
        for msg in (history or [])[-4:]:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = (msg.get("content") or "").strip()[:300]
            if content:
                history_lines.append(f"{role}: {content}")
        history_block = "\n".join(history_lines) if history_lines else "(none)"
        context_block = (local_context_summary or "").strip()[:1000] or "(none)"

        prompt = (
            "Decide whether a live Google Search fallback should be triggered for a user query "
            "whose full answer is NOT available in the user's uploaded documents.\n\n"
            "ALLOW web search (allow_web_search=true) ONLY when ALL are true:\n"
            "1. The user asks for general, public, real-world background, biographical, career, "
            "historical, or factual information about an identifiable person, organization, place, "
            "product, event, or concept (e.g., 'who is he?', 'tell me about Narendra Modi', "
            "'say some lines about him, from latest photo i send to u'). Note: referencing 'the photo I sent' "
            "just to identify WHO the person is STILL qualifies for web search when the question asks for "
            "biographical/background lines about them!\n"
            "2. The query is NOT asking for visual appearance/clothing/pose inside the photo, "
            "private/document-specific facts, internal metrics, table values, equations, "
            "financial numbers from an uploaded PDF/spreadsheet, or document citations.\n\n"
            "DENY web search (allow_web_search=false) if:\n"
            "- The query asks to describe what is visually inside the photo (e.g., clothing, kurta, pose, colors, background).\n"
            "- The query asks about 'this PDF', 'the document', specific uploaded report metrics/numbers/tables/equations, private data, or has no clear public entity/topic.\n\n"
            "For search_query, output ONLY the clean entity/topic search query (e.g., 'Narendra Modi'). "
            "Do NOT include visual descriptions ('formal portrait', 'white kurta', etc.) or citation tags ('E3').\n\n"
            "Return ONLY a JSON object with keys:\n"
            "{\n"
            '  "allow_web_search": true | false,\n'
            '  "entity_or_topic": "resolved public entity or topic name, or empty string",\n'
            '  "search_query": "concise standalone Google Search query, or empty string",\n'
            '  "reason": "short one-line rationale"\n'
            "}\n\n"
            f"Recent conversation:\n{history_block}\n\n"
            f"Relevant local document/image snippet (for entity resolution only):\n{context_block}\n\n"
            f"User question: {question.strip()}\n"
            f"Resolved standalone query: {rewritten_query.strip()}\n"
        )
        config = types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=200,
            response_mime_type="application/json",
        )
        response = client.models.generate_content(
            model=settings.GEMINI_WEB_SEARCH_MODEL or self.model,
            contents=prompt,
            config=config,
        )
        raw_text = (getattr(response, "text", None) or "").strip()
        return _parse_classifier_json(raw_text)

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.5, min=2, max=15),
        retry=retry_if_exception(_is_retryable_error),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def web_search_grounded(
        self,
        *,
        query: str,
        system_prompt: str,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Execute a grounded Gemini call with Google Search enabled.

        Uses tools=[{"google_search": {}}] and returns raw answer text plus
        verified grounding_chunks, grounding_supports, and web_search_queries
        extracted strictly from response.candidates[0].grounding_metadata.
        """
        client = self._get_client()
        types = self._build_types()
        target_model = (model or settings.GEMINI_WEB_SEARCH_MODEL or "gemini-3.5-flash-lite").strip()

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[{"google_search": {}}],
            temperature=0.0,
            max_output_tokens=1024,
        )
        response = client.models.generate_content(
            model=target_model,
            contents=query.strip(),
            config=config,
        )
        text = (getattr(response, "text", None) or "").strip()
        grounding_chunks, grounding_supports, web_queries = _extract_grounding_metadata(response)
        return {
            "text": text,
            "model": target_model,
            "grounding_chunks": grounding_chunks,
            "grounding_supports": grounding_supports,
            "web_search_queries": web_queries,
        }


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_grounding_metadata(
    response: Any,
) -> tuple[list[dict[str, str]], list[dict[str, Any]], list[str]]:
    """Extract verified URLs/titles and support segments from Gemini grounding_metadata."""
    candidates = _get_field(response, "candidates", []) or []
    if not candidates:
        return [], [], []

    metadata = _get_field(candidates[0], "grounding_metadata")
    if metadata is None:
        return [], [], []

    raw_chunks = _get_field(metadata, "grounding_chunks", []) or []
    chunks: list[dict[str, str]] = []
    for idx, ch in enumerate(raw_chunks):
        web = _get_field(ch, "web")
        uri = str(_get_field(web, "uri", "") or "").strip()
        title = str(_get_field(web, "title", "") or "").strip()
        chunks.append({"index": str(idx), "url": uri, "title": title})

    raw_supports = _get_field(metadata, "grounding_supports", []) or []
    supports: list[dict[str, Any]] = []
    for sup in raw_supports:
        segment = _get_field(sup, "segment")
        seg_text = str(_get_field(segment, "text", "") or "").strip()
        end_index = _get_field(segment, "end_index")
        indices = _get_field(sup, "grounding_chunk_indices", []) or []
        if indices:
            supports.append(
                {
                    "text": seg_text,
                    "end_index": end_index,
                    "chunk_indices": [int(i) for i in indices],
                }
            )

    raw_queries = _get_field(metadata, "web_search_queries", []) or []
    queries = [str(q).strip() for q in raw_queries if q]
    return chunks, supports, queries


def _parse_classifier_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return {
                "allow_web_search": bool(data.get("allow_web_search", False)),
                "entity_or_topic": str(data.get("entity_or_topic") or "").strip(),
                "search_query": str(data.get("search_query") or "").strip(),
                "reason": str(data.get("reason") or "").strip(),
            }
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                if isinstance(data, dict):
                    return {
                        "allow_web_search": bool(data.get("allow_web_search", False)),
                        "entity_or_topic": str(data.get("entity_or_topic") or "").strip(),
                        "search_query": str(data.get("search_query") or "").strip(),
                        "reason": str(data.get("reason") or "").strip(),
                    }
            except json.JSONDecodeError:
                pass
    return {"allow_web_search": False, "entity_or_topic": "", "search_query": "", "reason": "parse_failed"}


def _parse_vision_json(raw_text: str) -> dict[str, Any]:
    """Safely parse JSON from Gemini Vision response."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass
    return {
        "element_type": "figure",
        "title": "Visual element",
        "summary": raw_text[:800] if raw_text else "Visual element extracted from document.",
        "axes": {"x": None, "y": None},
        "units": [],
        "trends": [],
        "key_values": [],
        "entities": [],
        "relationships": [],
        "visible_labels": [],
    }


gemini_client = GeminiClient()
