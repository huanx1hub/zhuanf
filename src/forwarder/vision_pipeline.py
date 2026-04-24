"""Vision candidate extraction pipeline for chart screenshots.

The upgraded parser can use image evidence in two ways:

- text-first: fill or refine a text-derived entry draft
- image-first: extract one or more entry candidates directly from the image
"""

from __future__ import annotations

import base64
import json
import logging
import re
from typing import Any

import httpx

from forwarder.ai_parser import _extract_json_content
from forwarder.config import get_settings
from forwarder.draft_models import DraftEntrySignal
from forwarder.draft_models import ImageCandidate
from forwarder.draft_models import ImageDetectedValue
from forwarder.draft_models import ImagePipelineResult
from forwarder.draft_models import ParseContext
from forwarder.draft_models import filter_image_candidates
from forwarder.orchestration_policy import candidate_optional_rr_fields
from forwarder.orchestration_policy import candidate_priority_vision_fields
from forwarder.orchestration_policy import candidate_vision_missing_fields
from forwarder.parse_rules import dedupe_candidates as _dedupe_entry_candidates
from forwarder.parse_rules import dedupe_price_levels as _dedupe_price_levels
from forwarder.parse_rules import normalize_side_token
from forwarder.parse_rules import normalize_symbol_token
from forwarder.parse_rules import positive_float as _safe_float
from forwarder.parse_rules import recognize_order_type

logger = logging.getLogger(__name__)

_vision_http_client: httpx.AsyncClient | None = None

# GPT-4o-mini does not expose calibrated field-level confidence.
_VISION_CONFIDENCE = 1.0

VISION_SYSTEM_PROMPT = """You extract zero or more actionable entry candidates from a trading chart image.
Return JSON only with these keys:
- symbol: string or null
- current_price: number or null
- observed_price_levels: array of numbers
- entry_candidates: array of objects, where each object has:
  - symbol: string or null
  - side: "LONG" | "SHORT" | null
  - order_type: "MARKET" | "LIMIT" | null
  - entry_price: number or null
  - tp_levels: array of numbers
  - sl: number or null
  - observed_price_levels: array of numbers
  - reason: short string
- reason: short string

Rules:
- Prefer precision over recall.
- For RR execution, stop-loss / invalidation is the highest-priority field. Take-profit levels are optional.
- Return multiple entry_candidates only when the setups are clearly independent.
- Do not extract entry candidates from trade-result or position-management screenshots.
- If the accompanying text mentions TP/SL hit, trade closed, breakeven, partial close, or similar follow-up management, return an empty entry_candidates array.
- Distinguish current_price from entry_price. Do not use current_price as entry_price unless the image clearly implies a market entry.
- TradingView long/short position boxes are highly important:
  - Treat the shared horizontal boundary between stacked reward/risk rectangles as entry_price.
  - Treat the far boundary on the adverse side as sl.
  - Treat the far boundary on the reward side as at least one tp_levels value.
  - If only one reward boundary is visible, return that single value in tp_levels instead of [].
  - If additional labeled target lines are visible on the reward side, include them in tp_levels as well.
- If you can infer a credible sl but not tp_levels, still return the sl and leave tp_levels as [].
- Always populate observed_price_levels with clearly readable setup-related horizontal levels such as box boundaries, labeled target lines, stop lines, or highlighted horizontal levels, even when you are not fully sure which one is TP vs SL.
- Prefer price labels on the right axis that align with colored horizontal lines or position-box edges.
- Ignore unrelated indicator values, moving-average legends, timestamps, watermarks, and decorative labels.
- If side is not explicitly written, infer it only when the price geometry is clear:
  - tp > entry > sl => LONG
  - tp < entry < sl => SHORT
- If order_type is not explicit, infer LIMIT only when a separate entry level/zone is visible.
- Use text context as hints, but if the image contradicts weak text hints, prefer returning null fields instead of guessing.
- If a field is unclear, return null or [].
- Return valid JSON only with no markdown fences or extra commentary."""


def _get_vision_http_client() -> httpx.AsyncClient:
    global _vision_http_client
    if _vision_http_client is None or _vision_http_client.is_closed:
        _vision_http_client = httpx.AsyncClient()
    return _vision_http_client


async def run_vision_pipeline(
    context: ParseContext,
    draft_signal: DraftEntrySignal | None = None,
) -> ImagePipelineResult:
    settings = get_settings()
    candidates = filter_image_candidates(
        context.attachments,
        max_count=settings.vision_max_attachments,
    )
    if not candidates:
        return ImagePipelineResult(error_detail="no_image_attachments")

    best_result = ImagePipelineResult(error_detail="vision_no_useful_fields")
    for candidate in candidates:
        try:
            encoded = await _download_and_encode_image(
                candidate,
                timeout_seconds=settings.vision_timeout_seconds,
                max_bytes=settings.vision_max_image_bytes,
            )
            if encoded is None:
                result = ImagePipelineResult(
                    attachment_url=candidate.url,
                    error_detail="vision_image_too_large",
                )
                if not best_result.has_useful_fields():
                    best_result = result
                continue

            base64_data, media_type = encoded
            request_body = _build_vision_request(
                model=settings.vision_model,
                base64_image=base64_data,
                media_type=media_type,
                context_text=context.text,
                draft_signal=draft_signal,
            )

            client = _get_vision_http_client()
            response = await client.post(
                f"{settings.vision_api_base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.vision_api_key}",
                    "Content-Type": "application/json",
                },
                json=request_body,
                timeout=settings.vision_timeout_seconds,
            )
            response.raise_for_status()
            result = _parse_vision_response(response.json(), candidate.url)

        except Exception as exc:
            logger.exception("Vision pipeline failed for attachment=%s", candidate.url)
            result = ImagePipelineResult(
                attachment_url=candidate.url,
                error_detail=f"vision_error:{exc.__class__.__name__}",
            )

        if result.has_useful_fields():
            return result
        if not best_result.has_useful_fields() and result.error_detail:
            best_result = result

    return best_result


async def _download_and_encode_image(
    candidate: ImageCandidate,
    *,
    timeout_seconds: float,
    max_bytes: int,
) -> tuple[str, str] | None:
    if candidate.size_bytes is not None and candidate.size_bytes > max_bytes:
        return None

    if not candidate.url:
        return None

    client = _get_vision_http_client()
    response = await client.get(
        candidate.url,
        timeout=max(float(timeout_seconds or 0.0), 1.0),
    )
    response.raise_for_status()
    image_bytes = response.content

    if len(image_bytes) > max_bytes:
        return None

    media_type = _detect_media_type(candidate)
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return encoded, media_type


def _detect_media_type(candidate: ImageCandidate) -> str:
    content_type = (candidate.content_type or "").lower().split(";")[0].strip()
    if content_type.startswith("image/"):
        return content_type

    filename = (candidate.filename or "").lower()
    if filename.endswith(".png"):
        return "image/png"
    if filename.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if filename.endswith(".webp"):
        return "image/webp"
    return "image/png"


def _build_known_context(draft_signal: DraftEntrySignal | None) -> str:
    if draft_signal is None:
        return "- none"

    lines: list[str] = []
    if draft_signal.symbol:
        lines.append(f"- symbol: {draft_signal.symbol}")
    if draft_signal.side:
        lines.append(f"- side: {draft_signal.side}")
    if draft_signal.order_type:
        lines.append(f"- order_type: {draft_signal.order_type}")
    if draft_signal.entry_price is not None:
        lines.append(f"- entry_price: {draft_signal.entry_price}")
    if draft_signal.sl is not None:
        lines.append(f"- sl: {draft_signal.sl}")
    if draft_signal.tp_levels:
        lines.append(f"- tp_levels: {draft_signal.tp_levels}")
    if not lines:
        return "- none"
    return "\n".join(lines)


def _truncate_text(value: str, *, limit: int) -> str:
    cleaned = (value or "").strip()
    if len(cleaned) <= limit:
        return cleaned or "(empty)"
    return f"{cleaned[:limit].rstrip()}..."


def _build_vision_request(
    *,
    model: str,
    base64_image: str,
    media_type: str,
    context_text: str,
    draft_signal: DraftEntrySignal | None,
) -> dict[str, Any]:
    known_context = _build_known_context(draft_signal)
    priority_fields = (
        ", ".join(candidate_priority_vision_fields(draft_signal))
        if draft_signal is not None and candidate_priority_vision_fields(draft_signal)
        else "none"
    )
    optional_rr_fields = (
        ", ".join(candidate_optional_rr_fields(draft_signal))
        if draft_signal is not None and candidate_optional_rr_fields(draft_signal)
        else "none"
    )
    missing_fields = (
        ", ".join(candidate_vision_missing_fields(draft_signal))
        if draft_signal is not None and candidate_vision_missing_fields(draft_signal)
        else "none"
    )
    text_preview = _truncate_text(context_text, limit=900)

    return {
        "model": model,
        "temperature": 0,
        "max_tokens": 768,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Extract one or more independent entry candidates from this chart image.\n"
                            f"Known text context:\n{known_context}\n"
                            f"Critical execution fields: {priority_fields}\n"
                            f"Optional RR fields: {optional_rr_fields}\n"
                            f"All missing fields: {missing_fields}\n"
                            f"Original message text:\n{text_preview}\n"
                            "Focus on recovering a credible stop-loss first. "
                            "Take-profit levels are helpful but optional. "
                            "Prefer exact price labels over guesses. "
                            "If the chart is unclear, return an empty entry_candidates array."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{base64_image}",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
    }


def _parse_vision_response(
    response_json: dict[str, Any],
    attachment_url: str,
) -> ImagePipelineResult:
    try:
        content = response_json["choices"][0]["message"]["content"]
        cleaned = _extract_json_content(content)
        parsed = json.loads(cleaned)
    except Exception as exc:
        logger.warning("Vision response parse failed: %s", exc)
        return ImagePipelineResult(
            attachment_url=attachment_url,
            error_detail=f"vision_invalid_json:{exc}",
        )

    symbol_hint = _normalize_vision_symbol(parsed.get("symbol"))
    timeframe = _normalize_vision_timeframe(parsed.get("timeframe"))
    current_price = _safe_float(parsed.get("current_price"))
    observed_price_levels = _extract_observed_price_levels(parsed)

    entry_candidates, candidate_observed_price_levels = _build_entry_candidates_from_payload(
        parsed,
        symbol_hint=symbol_hint,
        current_price=current_price,
    )
    merged_observed_price_levels = _dedupe_price_levels(
        [*observed_price_levels, *candidate_observed_price_levels]
    )
    detected_values = _build_detected_values(
        entry_candidates,
        current_price=current_price,
        observed_price_levels=merged_observed_price_levels,
    )
    primary_candidate = entry_candidates[0] if entry_candidates else None
    result = ImagePipelineResult(
        attachment_url=attachment_url,
        template_name="vision",
        symbol=(primary_candidate.symbol if primary_candidate and primary_candidate.symbol else symbol_hint),
        timeframe=timeframe,
        current_price=current_price,
        sl=primary_candidate.sl if primary_candidate else None,
        tp_levels=list(primary_candidate.tp_levels) if primary_candidate else [],
        observed_price_levels=merged_observed_price_levels,
        entry_candidates=entry_candidates,
        detected_values=detected_values,
        error_detail=None,
    )
    if not result.has_useful_fields():
        result.error_detail = "vision_no_useful_fields"
    return result


def _build_entry_candidates_from_payload(
    parsed: dict[str, Any],
    *,
    symbol_hint: str | None,
    current_price: float | None,
) -> tuple[list[DraftEntrySignal], list[float]]:
    raw_candidates = parsed.get("entry_candidates")
    if not raw_candidates:
        raw_candidates = parsed.get("setups")
    if raw_candidates and not isinstance(raw_candidates, list):
        raw_candidates = [raw_candidates]

    normalized: list[DraftEntrySignal] = []
    observed_price_levels = _extract_observed_price_levels(parsed)
    for raw_candidate in raw_candidates or []:
        if not isinstance(raw_candidate, dict):
            continue
        observed_price_levels.extend(_extract_observed_price_levels(raw_candidate))
        candidate = _normalize_vision_candidate(
            raw_candidate,
            symbol_hint=symbol_hint,
            current_price=current_price,
        )
        if candidate is not None:
            normalized.append(candidate)

    if normalized:
        return _dedupe_entry_candidates(normalized), _dedupe_price_levels(observed_price_levels)

    legacy_candidate = _normalize_vision_candidate(
        parsed,
        symbol_hint=symbol_hint,
        current_price=current_price,
    )
    if legacy_candidate is None:
        return [], _dedupe_price_levels(observed_price_levels)
    return [legacy_candidate], _dedupe_price_levels(observed_price_levels)


def _normalize_vision_candidate(
    payload: dict[str, Any],
    *,
    symbol_hint: str | None,
    current_price: float | None,
) -> DraftEntrySignal | None:
    symbol = _normalize_vision_symbol(payload.get("symbol")) or symbol_hint
    candidate_current_price = _safe_float(payload.get("current_price")) or current_price
    observed_price_levels = _extract_observed_price_levels(payload)
    entry_price = (
        _safe_float(payload.get("entry_price"))
        or _safe_float(payload.get("entry"))
        or _safe_float(payload.get("limit_entry"))
    )
    sl = _safe_float(payload.get("sl"))
    if sl is None:
        sl = _safe_float(payload.get("stop_loss"))

    raw_tp = payload.get("tp_levels")
    if not raw_tp:
        raw_tp = payload.get("take_profit_levels")
    if not raw_tp:
        raw_tp = payload.get("tp")
    if not raw_tp:
        raw_tp = []
    if not isinstance(raw_tp, list):
        raw_tp = [raw_tp]
    tp_levels = [value for value in (_safe_float(item) for item in raw_tp) if value is not None and value > 0]
    tp_levels = sorted({float(value) for value in tp_levels})

    explicit_side = normalize_side_token(payload.get("side"))
    side = explicit_side
    reference_price = entry_price if entry_price is not None else candidate_current_price
    if side is None:
        side = _infer_side_from_price_shape(reference_price, tp_levels, sl)

    explicit_order_type = recognize_order_type(payload.get("order_type"))
    order_type = explicit_order_type

    if not any(
        (
            side,
            explicit_side,
            explicit_order_type,
            entry_price is not None,
            sl is not None,
            bool(tp_levels),
        )
    ):
        return None

    candidate = DraftEntrySignal(
        action="NEW_ENTRY",
        symbol=symbol,
        side=side,
        order_type=order_type,
        entry_price=entry_price,
        tp_levels=tp_levels,
        sl=sl,
        parser_name="vision",
        parser_confidence=_VISION_CONFIDENCE,
        reason=str(payload.get("reason") or ""),
    )

    if candidate.symbol:
        candidate.field_sources["symbol"] = "vision"
    if candidate.side:
        candidate.field_sources["side"] = "vision"
    if candidate.order_type:
        candidate.field_sources["order_type"] = "vision"
    if candidate.entry_price is not None:
        candidate.field_sources["entry_price"] = "vision"
    if candidate.sl is not None:
        candidate.field_sources["sl"] = "vision"
    if candidate.tp_levels:
        candidate.field_sources["tp_levels"] = "vision"
    return candidate


def _build_detected_values(
    entry_candidates: list[DraftEntrySignal],
    *,
    current_price: float | None,
    observed_price_levels: list[float] | None = None,
) -> list[ImageDetectedValue]:
    detected_values: list[ImageDetectedValue] = []
    if current_price is not None:
        detected_values.append(
            ImageDetectedValue(
                field_name="current_price",
                value=current_price,
                confidence=_VISION_CONFIDENCE,
                source_kind="vision",
                raw_text=str(current_price),
            )
        )
    for observed_level in _dedupe_price_levels(observed_price_levels or []):
        detected_values.append(
            ImageDetectedValue(
                field_name="observed_price_level",
                value=observed_level,
                confidence=_VISION_CONFIDENCE,
                source_kind="vision",
                raw_text=str(observed_level),
            )
        )

    for candidate in entry_candidates:
        if candidate.entry_price is not None:
            detected_values.append(
                ImageDetectedValue(
                    field_name="entry_price",
                    value=float(candidate.entry_price),
                    confidence=_VISION_CONFIDENCE,
                    source_kind="vision",
                    raw_text=str(candidate.entry_price),
                )
            )
        if candidate.sl is not None:
            detected_values.append(
                ImageDetectedValue(
                    field_name="sl",
                    value=float(candidate.sl),
                    confidence=_VISION_CONFIDENCE,
                    source_kind="vision",
                    raw_text=str(candidate.sl),
                )
            )
        for tp in candidate.tp_levels:
            detected_values.append(
                ImageDetectedValue(
                    field_name="tp_levels",
                    value=float(tp),
                    confidence=_VISION_CONFIDENCE,
                    source_kind="vision",
                    raw_text=str(tp),
                )
            )
    return detected_values


def _infer_side_from_price_shape(
    reference_price: float | None,
    tp_levels: list[float],
    sl: float | None,
) -> str | None:
    if reference_price is None or sl is None or not tp_levels:
        return None
    if all(level > reference_price for level in tp_levels) and sl < reference_price:
        return "LONG"
    if all(level < reference_price for level in tp_levels) and sl > reference_price:
        return "SHORT"
    return None


def _extract_observed_price_levels(payload: dict[str, Any]) -> list[float]:
    raw_levels = (
        payload.get("observed_price_levels")
        or payload.get("visible_price_levels")
        or payload.get("price_levels")
        or payload.get("chart_price_levels")
        or payload.get("visible_levels")
        or payload.get("box_levels")
        or []
    )
    if not isinstance(raw_levels, list):
        raw_levels = [raw_levels]
    return _dedupe_price_levels(
        [
            value
            for value in (_safe_float(item) for item in raw_levels)
            if value is not None and value > 0
        ]
    )


def _normalize_vision_symbol(value: Any) -> str | None:
    return normalize_symbol_token(value, min_length=3)


def _normalize_vision_timeframe(value: Any) -> str | None:
    if not value:
        return None
    normalized = str(value).strip().lower()
    if re.fullmatch(r"\d{1,3}[mhdw]", normalized):
        return normalized
    return None
