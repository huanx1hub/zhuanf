from __future__ import annotations

from typing import Any

from forwarder.config import get_settings
from forwarder.draft_models import DraftEntrySignal
from forwarder.draft_models import ImagePipelineResult
from forwarder.draft_models import ParserResult
from forwarder.orchestration_policy import canonicalize_candidate
from forwarder.orchestration_policy import candidate_missing_fields
from forwarder.orchestration_policy import normalize_unfinalized_status
from forwarder.orchestration_policy import resolve_candidate_order_type
from forwarder.orchestration_policy import resolution_error_status
from forwarder.parse_rules import dedupe_candidates as _dedupe_draft_candidates
from forwarder.parse_rules import filter_take_profit_levels as _filter_take_profit_levels


def finalize_draft_signal(draft_signal: DraftEntrySignal | None) -> dict[str, Any] | None:
    if draft_signal is None:
        return None

    canonical_candidate = canonicalize_candidate(draft_signal)
    if canonical_candidate is None:
        return None
    if not _can_accept_candidate(canonical_candidate):
        return None

    payload = _build_signal_payload(canonical_candidate)
    if payload is None:
        return None
    return payload

def finalize_parser_result(
    *,
    ai_result: dict[str, Any],
    text_draft: DraftEntrySignal | None,
    image_result: ImagePipelineResult | None,
    text: str,
    should_attempt_vision: bool,
) -> ParserResult:
    if ai_result.get("position_update") is not None:
        return ParserResult(
            status=str(ai_result.get("status") or "position_update"),
            signal=None,
            signals=[],
            position_update=ai_result.get("position_update"),
            draft_signal=None,
            error_detail=ai_result.get("error_detail"),
            parser_confidence=ai_result.get("parser_confidence"),
            parser_name=ai_result.get("parser_name"),
            missing_fields=[],
            ocr_required=False,
            ocr_used=False,
            ocr_error=None,
            ocr_fields_filled=[],
        )

    vision_error = image_result.error_detail if image_result is not None else None
    resolved_candidates, resolution_error, vision_fields_filled, draft_signal = _resolve_entry_candidates(
        text_draft=text_draft,
        image_result=image_result,
        text=text,
    )
    vision_used = bool(
        vision_fields_filled
        or (image_result and image_result.entry_candidates and text_draft is None)
    )

    finalized_signals, validation_error = _finalize_entry_candidates(resolved_candidates)
    if validation_error is not None:
        return ParserResult(
            status="skip",
            signal=None,
            signals=[],
            position_update=None,
            draft_signal=draft_signal,
            error_detail=validation_error,
            parser_confidence=_resolve_parser_confidence(finalized_signals, resolved_candidates, ai_result),
            parser_name=_resolve_result_parser_name(finalized_signals, resolved_candidates, ai_result),
            missing_fields=[],
            ocr_required=False,
            ocr_used=vision_used,
            ocr_error=validation_error,
            ocr_fields_filled=vision_fields_filled,
        )

    if finalized_signals:
        return ParserResult(
            status="accepted",
            signal=finalized_signals[0],
            signals=finalized_signals,
            position_update=None,
            draft_signal=draft_signal,
            error_detail=None,
            parser_confidence=_resolve_parser_confidence(finalized_signals, resolved_candidates, ai_result),
            parser_name=_resolve_result_parser_name(finalized_signals, resolved_candidates, ai_result),
            missing_fields=[],
            ocr_required=False,
            ocr_used=vision_used,
            ocr_error=vision_error,
            ocr_fields_filled=vision_fields_filled,
        )

    if resolution_error is not None:
        status = resolution_error_status(resolution_error)
        missing_fields = candidate_missing_fields(draft_signal) if draft_signal is not None else list(
            ai_result.get("missing_fields") or []
        )
        return ParserResult(
            status=status,
            signal=None,
            signals=[],
            position_update=None,
            draft_signal=draft_signal,
            error_detail=resolution_error,
            parser_confidence=ai_result.get("parser_confidence"),
            parser_name=ai_result.get("parser_name"),
            missing_fields=missing_fields,
            ocr_required=False,
            ocr_used=vision_used,
            ocr_error=resolution_error if status == "skip" else vision_error,
            ocr_fields_filled=vision_fields_filled,
        )

    if draft_signal is not None:
        missing_fields = candidate_missing_fields(draft_signal)
        status = normalize_unfinalized_status(str(ai_result.get("status") or "incomplete_entry"))
        return ParserResult(
            status=status,
            signal=None,
            signals=[],
            position_update=None,
            draft_signal=draft_signal,
            error_detail=vision_error or (f"missing_fields:{','.join(missing_fields)}" if missing_fields else ai_result.get("error_detail")),
            parser_confidence=ai_result.get("parser_confidence"),
            parser_name=ai_result.get("parser_name"),
            missing_fields=missing_fields,
            ocr_required=should_attempt_vision and not vision_used,
            ocr_used=vision_used,
            ocr_error=vision_error,
            ocr_fields_filled=vision_fields_filled,
        )

    return ParserResult(
        status=str(ai_result.get("status") or "skip"),
        signal=None,
        signals=[],
        position_update=None,
        draft_signal=None,
        error_detail=vision_error or ai_result.get("error_detail"),
        parser_confidence=ai_result.get("parser_confidence"),
        parser_name=ai_result.get("parser_name"),
        missing_fields=list(ai_result.get("missing_fields") or []),
        ocr_required=should_attempt_vision and not vision_used,
        ocr_used=vision_used,
        ocr_error=vision_error,
        ocr_fields_filled=vision_fields_filled,
    )


def _resolve_entry_candidates(
    *,
    text_draft: DraftEntrySignal | None,
    image_result: ImagePipelineResult | None,
    text: str,
) -> tuple[list[DraftEntrySignal], str | None, list[str], DraftEntrySignal | None]:
    if (
        image_result is not None
        and text_draft is not None
        and image_result.symbol
        and text_draft.symbol
        and image_result.symbol != text_draft.symbol
    ):
        return [], f"ocr_conflict:symbol_mismatch:{image_result.symbol}", [], text_draft

    if image_result is not None and text_draft is not None and not image_result.entry_candidates and image_result.detected_values:
        merged_draft, filled_fields = _merge_draft_with_vision(
            text_draft,
            image_result,
            text=text,
        )
        if filled_fields:
            return [merged_draft], None, filled_fields, merged_draft
        return [text_draft], None, [], text_draft

    image_candidates = _dedupe_draft_candidates(list(image_result.entry_candidates if image_result else []))
    if text_draft is None:
        if image_candidates:
            return image_candidates, None, _collect_image_fields_from_candidates(image_candidates), image_candidates[0]
        return [], None, [], None

    if not image_candidates:
        return [text_draft], None, [], text_draft

    merged_candidates: list[DraftEntrySignal] = []
    used_fields: list[str] = []
    saw_conflict = False
    for image_candidate in image_candidates:
        if _candidate_conflicts_with_locked_text(text_draft, image_candidate):
            saw_conflict = True
            continue
        merged_candidate, candidate_fields = _merge_text_hint_with_image_candidate(text_draft, image_candidate)
        merged_candidates.append(merged_candidate)
        used_fields.extend(candidate_fields)

    merged_candidates = _dedupe_draft_candidates(merged_candidates)
    if merged_candidates:
        return merged_candidates, None, _dedupe_field_names(used_fields), merged_candidates[0]
    if saw_conflict:
        return [], "ocr_conflict:no_matching_image_candidate", [], text_draft
    return [text_draft], None, [], text_draft


def _field_is_locked(draft_signal: DraftEntrySignal, field_name: str) -> bool:
    return (draft_signal.field_sources.get(field_name) or "").lower() == "text"


def _candidate_conflicts_with_locked_text(
    text_draft: DraftEntrySignal,
    image_candidate: DraftEntrySignal,
) -> bool:
    if _field_is_locked(text_draft, "symbol") and text_draft.symbol and image_candidate.symbol and text_draft.symbol != image_candidate.symbol:
        return True
    if _field_is_locked(text_draft, "side") and text_draft.side and image_candidate.side and text_draft.side != image_candidate.side:
        return True
    if _field_is_locked(text_draft, "order_type") and text_draft.order_type and image_candidate.order_type and text_draft.order_type != image_candidate.order_type:
        return True
    if (
        _field_is_locked(text_draft, "entry_price")
        and text_draft.entry_price is not None
        and image_candidate.entry_price is not None
        and not _numbers_close(text_draft.entry_price, image_candidate.entry_price)
    ):
        return True
    if (
        _field_is_locked(text_draft, "sl")
        and text_draft.sl is not None
        and image_candidate.sl is not None
        and not _numbers_close(text_draft.sl, image_candidate.sl)
    ):
        return True
    return False


def _numbers_close(left: float, right: float, *, tolerance: float = 1e-6) -> bool:
    return abs(float(left) - float(right)) <= tolerance


def _merge_text_hint_with_image_candidate(
    text_draft: DraftEntrySignal,
    image_candidate: DraftEntrySignal,
) -> tuple[DraftEntrySignal, list[str]]:
    merged = text_draft.model_copy(deep=True)
    filled_fields: list[str] = []

    _merge_scalar_field(merged, image_candidate, "symbol", filled_fields)
    _merge_scalar_field(merged, image_candidate, "side", filled_fields)
    _merge_order_type_field(merged, image_candidate, filled_fields)
    _merge_entry_field(merged, image_candidate, filled_fields)
    _merge_scalar_field(merged, image_candidate, "sl", filled_fields)
    _merge_tp_levels_field(merged, image_candidate, filled_fields)
    _merge_scalar_field(merged, image_candidate, "leverage", filled_fields)

    return merged, filled_fields


def _merge_scalar_field(
    merged: DraftEntrySignal,
    image_candidate: DraftEntrySignal,
    field_name: str,
    filled_fields: list[str],
) -> None:
    if _field_is_locked(merged, field_name):
        return

    current_value = getattr(merged, field_name)
    incoming_value = getattr(image_candidate, field_name)
    if incoming_value in {None, ""}:
        return
    if current_value not in {None, ""} and field_name != "leverage":
        return

    setattr(merged, field_name, incoming_value)
    merged.field_sources[field_name] = "vision"
    filled_fields.append(field_name)


def _merge_order_type_field(
    merged: DraftEntrySignal,
    image_candidate: DraftEntrySignal,
    filled_fields: list[str],
) -> None:
    if _field_is_locked(merged, "order_type"):
        return
    if not image_candidate.order_type:
        return
    current_order_type = merged.order_type
    if current_order_type == image_candidate.order_type and merged.field_sources.get("order_type") == "vision":
        return
    if current_order_type != image_candidate.order_type or "order_type" not in merged.field_sources:
        merged.order_type = image_candidate.order_type
        merged.field_sources["order_type"] = "vision"
        filled_fields.append("order_type")


def _merge_entry_field(
    merged: DraftEntrySignal,
    image_candidate: DraftEntrySignal,
    filled_fields: list[str],
) -> None:
    if _field_is_locked(merged, "entry_price"):
        return
    if image_candidate.entry_price is None:
        return
    if merged.entry_price is not None:
        return

    merged.entry_price = float(image_candidate.entry_price)
    merged.entry_prices = [float(image_candidate.entry_price)]
    merged.field_sources["entry_price"] = "vision"
    filled_fields.append("entry_price")


def _merge_tp_levels_field(
    merged: DraftEntrySignal,
    image_candidate: DraftEntrySignal,
    filled_fields: list[str],
) -> None:
    if _field_is_locked(merged, "tp_levels"):
        return
    if merged.tp_levels or not image_candidate.tp_levels:
        return
    merged.tp_levels = [float(level) for level in image_candidate.tp_levels]
    merged.tp = merged.tp_levels[-1]
    merged.field_sources["tp_levels"] = "vision"
    filled_fields.append("tp_levels")


def _collect_image_fields_from_candidates(candidates: list[DraftEntrySignal]) -> list[str]:
    fields: list[str] = []
    for candidate in candidates:
        for field_name, source in candidate.field_sources.items():
            if (source or "").lower() == "vision":
                fields.append(field_name)
    return _dedupe_field_names(fields)


def _dedupe_field_names(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def _can_accept_candidate(candidate: DraftEntrySignal) -> bool:
    blocking_missing = [field for field in candidate_missing_fields(candidate) if field != "tp_levels"]
    return not blocking_missing


def _build_signal_payload(candidate: DraftEntrySignal) -> dict[str, Any] | None:
    if not _can_accept_candidate(candidate):
        return None

    payload: dict[str, Any] = {
        "symbol": candidate.symbol,
        "side": candidate.side,
        "order_type": candidate.order_type,
        "entry_price": candidate.entry_price,
        "entry_prices": [float(value) for value in candidate.entry_prices],
        "tp_plan_mode": "rr",
        "tp": None,
        "tp_levels": [],
        "raw_signal_tp_levels": [float(value) for value in candidate.tp_levels],
        "sl": candidate.sl,
        "parser_name": candidate.parser_name,
        "parser_confidence": candidate.parser_confidence if candidate.parser_confidence is not None else 0.0,
    }
    if candidate.leverage is not None:
        payload["leverage"] = int(candidate.leverage)
    return payload


def _finalize_entry_candidates(
    candidates: list[DraftEntrySignal],
) -> tuple[list[dict[str, Any]], str | None]:
    finalized_signals: list[dict[str, Any]] = []
    total_candidates = len(candidates)
    for index, candidate in enumerate(candidates, start=1):
        canonical_candidate = canonicalize_candidate(candidate)
        if canonical_candidate is None:
            return [], None
        signal = _build_signal_payload(canonical_candidate)
        if signal is None:
            return [], None
        parser_name = _resolve_candidate_parser_name(canonical_candidate)
        signal["parser_name"] = parser_name
        validation_error = _validate_finalized_entry(
            signal,
            reference_entry_price=canonical_candidate.entry_price,
        )
        if validation_error is not None:
            return [], validation_error
        if total_candidates > 1:
            signal["message_signal_index"] = index
            signal["message_signal_count"] = total_candidates
        finalized_signals.append(signal)
    return finalized_signals, None


def _resolve_candidate_parser_name(candidate: DraftEntrySignal) -> str:
    base_name = candidate.parser_name or "ai"
    if any((source or "").lower() == "vision" for source in candidate.field_sources.values()):
        if base_name == "vision" or base_name.endswith("+vision"):
            return base_name
        return f"{base_name}+vision"
    return base_name


def _resolve_parser_confidence(
    finalized_signals: list[dict[str, Any]],
    candidates: list[DraftEntrySignal],
    ai_result: dict[str, Any],
) -> float | None:
    if finalized_signals:
        confidence = finalized_signals[0].get("parser_confidence")
        return float(confidence) if confidence is not None else None
    if candidates and candidates[0].parser_confidence is not None:
        return float(candidates[0].parser_confidence)
    raw_confidence = ai_result.get("parser_confidence")
    return float(raw_confidence) if raw_confidence is not None else None


def _resolve_result_parser_name(
    finalized_signals: list[dict[str, Any]],
    candidates: list[DraftEntrySignal],
    ai_result: dict[str, Any],
) -> str | None:
    if finalized_signals:
        return str(finalized_signals[0].get("parser_name") or "")
    if candidates:
        canonical_candidate = canonicalize_candidate(candidates[0])
        if canonical_candidate is not None:
            return _resolve_candidate_parser_name(canonical_candidate)
    parser_name = ai_result.get("parser_name")
    return str(parser_name) if parser_name is not None else None


def _merge_draft_with_vision(
    draft_signal: DraftEntrySignal,
    image_result: ImagePipelineResult,
    *,
    text: str,
) -> tuple[DraftEntrySignal, list[str]]:
    settings = get_settings()
    merged = draft_signal.model_copy(deep=True)
    filled_fields: list[str] = []
    min_confidence = _resolve_vision_min_confidence(settings=settings, image_result=image_result)
    sl_min_confidence = _resolve_vision_field_min_confidence(
        settings=settings,
        image_result=image_result,
        field_name="sl",
    )
    validation_entry_price = _resolve_validation_entry_price(merged, image_result=image_result, text=text)

    current_price = _pick_detected_field_value(image_result, "current_price", min_confidence)
    can_fill_entry = _can_fill_entry_from_vision(merged, image_result=image_result, text=text)
    projected_entry_price = current_price if current_price is not None and can_fill_entry else None

    if merged.sl is None:
        stop_loss = _pick_detected_field_value(image_result, "sl", sl_min_confidence)
        stop_loss_reference = validation_entry_price if validation_entry_price is not None else projected_entry_price
        if stop_loss is not None and _is_valid_stop_loss(stop_loss, stop_loss_reference, merged.side):
            merged.sl = stop_loss
            merged.field_sources["sl"] = "vision"
            merged.confidence_map["sl"] = (
                _pick_detected_field_confidence(image_result, "sl", sl_min_confidence) or 0.0
            )
            filled_fields.append("sl")

    if projected_entry_price is not None:
        merged.entry_price = projected_entry_price
        merged.entry_prices = [projected_entry_price]
        merged.field_sources["entry_price"] = "vision"
        merged.confidence_map["entry_price"] = (
            _pick_detected_field_confidence(image_result, "current_price", min_confidence) or 0.0
        )
        filled_fields.append("entry_price")
        validation_entry_price = projected_entry_price

    if not merged.tp_levels:
        tp_levels = _pick_detected_field_values(image_result, "tp_levels", min_confidence)
        tp_levels = _filter_take_profit_levels(tp_levels, validation_entry_price, merged.side)
        if tp_levels:
            merged.tp_levels = sorted(tp_levels, reverse=merged.side == "SHORT")
            merged.tp = merged.tp_levels[-1]
            merged.field_sources["tp_levels"] = "vision"
            tp_confidence = _pick_detected_field_confidence(image_result, "tp_levels", min_confidence)
            if tp_confidence is not None:
                merged.confidence_map["tp_levels"] = tp_confidence
            filled_fields.append("tp_levels")

    return merged, filled_fields


def _pick_detected_field_value(
    image_result: ImagePipelineResult,
    field_name: str,
    min_confidence: float,
) -> float | None:
    candidates = [item for item in image_result.detected_values if item.field_name == field_name and item.confidence >= min_confidence]
    if not candidates:
        return None
    candidates.sort(key=lambda item: item.confidence, reverse=True)
    return candidates[0].value


def _pick_detected_field_values(
    image_result: ImagePipelineResult,
    field_name: str,
    min_confidence: float,
) -> list[float]:
    candidates = [
        item.value
        for item in image_result.detected_values
        if item.field_name == field_name and item.confidence >= min_confidence
    ]
    return sorted({float(value) for value in candidates if value > 0})


def _pick_detected_field_confidence(
    image_result: ImagePipelineResult,
    field_name: str,
    min_confidence: float,
) -> float | None:
    candidates = [item for item in image_result.detected_values if item.field_name == field_name and item.confidence >= min_confidence]
    if not candidates:
        return None
    candidates.sort(key=lambda item: item.confidence, reverse=True)
    return candidates[0].confidence


def _resolve_validation_entry_price(
    draft_signal: DraftEntrySignal,
    *,
    image_result: ImagePipelineResult,
    text: str,
) -> float | None:
    if draft_signal.entry_price is not None:
        return float(draft_signal.entry_price)
    if _can_fill_entry_from_vision(draft_signal, image_result=image_result, text=text) and image_result.current_price is not None:
        return float(image_result.current_price)
    return None


def _resolve_vision_min_confidence(
    *,
    settings: Any,
    image_result: ImagePipelineResult,
) -> float:
    return _resolve_vision_field_min_confidence(
        settings=settings,
        image_result=image_result,
        field_name=None,
    )


def _resolve_vision_field_min_confidence(
    *,
    settings: Any,
    image_result: ImagePipelineResult,
    field_name: str | None,
) -> float:
    detected_values = image_result.detected_values
    if field_name is not None:
        detected_values = [item for item in detected_values if item.field_name == field_name]

    if any((item.source_kind or "").lower() == "vision" for item in detected_values):
        return 0.0

    threshold_name = "vision_min_confidence"
    if field_name == "sl":
        threshold_name = "vision_sl_min_confidence"

    configured_threshold = getattr(settings, threshold_name, None)
    if configured_threshold is None:
        configured_threshold = getattr(settings, "vision_min_confidence", 0.0)
    return max(float(configured_threshold or 0.0), 0.0)


def _can_fill_entry_from_vision(
    draft_signal: DraftEntrySignal,
    *,
    image_result: ImagePipelineResult,
    text: str,
) -> bool:
    del text
    if draft_signal.entry_price is not None or image_result.current_price is None:
        return False
    return resolve_candidate_order_type(draft_signal) == "LIMIT"


def _is_valid_stop_loss(value: float, entry_price: float | None, side: str | None) -> bool:
    if entry_price is None:
        return True
    if str(side or "").upper() == "LONG":
        return value < entry_price
    if str(side or "").upper() == "SHORT":
        return value > entry_price
    return True


def _validate_finalized_entry(signal: dict[str, Any], *, reference_entry_price: float | None = None) -> str | None:
    side = str(signal.get("side") or "").upper()
    entry_price = signal.get("entry_price")
    tp_levels = [float(value) for value in signal.get("raw_signal_tp_levels") or signal.get("tp_levels") or []]
    sl = signal.get("sl")

    if sl is None:
        return None
    if entry_price is None:
        entry_price = reference_entry_price
    if entry_price is None:
        return None

    try:
        entry_value = float(entry_price)
        sl_value = float(sl)
    except (TypeError, ValueError):
        return "ocr_invalid_numeric_fields"

    max_deviation = 0.5

    if side == "LONG":
        if sl_value >= entry_value:
            return "ocr_conflict:expected entry > sl"
        if tp_levels and any(level <= entry_value for level in tp_levels):
            return "ocr_conflict:expected tp > entry > sl"
        if tp_levels and any(abs(level - entry_value) / entry_value > max_deviation for level in tp_levels):
            return "ocr_conflict:tp_deviation_too_large"
        if abs(sl_value - entry_value) / entry_value > max_deviation:
            return "ocr_conflict:sl_deviation_too_large"
        return None
    if side == "SHORT":
        if sl_value <= entry_value:
            return "ocr_conflict:expected entry < sl"
        if tp_levels and any(level >= entry_value for level in tp_levels):
            return "ocr_conflict:expected tp < entry < sl"
        if tp_levels and any(abs(entry_value - level) / entry_value > max_deviation for level in tp_levels):
            return "ocr_conflict:tp_deviation_too_large"
        if abs(sl_value - entry_value) / entry_value > max_deviation:
            return "ocr_conflict:sl_deviation_too_large"
        return None
    return None
