from __future__ import annotations

import re
from typing import Any

from forwarder.draft_models import DraftEntrySignal
from forwarder.draft_models import ParseContext
from forwarder.parse_rules import recognize_order_type

_STOP_LABEL_RE = re.compile(r"^\s*(?P<label>SL|STOP\s*LOSS|止损)\s*[:：-]?\s*(?P<body>.+?)\s*$", re.IGNORECASE)
_CONDITIONAL_STOP_KEYWORDS = (
    "close",
    "closed",
    "hour",
    "hours",
    "above",
    "below",
    "over",
    "under",
    "收盘",
    "小时",
    "以上",
    "以下",
    "上方",
    "下方",
    "站上",
    "跌破",
)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_TIMEFRAME_SUFFIX_RE = re.compile(
    r"^\s*(?:m|h|d|w)\b|^\s*(?:min|mins|minute|minutes|hour|hours|hr|hrs|day|days|week|weeks)\b|"
    r"^\s*(?:\u5206|\u5206\u949f|\u5c0f\u65f6|\u65e5|\u5929|\u5468)"
)
_TRADE_RESULT_OR_MANAGEMENT_RE = re.compile(
    r"(?:"
    r"\btp\d*\b\s*(?:hit|hits|reached|reach|smashed|smash(?:ed)?)\b|"
    r"\btake\s+profit(?:\s*\d+)?\s*(?:hit|hits|reached|reach|smashed|smash(?:ed)?)\b|"
    r"\btarget\s*\d*\s*(?:hit|hits|reached|reach|smashed|smash(?:ed)?)\b|"
    r"\bstop(?:\s+loss)?\s*(?:hit|hits|triggered|taken)\b|"
    r"\bplaced?\s+stops?\b|"
    r"\bstops?\s+(?:here|there)\b|"
    r"\bsl\s*(?:hit|hits|triggered)\b|"
    r"\btrade\s+closed\b|"
    r"\bclosed\s*:?\s*\d{1,3}%\b|"
    r"\bclose(?:d)?\s+(?:all|half|partial(?:ly)?)\b|"
    r"\bstopp?ed\s+out\b|"
    r"\bmove\s+sl\b|"
    r"\bupdate\s+tp\b|"
    r"\bupdate\s+sl\b|"
    r"\bcancel\s+order\b|"
    r"\bbreakeven\b|"
    r"\bsl\s*(?:to|->|=>)\s*be\b|"
    r"\bclosing\s+book\b|"
    r"(?:\u6b62\u76c8|tp)\s*(?:\u5230\u8fbe|\u51fb\u4e2d|\u5df2\u6b62\u76c8)|"
    r"\u4ea4\u6613\u5df2\u5173\u95ed"
    r")",
    re.IGNORECASE,
)
_EXPLICIT_NEW_ENTRY_CUE_RE = re.compile(
    r"(?:"
    r"\bnew\s+entry\b|"
    r"\bre-?entry\b|"
    r"\b(?:enter|entry)\s+(?:now|here|again)\b|"
    r"\b(?:open|reopen)\s+(?:long|short)\b"
    r")",
    re.IGNORECASE,
)


def extract_stop_price_candidate(text: str) -> str | None:
    price_candidates: list[str] = []
    for match in _NUMBER_RE.finditer(text):
        suffix = text[match.end():match.end() + 8]
        if _TIMEFRAME_SUFFIX_RE.match(suffix):
            continue
        price_candidates.append(match.group(0))
    if not price_candidates:
        return None
    return price_candidates[-1]


def normalize_conditional_stop_loss_text(text: str) -> str:
    normalized_lines: list[str] = []
    for line in text.splitlines():
        match = _STOP_LABEL_RE.match(line)
        if not match:
            normalized_lines.append(line)
            continue

        body = match.group("body").strip()
        lowered_body = body.lower()
        if not any(keyword in lowered_body for keyword in _CONDITIONAL_STOP_KEYWORDS):
            normalized_lines.append(line)
            continue

        stop_price = extract_stop_price_candidate(body)
        if stop_price is None:
            normalized_lines.append(line)
            continue

        normalized_lines.append(f"{match.group('label')}: {stop_price}")

    return "\n".join(normalized_lines)


def should_skip_image_entry_fallback(text: str) -> bool:
    normalized = (text or "").strip()
    if not normalized:
        return False
    if _EXPLICIT_NEW_ENTRY_CUE_RE.search(normalized):
        return False
    return bool(_TRADE_RESULT_OR_MANAGEMENT_RE.search(normalized))


def resolve_candidate_order_type(candidate: DraftEntrySignal | None) -> str | None:
    if candidate is None:
        return None
    normalized = recognize_order_type(candidate.order_type)
    if normalized is not None:
        return normalized
    if candidate.entry_price is not None:
        return "LIMIT"
    return None


def canonicalize_candidate(candidate: DraftEntrySignal | None) -> DraftEntrySignal | None:
    if candidate is None:
        return None
    canonical = candidate.model_copy(deep=True)
    canonical.order_type = resolve_candidate_order_type(canonical)
    if not canonical.entry_prices and canonical.entry_price is not None:
        canonical.entry_prices = [float(canonical.entry_price)]
    return canonical


def candidate_has_execution_clues(candidate: DraftEntrySignal | None) -> bool:
    if candidate is None:
        return False
    return bool(
        candidate.entry_price is not None
        or candidate.entry_prices
        or candidate.sl is not None
        or candidate.tp_levels
        or candidate.leverage is not None
    )


def candidate_missing_fields(candidate: DraftEntrySignal | None) -> list[str]:
    canonical = canonicalize_candidate(candidate)
    if canonical is None:
        return []

    missing: list[str] = []
    if not canonical.symbol:
        missing.append("symbol")
    if not canonical.side:
        missing.append("side")
    if not canonical.order_type:
        missing.append("order_type")
    if not canonical.tp_levels:
        missing.append("tp_levels")
    if canonical.sl is None:
        missing.append("sl")
    if canonical.order_type == "LIMIT" and canonical.entry_price is None:
        missing.append("entry_price")
    return missing


def candidate_execution_missing_fields(candidate: DraftEntrySignal | None) -> list[str]:
    return [field for field in candidate_missing_fields(candidate) if field != "tp_levels"]


def candidate_optional_rr_fields(candidate: DraftEntrySignal | None) -> list[str]:
    canonical = canonicalize_candidate(candidate)
    if canonical is None or canonical.tp_levels:
        return []
    return ["tp_levels"]


def candidate_vision_missing_fields(candidate: DraftEntrySignal | None) -> list[str]:
    return [
        field
        for field in candidate_missing_fields(candidate)
        if field in {"symbol", "side", "entry_price", "tp_levels", "sl"}
    ]


def candidate_priority_vision_fields(candidate: DraftEntrySignal | None) -> list[str]:
    return [
        field
        for field in candidate_execution_missing_fields(candidate)
        if field in {"symbol", "side", "entry_price", "sl"}
    ]


def candidate_is_complete(candidate: DraftEntrySignal | None) -> bool:
    return not candidate_missing_fields(candidate)


def candidate_is_rr_ready(candidate: DraftEntrySignal | None) -> bool:
    canonical = canonicalize_candidate(candidate)
    if canonical is None:
        return False
    if candidate_execution_missing_fields(canonical):
        return False
    return canonical.order_type in {"MARKET", "LIMIT"}


def candidate_can_attempt_vision(candidate: DraftEntrySignal | None) -> bool:
    if candidate is None:
        return False
    if candidate_is_complete(candidate):
        return False
    if candidate_is_rr_ready(candidate):
        return False
    if candidate.symbol:
        return True
    return bool(
        candidate.side
        and resolve_candidate_order_type(candidate) == "LIMIT"
        and candidate_has_execution_clues(candidate)
    )


def should_attempt_vision_completion(
    *,
    draft_signal: DraftEntrySignal | None,
    parse_context: ParseContext,
    status: str,
    message_text: str,
    settings: Any,
) -> bool:
    has_text_context = bool((message_text or "").strip() or draft_signal is not None)
    rr_ready_without_vision = bool(
        draft_signal is not None
        and candidate_is_rr_ready(draft_signal)
        and not candidate_is_complete(draft_signal)
    )
    return bool(
        parse_context.attachments
        and has_text_context
        and not parse_context.disable_vision
        and settings.is_vision_enabled_for_trader(parse_context.trader_id)
        and status not in {"disabled", "error", "position_update"}
        and not should_skip_image_entry_fallback(message_text)
        and (
            draft_signal is None
            or candidate_can_attempt_vision(draft_signal)
            or (
                status in {"entry_candidate", "skip", "low_confidence"}
                and not rr_ready_without_vision
            )
        )
    )


def resolution_error_status(error_detail: str) -> str:
    return "skip" if error_detail.startswith(("ocr_conflict", "ambiguous")) else "incomplete_entry"


def normalize_unfinalized_status(status: str) -> str:
    if status in {"low_confidence", "skip", "error", "disabled"}:
        return status
    return "incomplete_entry"
