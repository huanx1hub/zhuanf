from __future__ import annotations

import re
from typing import Any

from forwarder.normalizers import normalize_side as normalize_side_util
from forwarder.normalizers import normalize_symbol as normalize_symbol_util

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_ORDER_TYPE_MARKET_VARIANTS = {"MARKET", "CMP", "\u5e02\u4ef7"}
_ORDER_TYPE_LIMIT_VARIANTS = {"LIMIT", "\u9650\u4ef7"}


def normalize_symbol_token(value: Any, *, min_length: int = 1) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9]", "", str(value).upper())
    if len(cleaned) < max(int(min_length or 0), 0):
        return None
    return normalize_symbol_util(cleaned)


def normalize_side_token(value: Any) -> str | None:
    if value is None:
        return None
    return normalize_side_util(value)


def recognize_order_type(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().upper()
    if normalized in _ORDER_TYPE_MARKET_VARIANTS:
        return "MARKET"
    if normalized in _ORDER_TYPE_LIMIT_VARIANTS:
        return "LIMIT"
    return None


def coerce_float_list(value: Any) -> list[float]:
    if value is None or value == "":
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, list):
        results: list[float] = []
        for item in value:
            results.extend(coerce_float_list(item))
        return results
    try:
        return [float(value)]
    except (TypeError, ValueError):
        return []


def coerce_first_float(value: Any) -> float | None:
    numbers = coerce_float_list(value)
    if not numbers:
        return None
    return numbers[0]


def extract_first_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        for item in value:
            number = extract_first_number(item)
            if number is not None:
                return number
        return None
    matches = _NUMBER_RE.findall(str(value))
    if not matches:
        return None
    return float(matches[0])


def extract_number_list(value: Any) -> list[float]:
    if value is None or value == "":
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, list):
        results: list[float] = []
        for item in value:
            results.extend(extract_number_list(item))
        return results
    matches = _NUMBER_RE.findall(str(value))
    return [float(match) for match in matches]


def normalize_entry_bounds(
    *,
    entry_prices: Any,
    entry_price: Any,
) -> tuple[float | None, list[float]]:
    resolved_entry_prices = extract_number_list(entry_prices)
    if resolved_entry_prices:
        return resolved_entry_prices[0], resolved_entry_prices

    resolved_entry_price = extract_first_number(entry_price)
    if resolved_entry_price is None:
        return None, []
    return resolved_entry_price, [resolved_entry_price]


def normalize_take_profit_levels(
    *,
    tp_levels: Any,
    tp: Any,
) -> tuple[float | None, list[float]]:
    resolved_tp_levels = extract_number_list(tp_levels)
    resolved_tp = extract_first_number(tp)
    if not resolved_tp_levels and resolved_tp is not None:
        resolved_tp_levels = [resolved_tp]
    return resolved_tp, resolved_tp_levels


def positive_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def dedupe_price_levels(values: list[float]) -> list[float]:
    return sorted({float(value) for value in values if value > 0})


def price_level_tolerance(reference: float | None) -> float:
    if reference is None:
        return 1e-6
    return max(abs(float(reference)) * 0.00025, 1e-6)


def price_levels_close(left: float, right: float) -> bool:
    return abs(float(left) - float(right)) <= max(
        price_level_tolerance(left),
        price_level_tolerance(right),
    )


def filter_take_profit_levels(
    values: list[float],
    entry_price: float | None,
    side: str | None,
) -> list[float]:
    normalized_side = str(side or "").upper()
    cleaned = sorted(
        {float(value) for value in values if value > 0},
        reverse=normalized_side == "SHORT",
    )
    if entry_price is None:
        return cleaned
    if normalized_side == "LONG":
        return [value for value in cleaned if value > entry_price]
    if normalized_side == "SHORT":
        return [value for value in cleaned if value < entry_price]
    return cleaned


def build_candidate_dedupe_key(candidate: Any) -> tuple[Any, ...]:
    entry_price = getattr(candidate, "entry_price", None)
    stop_loss = getattr(candidate, "sl", None)
    take_profit_levels = getattr(candidate, "tp_levels", []) or []
    return (
        getattr(candidate, "symbol", None),
        getattr(candidate, "side", None),
        getattr(candidate, "order_type", None),
        round(float(entry_price), 8) if entry_price is not None else None,
        round(float(stop_loss), 8) if stop_loss is not None else None,
        tuple(round(float(level), 8) for level in take_profit_levels),
    )


def dedupe_candidates(candidates: list[Any]) -> list[Any]:
    deduped: list[Any] = []
    seen: set[tuple[Any, ...]] = set()
    for candidate in candidates:
        key = build_candidate_dedupe_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped
