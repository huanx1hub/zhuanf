from __future__ import annotations

import re
from typing import Literal

_SYMBOL_PATTERN = re.compile(r"[^\w]", re.IGNORECASE)
_FOREX_QUOTE_CURRENCIES = {"USD", "EUR", "GBP", "JPY", "AUD", "CHF", "CAD", "NZD"}
_SIDE_VARIANTS = {
    "long": "LONG",
    "short": "SHORT",
    "l": "LONG",
    "s": "SHORT",
    "buy": "LONG",
    "sell": "SHORT",
    "up": "LONG",
    "down": "SHORT",
    "bullish": "LONG",
    "bearish": "SHORT",
    "做多": "LONG",
    "买入": "LONG",
    "做空": "SHORT",
}


def normalize_symbol(symbol: str | None) -> str | None:
    if not symbol:
        return None

    normalized = _SYMBOL_PATTERN.sub("", symbol.strip().upper())
    if not normalized:
        return None
    if normalized.endswith("USDT"):
        return normalized
    for quote in _FOREX_QUOTE_CURRENCIES:
        if normalized.endswith(quote) and len(normalized) > len(quote):
            return normalized
    return f"{normalized}USDT"


def normalize_side(side: str | None) -> Literal["LONG", "SHORT"] | None:
    if not side:
        return None

    normalized = str(side).strip().lower()
    result = _SIDE_VARIANTS.get(normalized)
    if result is not None:
        return result
    if normalized.startswith("l"):
        return "LONG"
    if normalized.startswith("s"):
        return "SHORT"
    return None
