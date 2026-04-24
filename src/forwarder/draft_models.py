from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator

from forwarder.parse_rules import coerce_first_float as _single_number
from forwarder.parse_rules import coerce_float_list as _number_list
from forwarder.parse_rules import normalize_side_token as _normalize_side
from forwarder.parse_rules import normalize_symbol_token as _normalize_symbol
from forwarder.parse_rules import recognize_order_type as _normalize_order_type


def _rescale_abbreviated_price(price: float, reference: float) -> float:
    """Scale up abbreviated prices to match reference price magnitude.

    Traders often abbreviate: BTC entry=74200, TP written as "78" meaning 78000.
    Detects when price is >=100x smaller than reference and scales by the
    appropriate power of 10.

    Returns the original price unchanged when magnitudes are close enough.
    """
    if price <= 0 or reference <= 0:
        return price
    ref_mag = math.floor(math.log10(reference))
    price_mag = math.floor(math.log10(price))
    mag_diff = ref_mag - price_mag
    if mag_diff < 2:
        return price
    scale = 10 ** mag_diff
    return price * scale


class ImageCandidate(BaseModel):
    url: str = ""
    filename: str = ""
    content_type: str = ""
    size_bytes: int | None = None
    source: str = "attachment"


class ParseContext(BaseModel):
    text: str = ""
    trader_id: str = ""
    channel_id: str = ""
    message_id: str = ""
    attachments: list[ImageCandidate] = Field(default_factory=list)
    reply_text: str = ""
    referenced_message_id: str = ""
    disable_vision: bool = False


class DraftEntrySignal(BaseModel):
    action: str = "NEW_ENTRY"
    symbol: str | None = None
    side: str | None = None
    order_type: str | None = None
    entry_price: float | None = None
    entry_prices: list[float] = Field(default_factory=list)
    tp: float | None = None
    tp_levels: list[float] = Field(default_factory=list)
    sl: float | None = None
    leverage: int | None = None
    parser_name: str = "ai"
    parser_confidence: float | None = None
    reason: str = ""
    field_sources: dict[str, str] = Field(default_factory=dict)
    confidence_map: dict[str, float] = Field(default_factory=dict)

    @field_validator("symbol", mode="before")
    @classmethod
    def _validate_symbol(cls, value: Any) -> str | None:
        return _normalize_symbol(value)

    @field_validator("side", mode="before")
    @classmethod
    def _validate_side(cls, value: Any) -> str | None:
        return _normalize_side(value)

    @field_validator("order_type", mode="before")
    @classmethod
    def _validate_order_type(cls, value: Any) -> str | None:
        return _normalize_order_type(value)

    @field_validator("entry_price", "tp", "sl", mode="before")
    @classmethod
    def _validate_single_number(cls, value: Any) -> float | None:
        return _single_number(value)

    @field_validator("entry_prices", "tp_levels", mode="before")
    @classmethod
    def _validate_number_list(cls, value: Any) -> list[float]:
        return _number_list(value)

    @field_validator("leverage", mode="before")
    @classmethod
    def _validate_leverage(cls, value: Any) -> int | None:
        number = _single_number(value)
        if number is None:
            return None
        return int(number)

    @field_validator("parser_confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, value: Any) -> float | None:
        number = _single_number(value)
        if number is None:
            return None
        return float(number)

    @model_validator(mode="after")
    def _normalize_trade_fields(self) -> "DraftEntrySignal":
        if not self.entry_prices and self.entry_price is not None:
            self.entry_prices = [float(self.entry_price)]
        if self.entry_prices and self.entry_price is None:
            self.entry_price = float(self.entry_prices[0])

        if not self.tp_levels and self.tp is not None:
            self.tp_levels = [float(self.tp)]

        # --- Rescale abbreviated prices (e.g. BTC TP "78" → 78000) ---
        ref_price = self.entry_price or self.sl
        if ref_price and ref_price > 0:
            if self.tp_levels:
                self.tp_levels = [
                    _rescale_abbreviated_price(level, ref_price)
                    for level in self.tp_levels
                ]
            if self.sl is not None and self.entry_price is not None:
                self.sl = _rescale_abbreviated_price(self.sl, self.entry_price)

        if self.tp_levels:
            deduped: list[float] = []
            seen: set[float] = set()
            for level in self.tp_levels:
                level_value = float(level)
                if level_value <= 0 or level_value in seen:
                    continue
                deduped.append(level_value)
                seen.add(level_value)
            self.tp_levels = deduped

        if self.tp_levels:
            self.tp_levels = sorted(self.tp_levels, reverse=self.side == "SHORT")
            self.tp = self.tp_levels[-1]

        return self


class ImageDetectedValue(BaseModel):
    field_name: str
    value: float
    confidence: float
    source_kind: str
    raw_text: str = ""


class ImagePipelineResult(BaseModel):
    attachment_url: str = ""
    template_name: str = ""
    symbol: str | None = None
    timeframe: str | None = None
    current_price: float | None = None
    sl: float | None = None
    tp_levels: list[float] = Field(default_factory=list)
    observed_price_levels: list[float] = Field(default_factory=list)
    entry_candidates: list[DraftEntrySignal] = Field(default_factory=list)
    detected_values: list[ImageDetectedValue] = Field(default_factory=list)
    filled_fields: list[str] = Field(default_factory=list)
    error_detail: str | None = None

    def has_useful_fields(self) -> bool:
        return bool(
            self.entry_candidates
            or self.current_price is not None
            or self.sl is not None
            or self.tp_levels
            or self.observed_price_levels
        )


def filter_image_candidates(attachments: list[ImageCandidate], *, max_count: int) -> list[ImageCandidate]:
    supported: list[ImageCandidate] = []
    for attachment in attachments:
        content_type = (attachment.content_type or "").lower()
        filename = (attachment.filename or "").lower()
        if content_type.startswith("image/") or filename.endswith((".png", ".jpg", ".jpeg", ".webp")):
            supported.append(attachment)
        if len(supported) >= max_count:
            break
    return supported


class ParserResult(BaseModel):
    status: str
    signal: dict[str, Any] | None = None
    signals: list[dict[str, Any]] = Field(default_factory=list)
    position_update: dict[str, Any] | None = None
    draft_signal: DraftEntrySignal | None = None
    error_detail: str | None = None
    parser_confidence: float | None = None
    parser_name: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    ocr_required: bool = False
    ocr_used: bool = False
    ocr_error: str | None = None
    ocr_fields_filled: list[str] = Field(default_factory=list)
