from __future__ import annotations

import hashlib
import re
from typing import Any

from forwarder.parse_rules import extract_first_number
from forwarder.parse_rules import normalize_entry_bounds
from forwarder.parse_rules import normalize_side_token
from forwarder.parse_rules import normalize_symbol_token
from forwarder.parse_rules import normalize_take_profit_levels
from forwarder.parse_rules import recognize_order_type

VALID_UPDATE_ACTIONS = {
    "ADD_POSITION",
    "UPDATE_TP",
    "UPDATE_SL",
    "CLOSE_ALL",
    "CLOSE_PARTIAL",
    "CANCEL_ENTRY",
    "MOVE_SL_BREAKEVEN",
    "SEMANTIC_UPDATE",
}

_HARD_CLOSE_PATTERN = re.compile(
    r"\b(close all|full close|flat now|flat|exit now|exit all|close everything|invalidated|invalidation|stop out|stopped out)\b",
    flags=re.IGNORECASE,
)
_CANCEL_ENTRY_PATTERN = re.compile(
    r"\b(cancel entry|cancel order|do not enter|don't enter|ignore entry|no entry)\b",
    flags=re.IGNORECASE,
)
_MOVE_SL_TO_BE_PATTERN = re.compile(
    r"\b(move\s+(the\s+)?sl\s+to\s+(be|break even|breakeven)|sl\s*(to|@)\s*(be|break even|breakeven))\b",
    flags=re.IGNORECASE,
)
_MOVE_SL_NUMERIC_PATTERN = re.compile(
    r"\b(?:move\s+(?:the\s+)?)?sl\s*(?:to|@|at|=)\s*(\d+(?:\.\d+)?)\b",
    flags=re.IGNORECASE,
)
_TP_STAGE_PATTERN = re.compile(r"\b(?:tp|take profit)\s*([123])\b", flags=re.IGNORECASE)
_DISCRETIONARY_PARTIAL_PATTERN = re.compile(
    r"\b(take some|secure some|book some|partial close|take partial|trim some|close some)\b",
    flags=re.IGNORECASE,
)
_PARTIAL_RATIO_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?)\s*%\b")


def normalize_update_action(value: Any) -> str | None:
    action = str(value or "").strip().upper()
    if action not in VALID_UPDATE_ACTIONS:
        return None
    return action


def normalize_update_text_hash(text: str) -> str:
    normalized_text = " ".join(str(text or "").strip().lower().split())
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def build_update_idempotency_key(
    *,
    trader_id: str | None,
    message_id: str | None,
    normalized_text_hash: str,
    symbol: str | None,
) -> str:
    payload = "|".join(
        [
            str(trader_id or "").strip().lower(),
            str(message_id or "").strip(),
            normalized_text_hash,
            str(symbol or "").strip().upper(),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_update_order_type(
    *,
    action: str,
    raw_order_type: Any,
    entry_price: float | None,
) -> str | None:
    normalized = recognize_order_type(raw_order_type)
    if normalized is not None:
        return normalized
    if action == "ADD_POSITION":
        return "LIMIT" if entry_price is not None else "MARKET"
    return "LIMIT" if entry_price is not None else "MARKET"


def _semantic_update_payload(
    *,
    intents: list[dict[str, Any]],
    symbol: str | None,
    side: str | None,
    confidence: float,
    parser_source: str,
    reasoning_summary: str,
    raw_text: str,
    requires_human_review: bool = False,
) -> dict[str, Any]:
    normalized_hash = normalize_update_text_hash(raw_text)
    return {
        "action": "SEMANTIC_UPDATE",
        "symbol": symbol,
        "side": side,
        "confidence": confidence,
        "confidence_score": confidence,
        "parser_source": parser_source,
        "reasoning_summary": reasoning_summary,
        "requires_human_review": requires_human_review,
        "semantic_version": "trader_override_rr_rebuild_v1",
        "normalized_text_hash": normalized_hash,
        "semantic_intents": intents,
    }


def parse_position_update_by_rules(text: str) -> dict[str, Any] | None:
    normalized_text = str(text or "").strip()
    if not normalized_text:
        return None

    symbol = normalize_symbol_token(normalized_text)
    side = normalize_side_token(normalized_text)
    intents: list[dict[str, Any]] = []
    reasoning_labels: list[str] = []

    if _HARD_CLOSE_PATTERN.search(normalized_text):
        hard_match = _HARD_CLOSE_PATTERN.search(normalized_text)
        hard_text = str(hard_match.group(1) if hard_match else "").lower()
        intent = "FULL_CLOSE"
        if "invalid" in hard_text:
            intent = "INVALIDATED"
        elif "stop" in hard_text:
            intent = "STOP_OUT"
        intents.append(
            {
                "intent": intent,
                "confidence_score": 0.99,
                "parser_source": "rules",
                "reasoning_summary": f"rule:{intent.lower()}",
                "requires_human_review": False,
                "priority": 1,
                "hard_override": True,
            }
        )
        reasoning_labels.append(intent.lower())

    if _CANCEL_ENTRY_PATTERN.search(normalized_text):
        intents.append(
            {
                "intent": "CANCEL_ENTRY",
                "confidence_score": 0.99,
                "parser_source": "rules",
                "reasoning_summary": "rule:cancel_entry",
                "requires_human_review": False,
                "priority": 1,
                "hard_override": True,
            }
        )
        reasoning_labels.append("cancel_entry")

    stage_matches = [int(match) for match in _TP_STAGE_PATTERN.findall(normalized_text)]
    seen_stages: set[int] = set()
    for stage in stage_matches:
        if stage in seen_stages:
            continue
        seen_stages.add(stage)
        intents.append(
            {
                "intent": "PARTIAL_TP",
                "tp_level": stage,
                "confidence_score": 0.98,
                "parser_source": "rules",
                "reasoning_summary": f"rule:tp{stage}",
                "requires_human_review": False,
                "priority": 2,
                "hard_override": False,
                "residual_rebuild_policy": "explicit_stage_consumption",
            }
        )
        reasoning_labels.append(f"tp{stage}")

    if _DISCRETIONARY_PARTIAL_PATTERN.search(normalized_text):
        ratio_match = _PARTIAL_RATIO_PATTERN.search(normalized_text)
        partial_ratio = None
        if ratio_match is not None:
            partial_ratio = float(ratio_match.group(1)) / 100.0
        intents.append(
            {
                "intent": "DISCRETIONARY_PARTIAL",
                "partial_close_ratio": partial_ratio,
                "confidence_score": 0.9 if partial_ratio is not None else 0.82,
                "parser_source": "rules",
                "reasoning_summary": "rule:discretionary_partial",
                "requires_human_review": partial_ratio is None,
                "priority": 2,
                "hard_override": False,
                "residual_rebuild_policy": "proportional_scaling",
            }
        )
        reasoning_labels.append("discretionary_partial")

    if _MOVE_SL_TO_BE_PATTERN.search(normalized_text):
        intents.append(
            {
                "intent": "MOVE_SL_TO_BE",
                "move_to_break_even": True,
                "confidence_score": 0.99,
                "parser_source": "rules",
                "reasoning_summary": "rule:move_sl_to_be",
                "requires_human_review": False,
                "priority": 2,
                "hard_override": False,
            }
        )
        reasoning_labels.append("move_sl_to_be")
    else:
        stop_match = _MOVE_SL_NUMERIC_PATTERN.search(normalized_text)
        if stop_match is not None:
            new_stop_price = extract_first_number(stop_match.group(1))
            intents.append(
                {
                    "intent": "MOVE_SL",
                    "new_stop_price": new_stop_price,
                    "confidence_score": 0.97,
                    "parser_source": "rules",
                    "reasoning_summary": "rule:move_sl",
                    "requires_human_review": False,
                    "priority": 2,
                    "hard_override": False,
                }
            )
            reasoning_labels.append("move_sl")

    if not intents:
        return None

    return _semantic_update_payload(
        intents=intents,
        symbol=symbol,
        side=side,
        confidence=max(float(intent.get("confidence_score") or 0.0) for intent in intents),
        parser_source="rules",
        reasoning_summary="+".join(reasoning_labels[:4]) or "rule:semantic_update",
        raw_text=normalized_text,
        requires_human_review=any(bool(intent.get("requires_human_review")) for intent in intents),
    )


def _normalize_semantic_intent(payload: dict[str, Any], *, parser_source: str) -> dict[str, Any] | None:
    raw_intent = str(payload.get("intent") or "").strip().upper()
    if raw_intent not in {
        "OPEN",
        "PARTIAL_TP",
        "DISCRETIONARY_PARTIAL",
        "MOVE_SL",
        "MOVE_SL_TO_BE",
        "FULL_CLOSE",
        "STOP_OUT",
        "INVALIDATED",
        "CANCEL_ENTRY",
        "UNKNOWN",
    }:
        return None

    confidence = extract_first_number(payload.get("confidence_score") or payload.get("confidence"))
    normalized: dict[str, Any] = {
        "intent": raw_intent,
        "confidence_score": confidence if confidence is not None else None,
        "parser_source": str(payload.get("parser_source") or parser_source).strip().lower() or parser_source,
        "reasoning_summary": str(payload.get("reasoning_summary") or payload.get("reason") or "").strip() or None,
        "requires_human_review": bool(payload.get("requires_human_review")),
        "priority": int(extract_first_number(payload.get("priority")) or 2),
        "hard_override": bool(payload.get("hard_override")),
        "residual_rebuild_policy": str(payload.get("residual_rebuild_policy") or "").strip() or None,
    }
    tp_level = extract_first_number(payload.get("tp_level"))
    if tp_level is not None:
        normalized["tp_level"] = int(tp_level)
    partial_close_ratio = extract_first_number(payload.get("partial_close_ratio"))
    if partial_close_ratio is not None:
        normalized["partial_close_ratio"] = partial_close_ratio
    new_stop_price = extract_first_number(payload.get("new_stop_price"))
    if new_stop_price is not None:
        normalized["new_stop_price"] = new_stop_price
    if payload.get("move_to_break_even") is not None:
        normalized["move_to_break_even"] = bool(payload.get("move_to_break_even"))
    return normalized


def _legacy_action_to_semantic_intents(payload: dict[str, Any], *, parser_source: str) -> list[dict[str, Any]]:
    action = normalize_update_action(payload.get("action"))
    confidence = extract_first_number(payload.get("confidence"))
    reason = str(payload.get("reason") or "").strip() or None
    if action == "UPDATE_SL":
        new_stop_price = extract_first_number(payload.get("new_sl"))
        return [
            {
                "intent": "MOVE_SL",
                "new_stop_price": new_stop_price,
                "confidence_score": confidence,
                "parser_source": parser_source,
                "reasoning_summary": reason or "llm:move_sl",
                "requires_human_review": False,
                "priority": 2,
                "hard_override": False,
            }
        ]
    if action == "MOVE_SL_BREAKEVEN":
        return [
            {
                "intent": "MOVE_SL_TO_BE",
                "move_to_break_even": True,
                "confidence_score": confidence,
                "parser_source": parser_source,
                "reasoning_summary": reason or "llm:move_sl_to_be",
                "requires_human_review": False,
                "priority": 2,
                "hard_override": False,
            }
        ]
    if action == "CLOSE_ALL":
        return [
            {
                "intent": "FULL_CLOSE",
                "confidence_score": confidence,
                "parser_source": parser_source,
                "reasoning_summary": reason or "llm:full_close",
                "requires_human_review": False,
                "priority": 1,
                "hard_override": True,
            }
        ]
    if action == "CLOSE_PARTIAL":
        return [
            {
                "intent": "DISCRETIONARY_PARTIAL",
                "partial_close_ratio": extract_first_number(payload.get("close_fraction")),
                "confidence_score": confidence,
                "parser_source": parser_source,
                "reasoning_summary": reason or "llm:partial_close",
                "requires_human_review": False,
                "priority": 2,
                "hard_override": False,
                "residual_rebuild_policy": "proportional_scaling",
            }
        ]
    if action == "CANCEL_ENTRY":
        return [
            {
                "intent": "CANCEL_ENTRY",
                "confidence_score": confidence,
                "parser_source": parser_source,
                "reasoning_summary": reason or "llm:cancel_entry",
                "requires_human_review": False,
                "priority": 1,
                "hard_override": True,
            }
        ]
    return []


def normalize_semantic_position_update(payload: dict[str, Any], *, raw_text: str, parser_source: str) -> dict[str, Any] | None:
    action = normalize_update_action(payload.get("action"))
    if action == "ADD_POSITION":
        return normalize_position_update(payload)

    semantic_intents: list[dict[str, Any]] = []
    raw_intents = payload.get("management_intents")
    if isinstance(raw_intents, list):
        for item in raw_intents:
            if not isinstance(item, dict):
                continue
            normalized = _normalize_semantic_intent(item, parser_source=parser_source)
            if normalized is not None:
                semantic_intents.append(normalized)

    if not semantic_intents:
        semantic_intents = _legacy_action_to_semantic_intents(payload, parser_source=parser_source)

    if not semantic_intents:
        return None

    confidence = extract_first_number(payload.get("confidence"))
    if confidence is None:
        confidence = max(float(intent.get("confidence_score") or 0.0) for intent in semantic_intents)

    requires_human_review = bool(payload.get("requires_human_review")) or any(
        bool(intent.get("requires_human_review")) for intent in semantic_intents
    )
    hard_close_intents = {"FULL_CLOSE", "STOP_OUT", "INVALIDATED"}
    if any(intent["intent"] in hard_close_intents for intent in semantic_intents):
        if confidence < 0.9:
            requires_human_review = True

    return _semantic_update_payload(
        intents=semantic_intents,
        symbol=normalize_symbol_token(payload.get("symbol")),
        side=normalize_side_token(payload.get("side")),
        confidence=confidence,
        parser_source=parser_source,
        reasoning_summary=str(payload.get("reasoning_summary") or payload.get("reason") or "").strip()
        or "llm:semantic_update",
        raw_text=raw_text,
        requires_human_review=requires_human_review,
    )


def normalize_position_update(payload: dict[str, Any]) -> dict[str, Any] | None:
    action = normalize_update_action(payload.get("action"))
    if action is None:
        return None

    entry_price, entry_prices = normalize_entry_bounds(
        entry_prices=payload.get("entry_prices"),
        entry_price=payload.get("entry_price"),
    )
    tp, tp_levels = normalize_take_profit_levels(
        tp_levels=payload.get("tp_levels"),
        tp=payload.get("tp"),
    )

    leverage = extract_first_number(payload.get("leverage"))
    confidence = extract_first_number(payload.get("confidence"))
    update: dict[str, Any] = {
        "action": action,
        "symbol": normalize_symbol_token(payload.get("symbol")),
        "side": normalize_side_token(payload.get("side")),
        "order_type": resolve_update_order_type(
            action=action,
            raw_order_type=payload.get("order_type"),
            entry_price=entry_price,
        ),
        "entry_price": entry_price,
        "entry_prices": entry_prices,
        "tp": tp,
        "tp_levels": tp_levels,
        "sl": extract_first_number(payload.get("sl")),
        "leverage": int(leverage) if leverage is not None else None,
        "confidence": confidence if confidence is not None else 1.0,
        "confidence_score": confidence if confidence is not None else 1.0,
        "reason": str(payload.get("reason") or ""),
    }

    if action == "ADD_POSITION":
        return update

    if action == "UPDATE_TP":
        new_tp, new_tp_levels = normalize_take_profit_levels(
            tp_levels=payload.get("new_tp_levels"),
            tp=payload.get("new_tp"),
        )
        update["new_tp"] = new_tp
        update["new_tp_levels"] = new_tp_levels
        return update

    if action == "UPDATE_SL":
        update["new_sl"] = extract_first_number(payload.get("new_sl"))
        return update

    if action == "CLOSE_PARTIAL":
        fraction = extract_first_number(payload.get("close_fraction"))
        update["close_fraction"] = fraction if fraction and 0 < fraction <= 1 else 0.5
        return update

    return update

