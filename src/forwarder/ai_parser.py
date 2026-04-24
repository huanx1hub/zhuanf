import json
import logging
import re
from typing import Any, Optional

import httpx

from forwarder.config import get_settings
from forwarder.draft_models import DraftEntrySignal
from forwarder.orchestration_policy import candidate_missing_fields
from forwarder.parse_rules import extract_first_number as _extract_number
from forwarder.parse_rules import normalize_entry_bounds
from forwarder.parse_rules import normalize_side_token as _normalize_side
from forwarder.parse_rules import normalize_symbol_token as _normalize_symbol
from forwarder.parse_rules import normalize_take_profit_levels
from forwarder.parse_rules import recognize_order_type
from forwarder.update_rules import normalize_position_update
from forwarder.update_rules import normalize_semantic_position_update
from forwarder.update_rules import parse_position_update_by_rules

logger = logging.getLogger(__name__)

_http_client: httpx.AsyncClient | None = None


def _normalize_provider_name(value: str | None) -> str:
    return (value or "").strip().lower()


def _resolve_ai_target(
    provider_override: str | None = None,
) -> tuple[str, str, str, str]:
    settings = get_settings()
    configured_provider = _normalize_provider_name(provider_override) or _normalize_provider_name(settings.ai_provider)
    provider = _infer_text_provider(
        configured_provider=configured_provider,
        api_base_url=settings.ai_api_base_url,
        model=settings.ai_model,
    )

    return (
        provider,
        settings.ai_api_base_url,
        settings.ai_api_key,
        settings.ai_model,
    )


def _infer_text_provider(
    *,
    configured_provider: str,
    api_base_url: str,
    model: str,
) -> str:
    if configured_provider and configured_provider not in {"generic", "default"}:
        return configured_provider

    normalized_base = (api_base_url or "").strip().lower()
    normalized_model = (model or "").strip().lower()

    if "deepseek" in normalized_base or normalized_model.startswith("deepseek"):
        return "deepseek"
    if "openai.com" in normalized_base or normalized_model.startswith("gpt-"):
        return "openai"
    return configured_provider or "generic"


def _parser_name_for_provider(provider: str) -> str:
    normalized = _normalize_provider_name(provider)
    if not normalized or normalized in {"generic", "default"}:
        return "ai"
    if normalized == "deepseek":
        return "ai_deepseek"
    if normalized == "openai":
        return "ai_openai"
    return f"ai_{normalized}"


def _build_request_body(model: str, text: str, reply_text: str = "") -> dict[str, Any]:
    if reply_text:
        user_content = f"[Referenced earlier message]\n{reply_text}\n\n[Current message]\n{text}"
    else:
        user_content = text
    return {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": TEXT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "response_format": {"type": "json_object"},
    }


def _resolve_timeout_seconds() -> float:
    settings = get_settings()
    return max(float(settings.ai_timeout_seconds or 0.0), 1.0)


def _get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient()
    return _http_client


TEXT_SYSTEM_PROMPT = """You extract one actionable trading instruction from TEXT ONLY.
Do not infer anything from images, screenshots, charts, or external context.
Return JSON only with these keys:
- should_trade: boolean
- action: "NEW_ENTRY" | "ADD_POSITION" | "UPDATE_TP" | "UPDATE_SL" | "CLOSE_ALL" | "CLOSE_PARTIAL" | "CANCEL_ENTRY" | "MOVE_SL_BREAKEVEN" | "SEMANTIC_UPDATE" | null
- symbol: string or null
- side: "LONG" | "SHORT" | null
- order_type: "MARKET" | "LIMIT" | null
- entry_price: number or null
- entry_prices: array of numbers or []
- tp: number or null
- tp_levels: array of numbers or []
- sl: number or null
- leverage: integer or null
- new_tp: number or null
- new_tp_levels: array of numbers or []
- new_sl: number or null
- close_fraction: number between 0 and 1 or null
- management_intents: array of objects or []
- parser_source: "llm"
- reasoning_summary: short label
- requires_human_review: boolean
- confidence: number between 0 and 1
- reason: short string

Rules for NEW_ENTRY:
- Set should_trade=true only when the text itself clearly contains a new entry signal.
- Ignore advertisements, commentary, and general market chat.
- MARKET entries may leave entry_price null.
- LIMIT entries should include entry_price when the text provides it.
- If the text gives one entry price, also return it in entry_prices.
- If the text gives an entry range with two prices, return both in entry_prices and set entry_price to the first.
- If TP or SL is missing from the text, leave it null or [].
- Do not invent missing TP, SL, or entry values. Downstream image completion may fill them later.
- It is valid to return a partial NEW_ENTRY candidate when the text clearly indicates a new trade and provides any useful subset of symbol, side, or order_type, even if TP, SL, or entry clues are missing from the text.

Rules for updates:
- When the text is a follow-up instruction for an existing trade, set should_trade=false and choose an update action.
- Use ADD_POSITION, UPDATE_TP, UPDATE_SL, MOVE_SL_BREAKEVEN, CLOSE_ALL, CLOSE_PARTIAL, CANCEL_ENTRY, or SEMANTIC_UPDATE as appropriate.
- Prefer action="SEMANTIC_UPDATE" with management_intents for position-management text.
- Use ADD_POSITION for DCA / add more / scale in / add position messages.
- For ADD_POSITION, include symbol/side when text provides them and fill any explicit order_type, entry_price, entry_prices, tp, tp_levels, sl, or leverage values from text only.
- For CLOSE_PARTIAL set close_fraction.
- management_intents items may use:
  - intent: "PARTIAL_TP" | "DISCRETIONARY_PARTIAL" | "MOVE_SL" | "MOVE_SL_TO_BE" | "FULL_CLOSE" | "STOP_OUT" | "INVALIDATED" | "CANCEL_ENTRY" | "UNKNOWN"
  - tp_level: 1 | 2 | 3 when explicit
  - partial_close_ratio: number between 0 and 1 when inferable
  - new_stop_price: number or null
  - move_to_break_even: boolean
  - confidence_score: number between 0 and 1
  - parser_source: "llm"
  - reasoning_summary: short label
  - requires_human_review: boolean
  - priority: 1 | 2 | 3
  - hard_override: boolean
  - residual_rebuild_policy: "explicit_stage_consumption" | "proportional_scaling" | null
- "TP1", "TP2", and "TP3" must never mean FULL_CLOSE by themselves.
- "move SL to BE" must never close the trade.
- Ambiguous language must not become FULL_CLOSE unless the language is explicitly about closing, invalidation, or flattening.

General:
- Use symbol and side from text only.
- If the message is not actionable, return should_trade=false and action=null.
- Return valid JSON only."""


def _strip_code_fences(content: str) -> str:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_json_content(content: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.IGNORECASE | re.DOTALL).strip()
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fenced_match:
        return fenced_match.group(1).strip()

    cleaned = _strip_code_fences(cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return cleaned[start:end + 1].strip()
    return cleaned


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes"}


def _normalize_draft_signal(payload: dict[str, Any]) -> Optional[DraftEntrySignal]:
    if not _normalize_bool(payload.get("should_trade", True)):
        return None

    action = str(payload.get("action") or "").strip().upper()
    if action and action != "NEW_ENTRY":
        return None

    entry_price, entry_prices = normalize_entry_bounds(
        entry_prices=payload.get("entry_prices"),
        entry_price=payload.get("entry_price"),
    )
    tp, tp_levels = normalize_take_profit_levels(
        tp_levels=payload.get("tp_levels"),
        tp=payload.get("tp"),
    )

    raw_leverage = _extract_number(payload.get("leverage"))
    raw_symbol = payload.get("symbol")
    raw_side = payload.get("side")
    raw_order_type = payload.get("order_type")
    draft_signal = DraftEntrySignal(
        action="NEW_ENTRY",
        symbol=_normalize_symbol(raw_symbol),
        side=_normalize_side(raw_side),
        order_type=recognize_order_type(raw_order_type),
        entry_price=entry_price,
        entry_prices=entry_prices,
        tp=tp,
        tp_levels=tp_levels,
        sl=_extract_number(payload.get("sl")),
        leverage=int(raw_leverage) if raw_leverage is not None else None,
        parser_confidence=_extract_number(payload.get("confidence")),
        reason=str(payload.get("reason") or ""),
    )

    if not any(
        (
            raw_symbol not in {None, ""},
            raw_side not in {None, ""},
            raw_order_type not in {None, ""},
            entry_price is not None,
            bool(entry_prices),
            bool(tp_levels),
            draft_signal.sl is not None,
            raw_leverage is not None,
        )
    ):
        return None
    _apply_text_field_sources(
        draft_signal,
        payload,
        entry_was_provided=entry_price is not None or bool(entry_prices),
        tp_was_provided=bool(tp_levels),
        sl_was_provided=draft_signal.sl is not None,
        leverage_was_provided=raw_leverage is not None,
    )
    return draft_signal


def _apply_text_field_sources(
    draft_signal: DraftEntrySignal,
    payload: dict[str, Any],
    *,
    entry_was_provided: bool,
    tp_was_provided: bool,
    sl_was_provided: bool,
    leverage_was_provided: bool,
) -> None:
    if payload.get("symbol") not in {None, ""} and draft_signal.symbol:
        draft_signal.field_sources["symbol"] = "text"
    if payload.get("side") not in {None, ""} and draft_signal.side:
        draft_signal.field_sources["side"] = "text"
    if payload.get("order_type") not in {None, ""} and draft_signal.order_type:
        draft_signal.field_sources["order_type"] = "text"
    if entry_was_provided and draft_signal.entry_price is not None:
        draft_signal.field_sources["entry_price"] = "text"
    if tp_was_provided and draft_signal.tp_levels:
        draft_signal.field_sources["tp_levels"] = "text"
    if sl_was_provided and draft_signal.sl is not None:
        draft_signal.field_sources["sl"] = "text"
    if leverage_was_provided and draft_signal.leverage is not None:
        draft_signal.field_sources["leverage"] = "text"


async def parse_signal_with_ai(text: str, provider_override: str | None = None, reply_text: str = "") -> dict[str, Any]:
    settings = get_settings()
    if not settings.ai_parser_enabled:
        return {
            "status": "disabled",
            "signal": None,
            "position_update": None,
            "draft_signal": None,
            "missing_fields": [],
            "error_detail": None,
            "parser_confidence": None,
            "parser_name": None,
        }

    rules_position_update = parse_position_update_by_rules(text)
    if rules_position_update is not None:
        confidence = float(rules_position_update.get("confidence_score") or 0.0)
        return {
            "status": "position_update",
            "signal": None,
            "position_update": {
                **rules_position_update,
                "parser_name": "rules",
                "parser_confidence": confidence,
            },
            "draft_signal": None,
            "missing_fields": [],
            "error_detail": None,
            "parser_confidence": confidence,
            "parser_name": "rules",
        }

    provider, api_base_url, api_key, model = _resolve_ai_target(provider_override)
    parser_name = _parser_name_for_provider(provider)
    timeout_seconds = _resolve_timeout_seconds()
    if not api_key or not model:
        logger.warning("AI parser enabled but provider credentials are missing: provider=%s", provider)
        return {
            "status": "error",
            "signal": None,
            "position_update": None,
            "draft_signal": None,
            "missing_fields": [],
            "error_detail": f"AI parser enabled but provider credentials are missing: {provider}",
            "parser_confidence": None,
            "parser_name": parser_name,
        }

    request_body = _build_request_body(model, text, reply_text=reply_text)

    try:
        client = _get_http_client()
        response = await client.post(
            f"{api_base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=request_body,
            timeout=timeout_seconds,
        )
        response.raise_for_status()
    except Exception as exc:
        logger.exception("AI parser request failed for provider=%s", provider)
        error_detail = str(exc).strip() or exc.__class__.__name__
        return {
            "status": "error",
            "signal": None,
            "position_update": None,
            "draft_signal": None,
            "missing_fields": [],
            "error_detail": error_detail,
            "parser_confidence": None,
            "parser_name": parser_name,
        }

    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(_extract_json_content(content))
    except Exception as exc:
        logger.exception("AI parser response is not valid JSON")
        return {
            "status": "error",
            "signal": None,
            "position_update": None,
            "draft_signal": None,
            "missing_fields": [],
            "error_detail": f"invalid_json:{exc}",
            "parser_confidence": None,
            "parser_name": parser_name,
        }

    draft_signal = _normalize_draft_signal(parsed)
    if draft_signal is not None:
        draft_signal.parser_name = parser_name

    if draft_signal is not None:
        confidence = float(draft_signal.parser_confidence or 0.0)
        missing_fields = candidate_missing_fields(draft_signal)
        if confidence < settings.ai_confidence_threshold:
            logger.warning(
                "AI parser draft confidence %.2f below threshold %.2f for provider=%s",
                confidence,
                settings.ai_confidence_threshold,
                provider,
            )
            return {
                "status": "low_confidence",
                "signal": None,
                "position_update": None,
                "draft_signal": draft_signal.model_dump(exclude_none=True),
                "missing_fields": missing_fields,
                "error_detail": None,
                "parser_confidence": confidence,
                "parser_name": parser_name,
            }
        logger.info(
            "AI parser produced entry candidate via provider=%s: missing_fields=%s draft=%s",
            provider,
            missing_fields,
            draft_signal.model_dump(exclude_none=True),
        )
        return {
            "status": "entry_candidate",
            "signal": None,
            "position_update": None,
            "draft_signal": draft_signal.model_dump(exclude_none=True),
            "missing_fields": missing_fields,
            "error_detail": f"missing_fields:{','.join(missing_fields)}" if missing_fields else None,
            "parser_confidence": confidence,
            "parser_name": parser_name,
        }

    position_update = None
    if isinstance(parsed, dict) and (
        str(parsed.get("action") or "").strip().upper() == "SEMANTIC_UPDATE"
        or isinstance(parsed.get("management_intents"), list)
    ):
        position_update = normalize_semantic_position_update(
            parsed,
            raw_text=text,
            parser_source="llm",
        )
    if position_update is None:
        position_update = normalize_position_update(parsed)
    if position_update is not None:
        position_update["parser_name"] = parser_name
        confidence = float(position_update.get("confidence_score") or position_update.get("confidence") or 0.0)
        if confidence < settings.ai_confidence_threshold:
            logger.warning(
                "AI parser position update confidence %.2f below threshold %.2f for provider=%s",
                confidence,
                settings.ai_confidence_threshold,
                provider,
            )
            return {
                "status": "low_confidence",
                "signal": None,
                "position_update": None,
                "draft_signal": None,
                "missing_fields": [],
                "error_detail": None,
                "parser_confidence": confidence,
                "parser_name": parser_name,
            }
        logger.info("AI parser accepted position update via provider=%s: %s", provider, position_update)
        return {
            "status": "position_update",
            "signal": None,
            "position_update": position_update,
            "draft_signal": None,
            "missing_fields": [],
            "error_detail": None,
            "parser_confidence": confidence,
            "parser_name": parser_name,
        }

    logger.info("AI parser skipped non-trade message via provider=%s", provider)
    return {
        "status": "skip",
        "signal": None,
        "position_update": None,
        "draft_signal": None,
        "missing_fields": [],
        "error_detail": None,
        "parser_confidence": _extract_number(parsed.get("confidence")) if isinstance(parsed, dict) else None,
        "parser_name": parser_name,
    }
