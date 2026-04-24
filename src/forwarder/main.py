import logging
from typing import Iterable

import discord
import httpx

from forwarder.config import ChannelRoute
from forwarder.config import get_channel_routes
from forwarder.config import get_settings
from forwarder.draft_models import ImageCandidate
from forwarder.draft_models import ParseContext
from forwarder.parser import parse_signal_result
from forwarder.update_rules import build_update_idempotency_key

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("forwarder")

settings = get_settings()
channel_routes = get_channel_routes()


def validate_runtime_configuration() -> None:
    if not settings.discord_token:
        raise RuntimeError("Missing DISCORD_TOKEN")
    if not channel_routes:
        raise RuntimeError("Missing DISCORD_CHANNEL_ID or CHANNEL_ROUTES_JSON")
    if not settings.webhook_token:
        raise RuntimeError("Missing WEBHOOK_TOKEN")


def main() -> int:
    validate_runtime_configuration()
    logger.info("Starting signal forwarder...")
    client.run(settings.discord_token)
    return 0


def _non_empty_parts(parts: Iterable[str | None]) -> list[str]:
    return [part.strip() for part in parts if part and part.strip()]


def _extract_message_text(message: discord.Message) -> str:
    parts: list[str | None] = [message.content]
    for embed in message.embeds:
        parts.extend(
            [
                embed.title,
                embed.description,
                embed.footer.text if embed.footer else None,
                embed.author.name if embed.author else None,
            ]
        )
        for field in embed.fields:
            parts.extend([field.name, field.value])
    return "\n".join(_non_empty_parts(parts)).strip()


def _extract_message_attachments(message: discord.Message) -> list[ImageCandidate]:
    attachments: list[ImageCandidate] = []
    seen_urls: set[str] = set()

    def _append_candidate(url: str | None, *, filename: str = "", content_type: str = "", size_bytes: int | None = None, source: str) -> None:
        if not url or url in seen_urls:
            return
        attachments.append(
            ImageCandidate(
                url=url,
                filename=filename,
                content_type=content_type,
                size_bytes=size_bytes,
                source=source,
            )
        )
        seen_urls.add(url)

    for attachment in message.attachments:
        _append_candidate(
            attachment.url,
            filename=attachment.filename or "",
            content_type=attachment.content_type or "",
            size_bytes=attachment.size,
            source="attachment",
        )

    for embed in message.embeds:
        if embed.image:
            _append_candidate(embed.image.url, content_type="image/embed", source="embed_image")
        if embed.thumbnail:
            _append_candidate(embed.thumbnail.url, content_type="image/embed", source="embed_thumbnail")

    return attachments


def _resolve_route(channel_id: int) -> ChannelRoute | None:
    return channel_routes.get(channel_id)


def _route_ignore_self_messages(route: ChannelRoute) -> bool:
    if route.ignore_self_messages is None:
        return settings.ignore_self_messages
    return bool(route.ignore_self_messages)


def _forwarding_error_detail(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        body = ""
        try:
            body = response.text[:400]
        except Exception:
            body = "<unavailable>"
        return f"webhook_http_{response.status_code}:{body}"
    return f"webhook_forward_failed:{type(exc).__name__}:{exc}"


class SignalForwarderClient(discord.Client):
    def __init__(self) -> None:
        super().__init__()
        self.http_client: httpx.AsyncClient | None = None

    async def setup_hook(self) -> None:
        self.http_client = httpx.AsyncClient(timeout=10)

    async def close(self) -> None:
        if self.http_client is not None:
            await self.http_client.aclose()
            self.http_client = None
        await super().close()

    async def forward_signal(self, payload: dict) -> None:
        if self.http_client is None:
            self.http_client = httpx.AsyncClient(timeout=10)

        response = await self.http_client.post(
            settings.webhook_url,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "X-Token": settings.webhook_token,
            },
        )
        if response.is_error:
            logger.error(
                "stage=webhook_validation outcome=reject status_code=%s source_message_id=%s symbol=%s side=%s order_type=%s body=%s",
                response.status_code,
                payload.get("source_message_id"),
                payload.get("symbol"),
                payload.get("side"),
                payload.get("order_type"),
                response.text[:800],
            )
        response.raise_for_status()
        logger.info("Forward result: %s %s", response.status_code, response.text)

    async def forward_position_update(self, payload: dict) -> None:
        if self.http_client is None:
            self.http_client = httpx.AsyncClient(timeout=10)

        update_url = (
            settings.webhook_url[:-8] + "/webhook/position-update"
            if settings.webhook_url.endswith("/webhook")
            else settings.webhook_url.rstrip("/") + "/webhook/position-update"
        )
        response = await self.http_client.post(
            update_url,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "X-Token": settings.webhook_token,
            },
        )
        response.raise_for_status()
        logger.info("Position update forward result: %s %s", response.status_code, response.text)

    async def report_ai_parse_event(self, payload: dict) -> None:
        if self.http_client is None:
            self.http_client = httpx.AsyncClient(timeout=10)

        ai_events_url = (
            settings.webhook_url[:-8] + "/ai-events"
            if settings.webhook_url.endswith("/webhook")
            else settings.webhook_url.rstrip("/") + "/ai-events"
        )
        response = await self.http_client.post(
            ai_events_url,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "X-Token": settings.webhook_token,
            },
        )
        response.raise_for_status()


client = SignalForwarderClient()


@client.event
async def on_ready() -> None:
    user = client.user
    logger.info("Discord logged in as %s (ID: %s)", user, user.id if user else "?")
    for route in channel_routes.values():
        logger.info(
            "Listening route: channel_id=%s trader_id=%s strategy_id=%s account_key=%s label=%s",
            route.channel_id,
            route.trader_id or "-",
            route.strategy_id or "-",
            route.account_key or "-",
            route.label or "-",
        )


@client.event
async def on_message(message: discord.Message) -> None:
    route = _resolve_route(message.channel.id)
    if route is None:
        return

    if _route_ignore_self_messages(route) and client.user and message.author.id == client.user.id:
        return

    text = _extract_message_text(message)
    attachments = _extract_message_attachments(message)
    if not text and not attachments:
        return

    # Extract reply context from Discord message reference
    reply_text = ""
    referenced_message_id = ""
    if message.reference and message.reference.message_id:
        referenced_message_id = str(message.reference.message_id)
        try:
            ref_msg = message.reference.resolved
            if ref_msg is None:
                ref_msg = await message.channel.fetch_message(message.reference.message_id)
            if ref_msg is not None and hasattr(ref_msg, "content"):
                reply_text = _extract_message_text(ref_msg)  # type: ignore[arg-type]
        except Exception:
            logger.debug("Failed to fetch referenced message %s", message.reference.message_id)

    logger.info(
        "Incoming message channel=%s trader_id=%s author=%s attachments=%s reply_ref=%s: %s",
        route.channel_id,
        route.trader_id or "-",
        message.author,
        len(attachments),
        referenced_message_id or "-",
        text[:160],
    )

    # Intentionally send every routed non-empty message into the parser so AI
    # can decide whether the message is actionable or should be skipped.
    parse_result = await parse_signal_result(
        ParseContext(
            text=text,
            trader_id=route.trader_id or "",
            channel_id=str(route.channel_id),
            message_id=str(message.id),
            attachments=attachments,
            reply_text=reply_text,
            referenced_message_id=referenced_message_id,
            disable_vision=bool(route.disable_vision),
        )
    )
    ai_status = parse_result.status
    signals = list(parse_result.signals or ([] if parse_result.signal is None else [parse_result.signal]))
    signal = signals[0] if signals else parse_result.signal
    ai_error_detail = parse_result.error_detail
    parser_confidence = parse_result.parser_confidence
    position_update = parse_result.position_update
    ai_event_payload = {
        "trader_id": route.trader_id or None,
        "strategy_id": route.strategy_id or None,
        "account_key": route.account_key or None,
        "channel_id": str(route.channel_id),
        "source_message_id": str(message.id),
        "parser_name": parse_result.parser_name or "ai",
        "status": ai_status,
        "parser_confidence": parser_confidence,
        "error_detail": parse_result.ocr_error or ai_error_detail,
        "source_preview": text[:240],
        # Keep legacy ocr_* event keys for dashboard/database compatibility.
        # The values now represent image/vision fallback usage.
        "ocr_error": parse_result.ocr_error,
        "ocr_used": parse_result.ocr_used,
        "ocr_required": parse_result.ocr_required,
        "ocr_fields_filled": parse_result.ocr_fields_filled,
        "attachment_count": len(attachments),
    }
    if signal is not None:
        ai_event_payload.update(
            {
                "symbol": signal.get("symbol"),
                "side": signal.get("side"),
                "order_type": signal.get("order_type"),
                "parser_confidence": signal.get("parser_confidence", parser_confidence),
            }
        )
    elif position_update is not None:
        ai_event_payload.update(
            {
                "symbol": position_update.get("symbol"),
                "side": position_update.get("side"),
                "action": position_update.get("action"),
            }
        )
    elif parse_result.draft_signal is not None:
        ai_event_payload.update(
            {
                "symbol": parse_result.draft_signal.symbol,
                "side": parse_result.draft_signal.side,
                "order_type": parse_result.draft_signal.order_type,
                "error_detail": ai_error_detail or (
                    f"missing_fields:{','.join(parse_result.missing_fields)}" if parse_result.missing_fields else None
                ),
            }
        )
    if signals:
        forwarding_error: Exception | None = None
        for signal_payload in signals:
            payload = {
                **signal_payload,
                "source_message_id": str(message.id),
                "source_text": text,
            }
            if route.trader_id:
                payload["trader_id"] = route.trader_id
            if route.strategy_id:
                payload["strategy_id"] = route.strategy_id
            if route.account_key:
                payload["account_key"] = route.account_key
            if payload.get("tp_plan_mode") == "rr" or route.risk_per_trade_usdt is not None:
                if route.rr_profile and "rr_profile_id" not in payload:
                    payload["rr_profile_id"] = route.rr_profile
                if route.risk_per_trade_usdt is not None and "risk_budget_usdt" not in payload:
                    payload["risk_budget_usdt"] = float(route.risk_per_trade_usdt)

            logger.info(
                "stage=payload_normalization outcome=ready source_message_id=%s parser_status=%s parser_name=%s symbol=%s side=%s order_type=%s tp_plan_mode=%s",
                payload.get("source_message_id"),
                ai_status,
                payload.get("parser_name"),
                payload.get("symbol"),
                payload.get("side"),
                payload.get("order_type"),
                payload.get("tp_plan_mode"),
            )
            try:
                await client.forward_signal(payload)
            except Exception as exc:
                forwarding_error = exc
                logger.exception("Webhook forwarding failed")
                break

        signal_event_payload = dict(ai_event_payload)
        if forwarding_error is not None:
            signal_event_payload["status"] = "webhook_rejected"
            signal_event_payload["error_detail"] = _forwarding_error_detail(forwarding_error)
        try:
            await client.report_ai_parse_event(signal_event_payload)
        except Exception:
            logger.exception("AI parse event reporting failed")
        return

    try:
        await client.report_ai_parse_event(ai_event_payload)
    except Exception:
        logger.exception("AI parse event reporting failed")

    if position_update is not None:
        update_payload = {
            **position_update,
            "source_message_id": str(message.id),
            "source_text": text,
        }
        normalized_text_hash = str(position_update.get("normalized_text_hash") or "").strip()
        if normalized_text_hash:
            update_payload["update_idempotency_key"] = build_update_idempotency_key(
                trader_id=route.trader_id,
                message_id=str(message.id),
                normalized_text_hash=normalized_text_hash,
                symbol=position_update.get("symbol"),
            )
        if referenced_message_id:
            update_payload["referenced_message_id"] = referenced_message_id
        if route.trader_id:
            update_payload["trader_id"] = route.trader_id
        if route.strategy_id:
            update_payload["strategy_id"] = route.strategy_id
        if route.account_key:
            update_payload["account_key"] = route.account_key

        try:
            await client.forward_position_update(update_payload)
        except Exception:
            logger.exception("Position update forwarding failed")
        return

    logger.warning("Signal parsing failed, skipped (status=%s)", ai_status)


if __name__ == "__main__":
    raise SystemExit(main())
