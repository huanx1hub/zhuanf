from __future__ import annotations

import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx

from forwarder.config import ChannelRoute
from forwarder.draft_models import DraftEntrySignal
from forwarder.draft_models import ParserResult
from forwarder.main import SignalForwarderClient
import forwarder.main as fw_main


def _route(
    *,
    channel_id: int = 123,
    trader_id: str = "trader-1",
    strategy_id: str = "strategy-1",
    account_key: str = "primary",
    rr_profile: str = "default_rr",
    risk_per_trade_usdt: float | None = None,
    disable_vision: bool = False,
    ignore_self_messages: bool | None = None,
    label: str = "Main",
) -> ChannelRoute:
    return ChannelRoute(
        channel_id=channel_id,
        trader_id=trader_id,
        strategy_id=strategy_id,
        account_key=account_key,
        rr_profile=rr_profile,
        risk_per_trade_usdt=risk_per_trade_usdt,
        disable_vision=disable_vision,
        ignore_self_messages=ignore_self_messages,
        label=label,
    )


def _embed(
    *,
    title: str | None = None,
    description: str | None = None,
    footer_text: str | None = None,
    author_name: str | None = None,
    fields: list[tuple[str, str]] | None = None,
    image_url: str | None = None,
    thumbnail_url: str | None = None,
):
    return types.SimpleNamespace(
        title=title,
        description=description,
        footer=types.SimpleNamespace(text=footer_text) if footer_text is not None else None,
        author=types.SimpleNamespace(name=author_name) if author_name is not None else None,
        fields=[
            types.SimpleNamespace(name=name, value=value)
            for name, value in (fields or [])
        ],
        image=types.SimpleNamespace(url=image_url) if image_url is not None else None,
        thumbnail=types.SimpleNamespace(url=thumbnail_url) if thumbnail_url is not None else None,
    )


def _attachment(
    *,
    url: str,
    filename: str = "",
    content_type: str = "",
    size: int = 0,
):
    return types.SimpleNamespace(
        url=url,
        filename=filename,
        content_type=content_type,
        size=size,
    )


def _message(
    *,
    channel_id: int = 123,
    content: str = "test message",
    embeds: list[object] | None = None,
    attachments: list[object] | None = None,
    author_id: int = 999,
    message_id: int = 456,
    reference: object | None = None,
    fetch_message_result: object | None = None,
):
    channel = types.SimpleNamespace(
        id=channel_id,
        fetch_message=AsyncMock(return_value=fetch_message_result),
    )
    return types.SimpleNamespace(
        channel=channel,
        content=content,
        embeds=embeds or [],
        attachments=attachments or [],
        author=types.SimpleNamespace(id=author_id, __str__=lambda self: f"user:{self.id}"),
        id=message_id,
        reference=reference,
    )


def _settings(**overrides: object):
    defaults: dict[str, object] = {
        "discord_token": "discord-token",
        "webhook_url": "http://signal-bot:8000/webhook",
        "webhook_token": "secret",
        "ignore_self_messages": True,
    }
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


def _exec_forwarder_main(module_name: str) -> dict[str, object]:
    module_path = Path(fw_main.__file__)
    module_globals = {
        "__name__": module_name,
        "__file__": str(module_path),
        "__package__": "forwarder",
    }
    exec(compile(module_path.read_text(encoding="utf-8"), str(module_path), "exec"), module_globals)
    return module_globals


class ForwarderHelpersTests(unittest.TestCase):
    def test_non_empty_parts_strips_and_filters_blanks(self) -> None:
        parts = fw_main._non_empty_parts(["  hello  ", None, "", " world ", "   "])

        self.assertEqual(parts, ["hello", "world"])

    def test_extract_message_text_collects_content_and_embed_fields(self) -> None:
        message = _message(
            content=" Base ",
            embeds=[
                _embed(
                    title=" Alert ",
                    description=" LONG ",
                    footer_text=" footer ",
                    author_name=" trader ",
                    fields=[(" Symbol ", " BTCUSDT "), (" ", "ignored?")],
                )
            ],
        )

        text = fw_main._extract_message_text(message)

        self.assertEqual(
            text,
            "Base\nAlert\nLONG\nfooter\ntrader\nSymbol\nBTCUSDT\nignored?",
        )

    def test_extract_message_attachments_deduplicates_urls_and_keeps_embed_images(self) -> None:
        message = _message(
            attachments=[
                _attachment(
                    url="https://cdn.example.com/a.png",
                    filename="a.png",
                    content_type="image/png",
                    size=111,
                ),
                _attachment(
                    url="https://cdn.example.com/a.png",
                    filename="dup.png",
                    content_type="image/png",
                    size=222,
                ),
            ],
            embeds=[
                _embed(
                    image_url="https://cdn.example.com/embed.png",
                    thumbnail_url="https://cdn.example.com/thumb.png",
                )
            ],
        )

        attachments = fw_main._extract_message_attachments(message)

        self.assertEqual([item.url for item in attachments], [
            "https://cdn.example.com/a.png",
            "https://cdn.example.com/embed.png",
            "https://cdn.example.com/thumb.png",
        ])
        self.assertEqual(attachments[0].filename, "a.png")
        self.assertEqual(attachments[0].size_bytes, 111)
        self.assertEqual(attachments[1].source, "embed_image")
        self.assertEqual(attachments[2].source, "embed_thumbnail")

    def test_extract_message_attachments_skips_embeds_without_media(self) -> None:
        message = _message(embeds=[_embed(title="Signal card")])

        attachments = fw_main._extract_message_attachments(message)

        self.assertEqual(attachments, [])

    def test_resolve_route_reads_module_channel_routes(self) -> None:
        route = _route(channel_id=777)
        with patch.object(fw_main, "channel_routes", {777: route}):
            self.assertIs(fw_main._resolve_route(777), route)
            self.assertIsNone(fw_main._resolve_route(778))

    def test_route_ignore_self_messages_uses_route_override_or_global_default(self) -> None:
        with patch.object(fw_main, "settings", types.SimpleNamespace(ignore_self_messages=True)):
            self.assertTrue(fw_main._route_ignore_self_messages(_route(ignore_self_messages=None)))
            self.assertFalse(fw_main._route_ignore_self_messages(_route(ignore_self_messages=False)))


class ForwarderClientMethodsTests(unittest.IsolatedAsyncioTestCase):
    async def test_setup_hook_initializes_http_client(self) -> None:
        http_client = types.SimpleNamespace()
        client = object.__new__(SignalForwarderClient)
        client.http_client = None

        with patch("forwarder.main.httpx.AsyncClient", return_value=http_client) as factory:
            await SignalForwarderClient.setup_hook(client)

        factory.assert_called_once_with(timeout=10)
        self.assertIs(client.http_client, http_client)

    async def test_close_closes_http_client_and_calls_super(self) -> None:
        http_client = types.SimpleNamespace(aclose=AsyncMock())
        client = object.__new__(SignalForwarderClient)
        client.http_client = http_client

        with patch("discord.Client.close", AsyncMock()) as super_close:
            await SignalForwarderClient.close(client)

        http_client.aclose.assert_awaited_once_with()
        self.assertIsNone(client.http_client)
        super_close.assert_awaited_once_with()

    async def test_close_without_http_client_still_calls_super(self) -> None:
        client = object.__new__(SignalForwarderClient)
        client.http_client = None

        with patch("discord.Client.close", AsyncMock()) as super_close:
            await SignalForwarderClient.close(client)

        super_close.assert_awaited_once_with()

    async def test_forward_signal_posts_to_webhook(self) -> None:
        response = types.SimpleNamespace(status_code=200, text="ok", is_error=False, raise_for_status=Mock())
        http_client = types.SimpleNamespace(post=AsyncMock(return_value=response))
        client = types.SimpleNamespace(http_client=None)

        with patch.object(fw_main, "settings", types.SimpleNamespace(webhook_url="http://signal-bot:8000/webhook", webhook_token="secret")), patch(
            "forwarder.main.httpx.AsyncClient",
            return_value=http_client,
        ):
            await SignalForwarderClient.forward_signal(client, {"symbol": "BTCUSDT"})

        http_client.post.assert_awaited_once_with(
            "http://signal-bot:8000/webhook",
            json={"symbol": "BTCUSDT"},
            headers={"Content-Type": "application/json", "X-Token": "secret"},
        )
        response.raise_for_status.assert_called_once_with()
        self.assertIs(client.http_client, http_client)

    async def test_forward_signal_reuses_existing_http_client(self) -> None:
        response = types.SimpleNamespace(status_code=200, text="ok", is_error=False, raise_for_status=Mock())
        http_client = types.SimpleNamespace(post=AsyncMock(return_value=response))
        client = types.SimpleNamespace(http_client=http_client)

        with patch.object(fw_main, "settings", _settings()), patch(
            "forwarder.main.httpx.AsyncClient",
        ) as factory:
            await SignalForwarderClient.forward_signal(client, {"symbol": "BTCUSDT"})

        factory.assert_not_called()
        http_client.post.assert_awaited_once()

    async def test_forward_position_update_rewrites_webhook_suffix(self) -> None:
        response = types.SimpleNamespace(status_code=200, text="ok", raise_for_status=Mock())
        http_client = types.SimpleNamespace(post=AsyncMock(return_value=response))
        client = types.SimpleNamespace(http_client=http_client)

        with patch.object(fw_main, "settings", types.SimpleNamespace(webhook_url="http://signal-bot:8000/webhook", webhook_token="secret")):
            await SignalForwarderClient.forward_position_update(client, {"action": "CLOSE_ALL"})

        http_client.post.assert_awaited_once_with(
            "http://signal-bot:8000/webhook/position-update",
            json={"action": "CLOSE_ALL"},
            headers={"Content-Type": "application/json", "X-Token": "secret"},
        )
        response.raise_for_status.assert_called_once_with()

    async def test_forward_position_update_creates_http_client_without_webhook_suffix(self) -> None:
        response = types.SimpleNamespace(status_code=200, text="ok", raise_for_status=Mock())
        http_client = types.SimpleNamespace(post=AsyncMock(return_value=response))
        client = types.SimpleNamespace(http_client=None)

        with patch.object(fw_main, "settings", _settings(webhook_url="http://signal-bot:8000/api")), patch(
            "forwarder.main.httpx.AsyncClient",
            return_value=http_client,
        ) as factory:
            await SignalForwarderClient.forward_position_update(client, {"action": "CLOSE_ALL"})

        factory.assert_called_once_with(timeout=10)
        http_client.post.assert_awaited_once_with(
            "http://signal-bot:8000/api/webhook/position-update",
            json={"action": "CLOSE_ALL"},
            headers={"Content-Type": "application/json", "X-Token": "secret"},
        )
        response.raise_for_status.assert_called_once_with()
        self.assertIs(client.http_client, http_client)

    async def test_report_ai_parse_event_appends_suffix_when_webhook_url_has_no_trailing_path(self) -> None:
        response = types.SimpleNamespace(status_code=200, text="ok", raise_for_status=Mock())
        http_client = types.SimpleNamespace(post=AsyncMock(return_value=response))
        client = types.SimpleNamespace(http_client=http_client)

        with patch.object(fw_main, "settings", types.SimpleNamespace(webhook_url="http://signal-bot:8000/api", webhook_token="secret")):
            await SignalForwarderClient.report_ai_parse_event(client, {"status": "accepted"})

        http_client.post.assert_awaited_once_with(
            "http://signal-bot:8000/api/ai-events",
            json={"status": "accepted"},
            headers={"Content-Type": "application/json", "X-Token": "secret"},
        )
        response.raise_for_status.assert_called_once_with()

    async def test_report_ai_parse_event_creates_http_client_from_webhook_url(self) -> None:
        response = types.SimpleNamespace(status_code=200, text="ok", raise_for_status=Mock())
        http_client = types.SimpleNamespace(post=AsyncMock(return_value=response))
        client = types.SimpleNamespace(http_client=None)

        with patch.object(fw_main, "settings", _settings()), patch(
            "forwarder.main.httpx.AsyncClient",
            return_value=http_client,
        ) as factory:
            await SignalForwarderClient.report_ai_parse_event(client, {"status": "accepted"})

        factory.assert_called_once_with(timeout=10)
        http_client.post.assert_awaited_once_with(
            "http://signal-bot:8000/ai-events",
            json={"status": "accepted"},
            headers={"Content-Type": "application/json", "X-Token": "secret"},
        )
        response.raise_for_status.assert_called_once_with()
        self.assertIs(client.http_client, http_client)


class ForwarderLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_on_ready_logs_login_without_routes(self) -> None:
        client = types.SimpleNamespace(user=types.SimpleNamespace(id=7, __str__=lambda self: "bot-user"))

        with patch.object(fw_main, "client", client), patch.object(fw_main, "channel_routes", {}), patch.object(
            fw_main.logger,
            "info",
        ) as info:
            await fw_main.on_ready()

        info.assert_called_once()

    async def test_on_ready_logs_each_configured_route(self) -> None:
        route = _route(channel_id=123, label="Desk")
        client = types.SimpleNamespace(user=types.SimpleNamespace(id=7, __str__=lambda self: "bot-user"))

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "channel_routes",
            {123: route},
        ), patch.object(fw_main.logger, "info") as info:
            await fw_main.on_ready()

        self.assertEqual(info.call_count, 2)


class ForwarderOnMessageTests(unittest.IsolatedAsyncioTestCase):
    async def test_on_message_returns_when_route_is_missing(self) -> None:
        message = _message()

        with patch.object(fw_main, "_resolve_route", return_value=None), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(),
        ) as parse_signal_result:
            await fw_main.on_message(message)

        parse_signal_result.assert_not_called()

    async def test_on_message_ignores_self_messages_when_enabled(self) -> None:
        message = _message(author_id=42)
        client = types.SimpleNamespace(user=types.SimpleNamespace(id=42))

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=_route(ignore_self_messages=True),
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(),
        ) as parse_signal_result:
            await fw_main.on_message(message)

        parse_signal_result.assert_not_called()

    async def test_on_message_returns_when_text_is_empty(self) -> None:
        message = _message(content="   ")

        with patch.object(fw_main, "client", types.SimpleNamespace(user=types.SimpleNamespace(id=1))), patch.object(
            fw_main,
            "_resolve_route",
            return_value=_route(ignore_self_messages=False),
        ), patch.object(
            fw_main,
            "_extract_message_text",
            return_value="",
        ), patch("forwarder.main.parse_signal_result", AsyncMock()) as parse_signal_result:
            await fw_main.on_message(message)

        parse_signal_result.assert_not_called()

    async def test_on_message_still_parses_when_text_is_empty_but_chart_attachment_exists(self) -> None:
        message = _message(
            content="   ",
            attachments=[_attachment(url="https://cdn.example.com/chart.png", filename="chart.png", content_type="image/png")],
        )
        parse_result = ParserResult(
            status="skip",
            error_detail="no_trade",
            parser_name="ai",
            parser_confidence=0.2,
        )
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=_route(ignore_self_messages=False),
        ), patch.object(
            fw_main,
            "_extract_message_text",
            return_value="",
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ) as parse_signal_result:
            await fw_main.on_message(message)

        parse_context = parse_signal_result.await_args.args[0]
        self.assertEqual(parse_context.text, "")
        self.assertEqual(len(parse_context.attachments), 1)

    async def test_on_message_passes_route_disable_vision_into_parse_context(self) -> None:
        message = _message(content="BTC long")
        parse_result = ParserResult(status="skip", error_detail="no_trade", parser_name="ai", parser_confidence=0.2)
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=_route(ignore_self_messages=False, disable_vision=True),
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ) as parse_signal_result:
            await fw_main.on_message(message)

        parse_context = parse_signal_result.await_args.args[0]
        self.assertTrue(parse_context.disable_vision)

    async def test_on_message_forwards_signal_payload_with_route_context(self) -> None:
        route = _route()
        message = _message(content="BTC long", author_id=7, message_id=9001)
        parse_result = ParserResult(
            status="accepted",
            signal={
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "parser_name": "ai+vision",
                "parser_confidence": 0.93,
            },
            parser_name="ai+vision",
            parser_confidence=0.93,
            ocr_used=True,
            ocr_fields_filled=["entry_price"],
        )
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=route,
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ):
            await fw_main.on_message(message)

        client.report_ai_parse_event.assert_awaited_once()
        ai_payload = client.report_ai_parse_event.await_args.args[0]
        self.assertEqual(ai_payload["status"], "accepted")
        self.assertEqual(ai_payload["symbol"], "BTCUSDT")
        self.assertTrue(ai_payload["ocr_used"])
        client.forward_signal.assert_awaited_once_with(
            {
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "parser_name": "ai+vision",
                "parser_confidence": 0.93,
                "source_message_id": "9001",
                "source_text": "BTC long",
                "trader_id": "trader-1",
                "strategy_id": "strategy-1",
                "account_key": "primary",
            }
        )
        client.forward_position_update.assert_not_called()

    async def test_on_message_forwards_every_signal_in_accepted_batch(self) -> None:
        route = _route()
        message = _message(content="These are our plays on BTC", author_id=7, message_id=9100)
        parse_result = ParserResult(
            status="accepted",
            signal={
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "LIMIT",
                "entry_price": 64982.0,
                "tp_levels": [76319.9],
                "sl": 61946.0,
                "message_signal_index": 1,
                "message_signal_count": 2,
                "parser_name": "vision",
                "parser_confidence": 1.0,
            },
            signals=[
                {
                    "symbol": "BTCUSDT",
                    "side": "LONG",
                    "order_type": "LIMIT",
                    "entry_price": 64982.0,
                    "tp_levels": [76319.9],
                    "sl": 61946.0,
                    "message_signal_index": 1,
                    "message_signal_count": 2,
                    "parser_name": "vision",
                    "parser_confidence": 1.0,
                },
                {
                    "symbol": "BTCUSDT",
                    "side": "SHORT",
                    "order_type": "LIMIT",
                    "entry_price": 70140.4,
                    "tp_levels": [64982.0],
                    "sl": 80000.0,
                    "message_signal_index": 2,
                    "message_signal_count": 2,
                    "parser_name": "vision",
                    "parser_confidence": 1.0,
                },
            ],
            parser_name="vision",
            parser_confidence=1.0,
            ocr_used=True,
            ocr_fields_filled=["symbol", "side", "entry_price", "tp_levels", "sl"],
        )
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=route,
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ):
            await fw_main.on_message(message)

        self.assertEqual(client.forward_signal.await_count, 2)
        first_payload = client.forward_signal.await_args_list[0].args[0]
        second_payload = client.forward_signal.await_args_list[1].args[0]
        self.assertEqual(first_payload["message_signal_index"], 1)
        self.assertEqual(first_payload["message_signal_count"], 2)
        self.assertEqual(second_payload["message_signal_index"], 2)
        self.assertEqual(second_payload["message_signal_count"], 2)
        self.assertEqual(second_payload["side"], "SHORT")
        self.assertEqual(first_payload["source_message_id"], "9100")
        self.assertEqual(second_payload["source_message_id"], "9100")
        client.forward_position_update.assert_not_called()

    async def test_on_message_forwards_position_update_with_reply_context(self) -> None:
        route = _route()
        referenced = _message(content="Original entry", message_id=111)
        reference = types.SimpleNamespace(message_id=111, resolved=None)
        message = _message(
            content="Move SL to breakeven",
            message_id=222,
            reference=reference,
            fetch_message_result=referenced,
        )
        parse_result = ParserResult(
            status="position_update",
            position_update={
                "symbol": "BTCUSDT",
                "side": "LONG",
                "action": "MOVE_SL_BREAKEVEN",
            },
            parser_name="ai",
            parser_confidence=0.88,
        )
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=route,
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ) as parse_signal_result:
            await fw_main.on_message(message)

        parse_context = parse_signal_result.await_args.args[0]
        self.assertEqual(parse_context.reply_text, "Original entry")
        self.assertEqual(parse_context.referenced_message_id, "111")
        client.forward_position_update.assert_awaited_once_with(
            {
                "symbol": "BTCUSDT",
                "side": "LONG",
                "action": "MOVE_SL_BREAKEVEN",
                "source_message_id": "222",
                "source_text": "Move SL to breakeven",
                "referenced_message_id": "111",
                "trader_id": "trader-1",
                "strategy_id": "strategy-1",
                "account_key": "primary",
            }
        )
        client.forward_signal.assert_not_called()

    async def test_on_message_uses_resolved_reference_without_fetch_when_content_missing(self) -> None:
        route = _route()
        reference = types.SimpleNamespace(message_id=444, resolved=types.SimpleNamespace(id=444))
        message = _message(content="Check update", message_id=555, reference=reference)
        parse_result = ParserResult(
            status="skip",
            error_detail="not_actionable",
            parser_name="ai",
            parser_confidence=0.33,
        )
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=route,
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ) as parse_signal_result, patch.object(fw_main.logger, "warning"):
            await fw_main.on_message(message)

        parse_context = parse_signal_result.await_args.args[0]
        self.assertEqual(parse_context.reply_text, "")
        self.assertEqual(parse_context.referenced_message_id, "444")
        message.channel.fetch_message.assert_not_awaited()

    async def test_on_message_logs_debug_when_reference_fetch_fails(self) -> None:
        route = _route()
        reference = types.SimpleNamespace(message_id=111, resolved=None)
        message = _message(content="Check update", message_id=222, reference=reference)
        message.channel.fetch_message = AsyncMock(side_effect=RuntimeError("boom"))
        parse_result = ParserResult(
            status="skip",
            error_detail="no_trade",
            parser_name="ai",
            parser_confidence=0.2,
        )
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=route,
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ) as parse_signal_result, patch.object(fw_main.logger, "debug") as debug, patch.object(
            fw_main.logger,
            "warning",
        ):
            await fw_main.on_message(message)

        parse_context = parse_signal_result.await_args.args[0]
        self.assertEqual(parse_context.reply_text, "")
        self.assertEqual(parse_context.referenced_message_id, "111")
        debug.assert_called_once_with("Failed to fetch referenced message %s", 111)

    async def test_on_message_reports_skip_with_draft_signal_and_does_not_forward(self) -> None:
        route = _route()
        message = _message(content="Maybe BTC long", message_id=333)
        parse_result = ParserResult(
            status="skip",
            draft_signal=DraftEntrySignal(
                symbol="BTC",
                side="LONG",
                order_type="LIMIT",
                sl=90,
                parser_name="ai",
                parser_confidence=0.61,
            ),
            missing_fields=["tp_levels"],
            error_detail="missing_fields:tp_levels",
            parser_name="ai",
            parser_confidence=0.61,
        )
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=route,
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ), patch.object(fw_main.logger, "warning") as warning:
            await fw_main.on_message(message)

        client.forward_signal.assert_not_called()
        client.forward_position_update.assert_not_called()
        client.report_ai_parse_event.assert_awaited_once()
        ai_payload = client.report_ai_parse_event.await_args.args[0]
        self.assertEqual(ai_payload["symbol"], "BTCUSDT")
        self.assertEqual(ai_payload["error_detail"], "missing_fields:tp_levels")
        warning.assert_called_once()

    async def test_on_message_logs_ai_event_reporting_failure_and_skip_without_draft(self) -> None:
        route = _route()
        message = _message(content="No actionable trade", message_id=444)
        parse_result = ParserResult(
            status="skip",
            error_detail="no_trade",
            parser_name="ai",
            parser_confidence=0.4,
        )
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(side_effect=RuntimeError("report failed")),
            forward_signal=AsyncMock(),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=route,
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ), patch.object(fw_main.logger, "exception") as exception, patch.object(
            fw_main.logger,
            "warning",
        ) as warning:
            await fw_main.on_message(message)

        client.forward_signal.assert_not_called()
        client.forward_position_update.assert_not_called()
        exception.assert_called_once_with("AI parse event reporting failed")
        warning.assert_called_once_with("Signal parsing failed, skipped (status=%s)", "skip")

    async def test_on_message_logs_signal_forwarding_failure_without_optional_route_fields(self) -> None:
        route = _route(trader_id="", strategy_id="", account_key="")
        message = _message(content="BTC long", author_id=7, message_id=9002)
        parse_result = ParserResult(
            status="accepted",
            signal={
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "MARKET",
            },
            parser_name="ai",
            parser_confidence=0.9,
        )
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(side_effect=RuntimeError("forward failed")),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=route,
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ), patch.object(fw_main.logger, "exception") as exception:
            await fw_main.on_message(message)

        client.forward_signal.assert_awaited_once_with(
            {
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "source_message_id": "9002",
                "source_text": "BTC long",
            }
        )
        exception.assert_called_once_with("Webhook forwarding failed")
        client.forward_position_update.assert_not_called()

    async def test_on_message_reports_webhook_rejected_when_forward_signal_returns_http_422(self) -> None:
        route = _route()
        message = _message(content="BTC long", author_id=7, message_id=9004)
        parse_result = ParserResult(
            status="accepted",
            signal={
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "LIMIT",
                "entry_price": 100.0,
                "sl": 95.0,
                "tp_plan_mode": "rr",
                "tp_levels": [],
            },
            parser_name="ai",
            parser_confidence=0.9,
        )
        request = httpx.Request("POST", "http://signal-bot:8000/webhook")
        response = httpx.Response(422, request=request, text='{"stage":"webhook_validation"}')
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(side_effect=httpx.HTTPStatusError("bad request", request=request, response=response)),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=route,
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ), patch.object(fw_main.logger, "exception"):
            await fw_main.on_message(message)

        client.forward_signal.assert_awaited_once()
        client.report_ai_parse_event.assert_awaited_once()
        ai_payload = client.report_ai_parse_event.await_args.args[0]
        self.assertEqual(ai_payload["status"], "webhook_rejected")
        self.assertEqual(ai_payload["symbol"], "BTCUSDT")
        self.assertIn("webhook_http_422", ai_payload["error_detail"])
        self.assertIn("webhook_validation", ai_payload["error_detail"])

    async def test_on_message_forwards_rr_route_metadata_for_rr_signals(self) -> None:
        route = _route(rr_profile="scalp_rr", risk_per_trade_usdt=2.0)
        message = _message(content="BTC long", author_id=7, message_id=9003)
        parse_result = ParserResult(
            status="accepted",
            signal={
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "LIMIT",
                "entry_price": 100.0,
                "sl": 95.0,
                "tp_plan_mode": "rr",
                "tp_levels": [],
            },
            parser_name="ai",
            parser_confidence=0.9,
        )
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(),
            forward_position_update=AsyncMock(),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=route,
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ):
            await fw_main.on_message(message)

        client.forward_signal.assert_awaited_once_with(
            {
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "LIMIT",
                "entry_price": 100.0,
                "sl": 95.0,
                "tp_plan_mode": "rr",
                "tp_levels": [],
                "source_message_id": "9003",
                "source_text": "BTC long",
                "trader_id": "trader-1",
                "strategy_id": "strategy-1",
                "account_key": "primary",
                "rr_profile_id": "scalp_rr",
                "risk_budget_usdt": 2.0,
            }
        )

    async def test_on_message_logs_position_update_forwarding_failure_without_optional_fields(self) -> None:
        route = _route(trader_id="", strategy_id="", account_key="")
        message = _message(content="Move stop", message_id=777)
        parse_result = ParserResult(
            status="position_update",
            position_update={
                "symbol": "BTCUSDT",
                "side": "LONG",
                "action": "MOVE_SL",
            },
            parser_name="ai",
            parser_confidence=0.88,
        )
        client = types.SimpleNamespace(
            user=types.SimpleNamespace(id=1),
            report_ai_parse_event=AsyncMock(),
            forward_signal=AsyncMock(),
            forward_position_update=AsyncMock(side_effect=RuntimeError("position failed")),
        )

        with patch.object(fw_main, "client", client), patch.object(
            fw_main,
            "_resolve_route",
            return_value=route,
        ), patch(
            "forwarder.main.parse_signal_result",
            AsyncMock(return_value=parse_result),
        ), patch.object(fw_main.logger, "exception") as exception:
            await fw_main.on_message(message)

        client.forward_position_update.assert_awaited_once_with(
            {
                "symbol": "BTCUSDT",
                "side": "LONG",
                "action": "MOVE_SL",
                "source_message_id": "777",
                "source_text": "Move stop",
            }
        )
        exception.assert_called_once_with("Position update forwarding failed")
        client.forward_signal.assert_not_called()


class ForwarderModuleGuardsTests(unittest.TestCase):
    def test_module_requires_discord_token(self) -> None:
        with patch("forwarder.config.get_settings", return_value=_settings(discord_token="")), patch(
            "forwarder.config.get_channel_routes",
            return_value={123: _route()},
        ):
            module_globals = _exec_forwarder_main("__codex_forwarder_missing_discord__")

        with self.assertRaisesRegex(RuntimeError, "Missing DISCORD_TOKEN"):
            module_globals["validate_runtime_configuration"]()

    def test_module_requires_channel_routes(self) -> None:
        with patch("forwarder.config.get_settings", return_value=_settings()), patch(
            "forwarder.config.get_channel_routes",
            return_value={},
        ):
            module_globals = _exec_forwarder_main("__codex_forwarder_missing_routes__")

        with self.assertRaisesRegex(RuntimeError, "Missing DISCORD_CHANNEL_ID or CHANNEL_ROUTES_JSON"):
            module_globals["validate_runtime_configuration"]()

    def test_module_requires_webhook_token(self) -> None:
        with patch("forwarder.config.get_settings", return_value=_settings(webhook_token="")), patch(
            "forwarder.config.get_channel_routes",
            return_value={123: _route()},
        ):
            module_globals = _exec_forwarder_main("__codex_forwarder_missing_webhook__")

        with self.assertRaisesRegex(RuntimeError, "Missing WEBHOOK_TOKEN"):
            module_globals["validate_runtime_configuration"]()

    def test_module_main_entry_runs_client_with_discord_token(self) -> None:
        with patch("forwarder.config.get_settings", return_value=_settings()), patch(
            "forwarder.config.get_channel_routes",
            return_value={123: _route()},
        ), patch("discord.Client.run") as run:
            with self.assertRaises(SystemExit) as exc:
                _exec_forwarder_main("__main__")

        self.assertEqual(exc.exception.code, 0)
        run.assert_called_once_with("discord-token")
