from __future__ import annotations

import base64
import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import forwarder.vision_pipeline as vp
from forwarder.draft_models import DraftEntrySignal
from forwarder.draft_models import ImageCandidate
from forwarder.draft_models import ImagePipelineResult
from forwarder.draft_models import ParseContext


def _make_settings(**overrides: object) -> SimpleNamespace:
    defaults: dict[str, object] = {
        "vision_max_attachments": 2,
        "vision_timeout_seconds": 12.5,
        "vision_max_image_bytes": 1024,
        "vision_model": "gpt-4o-mini",
        "vision_api_base_url": "https://example.test/v1",
        "vision_api_key": "test-key",
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _candidate(
    *,
    url: str = "https://example.com/chart.png",
    filename: str = "chart.png",
    content_type: str = "image/png",
    size_bytes: int | None = 128,
) -> ImageCandidate:
    return ImageCandidate(
        url=url,
        filename=filename,
        content_type=content_type,
        size_bytes=size_bytes,
    )


def _draft(**overrides: object) -> DraftEntrySignal:
    defaults: dict[str, object] = {
        "symbol": "BTCUSDT",
        "side": "LONG",
        "order_type": "MARKET",
        "sl": 95.0,
    }
    defaults.update(overrides)
    return DraftEntrySignal(**defaults)


class _FakeResponse:
    def __init__(
        self,
        *,
        content: bytes = b"",
        json_payload: dict[str, object] | None = None,
        raise_error: Exception | None = None,
    ) -> None:
        self.content = content
        self._json_payload = json_payload or {}
        self._raise_error = raise_error

    def raise_for_status(self) -> None:
        if self._raise_error is not None:
            raise self._raise_error

    def json(self) -> dict[str, object]:
        return self._json_payload


class _FakeAsyncClient:
    def __init__(
        self,
        *,
        get_response: _FakeResponse | None = None,
        post_response: _FakeResponse | None = None,
    ) -> None:
        self.get_response = get_response or _FakeResponse()
        self.post_response = post_response or _FakeResponse()
        self.get_calls: list[dict[str, object]] = []
        self.post_calls: list[dict[str, object]] = []
        self.is_closed = False

    async def get(self, url: str, *, timeout: float) -> _FakeResponse:
        self.get_calls.append({"url": url, "timeout": timeout})
        return self.get_response

    async def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, object],
        timeout: float,
    ) -> _FakeResponse:
        self.post_calls.append(
            {"url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        return self.post_response


class VisionPipelineTestCase(unittest.IsolatedAsyncioTestCase):
    async def _cleanup_http_client(self) -> None:
        existing = vp._vision_http_client
        if existing is None or getattr(existing, "is_closed", False):
            vp._vision_http_client = None
            return
        close = getattr(existing, "aclose", None)
        if close is None:
            vp._vision_http_client = None
            return
        result = close()
        if inspect.isawaitable(result):
            await result
        vp._vision_http_client = None

    async def asyncSetUp(self) -> None:
        await self._cleanup_http_client()

    async def asyncTearDown(self) -> None:
        await self._cleanup_http_client()


class VisionHttpClientTests(VisionPipelineTestCase):
    def test_get_vision_http_client_creates_and_reuses_client(self) -> None:
        fake_client = MagicMock()
        fake_client.is_closed = False

        with patch.object(vp.httpx, "AsyncClient", return_value=fake_client) as factory:
            first = vp._get_vision_http_client()
            second = vp._get_vision_http_client()

        self.assertIs(first, fake_client)
        self.assertIs(second, fake_client)
        factory.assert_called_once()

    def test_get_vision_http_client_recreates_closed_client(self) -> None:
        closed_client = MagicMock()
        closed_client.is_closed = True
        fresh_client = MagicMock()
        fresh_client.is_closed = False
        vp._vision_http_client = closed_client

        with patch.object(vp.httpx, "AsyncClient", return_value=fresh_client) as factory:
            resolved = vp._get_vision_http_client()

        self.assertIs(resolved, fresh_client)
        factory.assert_called_once()


class RunVisionPipelineTests(VisionPipelineTestCase):
    @patch.object(vp, "get_settings")
    async def test_run_vision_pipeline_returns_no_attachments_error(self, mock_settings: MagicMock) -> None:
        mock_settings.return_value = _make_settings()

        result = await vp.run_vision_pipeline(ParseContext(text="hello"), _draft())

        self.assertEqual(result.error_detail, "no_image_attachments")

    @patch.object(vp, "get_settings")
    @patch.object(vp, "_download_and_encode_image", new_callable=AsyncMock)
    async def test_run_vision_pipeline_returns_too_large_result_when_download_returns_none(
        self,
        mock_download: AsyncMock,
        mock_settings: MagicMock,
    ) -> None:
        mock_settings.return_value = _make_settings()
        mock_download.return_value = None

        result = await vp.run_vision_pipeline(
            ParseContext(attachments=[_candidate()]),
            _draft(),
        )

        self.assertEqual(result.attachment_url, "https://example.com/chart.png")
        self.assertEqual(result.error_detail, "vision_image_too_large")

    @patch.object(vp, "get_settings")
    @patch.object(vp, "_parse_vision_response")
    @patch.object(vp, "_download_and_encode_image", new_callable=AsyncMock)
    async def test_run_vision_pipeline_returns_first_useful_result(
        self,
        mock_download: AsyncMock,
        mock_parse: MagicMock,
        mock_settings: MagicMock,
    ) -> None:
        mock_settings.return_value = _make_settings()
        mock_download.return_value = ("YWJj", "image/png")
        mock_parse.return_value = ImagePipelineResult(
            attachment_url="https://example.com/chart.png",
            current_price=101.5,
        )
        client = _FakeAsyncClient(post_response=_FakeResponse(json_payload={"choices": []}))

        with patch.object(vp, "_get_vision_http_client", return_value=client):
            result = await vp.run_vision_pipeline(
                ParseContext(text="BTC long chart", attachments=[_candidate()]),
                _draft(entry_price=None, tp_levels=[]),
            )

        self.assertEqual(result.current_price, 101.5)
        self.assertEqual(len(client.post_calls), 1)
        post_call = client.post_calls[0]
        self.assertEqual(
            post_call["url"],
            "https://example.test/v1/chat/completions",
        )
        self.assertEqual(post_call["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(post_call["timeout"], 12.5)
        self.assertEqual(post_call["json"]["model"], "gpt-4o-mini")

    @patch.object(vp, "get_settings")
    @patch.object(vp, "_download_and_encode_image", new_callable=AsyncMock)
    async def test_run_vision_pipeline_returns_error_when_candidate_processing_raises(
        self,
        mock_download: AsyncMock,
        mock_settings: MagicMock,
    ) -> None:
        mock_settings.return_value = _make_settings()
        mock_download.side_effect = RuntimeError("boom")

        result = await vp.run_vision_pipeline(
            ParseContext(attachments=[_candidate()]),
            _draft(),
        )

        self.assertEqual(result.error_detail, "vision_error:RuntimeError")


class DownloadAndEncodeImageTests(VisionPipelineTestCase):
    async def test_download_and_encode_image_returns_none_when_declared_size_is_too_large(self) -> None:
        result = await vp._download_and_encode_image(
            _candidate(size_bytes=2048),
            timeout_seconds=5.0,
            max_bytes=1024,
        )

        self.assertIsNone(result)

    async def test_download_and_encode_image_returns_none_for_missing_url(self) -> None:
        result = await vp._download_and_encode_image(
            _candidate(url="", size_bytes=None),
            timeout_seconds=5.0,
            max_bytes=1024,
        )

        self.assertIsNone(result)

    async def test_download_and_encode_image_returns_none_when_downloaded_image_exceeds_limit(self) -> None:
        client = _FakeAsyncClient(get_response=_FakeResponse(content=b"x" * 20))

        with patch.object(vp, "_get_vision_http_client", return_value=client):
            result = await vp._download_and_encode_image(
                _candidate(size_bytes=10),
                timeout_seconds=5.0,
                max_bytes=8,
            )

        self.assertIsNone(result)

    async def test_download_and_encode_image_returns_base64_and_media_type(self) -> None:
        client = _FakeAsyncClient(get_response=_FakeResponse(content=b"abc"))

        with patch.object(vp, "_get_vision_http_client", return_value=client):
            result = await vp._download_and_encode_image(
                _candidate(content_type="", filename="chart.jpeg"),
                timeout_seconds=0.1,
                max_bytes=1024,
            )

        assert result is not None
        encoded, media_type = result
        self.assertEqual(encoded, base64.b64encode(b"abc").decode("ascii"))
        self.assertEqual(media_type, "image/jpeg")
        self.assertEqual(client.get_calls[0]["timeout"], 1.0)


class VisionHelpersTests(unittest.TestCase):
    def test_detect_media_type_prefers_content_type(self) -> None:
        self.assertEqual(
            vp._detect_media_type(_candidate(content_type="image/webp; charset=utf-8")),
            "image/webp",
        )

    def test_detect_media_type_uses_filename_extension(self) -> None:
        self.assertEqual(vp._detect_media_type(_candidate(content_type="", filename="a.png")), "image/png")
        self.assertEqual(vp._detect_media_type(_candidate(content_type="", filename="a.jpg")), "image/jpeg")
        self.assertEqual(vp._detect_media_type(_candidate(content_type="", filename="a.webp")), "image/webp")

    def test_detect_media_type_defaults_to_png(self) -> None:
        self.assertEqual(vp._detect_media_type(_candidate(content_type="", filename="a.bin")), "image/png")

    def test_build_known_context_returns_none_when_draft_has_no_known_fields(self) -> None:
        empty_draft = SimpleNamespace(
            symbol=None,
            side=None,
            order_type=None,
            entry_price=None,
            sl=None,
            tp_levels=[],
        )

        self.assertEqual(vp._build_known_context(empty_draft), "- none")

    def test_build_known_context_includes_known_fields(self) -> None:
        draft = _draft(entry_price=100.0, tp_levels=[110.0, 120.0])

        result = vp._build_known_context(draft)

        self.assertIn("- symbol: BTCUSDT", result)
        self.assertIn("- side: LONG", result)
        self.assertIn("- order_type: MARKET", result)
        self.assertIn("- entry_price: 100.0", result)
        self.assertIn("- sl: 95.0", result)
        self.assertIn("- tp_levels: [110.0, 120.0]", result)

    def test_truncate_text_handles_short_text_empty_text_and_long_text(self) -> None:
        self.assertEqual(vp._truncate_text(" hello ", limit=10), "hello")
        self.assertEqual(vp._truncate_text("   ", limit=10), "(empty)")
        self.assertEqual(vp._truncate_text("abcdef", limit=4), "abcd...")

    def test_build_vision_request_embeds_known_context_missing_fields_and_image(self) -> None:
        draft = _draft(entry_price=None, tp_levels=[])

        request_body = vp._build_vision_request(
            model="gpt-4o-mini",
            base64_image="YWJj",
            media_type="image/png",
            context_text="BTC long setup",
            draft_signal=draft,
        )

        self.assertEqual(request_body["model"], "gpt-4o-mini")
        self.assertEqual(request_body["response_format"], {"type": "json_object"})
        self.assertIn("observed_price_levels", request_body["messages"][0]["content"])
        self.assertIn("TradingView long/short position boxes", request_body["messages"][0]["content"])
        self.assertIn("stop-loss / invalidation is the highest-priority field", request_body["messages"][0]["content"])
        user_content = request_body["messages"][1]["content"]
        self.assertIn("Critical execution fields: none", user_content[0]["text"])
        self.assertIn("Optional RR fields: tp_levels", user_content[0]["text"])
        self.assertIn("All missing fields: tp_levels", user_content[0]["text"])
        self.assertIn("Focus on recovering a credible stop-loss first.", user_content[0]["text"])
        self.assertIn("Known text context:", user_content[0]["text"])
        self.assertEqual(user_content[1]["image_url"]["url"], "data:image/png;base64,YWJj")

    def test_parse_vision_response_reads_entry_price_stop_loss_and_tp_fallbacks(self) -> None:
        result = vp._parse_vision_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"symbol":"btc","timeframe":"4H","entry_price":"101.5","stop_loss":"98",'
                                '"tp":"105.2"}'
                            ),
                        }
                    }
                ]
            },
            "https://example.com/chart.png",
        )

        self.assertEqual(result.symbol, "BTCUSDT")
        self.assertEqual(result.timeframe, "4h")
        self.assertIsNone(result.current_price)
        self.assertEqual(result.sl, 98.0)
        self.assertEqual(result.tp_levels, [105.2])
        self.assertIsNone(result.error_detail)
        self.assertEqual(len(result.entry_candidates), 1)
        candidate = result.entry_candidates[0]
        self.assertEqual(candidate.entry_price, 101.5)
        self.assertEqual(candidate.side, "LONG")
        self.assertIsNone(candidate.order_type)
        self.assertEqual([item.field_name for item in result.detected_values], ["entry_price", "sl", "tp_levels"])

    def test_parse_vision_response_reads_take_profit_levels_and_dedupes_positive_values(self) -> None:
        result = vp._parse_vision_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"take_profit_levels":["102","101",0,"101",null,103]}',
                        }
                    }
                ]
            },
            "https://example.com/chart.png",
        )

        self.assertEqual(result.tp_levels, [101.0, 102.0, 103.0])
        self.assertEqual(
            [item.value for item in result.detected_values if item.field_name == "tp_levels"],
            [101.0, 102.0, 103.0],
        )

    def test_parse_vision_response_tracks_observed_price_levels_without_full_candidate(self) -> None:
        result = vp._parse_vision_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"observed_price_levels":["0.2878","0.2753",0.1943,"0.2753"]}',
                        }
                    }
                ]
            },
            "https://example.com/chart.png",
        )

        self.assertEqual(result.observed_price_levels, [0.1943, 0.2753, 0.2878])
        self.assertIsNone(result.error_detail)
        self.assertEqual(
            [item.value for item in result.detected_values if item.field_name == "observed_price_level"],
            [0.1943, 0.2753, 0.2878],
        )

    def test_parse_vision_response_keeps_observed_levels_without_tp_fallback(self) -> None:
        result = vp._parse_vision_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"entry_candidates":[{"symbol":"spx","side":"SHORT","order_type":"LIMIT",'
                                '"entry_price":"0.2753","sl":"0.2878",'
                                '"observed_price_levels":["0.2878","0.2753","0.2528","0.1943"]}]}'
                            ),
                        }
                    }
                ]
            },
            "https://example.com/chart.png",
        )

        self.assertEqual(result.tp_levels, [])
        self.assertEqual(result.entry_candidates[0].tp_levels, [])
        self.assertIn(0.1943, result.observed_price_levels)

    def test_parse_vision_response_returns_invalid_json_error(self) -> None:
        result = vp._parse_vision_response({"choices": []}, "https://example.com/chart.png")

        self.assertEqual(result.attachment_url, "https://example.com/chart.png")
        self.assertTrue(str(result.error_detail).startswith("vision_invalid_json:"))

    def test_parse_vision_response_returns_no_useful_fields_when_nothing_positive_is_detected(self) -> None:
        result = vp._parse_vision_response(
            {"choices": [{"message": {"content": '{"symbol":"eth","tp_levels":[0,-1],"sl":"bad"}'}}]},
            "https://example.com/chart.png",
        )

        self.assertEqual(result.symbol, "ETHUSDT")
        self.assertEqual(result.tp_levels, [])
        self.assertEqual(result.error_detail, "vision_no_useful_fields")

    def test_normalize_vision_symbol_handles_crypto_and_forex_pairs(self) -> None:
        self.assertEqual(vp._normalize_vision_symbol("btc"), "BTCUSDT")
        self.assertEqual(vp._normalize_vision_symbol("eur/usd"), "EURUSD")

    def test_normalize_vision_symbol_rejects_too_short_values(self) -> None:
        self.assertIsNone(vp._normalize_vision_symbol("ab"))
        self.assertIsNone(vp._normalize_vision_symbol(None))

    def test_normalize_vision_timeframe_accepts_expected_shapes(self) -> None:
        self.assertEqual(vp._normalize_vision_timeframe("15M"), "15m")
        self.assertEqual(vp._normalize_vision_timeframe("4h"), "4h")

    def test_normalize_vision_timeframe_rejects_unexpected_shapes(self) -> None:
        self.assertIsNone(vp._normalize_vision_timeframe("1hour"))
        self.assertIsNone(vp._normalize_vision_timeframe(None))

    def test_safe_float_accepts_positive_numbers_only(self) -> None:
        self.assertEqual(vp._safe_float("12.5"), 12.5)
        self.assertIsNone(vp._safe_float(0))
        self.assertIsNone(vp._safe_float(-1))
        self.assertIsNone(vp._safe_float("abc"))


if __name__ == "__main__":
    unittest.main()
