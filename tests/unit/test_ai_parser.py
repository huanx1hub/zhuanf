from __future__ import annotations

import inspect
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import forwarder.ai_parser as ap
from forwarder.orchestration_policy import candidate_can_attempt_vision
from forwarder.orchestration_policy import candidate_missing_fields


def _make_settings(**overrides: object) -> SimpleNamespace:
    defaults: dict[str, object] = {
        "ai_parser_enabled": True,
        "ai_provider": "generic",
        "ai_api_base_url": "https://api.openai.com/v1",
        "ai_api_key": "test-key",
        "ai_model": "gpt-4o-mini",
        "ai_timeout_seconds": 30.0,
        "ai_confidence_threshold": 0.75,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class _DummyClient:
    def __init__(self, *, is_closed: bool = False) -> None:
        self.is_closed = is_closed

    async def aclose(self) -> None:
        self.is_closed = True


class _FakeResponse:
    def __init__(
        self,
        *,
        json_payload: dict[str, object] | None = None,
        raise_error: Exception | None = None,
    ) -> None:
        self._json_payload = json_payload or {}
        self._raise_error = raise_error

    def raise_for_status(self) -> None:
        if self._raise_error is not None:
            raise self._raise_error

    def json(self) -> dict[str, object]:
        return self._json_payload


class _FakeAsyncClient:
    def __init__(self, *, response: _FakeResponse) -> None:
        self.response = response
        self.post_calls: list[dict[str, object]] = []

    async def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, object],
        timeout: float,
    ) -> _FakeResponse:
        self.post_calls.append(
            {
                "url": url,
                "headers": headers,
                "json": json,
                "timeout": timeout,
            }
        )
        return self.response


class AiParserTestCase(unittest.TestCase):
    def setUp(self) -> None:
        ap._http_client = None

    def tearDown(self) -> None:
        ap._http_client = None


class AsyncAiParserTestCase(unittest.IsolatedAsyncioTestCase):
    async def _cleanup_http_client(self) -> None:
        existing = ap._http_client
        if existing is None or getattr(existing, "is_closed", False):
            ap._http_client = None
            return
        close = getattr(existing, "aclose", None)
        if close is None:
            ap._http_client = None
            return
        result = close()
        if inspect.isawaitable(result):
            await result
        ap._http_client = None

    async def asyncSetUp(self) -> None:
        await self._cleanup_http_client()

    async def asyncTearDown(self) -> None:
        await self._cleanup_http_client()


class ProviderResolutionTests(AiParserTestCase):
    def test_normalize_provider_name(self) -> None:
        self.assertEqual(ap._normalize_provider_name(" OpenAI "), "openai")
        self.assertEqual(ap._normalize_provider_name(None), "")

    def test_infer_text_provider_prefers_explicit_non_generic_provider(self) -> None:
        provider = ap._infer_text_provider(
            configured_provider="anthropic",
            api_base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
        )

        self.assertEqual(provider, "anthropic")

    def test_infer_text_provider_detects_deepseek_and_openai(self) -> None:
        deepseek = ap._infer_text_provider(
            configured_provider="generic",
            api_base_url="https://api.deepseek.com",
            model="ignored",
        )
        openai = ap._infer_text_provider(
            configured_provider="default",
            api_base_url="https://api.openai.com/v1",
            model="ignored",
        )
        generic = ap._infer_text_provider(
            configured_provider="",
            api_base_url="https://example.com",
            model="custom-model",
        )

        self.assertEqual(deepseek, "deepseek")
        self.assertEqual(openai, "openai")
        self.assertEqual(generic, "generic")

    @patch.object(ap, "get_settings")
    def test_resolve_ai_target_uses_override_before_settings(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(ai_provider="generic")

        provider, base_url, api_key, model = ap._resolve_ai_target("anthropic")

        self.assertEqual(provider, "anthropic")
        self.assertEqual(base_url, "https://api.openai.com/v1")
        self.assertEqual(api_key, "test-key")
        self.assertEqual(model, "gpt-4o-mini")

    def test_parser_name_for_provider_variants(self) -> None:
        self.assertEqual(ap._parser_name_for_provider(""), "ai")
        self.assertEqual(ap._parser_name_for_provider("deepseek"), "ai_deepseek")
        self.assertEqual(ap._parser_name_for_provider("openai"), "ai_openai")
        self.assertEqual(ap._parser_name_for_provider("custom"), "ai_custom")


class RequestAndJsonHelperTests(AiParserTestCase):
    def test_build_request_body_uses_text_only_when_no_reply(self) -> None:
        body = ap._build_request_body("gpt-4o-mini", "hello world")

        self.assertEqual(body["model"], "gpt-4o-mini")
        self.assertEqual(body["messages"][1]["content"], "hello world")
        self.assertEqual(body["response_format"], {"type": "json_object"})

    def test_build_request_body_embeds_reply_context_when_present(self) -> None:
        body = ap._build_request_body("gpt-4o-mini", "current", reply_text="earlier")

        content = body["messages"][1]["content"]
        self.assertIn("[Referenced earlier message]", content)
        self.assertIn("earlier", content)
        self.assertIn("[Current message]", content)
        self.assertIn("current", content)

    @patch.object(ap, "get_settings")
    def test_resolve_timeout_seconds_has_floor(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(ai_timeout_seconds=0)

        self.assertEqual(ap._resolve_timeout_seconds(), 1.0)

    def test_get_http_client_creates_and_reuses_client(self) -> None:
        created = _DummyClient()

        with patch.object(ap.httpx, "AsyncClient", return_value=created) as factory:
            first = ap._get_http_client()
            second = ap._get_http_client()

        self.assertIs(first, created)
        self.assertIs(second, created)
        factory.assert_called_once()

    def test_get_http_client_recreates_closed_client(self) -> None:
        ap._http_client = _DummyClient(is_closed=True)
        created = _DummyClient()

        with patch.object(ap.httpx, "AsyncClient", return_value=created) as factory:
            resolved = ap._get_http_client()

        self.assertIs(resolved, created)
        factory.assert_called_once()

    def test_strip_code_fences_and_extract_json_content(self) -> None:
        fenced = "```json\n{\"a\": 1}\n```"
        with_think = "<think>secret</think>\n```json\n{\"b\": 2}\n```"
        embedded = "prefix {\"c\": 3} suffix"
        plain = "no json here"

        self.assertEqual(ap._strip_code_fences(fenced), '{"a": 1}')
        self.assertEqual(ap._extract_json_content(with_think), '{"b": 2}')
        self.assertEqual(ap._extract_json_content(embedded), '{"c": 3}')
        self.assertEqual(ap._extract_json_content(plain), "no json here")


class NormalizationHelperTests(AiParserTestCase):
    def test_normalize_bool(self) -> None:
        self.assertTrue(ap._normalize_bool(True))
        self.assertTrue(ap._normalize_bool("yes"))
        self.assertFalse(ap._normalize_bool(None))
        self.assertFalse(ap._normalize_bool("off"))

    def test_extract_number_variants(self) -> None:
        self.assertEqual(ap._extract_number(12), 12.0)
        self.assertEqual(ap._extract_number(["x", "13.5"]), 13.5)
        self.assertEqual(ap._extract_number("tp at 14.25"), 14.25)
        self.assertIsNone(ap._extract_number("abc"))

    def test_normalize_symbol_and_side(self) -> None:
        self.assertEqual(ap._normalize_symbol("btc/usdt"), "BTCUSDT")
        self.assertEqual(ap._normalize_symbol("eurusd"), "EURUSD")
        self.assertIsNone(ap._normalize_symbol(""))
        self.assertEqual(ap._normalize_side("买入"), "LONG")
        self.assertEqual(ap._normalize_side("sell"), "SHORT")
        self.assertIsNone(ap._normalize_side("flat"))

    def test_normalize_draft_signal_returns_none_when_not_trade_or_update_action(self) -> None:
        self.assertIsNone(ap._normalize_draft_signal({"should_trade": False}))
        self.assertIsNone(ap._normalize_draft_signal({"action": "UPDATE_SL", "should_trade": True}))

    def test_normalize_draft_signal_keeps_symbol_side_only_entry_candidate(self) -> None:
        draft = ap._normalize_draft_signal({"should_trade": True, "symbol": "btc", "side": "long"})

        assert draft is not None
        self.assertEqual(draft.symbol, "BTCUSDT")
        self.assertEqual(draft.side, "LONG")
        self.assertIsNone(draft.order_type)
        self.assertTrue(candidate_can_attempt_vision(draft))
        self.assertEqual(candidate_missing_fields(draft), ["order_type", "tp_levels", "sl"])

    def test_normalize_draft_signal_extracts_entry_range_tp_fallback_and_leverage(self) -> None:
        draft = ap._normalize_draft_signal(
            {
                "should_trade": True,
                "symbol": "btc",
                "side": "long",
                "entry_prices": ["100", "105"],
                "tp": "120",
                "sl": "95",
                "leverage": "12",
                "confidence": "0.91",
                "reason": "breakout",
            }
        )

        assert draft is not None
        self.assertEqual(draft.symbol, "BTCUSDT")
        self.assertEqual(draft.side, "LONG")
        self.assertIsNone(draft.order_type)
        self.assertEqual(draft.entry_price, 100.0)
        self.assertEqual(draft.entry_prices, [100.0, 105.0])
        self.assertEqual(draft.tp_levels, [120.0])
        self.assertEqual(draft.sl, 95.0)
        self.assertEqual(draft.leverage, 12)
        self.assertEqual(draft.parser_confidence, 0.91)
        self.assertEqual(draft.reason, "breakout")

class ParseSignalWithAiTests(AsyncAiParserTestCase):
    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_returns_disabled_when_parser_off(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(ai_parser_enabled=False)

        result = await ap.parse_signal_with_ai("hello")

        self.assertEqual(result["status"], "disabled")
        self.assertIsNone(result["parser_name"])

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_returns_error_when_credentials_missing(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(ai_api_key="", ai_model="")

        result = await ap.parse_signal_with_ai("hello")

        self.assertEqual(result["status"], "error")
        self.assertIn("provider credentials are missing", result["error_detail"])
        self.assertEqual(result["parser_name"], "ai_openai")

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_returns_error_when_request_fails(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings()
        client = _FakeAsyncClient(response=_FakeResponse(raise_error=RuntimeError("boom")))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("hello")

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_detail"], "boom")
        self.assertEqual(result["parser_name"], "ai_openai")

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_returns_error_for_invalid_json_response(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings()
        payload = {"choices": [{"message": {"content": "not json"}}]}
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("hello")

        self.assertEqual(result["status"], "error")
        self.assertTrue(result["error_detail"].startswith("invalid_json:"))

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_returns_entry_candidate_for_complete_signal(self, mock_settings) -> None:
        settings = _make_settings(ai_confidence_threshold=0.75)
        mock_settings.return_value = settings
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "should_trade": True,
                                "symbol": "btc",
                                "side": "long",
                                "entry_price": 100,
                                "tp_levels": [120, 130],
                                "sl": 90,
                                "confidence": 0.9,
                                "reason": "entry",
                            }
                        )
                    }
                }
            ]
        }
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("go long", reply_text="earlier context")

        self.assertEqual(result["status"], "entry_candidate")
        self.assertIsNone(result["signal"])
        self.assertEqual(result["draft_signal"]["symbol"], "BTCUSDT")
        self.assertEqual(result["draft_signal"]["parser_name"], "ai_openai")
        self.assertEqual(result["missing_fields"], [])
        self.assertEqual(result["parser_confidence"], 0.9)
        post_call = client.post_calls[0]
        self.assertEqual(post_call["url"], "https://api.openai.com/v1/chat/completions")
        self.assertEqual(post_call["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(post_call["timeout"], 30.0)
        self.assertIn("[Referenced earlier message]", post_call["json"]["messages"][1]["content"])

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_returns_low_confidence_for_complete_signal(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(ai_confidence_threshold=0.95)
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "should_trade": True,
                                "symbol": "btc",
                                "side": "long",
                                "entry_price": 100,
                                "tp_levels": [120],
                                "sl": 90,
                                "confidence": 0.5,
                            }
                        )
                    }
                }
            ]
        }
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("go long")

        self.assertEqual(result["status"], "low_confidence")
        self.assertIsNone(result["signal"])
        self.assertEqual(result["parser_confidence"], 0.5)
        self.assertIsNotNone(result["draft_signal"])

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_keeps_rr_ready_candidate_unfinalized(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(ai_confidence_threshold=0.75)
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "should_trade": True,
                                "symbol": "sol",
                                "side": "long",
                                "sl": 87.9,
                                "confidence": 0.92,
                            }
                        )
                    }
                }
            ]
        }
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("sol long")

        self.assertEqual(result["status"], "entry_candidate")
        self.assertEqual(result["missing_fields"], ["order_type", "tp_levels"])
        self.assertEqual(result["error_detail"], "missing_fields:order_type,tp_levels")
        self.assertEqual(result["parser_confidence"], 0.92)
        self.assertIsNone(result["signal"])
        self.assertEqual(result["draft_signal"]["sl"], 87.9)

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_returns_entry_candidate_for_symbol_side_only_draft(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(ai_confidence_threshold=0.75)
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "should_trade": True,
                                "symbol": "sol",
                                "side": "long",
                                "confidence": 0.92,
                            }
                        )
                    }
                }
            ]
        }
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("sol long")

        self.assertEqual(result["status"], "entry_candidate")
        self.assertEqual(result["missing_fields"], ["order_type", "tp_levels", "sl"])
        self.assertEqual(result["error_detail"], "missing_fields:order_type,tp_levels,sl")
        self.assertEqual(result["parser_confidence"], 0.92)
        self.assertEqual(result["draft_signal"]["symbol"], "SOLUSDT")
        self.assertEqual(result["draft_signal"]["side"], "LONG")
        self.assertNotIn("order_type", result["draft_signal"])

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_returns_low_confidence_for_partial_draft(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(ai_confidence_threshold=0.95)
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "should_trade": True,
                                "symbol": "sol",
                                "side": "long",
                                "sl": 87.9,
                                "confidence": 0.6,
                            }
                        )
                    }
                }
            ]
        }
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("sol long")

        self.assertEqual(result["status"], "low_confidence")
        self.assertEqual(result["missing_fields"], ["order_type", "tp_levels"])
        self.assertEqual(result["parser_confidence"], 0.6)
        self.assertIsNotNone(result["draft_signal"])

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_accepts_position_update(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(
            ai_provider="deepseek",
            ai_api_base_url="https://api.deepseek.com",
            ai_model="deepseek-chat",
            ai_confidence_threshold=0.75,
        )
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "should_trade": False,
                                "action": "UPDATE_SL",
                                "symbol": "eth",
                                "side": "short",
                                "new_sl": 2500,
                                "confidence": 0.91,
                                "reason": "protect",
                            }
                        )
                    }
                }
            ]
        }
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("move sl")

        self.assertEqual(result["status"], "position_update")
        self.assertEqual(result["position_update"]["new_sl"], 2500.0)
        self.assertEqual(result["position_update"]["parser_name"], "ai_deepseek")
        self.assertEqual(result["parser_name"], "ai_deepseek")

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_accepts_add_position_update(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(ai_confidence_threshold=0.75)
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "should_trade": False,
                                "action": "ADD_POSITION",
                                "symbol": "btc",
                                "side": "long",
                                "entry_price": 100,
                                "confidence": 0.9,
                                "reason": "dca",
                            }
                        )
                    }
                }
            ]
        }
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("add more btc")

        self.assertEqual(result["status"], "position_update")
        self.assertEqual(result["position_update"]["action"], "ADD_POSITION")
        self.assertEqual(result["position_update"]["entry_price"], 100.0)
        self.assertEqual(result["position_update"]["order_type"], "LIMIT")
        self.assertEqual(result["position_update"]["parser_name"], "ai_openai")

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_returns_low_confidence_for_position_update(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(ai_confidence_threshold=0.95)
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "should_trade": False,
                                "action": "CLOSE_PARTIAL",
                                "close_fraction": 0.3,
                                "confidence": 0.4,
                            }
                        )
                    }
                }
            ]
        }
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("close partial")

        self.assertEqual(result["status"], "low_confidence")
        self.assertEqual(result["parser_confidence"], 0.4)
        self.assertIsNone(result["position_update"])

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_skips_non_trade_message(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings()
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "should_trade": False,
                                "action": None,
                                "confidence": 0.99,
                                "reason": "market commentary",
                            }
                        )
                    }
                }
            ]
        }
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("just commentary")

        self.assertEqual(result["status"], "skip")
        self.assertEqual(result["parser_name"], "ai_openai")
        self.assertIsNone(result["signal"])
        self.assertIsNone(result["position_update"])

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_rules_first_tp1_and_move_sl_to_be(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(ai_confidence_threshold=0.75)

        with patch.object(ap, "_get_http_client", side_effect=AssertionError("llm should not be called")):
            result = await ap.parse_signal_with_ai("TP1 here and move the SL to BE")

        self.assertEqual(result["status"], "position_update")
        self.assertEqual(result["parser_name"], "rules")
        position_update = result["position_update"]
        assert position_update is not None
        self.assertEqual(position_update["action"], "SEMANTIC_UPDATE")
        self.assertEqual(position_update["parser_name"], "rules")
        self.assertEqual(
            [intent["intent"] for intent in position_update["semantic_intents"]],
            ["PARTIAL_TP", "MOVE_SL_TO_BE"],
        )
        self.assertEqual(position_update["semantic_intents"][0]["tp_level"], 1)
        self.assertTrue(position_update["semantic_intents"][1]["move_to_break_even"])
        self.assertNotIn("FULL_CLOSE", [intent["intent"] for intent in position_update["semantic_intents"]])

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_marks_uncertain_hard_close_for_human_review(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(
            ai_provider="deepseek",
            ai_api_base_url="https://api.deepseek.com",
            ai_model="deepseek-chat",
            ai_confidence_threshold=0.5,
        )
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "should_trade": False,
                                "action": "SEMANTIC_UPDATE",
                                "confidence": 0.85,
                                "reasoning_summary": "llm:uncertain_close",
                                "management_intents": [
                                    {
                                        "intent": "FULL_CLOSE",
                                        "confidence_score": 0.85,
                                        "priority": 1,
                                        "hard_override": True,
                                    }
                                ],
                            }
                        )
                    }
                }
            ]
        }
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("maybe close here")

        self.assertEqual(result["status"], "position_update")
        position_update = result["position_update"]
        assert position_update is not None
        self.assertEqual(position_update["action"], "SEMANTIC_UPDATE")
        self.assertTrue(position_update["requires_human_review"])
        self.assertEqual(position_update["semantic_intents"][0]["intent"], "FULL_CLOSE")
        self.assertEqual(result["parser_name"], "ai_deepseek")

    @patch.object(ap, "get_settings")
    async def test_parse_signal_with_ai_rejects_low_confidence_hard_close(self, mock_settings) -> None:
        mock_settings.return_value = _make_settings(
            ai_provider="deepseek",
            ai_api_base_url="https://api.deepseek.com",
            ai_model="deepseek-chat",
            ai_confidence_threshold=0.75,
        )
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "should_trade": False,
                                "action": "SEMANTIC_UPDATE",
                                "confidence": 0.6,
                                "management_intents": [
                                    {
                                        "intent": "FULL_CLOSE",
                                        "confidence_score": 0.6,
                                        "priority": 1,
                                        "hard_override": True,
                                    }
                                ],
                            }
                        )
                    }
                }
            ]
        }
        client = _FakeAsyncClient(response=_FakeResponse(json_payload=payload))

        with patch.object(ap, "_get_http_client", return_value=client):
            result = await ap.parse_signal_with_ai("maybe we are done here")

        self.assertEqual(result["status"], "low_confidence")
        self.assertEqual(result["parser_confidence"], 0.6)
        self.assertIsNone(result["position_update"])


if __name__ == "__main__":
    unittest.main()
