import types
import unittest
from unittest.mock import AsyncMock
from unittest.mock import patch

from forwarder.draft_models import DraftEntrySignal
from forwarder.draft_models import ImageCandidate
from forwarder.draft_models import ImageDetectedValue
from forwarder.draft_models import ImagePipelineResult
from forwarder.draft_models import ParseContext
from forwarder.parser import parse_signal_result


def _settings() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        vision_min_confidence=0.75,
        is_vision_enabled_for_trader=lambda trader_id: True,
    )


def _draft(**overrides: object) -> DraftEntrySignal:
    defaults: dict[str, object] = {
        "symbol": "SOLUSDT",
        "side": "LONG",
        "parser_name": "ai",
        "parser_confidence": 0.91,
    }
    defaults.update(overrides)
    return DraftEntrySignal(**defaults)


def _detected(
    field_name: str,
    value: float,
    *,
    confidence: float = 1.0,
    source_kind: str = "vision",
) -> ImageDetectedValue:
    return ImageDetectedValue(
        field_name=field_name,
        value=value,
        confidence=confidence,
        source_kind=source_kind,
    )


class ParseSignalResultTests(unittest.IsolatedAsyncioTestCase):
    async def test_parse_signal_result_does_not_use_vision_entry_fallback_for_blank_text_image_only_message(self) -> None:
        ai_result = {
            "status": "skip",
            "signal": None,
            "position_update": None,
            "draft_signal": None,
            "missing_fields": [],
            "error_detail": None,
            "parser_confidence": None,
            "parser_name": "ai",
        }

        with patch("forwarder.parser.get_settings", return_value=_settings()), patch(
            "forwarder.parser.parse_signal_with_ai",
            AsyncMock(return_value=ai_result),
        ), patch(
            "forwarder.vision_pipeline.run_vision_pipeline",
            AsyncMock(),
        ) as run_vision:
            result = await parse_signal_result(
                ParseContext(
                    text="   ",
                    attachments=[ImageCandidate(url="https://example.com/fet.png", filename="fet.png")],
                )
            )

        self.assertEqual(result.status, "skip")
        self.assertIsNone(result.signal)
        self.assertFalse(result.ocr_used)
        run_vision.assert_not_awaited()

    async def test_parse_signal_result_skips_vision_for_rr_ready_entry(self) -> None:
        ai_result = {
            "status": "entry_candidate",
            "signal": None,
            "position_update": None,
            "draft_signal": {
                "symbol": "SOLUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "sl": 87.9,
                "parser_confidence": 0.92,
                "parser_name": "ai",
            },
            "missing_fields": ["tp_levels"],
            "error_detail": "missing_fields:tp_levels",
            "parser_confidence": 0.92,
            "parser_name": "ai",
        }

        with patch("forwarder.parser.get_settings", return_value=_settings()), patch(
            "forwarder.parser.parse_signal_with_ai",
            AsyncMock(return_value=ai_result),
        ), patch(
            "forwarder.vision_pipeline.run_vision_pipeline",
            AsyncMock(return_value=ImagePipelineResult(error_detail="vision_no_useful_fields")),
        ) as run_vision:
            result = await parse_signal_result(
                ParseContext(
                    text="Longing SOL here at CMP",
                    attachments=[ImageCandidate(url="https://example.com/sol.png", filename="sol.png")],
                )
            )

        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.signal["tp_plan_mode"], "rr")
        self.assertFalse(result.ocr_used)
        run_vision.assert_not_awaited()

    async def test_parse_signal_result_keeps_position_updates_text_first(self) -> None:
        ai_result = {
            "status": "position_update",
            "signal": None,
            "position_update": {
                "symbol": "SOLUSDT",
                "side": "LONG",
                "action": "ADD_POSITION",
            },
            "draft_signal": None,
            "missing_fields": [],
            "error_detail": None,
            "parser_confidence": 0.79,
            "parser_name": "ai",
        }

        with patch("forwarder.parser.parse_signal_with_ai", AsyncMock(return_value=ai_result)), patch(
            "forwarder.vision_pipeline.run_vision_pipeline",
            AsyncMock(),
        ) as run_vision:
            result = await parse_signal_result(
                ParseContext(
                    text="SOL 0.5% I will add lower",
                    attachments=[ImageCandidate(url="https://example.com/sol.png", filename="sol.png")],
                )
            )

        self.assertEqual(result.status, "position_update")
        self.assertEqual(result.position_update["action"], "ADD_POSITION")
        run_vision.assert_not_awaited()

    async def test_parse_signal_result_merges_text_and_vision_through_finalizer(self) -> None:
        ai_result = {
            "status": "entry_candidate",
            "signal": None,
            "position_update": None,
            "draft_signal": {
                "symbol": "SOLUSDT",
                "side": "LONG",
                "order_type": "LIMIT",
                "parser_confidence": 0.92,
                "parser_name": "ai",
                "field_sources": {
                    "symbol": "text",
                    "side": "text",
                    "order_type": "text",
                },
            },
            "missing_fields": ["entry_price", "tp_levels", "sl"],
            "error_detail": "missing_fields:entry_price,tp_levels,sl",
            "parser_confidence": 0.92,
            "parser_name": "ai",
        }
        vision_result = ImagePipelineResult(
            detected_values=[
                _detected("current_price", 100.0, confidence=0.95),
                _detected("sl", 95.0, confidence=0.91),
                _detected("tp_levels", 108.0, confidence=0.93),
                _detected("tp_levels", 112.0, confidence=0.94),
            ],
            current_price=100.0,
            sl=95.0,
            tp_levels=[108.0, 112.0],
        )

        with patch("forwarder.parser.get_settings", return_value=_settings()), patch(
            "forwarder.parser.parse_signal_with_ai",
            AsyncMock(return_value=ai_result),
        ), patch(
            "forwarder.vision_pipeline.run_vision_pipeline",
            AsyncMock(return_value=vision_result),
        ):
            result = await parse_signal_result(
                ParseContext(
                    text="SOL long limit",
                    attachments=[ImageCandidate(url="https://example.com/sol.png", filename="sol.png")],
                )
            )

        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.signal["symbol"], "SOLUSDT")
        self.assertEqual(result.signal["order_type"], "LIMIT")
        self.assertEqual(result.signal["entry_price"], 100.0)
        self.assertEqual(result.signal["raw_signal_tp_levels"], [108.0, 112.0])
        self.assertEqual(result.signal["sl"], 95.0)
        self.assertTrue(result.ocr_used)
        self.assertEqual(result.ocr_fields_filled, ["sl", "entry_price", "tp_levels"])

    async def test_parse_signal_result_rejects_symbol_conflict_from_vision(self) -> None:
        ai_result = {
            "status": "entry_candidate",
            "signal": None,
            "position_update": None,
            "draft_signal": {
                "symbol": "SOLUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "parser_confidence": 0.92,
                "parser_name": "ai",
                "field_sources": {"symbol": "text", "side": "text", "order_type": "text"},
            },
            "missing_fields": ["tp_levels", "sl"],
            "error_detail": "missing_fields:tp_levels,sl",
            "parser_confidence": 0.92,
            "parser_name": "ai",
        }
        vision_result = ImagePipelineResult(
            symbol="BTCUSDT",
            entry_candidates=[
                _draft(
                    symbol="BTCUSDT",
                    side="LONG",
                    order_type="LIMIT",
                    entry_price=100.0,
                    sl=95.0,
                    tp_levels=[108.0],
                    parser_name="vision",
                    field_sources={
                        "symbol": "vision",
                        "side": "vision",
                        "order_type": "vision",
                        "entry_price": "vision",
                        "sl": "vision",
                        "tp_levels": "vision",
                    },
                )
            ],
        )

        with patch("forwarder.parser.get_settings", return_value=_settings()), patch(
            "forwarder.parser.parse_signal_with_ai",
            AsyncMock(return_value=ai_result),
        ), patch(
            "forwarder.vision_pipeline.run_vision_pipeline",
            AsyncMock(return_value=vision_result),
        ):
            result = await parse_signal_result(
                ParseContext(
                    text="SOL long",
                    attachments=[ImageCandidate(url="https://example.com/sol.png", filename="sol.png")],
                )
            )

        self.assertEqual(result.status, "skip")
        self.assertEqual(result.error_detail, "ocr_conflict:symbol_mismatch:BTCUSDT")


if __name__ == "__main__":
    unittest.main()
