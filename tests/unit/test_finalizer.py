import unittest

from forwarder.draft_models import DraftEntrySignal
from forwarder.draft_models import ImageDetectedValue
from forwarder.draft_models import ImagePipelineResult
from forwarder.finalizer import finalize_draft_signal
from forwarder.finalizer import finalize_parser_result
from forwarder.orchestration_policy import candidate_missing_fields


def _draft(**overrides: object) -> DraftEntrySignal:
    defaults: dict[str, object] = {
        "symbol": "BTCUSDT",
        "side": "LONG",
        "parser_name": "ai",
        "parser_confidence": 0.91,
        "field_sources": {},
    }
    defaults.update(overrides)
    return DraftEntrySignal(**defaults)


def _ai_result(
    *,
    status: str = "entry_candidate",
    draft_signal: DraftEntrySignal | None = None,
    position_update: dict | None = None,
    parser_name: str = "ai",
    parser_confidence: float | None = 0.91,
    error_detail: str | None = None,
) -> dict[str, object]:
    return {
        "status": status,
        "signal": None,
        "position_update": position_update,
        "draft_signal": draft_signal.model_dump(exclude_none=True) if draft_signal is not None else None,
        "missing_fields": candidate_missing_fields(draft_signal) if draft_signal is not None else [],
        "error_detail": error_detail,
        "parser_confidence": parser_confidence,
        "parser_name": parser_name,
    }


def _vision_result(*candidates: DraftEntrySignal, **overrides: object) -> ImagePipelineResult:
    defaults: dict[str, object] = {
        "entry_candidates": list(candidates),
        "detected_values": [],
    }
    defaults.update(overrides)
    return ImagePipelineResult(**defaults)


class DraftSignalFinalizerTests(unittest.TestCase):
    def test_finalize_draft_signal_accepts_text_only_complete_candidate(self) -> None:
        draft = _draft(
            order_type="MARKET",
            tp_levels=[110.0],
            sl=90.0,
        )

        signal = finalize_draft_signal(draft)

        self.assertIsNotNone(signal)
        self.assertEqual(signal["symbol"], "BTCUSDT")
        self.assertEqual(signal["order_type"], "MARKET")
        self.assertEqual(signal["raw_signal_tp_levels"], [110.0])

    def test_finalize_draft_signal_inferrs_limit_from_entry_price(self) -> None:
        draft = _draft(
            order_type=None,
            entry_price=100.0,
            tp_levels=[110.0],
            sl=90.0,
        )

        signal = finalize_draft_signal(draft)

        self.assertIsNotNone(signal)
        self.assertEqual(signal["order_type"], "LIMIT")
        self.assertEqual(signal["entry_price"], 100.0)

    def test_finalize_draft_signal_rejects_when_order_type_evidence_is_insufficient(self) -> None:
        draft = _draft(
            order_type=None,
            sl=90.0,
        )

        signal = finalize_draft_signal(draft)

        self.assertIsNone(signal)


class ParserResultFinalizerTests(unittest.TestCase):
    def test_finalize_parser_result_accepts_text_only_candidate(self) -> None:
        draft = _draft(order_type="MARKET", sl=90.0, tp_levels=[110.0])

        result = finalize_parser_result(
            ai_result=_ai_result(draft_signal=draft),
            text_draft=draft,
            image_result=None,
            text="btc long at market",
            should_attempt_vision=False,
        )

        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.signal["order_type"], "MARKET")
        self.assertFalse(result.ocr_used)

    def test_finalize_parser_result_accepts_vision_only_candidate(self) -> None:
        candidate = _draft(
            parser_name="vision",
            field_sources={
                "symbol": "vision",
                "side": "vision",
                "entry_price": "vision",
                "tp_levels": "vision",
                "sl": "vision",
            },
            order_type=None,
            entry_price=100.0,
            tp_levels=[110.0],
            sl=90.0,
        )

        result = finalize_parser_result(
            ai_result=_ai_result(status="skip", draft_signal=None, parser_confidence=0.4, error_detail="no_trade"),
            text_draft=None,
            image_result=_vision_result(candidate),
            text="chart only",
            should_attempt_vision=True,
        )

        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.signal["order_type"], "LIMIT")
        self.assertEqual(result.signal["parser_name"], "vision")
        self.assertTrue(result.ocr_used)

    def test_finalize_parser_result_accepts_consistent_text_and_vision_merge(self) -> None:
        text_draft = _draft(
            symbol="ETHUSDT",
            side="LONG",
            order_type=None,
            sl=None,
            tp_levels=[],
            field_sources={"symbol": "text", "side": "text"},
        )
        vision_candidate = _draft(
            symbol="ETHUSDT",
            side="LONG",
            order_type="LIMIT",
            entry_price=100.0,
            tp_levels=[112.0],
            sl=95.0,
            parser_name="vision",
            field_sources={
                "symbol": "vision",
                "side": "vision",
                "order_type": "vision",
                "entry_price": "vision",
                "tp_levels": "vision",
                "sl": "vision",
            },
        )

        result = finalize_parser_result(
            ai_result=_ai_result(draft_signal=text_draft),
            text_draft=text_draft,
            image_result=_vision_result(vision_candidate),
            text="eth long",
            should_attempt_vision=True,
        )

        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.signal["symbol"], "ETHUSDT")
        self.assertEqual(result.signal["order_type"], "LIMIT")
        self.assertEqual(result.ocr_fields_filled, ["order_type", "entry_price", "sl", "tp_levels"])

    def test_finalize_parser_result_rejects_symbol_conflict(self) -> None:
        text_draft = _draft(
            symbol="SOLUSDT",
            side="LONG",
            order_type="MARKET",
            field_sources={"symbol": "text", "side": "text", "order_type": "text"},
        )
        image_result = _vision_result(symbol="BTCUSDT")

        result = finalize_parser_result(
            ai_result=_ai_result(draft_signal=text_draft),
            text_draft=text_draft,
            image_result=image_result,
            text="sol long",
            should_attempt_vision=True,
        )

        self.assertEqual(result.status, "skip")
        self.assertEqual(result.error_detail, "ocr_conflict:symbol_mismatch:BTCUSDT")

    def test_finalize_parser_result_keeps_incomplete_entry_when_order_type_is_unresolved(self) -> None:
        draft = _draft(
            order_type=None,
            sl=90.0,
            tp_levels=[],
        )

        result = finalize_parser_result(
            ai_result=_ai_result(draft_signal=draft),
            text_draft=draft,
            image_result=None,
            text="btc long",
            should_attempt_vision=False,
        )

        self.assertEqual(result.status, "incomplete_entry")
        self.assertEqual(result.missing_fields, ["order_type", "tp_levels"])
        self.assertIsNone(result.signal)

    def test_finalize_parser_result_rejects_rr_entry_sl_conflict_without_tp_levels(self) -> None:
        draft = _draft(
            order_type="LIMIT",
            entry_price=100.0,
            sl=110.0,
            tp_levels=[],
        )

        result = finalize_parser_result(
            ai_result=_ai_result(draft_signal=draft),
            text_draft=draft,
            image_result=None,
            text="btc long 100 sl 110",
            should_attempt_vision=False,
        )

        self.assertEqual(result.status, "skip")
        self.assertEqual(result.error_detail, "ocr_conflict:expected entry > sl")
        self.assertIsNone(result.signal)

    def test_finalize_parser_result_bypasses_accepted_gate_for_position_updates(self) -> None:
        result = finalize_parser_result(
            ai_result=_ai_result(
                status="position_update",
                position_update={"action": "UPDATE_SL", "symbol": "BTCUSDT"},
                draft_signal=None,
            ),
            text_draft=None,
            image_result=_vision_result(
                detected_values=[
                    ImageDetectedValue(
                        field_name="sl",
                        value=90.0,
                        confidence=1.0,
                        source_kind="vision",
                    )
                ]
            ),
            text="move sl",
            should_attempt_vision=False,
        )

        self.assertEqual(result.status, "position_update")
        self.assertEqual(result.position_update, {"action": "UPDATE_SL", "symbol": "BTCUSDT"})
        self.assertIsNone(result.signal)


if __name__ == "__main__":
    unittest.main()
