import unittest

from forwarder.draft_models import DraftEntrySignal
from forwarder.draft_models import ImageCandidate
from forwarder.draft_models import ImageDetectedValue
from forwarder.draft_models import ImagePipelineResult
from forwarder.draft_models import _normalize_order_type
from forwarder.draft_models import _normalize_side
from forwarder.draft_models import _normalize_symbol
from forwarder.draft_models import _number_list
from forwarder.draft_models import _rescale_abbreviated_price
from forwarder.draft_models import filter_image_candidates
from forwarder.finalizer import finalize_draft_signal
from forwarder.orchestration_policy import candidate_can_attempt_vision
from forwarder.orchestration_policy import candidate_execution_missing_fields
from forwarder.orchestration_policy import candidate_is_complete
from forwarder.orchestration_policy import candidate_is_rr_ready
from forwarder.orchestration_policy import candidate_missing_fields
from forwarder.orchestration_policy import candidate_optional_rr_fields
from forwarder.orchestration_policy import candidate_priority_vision_fields
from forwarder.orchestration_policy import candidate_vision_missing_fields


class DraftModelHelperTests(unittest.TestCase):
    def test_normalize_symbol_handles_none_empty_forex_and_default_quote(self) -> None:
        self.assertIsNone(_normalize_symbol(None))
        self.assertIsNone(_normalize_symbol(" / - "))
        self.assertEqual(_normalize_symbol("ethusdt"), "ETHUSDT")
        self.assertEqual(_normalize_symbol("xau/usd"), "XAUUSD")
        self.assertEqual(_normalize_symbol("btc"), "BTCUSDT")

    def test_normalize_side_accepts_long_short_and_unknown_values(self) -> None:
        self.assertIsNone(_normalize_side(None))
        self.assertEqual(_normalize_side("buy"), "LONG")
        self.assertEqual(_normalize_side("做空"), "SHORT")
        self.assertIsNone(_normalize_side("hedge"))

    def test_normalize_order_type_accepts_market_limit_and_unknown_values(self) -> None:
        self.assertIsNone(_normalize_order_type(None))
        self.assertEqual(_normalize_order_type("市价"), "MARKET")
        self.assertEqual(_normalize_order_type("limit"), "LIMIT")
        self.assertIsNone(_normalize_order_type("post_only"))

    def test_number_list_handles_scalars_nested_lists_and_invalid_values(self) -> None:
        self.assertEqual(_number_list("12.5"), [12.5])
        self.assertEqual(_number_list([1, "2", [3.5, "bad"]]), [1.0, 2.0, 3.5])
        self.assertEqual(_number_list(object()), [])

    def test_rescale_abbreviated_price_handles_guard_passthrough_and_scaling(self) -> None:
        self.assertEqual(_rescale_abbreviated_price(0, 74200), 0)
        self.assertEqual(_rescale_abbreviated_price(7800, 74200), 7800)
        self.assertEqual(_rescale_abbreviated_price(78, 74200), 78000)


class DraftEntrySignalTests(unittest.TestCase):
    def test_normalizes_entry_tp_without_defaulting_order_type(self) -> None:
        draft = DraftEntrySignal(
            symbol="btc",
            side="LONG",
            order_type=None,
            entry_prices=["74200"],
            tp=78,
            sl=70,
            leverage="12",
            parser_confidence="0.83",
        )

        self.assertEqual(draft.symbol, "BTCUSDT")
        self.assertEqual(draft.entry_price, 74200.0)
        self.assertEqual(draft.entry_prices, [74200.0])
        self.assertEqual(draft.tp_levels, [78000.0])
        self.assertEqual(draft.tp, 78000.0)
        self.assertEqual(draft.sl, 70000.0)
        self.assertIsNone(draft.order_type)
        self.assertEqual(draft.leverage, 12)
        self.assertEqual(draft.parser_confidence, 0.83)

    def test_normalizes_short_signal_and_sorts_take_profit_descending(self) -> None:
        draft = DraftEntrySignal(
            symbol="eth",
            side="做空",
            entry_price=100,
            tp_levels=[90, 95, 92],
            sl=110,
        )

        self.assertEqual(draft.side, "SHORT")
        self.assertIsNone(draft.order_type)
        self.assertEqual(draft.tp_levels, [95.0, 92.0, 90.0])
        self.assertEqual(draft.tp, 90.0)

    def test_deduplicates_non_positive_take_profit_levels(self) -> None:
        draft = DraftEntrySignal(
            symbol="sol",
            side="LONG",
            entry_price=100,
            tp_levels=[0, 120, 120, -5, 130],
            sl=90,
        )

        self.assertEqual(draft.tp_levels, [120.0, 130.0])
        self.assertEqual(draft.tp, 130.0)

    def test_keeps_order_type_unset_without_explicit_evidence(self) -> None:
        draft = DraftEntrySignal(
            symbol="btc",
            side="LONG",
            tp_levels=[110],
            sl=90,
        )

        self.assertIsNone(draft.order_type)
        self.assertIsNone(draft.entry_price)

    def test_missing_fields_reports_all_required_limit_fields(self) -> None:
        draft = DraftEntrySignal(symbol=None, side=None, tp_levels=[], sl=None)
        draft.order_type = None
        draft.entry_price = None

        self.assertEqual(
            candidate_missing_fields(draft),
            ["symbol", "side", "order_type", "tp_levels", "sl"],
        )

        draft.order_type = "LIMIT"
        self.assertEqual(
            candidate_missing_fields(draft),
            ["symbol", "side", "tp_levels", "sl", "entry_price"],
        )

    def test_partial_candidate_requires_execution_clues_but_vision_can_start_from_symbol_side(self) -> None:
        self.assertFalse(candidate_can_attempt_vision(DraftEntrySignal(symbol=None, side="LONG", sl=90)))

        symbol_side_only = DraftEntrySignal(symbol="btc", side="LONG")
        self.assertTrue(candidate_can_attempt_vision(symbol_side_only))
        self.assertEqual(candidate_execution_missing_fields(symbol_side_only), ["order_type", "sl"])
        self.assertEqual(candidate_priority_vision_fields(symbol_side_only), ["sl"])
        self.assertEqual(candidate_optional_rr_fields(symbol_side_only), ["tp_levels"])
        self.assertEqual(candidate_vision_missing_fields(symbol_side_only), ["tp_levels", "sl"])

        draft = DraftEntrySignal(
            symbol="btc",
            side="LONG",
            order_type="LIMIT",
            entry_price=100,
            sl=90,
        )

        self.assertTrue(candidate_is_rr_ready(draft))
        self.assertFalse(candidate_can_attempt_vision(draft))

    def test_complete_signal_is_not_partial_and_does_not_attempt_vision(self) -> None:
        draft = DraftEntrySignal(
            symbol="btc",
            side="LONG",
            order_type="LIMIT",
            entry_price=100,
            tp_levels=[110, 120],
            sl=90,
        )

        self.assertTrue(candidate_is_complete(draft))
        self.assertFalse(candidate_can_attempt_vision(draft))

    def test_finalize_draft_signal_builds_rr_payload_when_entry_and_stop_are_present(self) -> None:
        rr_ready = DraftEntrySignal(
            symbol="btc",
            side="LONG",
            order_type="LIMIT",
            entry_price=100,
            sl=90,
        )
        self.assertEqual(
            finalize_draft_signal(rr_ready),
            {
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "LIMIT",
                "entry_price": 100.0,
                "entry_prices": [100.0],
                "tp_plan_mode": "rr",
                "tp": None,
                "tp_levels": [],
                "raw_signal_tp_levels": [],
                "sl": 90.0,
                "parser_name": "ai",
                "parser_confidence": 0.0,
            },
        )

    def test_finalize_draft_signal_keeps_leverage_for_complete_signal(self) -> None:
        complete = DraftEntrySignal(
            symbol="btc",
            side="LONG",
            order_type="LIMIT",
            entry_price=100,
            tp_levels=[110, 120],
            sl=90,
            leverage=8,
            parser_confidence=None,
        )

        self.assertEqual(
            finalize_draft_signal(complete),
            {
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "LIMIT",
                "entry_price": 100.0,
                "entry_prices": [100.0],
                "tp_plan_mode": "rr",
                "tp": None,
                "tp_levels": [],
                "raw_signal_tp_levels": [110.0, 120.0],
                "sl": 90.0,
                "leverage": 8,
                "parser_name": "ai",
                "parser_confidence": 0.0,
            },
        )



class DraftVisionModelTests(unittest.TestCase):
    def test_image_detected_value_defaults_raw_text(self) -> None:
        detected = ImageDetectedValue(
            field_name="tp_levels",
            value=120,
            confidence=0.91,
            source_kind="vision",
        )

        self.assertEqual(detected.raw_text, "")

    def test_image_pipeline_result_reports_useful_fields(self) -> None:
        self.assertFalse(ImagePipelineResult().has_useful_fields())
        self.assertTrue(ImagePipelineResult(sl=90).has_useful_fields())

    def test_filter_image_candidates_respects_supported_types_and_max_count(self) -> None:
        attachments = [
            ImageCandidate(
                url="https://example.com/chart.png",
                filename="chart.txt",
                content_type="image/png",
            ),
            ImageCandidate(
                url="https://example.com/notes.pdf",
                filename="notes.pdf",
                content_type="application/pdf",
            ),
            ImageCandidate(
                url="https://example.com/chart2.jpeg",
                filename="chart2.jpeg",
                content_type="application/octet-stream",
            ),
        ]

        filtered = filter_image_candidates(attachments, max_count=1)

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].url, "https://example.com/chart.png")

        filtered = filter_image_candidates(attachments, max_count=3)
        self.assertEqual(
            [candidate.url for candidate in filtered],
            [
                "https://example.com/chart.png",
                "https://example.com/chart2.jpeg",
            ],
        )


if __name__ == "__main__":
    unittest.main()
