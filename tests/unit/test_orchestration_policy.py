import types
import unittest

from forwarder.draft_models import DraftEntrySignal
from forwarder.draft_models import ImageCandidate
from forwarder.draft_models import ParseContext
from forwarder.orchestration_policy import candidate_can_attempt_vision
from forwarder.orchestration_policy import extract_stop_price_candidate
from forwarder.orchestration_policy import normalize_conditional_stop_loss_text
from forwarder.orchestration_policy import normalize_unfinalized_status
from forwarder.orchestration_policy import resolution_error_status
from forwarder.orchestration_policy import should_attempt_vision_completion
from forwarder.orchestration_policy import should_skip_image_entry_fallback


def _settings() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        is_vision_enabled_for_trader=lambda trader_id: True,
    )


class MessagePolicyTests(unittest.TestCase):
    def test_extract_stop_price_candidate_returns_none_when_only_timeframe_exists(self) -> None:
        self.assertIsNone(extract_stop_price_candidate("4h close below support"))

    def test_normalize_conditional_stop_loss_extracts_numeric_stop(self) -> None:
        normalized = normalize_conditional_stop_loss_text("SL: 4h closed below 0.106")
        self.assertEqual(normalized, "SL: 0.106")

    def test_should_skip_image_entry_fallback_detects_management_message(self) -> None:
        self.assertTrue(should_skip_image_entry_fallback("Trade closed: 100%"))

    def test_should_skip_image_entry_fallback_detects_placed_stops_reply(self) -> None:
        self.assertTrue(should_skip_image_entry_fallback("Placed stops here, protect the rest"))

    def test_should_skip_image_entry_fallback_allows_explicit_reentry(self) -> None:
        self.assertFalse(should_skip_image_entry_fallback("TP hit but re-entry now on retest"))


class VisionEscalationPolicyTests(unittest.TestCase):
    def test_should_attempt_vision_when_low_confidence_text_candidate_has_chart(self) -> None:
        draft_signal = DraftEntrySignal(symbol="SOLUSDT", side="LONG", parser_name="ai", parser_confidence=0.52)
        context = ParseContext(
            text="SOL long",
            attachments=[ImageCandidate(url="https://example.com/sol.png", filename="sol.png")],
        )

        should_attempt = should_attempt_vision_completion(
            draft_signal=draft_signal,
            parse_context=context,
            status="low_confidence",
            message_text="SOL long",
            settings=_settings(),
        )

        self.assertTrue(candidate_can_attempt_vision(draft_signal))
        self.assertTrue(should_attempt)

    def test_should_not_attempt_vision_for_rr_ready_text_candidate(self) -> None:
        draft_signal = DraftEntrySignal(
            symbol="SOLUSDT",
            side="LONG",
            order_type="MARKET",
            sl=87.9,
            parser_name="ai",
            parser_confidence=0.92,
        )
        context = ParseContext(
            text="Longing SOL here at CMP",
            attachments=[ImageCandidate(url="https://example.com/sol.png", filename="sol.png")],
        )

        should_attempt = should_attempt_vision_completion(
            draft_signal=draft_signal,
            parse_context=context,
            status="entry_candidate",
            message_text=context.text,
            settings=_settings(),
        )

        self.assertFalse(should_attempt)

    def test_should_not_attempt_vision_for_position_update(self) -> None:
        context = ParseContext(
            text="Move SL to breakeven",
            attachments=[ImageCandidate(url="https://example.com/sol.png", filename="sol.png")],
        )

        should_attempt = should_attempt_vision_completion(
            draft_signal=None,
            parse_context=context,
            status="position_update",
            message_text=context.text,
            settings=_settings(),
        )

        self.assertFalse(should_attempt)


class ResultRoutingPolicyTests(unittest.TestCase):
    def test_resolution_error_status_routes_conflicts_to_skip(self) -> None:
        self.assertEqual(resolution_error_status("ocr_conflict:symbol_mismatch:BTCUSDT"), "skip")

    def test_resolution_error_status_routes_other_errors_to_incomplete_entry(self) -> None:
        self.assertEqual(resolution_error_status("missing_fields:sl"), "incomplete_entry")

    def test_normalize_unfinalized_status_preserves_terminal_status(self) -> None:
        self.assertEqual(normalize_unfinalized_status("low_confidence"), "low_confidence")
        self.assertEqual(normalize_unfinalized_status("skip"), "skip")

    def test_normalize_unfinalized_status_normalizes_non_terminal_status(self) -> None:
        self.assertEqual(normalize_unfinalized_status("entry_candidate"), "incomplete_entry")
        self.assertEqual(normalize_unfinalized_status("accepted"), "incomplete_entry")


if __name__ == "__main__":
    unittest.main()
