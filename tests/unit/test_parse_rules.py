import types
import unittest

from forwarder.parse_rules import build_candidate_dedupe_key
from forwarder.parse_rules import coerce_first_float
from forwarder.parse_rules import coerce_float_list
from forwarder.parse_rules import dedupe_candidates
from forwarder.parse_rules import dedupe_price_levels
from forwarder.parse_rules import extract_first_number
from forwarder.parse_rules import extract_number_list
from forwarder.parse_rules import filter_take_profit_levels
from forwarder.parse_rules import normalize_entry_bounds
from forwarder.parse_rules import normalize_side_token
from forwarder.parse_rules import normalize_symbol_token
from forwarder.parse_rules import normalize_take_profit_levels
from forwarder.parse_rules import positive_float
from forwarder.parse_rules import price_level_tolerance
from forwarder.parse_rules import price_levels_close
from forwarder.parse_rules import recognize_order_type


def _candidate(**overrides: object) -> types.SimpleNamespace:
    defaults: dict[str, object] = {
        "symbol": "BTCUSDT",
        "side": "LONG",
        "order_type": "LIMIT",
        "entry_price": 100.0,
        "sl": 90.0,
        "tp_levels": [110.0, 120.0],
    }
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


class ParseRulesNormalizationTests(unittest.TestCase):
    def test_normalize_symbol_token_supports_default_and_strict_min_length(self) -> None:
        self.assertEqual(normalize_symbol_token("btc/usdt"), "BTCUSDT")
        self.assertEqual(normalize_symbol_token("xau/usd"), "XAUUSD")
        self.assertEqual(normalize_symbol_token("btc"), "BTCUSDT")
        self.assertIsNone(normalize_symbol_token("ab", min_length=3))

    def test_normalize_side_token_and_recognize_order_type(self) -> None:
        self.assertEqual(normalize_side_token("buy"), "LONG")
        self.assertEqual(normalize_side_token("sell"), "SHORT")
        self.assertIsNone(normalize_side_token("flat"))
        self.assertEqual(recognize_order_type("cmp"), "MARKET")
        self.assertEqual(recognize_order_type("limit"), "LIMIT")
        self.assertIsNone(recognize_order_type("post_only"))

    def test_coerce_float_helpers_preserve_scalar_and_nested_list_behavior(self) -> None:
        self.assertEqual(coerce_float_list([1, "2", [3.5, "bad"]]), [1.0, 2.0, 3.5])
        self.assertEqual(coerce_float_list("12.5"), [12.5])
        self.assertIsNone(coerce_first_float("bad"))
        self.assertEqual(coerce_first_float(["bad", 7]), 7.0)

    def test_extract_number_helpers_preserve_regex_based_extraction(self) -> None:
        self.assertEqual(extract_first_number("tp at 14.25"), 14.25)
        self.assertEqual(extract_first_number(["x", "13.5"]), 13.5)
        self.assertIsNone(extract_first_number("abc"))
        self.assertEqual(extract_number_list(["12", ["13.5", "tp14"], None, ""]), [12.0, 13.5, 14.0])

    def test_normalize_entry_bounds_and_take_profit_levels(self) -> None:
        self.assertEqual(
            normalize_entry_bounds(entry_prices=["100", "105"], entry_price=None),
            (100.0, [100.0, 105.0]),
        )
        self.assertEqual(
            normalize_entry_bounds(entry_prices=None, entry_price="entry 99.5"),
            (99.5, [99.5]),
        )
        self.assertEqual(
            normalize_take_profit_levels(tp_levels=["110", "115"], tp=None),
            (None, [110.0, 115.0]),
        )
        self.assertEqual(
            normalize_take_profit_levels(tp_levels=None, tp="120"),
            (120.0, [120.0]),
        )


class ParseRulesPriceTests(unittest.TestCase):
    def test_positive_float_and_dedupe_price_levels(self) -> None:
        self.assertEqual(positive_float("12.5"), 12.5)
        self.assertIsNone(positive_float(0))
        self.assertIsNone(positive_float("bad"))
        self.assertEqual(dedupe_price_levels([0, 120, 120, -5, 130]), [120.0, 130.0])

    def test_price_level_tolerance_and_closeness(self) -> None:
        self.assertEqual(price_level_tolerance(None), 1e-6)
        self.assertTrue(price_levels_close(100.0, 100.02))
        self.assertFalse(price_levels_close(100.0, 100.5))

    def test_filter_take_profit_levels_applies_side_constraints(self) -> None:
        self.assertEqual(filter_take_profit_levels([90.0, 105.0, 110.0], 100.0, "LONG"), [105.0, 110.0])
        self.assertEqual(filter_take_profit_levels([90.0, 95.0, 110.0], 100.0, "SHORT"), [95.0, 90.0])
        self.assertEqual(filter_take_profit_levels([90.0, 105.0], 100.0, None), [90.0, 105.0])


class ParseRulesCandidateTests(unittest.TestCase):
    def test_build_candidate_dedupe_key_uses_core_trade_shape(self) -> None:
        left = _candidate(tp_levels=[110.0, 120.0])
        right = _candidate(tp_levels=[110.0, 120.0])
        self.assertEqual(build_candidate_dedupe_key(left), build_candidate_dedupe_key(right))

    def test_dedupe_candidates_removes_equivalent_entries(self) -> None:
        candidates = [
            _candidate(),
            _candidate(),
            _candidate(side="SHORT", sl=110.0, tp_levels=[95.0]),
        ]
        deduped = dedupe_candidates(candidates)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0].side, "LONG")
        self.assertEqual(deduped[1].side, "SHORT")


if __name__ == "__main__":
    unittest.main()
