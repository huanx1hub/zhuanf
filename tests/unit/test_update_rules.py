import unittest

from forwarder.update_rules import normalize_position_update
from forwarder.update_rules import resolve_update_order_type


class UpdateRulesTests(unittest.TestCase):
    def test_resolve_update_order_type_is_explicit_for_add_position(self) -> None:
        self.assertEqual(
            resolve_update_order_type(action="ADD_POSITION", raw_order_type=None, entry_price=100.0),
            "LIMIT",
        )
        self.assertEqual(
            resolve_update_order_type(action="ADD_POSITION", raw_order_type=None, entry_price=None),
            "MARKET",
        )
        self.assertEqual(
            resolve_update_order_type(action="ADD_POSITION", raw_order_type="limit", entry_price=None),
            "LIMIT",
        )

    def test_normalize_position_update_update_tp(self) -> None:
        result = normalize_position_update(
            {
                "action": "update_tp",
                "symbol": "btc",
                "side": "long",
                "new_tp": "101.5",
                "confidence": "0.9",
                "reason": "tp move",
            }
        )

        self.assertEqual(
            result,
            {
                "action": "UPDATE_TP",
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "entry_price": None,
                "entry_prices": [],
                "tp": None,
                "tp_levels": [],
                "sl": None,
                "leverage": None,
                "confidence": 0.9,
                "confidence_score": 0.9,
                "reason": "tp move",
                "new_tp": 101.5,
                "new_tp_levels": [101.5],
            },
        )

    def test_normalize_position_update_add_position_keeps_execution_fields(self) -> None:
        result = normalize_position_update(
            {
                "action": "add_position",
                "symbol": "btc",
                "side": "long",
                "order_type": "limit",
                "entry_prices": ["100", "102"],
                "tp_levels": ["110", "115"],
                "sl": "95",
                "leverage": "10",
                "confidence": "0.88",
                "reason": "dca",
            }
        )

        self.assertEqual(
            result,
            {
                "action": "ADD_POSITION",
                "symbol": "BTCUSDT",
                "side": "LONG",
                "order_type": "LIMIT",
                "entry_price": 100.0,
                "entry_prices": [100.0, 102.0],
                "tp": None,
                "tp_levels": [110.0, 115.0],
                "sl": 95.0,
                "leverage": 10,
                "confidence": 0.88,
                "confidence_score": 0.88,
                "reason": "dca",
            },
        )

    def test_normalize_position_update_update_sl_and_close_partial(self) -> None:
        update_sl = normalize_position_update(
            {"action": "UPDATE_SL", "new_sl": "95.5", "symbol": "eth", "side": "short"}
        )
        close_partial_default = normalize_position_update(
            {"action": "CLOSE_PARTIAL", "close_fraction": "oops"}
        )
        close_partial_explicit = normalize_position_update(
            {"action": "CLOSE_PARTIAL", "close_fraction": "0.25"}
        )

        self.assertEqual(update_sl["new_sl"], 95.5)
        self.assertEqual(close_partial_default["close_fraction"], 0.5)
        self.assertEqual(close_partial_explicit["close_fraction"], 0.25)

    def test_normalize_position_update_rejects_invalid_action(self) -> None:
        self.assertIsNone(normalize_position_update({"action": "OPEN_MORE"}))


if __name__ == "__main__":
    unittest.main()
