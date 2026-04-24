from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import forwarder.config as fc


class ForwarderConfigTestCase(unittest.TestCase):
    def setUp(self) -> None:
        fc.get_settings.cache_clear()
        fc.get_channel_routes.cache_clear()

    def tearDown(self) -> None:
        fc.get_settings.cache_clear()
        fc.get_channel_routes.cache_clear()


class JsonHelpersTests(ForwarderConfigTestCase):
    def test_load_json_list_returns_empty_list_for_blank_input(self) -> None:
        self.assertEqual(fc._load_json_list("   "), [])

    def test_load_json_list_filters_non_dict_entries(self) -> None:
        raw = '[{"channel_id": 1}, 2, "x", {"channel_id": 2}]'
        self.assertEqual(fc._load_json_list(raw), [{"channel_id": 1}, {"channel_id": 2}])

    def test_load_json_list_rejects_non_list_payload(self) -> None:
        with self.assertRaisesRegex(ValueError, "CHANNEL_ROUTES_JSON must be a JSON list"):
            fc._load_json_list('{"channel_id": 1}')


class ForwarderSettingsTests(ForwarderConfigTestCase):
    def test_settings_defaults_and_normalizers(self) -> None:
        settings = fc.ForwarderSettings(
            _env_file=None,
            ai_provider=" DeepSeek ",
            ai_api_base_url="https://api.example.com/v1/",
            vision_api_base_url="https://vision.example.com/v1///",
        )

        self.assertEqual(settings.discord_token, "")
        self.assertEqual(settings.channel_id, 0)
        self.assertEqual(settings.ai_provider, "deepseek")
        self.assertEqual(settings.ai_api_base_url, "https://api.example.com/v1")
        self.assertEqual(settings.vision_api_base_url, "https://vision.example.com/v1")

    def test_get_vision_trader_whitelist_returns_empty_set_for_blank_input(self) -> None:
        settings = fc.ForwarderSettings(_env_file=None, vision_trader_whitelist_json=" ")
        self.assertEqual(settings.get_vision_trader_whitelist(), set())

    def test_get_vision_trader_whitelist_rejects_non_list_payload(self) -> None:
        settings = fc.ForwarderSettings(_env_file=None, vision_trader_whitelist_json='{"trader":"alpha"}')

        with self.assertRaisesRegex(ValueError, "VISION_TRADER_WHITELIST_JSON must be a JSON list"):
            settings.get_vision_trader_whitelist()

    def test_get_vision_trader_whitelist_normalizes_and_filters_entries(self) -> None:
        settings = fc.ForwarderSettings(
            _env_file=None,
            vision_trader_whitelist_json='[" Tyler ", "", "NEIL", "tyler", 7]',
        )

        self.assertEqual(settings.get_vision_trader_whitelist(), {"tyler", "neil", "7"})

    def test_is_vision_configured_requires_base_url_key_and_model(self) -> None:
        missing_key = fc.ForwarderSettings(_env_file=None, vision_api_key="")
        configured = fc.ForwarderSettings(_env_file=None, vision_api_key="key-1")

        self.assertFalse(missing_key.is_vision_configured())
        self.assertTrue(configured.is_vision_configured())

    def test_is_vision_enabled_for_trader_returns_false_when_not_configured(self) -> None:
        settings = fc.ForwarderSettings(_env_file=None, vision_api_key="")
        self.assertFalse(settings.is_vision_enabled_for_trader("tyler"))

    def test_is_vision_enabled_for_trader_allows_all_when_whitelist_is_empty(self) -> None:
        settings = fc.ForwarderSettings(_env_file=None, vision_api_key="key-1", vision_trader_whitelist_json=" ")
        self.assertTrue(settings.is_vision_enabled_for_trader("any-trader"))

    def test_is_vision_enabled_for_trader_checks_normalized_whitelist_membership(self) -> None:
        settings = fc.ForwarderSettings(
            _env_file=None,
            vision_api_key="key-1",
            vision_trader_whitelist_json='["tyler", "neil"]',
        )

        self.assertTrue(settings.is_vision_enabled_for_trader(" Tyler "))
        self.assertFalse(settings.is_vision_enabled_for_trader("other"))

    def test_build_channel_routes_uses_json_routes_and_rejects_duplicates(self) -> None:
        settings = fc.ForwarderSettings(
            _env_file=None,
            channel_routes_json='[{"channel_id": 101, "trader_id": "alice"}, {"channel_id": 101}]',
        )

        with self.assertRaisesRegex(ValueError, "Duplicate channel_id in CHANNEL_ROUTES_JSON: 101"):
            settings.build_channel_routes()

    def test_build_channel_routes_uses_json_routes_when_present(self) -> None:
        settings = fc.ForwarderSettings(
            _env_file=None,
            channel_id=999,
            trader_id="fallback",
            default_rr_profile="default_rr",
            default_risk_per_trade_usdt=2.0,
            disable_vision=True,
            ignore_self_messages=True,
            channel_routes_json="""
            [
              {"channel_id": 101, "trader_id": "alice", "strategy_id": "breakout", "account_key": "primary", "label": "Desk A", "rr_profile": "fast_rr", "risk_per_trade_usdt": 3.5, "disable_vision": true},
              {"channel_id": 202, "ignore_self_messages": false}
            ]
            """,
        )

        routes = settings.build_channel_routes()

        self.assertEqual(sorted(routes), [101, 202])
        self.assertEqual(routes[101].trader_id, "alice")
        self.assertEqual(routes[101].strategy_id, "breakout")
        self.assertEqual(routes[101].account_key, "primary")
        self.assertEqual(routes[101].label, "Desk A")
        self.assertEqual(routes[101].rr_profile, "fast_rr")
        self.assertEqual(routes[101].risk_per_trade_usdt, 3.5)
        self.assertTrue(routes[101].disable_vision)
        self.assertFalse(routes[202].ignore_self_messages)
        self.assertEqual(routes[202].rr_profile, "default_rr")
        self.assertEqual(routes[202].risk_per_trade_usdt, 2.0)
        self.assertTrue(routes[202].disable_vision)

    def test_build_channel_routes_falls_back_to_single_default_channel(self) -> None:
        settings = fc.ForwarderSettings(
            _env_file=None,
            DISCORD_CHANNEL_ID=321,
            trader_id="desk-1",
            strategy_id="swing",
            account_key="primary",
            default_rr_profile="default_rr",
            default_risk_per_trade_usdt=2.5,
            disable_vision=True,
            ignore_self_messages=False,
        )

        routes = settings.build_channel_routes()

        self.assertEqual(list(routes), [321])
        self.assertEqual(routes[321].trader_id, "desk-1")
        self.assertEqual(routes[321].strategy_id, "swing")
        self.assertEqual(routes[321].account_key, "primary")
        self.assertEqual(routes[321].rr_profile, "default_rr")
        self.assertEqual(routes[321].risk_per_trade_usdt, 2.5)
        self.assertTrue(routes[321].disable_vision)
        self.assertFalse(routes[321].ignore_self_messages)
        self.assertEqual(routes[321].label, "default")

    def test_build_channel_routes_returns_empty_dict_without_routes_or_channel_id(self) -> None:
        settings = fc.ForwarderSettings(_env_file=None)
        self.assertEqual(settings.build_channel_routes(), {})


class CachedWrappersTests(ForwarderConfigTestCase):
    def test_get_settings_is_cached(self) -> None:
        sentinel = object()
        settings_factory = Mock(return_value=sentinel)

        with patch.object(fc, "ForwarderSettings", settings_factory):
            first = fc.get_settings()
            second = fc.get_settings()

        self.assertIs(first, sentinel)
        self.assertIs(second, sentinel)
        settings_factory.assert_called_once_with()

    def test_get_channel_routes_is_cached(self) -> None:
        routes = {123: fc.ChannelRoute(channel_id=123, trader_id="desk")}
        settings = SimpleNamespace(build_channel_routes=Mock(return_value=routes))

        with patch.object(fc, "get_settings", Mock(return_value=settings)):
            first = fc.get_channel_routes()
            second = fc.get_channel_routes()

        self.assertIs(first, routes)
        self.assertIs(second, routes)
        settings.build_channel_routes.assert_called_once_with()
