import json
from functools import lru_cache
from typing import Any

from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator
from pydantic_settings import BaseSettings
from pydantic_settings import SettingsConfigDict


class ChannelRoute(BaseModel):
    channel_id: int
    trader_id: str = ""
    strategy_id: str = ""
    account_key: str = ""
    rr_profile: str = "default_rr"
    risk_per_trade_usdt: float | None = None
    disable_vision: bool = False
    ignore_self_messages: bool | None = None
    label: str = ""


def _load_json_list(raw: str) -> list[dict[str, Any]]:
    if not raw.strip():
        return []
    payload = json.loads(raw)
    if not isinstance(payload, list):
        raise ValueError("CHANNEL_ROUTES_JSON must be a JSON list")
    return [entry for entry in payload if isinstance(entry, dict)]


class ForwarderSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    discord_token: str = ""
    channel_id: int = Field(0, validation_alias="DISCORD_CHANNEL_ID")
    webhook_url: str = "http://signal-bot:8000/webhook"
    webhook_token: str = ""
    trader_id: str = ""
    strategy_id: str = ""
    account_key: str = ""
    default_rr_profile: str = "default_rr"
    default_risk_per_trade_usdt: float = 2.0
    disable_vision: bool = False
    channel_routes_json: str = ""
    ignore_self_messages: bool = True
    ai_parser_enabled: bool = False
    ai_provider: str = "deepseek"
    ai_api_base_url: str = "https://api.deepseek.com/v1"
    ai_api_key: str = ""
    ai_model: str = "deepseek-chat"
    ai_timeout_seconds: float = 15.0
    ai_confidence_threshold: float = 0.75
    vision_min_confidence: float = 0.75
    vision_trader_whitelist_json: str = ""
    vision_api_base_url: str = "https://api.openai.com/v1"
    vision_api_key: str = ""
    vision_model: str = "gpt-4o-mini"
    vision_timeout_seconds: float = 30.0
    vision_max_image_bytes: int = 5_000_000
    vision_max_attachments: int = 1

    @field_validator("ai_provider")
    @classmethod
    def normalize_ai_provider(cls, value: str) -> str:
        return (value or "deepseek").strip().lower()

    @field_validator("default_rr_profile")
    @classmethod
    def normalize_default_rr_profile(cls, value: str) -> str:
        return (value or "default_rr").strip() or "default_rr"

    @field_validator("ai_api_base_url", "vision_api_base_url")
    @classmethod
    def normalize_ai_base_url(cls, value: str) -> str:
        return (value or "").rstrip("/")

    def get_vision_trader_whitelist(self) -> set[str]:
        if not self.vision_trader_whitelist_json.strip():
            return set()
        payload = json.loads(self.vision_trader_whitelist_json)
        if not isinstance(payload, list):
            raise ValueError("VISION_TRADER_WHITELIST_JSON must be a JSON list")
        return {str(entry).strip().lower() for entry in payload if str(entry).strip()}

    def is_vision_configured(self) -> bool:
        return bool(self.vision_api_base_url and self.vision_api_key and self.vision_model)

    def is_vision_enabled_for_trader(self, trader_id: str) -> bool:
        if not self.is_vision_configured():
            return False
        whitelist = self.get_vision_trader_whitelist()
        if not whitelist:
            return True
        return trader_id.strip().lower() in whitelist

    def build_channel_routes(self) -> dict[int, ChannelRoute]:
        routes: dict[int, ChannelRoute] = {}
        raw_routes = _load_json_list(self.channel_routes_json)

        if raw_routes:
            for entry in raw_routes:
                route_payload = dict(entry)
                if route_payload.get("rr_profile") in (None, ""):
                    route_payload["rr_profile"] = self.default_rr_profile
                if route_payload.get("risk_per_trade_usdt") in (None, ""):
                    route_payload["risk_per_trade_usdt"] = self.default_risk_per_trade_usdt
                if route_payload.get("disable_vision") is None:
                    route_payload["disable_vision"] = self.disable_vision
                if route_payload.get("ignore_self_messages") is None:
                    route_payload["ignore_self_messages"] = self.ignore_self_messages
                route = ChannelRoute.model_validate(route_payload)
                if route.channel_id in routes:
                    raise ValueError(f"Duplicate channel_id in CHANNEL_ROUTES_JSON: {route.channel_id}")
                routes[route.channel_id] = route
            return routes

        if self.channel_id:
            routes[self.channel_id] = ChannelRoute(
                channel_id=self.channel_id,
                trader_id=self.trader_id,
                strategy_id=self.strategy_id,
                account_key=self.account_key,
                rr_profile=self.default_rr_profile,
                risk_per_trade_usdt=self.default_risk_per_trade_usdt,
                disable_vision=self.disable_vision,
                ignore_self_messages=self.ignore_self_messages,
                label="default",
            )
        return routes


@lru_cache
def get_settings() -> ForwarderSettings:
    return ForwarderSettings()


@lru_cache
def get_channel_routes() -> dict[int, ChannelRoute]:
    return get_settings().build_channel_routes()
