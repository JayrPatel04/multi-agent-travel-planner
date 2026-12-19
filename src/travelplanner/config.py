"""Runtime settings from environment variables or a .env file.

Every external dependency has its own backend switch, so any combination runs: fully live
(Gemini + Kiwi MCP + Google Places + Google Routes), fully offline (scripted agents + local MCP server +
fixture data, used by tests, CI and the reproducible benchmark), or mixed.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="TRAVEL_", extra="ignore")

    # backends
    llm_backend: Literal["gemini", "scripted"] = "scripted"
    flights_backend: Literal["kiwi", "offline"] = "offline"
    places_backend: Literal["google", "offline"] = "offline"
    routes_backend: Literal["google", "offline"] = "offline"

    # Gemini
    gemini_model: str = "gemini-2.5-flash"
    gemini_temperature: float = 0.2
    google_api_key: str | None = Field(default=None, validation_alias="GOOGLE_API_KEY")

    # Google Maps Platform (Places API (New) + Routes API)
    maps_api_key: str | None = Field(default=None, validation_alias="GOOGLE_MAPS_API_KEY")

    # Kiwi.com MCP server (remote, streamable HTTP, no key required)
    kiwi_mcp_url: str = "https://mcp.kiwi.com"

    # agent behaviour
    max_agent_steps: int = 6  # tool-calling iterations per worker agent
    max_revisions: int = 1  # supervisor review loops (e.g. over budget -> cheaper options)
    request_timeout_s: float = 30.0
    default_currency: str = "INR"

    @property
    def mode_label(self) -> str:
        live = [
            self.llm_backend == "gemini",
            self.flights_backend == "kiwi",
            self.places_backend == "google",
            self.routes_backend == "google",
        ]
        return "live" if all(live) else "offline" if not any(live) else "hybrid"

    def backends(self) -> dict[str, str]:
        return {
            "llm": self.llm_backend if self.llm_backend == "scripted" else f"gemini:{self.gemini_model}",
            "flights": self.flights_backend,
            "places": self.places_backend,
            "routes": self.routes_backend,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
