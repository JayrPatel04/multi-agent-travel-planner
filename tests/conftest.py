from __future__ import annotations

import os
from datetime import date

# Tests always run fully offline, whatever a developer's .env says (env vars take precedence over .env).
os.environ.update(
    {
        "TRAVEL_LLM_BACKEND": "scripted",
        "TRAVEL_FLIGHTS_BACKEND": "offline",
        "TRAVEL_PLACES_BACKEND": "offline",
        "TRAVEL_ROUTES_BACKEND": "offline",
    }
)

import pytest_asyncio

from travelplanner.config import Settings
from travelplanner.planner import Planner

TODAY = date(2026, 12, 16)


@pytest_asyncio.fixture
async def planner():
    """Fully offline planner: scripted agents, local Kiwi MCP server (stdio), fixture Places / Routes."""
    async with Planner(Settings(_env_file=None), today=TODAY) as p:
        yield p
