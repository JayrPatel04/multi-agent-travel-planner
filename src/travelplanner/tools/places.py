"""Places & lodging search: Google Places API (New) Text Search, or offline fixtures.

Live requests use a tight ``X-Goog-FieldMask`` (only the fields the planner needs), the lodging /
restaurant ``includedType`` filter, ``minRating`` and ``priceLevels``. Results are normalised into
``Place`` objects, registered under their Google place id, and returned to the LLM as a compact table.
"""

from __future__ import annotations

from typing import Literal

import httpx
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from travelplanner.config import Settings
from travelplanner.context import RunContext
from travelplanner.offline.data import CITIES, FX_PER_INR, build_places, city_key, haversine_km
from travelplanner.schemas import Place
from travelplanner.tools.common import compact, instrumented

PLACES_URL = "https://places.googleapis.com/v1/places:searchText"
FIELD_MASK = ",".join(
    [
        "places.id",
        "places.displayName",
        "places.formattedAddress",
        "places.location",
        "places.rating",
        "places.userRatingCount",
        "places.priceLevel",
        "places.priceRange",
        "places.types",
        "places.googleMapsUri",
    ]
)
PRICE_ENUM = {
    "PRICE_LEVEL_FREE": 0,
    "PRICE_LEVEL_INEXPENSIVE": 1,
    "PRICE_LEVEL_MODERATE": 2,
    "PRICE_LEVEL_EXPENSIVE": 3,
    "PRICE_LEVEL_VERY_EXPENSIVE": 4,
}
TIER_LEVELS = {
    "budget": ["PRICE_LEVEL_INEXPENSIVE", "PRICE_LEVEL_MODERATE"],
    "mid": ["PRICE_LEVEL_MODERATE", "PRICE_LEVEL_EXPENSIVE"],
    "luxury": ["PRICE_LEVEL_EXPENSIVE", "PRICE_LEVEL_VERY_EXPENSIVE"],
}
# nightly estimate (INR) when Google returns only a price level and no price range
LEVEL_NIGHTLY_INR = {0: 2500, 1: 3800, 2: 7500, 3: 14000, 4: 24000}


def to_currency(amount_inr: float, currency: str) -> float:
    return round(amount_inr * FX_PER_INR.get(currency.upper(), 1.0), 2)


def from_currency(amount: float, currency: str) -> float:
    return amount / FX_PER_INR.get(currency.upper(), 1.0)


class PlacesBackend:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.live = settings.places_backend == "google"
        self._client = httpx.AsyncClient(timeout=settings.request_timeout_s) if self.live else None

    async def close(self):
        if self._client:
            await self._client.aclose()

    async def search(
        self,
        ctx: RunContext,
        city: str,
        category: str,
        query: str,
        max_results: int,
        min_rating: float | None,
        tier: str | None,
        currency: str,
    ) -> list[Place]:
        ctx.api_requests += 1
        if self.live:
            return await self._google(city, category, query, max_results, min_rating, tier, currency)
        return self._offline(city, category, query, max_results, min_rating, tier, currency)

    async def _google(self, city, category, query, max_results, min_rating, tier, currency) -> list[Place]:
        body: dict = {"textQuery": f"{query} in {city}", "pageSize": max_results}
        if category == "lodging":
            body["includedType"] = "lodging"
        elif category == "restaurant":
            body["includedType"] = "restaurant"
        if min_rating:
            body["minRating"] = min_rating
        if tier and category != "attraction":
            body["priceLevels"] = TIER_LEVELS[tier]
        headers = {"X-Goog-Api-Key": self.settings.maps_api_key or "", "X-Goog-FieldMask": FIELD_MASK}
        resp = await self._client.post(PLACES_URL, json=body, headers=headers)
        resp.raise_for_status()
        places = []
        for p in resp.json().get("places", []):
            level = PRICE_ENUM.get(p.get("priceLevel"))
            nightly = None
            if category == "lodging":
                start = (p.get("priceRange") or {}).get("startPrice")
                if start and start.get("units"):
                    nightly = to_currency(
                        from_currency(float(start["units"]), start.get("currencyCode", "INR")), currency
                    )
                else:
                    nightly = to_currency(LEVEL_NIGHTLY_INR.get(level if level is not None else 2, 7500), currency)
            places.append(
                Place(
                    id=p["id"],
                    name=(p.get("displayName") or {}).get("text", "?"),
                    category=category,
                    lat=p["location"]["latitude"],
                    lon=p["location"]["longitude"],
                    address=p.get("formattedAddress"),
                    rating=p.get("rating"),
                    rating_count=p.get("userRatingCount"),
                    price_level=level,
                    nightly_price=nightly,
                    types=p.get("types", [])[:6],
                    maps_url=p.get("googleMapsUri"),
                    source="google-places",
                )
            )
        return places

    def _offline(self, city, category, query, max_results, min_rating, tier, currency) -> list[Place]:
        key = city_key(city)
        if key is None:
            return []
        words = {w for w in query.lower().replace(",", " ").split() if len(w) > 2}
        pool = [p for p in build_places(key) if p["category"] == category]
        if tier and category == "lodging":
            pool = [p for p in pool if tier in p["types"]] or pool
        if min_rating:
            pool = [p for p in pool if (p["rating"] or 0) >= min_rating] or pool

        def score(p):
            text = " ".join([p["name"].lower(), *p["types"]])
            return (sum(w in text for w in words), p["rating"] or 0)

        pool.sort(key=score, reverse=True)
        out = []
        for p in pool[:max_results]:
            nightly = to_currency(p["nightly_price_inr"], currency) if "nightly_price_inr" in p else None
            out.append(
                Place(
                    id=p["id"],
                    name=p["name"],
                    category=category,
                    lat=p["lat"],
                    lon=p["lon"],
                    address=p["address"],
                    rating=p["rating"],
                    rating_count=p["rating_count"],
                    price_level=p["price_level"],
                    nightly_price=nightly,
                    types=p["types"][:6],
                    source="offline-fixture",
                )
            )
        return out


class SearchPlacesArgs(BaseModel):
    category: Literal["lodging", "attraction", "restaurant"]
    query: str = Field(..., description="What to look for, e.g. 'boutique hotel near old town', 'art museums'")
    max_results: int = Field(8, ge=1, le=15)
    min_rating: float | None = Field(None, ge=1, le=5)
    tier: Literal["budget", "mid", "luxury"] | None = Field(None, description="Lodging / restaurant price tier")


def make_places_tools(ctx: RunContext, backend: PlacesBackend, city: str, currency: str, agent: str = "places"):
    centre = CITIES[city_key(city)]["center"] if city_key(city) else None

    async def search_places(**kw) -> str:
        a = SearchPlacesArgs(**kw)
        async with instrumented(ctx, agent, "google.places.searchText", f"{a.category}: {a.query}"):
            places = await backend.search(
                ctx, city, a.category, a.query, a.max_results, a.min_rating, a.tier, currency
            )
        rows = []
        for p in places:
            ctx.places[p.id] = p
            row = {
                "id": p.id,
                "name": p.name,
                "rating": p.rating,
                "reviews": p.rating_count,
                "price_level": p.price_level,
                "tags": [t for t in p.types if t not in ("point_of_interest", "establishment")][:4],
            }
            if p.nightly_price is not None:
                row["nightly_price"] = p.nightly_price
            if centre:
                row["km_from_centre"] = round(haversine_km(centre, (p.lat, p.lon)), 1)
            rows.append(row)
        return compact({"results": rows, "count": len(rows), "currency": currency})

    return [
        StructuredTool.from_function(
            coroutine=search_places,
            name="search_places",
            args_schema=SearchPlacesArgs,
            description="Search Google Places in the destination city for lodging, attractions or restaurants. "
            "Returns places with ids that can be selected.",
        )
    ]
