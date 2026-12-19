"""Tool layer: polyline codec, offline routing and places, Kiwi MCP server over stdio."""

import json
from datetime import date

import pytest

from travelplanner.config import Settings
from travelplanner.context import RunContext
from travelplanner.offline.data import build_places
from travelplanner.schemas import Place
from travelplanner.tools.common import decode_polyline, encode_polyline
from travelplanner.tools.flights import KiwiGateway, make_flight_tools, parse_itineraries
from travelplanner.tools.places import PlacesBackend, make_places_tools
from travelplanner.tools.routes import RoutesBackend, day_key, make_route_tools


def test_polyline_roundtrip_matches_google_reference():
    pts = [(38.5, -120.2), (40.7, -120.95), (43.252, -126.453)]
    assert encode_polyline(pts) == "_p~iF~ps|U_ulLnnqC_mqNvxq`@"  # example from Google's documentation
    assert decode_polyline(encode_polyline(pts)) == pts


def test_offline_route_leg_is_plausible():
    a = Place(id="a", name="A", category="attraction", lat=48.8584, lon=2.2945)
    b = Place(id="b", name="B", category="attraction", lat=48.8606, lon=2.3376)
    walk, drive = RoutesBackend.offline_leg(a, b, "WALK"), RoutesBackend.offline_leg(a, b, "DRIVE")
    assert 3000 < walk.distance_m < 5000
    assert drive.duration_s < walk.duration_s
    assert decode_polyline(walk.polyline)[0] == pytest.approx((48.8584, 2.2945), abs=1e-5)


def test_fixture_places_have_all_categories():
    cats = {p["category"] for p in build_places("Paris")}
    assert cats == {"lodging", "attraction", "restaurant"}


async def test_places_tool_registers_results_and_respects_tier():
    ctx = RunContext()
    backend = PlacesBackend(Settings(_env_file=None))
    tool = make_places_tools(ctx, backend, "Paris", "INR")[0]
    out = json.loads(await tool.ainvoke({"category": "lodging", "query": "hotel", "tier": "budget"}))
    assert out["count"] >= 1 and all(r["price_level"] == 1 for r in out["results"])
    assert all(r["id"] in ctx.places for r in out["results"])
    assert ctx.tool_calls["google.places.searchText"] == 1


async def test_route_tools_store_day_routes():
    ctx = RunContext()
    backend = RoutesBackend(Settings(_env_file=None))
    places = make_places_tools(ctx, PlacesBackend(Settings(_env_file=None)), "Rome", "INR")[0]
    await places.ainvoke({"category": "lodging", "query": "hotel"})
    await places.ainvoke({"category": "attraction", "query": "history"})
    lodging = next(p.id for p in ctx.places.values() if p.category == "lodging")
    stops = [p.id for p in ctx.places.values() if p.category == "attraction"][:3]
    matrix, day = make_route_tools(ctx, backend, lodging)
    m = json.loads(await matrix.ainvoke({"place_ids": [lodging, *stops], "mode": "TRANSIT"}))
    assert set(m["minutes"]) == {lodging, *stops}
    out = json.loads(await day.ainvoke({"day": 1, "stop_ids": stops, "mode": "TRANSIT"}))
    assert len(out["legs"]) == 4 and day_key(lodging, stops) in ctx.day_routes


async def test_offline_kiwi_mcp_server_roundtrip():
    gw = await KiwiGateway(Settings(_env_file=None)).start()
    try:
        assert gw._tool.name == "search-flight"
        ctx = RunContext()
        tool = make_flight_tools(ctx, gw, "INR")[0]
        out = json.loads(
            await tool.ainvoke(
                {
                    "origin": "BOM",
                    "destination": "CDG",
                    "depart_date": date(2027, 3, 10),
                    "return_date": date(2027, 3, 15),
                    "adults": 2,
                }
            )
        )
        assert out["count"] >= 3 and list(ctx.flights) == [r["id"] for r in out["results"]]
        f = ctx.flights["F1"]
        assert f.inbound is not None and f.outbound.route[0] == "BOM" and f.outbound.route[-1] == "CDG"
        bad = json.loads(
            await tool.ainvoke({"origin": "Atlantis", "destination": "CDG", "depart_date": date(2027, 3, 10)})
        )
        assert "error" in bad
    finally:
        await gw.close()


def test_parse_itineraries_skips_malformed_entries():
    good = {
        "id": "x",
        "price": 100,
        "totalDurationSeconds": 3600,
        "outbound": {
            "route": ["BOM", "GOI"],
            "departureTime": "2027-01-15T10:00:00",
            "arrivalTime": "2027-01-15T11:15:00",
            "durationSeconds": 4500,
            "stops": 0,
            "segments": [],
        },
    }
    out = parse_itineraries({"currency": "INR", "itineraries": [good, {"id": "broken"}]}, "INR", "test")
    assert [o.id for o in out] == ["x"]
