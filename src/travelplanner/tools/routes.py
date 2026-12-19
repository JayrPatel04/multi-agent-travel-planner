"""Routing: Google Routes API (computeRouteMatrix + computeRoutes), or an offline geodesic model.

* ``route_matrix`` gives pairwise travel times between candidate places, which the route agent uses to
  cluster stops into days.
* ``plan_day_route`` computes the actual legs of one day (lodging -> stops -> lodging) in order. DRIVE and
  WALK use one computeRoutes call with intermediates; TRANSIT does not support intermediates, so each leg
  is requested separately (counted as API requests, still one agent tool call).
"""

from __future__ import annotations

import asyncio
from typing import Literal

import httpx
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from travelplanner.config import Settings
from travelplanner.context import RunContext
from travelplanner.offline.data import haversine_km
from travelplanner.schemas import Place, RouteLeg
from travelplanner.tools.common import compact, encode_polyline, instrumented

ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
MATRIX_URL = "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"
ROUTE_MASK = "routes.legs.distanceMeters,routes.legs.duration,routes.legs.polyline.encodedPolyline"
MATRIX_MASK = "originIndex,destinationIndex,duration,distanceMeters,condition"

# offline model: road detour factor, speed (km/h) and fixed overhead (min) per mode
OFFLINE_MODEL = {"WALK": (1.25, 4.8, 0), "TRANSIT": (1.35, 20.0, 9), "DRIVE": (1.3, 24.0, 4)}


def _wp(p: Place) -> dict:
    return {"location": {"latLng": {"latitude": p.lat, "longitude": p.lon}}}


def _secs(d: str | None) -> int:
    return int(float(d.rstrip("s"))) if d else 0


class RoutesBackend:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.live = settings.routes_backend == "google"
        self._client = httpx.AsyncClient(timeout=settings.request_timeout_s) if self.live else None

    async def close(self):
        if self._client:
            await self._client.aclose()

    def _headers(self, mask: str) -> dict:
        return {"X-Goog-Api-Key": self.settings.maps_api_key or "", "X-Goog-FieldMask": mask}

    # ------------------------------------------------------------------------------------- offline
    @staticmethod
    def offline_leg(a: Place, b: Place, mode: str) -> RouteLeg:
        detour, kmh, overhead = OFFLINE_MODEL[mode]
        km = haversine_km((a.lat, a.lon), (b.lat, b.lon)) * detour
        if mode == "TRANSIT" and km < 1.2:  # short hops are walked
            detour, kmh, overhead = OFFLINE_MODEL["WALK"]
        secs = int((km / kmh) * 3600 + overhead * 60)
        mid = ((a.lat + b.lat) / 2 + (b.lon - a.lon) * 0.08, (a.lon + b.lon) / 2 - (b.lat - a.lat) * 0.08)
        return RouteLeg(
            from_id=a.id,
            to_id=b.id,
            mode=mode,
            distance_m=int(km * 1000),
            duration_s=secs,
            polyline=encode_polyline([(a.lat, a.lon), mid, (b.lat, b.lon)]),
        )

    # ---------------------------------------------------------------------------------------- live
    async def _compute_routes(self, pts: list[Place], mode: str) -> list[RouteLeg]:
        body = {
            "origin": _wp(pts[0]),
            "destination": _wp(pts[-1]),
            "travelMode": mode,
            "intermediates": [_wp(p) for p in pts[1:-1]],
        }
        if mode == "DRIVE":
            body["routingPreference"] = "TRAFFIC_AWARE"
        resp = await self._client.post(ROUTES_URL, json=body, headers=self._headers(ROUTE_MASK))
        resp.raise_for_status()
        routes = resp.json().get("routes") or []
        if not routes:
            return [self.offline_leg(a, b, mode) for a, b in zip(pts, pts[1:], strict=False)]
        return [
            RouteLeg(
                from_id=a.id,
                to_id=b.id,
                mode=mode,
                distance_m=int(leg.get("distanceMeters", 0)),
                duration_s=_secs(leg.get("duration")),
                polyline=(leg.get("polyline") or {}).get("encodedPolyline"),
            )
            for a, b, leg in zip(pts, pts[1:], routes[0].get("legs", []), strict=False)
        ]

    async def day_route(self, ctx: RunContext, pts: list[Place], mode: str) -> list[RouteLeg]:
        if not self.live:
            ctx.api_requests += 1
            return [self.offline_leg(a, b, mode) for a, b in zip(pts, pts[1:], strict=False)]
        if mode == "TRANSIT":  # no intermediates for transit: one request per leg, in parallel
            ctx.api_requests += len(pts) - 1
            parts = await asyncio.gather(
                *(self._compute_routes([a, b], mode) for a, b in zip(pts, pts[1:], strict=False))
            )
            return [leg for part in parts for leg in part]
        ctx.api_requests += 1
        return await self._compute_routes(pts, mode)

    async def matrix(self, ctx: RunContext, pts: list[Place], mode: str) -> dict[tuple[int, int], tuple[int, int]]:
        ctx.api_requests += 1
        if not self.live:
            return {
                (i, j): (leg.duration_s, leg.distance_m)
                for i, a in enumerate(pts)
                for j, b in enumerate(pts)
                if i != j
                for leg in [self.offline_leg(a, b, mode)]
            }
        body = {
            "origins": [{"waypoint": _wp(p)} for p in pts],
            "destinations": [{"waypoint": _wp(p)} for p in pts],
            "travelMode": mode,
        }
        resp = await self._client.post(MATRIX_URL, json=body, headers=self._headers(MATRIX_MASK))
        resp.raise_for_status()
        return {
            (e["originIndex"], e["destinationIndex"]): (_secs(e.get("duration")), int(e.get("distanceMeters", 0)))
            for e in resp.json()
            if e.get("condition", "ROUTE_EXISTS") == "ROUTE_EXISTS" and e["originIndex"] != e["destinationIndex"]
        }


class MatrixArgs(BaseModel):
    place_ids: list[str] = Field(
        ..., min_length=2, max_length=12, description="Lodging id first, then candidate stops"
    )
    mode: Literal["WALK", "TRANSIT", "DRIVE"] = "TRANSIT"


class DayRouteArgs(BaseModel):
    day: int = Field(..., ge=1)
    stop_ids: list[str] = Field(
        ..., min_length=1, max_length=6, description="Stops in visiting order (no lodging)"
    )
    mode: Literal["WALK", "TRANSIT", "DRIVE"] = "TRANSIT"


def day_key(lodging_id: str, stop_ids: list[str]) -> str:
    return "|".join([lodging_id, *stop_ids, lodging_id])


def make_route_tools(ctx: RunContext, backend: RoutesBackend, lodging_id: str, agent: str = "routes"):
    def resolve(ids: list[str]) -> tuple[list[Place], list[str]]:
        found = [ctx.places[i] for i in ids if i in ctx.places]
        return found, [i for i in ids if i not in ctx.places]

    async def route_matrix(**kw) -> str:
        a = MatrixArgs(**kw)
        pts, missing = resolve(a.place_ids)
        if len(pts) < 2:
            return compact({"error": "need at least two known place ids", "unknown_ids": missing})
        async with instrumented(ctx, agent, "google.routes.computeRouteMatrix", f"{len(pts)}x{len(pts)} {a.mode}"):
            m = await backend.matrix(ctx, pts, a.mode)
        for (i, j), v in m.items():
            ctx.matrix[(pts[i].id, pts[j].id)] = v
        minutes = {
            pts[i].id: {pts[j].id: round(m[(i, j)][0] / 60) for j in range(len(pts)) if (i, j) in m}
            for i in range(len(pts))
        }
        return compact({"minutes": minutes, "unknown_ids": missing})

    async def plan_day_route(**kw) -> str:
        a = DayRouteArgs(**kw)
        stops, missing = resolve(a.stop_ids)
        if lodging_id not in ctx.places or not stops:
            return compact({"error": "unknown lodging or stops", "unknown_ids": missing})
        pts = [ctx.places[lodging_id], *stops, ctx.places[lodging_id]]
        async with instrumented(
            ctx, agent, "google.routes.computeRoutes", f"day {a.day}: {len(stops)} stops {a.mode}"
        ):
            legs = await backend.day_route(ctx, pts, a.mode)
        ctx.day_routes[day_key(lodging_id, [p.id for p in stops])] = legs
        return compact(
            {
                "day": a.day,
                "unknown_ids": missing,
                "legs": [
                    {
                        "from": ctx.places[g.from_id].name,
                        "to": ctx.places[g.to_id].name,
                        "minutes": round(g.duration_s / 60),
                        "km": round(g.distance_m / 1000, 1),
                    }
                    for g in legs
                ],
                "total_minutes": round(sum(g.duration_s for g in legs) / 60),
            }
        )

    return [
        StructuredTool.from_function(
            coroutine=route_matrix,
            name="route_matrix",
            args_schema=MatrixArgs,
            description="Pairwise travel times (minutes) between places via the Google Routes API. Use it to group nearby stops.",
        ),
        StructuredTool.from_function(
            coroutine=plan_day_route,
            name="plan_day_route",
            args_schema=DayRouteArgs,
            description="Compute the route for one day: lodging -> stops (in the given order) -> lodging. Call once per day.",
        ),
    ]
