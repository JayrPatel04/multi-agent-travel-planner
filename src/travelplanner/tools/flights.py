"""Flight search through the Kiwi.com MCP server.

``KiwiGateway`` keeps one MCP session open for the life of the app (remote streamable-HTTP server in
live mode, a local stdio server in offline mode) and loads its tools with ``langchain-mcp-adapters``.

The agent-facing ``search_flights`` tool wraps the MCP ``search-flight`` tool: it converts dates to the
server's dd/mm/yyyy format, stores the full itineraries in the run registry under short ids (F1, F2, ...)
and returns a compact table to the LLM. This keeps prompts small (a raw Kiwi response is ~40 KB) while the
itinerary is later rebuilt from the complete MCP payload.
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import date

from langchain_core.tools import StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from pydantic import BaseModel, Field

from travelplanner.config import Settings
from travelplanner.context import RunContext
from travelplanner.schemas import FlightLeg, FlightOption, FlightSegment
from travelplanner.tools.common import compact, instrumented


class KiwiGateway:
    """Owns one MCP session in a dedicated background task.

    MCP client sessions are anyio task groups that must be entered and exited by the same task. Running the
    session in its own task lets any caller (FastAPI lifespan, request handlers, the eval loop, tests) use it
    safely and shut it down cleanly.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._tool = None
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._error: BaseException | None = None
        self.server_name = None

    def _connections(self) -> dict:
        if self.settings.flights_backend == "kiwi":
            return {"kiwi": {"transport": "streamable_http", "url": self.settings.kiwi_mcp_url}}
        return {
            "kiwi": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "travelplanner.offline.kiwi_server"],
            }
        }

    async def start(self) -> KiwiGateway:
        ready = asyncio.Event()

        async def own_session():
            try:
                client = MultiServerMCPClient(self._connections())
                async with client.session("kiwi") as session:
                    tools = await load_mcp_tools(session)
                    self._tool = next(t for t in tools if t.name == "search-flight")
                    ready.set()
                    await self._stop.wait()
            except BaseException as exc:  # surface connection errors to start()
                self._error = exc
                ready.set()

        self._task = asyncio.create_task(own_session())
        await ready.wait()
        if self._error:
            raise RuntimeError(f"could not connect to the Kiwi MCP server: {self._error}") from self._error
        self.server_name = "mcp.kiwi.com" if self.settings.flights_backend == "kiwi" else "kiwi-offline (stdio)"
        return self

    async def close(self) -> None:
        self._stop.set()
        if self._task:
            await self._task

    async def search(self, args: dict) -> dict:
        if self._tool is None:
            raise RuntimeError("KiwiGateway.start() was not awaited")
        raw = await self._tool.ainvoke(args)
        text = (
            raw
            if isinstance(raw, str)
            else "".join(
                b.get("text", "") if isinstance(b, dict) else str(b)
                for b in (raw if isinstance(raw, list) else [raw])
            )
        )
        return json.loads(text)


# ------------------------------------------------------------------------------------- parsing
def _leg(d: dict) -> FlightLeg:
    return FlightLeg(
        route=d.get("route", []),
        departure_time=d["departureTime"],
        arrival_time=d["arrivalTime"],
        duration_s=int(d.get("durationSeconds", 0)),
        stops=int(d.get("stops", 0)),
        segments=[
            FlightSegment(
                origin=s["from"],
                destination=s["to"],
                origin_city=s.get("fromCity"),
                destination_city=s.get("toCity"),
                departure_time=s["departureTime"],
                arrival_time=s["arrivalTime"],
                carrier=s.get("carrier", "?"),
                carrier_name=s.get("carrierName"),
                flight_number=s.get("flightNumber"),
            )
            for s in d.get("segments", [])
        ],
    )


def parse_itineraries(payload: dict, currency: str, source: str) -> list[FlightOption]:
    out = []
    for it in payload.get("itineraries", []):
        try:
            out.append(
                FlightOption(
                    id=str(it.get("id")),
                    price=float(it["price"]),
                    currency=payload.get("currency", currency),
                    total_duration_s=int(it.get("totalDurationSeconds", 0)),
                    booking_url=it.get("bookingUrl"),
                    outbound=_leg(it["outbound"]),
                    inbound=_leg(it["inbound"]) if it.get("inbound") else None,
                    checked_bags=(it.get("baggage") or {}).get("checkedBag"),
                    source=source,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


class SearchFlightsArgs(BaseModel):
    origin: str = Field(..., description="Origin IATA airport or city code, e.g. 'BOM'. Prefer IATA codes.")
    destination: str = Field(..., description="Destination IATA airport or city code, e.g. 'GOI' for Goa")
    depart_date: date = Field(..., description="Outbound date, ISO format YYYY-MM-DD")
    return_date: date | None = Field(None, description="Return date, ISO format; omit for one-way")
    adults: int = Field(1, ge=1, le=9)
    children: int = Field(0, ge=0, le=8)
    flex_days: int = Field(0, ge=0, le=3, description="Search +/- this many days around the dates")
    cabin: str = Field("M", description="M economy, W premium economy, C business, F first")
    max_results: int = Field(6, ge=1, le=10)


def make_flight_tools(ctx: RunContext, gateway: KiwiGateway, currency: str, agent: str = "flights"):
    async def search_flights(**kw) -> str:
        a = SearchFlightsArgs(**kw)
        mcp_args = {
            "flyFrom": a.origin,
            "flyTo": a.destination,
            "departureDate": a.depart_date.strftime("%d/%m/%Y"),
            "adults": a.adults,
            "children": a.children,
            "currency": currency,
            "cabinClass": a.cabin,
            "departureDateFlexDays": a.flex_days,
        }
        if a.return_date:
            mcp_args |= {"returnDate": a.return_date.strftime("%d/%m/%Y"), "returnDateFlexDays": a.flex_days}
        async with instrumented(ctx, agent, "kiwi.search-flight", f"{a.origin}->{a.destination} {a.depart_date}"):
            ctx.api_requests += 1
            payload = await gateway.search(mcp_args)
        if payload.get("error"):
            return compact({"error": payload["error"]})
        options = parse_itineraries(payload, currency, gateway.server_name or "kiwi-mcp")[: a.max_results]
        rows = []
        for opt in options:
            short = f"F{len(ctx.flights) + 1}"
            ctx.flights[short] = opt.model_copy(update={"id": short})
            rows.append(
                {
                    "id": short,
                    "price": opt.price,
                    "currency": opt.currency,
                    "hours": round(opt.total_duration_s / 3600, 1),
                    "stops_out": opt.outbound.stops,
                    "stops_back": opt.inbound.stops if opt.inbound else None,
                    "depart": opt.outbound.departure_time[:16],
                    "arrive": opt.outbound.arrival_time[:16],
                    "return_depart": opt.inbound.departure_time[:16] if opt.inbound else None,
                    "airlines": opt.carriers,
                    "checked_bags": opt.checked_bags,
                }
            )
        return compact(
            {"results": rows, "count": len(rows)} if rows else {"results": [], "note": "no itineraries"}
        )

    return [
        StructuredTool.from_function(
            coroutine=search_flights,
            name="search_flights",
            args_schema=SearchFlightsArgs,
            description="Search real-time flights via the Kiwi.com MCP server. Returns options with ids (F1, F2, ...).",
        )
    ]
