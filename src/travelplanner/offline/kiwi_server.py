"""Offline stand-in for the Kiwi.com MCP server (https://mcp.kiwi.com).

A real MCP server (FastMCP, stdio transport) exposing the same ``search-flight`` tool name, argument
names and result shape as the live server, so the flights agent and the MCP client code are identical in
both modes. Results are deterministic for a given query, which keeps tests and the benchmark repeatable.

Run standalone:  python -m travelplanner.offline.kiwi_server
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

from mcp.server.fastmcp import FastMCP

from travelplanner.offline.data import (
    AIRPORTS,
    CARRIERS,
    FX_PER_INR,
    HUB_CARRIER,
    _h,
    haversine_km,
    resolve_airport,
)

mcp = FastMCP("kiwicom-flight-search-offline", log_level="WARNING")

DOMESTIC = {"BOM", "DEL", "BLR", "MAA", "HYD", "CCU", "AMD", "PNQ", "COK", "GOI", "JAI"}
EUROPE = {"CDG", "LHR", "FCO", "BCN"}
EAST = {"SIN", "BKK", "HND", "DPS"}


def _hubs(a: str, b: str) -> list[str]:
    if b in EUROPE or a in EUROPE:
        return ["DXB", "DOH", "AUH", "FRA", "IST"]
    if b == "JFK" or a == "JFK":
        return ["DXB", "DOH", "FRA", "LHR"]
    if b in EAST or a in EAST:
        return ["SIN", "BKK", "DXB"]
    return ["DEL", "BOM", "BLR"]


def _direct_carrier(a: str, b: str, k: int) -> str:
    if a in DOMESTIC and b in DOMESTIC:
        return ["6E", "AI"][k % 2]
    dest_carrier = {
        "CDG": "AF",
        "LHR": "BA",
        "FCO": "AI",
        "BCN": "AI",
        "DXB": "EK",
        "SIN": "SQ",
        "BKK": "TG",
        "HND": "JL",
        "DPS": "AK",
        "JFK": "AI",
    }
    return [dest_carrier.get(b, "AI"), "AI"][k % 2]


def _tz_hours(code: str) -> float:
    return round(AIRPORTS[code]["lon"] / 15 * 2) / 2


def _segment(a: str, b: str, dep: datetime, carrier: str, num: int) -> tuple[dict, datetime]:
    km = haversine_km((AIRPORTS[a]["lat"], AIRPORTS[a]["lon"]), (AIRPORTS[b]["lat"], AIRPORTS[b]["lon"]))
    dur = timedelta(hours=0.6 + km / 820)
    arr_utc_shift = timedelta(hours=_tz_hours(b) - _tz_hours(a))
    arr = dep + dur + arr_utc_shift
    seg = {
        "from": a,
        "to": b,
        "fromCity": AIRPORTS[a]["city"],
        "toCity": AIRPORTS[b]["city"],
        "fromName": AIRPORTS[a]["name"],
        "toName": AIRPORTS[b]["name"],
        "departureTime": dep.isoformat(timespec="seconds"),
        "arrivalTime": arr.isoformat(timespec="seconds"),
        "durationSeconds": int(dur.total_seconds()),
        "carrier": carrier,
        "carrierName": CARRIERS[carrier],
        "flightNumber": f"{carrier}{num}",
        "cabinClass": "Economy",
    }
    return seg, arr


def _leg(a: str, b: str, day: datetime, k: int, via: str | None) -> dict:
    dep = day.replace(hour=int(5 + 16 * _h(a, b, day.date(), k, "h")), minute=[0, 15, 30, 45][k % 4])
    segs = []
    if via is None:
        carrier = _direct_carrier(a, b, k)
        s, arr = _segment(a, b, dep, carrier, 100 + int(800 * _h(a, b, k)))
        segs.append(s)
    else:
        carrier = HUB_CARRIER.get(via, "AI")
        s1, arr1 = _segment(a, via, dep, carrier, 100 + int(800 * _h(a, via, k)))
        layover = timedelta(hours=1.5 + 4 * _h(via, k, "l"))
        s2, arr = _segment(via, b, arr1 + layover, carrier, 100 + int(800 * _h(via, b, k)))
        segs += [s1, s2]
    first, last = segs[0], segs[-1]
    dur = int(
        (
            datetime.fromisoformat(last["arrivalTime"])
            - datetime.fromisoformat(first["departureTime"])
            - timedelta(hours=_tz_hours(b) - _tz_hours(a))
        ).total_seconds()
    )
    return {
        "route": [segs[0]["from"]] + [s["to"] for s in segs],
        "departureTime": first["departureTime"],
        "arrivalTime": last["arrivalTime"],
        "durationSeconds": dur,
        "stops": len(segs) - 1,
        "cabinClass": "Economy",
        "segments": segs,
    }


@mcp.tool(name="search-flight")
def search_flight(
    flyFrom: str,
    flyTo: str,
    departureDate: str,
    returnDate: str | None = None,
    departureDateFlexDays: int = 0,
    returnDateFlexDays: int = 0,
    adults: int = 1,
    children: int = 0,
    infants: int = 0,
    cabinClass: str | None = None,
    currency: str = "EUR",
    locale: str = "en",
) -> str:
    """Search for flights (offline fixture with the same arguments and result shape as Kiwi.com's MCP server).

    Dates are dd/mm/yyyy. Origin and destination accept IATA codes or city names.
    """
    a, b = resolve_airport(flyFrom), resolve_airport(flyTo)
    if not a or not b:
        missing = flyFrom if not a else flyTo
        return json.dumps({"error": f"Could not resolve location '{missing}'. Use an IATA code or a major city."})
    try:
        out_day = datetime.strptime(departureDate, "%d/%m/%Y")
        ret_day = datetime.strptime(returnDate, "%d/%m/%Y") if returnDate else None
    except ValueError:
        return json.dumps({"error": "Dates must be in dd/mm/yyyy format."})

    km = haversine_km((AIRPORTS[a]["lat"], AIRPORTS[a]["lon"]), (AIRPORTS[b]["lat"], AIRPORTS[b]["lon"]))
    direct_ok = km < 7500 or (a in DOMESTIC and b in DOMESTIC)
    options: list[str | None] = ([None, None] if direct_ok else []) + _hubs(a, b)
    cabin_mult = {"W": 1.7, "C": 3.4, "F": 5.5}.get(cabinClass or "M", 1.0)
    pax_factor = adults + 0.75 * children + 0.1 * infants
    fx = FX_PER_INR.get(currency.upper(), FX_PER_INR["EUR"])
    itineraries = []
    for k, via in enumerate(o for o in options if o not in (a, b)):
        outbound = _leg(a, b, out_day, k, via)
        inbound = _leg(b, a, ret_day, k + 7, via) if ret_day else None
        base_inr = (2200 + 4.1 * km) * (1.18 if via is None else 1.0) * (0.82 + 0.45 * _h(a, b, k, departureDate))
        price_inr = base_inr * (1.9 if inbound else 1.0) * cabin_mult * pax_factor
        total = outbound["durationSeconds"] + (inbound["durationSeconds"] if inbound else 0)
        price = round(price_inr * fx, 2)
        itineraries.append(
            {
                "id": f"off-{a}{b}-{out_day:%m%d}-{k}",
                "tripType": "return" if inbound else "oneway",
                "price": price,
                "priceFormatted": f"{price:,.0f} {currency.upper()}",
                "totalDurationSeconds": total,
                "bookingUrl": None,
                "imageId": b.lower(),
                "baggage": {
                    "personalItem": adults + children,
                    "cabinBag": adults + children,
                    "checkedBag": (adults + children) if via else 0,
                },
                "outbound": outbound,
                **({"inbound": inbound} if inbound else {}),
            }
        )
    itineraries.sort(key=lambda i: i["price"])
    return json.dumps(
        {
            "query": f"{a} -> {b} on {departureDate}" + (f", returning {returnDate}" if returnDate else ""),
            "currency": currency.upper(),
            "passengers": {"adults": adults, "children": children, "infants": infants},
            "resultsCount": len(itineraries),
            "itineraries": itineraries,
            "searchTimeMs": 0,
        }
    )


if __name__ == "__main__":
    mcp.run()
