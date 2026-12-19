"""Deterministic chat model for offline runs, tests and CI.

``ScriptedChatModel`` implements the LangChain chat-model interface (``bind_tools``, tool calls,
``with_structured_output``) so the LangGraph graph, the agent loops, MCP calls and tool execution are
exactly the code paths used with Gemini. Only the decision-making is replaced by transparent rules:
each agent role reads the same prompt and tool results Gemini would, and responds with the same kind
of tool calls.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import date, timedelta
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from travelplanner.offline.parser import parse_request

PACE_STOPS = {"relaxed": 2, "moderate": 3, "packed": 4}
THEMES = {
    "history": "History & heritage",
    "museums": "Museums",
    "art": "Art",
    "architecture": "Landmarks",
    "nature": "Parks & nature",
    "beaches": "Beach day",
    "food": "Food & markets",
    "shopping": "Shopping",
    "nightlife": "Evening out",
    "family": "Family fun",
}


def _call(name: str, args: dict) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:10]}", "type": "tool_call"}],
    )


def _block(text: str, tag: str) -> Any:
    m = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, re.S)
    return json.loads(m.group(1)) if m else None


def _tool_results(messages: list[BaseMessage], name: str) -> list[dict]:
    names = {}
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                names[tc["id"]] = (tc["name"], tc["args"])
    out = []
    for m in messages:
        if isinstance(m, ToolMessage) and names.get(m.tool_call_id, ("",))[0] == name:
            try:
                out.append({"args": names[m.tool_call_id][1], "result": json.loads(m.content)})
            except (json.JSONDecodeError, TypeError):
                out.append({"args": names[m.tool_call_id][1], "result": {"error": str(m.content)}})
    return out


class ScriptedChatModel(BaseChatModel):
    today: date | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, *, tool_choice: str | None = None, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], tool_choice=tool_choice, **kwargs)

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        tools = [t["function"]["name"] for t in kwargs.get("tools") or []]
        system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
        role = (re.search(r"ROLE:\s*(\w+)", system) or [None, ""])[1]
        handler = getattr(self, f"_{role}", None)
        if handler is None:
            raise ValueError(f"scripted model has no policy for role '{role}'")
        msg = handler(messages, tools)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    # ---------------------------------------------------------------------------------- supervisor
    def _supervisor(self, messages, tools):
        query = next(m.content for m in messages if isinstance(m, HumanMessage))
        req = parse_request(query, self.today)
        tasks = []
        if req["needs_flight"]:
            tasks.append(
                {
                    "agent": "flights",
                    "instructions": f"Find return flights {req['origin_iata']} -> "
                    f"{req['destination_iata']} for {req['adults']} adults and {req['children']} children, "
                    f"{req['depart_date']} to {req['return_date']}; balance price and duration.",
                }
            )
        tasks.append(
            {
                "agent": "places",
                "instructions": f"Find {req['lodging_tier'] or 'well-rated'} lodging in "
                f"{req['destination']} and attractions matching {req['interests'] or 'the top sights'}.",
            }
        )
        tasks.append(
            {
                "agent": "routes",
                "instructions": f"Group stops into daily routes by {req['travel_mode'].lower()} "
                f"at a {req['pace']} pace.",
            }
        )
        return _call(
            "SupervisorPlan",
            {
                "request": req,
                "tasks": tasks,
                "rationale": "Flights and places are independent and run in parallel; routes "
                "depend on the chosen lodging and attractions.",
            },
        )

    # ------------------------------------------------------------------------------------- flights
    def _flights(self, messages, tools):
        prompt = next(m.content for m in messages if isinstance(m, HumanMessage))
        req, feedback = _block(prompt, "request"), _block(prompt, "feedback") or {}
        searches = _tool_results(messages, "search_flights")
        if not searches or (not searches[-1]["result"].get("results") and len(searches) == 1):
            flex = 0 if not searches else 2
            return _call(
                "search_flights",
                {
                    "origin": req["origin_iata"] or req["origin"],
                    "destination": req["destination_iata"] or req["destination"],
                    "depart_date": req["depart_date"],
                    "return_date": req["return_date"],
                    "adults": req["adults"],
                    "children": req["children"],
                    "flex_days": flex,
                },
            )
        rows = [r for s in searches for r in s["result"].get("results", [])]
        if not rows:
            return _call(
                "submit_flights",
                {
                    "selected_id": None,
                    "alternative_ids": [],
                    "reasoning": "No itineraries were returned for these dates.",
                },
            )
        if feedback.get("prefer_cheapest"):
            ranked = sorted(rows, key=lambda r: r["price"])
        else:  # value score: price with a penalty per travel hour and per stop
            cheapest = min(r["price"] for r in rows)
            ranked = sorted(
                rows, key=lambda r: r["price"] / cheapest + 0.03 * r["hours"] + 0.08 * (r["stops_out"] or 0)
            )
        best = ranked[0]
        return _call(
            "submit_flights",
            {
                "selected_id": best["id"],
                "alternative_ids": [r["id"] for r in ranked[1:3]],
                "reasoning": f"{best['id']} balances fare ({best['price']} {best['currency']}) and {best['hours']} h travel.",
            },
        )

    # -------------------------------------------------------------------------------------- places
    def _places(self, messages, tools):
        prompt = next(m.content for m in messages if isinstance(m, HumanMessage))
        req, feedback = _block(prompt, "request"), _block(prompt, "feedback") or {}
        done = {(s["args"]["category"]) for s in _tool_results(messages, "search_places")}
        tier = feedback.get("lodging_tier") or req.get("lodging_tier")
        if "lodging" not in done:
            q = {"budget": "budget hotel", "luxury": "luxury hotel", "mid": "boutique hotel"}.get(
                tier or "", "hotel"
            )
            return _call(
                "search_places",
                {
                    "category": "lodging",
                    "query": f"{q} central",
                    "max_results": 8,
                    "tier": tier,
                    "min_rating": 3.8,
                },
            )
        if "attraction" not in done:
            focus = " ".join(req.get("interests") or []) or "top sights"
            return _call(
                "search_places", {"category": "attraction", "query": f"{focus} attractions", "max_results": 12}
            )
        if "restaurant" not in done:
            q = "local food" if "food" in (req.get("interests") or []) else "popular restaurants"
            return _call(
                "search_places", {"category": "restaurant", "query": q, "max_results": 6, "min_rating": 4.0}
            )

        res = {
            s["args"]["category"]: s["result"].get("results", []) for s in _tool_results(messages, "search_places")
        }
        nights = (date.fromisoformat(req["return_date"]) - date.fromisoformat(req["depart_date"])).days
        cap = None
        if req.get("budget"):
            share = 0.28 if req.get("needs_flight") else 0.45
            cap = req["budget"] * share / max(1, nights) / max(1, -(-(req["adults"] + req["children"]) // 2))
        hotels = res.get("lodging", [])
        affordable = [h for h in hotels if cap is None or (h.get("nightly_price") or 0) <= cap]
        pool = affordable or sorted(hotels, key=lambda h: h.get("nightly_price") or 0)[:2]
        lodging = (
            max(pool, key=lambda h: (h.get("rating") or 0) - 0.05 * (h.get("km_from_centre") or 0))
            if pool
            else None
        )
        interests = set(req.get("interests") or [])
        radius = {"relaxed": 20, "moderate": 30, "packed": 40}[req.get("pace", "moderate")]
        nearby = [a for a in res.get("attraction", []) if (a.get("km_from_centre") or 0) <= radius]
        attractions = sorted(
            nearby or res.get("attraction", []),
            key=lambda a: (len(interests & set(a.get("tags", []))), a.get("rating") or 0),
            reverse=True,
        )
        need = min(len(attractions), max(2, nights) * PACE_STOPS[req.get("pace", "moderate")])
        restaurants = sorted(res.get("restaurant", []), key=lambda r: r.get("rating") or 0, reverse=True)[
            : min(3, max(1, nights))
        ]
        return _call(
            "submit_places",
            {
                "lodging_id": lodging["id"] if lodging else None,
                "lodging_alternative_ids": [h["id"] for h in pool if lodging and h["id"] != lodging["id"]][:2],
                "attraction_ids": [a["id"] for a in attractions[:need]],
                "restaurant_ids": [r["id"] for r in restaurants],
                "reasoning": "Highest-rated central lodging within the nightly budget; attractions ranked by interest match.",
            },
        )

    # -------------------------------------------------------------------------------------- routes
    def _routes(self, messages, tools):
        prompt = next(m.content for m in messages if isinstance(m, HumanMessage))
        req, ctx = _block(prompt, "request"), _block(prompt, "candidates")
        lodging, attractions, restaurants = ctx["lodging_id"], ctx["attraction_ids"], ctx["restaurant_ids"]
        mode = req.get("travel_mode", "TRANSIT")
        days = max(1, (date.fromisoformat(req["return_date"]) - date.fromisoformat(req["depart_date"])).days)
        per_day = PACE_STOPS[req.get("pace", "moderate")]
        matrix_calls = _tool_results(messages, "route_matrix")
        if not matrix_calls:
            return _call("route_matrix", {"place_ids": [lodging, *attractions][:12], "mode": mode})
        minutes = matrix_calls[-1]["result"].get("minutes", {})
        planned = _tool_results(messages, "plan_day_route")
        groups = self._cluster(lodging, attractions, minutes, days, per_day)
        groups = [g for g in groups if g]
        for i, g in enumerate(groups):
            if i < len(restaurants):
                g.append(restaurants[i])
        if len(planned) < len(groups):
            i = len(planned)
            return _call("plan_day_route", {"day": i + 1, "stop_ids": groups[i], "mode": mode})
        names = ctx.get("names", {})
        tags = ctx.get("tags", {})
        out = []
        for i, g in enumerate(groups):
            sights = [s for s in g if s not in restaurants]
            counts = {t: sum(t in tags.get(s, []) for s in sights) for t in THEMES}
            top = max(counts, key=lambda t: (counts[t], -list(THEMES).index(t))) if any(counts.values()) else None
            label = THEMES[top] if top else "City highlights"
            out.append(
                {
                    "day": i + 1,
                    "theme": f"{label}: {' & '.join(names.get(s, s) for s in sights[:2])}",
                    "stop_ids": g,
                }
            )
        return _call(
            "submit_routes",
            {
                "days": out,
                "reasoning": "Stops clustered by travel time from the route matrix; "
                "each day ordered by nearest neighbour.",
            },
        )

    @staticmethod
    def _cluster(lodging, stops, minutes, days, per_day):
        def t(a, b):
            return (minutes.get(a, {}) or {}).get(b, 999)

        remaining = list(stops)
        n = min(len(stops), days * per_day)
        sizes = [min(per_day, n // days + (1 if i < n % days else 0)) for i in range(days)]
        groups = []
        for size in sizes:
            if not remaining or size == 0:
                break
            seed = max(remaining, key=lambda s: t(lodging, s))  # farthest first keeps long trips together
            group = [seed]
            remaining.remove(seed)
            while remaining and len(group) < size:
                nxt = min(remaining, key=lambda s: t(group[-1], s))
                group.append(nxt)
                remaining.remove(nxt)
            # visit order: nearest neighbour starting from lodging
            ordered, pool, cur = [], group[:], lodging
            while pool:
                nxt = min(pool, key=lambda s: t(cur, s))
                ordered.append(nxt)
                pool.remove(nxt)
                cur = nxt
            groups.append(ordered)
        return groups

    # --------------------------------------------------------------------------------- synthesizer
    def _synthesizer(self, messages, tools):
        prompt = next(m.content for m in messages if isinstance(m, HumanMessage))
        it = _block(prompt, "itinerary")
        req = it["request"]
        nights = it["nights"]
        interests = ", ".join(req.get("interests") or []) or "the city's best-known sights"
        who = f"{req['adults']} adult{'s' if req['adults'] > 1 else ''}" + (
            f" and {req['children']} child{'ren' if req['children'] > 1 else ''}" if req["children"] else ""
        )
        flight = it.get("flight")
        cost = it["cost"]
        summary = (
            f"A {nights}-night trip to {req['destination']} for {who}, built around {interests}. "
            + (
                f"Flights go with {', '.join(flight['airlines'])} ({flight['stops']} stop{'s' if flight['stops'] != 1 else ''} outbound). "
                if flight
                else ""
            )
            + (f"You stay at {it['lodging']} and " if it.get("lodging") else "")
            + f"explore {it['n_stops']} stops across {len(it['days'])} days with about "
            f"{it['avg_travel_min']} minutes of travel per day. Estimated total: {cost['total']:,.0f} {cost['currency']}"
            + (f" against a budget of {cost['budget']:,.0f}." if cost.get("budget") else ".")
        )
        highlights = [f"Day {d['day']}: {d['theme']}" for d in it["days"][:4]]
        tips = [
            f"Getting around by {req['travel_mode'].lower()} keeps daily travel near {it['avg_travel_min']} minutes.",
            "Book timed-entry tickets for the most popular sights a few days ahead.",
            "Keep the first evening light after arrival.",
        ]
        if cost.get("budget") and cost["total"] > cost["budget"]:
            tips.insert(
                0, "The plan is slightly above budget; the alternative flight and lodging options close the gap."
            )
        title = f"{nights + 1} days in {req['destination']}" + (
            f": {req['interests'][0]} and more" if req.get("interests") else ""
        )
        return _call("TripNarrative", {"title": title, "summary": summary, "highlights": highlights, "tips": tips})


def dates_between(start: str, n: int) -> list[str]:
    d0 = date.fromisoformat(start)
    return [(d0 + timedelta(days=i)).isoformat() for i in range(n)]
