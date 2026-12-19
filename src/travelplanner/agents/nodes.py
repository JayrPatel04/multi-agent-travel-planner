"""LangGraph nodes: supervisor, three worker agents, supervisor review, synthesizer.

Workers return *ids*; nodes hydrate those ids from the run registries filled by the tools. Ids no tool
returned are dropped and recorded as rejected, which feeds the grounding metric.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date, timedelta

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from travelplanner.agents import prompts
from travelplanner.agents.base import ainvoke_logged, run_tool_agent, submit_tool
from travelplanner.config import Settings
from travelplanner.context import RunContext
from travelplanner.offline.data import CITIES, DAILY_SPEND_INR, city_key, resolve_airport
from travelplanner.schemas import (
    CostBreakdown,
    DayPlan,
    FlightOption,
    Itinerary,
    Place,
    SupervisorPlan,
    TravelRequest,
    TripNarrative,
)
from travelplanner.tools.flights import KiwiGateway, make_flight_tools
from travelplanner.tools.places import PlacesBackend, make_places_tools, to_currency
from travelplanner.tools.routes import RoutesBackend, day_key, make_route_tools


@dataclass
class Deps:
    settings: Settings
    llm: object
    kiwi: KiwiGateway
    places: PlacesBackend
    routes: RoutesBackend
    today: date = field(default_factory=date.today)


# ------------------------------------------------------------------------------------ submit schemas
class SubmitFlights(BaseModel):
    selected_id: str | None = Field(None, description="Chosen flight id, e.g. 'F2'; null if nothing suitable")
    alternative_ids: list[str] = Field(default_factory=list, description="Up to two alternative ids")
    reasoning: str = ""


class SubmitPlaces(BaseModel):
    lodging_id: str | None = Field(None, description="Chosen lodging place id")
    lodging_alternative_ids: list[str] = Field(default_factory=list)
    attraction_ids: list[str] = Field(default_factory=list)
    restaurant_ids: list[str] = Field(default_factory=list)
    reasoning: str = ""


class DaySelection(BaseModel):
    day: int = Field(..., ge=1)
    theme: str
    stop_ids: list[str]


class SubmitRoutes(BaseModel):
    days: list[DaySelection]
    reasoning: str = ""


def _ctx(config) -> tuple[RunContext, Deps]:
    c = config["configurable"]
    return c["ctx"], c["deps"]


def _req_block(req: TravelRequest) -> str:
    return f"<request>{req.model_dump_json()}</request>"


def _keep(ctx: RunContext, ids: list[str], registry: dict, label: str) -> list:
    out = []
    for i in ids:
        if i in registry:
            out.append(registry[i])
        elif i:
            ctx.rejected_ids.append(f"{label}:{i}")
    return out


# ---------------------------------------------------------------------------------------- supervisor
async def supervisor(state: dict, config) -> dict:
    ctx, deps = _ctx(config)
    async with ctx.node("supervisor", "supervisor"):
        llm = deps.llm.with_structured_output(SupervisorPlan)
        system = prompts.SUPERVISOR.format(today=deps.today.isoformat(), currency=deps.settings.default_currency)
        plan: SupervisorPlan = await ainvoke_logged(
            ctx, "supervisor", llm, [SystemMessage(system), HumanMessage(state["query"])]
        )
        req = plan.request
        fixes = {}
        if req.needs_flight and not req.origin_iata and req.origin:
            fixes["origin_iata"] = resolve_airport(req.origin)
        if not req.destination_iata:
            fixes["destination_iata"] = resolve_airport(req.destination)
        if req.return_date <= req.depart_date:
            fixes["return_date"] = req.depart_date + timedelta(days=3)
        if fixes:
            req = req.model_copy(update=fixes)
            plan = plan.model_copy(update={"request": req})
        ctx.emit(
            "supervisor",
            "info",
            "plan",
            detail=f"{req.origin or '-'} -> {req.destination}, {req.nights} nights, "
            f"{req.travellers} travellers; tasks: {', '.join(t.agent for t in plan.tasks)}",
        )
    return {"plan": plan, "request": req, "feedback": {}}


def _task(plan: SupervisorPlan, agent: str) -> str:
    return next((t.instructions for t in plan.tasks if t.agent == agent), "")


# ------------------------------------------------------------------------------------------ flights
async def flights_agent(state: dict, config) -> dict:
    ctx, deps = _ctx(config)
    req: TravelRequest = state["request"]
    if not req.needs_flight:
        return {"flight": None, "flight_alternatives": []}
    async with ctx.node("flights", "flights_agent"):
        tools = make_flight_tools(ctx, deps.kiwi, req.currency)
        user = (
            f"Task: {_task(state['plan'], 'flights')}\n{_req_block(req)}\n"
            f"<feedback>{json.dumps(state.get('feedback') or {})}</feedback>"
        )
        sel = await run_tool_agent(
            ctx=ctx,
            agent="flights",
            llm=deps.llm,
            tools=tools,
            submit=submit_tool("submit_flights", SubmitFlights, "Submit the chosen flight and alternatives."),
            schema=SubmitFlights,
            system=prompts.FLIGHTS,
            user=user,
            max_steps=deps.settings.max_agent_steps,
        )
        chosen = _keep(ctx, [sel.selected_id] if sel.selected_id else [], ctx.flights, "flight")
        alts = _keep(ctx, sel.alternative_ids[:2], ctx.flights, "flight")
    return {"flight": chosen[0] if chosen else None, "flight_alternatives": alts}


# ------------------------------------------------------------------------------------------- places
async def places_agent(state: dict, config) -> dict:
    ctx, deps = _ctx(config)
    req: TravelRequest = state["request"]
    async with ctx.node("places", "places_agent"):
        tools = make_places_tools(ctx, deps.places, req.destination, req.currency)
        user = (
            f"Task: {_task(state['plan'], 'places')}\n{_req_block(req)}\n"
            f"<feedback>{json.dumps(state.get('feedback') or {})}</feedback>"
        )
        sel = await run_tool_agent(
            ctx=ctx,
            agent="places",
            llm=deps.llm,
            tools=tools,
            submit=submit_tool("submit_places", SubmitPlaces, "Submit lodging, attractions and restaurants."),
            schema=SubmitPlaces,
            system=prompts.PLACES,
            user=user,
            max_steps=deps.settings.max_agent_steps,
        )
        lodging = _keep(ctx, [sel.lodging_id] if sel.lodging_id else [], ctx.places, "lodging")
    return {
        "lodging": lodging[0] if lodging else None,
        "lodging_alternatives": _keep(ctx, sel.lodging_alternative_ids[:2], ctx.places, "lodging"),
        "attractions": _keep(ctx, sel.attraction_ids, ctx.places, "attraction"),
        "restaurants": _keep(ctx, sel.restaurant_ids, ctx.places, "restaurant"),
    }


# ------------------------------------------------------------------------------------------- routes
async def routes_agent(state: dict, config) -> dict:
    ctx, deps = _ctx(config)
    req: TravelRequest = state["request"]
    lodging: Place | None = state.get("lodging")
    attractions: list[Place] = state.get("attractions") or []
    if lodging is None or not attractions:
        return {"days": []}
    async with ctx.node("routes", "routes_agent"):
        restaurants: list[Place] = state.get("restaurants") or []
        cands = {
            "lodging_id": lodging.id,
            "attraction_ids": [p.id for p in attractions],
            "restaurant_ids": [p.id for p in restaurants],
            "days": req.nights,
            "names": {p.id: p.name for p in [lodging, *attractions, *restaurants]},
            "tags": {p.id: p.types for p in [*attractions, *restaurants]},
        }
        user = (
            f"Task: {_task(state['plan'], 'routes')}\n{_req_block(req)}\n"
            f"<candidates>{json.dumps(cands, ensure_ascii=False)}</candidates>"
        )
        sel = await run_tool_agent(
            ctx=ctx,
            agent="routes",
            llm=deps.llm,
            tools=make_route_tools(ctx, deps.routes, lodging.id),
            submit=submit_tool("submit_routes", SubmitRoutes, "Submit the day-by-day plan."),
            schema=SubmitRoutes,
            system=prompts.ROUTES,
            user=user,
            max_steps=deps.settings.max_agent_steps + req.nights,
        )
        days = []
        for i, d in enumerate(sorted(sel.days, key=lambda d: d.day)[: req.nights + 1]):
            stops = [p.id for p in _keep(ctx, d.stop_ids, ctx.places, "stop")]
            if not stops:
                continue
            legs = ctx.day_routes.get(day_key(lodging.id, stops))
            if legs is None:  # agent reordered after routing: compute the submitted order so legs match stops
                pts = [lodging, *[ctx.places[s] for s in stops], lodging]
                legs = await deps.routes.day_route(ctx, pts, req.travel_mode)
                ctx.emit("routes", "info", "route_recomputed", detail=f"day {d.day}")
            days.append(
                DayPlan(day=i + 1, date=req.depart_date + timedelta(days=i), theme=d.theme, stops=stops, legs=legs)
            )
    return {"days": days}


# ------------------------------------------------------------------------------------------- review
def compute_cost(req: TravelRequest, flight: FlightOption | None, lodging: Place | None) -> CostBreakdown:
    rooms = math.ceil(req.travellers / 2)
    key = city_key(req.destination)
    cost_index = CITIES[key]["cost"] if key else 1.0
    days = req.nights + 1
    return CostBreakdown(
        currency=req.currency,
        flights=round(flight.price, 2) if flight else 0.0,
        lodging=round((lodging.nightly_price or 0) * req.nights * rooms, 2) if lodging else 0.0,
        daily_spend=to_currency(DAILY_SPEND_INR * cost_index * req.travellers * days, req.currency),
        budget=req.budget,
    )


async def review(state: dict, config) -> dict:
    ctx, deps = _ctx(config)
    async with ctx.node("supervisor", "review"):
        req = state["request"]
        cost = compute_cost(req, state.get("flight"), state.get("lodging"))
        feedback = {}
        if cost.within_budget is False and ctx.revisions < deps.settings.max_revisions:
            ctx.revisions += 1
            tier = {"luxury": "mid", "mid": "budget"}.get(req.lodging_tier or "mid", "budget")
            feedback = {
                "prefer_cheapest": True,
                "lodging_tier": tier,
                "reason": f"estimated {cost.total:,.0f} exceeds budget {cost.budget:,.0f} {cost.currency}",
            }
            ctx.emit("supervisor", "info", "revise", detail=feedback["reason"])
        else:
            ctx.emit("supervisor", "info", "approved", detail=f"total {cost.total:,.0f} {cost.currency}")
    return {"cost": cost, "feedback": feedback}


def after_review(state: dict) -> list[str] | str:
    return ["flights_agent", "places_agent"] if state.get("feedback") else "synthesizer"


# -------------------------------------------------------------------------------------- synthesizer
async def synthesizer(state: dict, config) -> dict:
    ctx, deps = _ctx(config)
    async with ctx.node("synthesizer", "synthesizer"):
        req: TravelRequest = state["request"]
        flight: FlightOption | None = state.get("flight")
        lodging: Place | None = state.get("lodging")
        days: list[DayPlan] = state.get("days") or []
        places = {p.id: p for p in [*(state.get("attractions") or []), *(state.get("restaurants") or [])]}
        if lodging:
            places[lodging.id] = lodging
        cost: CostBreakdown = state["cost"]
        n_stops = sum(len(d.stops) for d in days)
        view = {
            "request": json.loads(req.model_dump_json()),
            "nights": req.nights,
            "flight": {
                "airlines": flight.carriers,
                "price": flight.price,
                "stops": flight.outbound.stops,
                "depart": flight.outbound.departure_time,
            }
            if flight
            else None,
            "lodging": lodging.name if lodging else None,
            "days": [
                {
                    "day": d.day,
                    "date": d.date.isoformat(),
                    "theme": d.theme,
                    "stops": [places[s].name for s in d.stops if s in places],
                    "travel_min": round(d.travel_time_s / 60),
                }
                for d in days
            ],
            "n_stops": n_stops,
            "avg_travel_min": round(sum(d.travel_time_s for d in days) / 60 / max(1, len(days))),
            "cost": json.loads(cost.model_dump_json()),
        }
        llm = deps.llm.with_structured_output(TripNarrative)
        narrative = await ainvoke_logged(
            ctx,
            "synthesizer",
            llm,
            [
                SystemMessage(prompts.SYNTHESIZER),
                HumanMessage(f"<itinerary>{json.dumps(view, ensure_ascii=False, default=str)}</itinerary>"),
            ],
        )
        itinerary = Itinerary(
            request=req,
            flight=flight,
            flight_alternatives=state.get("flight_alternatives") or [],
            lodging=lodging,
            lodging_alternatives=state.get("lodging_alternatives") or [],
            places=places,
            days=days,
            cost=cost,
            narrative=narrative,
        )
    return {"itinerary": itinerary}
