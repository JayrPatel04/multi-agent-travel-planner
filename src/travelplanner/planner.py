"""High-level entry point: ``async with Planner() as p: await p.plan("...")``.

Owns the long-lived dependencies (LLM client, Kiwi MCP session, HTTP clients) and turns one query into a
``PlanResponse`` with the itinerary, run metrics, grounding check and full trace.
"""

from __future__ import annotations

import logging
from datetime import date

from travelplanner.agents.nodes import Deps
from travelplanner.config import Settings, get_settings
from travelplanner.context import RunContext
from travelplanner.graph import build_graph
from travelplanner.schemas import Grounding, Itinerary, PlanResponse
from travelplanner.tools.flights import KiwiGateway
from travelplanner.tools.places import PlacesBackend
from travelplanner.tools.routes import RoutesBackend

log = logging.getLogger("travelplanner")


def make_llm(settings: Settings, today: date):
    if settings.llm_backend == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.google_api_key:
            raise RuntimeError("TRAVEL_LLM_BACKEND=gemini needs GOOGLE_API_KEY (get one at aistudio.google.com)")
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            temperature=settings.gemini_temperature,
            google_api_key=settings.google_api_key,
            max_retries=2,
        )
    from travelplanner.offline.scripted_llm import ScriptedChatModel

    return ScriptedChatModel(today=today)


def grounding_of(ctx: RunContext, it: Itinerary | None) -> Grounding:
    if it is None:
        return Grounding(entities=len(ctx.rejected_ids), grounded=0, rejected_ids=ctx.rejected_ids)
    ids = []
    if it.flight:
        ids.append(it.flight.id in ctx.flights)
    ids += [f.id in ctx.flights for f in it.flight_alternatives]
    if it.lodging:
        ids.append(it.lodging.id in ctx.places)
    ids += [s in ctx.places for d in it.days for s in d.stops]
    ids += [bool(d.legs) and len(d.legs) == len(d.stops) + 1 for d in it.days]  # every day is fully routed
    grounded = sum(ids)
    return Grounding(entities=len(ids) + len(ctx.rejected_ids), grounded=grounded, rejected_ids=ctx.rejected_ids)


class Planner:
    def __init__(self, settings: Settings | None = None, today: date | None = None):
        self.settings = settings or get_settings()
        self.today = today or date.today()
        self.graph = build_graph()
        self.deps: Deps | None = None

    async def __aenter__(self) -> Planner:
        s = self.settings
        if (s.places_backend == "google" or s.routes_backend == "google") and not s.maps_api_key:
            raise RuntimeError("Google Places / Routes backends need GOOGLE_MAPS_API_KEY")
        kiwi = await KiwiGateway(s).start()
        self.deps = Deps(
            settings=s,
            llm=make_llm(s, self.today),
            kiwi=kiwi,
            places=PlacesBackend(s),
            routes=RoutesBackend(s),
            today=self.today,
        )
        return self

    async def __aexit__(self, *exc) -> None:
        if self.deps:
            await self.deps.places.close()
            await self.deps.routes.close()
            await self.deps.kiwi.close()

    async def plan(self, query: str, on_event=None) -> PlanResponse:
        if self.deps is None:
            raise RuntimeError("use 'async with Planner() as planner'")
        ctx = RunContext(on_event=on_event)
        config = {"configurable": {"ctx": ctx, "deps": self.deps}, "recursion_limit": 50}
        state, error = {}, None
        try:
            state = await self.graph.ainvoke({"query": query}, config=config)
        except Exception as exc:  # the response still carries metrics and the trace up to the failure
            log.exception("planning failed")
            error = f"{type(exc).__name__}: {exc}"
            ctx.emit("supervisor", "error", "run_failed", detail=error[:300])
        it = state.get("itinerary")
        return PlanResponse(
            run_id=ctx.run_id,
            query=query,
            mode=self.settings.mode_label,
            backends=self.settings.backends(),
            itinerary=it,
            metrics=ctx.metrics(),
            grounding=grounding_of(ctx, it),
            supervisor=state.get("plan"),
            trace=ctx.trace,
            error=error,
        )
