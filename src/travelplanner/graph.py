"""The LangGraph state machine.

    START -> supervisor -> (flights_agent || places_agent) -> routes_agent -> review --approved--> synthesizer -> END
                                   ^                                             |
                                   +------------- over budget: revise ----------+

Flights and places are independent and run in the same superstep (parallel). The routes agent waits for
both (it needs the chosen lodging and attractions). The supervisor's review checks the assembled plan
against the request and can send the workers back once with feedback (e.g. cheaper flight and lodging).
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from travelplanner.agents.nodes import (
    after_review,
    flights_agent,
    places_agent,
    review,
    routes_agent,
    supervisor,
    synthesizer,
)


class PlannerState(TypedDict, total=False):
    query: str
    plan: Any
    request: Any
    feedback: dict
    flight: Any
    flight_alternatives: list
    lodging: Any
    lodging_alternatives: list
    attractions: list
    restaurants: list
    days: list
    cost: Any
    itinerary: Any


def build_graph():
    g = StateGraph(PlannerState)
    g.add_node("supervisor", supervisor)
    g.add_node("flights_agent", flights_agent)
    g.add_node("places_agent", places_agent)
    g.add_node("routes_agent", routes_agent)
    g.add_node("review", review)
    g.add_node("synthesizer", synthesizer)

    g.add_edge(START, "supervisor")
    g.add_edge("supervisor", "flights_agent")
    g.add_edge("supervisor", "places_agent")
    g.add_edge(["flights_agent", "places_agent"], "routes_agent")
    g.add_edge("routes_agent", "review")
    g.add_conditional_edges("review", after_review, ["flights_agent", "places_agent", "synthesizer"])
    g.add_edge("synthesizer", END)
    return g.compile()


def mermaid() -> str:
    return build_graph().get_graph().draw_mermaid()
