"""End-to-end runs of the LangGraph through every agent (offline backends)."""

from travelplanner.graph import mermaid


async def test_full_plan_is_complete_and_grounded(planner):
    r = await planner.plan(
        "Plan a 4-night trip from Mumbai to Paris, 10-14 March 2027, for 2 adults. Art and food. Budget ₹4,00,000."
    )
    assert r.error is None
    it = r.itinerary
    assert it.flight and it.flight.outbound.route[0] == "BOM" and it.lodging
    assert len(it.days) == 4 and all(len(d.legs) == len(d.stops) + 1 for d in it.days)
    assert r.grounding.rate == 1.0 and not r.grounding.rejected_ids
    m = r.metrics
    assert m.tool_calls_by_agent["flights"] >= 1 and m.tool_calls_by_agent["places"] >= 3
    assert m.tool_calls_by_agent["routes"] == 1 + len(it.days)  # one matrix + one route per day
    assert m.tool_calls == sum(m.tool_calls_by_tool.values())
    assert it.cost.within_budget and it.narrative.title
    kinds = {e.kind for e in r.trace}
    assert {"node_start", "node_end", "tool_start", "tool_end", "llm"} <= kinds


async def test_flights_and_places_run_in_parallel(planner):
    r = await planner.plan("From Delhi to Rome 2027-04-01 to 2027-04-04, 1 adult, history")
    starts = {e.name: e.t_ms for e in r.trace if e.kind == "node_start"}
    ends = {e.name: e.t_ms for e in r.trace if e.kind == "node_end"}
    assert starts["places_agent"] < ends["flights_agent"] and starts["flights_agent"] < ends["places_agent"]


async def test_no_flight_trip_skips_flights_agent(planner):
    r = await planner.plan("We are already in Jaipur. 3 days of forts and food from 2027-02-10 to 2027-02-13.")
    assert r.itinerary.flight is None and "flights" not in r.metrics.tool_calls_by_agent
    assert r.itinerary.days


async def test_over_budget_triggers_supervisor_revision(planner):
    r = await planner.plan(
        "Luxury trip from Mumbai to New York 2027-05-01 to 2027-05-06 for 2 adults, budget ₹2,00,000"
    )
    assert r.metrics.revisions == 1
    assert any(e.name == "revise" for e in r.trace)
    assert r.metrics.tool_calls_by_tool["kiwi.search-flight"] >= 2  # flights re-planned after feedback


def test_graph_topology():
    m = mermaid()
    for node in ("supervisor", "flights_agent", "places_agent", "routes_agent", "review", "synthesizer"):
        assert node in m
