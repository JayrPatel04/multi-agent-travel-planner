# Architecture

## Graph

```mermaid
flowchart TB
    U([Traveller query]) --> S[Supervisor: parse + decompose]
    S --> F[Flights agent]
    S --> P[Places & lodging agent]
    F --> R[Route agent]
    P --> R
    R --> V{Supervisor review}
    V -- approved --> Y[Synthesizer] --> I([Itinerary + metrics + trace])
    V -. over budget: revise once .-> F
    V -. over budget: revise once .-> P
    F -. MCP .-> K[(Kiwi.com MCP)]
    P -. REST .-> G[(Google Places)]
    R -. REST .-> T[(Google Routes)]
```

The graph is a LangGraph `StateGraph` (`src/travelplanner/graph.py`):

| Node | Kind | Responsibility |
|---|---|---|
| `supervisor` | LLM, structured output | Free text to a validated `TravelRequest` (dates, travellers, budget, interests, pace, travel mode, IATA codes) and a task list with instructions per worker |
| `flights_agent` | tool-calling agent | Kiwi.com `search-flight` over MCP; retries with flexible dates; selects best value |
| `places_agent` | tool-calling agent | Google Places Text Search for lodging, attractions and restaurants; selects by rating, location, interest match and nightly budget |
| `routes_agent` | tool-calling agent | Google Routes `computeRouteMatrix` to cluster stops into days, `computeRoutes` per day for legs, durations and polylines |
| `review` | supervisor check | Estimates total cost against the budget and coverage; can send flights and places back once with feedback |
| `synthesizer` | LLM, structured output | Title, summary, highlights and tips from the verified itinerary |

Flights and places have no dependency on each other and run in the same superstep. The route agent waits on
both through a join edge, because it needs the chosen lodging and attractions.

## Design decisions

### Agents select by id; the itinerary is hydrated from tool results
Workers end by calling a typed `submit_*` tool (`SubmitFlights`, `SubmitPlaces`, `SubmitRoutes`) with ids.
Nodes look those ids up in per-run registries that only tools can write to. A flight, hotel or stop can only
appear in a plan if a Kiwi, Places or Routes response produced it in the same run. Ids that no tool returned
are dropped and recorded, which is what the grounding metric measures.

### MCP through `langchain-mcp-adapters`, one long-lived session
`KiwiGateway` opens the Kiwi.com MCP server (streamable HTTP, no key) once and loads its tools with
`load_mcp_tools`. The session lives in a dedicated background task, since MCP client sessions must be entered
and exited by the same task; any request handler can then call it concurrently. The offline server
(`offline/kiwi_server.py`) is a FastMCP stdio server with the same tool name, arguments and result shape.

### Token-efficient tool outputs
A raw Kiwi response is roughly 40 KB of JSON for 15 itineraries. The `search_flights` wrapper stores the full
payload in the registry and shows the model a compact table (id, price, hours, stops, times, airlines). Places
and Routes tools do the same, and Google requests use tight `X-Goog-FieldMask` headers.

### Typed contracts everywhere
Pydantic models define the request, plan, tool arguments, submit schemas, itinerary, metrics and API
responses. Invalid submissions are returned to the model as tool errors so it can correct them; the step
budget ends with a forced submit call.

### Supervisor review loop
After routing, the supervisor computes flights + lodging (nightly price x nights x rooms) + daily spend and
compares it with the budget. If the plan is over budget it sends both workers back once with feedback
(`prefer_cheapest`, a lower lodging tier). The revision is visible in the trace and counted in the metrics.

### Instrumented by default
Every node, model call and tool call emits a `TraceEvent` with timing. The same events stream to the UI over
Server-Sent Events, fill `RunMetrics` (latency, tool calls by tool and agent, API requests, model calls,
tokens) and drive the evaluation.

### Two interchangeable modes
Each backend switches independently (`TRAVEL_LLM_BACKEND`, `TRAVEL_FLIGHTS_BACKEND`,
`TRAVEL_PLACES_BACKEND`, `TRAVEL_ROUTES_BACKEND`). Live mode uses Gemini and the real services. Offline
benchmark mode uses a deterministic chat model that implements the LangChain chat-model interface
(`bind_tools`, tool calls, structured output), the local MCP server and fixture data, so the graph, agent loops,
MCP client and tool code paths are identical in both modes. Tests, CI and keyless demos use offline mode.

## Request lifecycle

1. `POST /api/plan` or `GET /api/plan/stream` creates a `RunContext` (registries, counters, trace).
2. The compiled graph runs with the context and long-lived dependencies in `config["configurable"]`.
3. Tools write results to the registries; agents submit ids; nodes hydrate typed objects.
4. The response bundles the itinerary, `RunMetrics`, the grounding check, the supervisor plan and the trace.

## Extending

* **New tool**: a `StructuredTool` with a Pydantic `args_schema`, wrapped in `instrumented(...)`, writing to a registry.
* **New agent**: a node calling `run_tool_agent` with its tools and a submit schema, plus an edge in `graph.py`.
* **New MCP server**: add a connection in the gateway; `load_mcp_tools` exposes its tools to any agent.
