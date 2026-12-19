"""FastAPI service: REST + Server-Sent Events + the web UI.

    uvicorn travelplanner.api.main:app --reload        (or: travelplanner serve)

Endpoints
---------
GET  /api/health            mode and backends in use
GET  /api/examples          example queries for the UI
POST /api/plan              plan a trip, returns PlanResponse (itinerary, metrics, grounding, trace)
GET  /api/plan/stream?q=    same, streamed: one `trace` event per agent / tool step, then `result`
GET  /api/runs/{run_id}     a recent run (kept in memory)
GET  /api/eval/summary      latest evaluation summary (reports/eval_summary.json)
GET  /api/graph             the LangGraph topology as Mermaid
"""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from travelplanner import __version__
from travelplanner.config import get_settings
from travelplanner.context import EventQueue
from travelplanner.graph import mermaid
from travelplanner.planner import Planner
from travelplanner.schemas import PlanRequestBody, PlanResponse

STATIC = Path(__file__).parent / "static"
REPO = Path(__file__).resolve().parents[3]
REPORTS = REPO / "reports"

EXAMPLES = [
    "Plan a 5-night trip from Mumbai to Paris, 10-15 March 2027, for 2 adults. We love art, museums and food. Budget ₹4.5 lakh.",
    "Family of 4 from Delhi to Goa, 12/04/2027 to 16/04/2027, beaches and seafood, relaxed pace, under 1.5 lakh",
    "Solo trip from Bengaluru to Tokyo from 2027-05-03 to 2027-05-09, packed itinerary, nightlife and shopping, budget hotel",
    "Honeymoon in Bali from Chennai, 20 Feb 2027 to 26 Feb 2027, luxury stay, beaches and nature",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    planner = Planner(get_settings())
    await planner.__aenter__()
    app.state.planner = planner
    app.state.runs = OrderedDict()
    try:
        yield
    finally:
        await planner.__aexit__(None, None, None)


app = FastAPI(
    title="Multi-Agent Travel Planner",
    version=__version__,
    lifespan=lifespan,
    description="LangGraph supervisor with flight, places & lodging, and route agents "
    "grounded in Kiwi MCP, Google Places and Google Routes.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _remember(response: PlanResponse) -> None:
    runs: OrderedDict = app.state.runs
    runs[response.run_id] = response
    while len(runs) > 50:
        runs.popitem(last=False)


@app.get("/api/health")
async def health():
    s = app.state.planner.settings
    return {"status": "ok", "version": __version__, "mode": s.mode_label, "backends": s.backends()}


@app.get("/api/examples")
async def examples():
    return EXAMPLES


@app.post("/api/plan", response_model=PlanResponse)
async def plan(body: PlanRequestBody):
    response = await app.state.planner.plan(body.query)
    _remember(response)
    return response


@app.get("/api/plan/stream")
async def plan_stream(q: str = Query(..., min_length=8, max_length=2000)):
    events = EventQueue()

    async def run():
        result = await app.state.planner.plan(q, on_event=events)
        _remember(result)
        events.queue.put_nowait(result)

    async def stream():
        task = asyncio.create_task(run())
        while True:
            item = await events.queue.get()
            if isinstance(item, PlanResponse):
                yield {"event": "result", "data": item.model_dump_json()}
                break
            yield {"event": "trace", "data": item.model_dump_json()}
        await task

    return EventSourceResponse(stream())


@app.get("/api/runs/{run_id}", response_model=PlanResponse)
async def get_run(run_id: str):
    run = app.state.runs.get(run_id)
    if run is None:
        raise HTTPException(404, "run not found")
    return run


@app.get("/api/eval/summary")
async def eval_summary():
    path = REPORTS / "eval_summary.json"
    if not path.exists():
        raise HTTPException(404, "no evaluation yet: run `travelplanner eval run`")
    return json.loads(path.read_text())


@app.get("/api/graph", response_class=PlainTextResponse)
async def graph():
    return mermaid()


if (REPORTS / "figures").exists():
    app.mount("/figures", StaticFiles(directory=REPORTS / "figures"), name="figures")
app.mount("/assets", StaticFiles(directory=STATIC), name="assets")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC / "index.html")
