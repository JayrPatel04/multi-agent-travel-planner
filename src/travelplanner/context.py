"""Per-run context: registries of everything tools returned, counters, and the live trace stream.

One ``RunContext`` is created per planning request and passed to every node through LangGraph's
``config["configurable"]``. Tools write their raw results into the registries; agents later select
items by id, and the itinerary is hydrated from these registries (which is what makes the grounding
check possible).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import Counter
from collections.abc import Callable
from contextlib import asynccontextmanager

from travelplanner.schemas import FlightOption, Place, RouteLeg, RunMetrics, TraceEvent


class RunContext:
    def __init__(self, on_event: Callable[[TraceEvent], None] | None = None):
        self.run_id = uuid.uuid4().hex[:12]
        self.t0 = time.perf_counter()
        self.trace: list[TraceEvent] = []
        self.on_event = on_event
        # registries filled by tools
        self.flights: dict[str, FlightOption] = {}
        self.places: dict[str, Place] = {}
        self.day_routes: dict[str, list[RouteLeg]] = {}  # key: "|".join(stop ids)
        self.matrix: dict[tuple[str, str], tuple[int, int]] = {}
        # counters
        self.tool_calls: Counter = Counter()
        self.tool_calls_by_agent: Counter = Counter()
        self.api_requests = 0
        self.tool_errors = 0
        self.llm_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.node_latency_ms: dict[str, float] = {}
        self.revisions = 0
        self.rejected_ids: list[str] = []

    # ------------------------------------------------------------------------------------------ trace
    def now_ms(self) -> float:
        return round((time.perf_counter() - self.t0) * 1000, 1)

    def emit(self, agent: str, kind: str, name: str, detail: str | None = None, duration_ms: float | None = None):
        ev = TraceEvent(
            t_ms=self.now_ms(),
            agent=agent,
            kind=kind,
            name=name,
            detail=detail,
            duration_ms=None if duration_ms is None else round(duration_ms, 1),
        )
        self.trace.append(ev)
        if self.on_event:
            self.on_event(ev)
        return ev

    @asynccontextmanager
    async def node(self, agent: str, name: str):
        self.emit(agent, "node_start", name)
        t = time.perf_counter()
        try:
            yield
        finally:
            ms = (time.perf_counter() - t) * 1000
            self.node_latency_ms[name] = round(self.node_latency_ms.get(name, 0.0) + ms, 1)
            self.emit(agent, "node_end", name, duration_ms=ms)

    def record_llm(self, agent: str, message, duration_ms: float) -> None:
        self.llm_calls += 1
        usage = getattr(message, "usage_metadata", None) or {}
        self.input_tokens += int(usage.get("input_tokens", 0) or 0)
        self.output_tokens += int(usage.get("output_tokens", 0) or 0)
        calls = getattr(message, "tool_calls", None) or []
        detail = ", ".join(c["name"] for c in calls) if calls else "final answer"
        self.emit(agent, "llm", "llm", detail=detail, duration_ms=duration_ms)

    # -------------------------------------------------------------------------------------- results
    def metrics(self) -> RunMetrics:
        return RunMetrics(
            latency_s=round(time.perf_counter() - self.t0, 3),
            tool_calls=sum(self.tool_calls.values()),
            tool_calls_by_agent=dict(self.tool_calls_by_agent),
            tool_calls_by_tool=dict(self.tool_calls),
            api_requests=self.api_requests,
            llm_calls=self.llm_calls,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            node_latency_ms=self.node_latency_ms,
            revisions=self.revisions,
            tool_errors=self.tool_errors,
        )


class EventQueue:
    """Bridges RunContext events to an async consumer (the SSE endpoint)."""

    def __init__(self):
        self.queue: asyncio.Queue = asyncio.Queue()

    def __call__(self, ev: TraceEvent) -> None:
        self.queue.put_nowait(ev)
